from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
from datetime import datetime, timedelta
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

try:
    from config.settings import RAW_DATA_DIR, REPORTS_DIR
except ImportError:
    RAW_DATA_DIR = Path("data/raw")
    REPORTS_DIR = Path("data/reports")

from src.data import TaiwanStockDataManager
from src.indicators import MovingAverageAnalyzer
from src.stage import StageAndScoreAnalyzer
from src.strategy import JHStrategyEngine, StrategyConfig
from src.trend import TrendAnalyzer
from src.volume import VolumeAnalyzer

logger = logging.getLogger(__name__)


class DailyMarketScreener:
    def __init__(
        self,
        dm: Optional[TaiwanStockDataManager] = None,
        config: Optional[Dict[str, Any]] = None,
        min_price: float = 10.0,
        min_vma20_lots: float = 200.0,
        pullback_min_gain: float = 2.0,
        max_workers: int = 12,
    ):
        self.dm = dm or TaiwanStockDataManager()
        self.config = config or {}
        self.min_price = float(self.config.get("min_price", min_price))
        self.min_vma20_lots = float(self.config.get("min_vma20_lots", min_vma20_lots))
        self.pullback_min_gain = float(self.config.get("pullback_min_gain", pullback_min_gain))
        self.max_workers = max(2, min(16, int(self.config.get("max_workers", max_workers))))

    def analyze_single_stock(
        self,
        stock_id: str,
        stock_name: str,
        market_type: str = "twse",
        lookback_days: int = 240,
        auto_update: bool = False,
    ) -> Optional[Dict[str, Any]]:
        try:
            cutoff = None
            resolve_name = None
            apply_cutoff = None
            try:
                from app import _tm_core as _tm
                cutoff = _tm.get_cutoff()
                resolve_name = _tm.resolve_stock_name
                apply_cutoff = _tm.apply_cutoff
            except Exception:
                pass

            base_dt = datetime.strptime(cutoff, "%Y-%m-%d") if cutoff else datetime.now()
            start_dt = (base_dt - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
            if (not stock_name or str(stock_name).strip() == str(stock_id).strip()) and callable(resolve_name):
                stock_name = resolve_name(str(stock_id))

            df = self.dm.get_stock_data(
                stock_id,
                start_date=start_dt,
                market_type=market_type,
                use_cache=not auto_update,
                force_refresh=auto_update,
                allow_online=auto_update,
            )
            if callable(apply_cutoff):
                df = apply_cutoff(df, str(stock_id))

            if df is None or len(df) < 60:
                return None

            df = TrendAnalyzer().detect_pivots_no_lookahead(df)
            df = MovingAverageAnalyzer().calculate_all(df)
            df = VolumeAnalyzer().analyze_volume(df)

            latest_raw = df.iloc[-1]
            if float(latest_raw["close"]) < self.min_price or float(latest_raw["vma20"]) < self.min_vma20_lots:
                return None

            stage_analyzer = StageAndScoreAnalyzer()
            df = stage_analyzer.analyze(df)
            latest_row = df.iloc[-1]
            stage, confidence, pending_str, score_dict = stage_analyzer.evaluate_row(latest_row)

            df_curated = JHStrategyEngine(StrategyConfig(entry_type="CURATED_S3_S6")).apply_signals(df)
            df_breakout = JHStrategyEngine(StrategyConfig(entry_type="breakout")).apply_signals(df)
            df_pullback = JHStrategyEngine(
                StrategyConfig(entry_type="pullback", min_gain_pct=self.pullback_min_gain)
            ).apply_signals(df)

            sig_curated = bool(df_curated["entry_signal"].iloc[-1])
            sig_breakout = bool(df_breakout["entry_signal"].iloc[-1])
            sig_pullback = bool(df_pullback["entry_signal"].iloc[-1])
            sig_exit = bool(df_breakout["tech_exit_signal"].iloc[-1])

            trade_signal = "觀望"
            stop_ref = score_dict["suggested_stop_loss"]

            if sig_curated:
                cur_reason = str(df_curated["entry_reason"].iloc[-1] or "策略三＋六")
                trade_signal = f"精選買進 ({cur_reason})"
                stop_ref = round(float(df_curated["init_stop_price"].iloc[-1]), 2)
            elif sig_breakout and sig_pullback:
                trade_signal = "強力買進 (突破+回檔轉強)"
                stop_ref = round(float(df_breakout["init_stop_price"].iloc[-1]), 2)
            elif sig_breakout:
                trade_signal = "買進訊號 (策略一：突破)"
                stop_ref = round(float(df_breakout["init_stop_price"].iloc[-1]), 2)
            elif sig_pullback:
                trade_signal = "買進訊號 (策略二：回檔轉強)"
                stop_ref = round(float(df_pullback["init_stop_price"].iloc[-1]), 2)
            elif sig_exit:
                trade_signal = f"賣出/減碼警示 ({str(df_breakout['tech_exit_reason'].iloc[-1]).split('：')[-1]})"
            elif score_dict["total_score"] >= 80:
                trade_signal = "多頭續抱 / 觀察買點"

            vol_change_desc = f"{latest_row['volume_signal']} ({latest_row['vol_ratio_20']:.2f}x)"
            close_val = float(latest_row["close"])

            return {
                "資料日期": df.index[-1].strftime("%Y-%m-%d"),
                "股票代號": str(stock_id),
                "股票名稱": str(stock_name or stock_id),
                "最新收盤價": round(close_val, 2),
                "漲跌幅(%)": round(float(latest_row["daily_return_pct"]), 2),
                "趨勢方向": str(latest_row["trend_label"]),
                "均線排列": str(latest_row["ma_alignment"]),
                "成交量變化": vol_change_desc,
                "20日均量(張)": int(round(float(latest_row["vma20"]))),
                "所處股價階段": f"{stage} ({confidence}%)",
                "技術評分": score_dict["total_score"],
                "評分等級": score_dict["score_grade"],
                "買賣訊號": trade_signal,
                "建議停損參考價": stop_ref,
                "停損距離(%)": round((close_val - stop_ref) / close_val * 100.0, 2) if close_val > 0 else 0.0,
                "待確認條件": pending_str,
            }
        except Exception as exc:
            logger.debug("analyze_single_stock failed for %s: %s", stock_id, exc)
            return None

    def run_scan(
        self,
        target_ids: Optional[List[str]] = None,
        auto_update: bool = False,
        min_score_filter: int = 0,
        export_report: bool = True,
        chunk_size: int = 60,
    ) -> pd.DataFrame:
        stock_list = self.dm.update_stock_list()

        if target_ids is not None:
            clean_ids = [str(s).strip().upper() for s in target_ids if str(s).strip()]
            scan_df = stock_list[stock_list["stock_id"].isin(clean_ids)].copy()
            missing = set(clean_ids) - set(scan_df["stock_id"])
            if missing:
                extra = pd.DataFrame([{"stock_id": sid, "stock_name": sid, "type": "twse"} for sid in sorted(missing)])
                scan_df = pd.concat([scan_df, extra], ignore_index=True)
        else:
            if not auto_update:
                cached_ids = {p.stem for p in RAW_DATA_DIR.glob("*.csv")} | {p.stem for p in RAW_DATA_DIR.parent.glob("*.parquet")}
                scan_df = stock_list[stock_list["stock_id"].isin(cached_ids)].copy()
            else:
                scan_df = stock_list.copy()

        rows_to_scan = scan_df.to_dict("records")
        results = []

        for start in range(0, len(rows_to_scan), chunk_size):
            batch = rows_to_scan[start : start + chunk_size]
            executor = ThreadPoolExecutor(max_workers=self.max_workers)
            try:
                futures = {
                    executor.submit(
                        self.analyze_single_stock,
                        str(row["stock_id"]),
                        str(row.get("stock_name", row["stock_id"])),
                        str(row.get("type", "twse")),
                        240,
                        auto_update,
                    ): row["stock_id"]
                    for row in batch
                }
                try:
                    for future in as_completed(futures, timeout=30.0):
                        try:
                            res = future.result(timeout=5.0)
                            if res is not None and res["技術評分"] >= min_score_filter:
                                results.append(res)
                        except Exception:
                            continue
                except FuturesTimeoutError:
                    pass
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

        if not results:
            return pd.DataFrame()

        rank_df = pd.DataFrame(results)
        rank_df = rank_df.sort_values(by=["技術評分", "漲跌幅(%)"], ascending=[False, False]).reset_index(drop=True)
        rank_df.insert(0, "排名", rank_df.index + 1)

        if export_report:
            self._save_reports(rank_df)

        return rank_df

    def _save_reports(self, rank_df: pd.DataFrame) -> None:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        latest_date = str(rank_df["資料日期"].max())
        csv_path = REPORTS_DIR / f"screener_{latest_date}.csv"
        md_path = REPORTS_DIR / f"report_{latest_date}.md"

        rank_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        top_priority = rank_df[rank_df["技術評分"] >= 80]
        partial_match = rank_df[(rank_df["技術評分"] >= 70) & (rank_df["技術評分"] < 80)]
        buy_signals = rank_df[
            rank_df["買賣訊號"].str.startswith("買進訊號")
            | rank_df["買賣訊號"].str.startswith("強力買進")
            | rank_df["買賣訊號"].str.startswith("精選買進")
        ]

        md_lines = [
            f"# 朱家泓技術分析量化系統 — 每日盤後選股報告 ({latest_date})",
            "",
            f"- **掃描合格標的總數**：{len(rank_df)} 檔",
            f"- **優先觀察名單 (80～100分)**：{len(top_priority)} 檔",
            f"- **符合部分條件 (70～79分)**：{len(partial_match)} 檔",
            f"- **當日觸發進場買進訊號**：{len(buy_signals)} 檔",
            "",
            "## 一、 當日觸發買進訊號標的",
            "",
        ]
        display_cols = [
            "排名", "股票代號", "股票名稱", "最新收盤價", "漲跌幅(%)",
            "趨勢方向", "均線排列", "成交量變化", "所處股價階段", "技術評分", "買賣訊號", "建議停損參考價",
        ]
        if not buy_signals.empty:
            md_lines.append(buy_signals[display_cols].to_markdown(index=False))
        else:
            md_lines.append("*今日掃描範圍內無新增進場買進訊號觸發。*")

        md_lines.extend([
            "",
            "## 二、 技術評分排行榜 Top 20",
            "",
            rank_df[display_cols].head(20).to_markdown(index=False),
            "",
        ])
        md_path.write_text("\n".join(md_lines), encoding="utf-8")
