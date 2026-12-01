from __future__ import annotations

import concurrent.futures as _cf
import json
import os
import threading
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from app.data_manager import DATA_IO_LOCK, TaiwanStockDataManager, get_data_dir, quick_cache_vol_ok
from app.ta_engine import compute_jh_indicators


def analyze_single_stock(
    sid: str,
    start_date: str = "2025-01-01",
    pivot_n: int = 5,
    min_swing_pct: float = 0.03,
    fetch_online: bool = False,
    adjust_split: bool = True,
    dm: Optional[TaiwanStockDataManager] = None,
) -> pd.DataFrame:
    dm_use = dm or TaiwanStockDataManager()
    df_raw = dm_use.get_stock_data(
        sid=sid,
        start_date=start_date,
        fetch_online=fetch_online,
        adjust_split=adjust_split,
    )
    if df_raw is None or df_raw.empty:
        return pd.DataFrame()
    return compute_jh_indicators(df_raw, pivot_n=pivot_n, min_swing_pct=min_swing_pct)


def stage1_batch_download(
    symbols: List[str],
    start_date: str = "2026-01-01",
    adjust_split: bool = True,
    max_workers: int = 12,
    chunk_size: int = 50,
    per_item_timeout: float = 3.5,
    chunk_timeout: float = 22.0,
    progress_cb: Optional[Callable[[float, int, int, int, int], None]] = None,
) -> Tuple[int, int]:
    syms = [str(s).strip().upper() for s in (symbols or []) if str(s).strip()]
    total = len(syms)
    if total == 0:
        return 0, 0

    dm = TaiwanStockDataManager()
    dm.update_stock_list()

    def _sync_one(code: str) -> bool:
        try:
            df = dm.sync_one_ticker(code, start_date=start_date, adjust_split=adjust_split)
            return df is not None and not df.empty
        except Exception:
            return False

    ok_n = 0
    skip_n = 0
    done_n = 0

    for start in range(0, total, chunk_size):
        batch = syms[start : start + chunk_size]
        ex = _cf.ThreadPoolExecutor(max_workers=max(4, min(16, int(max_workers or 12))))
        try:
            fmap = {ex.submit(_sync_one, s): s for s in batch}
            try:
                for fut in _cf.as_completed(fmap, timeout=chunk_timeout):
                    done_n += 1
                    try:
                        if fut.result(timeout=per_item_timeout):
                            ok_n += 1
                        else:
                            skip_n += 1
                    except Exception:
                        skip_n += 1
            except _cf.TimeoutError:
                rem = sum(1 for f in fmap if not f.done())
                done_n += rem
                skip_n += rem
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        if progress_cb is not None:
            progress_cb(min(1.0, done_n / total), done_n, total, ok_n, skip_n)

    return ok_n, skip_n


def stage2_parallel_scan(
    symbols: List[str],
    name_map: Dict[str, str],
    start_date: str = "2026-01-01",
    pivot_n: int = 5,
    min_swing_pct: float = 0.03,
    min_score: float = 60.0,
    min_vol_lots: float = 20000.0,
    smart_vol_prefilter: bool = True,
    fetch_online: bool = False,
    only_entry_signal: bool = True,
    include_exit_alert: bool = False,
    cutoff_date: Optional[str] = None,
    max_workers: int = 12,
    chunk_size: int = 60,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> List[Dict[str, Any]]:
    syms = [str(s).strip().upper() for s in (symbols or []) if str(s).strip()]
    if smart_vol_prefilter and min_vol_lots > 0 and not fetch_online:
        syms = [s for s in syms if quick_cache_vol_ok(s, min_vol_lots)]

    total = max(1, len(syms))
    rows: List[Dict[str, Any]] = []
    done_n = 0
    dm = TaiwanStockDataManager()

    def _eval_one(sid: str) -> Optional[Dict[str, Any]]:
        try:
            df = analyze_single_stock(
                sid=sid,
                start_date=start_date,
                pivot_n=pivot_n,
                min_swing_pct=min_swing_pct,
                fetch_online=fetch_online,
                dm=dm,
            )
            if df is None or df.empty or len(df) < 15:
                return None
            latest_px = float(df.iloc[-1]["close"])
            if cutoff_date:
                df_eval = df[df.index.strftime("%Y-%m-%d") <= str(cutoff_date)]
                if df_eval.empty or len(df_eval) < 10:
                    return None
                lt = df_eval.iloc[-1]
                base_px = float(lt["close"])
                since_chg = ((latest_px - base_px) / max(1e-6, base_px)) * 100.0
            else:
                df_eval = df
                lt = df_eval.iloc[-1]
                base_px = latest_px
                since_chg = 0.0

            vol20 = float(lt.get("vol_ma20", 0.0) or 0.0)
            if min_vol_lots > 0 and vol20 < float(min_vol_lots):
                return None

            sc = float(lt.get("score", 0.0) or 0.0)
            if sc < float(min_score):
                return None

            is_buy = bool(lt.get("entry_signal", False))
            is_sell = bool(lt.get("exit_signal", False))
            if only_entry_signal and not (is_buy or (include_exit_alert and is_sell)):
                return None

            # Use df_eval so Time Machine mode computes day-over-day change relative to cutoff_date
            prev_c = float(df_eval.iloc[-2]["close"]) if len(df_eval) >= 2 else base_px
            chg_pct = ((base_px - prev_c) / max(1e-6, prev_c)) * 100.0
            sig_label = "🎯 策略三＋六買進" if is_buy else ("🚨 明日開盤賣出警戒" if is_sell else "👀 多頭觀察")

            out_row: Dict[str, Any] = {
                "代號": sid,
                "名稱": name_map.get(sid, sid),
                "訊號狀態": sig_label,
                "技術評分": round(sc, 1),
                "收盤價": round(base_px, 2),
                "漲跌幅(%)": round(chg_pct, 2),
                "20日均量(張)": int(round(vol20)),
                "量比": round(float(lt.get("vol_ratio", 1.0)), 2),
                "風報比": round(float(lt.get("rr_ratio", 1.0)), 2),
                "7%停損參考": round(float(lt.get("stop_loss_7pct", base_px * 0.93)), 2),
            }
            if cutoff_date:
                out_row["基準日至今漲跌(%)"] = round(since_chg, 2)
            return out_row
        except Exception:
            return None

    for start in range(0, len(syms), chunk_size):
        batch = syms[start : start + chunk_size]
        ex = _cf.ThreadPoolExecutor(max_workers=max(4, min(16, int(max_workers or 12))))
        try:
            fmap = {ex.submit(_eval_one, s): s for s in batch}
            try:
                for fut in _cf.as_completed(fmap, timeout=25.0):
                    done_n += 1
                    try:
                        res = fut.result(timeout=4.0)
                        if res is not None:
                            rows.append(res)
                    except Exception:
                        pass
            except _cf.TimeoutError:
                done_n = min(len(syms), start + len(batch))
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        if progress_cb is not None:
            progress_cb(min(1.0, done_n / total), f"⚡ 併發掃描中 ({done_n}/{len(syms)})，已篩出 {len(rows)} 檔")

    rows.sort(key=lambda r: (r.get("技術評分", 0.0), r.get("20日均量(張)", 0)), reverse=True)
    return rows


class JHBackgroundScanner:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.running = False
        self.progress = 0
        self.total = 0
        self.current_symbol = ""
        self.status_msg = "尚未執行背景掃描"
        self.results: List[Dict[str, Any]] = []
        self.cache_path = get_data_dir() / "daily_scan_cache.json"
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cache_path.exists():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.results = data.get("results", [])
                    self.status_msg = data.get("status_msg", self.status_msg)
            except Exception:
                pass

    def _save_cache(self) -> None:
        try:
            payload = {
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "status_msg": self.status_msg,
                "results": self.results,
            }
            tmp = self.cache_path.with_suffix(f".{threading.get_ident()}.tmp")
            with DATA_IO_LOCK:
                tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp, self.cache_path)
        except Exception:
            pass

    def start(
        self,
        items: List[Dict[str, str]],
        start_date: str = "2026-01-01",
        pivot_n: int = 5,
        min_swing_pct: float = 0.03,
    ) -> None:
        with self._lock:
            if self.running:
                return
            self.running = True
            self.progress = 0
            self.total = len(items)
            self.results = []
            self.status_msg = f"⚡ 背景掃描啟動（共 {self.total} 檔）"

        dm = TaiwanStockDataManager()

        def _worker() -> None:
            collected: List[Dict[str, Any]] = []
            ex = _cf.ThreadPoolExecutor(max_workers=8)
            try:
                def _eval_item(it: Dict[str, str]) -> Optional[Dict[str, Any]]:
                    sid = str(it.get("id", "")).strip().upper()
                    sname = str(it.get("name", sid)).strip()
                    df_b = analyze_single_stock(
                        sid,
                        start_date=start_date,
                        pivot_n=pivot_n,
                        min_swing_pct=min_swing_pct,
                        fetch_online=False,
                        dm=dm,
                    )
                    if df_b is None or df_b.empty:
                        return None
                    lt = df_b.iloc[-1]
                    return {
                        "代號": sid,
                        "名稱": sname,
                        "收盤價": round(float(lt.get("close", 0.0)), 2),
                        "技術評分": round(float(lt.get("score", 0.0)), 1),
                        "訊號": "買進" if bool(lt.get("entry_signal", False)) else ("賣出" if bool(lt.get("exit_signal", False)) else "觀察"),
                    }

                fmap = {ex.submit(_eval_item, it): it for it in items}
                done_n = 0
                try:
                    for fut in _cf.as_completed(fmap, timeout=240.0):
                        it = fmap[fut]
                        sid = str(it.get("id", "")).strip().upper()
                        done_n += 1
                        try:
                            row = fut.result(timeout=4.0)
                            if row is not None:
                                collected.append(row)
                        except Exception:
                            pass
                        with self._lock:
                            self.progress = done_n
                            self.current_symbol = sid
                            self.status_msg = f"⚡ 背景掃描中 ({done_n}/{self.total})：{sid}"
                            self.results = sorted(collected, key=lambda x: x["技術評分"], reverse=True)
                        if done_n % 5 == 0:
                            self._save_cache()
                except _cf.TimeoutError:
                    pass
            finally:
                ex.shutdown(wait=False, cancel_futures=True)
                with self._lock:
                    self.running = False
                    self.status_msg = f"✅ 背景掃描完成（共篩出 {len(collected)} 檔）"
                    self.results = sorted(collected, key=lambda x: x["技術評分"], reverse=True)
                self._save_cache()

        threading.Thread(target=_worker, daemon=True).start()
