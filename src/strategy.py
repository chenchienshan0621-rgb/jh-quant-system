import copy
import dataclasses
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class StrategyConfig:
    entry_type: str = "breakout"
    box_days: int = 20
    max_box_range_pct: float = 0.18
    breakout_vol_ratio: float = 1.3
    min_gain_pct: float = 2.0
    ma20_tolerance_pct: float = 0.01

    exit_ma5: bool = False
    exit_ma10: bool = True
    exit_ma20: bool = True
    exit_swing_low: bool = True
    exit_bear_structure: bool = True
    exit_trend_reversal: bool = False

    fixed_stop_loss_pct: Optional[float] = 0.07
    atr_trailing_mult: Optional[float] = 2.5

    risk_per_trade_pct: float = 0.02
    max_position_pct: float = 0.25
    use_bar_by_bar: bool = False
    position_mode: str = "single"
    bar_by_bar_trigger_pct: float = 0.12
    bar_by_bar_lookback: int = 1


_REASON_MAP = {
    "strong_trend": "策略三：四線多頭強勢噴出",
    "ma_tangle": "策略四：均線糾結放量起漲",
    "bottom_reversal": "策略五：底部頭高底高站穩月線",
    "oversold_rebound": "策略六：急跌爆量變盤線反彈",
}


class JHStrategyEngine:
    """
    模組 E & F：朱家泓量化進出場策略與風險控管引擎（無副作用、執行緒安全）
    """

    def __init__(self, config: Optional[StrategyConfig] = None):
        self.cfg = config if config is not None else StrategyConfig()

    def generate_entry_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        res = df.copy()
        if res.empty:
            res["entry_signal"] = pd.Series(dtype=bool)
            res["entry_reason"] = pd.Series(dtype=str)
            res["init_stop_price"] = pd.Series(dtype=float)
            return res

        entry_type = self.cfg.entry_type

        if entry_type == "breakout":
            prev_box_high = res["high"].shift(1).rolling(window=self.cfg.box_days, min_periods=10).max()
            prev_box_low = res["low"].shift(1).rolling(window=self.cfg.box_days, min_periods=10).min()
            box_range_pct = (prev_box_high - prev_box_low) / prev_box_low.replace(0, np.nan)

            has_valid_swing_h = res["last_swing_high"].notna() & (res["last_swing_high"] > res["close"].shift(1))
            resistance = np.where(has_valid_swing_h, np.minimum(prev_box_high, res["last_swing_high"]), prev_box_high)

            cond_box = box_range_pct <= self.cfg.max_box_range_pct
            cond_break = (res["close"] > resistance) & (res["close"].shift(1) <= resistance)
            cond_vol = res["vol_ratio_20"] >= self.cfg.breakout_vol_ratio
            cond_red_k = res["close"] > res["open"]
            cond_trend = (res["trend_state"] >= 0) & (res["ma_alignment"] != "空頭排列") & (res["ma20_slope"] > -0.2)

            res["entry_signal"] = (cond_box & cond_break & cond_vol & cond_red_k & cond_trend).fillna(False).astype(bool)
            res["entry_reason"] = np.where(res["entry_signal"], "策略一：盤整放量突破壓力", "")
            res["init_stop_price"] = np.where(
                res["last_swing_low"].notna() & (res["last_swing_low"] < res["close"]),
                res["last_swing_low"],
                prev_box_low,
            )

        elif entry_type == "pullback":
            cond_bull_struct = (res["trend_state"] == 1) | (res["ma_alignment"].isin(["多頭排列", "四線多頭排列"]))
            was_pullback = (
                (res["close"].shift(1) < res["ma5"].shift(1))
                | (res["close"].shift(2) < res["ma5"].shift(2))
                | (res["open"] <= res["ma5"])
            )
            ma20_floor = res["ma20"] * (1.0 - self.cfg.ma20_tolerance_pct)
            cond_hold_ma20 = (res["close"] >= ma20_floor) & (res["close"].shift(1) >= ma20_floor)
            cond_hold_swing_low = res["last_swing_low"].isna() | (res["low"] > res["last_swing_low"])

            daily_gain = res["close"].pct_change() * 100.0
            cond_reclaim_ma5 = (res["close"] > res["ma5"]) & (res["close"] > res["open"])
            cond_gain = daily_gain >= self.cfg.min_gain_pct

            res["entry_signal"] = (
                cond_bull_struct & was_pullback & cond_hold_ma20 & cond_hold_swing_low & cond_reclaim_ma5 & cond_gain
            ).fillna(False).astype(bool)
            res["entry_reason"] = np.where(
                res["entry_signal"], f"策略二：多頭回檔轉強(漲幅>={self.cfg.min_gain_pct}%)", ""
            )
            recent_low = res["low"].rolling(window=5, min_periods=1).min()
            res["init_stop_price"] = np.minimum(recent_low, res["ma20"])

        elif entry_type == "strong_trend":
            ma_bull = (
                (res["close"] > res["ma5"])
                & (res["ma5"] > res["ma10"])
                & (res["ma10"] > res["ma20"])
                & (res["ma20"] > res["ma60"])
            )
            ma_up = (res["ma5"] > res["ma5"].shift(1)) & (res["ma20"] > res["ma20"].shift(1))
            vol_ok = res["volume"] >= res["volume"].rolling(5, min_periods=1).mean() * 1.2
            brk = (res["close"] > res["open"]) & (res["close"] >= res["high"].rolling(10, min_periods=1).max().shift(1))
            res["entry_signal"] = (ma_bull & ma_up & vol_ok & brk).fillna(False).astype(bool)
            res["entry_reason"] = np.where(res["entry_signal"], _REASON_MAP["strong_trend"], "")
            res["init_stop_price"] = res["low"].rolling(5, min_periods=1).min()

        elif entry_type == "ma_tangle":
            mx = res[["ma5", "ma10", "ma20"]].max(axis=1)
            mn = res[["ma5", "ma10", "ma20"]].min(axis=1)
            tangle = ((mx - mn) / mn.replace(0, np.nan)) <= 0.035
            cross_all = (res["close"] > mx) & (res["open"] <= mx)
            vol_burst = res["volume"] >= res["volume"].rolling(20, min_periods=1).mean() * 1.4
            res["entry_signal"] = (tangle & cross_all & vol_burst & (res["close"] > res["open"])).fillna(False).astype(bool)
            res["entry_reason"] = np.where(res["entry_signal"], _REASON_MAP["ma_tangle"], "")
            res["init_stop_price"] = res["low"].rolling(5, min_periods=1).min()

        elif entry_type == "bottom_reversal":
            above_m20 = (res["close"] > res["ma20"]) & (res["close"].shift(1) <= res["ma20"].shift(1))
            m20_turn = res["ma20"] >= res["ma20"].shift(2)
            hl = res["low"].rolling(5, min_periods=1).min() > res["low"].rolling(20, min_periods=1).min()
            res["entry_signal"] = (above_m20 & m20_turn & hl & (res["close"] > res["open"])).fillna(False).astype(bool)
            res["entry_reason"] = np.where(res["entry_signal"], _REASON_MAP["bottom_reversal"], "")
            res["init_stop_price"] = res["low"].rolling(5, min_periods=1).min()

        elif entry_type == "oversold_rebound":
            prev_rng = (res["high"].shift(1) - res["low"].shift(1)).replace(0, np.nan)
            prev_body = (res["close"].shift(1) - res["open"].shift(1)).abs()
            prev_doji = (prev_body / prev_rng) <= 0.45
            prev_vol = res["volume"].shift(1) >= res["volume"].rolling(20, min_periods=1).mean().shift(1) * 1.2
            confirm = (
                (res["close"] > res["open"])
                & (res["close"] > res["high"].shift(1))
                & (res["close"].shift(1) < res["ma10"].shift(1))
            )
            res["entry_signal"] = (prev_doji & prev_vol & confirm).fillna(False).astype(bool)
            res["entry_reason"] = np.where(res["entry_signal"], _REASON_MAP["oversold_rebound"], "")
            res["init_stop_price"] = res["low"].rolling(5, min_periods=1).min()

        elif entry_type == "ma_alignment":
            is_bull_ma = res["ma_alignment"].isin(["多頭排列", "四線多頭排列"])
            was_not_bull_ma = ~is_bull_ma.shift(1, fill_value=False)
            slopes_up = (res["ma5_slope"] > 0) & (res["ma10_slope"] > 0) & (res["ma20_slope"] > 0)

            res["entry_signal"] = (is_bull_ma & was_not_bull_ma & slopes_up).fillna(False).astype(bool)
            res["entry_reason"] = np.where(res["entry_signal"], "基準策略：均線剛成多頭排列", "")
            res["init_stop_price"] = res["ma20"]

        else:
            raise ValueError(f"不支援的進場策略類型: {entry_type}")

        fallback_stop = res["close"] * (1.0 - (self.cfg.fixed_stop_loss_pct or 0.07))
        res["init_stop_price"] = np.where(
            res["init_stop_price"].isna() | (res["init_stop_price"] >= res["close"]),
            fallback_stop,
            res["init_stop_price"],
        )
        res["init_stop_price"] = pd.Series(res["init_stop_price"], index=res.index).fillna(
            res["low"].rolling(5, min_periods=1).min()
        )

        default_reason = _REASON_MAP.get(entry_type, "朱家泓技術分析訊號")
        sig_mask = res["entry_signal"].fillna(False).astype(bool)
        empty_mask = res["entry_reason"].isna() | (res["entry_reason"].astype(str) == "")
        res.loc[sig_mask & empty_mask, "entry_reason"] = default_reason
        return res

    def generate_technical_exit_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        res = df.copy()
        if res.empty:
            res["tech_exit_signal"] = pd.Series(dtype=bool)
            res["tech_exit_reason"] = pd.Series(dtype=str)
            return res

        exit_cond = pd.Series(False, index=res.index)
        reasons = np.full(len(res), "", dtype=object)

        def _add_exit(cond: pd.Series, label: str):
            nonlocal exit_cond, reasons
            c_bool = cond.fillna(False).astype(bool)
            triggered = (c_bool & (~exit_cond)).to_numpy()
            if triggered.any():
                reasons[triggered] = label
                exit_cond = exit_cond | c_bool

        if self.cfg.exit_ma5:
            _add_exit(res["close"] < res["ma5"], "技術出場：收盤跌破MA5")
        if self.cfg.exit_ma10:
            _add_exit(res["close"] < res["ma10"], "技術出場：收盤跌破MA10")
        if self.cfg.exit_ma20:
            _add_exit(res["close"] < res["ma20"], "技術出場：收盤跌破MA20")
        if self.cfg.exit_swing_low:
            cond_break_low = res["last_swing_low"].notna() & (res["close"] < res["last_swing_low"])
            _add_exit(cond_break_low, "結構出場：跌破前波低點")
        if self.cfg.exit_bear_structure:
            _add_exit(res["trend_state"] == -1, "趨勢出場：頭頭低底底低空頭成立")
        if self.cfg.exit_trend_reversal:
            cond_rev = (res["trend_state"].shift(1) == 1) & (res["trend_state"] != 1)
            _add_exit(cond_rev, "反轉出場：多頭結構破壞轉盤整/空頭")

        res["tech_exit_signal"] = exit_cond
        res["tech_exit_reason"] = reasons
        return res

    def _clone_cfg(self, entry_type: str) -> StrategyConfig:
        if dataclasses.is_dataclass(self.cfg):
            return dataclasses.replace(self.cfg, entry_type=entry_type)
        cfg_copy = copy.copy(self.cfg)
        cfg_copy.entry_type = entry_type
        return cfg_copy

    def _combine_sub_strategies(self, df: pd.DataFrame, sub_list, curated_filter: bool = False) -> pd.DataFrame:
        # Build exit signals once (identical across sub-strategies), run entry signals cleanly without mutating self.cfg
        sub_results = []
        for code, lbl in sub_list:
            sub_engine = JHStrategyEngine(self._clone_cfg(code))
            try:
                sub_results.append((lbl, sub_engine.generate_entry_signals(df)))
            except ValueError:
                continue

        if not sub_results:
            return self.generate_technical_exit_signals(df)

        out = self.generate_technical_exit_signals(sub_results[0][1])
        n = len(out)
        ma60 = out["ma60"] if "ma60" in out.columns else out["close"].rolling(60, min_periods=10).mean()

        sig_all = np.zeros(n, dtype=bool)
        stop_arr = np.full(n, np.nan)
        reasons = [""] * n

        for lbl, sdf in sub_results:
            s_arr = sdf["entry_signal"].fillna(False).to_numpy(dtype=bool)
            if curated_filter and lbl == "策略六":
                s_arr = s_arr & (out["close"].to_numpy(dtype=float) >= (ma60.to_numpy(dtype=float) * 0.92))
            if not s_arr.any():
                continue

            sig_all |= s_arr
            if "init_stop_price" in sdf.columns:
                sub_stop = pd.to_numeric(sdf["init_stop_price"], errors="coerce").to_numpy(dtype=float)
                upd = s_arr & ~np.isnan(sub_stop)
                stop_arr[upd] = np.fmax(stop_arr[upd], sub_stop[upd])

            for idx in np.flatnonzero(s_arr):
                reasons[idx] = f"{reasons[idx]}+{lbl}" if reasons[idx] else lbl

        out["entry_signal"] = sig_all
        fallback_stop = out["close"].to_numpy(dtype=float) * (1.0 - (self.cfg.fixed_stop_loss_pct or 0.07))
        out["init_stop_price"] = np.where(np.isnan(stop_arr), fallback_stop, stop_arr)
        out["entry_reason"] = reasons

        if curated_filter and "tech_exit_signal" in out.columns and "tech_exit_reason" in out.columns:
            sig_series = pd.Series(sig_all, index=out.index)
            grace = sig_series.shift(1, fill_value=False) | sig_series.shift(2, fill_value=False)
            ma20_exit = out["tech_exit_reason"].astype(str).str.contains("MA20", na=False)
            out.loc[grace & ma20_exit, "tech_exit_signal"] = False

        return out

    def apply_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        entry_type = getattr(self.cfg, "entry_type", None)
        if entry_type == "CURATED_S3_S6":
            return self._combine_sub_strategies(
                df,
                [("strong_trend", "策略三"), ("oversold_rebound", "策略六")],
                curated_filter=True,
            )
        if entry_type == "ALL_COMBINED":
            return self._combine_sub_strategies(
                df,
                [
                    ("breakout", "策略一"),
                    ("pullback", "策略二"),
                    ("strong_trend", "策略三"),
                    ("ma_tangle", "策略四"),
                    ("bottom_reversal", "策略五"),
                    ("oversold_rebound", "策略六"),
                ],
                curated_filter=False,
            )
        df_sig = self.generate_entry_signals(df)
        df_sig = self.generate_technical_exit_signals(df_sig)
        return df_sig

    def calculate_position_size(
        self,
        capital: float,
        entry_price: float,
        stop_price: float,
        allow_odd_lot: bool = False,
    ) -> Dict[str, float]:
        if entry_price <= 0 or stop_price >= entry_price:
            return {"shares": 0, "lots": 0.0, "position_value": 0.0, "risk_amount": 0.0}

        risk_per_share = entry_price - stop_price
        max_risk_dollars = capital * self.cfg.risk_per_trade_pct
        risk_based_shares = int(max_risk_dollars / risk_per_share)
        max_capital_shares = int((capital * self.cfg.max_position_pct) / entry_price)

        raw_shares = min(risk_based_shares, max_capital_shares)
        if allow_odd_lot:
            final_shares = max(0, raw_shares)
        else:
            final_shares = (raw_shares // 1000) * 1000

        pos_value = final_shares * entry_price
        actual_risk = final_shares * risk_per_share

        return {
            "shares": final_shares,
            "lots": round(final_shares / 1000.0, 3),
            "position_value": round(pos_value, 0),
            "risk_amount": round(actual_risk, 0),
        }
