from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


def compute_jh_indicators(
    df_raw: pd.DataFrame,
    pivot_n: int = 5,
    min_swing_pct: float = 0.03,
) -> pd.DataFrame:
    """
    朱家泓技術分析指標計算引擎（嚴格無未來函數設計）
    包含：MA5/10/20/60 與斜率、量能比、KD(9,3,3)、RSI(14)、OBV、無前視波段高低點與 100 分制評分。
    """
    if df_raw is None or df_raw.empty:
        return pd.DataFrame()

    df = df_raw.copy().sort_index()
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    n_len = len(df)
    if n_len < 10:
        return df

    close = df["close"]
    high = df["high"]
    low = df["low"]

    df["ma5"] = close.rolling(5, min_periods=1).mean()
    df["ma10"] = close.rolling(10, min_periods=1).mean()
    df["ma20"] = close.rolling(20, min_periods=1).mean()
    df["ma60"] = close.rolling(60, min_periods=1).mean()

    df["ma5_slope"] = df["ma5"].diff()
    df["ma10_slope"] = df["ma10"].diff()
    df["ma20_slope"] = df["ma20"].diff()

    df["vol_lots"] = np.where(df["volume"] > 200000.0, df["volume"] / 1000.0, df["volume"])
    df["vol_ma20"] = df["vol_lots"].rolling(20, min_periods=1).mean()
    df["vol_ratio"] = (df["vol_lots"] / df["vol_ma20"].replace(0, np.nan)).fillna(1.0)

    # KD(9, 3, 3)
    low_9 = low.rolling(9, min_periods=1).min()
    high_9 = high.rolling(9, min_periods=1).max()
    rsv = ((close - low_9) / (high_9 - low_9).replace(0, np.nan) * 100.0).fillna(50.0).to_numpy(dtype=float)
    k_vals = np.empty(n_len, dtype=float)
    d_vals = np.empty(n_len, dtype=float)
    k_prev, d_prev = 50.0, 50.0
    for i in range(n_len):
        k_prev = (2.0 / 3.0) * k_prev + (1.0 / 3.0) * rsv[i]
        d_prev = (2.0 / 3.0) * d_prev + (1.0 / 3.0) * k_prev
        k_vals[i] = k_prev
        d_vals[i] = d_prev
    df["k"] = k_vals
    df["d"] = d_vals

    # RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14, min_periods=1).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=1).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # OBV
    direction = np.sign(delta.fillna(0.0))
    df["obv"] = (direction * df["vol_lots"]).cumsum()
    df["obv_ma10"] = df["obv"].rolling(10, min_periods=1).mean()

    # 無前視波段高低點偵測：僅於 i + n 日才正式確認並供當日之後使用
    n = max(2, int(pivot_n or 5))
    min_pct = max(0.005, float(min_swing_pct or 0.03))
    highs = high.to_numpy(dtype=float)
    lows = low.to_numpy(dtype=float)

    swing_high = np.full(n_len, np.nan)
    swing_low = np.full(n_len, np.nan)
    confirmed_h: Dict[int, float] = {}
    confirmed_l: Dict[int, float] = {}

    win = 2 * n + 1
    if n_len >= win:
        roll_max = high.rolling(window=win, min_periods=win).max().to_numpy(dtype=float)
        roll_min = low.rolling(window=win, min_periods=win).min().to_numpy(dtype=float)
        is_hi = highs[n : n_len - n] >= roll_max[2 * n :]
        is_lo = lows[n : n_len - n] <= roll_min[2 * n :]

        last_sh = np.nan
        last_sl = np.nan
        for offset in range(len(is_hi)):
            i = n + offset
            if is_hi[offset]:
                if np.isnan(last_sh) or abs(highs[i] - last_sh) / max(1e-6, last_sh) >= min_pct:
                    swing_high[i] = highs[i]
                    confirmed_h[i + n] = highs[i]
                    last_sh = highs[i]
            if is_lo[offset]:
                if np.isnan(last_sl) or abs(lows[i] - last_sl) / max(1e-6, last_sl) >= min_pct:
                    swing_low[i] = lows[i]
                    confirmed_l[i + n] = lows[i]
                    last_sl = lows[i]

    # 逐日推進已確認的高低點，避免任何未來函數 (no bfill, no whole-series hh_ok/hl_ok)
    last_sh_arr = np.full(n_len, np.nan)
    last_sl_arr = np.full(n_len, np.nan)
    score_wave = np.full(n_len, 8.0)

    h1 = h2 = l1 = l2 = np.nan
    for t in range(n_len):
        if t in confirmed_h:
            h2, h1 = h1, confirmed_h[t]
        if t in confirmed_l:
            l2, l1 = l1, confirmed_l[t]
        last_sh_arr[t] = h1
        last_sl_arr[t] = l1
        hh = (not np.isnan(h2)) and (h1 > h2)
        hl = (not np.isnan(l2)) and (l1 > l2)
        if hh and hl:
            score_wave[t] = 25.0
        elif hh or hl:
            score_wave[t] = 16.0

    df["swing_high"] = swing_high
    df["swing_low"] = swing_low
    df["last_swing_high"] = last_sh_arr
    df["last_swing_low"] = last_sl_arr

    df["prev_low"] = low.shift(1).fillna(low)
    df["trailing_stop"] = np.maximum(df["ma10"], pd.Series(last_sl_arr, index=df.index).fillna(df["ma20"]))

    bull_align = (close > df["ma5"]) & (df["ma5"] > df["ma10"]) & (df["ma10"] > df["ma20"])
    slope_up = (df["ma5_slope"] > 0) & (df["ma10_slope"] > 0) & (df["ma20_slope"] >= 0)
    vol_breakout = (close > df["open"]) & (df["vol_ratio"] >= 1.2)
    kd_bull = (df["k"] > df["d"]) & (df["k"] < 85.0)

    df["entry_signal"] = (bull_align & slope_up & (vol_breakout | kd_bull)).fillna(False)
    df["exit_signal"] = (
        (close < df["ma10"])
        | ((close < df["prev_low"]) & (close < df["open"]) & (df["vol_ratio"] >= 1.2))
    ).fillna(False)

    score_ma = np.where(bull_align, 30.0, np.where(close > df["ma20"], 18.0, 5.0))
    score_mom = np.where((df["k"] > df["d"]) & (df["rsi14"] >= 50.0), 20.0, np.where(df["rsi14"] >= 45.0, 11.0, 4.0))

    stop_7pct = close * 0.93
    eff_stop = np.maximum(stop_7pct, df["last_swing_low"].fillna(stop_7pct))
    risk_pct = ((close - eff_stop) / close.replace(0, np.nan)).clip(lower=0.01, upper=0.12).fillna(0.07)
    target_up = np.maximum(df["last_swing_high"].fillna(close * 1.12), close * 1.10)
    reward_pct = ((target_up - close) / close.replace(0, np.nan)).clip(lower=0.02).fillna(0.10)
    rr_ratio = reward_pct / risk_pct
    df["rr_ratio"] = rr_ratio
    df["stop_loss_7pct"] = eff_stop

    score_rr = np.where(rr_ratio >= 2.0, 25.0, np.where(rr_ratio >= 1.4, 18.0, np.where(rr_ratio >= 1.0, 12.0, 5.0)))
    df["score"] = np.clip(score_ma + score_wave + score_mom + score_rr, 0.0, 100.0)
    df["total_score"] = df["score"]
    return df


def backtest_single_stock(df: pd.DataFrame, stop_loss_pct: float = 0.07) -> Tuple[Dict[str, Any], pd.DataFrame]:
    if df is None or df.empty or len(df) < 20:
        return {"trades": 0, "win_rate": 0.0, "total_return_pct": 0.0, "max_drawdown_pct": 0.0}, pd.DataFrame()

    dates = df.index
    opens = df["open"].to_numpy(dtype=float) if "open" in df.columns else df["close"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    entry_sigs = df["entry_signal"].fillna(False).to_numpy(dtype=bool) if "entry_signal" in df.columns else np.zeros(len(df), dtype=bool)
    exit_sigs = df["exit_signal"].fillna(False).to_numpy(dtype=bool) if "exit_signal" in df.columns else np.zeros(len(df), dtype=bool)
    sl_mult = 1.0 - float(stop_loss_pct)

    in_pos = False
    pending_buy = False
    pending_sell = False
    entry_price = 0.0
    entry_date = None
    trades = []
    equity = 1.0
    eq_curve = np.empty(len(df), dtype=float)

    for i in range(len(df)):
        o_i = opens[i] if opens[i] > 0 else closes[i]
        c_i = closes[i]

        # Next-bar open execution (eliminates same-bar close lookahead)
        if pending_buy and not in_pos:
            in_pos = True
            entry_price = o_i
            entry_date = dates[i]
            pending_buy = False
        elif pending_sell and in_pos:
            ret = (o_i - entry_price) / max(1e-6, entry_price)
            equity *= (1.0 + ret)
            trades.append({
                "進場日期": str(entry_date.date()),
                "進場價": round(entry_price, 2),
                "出場日期": str(dates[i].date()),
                "出場價": round(o_i, 2),
                "報酬率(%)": round(ret * 100.0, 2),
            })
            in_pos = False
            pending_sell = False

        if not in_pos:
            if i < len(df) - 1 and entry_sigs[i]:
                pending_buy = True
        else:
            if c_i <= entry_price * sl_mult or exit_sigs[i]:
                pending_sell = True

        eq_curve[i] = equity * (c_i / max(1e-6, entry_price)) if in_pos else equity

    eq_s = pd.Series(eq_curve, index=dates)
    mdd = float(((eq_s / eq_s.cummax()) - 1.0).min() * 100.0) if not eq_s.empty else 0.0
    tdf = pd.DataFrame(trades)
    win_rate = float((tdf["報酬率(%)"] > 0).mean() * 100.0) if not tdf.empty else 0.0
    summary = {
        "trades": len(trades),
        "win_rate": round(win_rate, 1),
        "total_return_pct": round((float(eq_curve[-1]) - 1.0) * 100.0, 2),
        "max_drawdown_pct": round(mdd, 2),
    }
    return summary, tdf
