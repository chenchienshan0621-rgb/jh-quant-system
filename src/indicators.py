import numpy as np
import pandas as pd

try:
    from config.settings import INDICATOR_PARAMS
except ImportError:
    INDICATOR_PARAMS = {
        "ma_short": 5,
        "ma_mid_short": 10,
        "ma_mid": 20,
        "ma_long": 60,
        "atr_period": 14,
        "vma_short": 5,
        "vma_mid": 10,
        "vma_long": 20,
    }


class MovingAverageAnalyzer:
    """
    模組 B：四條均線系統 (MA5, MA10, MA20, MA60) 與基礎技術指標 (ATR, KD, RSI)
    """

    def __init__(self, params: dict = None):
        self.p = {**INDICATOR_PARAMS, **(params or {})}

    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        res = df.copy()
        if res.empty:
            return res

        s = self.p["ma_short"]
        ms = self.p["ma_mid_short"]
        m = self.p["ma_mid"]
        l = self.p["ma_long"]

        close = res["close"].astype(float)
        high = res["high"].astype(float)
        low = res["low"].astype(float)
        prev_close = close.shift(1)

        res["ma5"] = close.rolling(window=s, min_periods=1).mean()
        res["ma10"] = close.rolling(window=ms, min_periods=1).mean()
        res["ma20"] = close.rolling(window=m, min_periods=1).mean()
        res["ma60"] = close.rolling(window=l, min_periods=1).mean()

        tr = np.maximum(
            (high - low).to_numpy(),
            np.maximum(
                (high - prev_close).abs().fillna(0.0).to_numpy(),
                (low - prev_close).abs().fillna(0.0).to_numpy(),
            ),
        )
        res["atr"] = pd.Series(tr, index=res.index).rolling(window=self.p["atr_period"], min_periods=1).mean()

        res["ma5_slope"] = res["ma5"].pct_change(3) * 100.0
        res["ma10_slope"] = res["ma10"].pct_change(3) * 100.0
        res["ma20_slope"] = res["ma20"].pct_change(3) * 100.0
        res["ma60_slope"] = res["ma60"].pct_change(5) * 100.0

        bull_align = (res["ma5"] > res["ma10"]) & (res["ma10"] > res["ma20"]) & (res["ma20"] > res["ma60"])
        bear_align = (res["ma5"] < res["ma10"]) & (res["ma10"] < res["ma20"]) & (res["ma20"] < res["ma60"])

        res["ma_alignment"] = np.where(
            bull_align, "多頭排列",
            np.where(bear_align, "空頭排列", "均線交錯"),
        )

        res["ma5_10_golden"] = (res["ma5"] > res["ma10"]) & (res["ma5"].shift(1) <= res["ma10"].shift(1))
        res["ma5_10_death"] = (res["ma5"] < res["ma10"]) & (res["ma5"].shift(1) >= res["ma10"].shift(1))
        res["ma10_20_golden"] = (res["ma10"] > res["ma20"]) & (res["ma10"].shift(1) <= res["ma20"].shift(1))
        res["ma10_20_death"] = (res["ma10"] < res["ma20"]) & (res["ma10"].shift(1) >= res["ma20"].shift(1))

        ma_stack = np.vstack([
            res["ma5"].to_numpy(),
            res["ma10"].to_numpy(),
            res["ma20"].to_numpy(),
            res["ma60"].to_numpy(),
        ])
        ma_max = np.nanmax(ma_stack, axis=0)
        ma_min = np.nanmin(ma_stack, axis=0)
        safe_min = np.where(ma_min > 0, ma_min, np.nan)
        res["ma_squeeze_pct"] = ((ma_max - ma_min) / safe_min) * 100.0
        res["is_ma_squeezed"] = res["ma_squeeze_pct"] <= 3.0

        res["bias_5"] = ((close - res["ma5"]) / res["ma5"].replace(0, np.nan)) * 100.0
        res["bias_20"] = ((close - res["ma20"]) / res["ma20"].replace(0, np.nan)) * 100.0
        res["bias_60"] = ((close - res["ma60"]) / res["ma60"].replace(0, np.nan)) * 100.0

        low_60 = low.rolling(window=60, min_periods=10).min()
        high_60 = high.rolling(window=60, min_periods=10).max()
        denom = (high_60 - low_60).replace(0, np.nan)
        res["price_pos_60d"] = ((close - low_60) / denom * 100.0).fillna(50.0)

        # KD(9, 3, 3) 動能指標
        low_9 = low.rolling(9, min_periods=1).min()
        high_9 = high.rolling(9, min_periods=1).max()
        rsv = ((close - low_9) / (high_9 - low_9).replace(0, np.nan) * 100.0).fillna(50.0)
        # Standard recursive smoothing matches ewm(alpha=1/3, adjust=False) when seeded at 50
        k_s = rsv.ewm(alpha=1.0 / 3.0, adjust=False).mean()
        d_s = k_s.ewm(alpha=1.0 / 3.0, adjust=False).mean()
        res["k"] = k_s
        res["d"] = d_s

        # RSI(14) 動能指標
        delta = close.diff()
        gain = delta.clip(lower=0.0).rolling(14, min_periods=1).mean()
        loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=1).mean()
        rs = gain / loss.replace(0, np.nan)
        res["rsi14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        return res
