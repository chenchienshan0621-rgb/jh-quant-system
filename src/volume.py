import numpy as np
import pandas as pd

try:
    from config.settings import INDICATOR_PARAMS
except ImportError:
    INDICATOR_PARAMS = {
        "vma_short": 5,
        "vma_mid": 10,
        "vma_long": 20,
    }


class VolumeAnalyzer:
    """
    模組 C：成交量與量價結構分析 (含 VMA5/10/20、量比與 OBV 能量潮)
    """

    def __init__(self, params: dict = None):
        self.p = {**INDICATOR_PARAMS, **(params or {})}

    def analyze_volume(self, df: pd.DataFrame) -> pd.DataFrame:
        res = df.copy()
        if res.empty:
            return res

        vs = self.p["vma_short"]
        vm = self.p["vma_mid"]
        vl = self.p["vma_long"]

        vol = res["volume"].astype(float)
        close = res["close"].astype(float)
        open_ = res["open"].astype(float)
        high = res["high"].astype(float)
        low = res["low"].astype(float)

        res["vma5"] = vol.rolling(window=vs, min_periods=1).mean()
        res["vma10"] = vol.rolling(window=vm, min_periods=1).mean()
        res["vma20"] = vol.rolling(window=vl, min_periods=1).mean()
        res["vol_ratio_20"] = (vol / res["vma20"].replace(0, np.nan)).fillna(1.0)

        # OBV 能量潮
        direction = np.sign(close.diff().fillna(0.0))
        res["obv"] = (direction * vol).cumsum()
        res["obv_ma10"] = res["obv"].rolling(window=10, min_periods=1).mean()

        price_chg_pct = close.pct_change() * 100.0
        res["daily_return_pct"] = price_chg_pct.fillna(0.0)
        is_up = close > close.shift(1)
        is_down = close < close.shift(1)
        is_red_k = close > open_
        is_black_k = close < open_
        upper_shadow = high - np.maximum(open_, close)
        candle_range = (high - low).replace(0, np.nan)
        upper_shadow_ratio = (upper_shadow / candle_range).fillna(0.0)

        pos_60 = res["price_pos_60d"] if "price_pos_60d" in res.columns else pd.Series(50.0, index=res.index)
        is_low_zone = pos_60 <= 35.0
        is_high_zone = pos_60 >= 75.0

        res["vol_bottom_surge"] = is_low_zone & (res["vol_ratio_20"] >= 1.8) & (price_chg_pct > -1.0)
        res["vol_breakout"] = (res["vol_ratio_20"] >= 1.3) & is_red_k & (price_chg_pct >= 1.5)
        res["vol_price_up_sync"] = is_up & (res["vol_ratio_20"] > 1.0) & (vol > vol.shift(1))
        res["vol_pullback_shrink"] = (price_chg_pct.abs() < 2.5) & (res["vol_ratio_20"] < 0.8)
        res["vol_high_climax_sell"] = (
            is_high_zone
            & (res["vol_ratio_20"] >= 2.0)
            & (is_black_k | (upper_shadow_ratio >= 0.4))
        )
        res["vol_up_divergence"] = is_up & (price_chg_pct >= 1.0) & (res["vol_ratio_20"] < 0.75)
        res["vol_down_expansion"] = is_down & (price_chg_pct <= -1.5) & (res["vol_ratio_20"] >= 1.3)

        conditions = [
            res["vol_high_climax_sell"],
            res["vol_bottom_surge"],
            res["vol_breakout"],
            res["vol_price_up_sync"],
            res["vol_down_expansion"],
            res["vol_pullback_shrink"],
            res["vol_up_divergence"],
        ]
        labels = [
            "高檔爆量賣壓",
            "底部異常放量",
            "放量突破攻擊",
            "量增價揚",
            "價跌量增轉弱",
            "量縮整理",
            "價漲量縮背離",
        ]
        res["volume_signal"] = np.select(conditions, labels, default="量價平穩")

        return res
