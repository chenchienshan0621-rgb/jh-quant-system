import numpy as np
import pandas as pd


class TrendAnalyzer:
    """
    模組 A：波段高低點結構與趨勢方向判讀 (嚴格無未來函數設計)
    - 左側 N 根 + 右側 N 根確認後，該波段高低點才在「確認當日 (i + right)」對策略可見
    """

    def __init__(self, pivot_left: int = 5, pivot_right: int = 5, min_swing_pct: float = 0.03):
        self.left = max(1, int(pivot_left))
        self.right = max(1, int(pivot_right))
        self.min_swing_pct = max(0.0, float(min_swing_pct))

    def detect_pivots_no_lookahead(self, df: pd.DataFrame) -> pd.DataFrame:
        res = df.copy()
        n = len(res)
        if n == 0:
            return res

        highs = res["high"].to_numpy(dtype=float)
        lows = res["low"].to_numpy(dtype=float)
        closes = res["close"].to_numpy(dtype=float)

        pivot_high = np.full(n, np.nan)
        pivot_low = np.full(n, np.nan)

        confirmed_highs = {}
        confirmed_lows = {}

        win = self.left + self.right + 1
        if n >= win:
            # Vectorized sliding-window max/min in C (O(N) vs Python slicing)
            roll_max = pd.Series(highs).rolling(window=win, min_periods=win).max().to_numpy()
            roll_min = pd.Series(lows).rolling(window=win, min_periods=win).min().to_numpy()
            # At candidate index i, window [i-left : i+right+1] ends at index i+right
            cand_slice = slice(self.left, n - self.right)
            win_end_slice = slice(self.left + self.right, n)
            is_local_high = highs[cand_slice] == roll_max[win_end_slice]
            is_local_low = lows[cand_slice] == roll_min[win_end_slice]

            last_valid_h = np.nan
            last_valid_l = np.nan

            for offset in range(len(is_local_high)):
                i = self.left + offset
                if is_local_high[offset]:
                    hi = highs[i]
                    if np.isnan(last_valid_l) or last_valid_l <= 0 or abs(hi - last_valid_l) / last_valid_l >= self.min_swing_pct:
                        pivot_high[i] = hi
                        confirmed_highs[i + self.right] = hi
                        last_valid_h = hi

                if is_local_low[offset]:
                    lo = lows[i]
                    if np.isnan(last_valid_h) or last_valid_h <= 0 or abs(lo - last_valid_h) / last_valid_h >= self.min_swing_pct:
                        pivot_low[i] = lo
                        confirmed_lows[i + self.right] = lo
                        last_valid_l = lo

        res["pivot_high"] = pivot_high
        res["pivot_low"] = pivot_low

        # 逐日推進，僅使用「截至當日已確認」的波段高低點判斷頭頭高/底底高結構
        h1 = np.nan
        h2 = np.nan
        l1 = np.nan
        l2 = np.nan

        last_sh = np.full(n, np.nan)
        prev_sh = np.full(n, np.nan)
        last_sl = np.full(n, np.nan)
        prev_sl = np.full(n, np.nan)
        trend_state = np.zeros(n, dtype=int)

        for t in range(n):
            if t in confirmed_highs:
                h2 = h1
                h1 = confirmed_highs[t]
            if t in confirmed_lows:
                l2 = l1
                l1 = confirmed_lows[t]

            last_sh[t] = h1
            prev_sh[t] = h2
            last_sl[t] = l1
            prev_sl[t] = l2

            if not (np.isnan(h2) or np.isnan(l2)):
                hh = h1 > h2
                hl = l1 > l2
                lh = h1 < h2
                ll = l1 < l2
                if hh and hl and closes[t] > l1:
                    trend_state[t] = 1
                elif lh and ll and closes[t] < h1:
                    trend_state[t] = -1

        res["last_swing_high"] = last_sh
        res["prev_swing_high"] = prev_sh
        res["last_swing_low"] = last_sl
        res["prev_swing_low"] = prev_sl
        res["trend_state"] = trend_state
        res["trend_label"] = np.where(
            trend_state == 1,
            "多頭趨勢 (頭頭高底底高)",
            np.where(trend_state == -1, "空頭趨勢 (頭頭低底底低)", "盤整區間"),
        )
        return res
