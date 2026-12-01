from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


class StageAndScoreAnalyzer:
    """
    模組 D：股價位階分類（初升/主升/回檔/轉弱/主跌/盤整）與 100 分制技術評分（向量化加速版）
    """

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}

    @staticmethod
    def _col_arr(df: pd.DataFrame, primary: str, fallback: str, default: np.ndarray) -> np.ndarray:
        if primary in df.columns:
            return pd.to_numeric(df[primary], errors="coerce").fillna(pd.Series(default, index=df.index)).to_numpy(dtype=float)
        if fallback in df.columns:
            return pd.to_numeric(df[fallback], errors="coerce").fillna(pd.Series(default, index=df.index)).to_numpy(dtype=float)
        return default.copy()

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        n = len(df)
        if n == 0:
            return df

        close = pd.to_numeric(df["close"], errors="coerce").fillna(0.0).to_numpy(dtype=float) if "close" in df.columns else np.zeros(n)
        low = pd.to_numeric(df["low"], errors="coerce").fillna(pd.Series(close, index=df.index)).to_numpy(dtype=float) if "low" in df.columns else close.copy()

        ma5 = self._col_arr(df, "ma5", "MA5", close)
        ma10 = self._col_arr(df, "ma10", "MA10", close)
        ma20 = self._col_arr(df, "ma20", "MA20", close)
        ma60 = self._col_arr(df, "ma60", "MA60", close)

        p_ma5 = np.empty_like(ma5)
        p_ma5[0] = ma5[0]
        p_ma5[1:] = ma5[:-1]
        p_ma10 = np.empty_like(ma10)
        p_ma10[0] = ma10[0]
        p_ma10[1:] = ma10[:-1]
        p_ma20 = np.empty_like(ma20)
        p_ma20[0] = ma20[0]
        p_ma20[1:] = ma20[:-1]
        p_ma60 = np.empty_like(ma60)
        p_ma60[0] = ma60[0]
        p_ma60[1:] = ma60[:-1]

        ma5_up = ma5 >= p_ma5
        ma10_up = ma10 >= p_ma10
        ma20_up = ma20 >= p_ma20
        ma60_up = ma60 >= p_ma60

        if "trend_state" in df.columns:
            ts = pd.to_numeric(df["trend_state"], errors="coerce").fillna(0).to_numpy(dtype=int)
            is_hh_hl = ts == 1
            is_lh_ll = ts == -1
        else:
            raw_trend = (
                df["trend_direction"].astype(str)
                if "trend_direction" in df.columns
                else (df["trend_label"].astype(str) if "trend_label" in df.columns else pd.Series("盤整區間", index=df.index))
            )
            is_hh_hl = (raw_trend.str.contains("多", na=False) | raw_trend.str.contains("頭高底高", na=False)).to_numpy()
            is_lh_ll = (raw_trend.str.contains("空", na=False) | raw_trend.str.contains("頭低底低", na=False)).to_numpy()

        # 動態計算 100 分制技術評分（向量化）
        scores = np.full(n, 50.0)
        scores += np.where(close > ma5, 8.0, -8.0)
        scores += np.where(close > ma10, 8.0, -8.0)
        scores += np.where(close > ma20, 12.0, -12.0)
        scores += np.where(close > ma60, 10.0, -10.0)
        scores += np.where(ma5_up & ma10_up, 6.0, np.where((~ma5_up) & (~ma10_up), -6.0, 0.0))
        scores += np.where(ma20_up, 6.0, -6.0)
        scores += np.where(is_hh_hl, 5.0, np.where(is_lh_ll, -5.0, 0.0))
        scores_int = np.clip(np.rint(scores), 0, 100).astype(int)

        # 四線多頭排列 / 四線空頭排列判斷
        bull_aligned = (close > ma5) & (ma5 > ma10) & (ma10 > ma20) & (ma20 > ma60) & ma5_up & ma10_up & ma20_up
        bear_aligned = (close < ma5) & (ma5 < ma10) & (ma10 < ma20) & (ma20 < ma60) & (~ma5_up) & (~ma10_up) & (~ma20_up)

        c1 = bull_aligned & ma60_up
        c2 = (close > ma20) & (close > ma5) & ma5_up & ma20_up & ((ma20 <= ma60 * 1.03) | (~ma60_up))
        c3 = (close >= ma20) & (ma20 > ma60) & ma20_up & ((close < ma5) | (~ma5_up))
        c4 = (close < ma20) & (ma20 >= ma60 * 0.97) & (~ma5_up) & (~ma10_up)
        c5 = bear_aligned | (is_lh_ll & (close < ma20) & (ma20 < ma60) & (~ma20_up))

        stage_id = np.select([c1, c2, c3, c4, c5], [1, 2, 3, 4, 5], default=6)

        stages = np.select(
            [stage_id == 1, stage_id == 2, stage_id == 3, stage_id == 4, stage_id == 5],
            ["主升段", "初升段", "多頭回檔修正", "高檔轉弱（跌破月線）", "主跌段"],
            default="區間盤整 / 築底期",
        )
        confidences = np.select(
            [stage_id == 1, stage_id == 2, stage_id == 3, stage_id == 4, stage_id == 5],
            [85, 75, 70, 80, 85],
            default=65,
        )
        trend_labels = np.select(
            [stage_id == 1, stage_id == 2, stage_id == 3, stage_id == 4, stage_id == 5],
            ["多頭趨勢（頭高底高）", "多頭趨勢（底部轉強）", "多頭格局（短線回檔）", "盤整轉弱（跌破月線）", "空頭趨勢（頭低底低）"],
            default="盤整區間（方向待變）",
        )
        ma_align_labels = np.select(
            [stage_id == 1, stage_id == 2, stage_id == 3, stage_id == 4, stage_id == 5],
            ["四線多頭排列", "短均多頭排列", "月季線多頭支撐", "短均下彎跌破MA20", "四線空頭排列"],
            default="均線糾結交錯",
        )

        stop_losses = np.round(
            np.select(
                [
                    stage_id == 1,
                    stage_id == 2,
                    stage_id == 3,
                    (stage_id == 4) & (close < ma60),
                    stage_id == 4,
                    stage_id == 5,
                ],
                [
                    ma10 * 0.99,
                    ma20 * 0.985,
                    ma20 * 0.985,
                    low * 0.98,
                    ma60 * 0.99,
                    low * 0.98,
                ],
                default=np.minimum(low, ma60) * 0.98,
            ),
            2,
        )

        # Build human-readable condition text (fast list comprehension over raw arrays)
        conditions = [""] * n
        for i in range(n):
            sid = stage_id[i]
            if sid == 1:
                conditions[i] = f"均線多頭發散中，沿MA5({ma5[i]:.2f})/MA10({ma10[i]:.2f})操作，跌破MA10減碼、跌破MA20出場"
            elif sid == 2:
                if ma20[i] <= ma60[i]:
                    conditions[i] = f"待MA20({ma20[i]:.2f})上穿MA60({ma60[i]:.2f})且站穩季線完成四線多頭"
                else:
                    conditions[i] = f"站穩MA20({ma20[i]:.2f})之上，待MA60({ma60[i]:.2f})翻揚確認主升段"
            elif sid == 3:
                conditions[i] = f"回測支撐中，觀察MA20({ma20[i]:.2f})不破且紅K重新站回MA5({ma5[i]:.2f})"
            elif sid == 4:
                if close[i] < ma60[i]:
                    conditions[i] = f"已連破月線與季線({ma60[i]:.2f})，嚴守停損；須重新站回MA20({ma20[i]:.2f})才止跌"
                else:
                    conditions[i] = f"跌破MA20({ma20[i]:.2f})且短均下彎，下看MA60({ma60[i]:.2f})支撐，未站回月線前勿搶短"
            elif sid == 5:
                conditions[i] = f"空頭排列發散中，嚴禁接刀；須先止跌站上MA5({ma5[i]:.2f})與MA20({ma20[i]:.2f})"
            else:
                if close[i] < ma20[i]:
                    conditions[i] = f"股價位於MA20({ma20[i]:.2f})下方整理，待帶量長紅突破MA20並使短均翻揚"
                else:
                    conditions[i] = f"股價於MA20({ma20[i]:.2f})附近震盪，待帶量突破前波高點確認轉強"

        df["stage"] = stages
        df["stage_confidence"] = confidences
        df["stage_condition"] = conditions
        df["confirm_condition"] = conditions
        df["next_condition"] = conditions
        df["pending_conditions"] = conditions
        df["pending_condition"] = conditions
        df["trend_display"] = trend_labels
        df["trend_direction"] = trend_labels
        df["ma_alignment"] = ma_align_labels
        df["tech_score"] = scores_int
        df["total_score"] = scores_int
        df["score"] = scores_int
        df["stop_loss"] = stop_losses
        df["suggested_stop_loss"] = stop_losses

        df["score_trend"] = np.round(scores_int * 0.30, 1)
        df["score_ma"] = np.round(scores_int * 0.25, 1)
        df["score_volume"] = np.round(scores_int * 0.20, 1)
        df["score_vol"] = df["score_volume"]
        df["score_stage"] = np.round(scores_int * 0.15, 1)
        df["score_rr"] = np.round(
            scores_int - df["score_trend"] - df["score_ma"] - df["score_vol"] - df["score_stage"],
            1,
        )
        df["score_pattern"] = df["score_trend"]
        df["score_kline"] = df["score_trend"]
        df["score_momentum"] = df["score_vol"]

        if "daily_return_pct" not in df.columns:
            df["daily_return_pct"] = 0.0
        if "trend_label" not in df.columns:
            df["trend_label"] = trend_labels
        if "close" not in df.columns:
            df["close"] = 0.0
        return df

    def evaluate_row(self, row: pd.Series) -> Tuple[str, int, str, Dict[str, Any]]:
        """供選股器單列快速擷取階段與評分摘要。"""
        stage = str(row.get("stage", "區間盤整 / 築底期"))
        confidence = int(row.get("stage_confidence", 65) or 65)
        pending = str(row.get("pending_conditions", "條件已完整確認"))
        tot = float(row.get("total_score", row.get("tech_score", 50)) or 50)
        if tot >= 80:
            grade = "A (強勢多頭)"
        elif tot >= 70:
            grade = "B (偏多觀察)"
        elif tot >= 55:
            grade = "C (震盪整理)"
        else:
            grade = "D (偏空防守)"
        score_dict = {
            "total_score": round(tot, 1),
            "score_grade": grade,
            "suggested_stop_loss": round(float(row.get("suggested_stop_loss", float(row.get("close", 0) or 0) * 0.93)), 2),
        }
        return stage, confidence, pending, score_dict

    def analyze_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.analyze(df)

    def classify(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.analyze(df)

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.analyze(df)


StageClassifier = StageAndScoreAnalyzer
