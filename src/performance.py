from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.backtest import BacktestResult


class PerformanceAnalyzer:
    @staticmethod
    def evaluate(
        bt_result: BacktestResult,
        benchmark_series: Optional[pd.Series] = None,
        risk_free_rate: float = 0.015,
    ) -> Dict[str, Any]:
        eq_df = bt_result.equity_curve
        trades = bt_result.trades
        init_cap = float(bt_result.initial_capital or 1.0)
        final_eq = float(bt_result.final_equity or init_cap)

        total_return_pct = ((final_eq - init_cap) / init_cap) * 100.0
        if eq_df is not None and len(eq_df) >= 2:
            total_days = max(1, (eq_df.index[-1] - eq_df.index[0]).days)
            mdd_pct = float(eq_df["drawdown_pct"].min()) if "drawdown_pct" in eq_df.columns else 0.0
            daily_returns = eq_df["total_equity"].pct_change().dropna()
        else:
            total_days = 1
            mdd_pct = 0.0
            daily_returns = pd.Series(dtype=float)

        years = total_days / 365.25
        if final_eq > 0 and years > 0:
            cagr_pct = ((final_eq / init_cap) ** (1.0 / years) - 1.0) * 100.0
        else:
            cagr_pct = -100.0

        if len(daily_returns) > 1 and daily_returns.std() > 0:
            excess_daily = daily_returns - (risk_free_rate / 252.0)
            sharpe_ratio = float(np.sqrt(252.0) * (excess_daily.mean() / daily_returns.std()))
        else:
            sharpe_ratio = 0.0

        num_trades = len(trades) if trades is not None else 0
        if num_trades > 0:
            wins = trades[trades["net_pnl"] > 0]
            losses = trades[trades["net_pnl"] <= 0]

            win_rate_pct = (len(wins) / num_trades) * 100.0
            avg_win_pct = float(wins["return_pct"].mean()) if len(wins) > 0 else 0.0
            avg_win_amt = float(wins["net_pnl"].mean()) if len(wins) > 0 else 0.0
            avg_loss_pct = float(losses["return_pct"].mean()) if len(losses) > 0 else 0.0
            avg_loss_amt = float(losses["net_pnl"].mean()) if len(losses) > 0 else 0.0

            payoff_ratio = (avg_win_amt / abs(avg_loss_amt)) if avg_loss_amt < 0 else (999.0 if avg_win_amt > 0 else 0.0)
            gross_profit = float(wins["net_pnl"].sum()) if len(wins) > 0 else 0.0
            gross_loss = abs(float(losses["net_pnl"].sum())) if len(losses) > 0 else 0.0
            profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (999.0 if gross_profit > 0 else 0.0)

            avg_hold_days = float(trades["hold_days"].mean())
            trades_per_year = num_trades / max(0.1, years)

            is_loss = (trades["net_pnl"] <= 0).to_numpy(dtype=bool)
            max_consec_losses = 0
            curr_streak = 0
            for flag in is_loss:
                if flag:
                    curr_streak += 1
                    if curr_streak > max_consec_losses:
                        max_consec_losses = curr_streak
                else:
                    curr_streak = 0
        else:
            win_rate_pct = avg_win_pct = avg_loss_pct = 0.0
            payoff_ratio = profit_factor = avg_hold_days = trades_per_year = 0.0
            max_consec_losses = 0

        if bt_result.buy_hold_curve is not None and len(bt_result.buy_hold_curve) >= 2 and float(bt_result.buy_hold_curve.iloc[0]) > 0:
            bh_start = float(bt_result.buy_hold_curve.iloc[0])
            bh_end = float(bt_result.buy_hold_curve.iloc[-1])
            bh_return_pct = ((bh_end - bh_start) / bh_start) * 100.0
        else:
            bh_return_pct = 0.0

        market_return_pct = np.nan
        if benchmark_series is not None and not benchmark_series.empty and eq_df is not None and not eq_df.empty:
            aligned_bench = benchmark_series.reindex(eq_df.index).ffill().bfill()
            if len(aligned_bench) > 1 and pd.notna(aligned_bench.iloc[0]) and float(aligned_bench.iloc[0]) > 0:
                market_return_pct = ((float(aligned_bench.iloc[-1]) - float(aligned_bench.iloc[0])) / float(aligned_bench.iloc[0])) * 100.0

        return {
            "股票代號": bt_result.stock_id,
            "策略名稱": bt_result.strategy_name,
            "總交易次數": int(num_trades),
            "總報酬率(%)": round(total_return_pct, 2),
            "年化報酬率_CAGR(%)": round(cagr_pct, 2),
            "勝率(%)": round(win_rate_pct, 2),
            "平均獲利(%)": round(avg_win_pct, 2),
            "平均虧損(%)": round(avg_loss_pct, 2),
            "盈虧比": round(payoff_ratio, 2),
            "Profit_Factor": round(profit_factor, 2),
            "最大回撤_MDD(%)": round(mdd_pct, 2),
            "Sharpe_Ratio": round(sharpe_ratio, 2),
            "平均持有天數": round(avg_hold_days, 1),
            "每年交易次數": round(trades_per_year, 1),
            "最大連虧次數": int(max_consec_losses),
            "買進持有報酬(%)": round(bh_return_pct, 2),
            "大盤基準_006208報酬(%)": round(market_return_pct, 2) if not np.isnan(market_return_pct) else "N/A",
        }
