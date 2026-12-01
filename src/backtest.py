import math
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

try:
    from config.settings import MARKET_PARAMS
except ImportError:
    MARKET_PARAMS = {
        "fee_rate": 0.001425,
        "fee_discount": 0.6,
        "min_fee": 20.0,
        "tax_rate_stock": 0.003,
        "tax_rate_etf": 0.001,
        "slippage": 0.001,
        "limit_up_pct": 0.10,
        "limit_down_pct": 0.10,
    }

from src.strategy import JHStrategyEngine, StrategyConfig


@dataclass
class BacktestResult:
    stock_id: str
    strategy_name: str
    initial_capital: float
    final_equity: float
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    buy_hold_curve: pd.Series


class TaiwanBacktestEngine:
    def __init__(
        self,
        initial_capital: float = 1_000_000.0,
        strategy_config: Optional[StrategyConfig] = None,
        market_params: dict = None,
        allow_odd_lot: bool = True,
    ):
        self.initial_capital = float(initial_capital)
        self.cfg = strategy_config if strategy_config is not None else StrategyConfig()
        self.strategy_engine = JHStrategyEngine(self.cfg)
        self.mp = {**MARKET_PARAMS, **(market_params or {})}
        self.allow_odd_lot = allow_odd_lot

    def _calc_buy_fee(self, amount: float) -> float:
        if amount <= 0:
            return 0.0
        return max(float(self.mp["min_fee"]), math.floor(amount * self.mp["fee_rate"] * self.mp["fee_discount"]))

    def _calc_sell_cost(self, amount: float, is_etf: bool = False) -> float:
        if amount <= 0:
            return 0.0
        fee = max(float(self.mp["min_fee"]), math.floor(amount * self.mp["fee_rate"] * self.mp["fee_discount"]))
        tax = math.floor(amount * (self.mp["tax_rate_etf"] if is_etf else self.mp["tax_rate_stock"]))
        return fee + tax

    def _is_limit_locked_scalar(
        self, o: float, h: float, l: float, c: float, raw_c: float, prev_raw_close: float
    ) -> str:
        if prev_raw_close <= 0 or math.isnan(prev_raw_close):
            return "NORMAL"
        if not (o == h == l == c):
            return "NORMAL"
        pct_chg = (raw_c - prev_raw_close) / prev_raw_close
        if pct_chg >= (self.mp["limit_up_pct"] - 0.005):
            return "LIMIT_UP"
        if pct_chg <= -(self.mp["limit_down_pct"] - 0.005):
            return "LIMIT_DOWN"
        return "NORMAL"

    def _buy_shares_by_budget(self, budget: float, available_cash: float, exec_price: float) -> int:
        usable = min(float(budget), float(available_cash))
        if usable <= 0 or exec_price <= 0:
            return 0
        unit = 1 if self.allow_odd_lot else 1000
        shares = int(usable // exec_price) if self.allow_odd_lot else (int(usable // exec_price) // 1000) * 1000
        while shares > 0:
            gross = shares * exec_price
            if gross + self._calc_buy_fee(gross) <= available_cash + 1e-6:
                break
            shares -= unit
        return max(0, shares)

    def _empty_result(self, stock_id: str, strategy_name: str) -> BacktestResult:
        eq_df = pd.DataFrame(columns=["cash", "position_value", "total_equity", "shares", "cum_max", "drawdown_pct"])
        return BacktestResult(
            stock_id=stock_id,
            strategy_name=strategy_name,
            initial_capital=self.initial_capital,
            final_equity=self.initial_capital,
            equity_curve=eq_df,
            trades=pd.DataFrame(),
            buy_hold_curve=pd.Series(dtype=float),
        )

    def run(self, df: pd.DataFrame, stock_id: str = "UNKNOWN") -> BacktestResult:
        if str(getattr(self.cfg, "position_mode", "single") or "single") == "arami_352":
            return self._run_arami_352(df, stock_id=stock_id)
        return self._run_single(df, stock_id=stock_id)

    def _run_single(self, df: pd.DataFrame, stock_id: str = "UNKNOWN") -> BacktestResult:
        if df is None or df.empty:
            return self._empty_result(stock_id, self.cfg.entry_type)

        data = self.strategy_engine.apply_signals(df)
        n = len(data)
        if n == 0:
            return self._empty_result(stock_id, self.cfg.entry_type)

        is_etf = str(stock_id).startswith("00")
        slippage = float(self.mp["slippage"])
        use_bbb = bool(getattr(self.cfg, "use_bar_by_bar", False))
        bbb_trig = float(getattr(self.cfg, "bar_by_bar_trigger_pct", 0.12) or 0.12)
        bbb_lb = max(1, int(getattr(self.cfg, "bar_by_bar_lookback", 1) or 1))
        fixed_sl = self.cfg.fixed_stop_loss_pct
        atr_mult = self.cfg.atr_trailing_mult

        # Pre-extract NumPy arrays to eliminate pandas .iloc overhead inside hot loop
        dates = data.index
        opens = data["open"].to_numpy(dtype=float)
        highs = data["high"].to_numpy(dtype=float)
        lows = data["low"].to_numpy(dtype=float)
        closes = data["close"].to_numpy(dtype=float)
        raw_closes = (data["raw_close"] if "raw_close" in data.columns else data["close"]).to_numpy(dtype=float)
        atrs = data["atr"].to_numpy(dtype=float) if "atr" in data.columns else np.zeros(n, dtype=float)
        entry_sigs = data["entry_signal"].fillna(False).to_numpy(dtype=bool)
        entry_reasons = data["entry_reason"].astype(str).to_numpy()
        init_stops = pd.to_numeric(data["init_stop_price"], errors="coerce").to_numpy(dtype=float)
        tech_exits = data["tech_exit_signal"].fillna(False).to_numpy(dtype=bool)
        tech_exit_reasons = data["tech_exit_reason"].astype(str).to_numpy()

        cash = self.initial_capital
        shares = 0
        entry_price = 0.0
        entry_date = None
        signal_date = None
        entry_reason = ""
        highest_since_entry = 0.0
        entry_atr = 0.0
        entry_cost_total = 0.0
        bbb_on = False
        bbb_stop = 0.0
        pending_order: Optional[Dict] = None

        cash_arr = np.empty(n, dtype=float)
        pos_val_arr = np.empty(n, dtype=float)
        tot_eq_arr = np.empty(n, dtype=float)
        sh_arr = np.empty(n, dtype=int)
        trade_records = []

        for i in range(n):
            curr_date = dates[i]
            o_i, h_i, l_i, c_i, rc_i = opens[i], highs[i], lows[i], closes[i], raw_closes[i]
            prev_rc = raw_closes[i - 1] if i > 0 else rc_i
            lock = self._is_limit_locked_scalar(o_i, h_i, l_i, c_i, rc_i, prev_rc)

            if pending_order is not None:
                if pending_order["action"] == "BUY" and shares == 0:
                    if lock != "LIMIT_UP" and o_i > 0:
                        exec_p = o_i * (1.0 + slippage)
                        stop_ref = pending_order["stop_price"]
                        if math.isnan(stop_ref) or stop_ref >= exec_p:
                            stop_ref = exec_p * (1.0 - (fixed_sl or 0.07))
                        sz = self.strategy_engine.calculate_position_size(cash, exec_p, stop_ref, self.allow_odd_lot)
                        t_sh = sz["shares"]
                        unit = 1 if self.allow_odd_lot else 1000
                        while t_sh > 0 and (t_sh * exec_p + self._calc_buy_fee(t_sh * exec_p) > cash):
                            t_sh -= unit
                        if t_sh > 0:
                            gross = t_sh * exec_p
                            fee = self._calc_buy_fee(gross)
                            cash -= (gross + fee)
                            shares, entry_price, entry_date = t_sh, exec_p, curr_date
                            signal_date = pending_order.get("signal_date", curr_date)
                            entry_reason = pending_order["reason"]
                            entry_atr = pending_order["atr"]
                            entry_cost_total = gross + fee
                            highest_since_entry = max(exec_p, h_i)
                            bbb_on, bbb_stop = False, 0.0
                    pending_order = None
                elif pending_order["action"] == "SELL" and shares > 0 and lock != "LIMIT_DOWN" and o_i > 0:
                    exec_p = o_i * (1.0 - slippage)
                    gross_p = shares * exec_p
                    net_p = gross_p - self._calc_sell_cost(gross_p, is_etf=is_etf)
                    pnl = net_p - entry_cost_total
                    trade_records.append({
                        "stock_id": stock_id,
                        "signal_date": (signal_date or entry_date).strftime("%Y-%m-%d"),
                        "entry_date": entry_date.strftime("%Y-%m-%d"),
                        "entry_price": round(entry_price, 2),
                        "entry_reason": entry_reason,
                        "exit_date": curr_date.strftime("%Y-%m-%d"),
                        "exit_price": round(exec_p, 2),
                        "exit_reason": pending_order["reason"],
                        "shares": shares,
                        "hold_days": (curr_date - entry_date).days,
                        "net_pnl": round(pnl, 0),
                        "return_pct": round((pnl / entry_cost_total) * 100.0, 2) if entry_cost_total > 0 else 0.0,
                        "狀態": "✅ 已平倉",
                    })
                    cash += net_p
                    shares, entry_price, entry_date, signal_date, highest_since_entry, pending_order = 0, 0.0, None, None, 0.0, None

            if shares > 0:
                if h_i > highest_since_entry:
                    highest_since_entry = h_i
                if pending_order is None or pending_order["action"] != "SELL":
                    ex_trig, ex_rsn = False, ""
                    if use_bbb:
                        if not bbb_on and entry_price > 0 and (c_i - entry_price) / entry_price >= bbb_trig:
                            bbb_on = True
                            bbb_stop = float(np.min(lows[max(0, i - bbb_lb + 1) : i + 1]))
                        if bbb_on:
                            if c_i < bbb_stop:
                                ex_trig = True
                                ex_rsn = f"Bar by Bar 移動停利：收盤({c_i:.2f})跌破防守低點({bbb_stop:.2f})"
                            else:
                                cur_lo = float(np.min(lows[max(0, i - bbb_lb + 1) : i + 1]))
                                if cur_lo > bbb_stop:
                                    bbb_stop = cur_lo
                    if not ex_trig and fixed_sl is not None and c_i <= entry_price * (1.0 - fixed_sl):
                        ex_trig = True
                        ex_rsn = f"風控停損：跌破固定停損線 (-{fixed_sl * 100:.1f}%)"
                    if not ex_trig and atr_mult is not None:
                        c_atr = atrs[i] if not math.isnan(atrs[i]) else entry_atr
                        if c_i <= highest_since_entry - (atr_mult * c_atr):
                            ex_trig = True
                            ex_rsn = f"移動停利：自高點回落超過 {atr_mult}x ATR"
                    if not ex_trig and tech_exits[i]:
                        ex_trig = True
                        ex_rsn = tech_exit_reasons[i]
                    if ex_trig:
                        pending_order = {"action": "SELL", "reason": ex_rsn}
            elif i < n - 1 and entry_sigs[i]:
                pending_order = {
                    "action": "BUY",
                    "signal_date": curr_date,
                    "reason": entry_reasons[i],
                    "stop_price": init_stops[i],
                    "atr": atrs[i] if not math.isnan(atrs[i]) else 0.0,
                }

            pv = shares * c_i
            cash_arr[i] = cash
            pos_val_arr[i] = pv
            tot_eq_arr[i] = cash + pv
            sh_arr[i] = shares

        if shares > 0 and entry_date is not None:
            ldt = dates[-1]
            lc = float(closes[-1])
            mv = shares * lc
            upnl = (mv - self._calc_sell_cost(mv, is_etf=is_etf)) - entry_cost_total
            trade_records.append({
                "stock_id": stock_id,
                "signal_date": (signal_date or entry_date).strftime("%Y-%m-%d"),
                "entry_date": entry_date.strftime("%Y-%m-%d"),
                "entry_price": round(entry_price, 2),
                "entry_reason": entry_reason,
                "exit_date": ldt.strftime("%Y-%m-%d"),
                "exit_price": round(lc, 2),
                "exit_reason": "📌 持倉中（最新收盤浮動損益）",
                "shares": shares,
                "hold_days": (ldt - entry_date).days,
                "net_pnl": round(upnl, 0),
                "return_pct": round((upnl / entry_cost_total) * 100.0, 2) if entry_cost_total > 0 else 0.0,
                "狀態": "📌 持倉中(未平倉)",
            })

        eq_df = pd.DataFrame(
            {"cash": cash_arr, "position_value": pos_val_arr, "total_equity": tot_eq_arr, "shares": sh_arr},
            index=dates,
        )
        eq_df.index.name = "date"
        eq_df["cum_max"] = eq_df["total_equity"].cummax()
        eq_df["drawdown_pct"] = (eq_df["total_equity"] - eq_df["cum_max"]) / eq_df["cum_max"].replace(0, np.nan) * 100.0
        first_open = opens[0] if opens[0] > 0 else (closes[0] if closes[0] > 0 else 1.0)
        bh_curve = data["close"] * (self.initial_capital / first_open)
        return BacktestResult(
            stock_id,
            self.cfg.entry_type,
            self.initial_capital,
            float(tot_eq_arr[-1]),
            eq_df,
            pd.DataFrame(trade_records),
            bh_curve,
        )

    def _run_arami_352(self, df: pd.DataFrame, stock_id: str = "UNKNOWN") -> BacktestResult:
        strat_label = f"{self.cfg.entry_type} [阿魯米3:5:2+BarByBar]"
        if df is None or df.empty:
            return self._empty_result(stock_id, strat_label)

        data = self.strategy_engine.apply_signals(df)
        n = len(data)
        if n == 0:
            return self._empty_result(stock_id, strat_label)

        is_etf = str(stock_id).startswith("00")
        slippage = float(self.mp["slippage"])
        bbb_trig = float(getattr(self.cfg, "bar_by_bar_trigger_pct", 0.12) or 0.12)
        bbb_lb = max(1, int(getattr(self.cfg, "bar_by_bar_lookback", 1) or 1))
        sl_pct = float(self.cfg.fixed_stop_loss_pct or 0.07)

        dates = data.index
        opens = data["open"].to_numpy(dtype=float)
        highs = data["high"].to_numpy(dtype=float)
        lows = data["low"].to_numpy(dtype=float)
        closes = data["close"].to_numpy(dtype=float)
        raw_closes = (data["raw_close"] if "raw_close" in data.columns else data["close"]).to_numpy(dtype=float)
        ma5s = pd.to_numeric(data["ma5"], errors="coerce").fillna(data["close"]).to_numpy(dtype=float) if "ma5" in data.columns else closes
        ma10s = pd.to_numeric(data["ma10"], errors="coerce").fillna(data["close"]).to_numpy(dtype=float) if "ma10" in data.columns else closes
        ma20s = pd.to_numeric(data["ma20"], errors="coerce").fillna(data["close"]).to_numpy(dtype=float) if "ma20" in data.columns else closes
        ma60s = pd.to_numeric(data["ma60"], errors="coerce").fillna(data["close"]).to_numpy(dtype=float) if "ma60" in data.columns else closes
        vol_ratios = pd.to_numeric(data["vol_ratio_20"], errors="coerce").fillna(1.0).to_numpy(dtype=float) if "vol_ratio_20" in data.columns else np.ones(n, dtype=float)
        entry_sigs = data["entry_signal"].fillna(False).to_numpy(dtype=bool)
        entry_reasons = data["entry_reason"].astype(str).to_numpy()
        init_stops = pd.to_numeric(data["init_stop_price"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        tech_exits = data["tech_exit_signal"].fillna(False).to_numpy(dtype=bool)
        tech_exit_reasons = data["tech_exit_reason"].astype(str).to_numpy()

        cash, budget, stage = self.initial_capital, 0.0, 0
        c_sh, c_cost, g_sh, g_cost = 0, 0.0, 0, 0.0
        f_edate, f_sdate, notes = None, None, []
        c_stop, g_stop, bbb_on, bbb_stop = 0.0, 0.0, False, 0.0
        pending: Optional[Dict] = None

        cash_arr = np.empty(n, dtype=float)
        pos_val_arr = np.empty(n, dtype=float)
        tot_eq_arr = np.empty(n, dtype=float)
        sh_arr = np.empty(n, dtype=int)
        tr_recs = []

        for i in range(n):
            cdt = dates[i]
            o_i, h_i, l_i, c_i, rc_i = opens[i], highs[i], lows[i], closes[i], raw_closes[i]
            prev_rc = raw_closes[i - 1] if i > 0 else rc_i
            lock = self._is_limit_locked_scalar(o_i, h_i, l_i, c_i, rc_i, prev_rc)

            if pending is not None:
                act = pending["action"]
                if act == "BUY_TRIAL" and stage == 0 and lock != "LIMIT_UP" and o_i > 0:
                    ep = o_i * (1.0 + slippage)
                    budget = cash
                    sh = self._buy_shares_by_budget(budget * 0.30, cash, ep)
                    if sh > 0:
                        gross = sh * ep
                        fee = self._calc_buy_fee(gross)
                        cash -= (gross + fee)
                        c_sh, c_cost, stage, f_edate = sh, gross + fee, 1, cdt
                        f_sdate = pending.get("signal_date", cdt)
                        notes = [f"試30%@{ep:.2f}({pending['reason']})"]
                        sref = float(pending.get("stop_price", 0) or 0)
                        c_stop = max(ep * (1.0 - sl_pct), min(sref, ep * 0.965)) if (0 < sref < ep) else ep * (1.0 - sl_pct)
                        bbb_on, bbb_stop = False, 0.0
                    pending = None
                elif act == "BUY_MAIN" and stage == 1 and c_sh > 0 and lock != "LIMIT_UP" and o_i > 0:
                    ep = o_i * (1.0 + slippage)
                    sh = self._buy_shares_by_budget(budget * 0.50, cash, ep)
                    if sh > 0:
                        gross = sh * ep
                        fee = self._calc_buy_fee(gross)
                        cash -= (gross + fee)
                        c_sh += sh
                        c_cost += (gross + fee)
                        stage = 2
                        notes.append(f"主50%@{ep:.2f}")
                        c_stop = max(c_stop, (c_cost / c_sh) * (1.0 - sl_pct * 0.65))
                    pending = None
                elif act == "BUY_GUERRILLA" and stage == 2 and c_sh > 0 and lock != "LIMIT_UP" and o_i > 0:
                    ep = o_i * (1.0 + slippage)
                    sh = self._buy_shares_by_budget(budget * 0.20, cash, ep)
                    if sh > 0:
                        gross = sh * ep
                        fee = self._calc_buy_fee(gross)
                        cash -= (gross + fee)
                        g_sh, g_cost, stage = sh, gross + fee, 3
                        notes.append(f"游20%@{ep:.2f}")
                        g_stop = max(ep * 0.95, min(float(pending.get("g_stop", ep * 0.96)), ep * 0.985))
                    pending = None
                elif act == "SELL_GUERRILLA" and g_sh > 0 and lock != "LIMIT_DOWN" and o_i > 0:
                    ep = o_i * (1.0 - slippage)
                    gp = g_sh * ep
                    net_p = gp - self._calc_sell_cost(gp, is_etf=is_etf)
                    pnl = net_p - g_cost
                    tr_recs.append({
                        "stock_id": stock_id,
                        "signal_date": (f_sdate or cdt).strftime("%Y-%m-%d"),
                        "entry_date": (f_edate or cdt).strftime("%Y-%m-%d"),
                        "entry_price": round(g_cost / g_sh, 2),
                        "entry_reason": "3:5:2 游擊隊(20%)獨立部位",
                        "exit_date": cdt.strftime("%Y-%m-%d"),
                        "exit_price": round(ep, 2),
                        "exit_reason": pending["reason"],
                        "shares": g_sh,
                        "hold_days": (cdt - f_edate).days if f_edate else 1,
                        "net_pnl": round(pnl, 0),
                        "return_pct": round((pnl / g_cost) * 100.0, 2) if g_cost > 0 else 0.0,
                        "狀態": "✅ 游擊先撤(主力續抱)",
                    })
                    cash += net_p
                    notes.append("游20%先撤(核心80%續抱)")
                    g_sh, g_cost, stage, pending = 0, 0.0, 2, None
                elif act == "SELL_ALL" and (c_sh + g_sh) > 0 and lock != "LIMIT_DOWN" and o_i > 0:
                    t_sh, t_cost = c_sh + g_sh, c_cost + g_cost
                    ep = o_i * (1.0 - slippage)
                    gp = t_sh * ep
                    net_p = gp - self._calc_sell_cost(gp, is_etf=is_etf)
                    pnl = net_p - t_cost
                    tr_recs.append({
                        "stock_id": stock_id,
                        "signal_date": (f_sdate or cdt).strftime("%Y-%m-%d"),
                        "entry_date": (f_edate or cdt).strftime("%Y-%m-%d"),
                        "entry_price": round(t_cost / t_sh, 2),
                        "entry_reason": " → ".join(notes),
                        "exit_date": cdt.strftime("%Y-%m-%d"),
                        "exit_price": round(ep, 2),
                        "exit_reason": pending["reason"],
                        "shares": t_sh,
                        "hold_days": (cdt - f_edate).days if f_edate else 1,
                        "net_pnl": round(pnl, 0),
                        "return_pct": round((pnl / t_cost) * 100.0, 2) if t_cost > 0 else 0.0,
                        "狀態": "✅ 已平倉",
                    })
                    cash += net_p
                    c_sh, c_cost, g_sh, g_cost, stage = 0, 0.0, 0, 0.0, 0
                    f_edate, f_sdate, notes, bbb_on, bbb_stop, pending = None, None, [], False, 0.0, None
                elif act in ("BUY_TRIAL", "BUY_MAIN", "BUY_GUERRILLA"):
                    pending = None

            t_sh_now = c_sh + g_sh
            if t_sh_now > 0 and i < n - 1:
                m5, m10, m20, m60 = ma5s[i], ma10s[i], ma20s[i], ma60s[i]
                avg_c = (c_cost + g_cost) / t_sh_now
                if stage >= 2 and c_sh > 0 and avg_c > 0 and (c_i - avg_c) / avg_c >= 0.05:
                    c_stop = max(c_stop, (c_cost / c_sh) * 1.005)
                if not bbb_on and avg_c > 0 and (c_i - avg_c) / avg_c >= bbb_trig:
                    bbb_on = True
                    bbb_stop = float(np.min(lows[max(0, i - bbb_lb + 1) : i + 1]))
                if pending is None:
                    if bbb_on:
                        if c_i < bbb_stop:
                            pending = {"action": "SELL_ALL", "reason": f"Bar by Bar 移動停利（收 {c_i:.2f} < {bbb_stop:.2f}）"}
                        else:
                            cur_lo = float(np.min(lows[max(0, i - bbb_lb + 1) : i + 1]))
                            if cur_lo > bbb_stop:
                                bbb_stop = cur_lo
                    if pending is None:
                        if c_i <= c_stop:
                            is_be = stage >= 2 and c_sh > 0 and c_stop >= (c_cost / c_sh)
                            sl_lbl = "保本停損鎖" if is_be else ("主力風險縮減停損" if stage >= 2 else "試單停損")
                            pending = {"action": "SELL_ALL", "reason": f"3:5:2 {sl_lbl}觸發（收 {c_i:.2f} <= {c_stop:.2f}）"}
                        elif tech_exits[i]:
                            pending = {"action": "SELL_ALL", "reason": tech_exit_reasons[i] or "技術出場：跌破MA20"}
                    if pending is None and stage == 3 and g_sh > 0 and c_i < g_stop:
                        pending = {"action": "SELL_GUERRILLA", "reason": f"游擊隊(20%)獨立停損撤退（收 {c_i:.2f} < {g_stop:.2f}）"}
                    if pending is None and not bbb_on:
                        p10_hi = float(np.max(highs[max(0, i - 10) : i])) if i >= 1 else h_i
                        if stage == 1 and c_i > avg_c * 1.012 and c_i > m20 and m5 >= m10 and (entry_sigs[i] or (c_i > p10_hi and c_i > o_i)):
                            pending = {"action": "BUY_MAIN"}
                        elif stage == 2 and (m5 > m10 > m20 > m60) and c_i > avg_c * 1.05 and c_i > o_i and vol_ratios[i] >= 1.15:
                            pending = {"action": "BUY_GUERRILLA", "g_stop": l_i * 0.995}
            elif t_sh_now == 0 and i < n - 1 and entry_sigs[i]:
                pending = {
                    "action": "BUY_TRIAL",
                    "signal_date": cdt,
                    "reason": entry_reasons[i] or "策略進場",
                    "stop_price": init_stops[i],
                }

            t_eod = c_sh + g_sh
            pv = t_eod * c_i
            cash_arr[i] = cash
            pos_val_arr[i] = pv
            tot_eq_arr[i] = cash + pv
            sh_arr[i] = t_eod

        t_fin = c_sh + g_sh
        if t_fin > 0 and f_edate is not None:
            ldt = dates[-1]
            lc = float(closes[-1])
            t_cost_f = c_cost + g_cost
            mv = t_fin * lc
            upnl = (mv - self._calc_sell_cost(mv, is_etf=is_etf)) - t_cost_f
            mtag = "Bar by Bar防守中" if bbb_on else f"階段{stage}/3持倉中"
            tr_recs.append({
                "stock_id": stock_id,
                "signal_date": (f_sdate or f_edate).strftime("%Y-%m-%d"),
                "entry_date": f_edate.strftime("%Y-%m-%d"),
                "entry_price": round(t_cost_f / t_fin, 2),
                "entry_reason": " → ".join(notes),
                "exit_date": ldt.strftime("%Y-%m-%d"),
                "exit_price": round(lc, 2),
                "exit_reason": f"📌 {mtag}（最新收盤浮動損益）",
                "shares": t_fin,
                "hold_days": (ldt - f_edate).days,
                "net_pnl": round(upnl, 0),
                "return_pct": round((upnl / t_cost_f) * 100.0, 2) if t_cost_f > 0 else 0.0,
                "狀態": f"📌 {mtag}",
            })

        eq_df = pd.DataFrame(
            {"cash": cash_arr, "position_value": pos_val_arr, "total_equity": tot_eq_arr, "shares": sh_arr},
            index=dates,
        )
        eq_df.index.name = "date"
        eq_df["cum_max"] = eq_df["total_equity"].cummax()
        eq_df["drawdown_pct"] = (eq_df["total_equity"] - eq_df["cum_max"]) / eq_df["cum_max"].replace(0, np.nan) * 100.0
        first_open = opens[0] if opens[0] > 0 else (closes[0] if closes[0] > 0 else 1.0)
        bh_curve = data["close"] * (self.initial_capital / first_open)
        return BacktestResult(
            stock_id,
            strat_label,
            self.initial_capital,
            float(tot_eq_arr[-1]),
            eq_df,
            pd.DataFrame(tr_recs),
            bh_curve,
        )
