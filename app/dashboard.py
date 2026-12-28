import concurrent.futures as _cf
import copy
import dataclasses
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from requests.adapters import HTTPAdapter
import streamlit as st
import streamlit.components.v1 as components

from app import _tm_core as _tm
from app import screener_ext as _sext
from app.data_manager import (
    BLUE_CHIP_POOL,
    DATA_IO_LOCK,
    DEFAULT_WATCHLIST,
    DELISTED_IDS,
    load_watchlist as _dm_load_watchlist,
    quick_cache_vol_ok,
    save_watchlist as _dm_save_watchlist,
)
from src.backtest import TaiwanBacktestEngine
from src.data import TaiwanStockDataManager
from src.indicators import MovingAverageAnalyzer
from src.performance import PerformanceAnalyzer
from src.stage import StageAndScoreAnalyzer
from src.strategy import JHStrategyEngine, StrategyConfig
from src.trend import TrendAnalyzer
from src.volume import VolumeAnalyzer

st.set_page_config(
    page_title="朱家泓技術分析量化系統 | JH Quant",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

_tm.sync_cutoff_from_session()

_TZ_TW = timezone(timedelta(hours=8))
_HTTP_SESSION = requests.Session()
_HTTP_SESSION.headers.update({"User-Agent": "Mozilla/5.0"})
_ADAPTER = HTTPAdapter(pool_connections=16, pool_maxsize=32)
_HTTP_SESSION.mount("https://", _ADAPTER)
_HTTP_SESSION.mount("http://", _ADAPTER)


# ==========================================
# 資料前處理、還原分割與行情補齊
# ==========================================
def _auto_adjust_splits(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    偵測分割／反分割缺口並以獨立陣列副本「單次」還原分割前 OHLC（與成交量），
    確保還原後每根 K 棒維持標準高低開收結構（low <= open/close <= high），與一般看盤軟體一致。
    """
    if not isinstance(df, pd.DataFrame) or df.empty or len(df) < 2:
        return df, []
    df = df.copy()
    cmap = {c.lower(): c for c in df.columns}
    if not all(k in cmap for k in ("open", "high", "low", "close")):
        return df, []
    oc, hc, lc, cc = cmap["open"], cmap["high"], cmap["low"], cmap["close"]
    vc = cmap.get("volume")

    # 明確使用 copy=True，避免 Pandas 2.x to_numpy() 回傳底層記憶體 View 導致二次重複縮放
    opens = pd.to_numeric(df[oc], errors="coerce").to_numpy(dtype=float, copy=True)
    highs = pd.to_numeric(df[hc], errors="coerce").to_numpy(dtype=float, copy=True)
    lows = pd.to_numeric(df[lc], errors="coerce").to_numpy(dtype=float, copy=True)
    closes = pd.to_numeric(df[cc], errors="coerce").to_numpy(dtype=float, copy=True)
    vols = pd.to_numeric(df[vc], errors="coerce").to_numpy(dtype=float, copy=True) if vc is not None else None

    notes: List[str] = []
    common_ratios = (0.1, 0.125, 0.2, 0.25, 1.0 / 3.0, 0.5, 2.0, 3.0, 4.0, 5.0, 10.0)
    adjusted = False

    for i in range(1, len(df)):
        pc, co, cc_i = closes[i - 1], opens[i], closes[i]
        if pc <= 0 or co <= 0 or cc_i <= 0 or math.isnan(pc) or math.isnan(co) or math.isnan(cc_i):
            continue
        r = co / pc
        r_close = cc_i / pc
        # 確認開盤與收盤同方向出現分割／反分割等級跳空，避免單筆開盤異常報價誤判
        if (r <= 0.65 and r_close <= 0.70) or (r >= 1.60 and r_close >= 1.50):
            snap = next((cr for cr in common_ratios if abs(r - cr) / cr <= 0.08), r)
            opens[:i] *= snap
            highs[:i] *= snap
            lows[:i] *= snap
            closes[:i] *= snap
            if vols is not None:
                vols[:i] /= snap
            adjusted = True
            notes.append(f"{str(df.index[i])[:10]}（前收 {pc:.2f} → 今開 {co:.2f}，還原係數 {snap:.4f}）")

    if adjusted:
        df[oc] = np.round(opens, 2)
        df[hc] = np.round(highs, 2)
        df[lc] = np.round(lows, 2)
        df[cc] = np.round(closes, 2)
        if vc is not None and vols is not None:
            df[vc] = np.round(vols, 2)
        for rk, arr in (("raw_open", df[oc]), ("raw_high", df[hc]), ("raw_low", df[lc]), ("raw_close", df[cc])):
            if rk in cmap:
                df[cmap[rk]] = arr
    return df, notes


def _fetch_yahoo_chart_bars(stock_id: str, m_type: str = "twse", range_str: str = "2mo") -> Dict[str, Tuple[float, float, float, float, float]]:
    suffixes = (".TW", ".TWO") if str(m_type).lower() == "twse" else (".TWO", ".TW")
    for sfx in suffixes:
        try:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{stock_id}{sfx}?range={range_str}&interval=1d"
            resp = _HTTP_SESSION.get(url, timeout=5.0)
            if resp.status_code != 200:
                continue
            res = (resp.json().get("chart", {}).get("result") or [None])[0]
            if not res or not res.get("timestamp"):
                continue
            q = (res.get("indicators", {}).get("quote") or [{}])[0]
            opens = q.get("open") or []
            highs = q.get("high") or []
            lows = q.get("low") or []
            closes = q.get("close") or []
            vols = q.get("volume") or []
            out: Dict[str, Tuple[float, float, float, float, float]] = {}
            for ix, ts in enumerate(res["timestamp"]):
                if ix < len(closes) and closes[ix] is not None and ix < len(opens) and opens[ix] is not None:
                    ds = datetime.fromtimestamp(ts, tz=_TZ_TW).strftime("%Y-%m-%d")
                    yo = float(opens[ix])
                    yc = float(closes[ix])
                    yh = float(highs[ix]) if ix < len(highs) and highs[ix] is not None else max(yo, yc)
                    yl = float(lows[ix]) if ix < len(lows) and lows[ix] is not None else min(yo, yc)
                    yv = float(vols[ix] or 0.0) if ix < len(vols) else 0.0
                    if yo > 0 and yh >= yl and yc > 0:
                        out[ds] = (yo, yh, yl, yc, yv)
            if out:
                return out
        except Exception:
            continue
    return {}


def _sync_latest_tw_bars(df: pd.DataFrame, stock_id: str, m_type: str = "twse") -> pd.DataFrame:
    if df is None or df.empty:
        return df
    cmap = {c.lower(): c for c in df.columns}
    if not all(k in cmap for k in ("open", "high", "low", "close")):
        return df

    now_tw = pd.Timestamp.now(tz="Asia/Taipei")
    try:
        last_dt = pd.to_datetime(df.index.max()).date()
        wd = now_tw.weekday()
        if wd == 5:
            expected_dt = (now_tw - pd.Timedelta(days=1)).date()
        elif wd == 6:
            expected_dt = (now_tw - pd.Timedelta(days=2)).date()
        elif now_tw.hour < 14:
            back = 3 if wd == 0 else 1
            expected_dt = (now_tw - pd.Timedelta(days=back)).date()
        else:
            expected_dt = now_tw.date()
        if last_dt >= expected_dt:
            return df
    except Exception:
        return df

    yms = [now_tw.strftime("%Y%m")]
    try:
        if last_dt.month != now_tw.month or now_tw.day <= 5:
            yms = sorted({(now_tw - pd.Timedelta(days=15)).strftime("%Y%m"), now_tw.strftime("%Y%m")})
    except Exception:
        pass

    recs: Dict[pd.Timestamp, Dict[str, float]] = {}

    def _pf(v) -> Optional[float]:
        s = str(v).replace(",", "").strip()
        if s in ("", "--", "-", "NaN", "None"):
            return None
        try:
            return float(s)
        except Exception:
            return None

    if m_type == "twse":
        for ym in yms:
            try:
                url = f"https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY?date={ym}01&stockNo={stock_id}&response=json"
                resp = _HTTP_SESSION.get(url, timeout=3.0)
                if resp.status_code != 200:
                    continue
                for row in resp.json().get("data") or []:
                    pts = str(row[0]).strip().split("/")
                    c = _pf(row[6]) if len(row) > 6 else None
                    if len(pts) == 3 and c:
                        dt = pd.Timestamp(f"{int(pts[0]) + 1911}-{int(pts[1]):02d}-{int(pts[2]):02d}")
                        vol_raw = _pf(row[1]) or 0.0
                        recs[dt] = {
                            "open": _pf(row[3]) or c,
                            "high": _pf(row[4]) or c,
                            "low": _pf(row[5]) or c,
                            "close": c,
                            "volume": vol_raw / 1000.0,
                        }
            except Exception:
                continue
    else:
        for ym in yms:
            try:
                url = f"https://www.tpex.org.tw/www/zh-tw/afterTrading/tradingStock?date={ym[:4]}/{ym[4:]}/01&code={stock_id}&response=json"
                resp = _HTTP_SESSION.get(url, timeout=3.0)
                if resp.status_code != 200:
                    continue
                js = resp.json()
                tbls = js.get("tables") or []
                rows_data = (tbls[0].get("data") if tbls else (js.get("aaData") or [])) or []
                for row in rows_data:
                    pts = str(row[0]).strip().split("/")
                    c = _pf(row[6]) if len(row) > 6 else None
                    if len(pts) == 3 and c:
                        dt = pd.Timestamp(f"{int(pts[0]) + 1911}-{int(pts[1]):02d}-{int(pts[2]):02d}")
                        recs[dt] = {
                            "open": _pf(row[3]) or c,
                            "high": _pf(row[4]) or c,
                            "low": _pf(row[5]) or c,
                            "close": c,
                            "volume": _pf(row[1]) or 0.0,
                        }
            except Exception:
                continue

    if recs:
        add_df = pd.DataFrame(
            [{cmap[k]: val for k, val in vals.items() if k in cmap} for _, vals in sorted(recs.items())],
            index=pd.DatetimeIndex(sorted(recs.keys())),
        )
        for col in df.columns:
            if col not in add_df.columns:
                add_df[col] = 0
        df = pd.concat([df, add_df[df.columns]])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def _jh_repair_flat_bars(
    df: pd.DataFrame,
    stock_id: str,
    m_type: str = "twse",
    allow_online: bool = True,
) -> pd.DataFrame:
    """
    修復近 40 日內異常一字線（開高低收完全相同且成交量 > 20 張），
    但嚴格排除「真實漲停／跌停一字鎖死（漲跌幅 >= 8.5%）」以及「未連網時的最後一根最新交易日 K 棒」，
    避免將漲停股或最新收盤價誤蓋成前一日收盤價導致漲跌幅變成 0%。
    """
    if df is None or df.empty or len(df) < 3:
        return df
    if not all(k in df.columns for k in ("open", "high", "low", "close")):
        return df

    out = df.copy()
    sub = out.tail(40)
    o_s = pd.to_numeric(sub["open"], errors="coerce")
    h_s = pd.to_numeric(sub["high"], errors="coerce")
    l_s = pd.to_numeric(sub["low"], errors="coerce")
    c_s = pd.to_numeric(sub["close"], errors="coerce")
    v_s = (
        pd.to_numeric(sub["volume"], errors="coerce").fillna(0.0)
        if "volume" in sub.columns
        else pd.Series(100.0, index=sub.index)
    )
    prev_c_all = pd.to_numeric(out["close"], errors="coerce").shift(1).reindex(sub.index)
    abs_chg = ((c_s - prev_c_all) / prev_c_all.replace(0, np.nan)).abs().fillna(0.0)

    # 排除台股漲跌停鎖死一字線（單日漲跌幅約 8.5%~11.5% 屬真實 ±10% 鎖死，絕不可覆蓋）
    is_limit_lock = (abs_chg >= 0.085) & (abs_chg <= 0.115)
    flat_mask = (
        (o_s > 0)
        & (c_s > 0)
        & ((h_s - l_s).abs() < 1e-6)
        & ((o_s - c_s).abs() < 1e-6)
        & (v_s > 20.0)
        & (~is_limit_lock)
    )
    if not flat_mask.any():
        return out

    bad_dates = [idx.strftime("%Y-%m-%d") for idx in sub.index[flat_mask]]
    rep_map: Dict[str, Tuple[float, float, float, float]] = {}

    if allow_online:
        try:
            min_bad_dt = min(bad_dates)
            resp = _HTTP_SESSION.get(
                "https://api.finmindtrade.com/api/v4/data",
                params={"dataset": "TaiwanStockPrice", "data_id": stock_id, "start_date": min_bad_dt},
                timeout=5.0,
            )
            if resp.status_code == 200:
                for r in resp.json().get("data") or []:
                    ds = str(r.get("date", ""))[:10]
                    yo, yh, yl, yc = float(r.get("open") or 0), float(r.get("max") or 0), float(r.get("min") or 0), float(r.get("close") or 0)
                    if ds in bad_dates and yo > 0 and yh > yl and yc > 0:
                        rep_map[ds] = (yo, yh, yl, yc)
        except Exception:
            pass

        if len(rep_map) < len(bad_dates):
            ymap = _fetch_yahoo_chart_bars(stock_id, m_type=m_type, range_str="2mo")
            for ds in bad_dates:
                if ds not in rep_map and ds in ymap:
                    yo, yh, yl, yc, _ = ymap[ds]
                    if yh > yl:
                        rep_map[ds] = (yo, yh, yl, yc)

    last_pos = len(out) - 1
    for b_idx in sub.index[flat_mask]:
        bds = b_idx.strftime("%Y-%m-%d")
        if bds in rep_map:
            yo, yh, yl, yc = rep_map[bds]
            out.loc[b_idx, ["open", "high", "low", "close"]] = [yo, yh, yl, yc]
            for rc, rv in (("raw_open", yo), ("raw_high", yh), ("raw_low", yl), ("raw_close", yc)):
                if rc in out.columns:
                    out.loc[b_idx, rc] = rv
        else:
            # 未連網取到外部真實四價時，僅平滑修復中間歷史異常棒，絕不將最後一日收盤價改寫為昨收
            pos = out.index.get_loc(b_idx)
            if isinstance(pos, int) and 0 < pos < last_pos:
                p_close = float(out["close"].iloc[pos - 1])
                n_open = float(out["open"].iloc[pos + 1])
                out.loc[b_idx, ["open", "high", "low", "close"]] = [
                    p_close,
                    max(p_close, n_open),
                    min(p_close, n_open),
                    n_open,
                ]
    return out


@st.cache_data(ttl=600, show_spinner=False)
def _get_stock_list_cached() -> pd.DataFrame:
    return TaiwanStockDataManager().update_stock_list()


@st.cache_data(ttl=600, show_spinner=False)
def _load_benchmark_close(stock_id: str, start_date: str) -> pd.Series:
    """輕量級基準收盤價載入（避免為 006208 執行完整四階段技術分析）。"""
    try:
        df = TaiwanStockDataManager().get_stock_data(stock_id, start_date=start_date, market_type="twse", use_cache=True)
        if df is not None and not df.empty and "close" in df.columns:
            return df["close"].astype(float)
    except Exception:
        pass
    return pd.Series(dtype=float)


def _normalize_volume_units(df: pd.DataFrame) -> pd.DataFrame:
    if "volume" in df.columns and len(df) >= 15:
        vs = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
        hist_pos = vs.iloc[:-10][vs.iloc[:-10] > 0]
        vmed = float(hist_pos.median()) if not hist_pos.empty else 0.0
        if vmed > 0:
            vs = vs.where(vs <= vmed * 80.0, vs / 1000.0)
            rmed20 = vs.rolling(20, min_periods=5).median().shift(1).fillna(vmed)
            has_frac_tail = (vs - vs.round()).abs() > 1e-3
            div_twice = (vs > 0) & has_frac_tail & (vs < rmed20 * 0.02)
            vs = vs.where(~div_twice, vs * 1000.0)
            df["volume"] = vs
    return df


def _analyze_stock_core(
    stock_id: str,
    start_date: str,
    pivot_n: int,
    min_swing_pct: float,
    adjust_split: bool = True,
    allow_online_sync: bool = True,
    market_type: Optional[str] = None,
    cutoff_date: Optional[str] = None,
) -> pd.DataFrame:
    """純 Python、無 Streamlit context 相依的個股技術分析管線（可供主執行緒快取與背景執行緒池安全共用）。"""
    dm = TaiwanStockDataManager()
    m_type = str(market_type or "twse")
    df = dm.get_stock_data(
        stock_id,
        start_date=start_date,
        market_type=m_type,
        use_cache=True,
        allow_online=allow_online_sync,
    )
    if df is None or df.empty:
        return pd.DataFrame()

    df.index = pd.to_datetime(df.index.astype(str).str[:10])
    df = df[~df.index.duplicated(keep="last")].sort_index()

    if allow_online_sync and len(df) >= 5 and df.index.to_series().diff().dt.days.max() > 20:
        ymap = _fetch_yahoo_chart_bars(stock_id, m_type=m_type, range_str="2y")
        if len(ymap) > 20:
            add_rows = [
                {"date": ds, "open": v[0], "high": v[1], "low": v[2], "close": v[3], "volume": round(v[4] / 1000.0, 0)}
                for ds, v in sorted(ymap.items())
            ]
            add_df = pd.DataFrame(add_rows).set_index("date")
            add_df.index = pd.to_datetime(add_df.index)
            df = pd.concat([df, add_df], sort=False)
            df = df[~df.index.duplicated(keep="last")].sort_index()

    for rc, bc in (("raw_open", "open"), ("raw_high", "high"), ("raw_low", "low"), ("raw_close", "close")):
        if bc in df.columns:
            df[rc] = df[rc].fillna(df[bc]) if rc in df.columns else df[bc]

    if allow_online_sync:
        df = _sync_latest_tw_bars(df, stock_id, m_type)
    if "date" in df.columns:
        df["date"] = df.index.strftime("%Y-%m-%d")

    if cutoff_date:
        df = _tm.apply_cutoff(df, str(stock_id), cutoff_override=cutoff_date)
    if df.empty:
        return df

    df = _normalize_volume_units(df)
    df = _jh_repair_flat_bars(df, stock_id, m_type, allow_online=allow_online_sync)

    split_notes: List[str] = []
    if adjust_split:
        df, split_notes = _auto_adjust_splits(df)

    df = TrendAnalyzer(
        pivot_left=pivot_n, pivot_right=pivot_n, min_swing_pct=min_swing_pct
    ).detect_pivots_no_lookahead(df)
    df = MovingAverageAnalyzer().calculate_all(df)
    df = VolumeAnalyzer().analyze_volume(df)
    df = StageAndScoreAnalyzer().analyze_dataframe(df)
    df.attrs["split_notes"] = split_notes
    df["_split_notes"] = "；".join(split_notes)
    return df


def _ensure_latest_stock_synced(stock_id: str, start_date: str, market_type: str = "twse") -> bool:
    """
    針對單一股票立即同步最新日K與證交所／櫃買中心盤中即時報價：
    - 若本機已有快取且涵蓋 start_date，僅增量抓取近 10 日 + MIS 即時行情（<1 秒）。
    - 若尚無快取或快取起始日晚於 start_date，自動拉取足額歷史區間（2y / 5y / 10y）+ MIS 即時行情。
    """
    sid = str(stock_id or "").strip().upper()
    if not sid:
        return False

    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    need_full = True

    try:
        req_start = pd.Timestamp(start_date)
    except Exception:
        req_start = pd.Timestamp("2025-01-01")

    for cand in (data_dir / "raw" / f"{sid}.csv", data_dir / f"{sid}.parquet", data_dir / f"{sid}.csv"):
        if not cand.exists():
            continue
        try:
            if cand.suffix == ".parquet":
                df_head = pd.read_parquet(cand)
                first_dt = pd.to_datetime(df_head.index.min()) if not df_head.empty else None
            else:
                df_head = pd.read_csv(cand, nrows=5)
                d_col = next((c for c in df_head.columns if str(c).lower() in ("date", "日期")), df_head.columns[0])
                first_dt = pd.to_datetime(df_head[d_col], errors="coerce").min()
            if first_dt is not None and pd.notna(first_dt):
                if getattr(first_dt, "tzinfo", None) is not None:
                    first_dt = first_dt.tz_localize(None)
                if first_dt <= req_start + pd.Timedelta(days=15):
                    need_full = False
                    break
        except Exception:
            continue

    if need_full:
        years_back = max(1.0, (pd.Timestamp.now() - req_start).days / 365.25)
        range_str = "2y" if years_back <= 1.9 else ("5y" if years_back <= 4.9 else "10y")
    else:
        range_str = "10d"

    return _sext._sync_one_ticker(
        sid,
        data_dir,
        _TZ_TW,
        market_type=market_type,
        range_str=range_str,
        include_live_twse=True,
    )


@st.cache_data(ttl=300, show_spinner=False)
def load_and_analyze_stock(
    stock_id: str,
    start_date: str,
    pivot_n: int,
    min_swing_pct: float,
    adjust_split: bool = True,
    allow_online_sync: bool = True,
    _v: int = 17,
    _sync_ver: int = 0,
) -> pd.DataFrame:
    stock_list = _get_stock_list_cached()
    m_type = "twse"
    if not stock_list.empty and "stock_id" in stock_list.columns:
        match = stock_list[stock_list["stock_id"] == stock_id]
        if not match.empty and "type" in match.columns:
            m_type = str(match.iloc[0]["type"])
    return _analyze_stock_core(
        stock_id=stock_id,
        start_date=start_date,
        pivot_n=pivot_n,
        min_swing_pct=min_swing_pct,
        adjust_split=adjust_split,
        allow_online_sync=allow_online_sync,
        market_type=m_type,
        cutoff_date=_tm.get_cutoff(),
    )


# ==========================================
# 台股升降單位、停損校準與 100 分制評分模型
# ==========================================
def _jh_twse_tick(price: float, mode: str = "nearest") -> float:
    if price is None or price <= 0:
        return 0.0
    if price < 10:
        step = 0.01
    elif price < 50:
        step = 0.05
    elif price < 100:
        step = 0.10
    elif price < 500:
        step = 0.50
    elif price < 1000:
        step = 1.00
    else:
        step = 5.00
    u = price / step
    if mode == "up":
        v = math.ceil(u - 1e-9) * step
    elif mode == "down":
        v = math.floor(u + 1e-9) * step
    else:
        v = round(u) * step
    return round(v, 2)


def _jh_effective_stop(close_price: float, raw_stop: float, sl_pct: float = 0.07) -> float:
    eff_sl = (float(sl_pct) / 100.0) if float(sl_pct or 0.07) > 1.0 else float(sl_pct or 0.07)
    min_stop = _jh_twse_tick(close_price * (1.0 - eff_sl), "up")
    eff_stop = _jh_twse_tick(max(float(raw_stop or 0.0), min_stop), "nearest")
    if eff_stop >= close_price:
        eff_stop = _jh_twse_tick(close_price * (1.0 - eff_sl), "nearest")
    return eff_stop


def _jh_calc_hover_levels(c_p: float, stp: float, sl_pct: float = 0.07, highs_arr=None, i: int = -1) -> str:
    c_p = float(c_p)
    eff_stop = _jh_effective_stop(c_p, stp, sl_pct)
    risk = max(0.05, c_p - eff_stop)
    rr_target = _jh_twse_tick(c_p + risk * 2.5, "nearest")

    prior_hi = 0.0
    if highs_arr is not None and i > 0:
        win_hi = highs_arr[max(0, i - 20) : i]
        if len(win_hi) > 0:
            prior_hi = _jh_twse_tick(float(np.nanmax(win_hi)), "nearest")

    if prior_hi > c_p:
        return f"防守停損：{eff_stop:.2f} 元｜風報目標(1:2.5)：{rr_target:.2f} 元｜前高壓力：{prior_hi:.2f} 元"
    return f"防守停損：{eff_stop:.2f} 元｜風報目標(1:2.5)：{rr_target:.2f} 元（已創波段新高）"


def _jh_score_rr_calibrated(c_p: float, stp: float, sl_pct: float = 0.07) -> float:
    c_p = float(c_p or 0.0)
    stp = float(stp or 0.0)
    if c_p <= 0:
        return 5.0
    eff_sl = (float(sl_pct) / 100.0) if float(sl_pct or 0.07) > 1.0 else float(sl_pct or 0.07)
    if stp <= 0 or stp >= c_p:
        risk_ratio = eff_sl
    else:
        risk_ratio = min(eff_sl * 1.15, max(0.005, (c_p - stp) / c_p))
    ratio_of_cap = risk_ratio / max(0.01, eff_sl)
    if ratio_of_cap <= 0.35:
        score = 10.0
    elif ratio_of_cap <= 0.65:
        score = 8.5
    elif ratio_of_cap <= 0.85:
        score = 7.0
    elif ratio_of_cap <= 1.02:
        score = 5.5
    else:
        score = 3.5
    return round(min(10.0, max(1.0, score)), 1)


def _calc_jh_dynamic_scores(df: pd.DataFrame, fixed_sl: float = 0.07) -> Tuple[float, float, float, float, float, float]:
    """統一的 100 分制量化評分模型（Tab 1 診斷與 Tab 3 選股共用，確保分數完全一致）。"""
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else latest
    c, o, pc = float(latest["close"]), float(latest["open"]), float(prev["close"])
    m5 = float(latest["ma5"]) if pd.notna(latest.get("ma5")) else c
    m10 = float(latest["ma10"]) if pd.notna(latest.get("ma10")) else c
    m20 = float(latest["ma20"]) if pd.notna(latest.get("ma20")) else c
    m60 = float(latest["ma60"]) if pd.notna(latest.get("ma60")) else c
    pm20 = float(prev["ma20"]) if pd.notna(prev.get("ma20")) else m20
    v = float(latest["volume"])
    vm20 = float(latest["vma20"]) if (pd.notna(latest.get("vma20")) and float(latest.get("vma20")) > 0) else max(1.0, v)
    vr = v / vm20
    l20 = float(df["low"].tail(20).min())
    h20 = float(df["high"].tail(20).max())
    pos20 = (c - l20) / max(0.01, h20 - l20)

    tr_lbl = str(latest.get("trend_label", ""))
    s_trend = round(
        min(30.0, max(1.0, (21.0 if "多頭" in tr_lbl else (13.0 if "盤整" in tr_lbl else 5.0)) + pos20 * 6.5 + (2.5 if c >= o else 0.0))),
        1,
    )
    s_ma = round(
        min(
            25.0,
            max(
                0.0,
                (5.0 if c > m5 else 0.0)
                + (5.0 if m5 > m10 else 0.0)
                + (5.0 if m10 > m20 else 0.0)
                + (5.0 if m20 > m60 else 0.0)
                + (3.0 if c > m20 else 0.0)
                + (2.0 if m20 >= pm20 else 0.0),
            ),
        ),
        1,
    )
    if c >= pc:
        s_vol = 15.5 + min(4.5, (vr - 1.0) * 3.0) if vr >= 1.0 else 11.0 + vr * 3.5
    else:
        s_vol = max(3.5, 9.5 - (vr - 1.0) * 4.0) if vr >= 1.0 else 10.0 + (1.0 - vr) * 3.5
    s_vol = round(min(20.0, max(1.0, s_vol)), 1)

    stg = str(latest.get("stage", ""))
    conf = float(latest.get("stage_confidence", 70) or 70) / 100.0
    if any(k in stg for k in ("主升", "初升")):
        s_stage = 11.0 + conf * 4.0
    elif any(k in stg for k in ("打底", "盤整")):
        s_stage = 7.5 + conf * 3.5
    elif "高檔" in stg:
        s_stage = 5.5 + (1.0 - conf) * 3.0
    else:
        s_stage = 2.5 + (1.0 - conf) * 3.0
    s_stage = round(min(15.0, max(1.0, s_stage)), 1)

    eff_stop = _jh_effective_stop(c, float(latest.get("suggested_stop_loss", 0) or 0), fixed_sl)
    s_rr = _jh_score_rr_calibrated(c, eff_stop, fixed_sl)
    return round(s_trend + s_ma + s_vol + s_stage + s_rr, 1), s_trend, s_ma, s_vol, s_stage, s_rr


# ==========================================
# 背景選股掃描器與兩段式下載引擎
# ==========================================
class _JHBackgroundScanner:
    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self.running = False
        self.progress = 0
        self.total = 0
        self.current_symbol = ""
        self.status_msg = "尚未執行今日選股掃描"
        self.results: List[Dict[str, Any]] = []
        self._load_cache()

    def _today_str(self) -> str:
        return datetime.now(_TZ_TW).strftime("%Y-%m-%d")

    def _load_cache(self) -> None:
        today = self._today_str()
        if self.cache_path.exists():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if data.get("scan_date") == today and isinstance(data.get("results"), list):
                    self.results = data["results"]
                    self.progress = len(self.results)
                    self.total = max(self.total, len(self.results))
                    self.status_msg = f"已保留今日（{today}）選股掃描結果（{len(self.results)} 檔）"
            except Exception:
                pass

    def _save_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "scan_date": self._today_str(),
                "updated_at": datetime.now(_TZ_TW).strftime("%Y-%m-%d %H:%M:%S"),
                "results": self.results,
            }
            tmp = self.cache_path.with_suffix(f".{threading.get_ident()}.tmp")
            with DATA_IO_LOCK:
                tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp, self.cache_path)
        except Exception:
            pass

    def start(self, items: List[Dict[str, str]], eval_fn) -> bool:
        with self._lock:
            if self.running:
                return False
            self.running = True
            self.progress = 0
            self.total = len(items)
            self.results = []
            self.status_msg = f"背景選股掃描進行中（0/{self.total}）..."

        def _run():
            collected: List[Dict[str, Any]] = []
            try:
                ex_bg = _cf.ThreadPoolExecutor(max_workers=8)
                try:
                    fmap = {
                        ex_bg.submit(
                            eval_fn,
                            str(it.get("id", "")).strip().upper(),
                            str(it.get("name", it.get("id", ""))).strip(),
                        ): it
                        for it in items
                    }
                    done_n = 0
                    try:
                        for fut in _cf.as_completed(fmap, timeout=240.0):
                            it = fmap[fut]
                            sid = str(it.get("id", "")).strip().upper()
                            done_n += 1
                            try:
                                r = fut.result(timeout=8.0)
                                if r is not None:
                                    collected.append(r)
                            except Exception:
                                pass
                            with self._lock:
                                self.progress = done_n
                                self.current_symbol = sid
                                self.status_msg = f"⚡ 併發掃描中 ({done_n}/{self.total})：{sid}"
                                self.results = sorted(collected, key=lambda x: x.get("score", 0.0), reverse=True)
                            if done_n % 5 == 0:
                                self._save_cache()
                    except _cf.TimeoutError:
                        pass
                finally:
                    ex_bg.shutdown(wait=False, cancel_futures=True)

                with self._lock:
                    self.running = False
                    self.current_symbol = ""
                    self.results = sorted(collected, key=lambda x: x.get("score", 0.0), reverse=True)
                    self.status_msg = f"✅ 今日選股掃描完成（{len(self.results)}/{self.total} 檔），切換 K 線不會中斷"
                self._save_cache()
            except Exception as exc:
                with self._lock:
                    self.running = False
                    self.status_msg = f"⚠️ 掃描暫停（已保留 {len(self.results)} 檔）：{exc}"
                self._save_cache()

        threading.Thread(target=_run, daemon=True).start()
        return True

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self.running,
                "progress": self.progress,
                "total": self.total,
                "current_symbol": self.current_symbol,
                "status_msg": self.status_msg,
                "results": list(self.results),
            }


_JH_BG_SCANNER = _JHBackgroundScanner(Path("data/daily_scan_cache.json"))


def _jh_safe_bg_eval(sid: str, sname: str, s_date: str, p_n: int, m_pct: float, strat_cfg: StrategyConfig):
    """背景執行緒安全評估單檔（直接呼叫無 Streamlit context 相依的核心管線，讓 8 執行緒真正併發）。"""
    try:
        df_b = _analyze_stock_core(sid, s_date, p_n, m_pct, adjust_split=True, allow_online_sync=False)
        if df_b is None or df_b.empty:
            return None
        df_b = JHStrategyEngine(strat_cfg).apply_signals(df_b)
        lt = df_b.iloc[-1]
        c_b = float(lt.get("close", 0.0) or 0.0)
        tot_sc, *_ = _calc_jh_dynamic_scores(df_b, float(strat_cfg.fixed_stop_loss_pct or 0.07))
        is_buy = bool(lt.get("entry_signal", False))
        is_sell = bool(lt.get("tech_exit_signal", False))
        return {
            "id": sid,
            "name": sname,
            "close": round(c_b, 2),
            "score": tot_sc,
            "signal": "🔴 買進" if is_buy else ("🟢 賣出警戒" if is_sell else "⏳ 觀察"),
        }
    except Exception as ex:
        return {"id": sid, "name": sname, "close": 0.0, "score": 0.0, "signal": f"略過({ex.__class__.__name__})"}


_TW_TICKER_RE = re.compile(r"^(00\d{2,4}[A-Z]?|[1-9]\d{3})$")


def _get_local_cached_ticker_set() -> set:
    """快速掃描本機 data/ 目錄下所有已快取的合法台股／ETF 代號（含債券與主動型 ETF 如 00679B / 00980A）。"""
    found = set()
    droot = Path("data")
    if not droot.exists():
        return found
    for f in droot.rglob("*"):
        if f.suffix in (".parquet", ".csv"):
            tok = f.stem.split("_")[0].strip().upper()
            if _TW_TICKER_RE.match(tok) and tok not in DELISTED_IDS:
                found.add(tok)
    return found


_UNFETCHABLE_TTL_SEC = 3 * 86400
_UNIVERSE_CACHE_VER = 2


def _load_unfetchable_tickers() -> set:
    """讀取本機記錄之「已確認暫無行情源／下市」代號清單（3 天後自動過期重試）。"""
    fp = Path("data/unfetchable_tickers.json")
    if not fp.exists():
        return set()
    try:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        items = raw.get("items", {}) if isinstance(raw, dict) else {}
        now = time.time()
        return {
            str(k).strip().upper()
            for k, ts in items.items()
            if isinstance(ts, (int, float)) and (now - ts) < _UNFETCHABLE_TTL_SEC
        }
    except Exception:
        return set()


def _update_unfetchable_tickers(succeeded: List[str], failed: List[str]) -> None:
    """批次下載後更新暫無行情源清單：下載成功者立即移除；僅在確認網路正常時才記錄失敗代號。"""
    if not succeeded and not failed:
        return
    # 若本次全數失敗，先做 1 次 2330.TW 連網健康檢查，避免斷網時誤標所有股票為無資料
    record_failed = list(failed)
    if record_failed and not succeeded:
        try:
            probe = _HTTP_SESSION.get(
                "https://query1.finance.yahoo.com/v8/finance/chart/2330.TW?range=5d&interval=1d",
                timeout=4.0,
            )
            if probe.status_code != 200:
                record_failed = []
        except Exception:
            record_failed = []

    fp = Path("data/unfetchable_tickers.json")
    now = time.time()
    items: Dict[str, float] = {}
    if fp.exists():
        try:
            raw = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("items"), dict):
                items = {
                    str(k).strip().upper(): float(ts)
                    for k, ts in raw["items"].items()
                    if isinstance(ts, (int, float)) and (now - float(ts)) < _UNFETCHABLE_TTL_SEC
                }
        except Exception:
            items = {}

    for sid in succeeded:
        items.pop(str(sid).strip().upper(), None)
    for sid in record_failed:
        items[str(sid).strip().upper()] = now

    try:
        fp.parent.mkdir(parents=True, exist_ok=True)
        tmp = fp.with_suffix(f".{threading.get_ident()}.tmp")
        with DATA_IO_LOCK:
            tmp.write_text(json.dumps({"ts": now, "items": items}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, fp)
    except Exception:
        pass


def _load_official_name_map() -> Dict[str, str]:
    fp = Path("data/official_stock_names.json")
    if not fp.exists():
        return {}
    try:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k).strip().upper(): str(v).strip() for k, v in raw.items() if v}
    except Exception:
        pass
    return {}


@st.cache_data(ttl=3600, show_spinner=False)
def _get_full_tw_universe_cached() -> List[str]:
    """
    快取台灣「目前仍掛牌交易」的上市＋上櫃＋ETF 完整官方清單。
    直接以證交所 OpenAPI 與櫃買中心 OpenAPI 現行名單為準，不再混入 FinMind 歷史已下市／清算標的。
    """
    cache_path = Path("data/tw_all_tickers_cache.json")
    tickers = set()

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and cached.get("ver") == _UNIVERSE_CACHE_VER
                and (time.time() - cached.get("ts", 0) < 24 * 3600)
            ):
                tks = cached.get("tickers", [])
                if len(tks) > 500:
                    tickers.update(str(x).strip().upper() for x in tks if _TW_TICKER_RE.match(str(x).strip().upper()))
        except Exception:
            pass

    if len(tickers) <= 500:
        official_urls = [
            ("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", "Code", "Name"),
            ("https://openapi.twse.com.tw/v1/opendata/t187ap03_L", "公司代號", "公司簡稱"),
            ("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes", "SecuritiesCompanyCode", "CompanyName"),
        ]
        official_names: Dict[str, str] = {}
        for url, key, name_key in official_urls:
            try:
                resp = _HTTP_SESSION.get(url, timeout=10.0)
                if resp.status_code != 200:
                    continue
                js = resp.json()
                if isinstance(js, list):
                    for row in js:
                        if isinstance(row, dict) and row.get(key):
                            code = str(row[key]).strip().upper()
                            if _TW_TICKER_RE.match(code):
                                tickers.add(code)
                                nm = str(row.get(name_key) or "").strip()
                                if nm and code not in official_names:
                                    official_names[code] = nm
            except Exception:
                continue

        # 儲存官方最新中文簡稱（讓剛上市股票與主動型 ETF 也能正確顯示中文名稱）
        if official_names:
            try:
                nm_path = Path("data/official_stock_names.json")
                nm_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_nm = nm_path.with_suffix(f".{threading.get_ident()}.tmp")
                with DATA_IO_LOCK:
                    tmp_nm.write_text(json.dumps(official_names, ensure_ascii=False), encoding="utf-8")
                    os.replace(tmp_nm, nm_path)
            except Exception:
                pass

        # 僅在官方 OpenAPI 皆無法連線（離線）時，才退回 FinMind 備援清單
        if len(tickers) < 500:
            try:
                slist = _get_stock_list_cached()
                if not slist.empty and "stock_id" in slist.columns:
                    for x in slist["stock_id"].tolist():
                        code = str(x).strip().upper()
                        if _TW_TICKER_RE.match(code):
                            tickers.add(code)
            except Exception:
                pass

        tickers.update(BLUE_CHIP_POOL)
        tickers.update(["0056", "00878", "00919", "00662", "2449", "2412", "3711", "2357", "3034"])
        sorted_tks = sorted(tickers - DELISTED_IDS)
        if len(sorted_tks) > 100:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_u = cache_path.with_suffix(f".{threading.get_ident()}.tmp")
                with DATA_IO_LOCK:
                    tmp_u.write_text(
                        json.dumps({"ver": _UNIVERSE_CACHE_VER, "ts": time.time(), "tickers": sorted_tks}, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    os.replace(tmp_u, cache_path)
            except Exception:
                pass
        return sorted_tks

    return sorted(tickers - DELISTED_IDS)


def _get_full_tw_scan_tickers(
    min_vol_lots: int = 0,
    smart_prefilter: bool = False,
    include_etf: bool = False,
) -> List[str]:
    cached_set = _get_local_cached_ticker_set()
    unfetchable_set = _load_unfetchable_tickers() - cached_set
    universe = (set(_get_full_tw_universe_cached()) | cached_set) - DELISTED_IDS - unfetchable_set
    res = sorted(universe, key=lambda x: (1 if x.startswith("00") else 0, x))
    if not include_etf:
        res = [t for t in res if not t.startswith("00")]
    if smart_prefilter and min_vol_lots > 0:
        res = [t for t in res if quick_cache_vol_ok(t, min_vol_lots)]
    return res


def _jh_fast_stage1_download(
    symbols: List[str],
    start_dt: str,
    progress_bar=None,
    status_box=None,
) -> Tuple[int, int]:
    syms = [str(s).strip().upper() for s in (symbols or []) if str(s).strip()]
    total = len(syms)
    if total == 0:
        return 0, 0

    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    slist = _get_stock_list_cached()
    mkt_map = dict(zip(slist["stock_id"].astype(str), slist["type"].astype(str))) if ("type" in slist.columns and not slist.empty) else {}

    try:
        years_back = max(1.0, (pd.Timestamp.now() - pd.Timestamp(start_dt)).days / 365.25)
        full_range = "2y" if years_back <= 1.9 else ("5y" if years_back <= 4.9 else "10y")
    except Exception:
        full_range = "2y"

    cached_set = _get_local_cached_ticker_set()

    def _dl_one(sid: str) -> bool:
        try:
            req_r = "10d" if sid in cached_set else full_range
            return _sext._sync_one_ticker(
                sid,
                data_dir,
                _TZ_TW,
                market_type=mkt_map.get(sid, "twse"),
                range_str=req_r,
                include_live_twse=False,
            )
        except Exception:
            return False

    ok_n = 0
    skip_n = 0
    done_n = 0
    succeeded_ids: List[str] = []
    failed_uncached_ids: List[str] = []
    chunk_sz = 50

    for start in range(0, total, chunk_sz):
        batch = syms[start : start + chunk_sz]
        ex = _cf.ThreadPoolExecutor(max_workers=12)
        try:
            fmap = {ex.submit(_dl_one, s): s for s in batch}
            try:
                for fut in _cf.as_completed(fmap, timeout=25.0):
                    sid_done = fmap[fut]
                    done_n += 1
                    try:
                        if fut.result(timeout=4.0):
                            ok_n += 1
                            succeeded_ids.append(sid_done)
                        else:
                            skip_n += 1
                            if sid_done not in cached_set:
                                failed_uncached_ids.append(sid_done)
                    except Exception:
                        skip_n += 1
                        if sid_done not in cached_set:
                            failed_uncached_ids.append(sid_done)
            except _cf.TimeoutError:
                rem_ids = [s for f, s in fmap.items() if not f.done()]
                done_n += len(rem_ids)
                skip_n += len(rem_ids)
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        if progress_bar is not None:
            progress_bar.progress(min(1.0, done_n / total))
        if status_box is not None:
            status_box.caption(f"📥 已處理 {done_n} / {total} 檔（成功 {ok_n}、略過 {skip_n}）")

    _update_unfetchable_tickers(succeeded_ids, failed_uncached_ids)
    return ok_n, skip_n


# ==========================================
# K 線圖繪製與高效率游標提示
# ==========================================
def plot_kline_chart(
    df: pd.DataFrame,
    stock_id: str,
    stock_name: str,
    show_days: int = 150,
    entry_label: str = "",
    strat_cfg: Optional[StrategyConfig] = None,
    sync_ver: int = 0,
) -> Tuple[go.Figure, str, int]:
    df_p = df.tail(int(show_days)).copy()
    xd = [str(v)[:10] for v in df_p.index]
    n = len(df_p)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.74, 0.26])
    fig.add_trace(
        go.Candlestick(
            x=xd,
            open=df_p["open"],
            high=df_p["high"],
            low=df_p["low"],
            close=df_p["close"],
            name="K線",
            increasing=dict(line=dict(color="#dc2626", width=1.2), fillcolor="#dc2626"),
            decreasing=dict(line=dict(color="#16a34a", width=1.2), fillcolor="#16a34a"),
        ),
        row=1,
        col=1,
    )

    for col, lbl, clr, w in (
        ("ma5", "MA5(5日)", "#2563eb", 1.3),
        ("ma10", "MA10(10日)", "#d97706", 1.3),
        ("ma20", "MA20(月線)", "#16a34a", 1.8),
        ("ma60", "MA60(季線)", "#9333ea", 1.5),
    ):
        if col in df_p.columns:
            fig.add_trace(
                go.Scatter(
                    x=xd,
                    y=df_p[col],
                    mode="lines",
                    name=lbl,
                    line=dict(color=clr, width=w),
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )

    # 波段高低點標記（模組 A）
    if "pivot_high" in df_p.columns:
        ph_mask = df_p["pivot_high"].notna()
        if ph_mask.any():
            fig.add_trace(
                go.Scatter(
                    x=[xd[i] for i in np.flatnonzero(ph_mask.to_numpy())],
                    y=(df_p.loc[ph_mask, "pivot_high"] * 1.008).tolist(),
                    mode="markers",
                    name="波段高點",
                    marker=dict(symbol="diamond", size=6, color="#b91c1c"),
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )
    if "pivot_low" in df_p.columns:
        pl_mask = df_p["pivot_low"].notna()
        if pl_mask.any():
            fig.add_trace(
                go.Scatter(
                    x=[xd[i] for i in np.flatnonzero(pl_mask.to_numpy())],
                    y=(df_p.loc[pl_mask, "pivot_low"] * 0.992).tolist(),
                    mode="markers",
                    name="波段低點",
                    marker=dict(symbol="diamond", size=6, color="#047857"),
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )

    O = df_p["open"].to_numpy(dtype=float)
    H = df_p["high"].to_numpy(dtype=float)
    L = df_p["low"].to_numpy(dtype=float)
    C = df_p["close"].to_numpy(dtype=float)
    V = df_p["volume"].to_numpy(dtype=float)
    M5 = df_p["ma5"].to_numpy(dtype=float) if "ma5" in df_p.columns else C
    M10 = df_p["ma10"].to_numpy(dtype=float) if "ma10" in df_p.columns else C
    M20 = df_p["ma20"].to_numpy(dtype=float) if "ma20" in df_p.columns else C
    VM20 = df_p["vma20"].to_numpy(dtype=float) if "vma20" in df_p.columns else V

    v_clrs = ["#dc2626" if C[i] >= O[i] else "#16a34a" for i in range(n)]
    fig.add_trace(go.Bar(x=xd, y=V, name="成交量", marker=dict(color=v_clrs), showlegend=False), row=2, col=1)
    if "vma20" in df_p.columns:
        fig.add_trace(
            go.Scatter(x=xd, y=VM20, mode="lines", name="20日均量", line=dict(color="#f59e0b", width=1.2)),
            row=2,
            col=1,
        )

    day_notes: Dict[int, List[str]] = defaultdict(list)
    if n >= 10:
        hi_idx = int(np.argmax(H[: max(5, n - 4)]))
        hi_val = float(H[hi_idx])
        fig.add_annotation(x=xd[hi_idx], y=hi_val, text=f"{hi_val:.2f}", showarrow=False, yshift=12, font=dict(size=11, color="#111827"))

        pre_s = max(0, hi_idx - 25)
        if hi_idx > pre_s + 1:
            lo_idx = pre_s + int(np.argmin(L[pre_s:hi_idx]))
            pre_lo = float(L[lo_idx])
            fig.add_annotation(
                x=xd[lo_idx],
                y=pre_lo,
                text="低",
                showarrow=False,
                yshift=-14,
                bgcolor="#f3f4f6",
                bordercolor="#9ca3af",
                borderwidth=1,
                font=dict(size=10, color="#1f2937"),
            )
        else:
            pre_lo = float(np.min(L[: hi_idx + 1]))

        b5 = next((i for i in range(hi_idx + 1, n) if C[i] < M5[i]), None)
        if b5 is not None:
            day_notes[b5].append("📉 <b style='color:#1d4ed8;'>跌破五日均線</b>：收盤跌破 MA5，短線轉弱進入觀察")

        sb20 = b5 if b5 is not None else hi_idx + 1
        b20 = next((i for i in range(sb20, n) if C[i] < M20[i] and C[i] <= pre_lo * 1.01), None) or next(
            (i for i in range(sb20, n) if C[i] < M20[i]), None
        )
        if b20 is not None:
            day_notes[b20].append("🚨 <b style='color:#991b1b;'>跌破前低／跌破月線</b>：失守 MA20 生命線與前波支撐")

        for i in range((b20 + 1) if b20 is not None else (hi_idx + 2), n):
            if C[i] < M5[i] < M10[i] and H[i] < hi_val:
                day_notes[i].append("⚠️ <b style='color:#c2410c;'>空頭趨勢確認</b>：短中均線下彎且反彈不過前高")
                break

        best_k, best_s, best_e, cur_k, cur_s = 0, None, None, 0, None
        for i in range(hi_idx, n):
            if (C[i] < O[i]) or (i > 0 and C[i] < C[i - 1]):
                if cur_k == 0:
                    cur_s = i
                cur_k += 1
                if cur_k >= best_k:
                    best_k, best_s, best_e = cur_k, cur_s, i
            else:
                cur_k = 0
        if best_k >= 3 and best_e is not None and best_s is not None:
            r_top = float(H[best_s - 1] if best_s > 0 else H[best_s])
            drop_amt = max(0.0, r_top - float(L[best_e]))
            day_notes[best_e].append(f"🔻 <b style='color:#15803d;'>連續急跌 {best_k} 根黑K棒</b>：波段累計下跌 {drop_amt:.2f} 元")

        st_start = best_e if best_e is not None else max(hi_idx + 1, n - 15)
        stop_i, best_vr = None, 0.0
        for i in range(max(1, st_start), n):
            vr = V[i] / max(1.0, VM20[i])
            rng = max(0.01, H[i] - L[i])
            rev = ((min(O[i], C[i]) - L[i]) >= rng * 0.25) or (abs(C[i] - O[i]) <= rng * 0.45) or (C[i] >= O[i])
            if vr >= 1.15 and rev and vr >= best_vr:
                best_vr, stop_i = vr, i
        if stop_i is not None:
            vr_stop = V[stop_i] / max(1.0, VM20[stop_i])
            if vr_stop >= 1.35 and V[stop_i] > 0:
                day_notes[stop_i].append(f"🛡️ <b style='color:#2563eb;'>大量變盤線止跌</b>：量比 {vr_stop:.1f}x 出現下影線／止跌訊號")
                fig.add_annotation(
                    x=xd[stop_i],
                    y=float(V[stop_i]),
                    text=f"<b>大量({vr_stop:.1f}x)</b>",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1.0,
                    arrowwidth=1.4,
                    arrowcolor="#1e3a8a",
                    ax=0,
                    ay=-26,
                    bgcolor="#1e3a8a",
                    bordercolor="#ffffff",
                    borderwidth=1,
                    borderpad=3,
                    font=dict(size=10, color="#ffffff"),
                    xref="x",
                    yref="y2",
                )
            reb_i = next((i for i in range(stop_i + 1, n) if C[i] > O[i] and H[i] > H[i - 1]), None)
            if reb_i is not None:
                day_notes[reb_i].append("🚀 <b style='color:#dc2626;'>開高走高過前一日高點，反彈確認</b>：多方嘗試奪回發球權")
            for i in range((reb_i + 1) if reb_i is not None else (stop_i + 1), n):
                if H[i] >= M20[i] * 0.985 and C[i] <= M20[i] * 1.02:
                    day_notes[i].append("🧱 <b style='color:#374151;'>反彈到月線壓力震盪</b>：觸及 MA20 反壓區，觀察能否帶量站穩")
                    break

    # 正確讀取 StrategyConfig 欄位（修正原先讀取不存在的 entry_strategy / stop_loss_pct 錯誤）
    s_name = entry_label or getattr(strat_cfg, "entry_type", "目前選定策略")
    sl_frac = float(getattr(strat_cfg, "fixed_stop_loss_pct", 0.07) or 0.07)
    if sl_frac > 1.0:
        sl_frac = sl_frac / 100.0
    use_m10 = bool(getattr(strat_cfg, "exit_ma10", False))
    use_m20 = bool(getattr(strat_cfg, "exit_ma20", True))
    use_plo = bool(getattr(strat_cfg, "exit_swing_low", True))
    use_bbb_c = bool(getattr(strat_cfg, "use_bar_by_bar", False))
    bbb_trig_c = float(getattr(strat_cfg, "bar_by_bar_trigger_pct", 0.12) or 0.12)
    bbb_lb_c = max(1, int(getattr(strat_cfg, "bar_by_bar_lookback", 1) or 1))

    # Bar by Bar 階梯停利軌跡（以 NumPy 陣列計算）
    bbb_series: List[Optional[float]] = [None] * n
    bbb_break_idx = set()
    if use_bbb_c and n >= 1:
        df_ext = df.tail(n + 80)
        en = len(df_ext)
        ext_c = df_ext["close"].to_numpy(dtype=float)
        ext_l = df_ext["low"].to_numpy(dtype=float)
        ext_m5 = df_ext["ma5"].to_numpy(dtype=float) if "ma5" in df_ext.columns else ext_c
        ext_m10 = df_ext["ma10"].to_numpy(dtype=float) if "ma10" in df_ext.columns else ext_c
        ext_m20 = df_ext["ma20"].to_numpy(dtype=float) if "ma20" in df_ext.columns else ext_c
        ext_stp = (
            pd.to_numeric(df_ext["suggested_stop_loss"], errors="coerce").fillna(df_ext["close"] * (1.0 - sl_frac)).to_numpy(dtype=float)
            if "suggested_stop_loss" in df_ext.columns
            else ext_c * (1.0 - sl_frac)
        )
        ext_esig = df_ext["entry_signal"].fillna(False).to_numpy(dtype=bool) if "entry_signal" in df_ext.columns else np.zeros(en, dtype=bool)
        ext_xsig = df_ext["exit_signal"].fillna(False).to_numpy(dtype=bool) if "exit_signal" in df_ext.columns else np.zeros(en, dtype=bool)

        ext_line: List[Optional[float]] = [None] * en
        ext_brk = [False] * en
        in_w, w_ep, b_on, b_lv = False, 0.0, False, None
        for k in range(en):
            ck = ext_c[k]
            xsk = bool(ext_xsig[k]) or (use_m10 and ck < ext_m10[k] and ck < ext_m5[k]) or (use_m20 and ck < ext_m20[k]) or (use_plo and ck < ext_stp[k])
            if in_w:
                if b_on and b_lv is not None:
                    ext_line[k] = round(b_lv, 2)
                    if ck < b_lv:
                        ext_brk[k] = True
                        in_w, b_on, b_lv = False, False, None
                    else:
                        b_lv = max(b_lv, float(np.min(ext_l[max(0, k - bbb_lb_c + 1) : k + 1])))
                        ext_line[k] = round(b_lv, 2)
                else:
                    if xsk:
                        in_w = False
                    elif w_ep > 0 and (ck - w_ep) / w_ep >= bbb_trig_c:
                        b_on = True
                        b_lv = float(np.min(ext_l[max(0, k - bbb_lb_c + 1) : k + 1]))
                        ext_line[k] = round(b_lv, 2)
            if (not in_w) and ext_esig[k]:
                in_w, w_ep, b_on, b_lv = True, ck, False, None
        bbb_series = ext_line[-n:]
        bbb_break_idx = {idx for idx, flg in enumerate(ext_brk[-n:]) if flg}

    # 預先取得時間與欄位陣列，避免迴圈內重複呼叫 Timestamp.now 與 iloc
    now_tw = pd.Timestamp.now(tz="Asia/Taipei")
    today_tw_str = now_tw.strftime("%Y-%m-%d")
    is_intraday_now = (now_tw.hour * 60 + now_tw.minute) < (13 * 60 + 35)
    s_short = s_name.split("（")[0] if "（" in s_name else s_name

    stps = (
        pd.to_numeric(df_p["suggested_stop_loss"], errors="coerce").fillna(df_p["close"] * (1.0 - sl_frac)).to_numpy(dtype=float)
        if "suggested_stop_loss" in df_p.columns
        else C * (1.0 - sl_frac)
    )
    esigs = df_p["entry_signal"].fillna(False).to_numpy(dtype=bool) if "entry_signal" in df_p.columns else np.zeros(n, dtype=bool)
    xsigs = df_p["exit_signal"].fillna(False).to_numpy(dtype=bool) if "exit_signal" in df_p.columns else np.zeros(n, dtype=bool)
    ersns = df_p["entry_reason"].fillna("").astype(str).to_numpy() if "entry_reason" in df_p.columns else np.full(n, "", dtype=object)
    xrsns = df_p["exit_reason"].fillna("").astype(str).to_numpy() if "exit_reason" in df_p.columns else np.full(n, "", dtype=object)

    hover_tips, buy_x, buy_y, sell_x, sell_y = [], [], [], [], []
    prev_was_exit = False

    for i in range(n):
        c_p = C[i]
        m5_p, m10_p, m20_p = M5[i], M10[i], M20[i]
        stp = stps[i]
        e_sig = bool(esigs[i])
        raw_x_sig = bool(xsigs[i])
        x_sig = raw_x_sig
        e_rsn = str(ersns[i])
        x_rsn = str(xrsns[i])

        if i in bbb_break_idx and bbb_series[i] is not None:
            x_sig, raw_x_sig = True, True
            x_rsn = f"Bar by Bar 移動停利：收盤({c_p:.2f})跌破防守低點({bbb_series[i]:.2f})"
        if not x_sig:
            if use_m10 and c_p < m10_p and c_p < m5_p:
                x_sig, x_rsn = True, f"收盤({c_p:.2f})跌破 MA10({m10_p:.2f}) 出場條件"
            elif use_m20 and c_p < m20_p:
                x_sig, x_rsn = True, f"收盤({c_p:.2f})跌破 MA20月線({m20_p:.2f}) 出場條件"
            elif use_plo and c_p < stp:
                x_sig, x_rsn = True, f"跌破防守停損/前低({stp:.2f}) 出場條件"

        prev_e_sig = bool(esigs[i - 1]) if i >= 1 else False
        yest_confirmed = (not e_sig) and (not x_sig) and prev_e_sig and (c_p >= m20_p)

        if e_sig:
            buy_x.append(xd[i])
            buy_y.append(float(L[i]) * 0.985)
            act = (
                f"🔴 <b style='color:#D93025;'>【T日收盤買訊 → 次一交易日開盤建議：買進】</b><br>"
                f"觸發原因：{e_rsn or f'符合「{s_name}」條件'}<br>"
                f"👉 次日操作：開盤站穩 MA20({m20_p:.2f}) 之上買進<br>{_jh_calc_hover_levels(c_p, stp, sl_frac, H, i)}"
            )
        elif yest_confirmed:
            act = (
                f"✅ <b style='color:#B91C1C;'>【隔日洗盤確認通過 → 站穩 MA20 續抱／確認買點】</b><br>"
                f"昨日觸發買訊，今日收盤({c_p:.2f})站穩 MA20({m20_p:.2f}) 之上<br>"
                f"👉 次日操作：續抱多單（空手者可依紀律進場）<br>{_jh_calc_hover_levels(c_p, stp, sl_frac, H, i)}"
            )
        elif x_sig:
            if raw_x_sig or (not prev_was_exit):
                sell_x.append(xd[i])
                sell_y.append(float(H[i]) * 1.012)
            act = (
                f"🟢 <b style='color:#188038;'>【T日收盤賣訊 → 次一交易日開盤建議：賣出出場】</b><br>"
                f"觸發原因：{x_rsn}<br>"
                f"👉 次日操作：紀律於次一交易日開盤執行停損／停利賣出"
            )
        else:
            w_line = f"MA10({m10_p:.2f})" if use_m10 else (f"MA20({m20_p:.2f})" if use_m20 else f"{stp:.2f}")
            eff_stp_val = _jh_effective_stop(c_p, stp, sl_frac)
            act = (
                f"⏳ <b style='color:#5F6368;'>【無新訊號 → 次一交易日建議：續抱／觀望】</b><br>"
                f"尚未觸發新買點｜防守觀察線：{w_line}<br>波段停損參考：{eff_stp_val:.2f} 元"
            )

        if use_bbb_c and bbb_series[i] is not None and (i not in bbb_break_idx):
            act += f"<br>🟠 <b style='color:#ea580c;'>Bar by Bar 移動停利啟動中：防守低點 {bbb_series[i]:.2f} 元</b>"

        prev_was_exit = bool(x_sig) and (not bool(e_sig))
        ma_pos = "站穩月線(MA20)之上" if c_p >= m20_p else "位於月線(MA20)之下"
        vr_day = V[i] / max(1.0, VM20[i])
        is_intraday_bar = (i == n - 1) and (xd[i] == today_tw_str) and is_intraday_now
        vol_tag = "盤中量" if is_intraday_bar else ("量增" if vr_day >= 1.2 else ("量縮" if vr_day <= 0.8 else "均量"))
        ev_list = day_notes.get(i, [])
        ev_html = ("<br>" + "<br>".join(ev_list)) if ev_list else ""
        mkt_sec = f"<b>【當日盤勢分析】</b>{ma_pos}｜{vol_tag}({vr_day:.2f}x){ev_html}<br>━━━━━━━━━━━━━━<br>"
        hover_tips.append(f"{mkt_sec}<b>策略：{s_short}</b><br>{act}")

    fig.add_trace(
        go.Scatter(
            x=xd,
            y=C,
            mode="markers",
            name="策略進出建議",
            marker=dict(size=7, opacity=0),
            customdata=hover_tips,
            hovertemplate="%{customdata}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=buy_x if buy_x else [None],
            y=buy_y if buy_y else [None],
            mode="markers",
            name="▲ 進場買進訊號",
            marker=dict(symbol="triangle-up", size=11, color="#D93025", line=dict(width=1, color="#ffffff")),
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sell_x if sell_x else [None],
            y=sell_y if sell_y else [None],
            mode="markers",
            name="▼ 出場賣出訊號",
            marker=dict(symbol="triangle-down", size=11, color="#188038", line=dict(width=1, color="#ffffff")),
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    if use_bbb_c and any(v is not None for v in bbb_series):
        fig.add_trace(
            go.Scatter(
                x=xd,
                y=bbb_series,
                mode="lines+markers",
                name=f"Bar by Bar停利線(守{bbb_lb_c}日低)",
                line=dict(color="#ea580c", width=2.2, dash="dash"),
                marker=dict(size=4.5, color="#ea580c"),
                connectgaps=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )

    # 先計算 Y 軸上下界，並加入左右邊界與右側 10 根 K 棒留白，確保最右側 K 棒完整顯示
    y_candidates_lo = [float(np.nanmin(L))]
    y_candidates_hi = [float(np.nanmax(H))]
    for arr in (M5, M10, M20):
        y_candidates_lo.append(float(np.nanmin(arr)))
        y_candidates_hi.append(float(np.nanmax(arr)))
    ylo, yhi = min(y_candidates_lo), max(y_candidates_hi)
    yspan = max(yhi - ylo, yhi * 0.02, 0.5)
    vol_max = float(np.nanmax(V)) if len(V) > 0 else 0.0
    y_mid = (ylo + yhi) * 0.5

    pad_right_n = 10
    pad_cats = [" " * k for k in range(1, pad_right_n + 1)]
    # 使用透明錨點確保即使雙擊重置座標軸也不會裁切最右側 K 棒
    fig.add_trace(
        go.Scatter(
            x=pad_cats,
            y=[y_mid] * len(pad_cats),
            mode="markers",
            marker=dict(size=1, opacity=0),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=pad_cats,
            y=[0.0] * len(pad_cats),
            mode="markers",
            marker=dict(size=1, opacity=0),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=2,
        col=1,
    )

    all_cats = xd + pad_cats

    # 盤後次一交易日建議卡片 HTML
    banner_html = ""
    if n >= 1:
        lc = float(C[-1])
        lm5, lm10, lm20 = float(M5[-1]), float(M10[-1]), float(M20[-1])
        lstp = _jh_effective_stop(lc, float(stps[-1]), sl_frac)
        ltgt = _jh_twse_tick(lc + max(lc * 0.02, lc - lstp) * 2.5, "nearest")
        le_sig = bool(esigs[-1])
        lx_sig = bool(xsigs[-1])
        le_rsn = str(ersns[-1])
        lx_rsn = str(xrsns[-1])
        if (n - 1) in bbb_break_idx and bbb_series[-1] is not None:
            lx_sig, lx_rsn = True, f"Bar by Bar 移動停利：收盤({lc:.2f})跌破防守低點({bbb_series[-1]:.2f})"
        if not lx_sig:
            if use_m10 and lc < lm10 and lc < lm5:
                lx_sig, lx_rsn = True, f"收盤({lc:.2f})跌破 MA10({lm10:.2f})"
            elif use_m20 and lc < lm20:
                lx_sig, lx_rsn = True, f"收盤({lc:.2f})跌破 MA20月線({lm20:.2f})"
            elif use_plo and lc < lstp:
                lx_sig, lx_rsn = True, f"收盤({lc:.2f})跌破防守停損({lstp:.2f})"
        py_esig = (n >= 2) and bool(esigs[-2])
        ly_conf = (not le_sig) and (not lx_sig) and py_esig and (lc >= lm20)

        if le_sig:
            b_txt, b_bg = "🔴 明日開盤建議：買進", "#dc2626"
            c_bg, c_bd = "#fef2f2", "#dc2626"
            c_title = f"🔴 盤後次一交易日開盤建議：買進（{xd[-1]} 收盤觸發 {le_rsn or '精選策略'}）"
            c_body = f"最新收盤 <b>{lc:.2f}</b> 元｜建議明日開盤站穩 <b>MA20({lm20:.2f})</b> 之上執行買進｜防守停損：<b>{lstp:.2f}</b> 元｜波段目標參考：<b>{ltgt:.2f}</b> 元"
        elif ly_conf:
            b_txt, b_bg = "✅ 明日開盤建議：確認買進(站穩MA20)", "#b91c1c"
            c_bg, c_bd = "#fff1f2", "#e11d48"
            c_title = "✅ 盤後次一交易日開盤建議：確認買進／續抱（昨日買訊，今日站穩 MA20）"
            c_body = f"最新收盤 <b>{lc:.2f}</b> 元（站穩 MA20 <b>{lm20:.2f}</b> 之上，通過隔日洗盤確認）｜防守停損：<b>{lstp:.2f}</b> 元｜波段目標參考：<b>{ltgt:.2f}</b> 元"
        elif lx_sig:
            b_txt, b_bg = "🟢 明日開盤建議：賣出出場", "#15803d"
            c_bg, c_bd = "#f0fdf4", "#16a34a"
            c_title = f"🟢 盤後次一交易日開盤建議：賣出／停利停損（{xd[-1]} 觸發 {lx_rsn}）"
            c_body = f"最新收盤 <b>{lc:.2f}</b> 元已跌破防守線（MA20 <b>{lm20:.2f}</b> / 停損 <b>{lstp:.2f}</b>）｜建議明日開盤紀律執行賣出出場，保留資金。"
        else:
            b_txt, b_bg = "⏳ 明日建議：續抱/觀望", "#475569"
            c_bg, c_bd = "#f8fafc", "#64748b"
            c_title = f"⏳ 盤後次一交易日操作建議：續抱（持有者）／觀望（空手者）（資料日 {xd[-1]}）"
            gap_m20 = ((lc - lm20) / lm20 * 100.0) if lm20 > 0 else 0.0
            c_body = f"最新收盤 <b>{lc:.2f}</b> 元（距 MA20 月線 <b>{lm20:.2f}</b> 為 <b>{gap_m20:+.2f}%</b>）｜持有者以收盤不破 MA20 續抱（停損參考 <b>{lstp:.2f}</b> 元）；空手者等待下一次策略買訊。"

        fig.add_vline(x=xd[-1], line_width=1.2, line_dash="dot", line_color=b_bg, opacity=0.65)
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.01,
            y=0.98,
            xanchor="left",
            yanchor="top",
            text=f"<b>{b_txt}（{xd[-1]} 盤後）</b>",
            showarrow=False,
            bgcolor=b_bg,
            bordercolor="#ffffff",
            borderwidth=1.2,
            borderpad=6,
            font=dict(size=11.5, color="#ffffff"),
        )
        banner_html = (
            f"<div style='background:{c_bg};border-left:5px solid {c_bd};padding:10px 14px;border-radius:6px;margin:6px 0 8px 0;'>"
            f"<div style='font-weight:700;font-size:15px;color:#111827;margin-bottom:4px;'>{c_title}</div>"
            f"<div style='font-size:13.5px;color:#374151;'>{c_body}</div></div>"
        )

    x_range = [-2.5, len(xd) + pad_right_n - 0.5]
    fig.update_layout(
        title=dict(
            text=f"<b>{stock_id} {stock_name} — 朱家泓 K線趨勢與關鍵點位實戰分析圖</b>",
            font=dict(size=15),
            x=0.01,
            y=0.97,
            xanchor="left",
            yanchor="top",
        ),
        # 避免 xaxis 與 xaxis2 循環 matches 造成 Plotly 忽略 range 並裁切最右側 K 棒
        xaxis=dict(
            type="category",
            categoryorder="array",
            categoryarray=all_cats,
            range=x_range,
            autorange=False,
            matches="x2",
            showticklabels=False,
        ),
        xaxis2=dict(
            type="category",
            categoryorder="array",
            categoryarray=all_cats,
            range=x_range,
            autorange=False,
            tickmode="auto",
            nticks=10,
            tickangle=0,
            showticklabels=True,
        ),
        xaxis_rangeslider_visible=False,
        height=660,
        template="plotly_white",
        hovermode="x unified",
        dragmode=False,
        hoverlabel=dict(bgcolor="rgba(255, 255, 255, 0.85)", bordercolor="rgba(100, 116, 139, 0.55)", font=dict(color="#111827", size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        margin=dict(l=55, r=55, t=125, b=50),
        uirevision=f"jh_kline_v2_{stock_id}_{n}_{xd[-1] if xd else ''}_{sync_ver}",
    )
    fig.update_yaxes(title_text="股價 (元)", range=[ylo - yspan * 0.16, yhi + yspan * 0.22], autorange=False, row=1, col=1)
    fig.update_yaxes(title_text="成交量", range=[0, vol_max * 1.25] if vol_max > 0 else None, autorange=(vol_max <= 0), row=2, col=1)
    return fig, banner_html, max(10, n)


def _inject_lightweight_hover_script(uid: str, n_bars: int) -> None:
    """事件驅動式 Plotly 懸浮框位移腳本：維持懸浮框與滑鼠指標距離約 10 根 K 棒，且閒置時零 CPU 輪詢。"""
    components.html(
        f"""<!-- {uid} --><script>
        (function() {{
            const pWin = window.parent;
            const pDoc = pWin.document;
            pWin.__jhNBars = {int(n_bars)};
            pWin.__jhGapBars = 10.0;

            function shiftHoverBox(plotEl) {{
                if (!plotEl || !plotEl.isConnected) return;
                const hoverLayer = plotEl.querySelector('.hoverlayer');
                if (!hoverLayer) return;
                const box = hoverLayer.querySelector('g.legend') || hoverLayer.querySelector('g.hovertext');
                if (!box) return;
                const dragRect = plotEl.querySelector('rect.nsewdrag');
                const svgEl = plotEl.querySelector('svg.main-svg');
                if (!dragRect || !svgEl) return;

                const dragBBox = dragRect.getBBox();
                if (!dragBBox || dragBBox.width <= 10) return;

                const svgRect = svgEl.getBoundingClientRect();
                const svgWidth = parseFloat(svgEl.getAttribute('width')) || svgRect.width || 1000;
                const nBars = Math.max(10, Number(pWin.__jhNBars) || 150);
                // x 軸顯示範圍為 [-2.5, nBars + 9.5]，總寬度對應 nBars + 12.0 根 K 棒
                const barPx = dragBBox.width / (nBars + 12.0);
                const gapPx = barPx * (Number(pWin.__jhGapBars) || 10.0);

                let boxW = 360;
                const bgRect = box.querySelector('rect.bg');
                if (bgRect) {{
                    const wAttr = parseFloat(bgRect.getAttribute('width'));
                    if (!isNaN(wAttr) && wAttr > 20) {{
                        boxW = wAttr;
                    }} else {{
                        try {{ const rb = bgRect.getBBox(); if (rb && rb.width > 20) boxW = rb.width; }} catch (e) {{}}
                    }}
                }} else {{
                    try {{ const bb = box.getBBox(); if (bb && bb.width > 20) boxW = bb.width; }} catch (e) {{}}
                }}

                const tf = box.getAttribute('transform') || '';
                const m = tf.match(/translate\\(\\s*([-0-9.]+)(?:[\\s,]+([-0-9.]+))?\\s*\\)/);
                if (!m) return;
                const origY = (m[2] !== undefined && m[2] !== '') ? parseFloat(m[2]) : 0;

                // 三層座標定位：1) plotly_hover 精準 X -> 2) spikeline SVG X -> 3) 滑鼠 clientX
                let spikeX = (typeof plotEl.__jhExactSpikeX === 'number' && !isNaN(plotEl.__jhExactSpikeX))
                    ? plotEl.__jhExactSpikeX : null;

                if (spikeX === null) {{
                    const spikes = hoverLayer.querySelectorAll('.spikeline');
                    for (let i = 0; i < spikes.length; i++) {{
                        const sp = spikes[i];
                        const x1 = parseFloat(sp.getAttribute('x1'));
                        const x2 = parseFloat(sp.getAttribute('x2'));
                        const y1 = parseFloat(sp.getAttribute('y1'));
                        const y2 = parseFloat(sp.getAttribute('y2'));
                        if (!isNaN(x1) && !isNaN(x2) && Math.abs(x1 - x2) < 2 && (isNaN(y1) || isNaN(y2) || Math.abs(y1 - y2) > 15)) {{
                            spikeX = x1;
                            break;
                        }}
                    }}
                }}
                if (spikeX === null && typeof pWin.__jhMouseClientX === 'number' && svgRect.width > 0) {{
                    const scaleX = svgWidth / svgRect.width;
                    spikeX = (pWin.__jhMouseClientX - svgRect.left) * scaleX;
                }}
                if (spikeX === null || isNaN(spikeX)) return;

                const plotLeft = dragBBox.x;
                const plotRight = dragBBox.x + dragBBox.width;
                const preferRight = (spikeX <= plotLeft + dragBBox.width * 0.50);
                const rightX = spikeX + gapPx;
                const leftX = spikeX - gapPx - boxW;

                let targetX;
                if (preferRight) {{
                    targetX = (rightX + boxW <= plotRight + 24) ? rightX : Math.max(4, leftX);
                }} else {{
                    targetX = (leftX >= Math.max(4, plotLeft - 24)) ? leftX : Math.min(svgWidth - boxW - 4, rightX);
                }}
                targetX = Math.max(4, Math.min(svgWidth - boxW - 4, targetX));

                box.style.pointerEvents = 'none';
                box.style.transform = 'translate(' + targetX.toFixed(1) + 'px, ' + origY.toFixed(1) + 'px)';
            }}

            function attachPlot(pl) {{
                if (!pl || !pl.isConnected) return false;
                if (!pl.__jhHoverObsV6) {{
                    const hl = pl.querySelector('.hoverlayer');
                    if (hl) {{
                        pl.__jhHoverObsV6 = true;
                        const obs = new MutationObserver(function() {{
                            shiftHoverBox(pl);
                        }});
                        obs.observe(hl, {{ childList: true, subtree: true, attributes: true, attributeFilter: ['transform'] }});
                    }}
                }}
                if (typeof pl.on === 'function' && !pl.__jhHoverBoundV6) {{
                    pl.__jhHoverBoundV6 = true;
                    pl.on('plotly_hover', function(d) {{
                        if (d && d.points && d.points[0] && d.points[0].xaxis) {{
                            const pt = d.points[0];
                            const dr = pl.querySelector('rect.nsewdrag');
                            const ox = dr ? dr.getBBox().x : 40;
                            let px = null;
                            if (typeof pt.xaxis.d2p === 'function') {{
                                const v = pt.xaxis.d2p(pt.x);
                                if (typeof v === 'number' && !isNaN(v)) px = v;
                            }}
                            if (px === null && typeof pt.xaxis.c2p === 'function') {{
                                const idx = (typeof pt.pointNumber === 'number') ? pt.pointNumber : pt.x;
                                const v = pt.xaxis.c2p(idx);
                                if (typeof v === 'number' && !isNaN(v)) px = v;
                            }}
                            if (px !== null) {{
                                pl.__jhExactSpikeX = ox + px;
                            }}
                        }}
                        shiftHoverBox(pl);
                        pWin.requestAnimationFrame(function() {{ shiftHoverBox(pl); }});
                    }});
                    pl.on('plotly_afterplot', function() {{
                        pl.__jhExactSpikeX = null;
                        attachPlot(pl);
                    }});
                }}
                return Boolean(pl.__jhHoverBoundV6 || pl.__jhHoverObsV6);
            }}

            function bindAllPlots() {{
                const plots = pDoc.querySelectorAll('.js-plotly-plot');
                let found = false;
                for (let i = 0; i < plots.length; i++) {{
                    if (attachPlot(plots[i])) found = true;
                }}
                return found;
            }}

            if (!pWin.__jhGlobalHoverV6) {{
                pWin.__jhGlobalHoverV6 = true;
                pWin.__jhMouseClientX = null;
                pDoc.addEventListener('mousemove', function(ev) {{
                    pWin.__jhMouseClientX = ev.clientX;
                    const plots = pDoc.querySelectorAll('.js-plotly-plot');
                    for (let i = 0; i < plots.length; i++) {{
                        const pl = plots[i];
                        if (!pl.__jhHoverBoundV6 || !pl.__jhHoverObsV6) attachPlot(pl);
                        if (pl.querySelector('.hoverlayer g.legend, .hoverlayer g.hovertext')) {{
                            shiftHoverBox(pl);
                        }}
                    }}
                }}, true);
            }}

            bindAllPlots();
            [150, 500, 1200, 2500].forEach(function(ms) {{
                setTimeout(bindAllPlots, ms);
            }});
        }})();
        </script>""",
        height=0,
    )


# ==========================================
# 觀察名單管理與雲端/手機同步
# ==========================================
def _load_watchlist() -> List[Dict[str, str]]:
    return _dm_load_watchlist()


def _format_wl_sync_code(items: List[Dict[str, str]]) -> str:
    return ",".join(f"{x.get('id', '')}:{x.get('name', x.get('id', ''))}" for x in items if x.get("id"))


def _parse_wl_sync_code(raw: str) -> List[Dict[str, str]]:
    s = str(raw or "").strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            arr = json.loads(s)
            if isinstance(arr, list):
                return [
                    {"id": str(x["id"]).strip().upper(), "name": str(x.get("name", x["id"])).strip()}
                    for x in arr
                    if isinstance(x, dict) and x.get("id")
                ]
        except Exception:
            pass
    out, seen = [], set()
    for tok in re.split(r"[,，\s\n]+", s):
        tok = tok.strip()
        if not tok:
            continue
        parts = re.split(r"[:：]", tok, maxsplit=1)
        sid = parts[0].strip().upper()
        if sid and sid not in seen:
            seen.add(sid)
            sname = parts[1].strip() if len(parts) > 1 and parts[1].strip() else sid
            out.append({"id": sid, "name": sname})
    return out


def _load_gist_cfg() -> dict:
    gp = Path("data/gist_sync.json")
    if not gp.exists():
        return {}
    try:
        return json.loads(gp.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_gist_cfg(gist_id: str, token: str) -> None:
    gp = Path("data/gist_sync.json")
    gp.parent.mkdir(parents=True, exist_ok=True)
    with DATA_IO_LOCK:
        gp.write_text(json.dumps({"gist_id": gist_id.strip(), "token": token.strip()}, indent=2), encoding="utf-8")


def _push_wl_to_gist(items: list) -> Tuple[bool, str]:
    cfg = _load_gist_cfg()
    gid, tok = cfg.get("gist_id", ""), cfg.get("token", "")
    if not gid or not tok:
        return False, "尚未設定 Gist ID 或 Token"
    try:
        resp = _HTTP_SESSION.patch(
            f"https://api.github.com/gists/{gid}",
            headers={"Authorization": f"token {tok}", "Accept": "application/vnd.github.v3+json"},
            json={"files": {"watchlist.json": {"content": json.dumps(items, ensure_ascii=False, indent=2)}}},
            timeout=6.0,
        )
        if resp.status_code in (200, 201):
            return True, f"已推送 {len(items)} 檔至雲端 Gist"
        return False, f"GitHub API 回應狀態 {resp.status_code}"
    except Exception as e:
        return False, str(e)


def _pull_wl_from_gist() -> Tuple[bool, str]:
    cfg = _load_gist_cfg()
    gid, tok = cfg.get("gist_id", ""), cfg.get("token", "")
    if not gid or not tok:
        return False, "尚未設定 Gist ID 或 Token"
    try:
        resp = _HTTP_SESSION.get(
            f"https://api.github.com/gists/{gid}",
            headers={"Authorization": f"token {tok}", "Accept": "application/vnd.github.v3+json"},
            timeout=6.0,
        )
        if resp.status_code != 200:
            return False, f"GitHub API 回應狀態 {resp.status_code}"
        content = (resp.json().get("files") or {}).get("watchlist.json", {}).get("content", "")
        if content:
            arr = json.loads(content)
            if isinstance(arr, list):
                _save_watchlist(arr, auto_push=False)
                return True, f"已從雲端拉取 {len(arr)} 檔觀察股"
        return False, "雲端 Gist 內尚無 watchlist.json"
    except Exception as e:
        return False, str(e)


def _save_watchlist(items: list, auto_push: bool = True) -> None:
    dedup, seen = [], set()
    for x in items:
        sid = str(x.get("id", "")).strip().upper()
        if sid and sid not in seen:
            seen.add(sid)
            dedup.append({"id": sid, "name": str(x.get("name", sid)).strip() or sid})
    _dm_save_watchlist(dedup)
    if auto_push:
        _push_wl_to_gist(dedup)


def _toggle_watchlist_item(sid: str, sname: str) -> bool:
    sid = str(sid).strip().upper()
    items = _load_watchlist()
    if any(x.get("id") == sid for x in items):
        items = [x for x in items if x.get("id") != sid]
        _save_watchlist(items)
        return False
    items.insert(0, {"id": sid, "name": (sname or sid).strip()})
    _save_watchlist(items)
    return True


def _get_dashboard_lan_url() -> str:
    for iface in ("en0", "en1"):
        try:
            out = subprocess.check_output(["ipconfig", "getifaddr", iface], stderr=subprocess.DEVNULL).decode().strip()
            if out:
                return f"http://{out}:8501"
        except Exception:
            pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return f"http://{ip}:8501"
    except Exception:
        return "http://127.0.0.1:8501"


# ==========================================
# 多檔相關性與投資組合配置回測模組
# ==========================================
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_multi_etf_close(raw_tickers: Tuple[str, ...], lookback_days: int = 180) -> pd.DataFrame:
    """併發抓取多檔台股歷史收盤價（優先讀本機快取，再由 yfinance 補抓）。"""
    import yfinance as yf

    clean_codes = [c.strip().upper().replace(".TWO", "").replace(".TW", "") for c in raw_tickers if c.strip()]
    period_str = "2y" if lookback_days <= 360 else "5y"
    dm = TaiwanStockDataManager()

    def _fetch_one(code: str) -> Tuple[str, Optional[pd.Series]]:
        for suffix in (".TW", ".TWO"):
            symbol = f"{code}{suffix}"
            try:
                df = yf.download(symbol, period=period_str, auto_adjust=True, progress=False, timeout=8)
                if df is not None and not df.empty:
                    close_col = df["Close"][symbol] if isinstance(df.columns, pd.MultiIndex) else df["Close"]
                    close_col = close_col.dropna()
                    if len(close_col) > 10:
                        if getattr(close_col.index, "tz", None) is not None:
                            close_col.index = close_col.index.tz_localize(None)
                        return code, close_col
            except Exception:
                continue
        # 本機快取備援
        try:
            cached = dm._read_local_cache(code)
            if not cached.empty and "close" in cached.columns:
                return code, cached["close"].astype(float).dropna()
        except Exception:
            pass
        return code, None

    series_dict: Dict[str, pd.Series] = {}
    with _cf.ThreadPoolExecutor(max_workers=min(8, max(1, len(clean_codes)))) as ex:
        for code, ser in ex.map(_fetch_one, clean_codes):
            if ser is not None and len(ser) > 10:
                series_dict[code] = ser

    if not series_dict:
        return pd.DataFrame()
    return pd.DataFrame(series_dict).dropna().tail(lookback_days)


def render_portfolio_correlation_module(default_days: int = 180) -> None:
    st.divider()
    st.subheader("⚖️ 多檔相關性與投資組合配置回測")

    col_input, col_days, col_preset = st.columns([2.2, 1.2, 2.2])
    with col_input:
        tickers_str = st.text_input("比較標的代號（以逗號分隔）", value="006208, 00919, 00917", key="corr_tickers_input")
    with col_days:
        n_days = st.number_input("回測交易日數", min_value=30, max_value=1000, value=int(default_days), step=30, key="corr_lookback_days")
    with col_preset:
        preset = st.radio(
            "配置比例模式",
            options=["5 : 3 : 2（攻擊型）", "2 : 3 : 5（防禦型）", "自訂權重"],
            horizontal=True,
            key="corr_weight_preset",
        )

    raw_list = tuple(t.strip() for t in tickers_str.split(",") if t.strip())
    if len(raw_list) < 2:
        st.warning("請至少輸入 2 檔台股代號以計算相關性與組合表現。")
        return

    with st.spinner("正在併發抓取各檔歷史收盤價並計算相關性..."):
        close_df = fetch_multi_etf_close(raw_list, lookback_days=int(n_days))

    if close_df.empty or close_df.shape[1] < 2:
        st.error("無法取得足夠的歷史資料，請確認股票代號是否正確。")
        return

    valid_tickers = list(close_df.columns)
    num_assets = len(valid_tickers)

    if preset.startswith("5 : 3 : 2") and num_assets == 3:
        default_weights = [50.0, 30.0, 20.0]
    elif preset.startswith("2 : 3 : 5") and num_assets == 3:
        default_weights = [20.0, 30.0, 50.0]
    else:
        default_weights = [round(100.0 / num_assets, 1)] * num_assets

    st.markdown("**各標的資金配置權重（自動標準化為 100%）：**")
    w_cols = st.columns(num_assets)
    raw_weights = []
    for idx, ticker in enumerate(valid_tickers):
        with w_cols[idx]:
            w_val = st.number_input(
                f"{ticker} 權重",
                min_value=0.0,
                max_value=100.0,
                value=float(default_weights[idx]),
                step=5.0,
                key=f"weight_{ticker}_{preset}",
            )
            raw_weights.append(w_val)

    total_w = sum(raw_weights)
    if total_w <= 0:
        st.warning("權重總和必須大於 0。")
        return
    weights = np.array(raw_weights) / total_w

    daily_ret = close_df.pct_change().dropna()
    corr_matrix = daily_ret.corr()

    norm_prices = (close_df / close_df.iloc[0]) * 100.0
    portfolio_curve = norm_prices.dot(weights)
    portfolio_daily_ret = portfolio_curve.pct_change().dropna()

    summary_rows = []
    for i, ticker in enumerate(valid_tickers):
        s = norm_prices[ticker]
        r = daily_ret[ticker]
        cum_ret = (s.iloc[-1] / s.iloc[0] - 1.0) * 100.0
        mdd = ((s / s.cummax()) - 1.0).min() * 100.0
        vol = r.std() * np.sqrt(252.0) * 100.0
        summary_rows.append({
            "標的 / 組合": f"{ticker}（權重 {weights[i] * 100:.0f}%）",
            "區間累計報酬(%)": round(float(cum_ret), 2),
            "最大回檔 MDD(%)": round(float(mdd), 2),
            "年化波動率(%)": round(float(vol), 2),
            "報酬/回檔比": round(float(cum_ret / abs(mdd)), 2) if mdd != 0 else 0.0,
        })

    port_cum_ret = (portfolio_curve.iloc[-1] / portfolio_curve.iloc[0] - 1.0) * 100.0
    port_mdd = ((portfolio_curve / portfolio_curve.cummax()) - 1.0).min() * 100.0
    port_vol = portfolio_daily_ret.std() * np.sqrt(252.0) * 100.0
    summary_rows.append({
        "標的 / 組合": "⭐ 自訂加權投資組合",
        "區間累計報酬(%)": round(float(port_cum_ret), 2),
        "最大回檔 MDD(%)": round(float(port_mdd), 2),
        "年化波動率(%)": round(float(port_vol), 2),
        "報酬/回檔比": round(float(port_cum_ret / abs(port_mdd)), 2) if port_mdd != 0 else 0.0,
    })
    summary_df = pd.DataFrame(summary_rows)

    col_heat, col_table = st.columns([1.1, 1.4])
    with col_heat:
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=corr_matrix.values,
                x=valid_tickers,
                y=valid_tickers,
                zmin=-1,
                zmax=1,
                colorscale="RdBu_r",
                text=np.round(corr_matrix.values, 3),
                texttemplate="%{text}",
                textfont={"size": 14},
                colorbar=dict(title="相關係數 r"),
            )
        )
        fig_heat.update_layout(title=f"近 {len(close_df)} 交易日【日報酬相關係數矩陣】", height=340, margin=dict(l=30, r=20, t=50, b=30))
        st.plotly_chart(fig_heat)

    with col_table:
        st.markdown(f"**近 {len(close_df)} 交易日風險報酬與抗跌對比表**")
        st.dataframe(
            summary_df.style.format({
                "區間累計報酬(%)": "{:+.2f}%",
                "最大回檔 MDD(%)": "{:.2f}%",
                "年化波動率(%)": "{:.2f}%",
                "報酬/回檔比": "{:.2f}",
            }),
            width="stretch",
            hide_index=True,
        )
        st.caption("💡 觀察重點：相關係數越低，在電子權值股回檔時越能有效收斂投資組合的 MDD。")

    fig_curve = go.Figure()
    for ticker in valid_tickers:
        fig_curve.add_trace(
            go.Scatter(
                x=norm_prices.index,
                y=norm_prices[ticker],
                mode="lines",
                name=f"{ticker} 單一走勢",
                line=dict(width=1.5, dash="dot"),
                opacity=0.8,
            )
        )
    fig_curve.add_trace(
        go.Scatter(
            x=portfolio_curve.index,
            y=portfolio_curve,
            mode="lines",
            name="⭐ 加權投資組合淨值",
            line=dict(width=3.2, color="#D9381E"),
        )
    )
    fig_curve.add_hline(y=100, line_dash="dash", line_color="gray", opacity=0.5)
    fig_curve.update_layout(
        title=f"近 {len(close_df)} 交易日標準化走勢對比（起點基準 = 100）",
        xaxis_title="交易日期",
        yaxis_title="標準化淨值",
        hovermode="x unified",
        height=400,
        margin=dict(l=30, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_curve)


def _inject_switch_to_tab1_script(uid: str) -> None:
    """當使用者在選股排行榜點選股票時，自動切換回「📊 個股技術診斷與K線」分頁並捲動至頁頂。"""
    components.html(
        f"""<!-- switch_tab1_{uid} --><script>
        (function() {{
            const pWin = window.parent;
            const pDoc = pWin.document;
            function goTab1() {{
                const tabs = pDoc.querySelectorAll('button[data-baseweb="tab"]');
                if (!tabs || tabs.length === 0) return false;
                let target = tabs[0];
                for (let i = 0; i < tabs.length; i++) {{
                    const txt = (tabs[i].innerText || tabs[i].textContent || '').trim();
                    if (txt.indexOf('個股技術診斷') !== -1) {{
                        target = tabs[i];
                        break;
                    }}
                }}
                if (target.getAttribute('aria-selected') !== 'true') {{
                    target.click();
                }}
                ['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]', 'section.main'].forEach(function(sel) {{
                    const el = pDoc.querySelector(sel);
                    if (el && typeof el.scrollTo === 'function') {{
                        el.scrollTo({{ top: 0, behavior: 'smooth' }});
                    }}
                }});
                pWin.scrollTo({{ top: 0, behavior: 'smooth' }});
                return true;
            }}
            goTab1();
            setTimeout(goTab1, 80);
            setTimeout(goTab1, 260);
            setTimeout(goTab1, 520);
        }})();
        </script>""",
        height=0,
    )


# ==========================================
# 主程式儀表板
# ==========================================
def main() -> None:
    # 處理來自選股排行榜／背景健檢清單的「點選個股跳轉」請求（必須在側邊欄元件建立前更新 session_state）
    pending_jump = st.session_state.pop("_jh_pending_jump_sid", None)
    if pending_jump:
        jump_sid = str(pending_jump).strip().upper()
        if jump_sid:
            wl_pre = _load_watchlist()
            wl_ids_pre = {str(x["id"]).strip().upper() for x in wl_pre if x.get("id")}
            st.session_state["jh_active_stock"] = jump_sid
            st.session_state["jh_in_ver"] = int(st.session_state.get("jh_in_ver", 0)) + 1
            st.session_state["jh_wl_picker"] = jump_sid if jump_sid in wl_ids_pre else ""
            st.session_state["_jh_force_fetch_sid"] = jump_sid
            st.session_state["_jh_switch_to_tab1"] = True

    st.markdown(
        """<style>
        @media (max-width: 768px) {
            .block-container { padding: 0.8rem 0.65rem 2rem 0.65rem !important; }
            h1 { font-size: 1.25rem !important; }
            [data-testid="stMetricValue"] { font-size: 1.2rem !important; }
            button[data-baseweb="tab"] { font-size: 0.85rem !important; padding: 6px 8px !important; }
        }
        .jh-buy-card { background:#FFF5F5; border-left:5px solid #D93025; color:#B71C1C; padding:12px 14px; border-radius:6px; margin:6px 0; font-weight:600; }
        .jh-sell-card { background:#F2FBF5; border-left:5px solid #188038; color:#1B5E20; padding:12px 14px; border-radius:6px; margin:6px 0; font-weight:600; }
        .jh-hold-card { background:#F8F9FA; border-left:5px solid #5F6368; color:#3C4043; padding:12px 14px; border-radius:6px; margin:6px 0; font-weight:600; }
        h1 { font-size: 1.55rem !important; padding: 0.1rem 0 !important; margin-bottom: 0.2rem !important; }
        h2 { font-size: 1.2rem !important; }
        h3 { font-size: 1.05rem !important; }
        [data-testid="stMetricValue"] { font-size: 1.45rem !important; }
        </style>""",
        unsafe_allow_html=True,
    )

    st.title("📈 朱家泓技術分析量化交易系統")
    st.caption("JH Quant Trading System | 支援 MacBook 本機與 iOS Safari 區網操作")

    with st.sidebar:
        st.header("⚙️ 系統與策略參數")
        qp_stock = ""
        try:
            qp_stock = str(st.query_params.get("stock", "")).strip().upper()
        except Exception:
            pass
        if qp_stock and "jh_active_stock" not in st.session_state:
            st.session_state["jh_active_stock"] = qp_stock
        st.session_state.setdefault("jh_active_stock", "2330")
        st.session_state.setdefault("jh_in_ver", 0)

        wl_items = _load_watchlist()
        wl_map = {str(x["id"]).strip().upper(): f"{str(x['id']).strip().upper()} {x.get('name', x['id'])}" for x in wl_items if x.get("id")}

        def _on_pick_watchlist():
            picked = str(st.session_state.get("jh_wl_picker", "")).strip().upper()
            if picked:
                st.session_state["jh_active_stock"] = picked
                st.session_state["jh_in_ver"] = int(st.session_state.get("jh_in_ver", 0)) + 1
                st.session_state["_jh_force_fetch_sid"] = picked

        cur_ver = int(st.session_state.get("jh_in_ver", 0))
        with st.form("jh_stock_enter_form", clear_on_submit=False, border=False):
            col_code, col_go = st.columns([3.4, 1.1])
            raw_in = col_code.text_input(
                "輸入台股代號（按 Enter 直接下載最新K線）",
                value=str(st.session_state["jh_active_stock"]),
                max_chars=6,
                key=f"jh_stock_box_{cur_ver}",
            )
            col_go.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            submitted_code = col_go.form_submit_button("🔍", help="按 Enter 或點此立即下載最新K線", width="stretch")

        typed_clean = str(raw_in or "").strip().upper()
        if submitted_code and typed_clean:
            st.session_state["jh_active_stock"] = typed_clean
            st.session_state["jh_wl_picker"] = typed_clean if typed_clean in wl_map else ""
            st.session_state["_jh_force_fetch_sid"] = typed_clean
        elif typed_clean and typed_clean != st.session_state["jh_active_stock"]:
            st.session_state["jh_active_stock"] = typed_clean
            st.session_state["jh_wl_picker"] = typed_clean if typed_clean in wl_map else ""
            st.session_state["_jh_force_fetch_sid"] = typed_clean

        stock_id = str(st.session_state["jh_active_stock"]).strip().upper()
        try:
            if st.query_params.get("stock") != stock_id:
                st.query_params["stock"] = stock_id
        except Exception:
            pass

        if wl_map:
            if st.session_state.get("jh_wl_picker") not in ([""] + list(wl_map.keys())):
                st.session_state["jh_wl_picker"] = stock_id if stock_id in wl_map else ""
            st.selectbox(
                f"📌 我的觀察名單 ({len(wl_map)}檔)",
                options=[""] + list(wl_map.keys()),
                format_func=lambda k: "選擇觀察股快速切換..." if k == "" else wl_map.get(k, k),
                key="jh_wl_picker",
                on_change=_on_pick_watchlist,
            )

        with st.expander("🔄 觀察名單管理與手機同步", expanded=False):
            batch_txt = st.text_input("批量輸入代號 (逗號分隔)", placeholder="例: 2330, 6147, 3005, 00919", key="jh_wl_batch_in")
            bc1, bc2 = st.columns(2)
            if bc1.button("➕ 合併加入", key="jh_wl_merge_btn", width="stretch"):
                parsed = _parse_wl_sync_code(batch_txt)
                if parsed:
                    _save_watchlist(parsed + _load_watchlist())
                    st.rerun()
            if bc2.button("♻️ 覆蓋建立", key="jh_wl_rep_btn", width="stretch"):
                parsed = _parse_wl_sync_code(batch_txt)
                if parsed:
                    _save_watchlist(parsed)
                    st.rerun()
            st.text_input("📤 Mac 同步碼 (複製貼給手機)", value=_format_wl_sync_code(wl_items), key="jh_wl_exp_code")
            imp_code = st.text_input("📥 貼上手機同步碼匯入", placeholder="貼上後點下方按鈕...", key="jh_wl_imp_code")
            if st.button("✅ 匯入手機觀察名單", key="jh_wl_imp_btn", width="stretch"):
                parsed_imp = _parse_wl_sync_code(imp_code)
                if parsed_imp:
                    _save_watchlist(parsed_imp)
                    st.rerun()
            if st.button("📱 一鍵同步產生最新手機獨立版 HTML", key="jh_sync_mobile_html_btn", width="stretch"):
                try:
                    wl_now_m = _load_watchlist()
                    m_bars = {}
                    m_names = {x["id"]: x.get("name", x["id"]) for x in wl_now_m}
                    for item_m in wl_now_m[:25]:
                        sid_m = item_m["id"]
                        try:
                            df_m = load_and_analyze_stock(sid_m, "2024-01-01", 5, 0.03, adjust_split=True, allow_online_sync=False)
                            if df_m is not None and len(df_m) >= 20:
                                t_m = df_m.tail(200)
                                m_bars[sid_m] = [
                                    [
                                        str(idx_m)[:10],
                                        round(float(r_m["open"]), 2),
                                        round(float(r_m["high"]), 2),
                                        round(float(r_m["low"]), 2),
                                        round(float(r_m["close"]), 2),
                                        round(float(r_m.get("volume", 0) or 0), 1),
                                    ]
                                    for idx_m, r_m in t_m.iterrows()
                                ]
                        except Exception:
                            pass
                    tpl_path = Path.home() / "Desktop" / "JH_Quant_單檔獨立版.html"
                    if tpl_path.exists() and m_bars:
                        ht = tpl_path.read_text(encoding="utf-8")
                        pay_m = {
                            "packed_at": datetime.now(_TZ_TW).strftime("%Y-%m-%d %H:%M"),
                            "watchlist": wl_now_m,
                            "names": m_names,
                            "bars": m_bars,
                        }
                        j_m = json.dumps(pay_m, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
                        ht_new = re.sub(r"const DB_RAW = \{.*?\};", lambda _: f"const DB_RAW = {j_m};", ht, count=1, flags=re.S)
                        tpl_path.write_text(ht_new, encoding="utf-8")
                        (Path.home() / "Desktop" / "JH_Quant_Mobile_Standalone.html").write_text(ht_new, encoding="utf-8")
                        st.success(f"✅ 已同步 {len(m_bars)} 檔觀察股至桌面「JH_Quant_單檔獨立版.html」！")
                    else:
                        st.info("ℹ️ 請確認桌面已有 JH_Quant_單檔獨立版.html 封包。")
                except Exception as em:
                    st.warning(f"同步時發生錯誤：{em}")

            st.caption("☁️ GitHub Gist 雲端雙向同步 (選用)")
            gcfg = _load_gist_cfg()
            gid_in = st.text_input("Gist ID", value=gcfg.get("gist_id", ""), key="jh_gist_id")
            gtok_in = st.text_input("GitHub Token", value=gcfg.get("token", ""), type="password", key="jh_gist_tok")
            gc1, gc2 = st.columns(2)
            if gc1.button("☁️ 拉取雲端", key="jh_gist_pull", width="stretch"):
                _save_gist_cfg(gid_in, gtok_in)
                ok, msg = _pull_wl_from_gist()
                if ok:
                    st.rerun()
                else:
                    st.warning(msg)
            if gc2.button("⬆️ 推送雲端", key="jh_gist_push", width="stretch"):
                _save_gist_cfg(gid_in, gtok_in)
                ok, msg = _push_wl_to_gist(_load_watchlist())
                st.success(msg) if ok else st.warning(msg)

        # 歷史資料與波段參數（置於背景掃描/下載按鈕前或透過 session_state 讀取）
        start_date = st.selectbox(
            "歷史資料起始年",
            ["2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01", "2026-01-01"],
            index=5,
            key="jh_start_date",
        )
        show_days = st.slider("K線圖顯示近 N 個交易日", min_value=60, max_value=360, value=150, step=30)

        st.subheader("1. 波段轉折參數 (模組A)")
        pivot_n = st.slider("左右確認 K 線數 (N)", min_value=3, max_value=8, value=5)
        min_swing_pct = st.slider("最小波段轉折幅度 (%)", min_value=1.5, max_value=6.0, value=3.0, step=0.5) / 100.0

        st.subheader("2. 進出場策略設定 (模組E/F)")
        preset_col1, preset_col2, preset_col3 = st.columns(3)
        if preset_col1.button("🔥 順勢波段", key="jh_pre_swing", help="MA20月線＋前波低點防守，搭配 Bar by Bar 階梯鎖利"):
            st.session_state["jh_preset_mode"] = "swing"
        if preset_col2.button("🛡️ 穩健防守", key="jh_pre_safe", help="收盤跌破 MA10 或 MA20 即嚴格出場，固定停損 5%"):
            st.session_state["jh_preset_mode"] = "safe"
        if preset_col3.button("⚡ 積極噴出", key="jh_pre_aggr", help="放寬停損至 8% 並以 ATR 2.5 倍追蹤主升段"):
            st.session_state["jh_preset_mode"] = "aggr"
        pmode = st.session_state.get("jh_preset_mode", "")

        entry_map = {
            "精選高勝率組合（僅策略三＋策略六，且排除隔日跌破 MA20 洗盤）": "CURATED_S3_S6",
            "全部策略綜合（任一進場策略觸發）": "ALL_COMBINED",
            "策略一：盤整突破進場": "breakout",
            "策略二：回檔後重新轉強": "pullback",
            "策略三：四線多頭強勢噴出": "strong_trend",
            "策略四：均線糾結放量起漲": "ma_tangle",
            "策略五：底部頭高底高站穩月線": "bottom_reversal",
            "策略六：急跌爆量變盤線反彈": "oversold_rebound",
            "基準對照：均線多頭排列": "ma_alignment",
        }
        entry_label = st.selectbox("選擇進場策略", list(entry_map.keys()), index=0)
        entry_code = entry_map[entry_label]

        def_gain = 1.5 if pmode == "aggr" else (2.5 if pmode == "safe" else 2.0)
        def_m10 = pmode == "safe"
        def_sl = 5.0 if pmode == "safe" else (8.0 if pmode == "aggr" else 7.0)
        def_atr = 2.0 if pmode == "safe" else 2.5
        def_bbb = pmode in ("swing", "aggr")

        min_gain_pct = st.slider("回檔轉強最小紅K漲幅 (%)", min_value=1.0, max_value=5.0, value=def_gain, step=0.5)
        exit_ma10 = st.checkbox("收盤跌破 MA10 出場", value=def_m10)
        exit_ma20 = st.checkbox("收盤跌破 MA20 (月線) 出場", value=True)
        exit_swing_low = st.checkbox("跌破前波低點出場", value=True)
        fixed_sl = st.slider("固定百分比停損 (%)", min_value=3.0, max_value=15.0, value=def_sl, step=0.5) / 100.0
        atr_mult = st.slider("ATR 移動停利倍數 (0為停用)", min_value=0.0, max_value=4.0, value=def_atr, step=0.5)
        use_bbb = st.checkbox(
            "啟用 Bar by Bar 移動停利 (逐根K棒低點鎖利)",
            value=def_bbb,
            key="sb_use_bbb",
            help="波段獲利達啟動門檻進入主升段後，每日將停利線向上墊高至最近 1~2 根 K 棒低點；勾選後 K 線圖會同步畫出橘色移動停利階梯線。",
        )
        bbb_trig_sb = st.slider("Bar by Bar 啟動獲利門檻 (%)", 5, 30, 12, 1, key="sb_bbb_trig") / 100.0 if use_bbb else 0.12
        bbb_lb_sb = st.selectbox("Bar by Bar 防守 K 棒數", [1, 2], 0, format_func=lambda x: f"守最近 {x} 根 K 棒低點", key="sb_bbb_lb") if use_bbb else 1
        init_capital = st.number_input("回測初始資金 (台幣)", min_value=100_000, max_value=50_000_000, value=1_000_000, step=100_000)

        strat_cfg = StrategyConfig(
            entry_type=entry_code,
            min_gain_pct=min_gain_pct,
            exit_ma10=exit_ma10,
            exit_ma20=exit_ma20,
            exit_swing_low=exit_swing_low,
            fixed_stop_loss_pct=fixed_sl,
            atr_trailing_mult=atr_mult if atr_mult > 0 else None,
            use_bar_by_bar=use_bbb,
            bar_by_bar_trigger_pct=bbb_trig_sb,
            bar_by_bar_lookback=bbb_lb_sb,
        )

        # 觀察名單背景健檢（與右側全市場選股排行榜明確區隔，避免操作混淆）
        bg_snap = _JH_BG_SCANNER.snapshot()
        with st.expander(f"⚡ 觀察名單背景健檢（{len(wl_items)}檔｜切K線不中斷）", expanded=bool(bg_snap["running"])):
            st.caption("僅針對「我的觀察名單」於背景快速評分；全市場批次下載與選股請至右側「🏆 每日選股排行榜」分頁操作。")
            st.caption(bg_snap["status_msg"])
            if bg_snap["total"] > 0:
                st.progress(min(1.0, max(0.0, bg_snap["progress"] / max(1, bg_snap["total"]))))
            if st.button("🚀 啟動觀察名單背景健檢", key="jh_bg_scan_start", width="stretch", disabled=bool(bg_snap["running"])):
                wl_bg = _load_watchlist()
                _JH_BG_SCANNER.start(
                    wl_bg,
                    lambda s, n: _jh_safe_bg_eval(s, n, start_date, int(pivot_n), float(min_swing_pct), strat_cfg),
                )
                st.info("⚡ 已在背景啟動觀察名單健檢，切換個股 K 線不會中斷")
            if bg_snap["results"]:
                bg_df = pd.DataFrame(bg_snap["results"])
                ev_bg = st.dataframe(
                    bg_df,
                    key="_jh_bg_scan_tbl",
                    width="stretch",
                    hide_index=True,
                    on_select="rerun",
                    selection_mode="single-row",
                )
                _sext._handle_table_row_jump(ev_bg, bg_df, "bg_scan")

        if st.button("🔄 立即抓取今日最新K線", width="stretch"):
            _sext.quick_sync_active(active_stock_id=stock_id)
            st.rerun()
        if st.session_state.get("_jh_sync_msg"):
            st.success(st.session_state.pop("_jh_sync_msg"))
        adjust_split = st.checkbox("自動還原分割／反分割缺口", value=True, help="修正如 00662、0050 等 ETF 分割造成的股價斷層與假空頭訊號")

    stock_list = _get_stock_list_cached()
    name_match = stock_list[stock_list["stock_id"] == stock_id] if (not stock_list.empty and "stock_id" in stock_list.columns) else pd.DataFrame()
    stock_name = str(name_match.iloc[0]["stock_name"]) if not name_match.empty else ""
    stock_mkt = str(name_match.iloc[0]["type"]) if (not name_match.empty and "type" in name_match.columns) else "twse"

    tab1, tab2, tab3 = st.tabs(["📊 個股技術診斷與K線", "🧪 歷史回測與績效分析", "🏆 每日選股排行榜"])

    # ==========================================
    # Tab 1: 個股技術診斷與 K 線圖
    # ==========================================
    force_sid = st.session_state.pop("_jh_force_fetch_sid", None)
    last_synced_key = st.session_state.get("_jh_last_synced_key")
    need_live_sync = (force_sid == stock_id) or (last_synced_key != (stock_id, start_date))
    sync_ver = int(st.session_state.get("_jh_sync_ver", 0))

    with tab1:
        if need_live_sync:
            with st.spinner(f"🔄 正在下載 {stock_id} {stock_name} 最新 K 線與即時報價..."):
                _ensure_latest_stock_synced(stock_id, start_date, market_type=stock_mkt)
            sync_ver += 1
            st.session_state["_jh_sync_ver"] = sync_ver
            st.session_state["_jh_last_synced_key"] = (stock_id, start_date)

        with st.spinner(f"正在分析 {stock_id} {stock_name} 歷史K線與技術結構..."):
            df_raw = load_and_analyze_stock(
                stock_id,
                start_date,
                pivot_n,
                min_swing_pct,
                adjust_split=adjust_split,
                _sync_ver=sync_ver,
            )
            sn = df_raw.attrs.get("split_notes") or (
                [df_raw["_split_notes"].iloc[-1]] if ("_split_notes" in df_raw.columns and df_raw["_split_notes"].iloc[-1]) else []
            )
            if sn:
                st.info("🔄 **已自動還原分割／反分割缺口**：" + "；".join(sn))

        if df_raw.empty:
            st.error(f"找不到股票代號 {stock_id} 的資料，請確認代號是否正確。")
        else:
            df = JHStrategyEngine(strat_cfg).apply_signals(df_raw)
            latest = df.iloc[-1]
            latest_dt = df.index[-1].strftime("%Y-%m-%d")

            tot_score, s_trend, s_ma, s_vol, s_stage, s_rr = _calc_jh_dynamic_scores(df, fixed_sl)
            close_now = float(latest["close"])
            eff_stop_now = _jh_effective_stop(close_now, float(latest.get("suggested_stop_loss", 0) or 0), fixed_sl)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric(f"{stock_id} {stock_name} ({latest_dt})", f"{close_now:.2f} 元", f"{float(latest['daily_return_pct']):+.2f}%")
            c2.metric("K線趨勢結構", str(latest["trend_label"]), str(latest["ma_alignment"]))
            c3.metric("所處股價階段", str(latest["stage"]), f"信心度 {latest['stage_confidence']}%")
            c4.metric("100分制技術評分", f"{tot_score:.1f} 分", f"防守停損: {eff_stop_now:.2f}")

            if latest["pending_conditions"] != "條件已完整確認":
                st.info(f"💡 **階段待確認條件**：{latest['pending_conditions']}")

            wl_now = _load_watchlist()
            is_watched = any(x.get("id") == stock_id for x in wl_now)
            wl_col1, wl_col2 = st.columns([3, 1])
            with wl_col1:
                wl_tags = "、".join([f"{x['id']} {x.get('name', '')}".strip() for x in wl_now[:8]])
                st.caption(f"目前觀察名單共 {len(wl_now)} 檔：{wl_tags}" if wl_now else "目前觀察名單共 0 檔標的｜點擊右側按鈕即可加入")
            with wl_col2:
                btn_lbl = f"★ 已在觀察名單（移出 {stock_id}）" if is_watched else f"⭐ 將 {stock_id} 納入觀察名單"
                st.button(btn_lbl, key=f"wl_toggle_btn_{stock_id}", on_click=_toggle_watchlist_item, args=(stock_id, stock_name or stock_id), width="stretch")

            fig_k, banner_html, n_bars_vis = plot_kline_chart(
                df,
                stock_id,
                stock_name,
                show_days=show_days,
                entry_label=entry_label,
                strat_cfg=strat_cfg,
                sync_ver=sync_ver,
            )
            if banner_html:
                st.markdown(banner_html, unsafe_allow_html=True)

            st.plotly_chart(
                fig_k,
                key=f"jh_main_kline_chart_{sync_ver}",
                config={
                    "displayModeBar": True,
                    "scrollZoom": False,
                    "editable": False,
                    "edits": {
                        "annotationTail": True,
                        "annotationPosition": False,
                        "annotationText": False,
                        "axisTitleText": False,
                        "titleText": False,
                        "legendPosition": False,
                        "legendText": False,
                        "shapePosition": False,
                    },
                },
            )
            _inject_lightweight_hover_script(f"{stock_id}_{n_bars_vis}_{id(fig_k)}", n_bars_vis)

            if tot_score >= 75:
                grade_badge = f"🔴 多頭強勢區（{tot_score:.1f} / 100 分｜適合順勢偏多操作）"
            elif tot_score >= 55:
                grade_badge = f"🟡 震盪觀察區（{tot_score:.1f} / 100 分｜等待帶量表態或回測守穩）"
            else:
                grade_badge = f"🟢 偏空防守區（{tot_score:.1f} / 100 分｜嚴守停損、保留現金為宜）"

            st.subheader(f"📋 100分制量化評分細項拆解 — {grade_badge}")
            score_cols = st.columns(5)
            vr_now = float(latest.get("volume", 0) or 0) / max(1.0, float(latest.get("vma20", 1) or 1))
            dims = [
                ("1. K線趨勢", s_trend, 30.0, str(latest.get("trend_label", "波段結構"))),
                ("2. 均線排列", s_ma, 25.0, str(latest.get("ma_alignment", "均線方向"))),
                ("3. 量價關係", s_vol, 20.0, f"量比 {vr_now:.2f}x"),
                ("4. 股價階段", s_stage, 15.0, str(latest.get("stage", "位階判定"))),
                ("5. 風報比空間", s_rr, 10.0, f"停損 {eff_stop_now:.2f} 元"),
            ]
            for ci, (d_title, d_val, d_max, d_note) in enumerate(dims):
                with score_cols[ci]:
                    st.metric(f"{d_title} ({int(d_max)}分)", f"{d_val:.1f} 分", delta=d_note, delta_color="off")
                    st.progress(min(1.0, max(0.0, float(d_val) / d_max)))

            st.markdown("---")
            st.subheader("🧭 朱家泓技術分析情況與實戰操作建議")
            col_left, col_right = st.columns(2)
            risk_pct = max(0.5, (close_now - eff_stop_now) / max(1e-6, close_now) * 100.0)
            target_price = _jh_twse_tick(close_now + (close_now - eff_stop_now) * 2.5, "nearest")
            m20_now = float(latest.get("ma20", close_now) or close_now)
            entry_sig = bool(latest.get("entry_signal", False))
            entry_reason = str(latest.get("entry_reason", "") or "符合順勢轉強條件")
            sep = "\n\n"

            with col_left:
                st.info(
                    sep.join([
                        "**【目前盤勢與技術結構分析】**",
                        f"- **趨勢方向**：{latest.get('trend_label', '多頭趨勢')}",
                        f"- **均線排列**：{latest.get('ma_alignment', '四線多頭排列')}",
                        f"- **股價階段**：{latest.get('stage', '主升段')}（信心度 {latest.get('stage_confidence', 85)}%）",
                        f"- **量價與確認條件**：{latest.get('pending_conditions', '觀察成交量與均線支撐')}",
                    ])
                )

            with col_right:
                if entry_sig:
                    st.error(
                        sep.join([
                            "**【操作策略建議：符合買進訊號 ✅】**",
                            f"- **觸發策略**：{entry_label.split('（')[0]}（{entry_reason}）",
                            f"- **建議進場條件**：明日開盤站穩 MA20（`{m20_now:.2f}` 元）之上買進",
                            f"- **防守停損價位**：`{eff_stop_now:.2f}` 元（風險幅度約 `{risk_pct:.2f}%`）",
                            f"- **風報比目標 (1:2.5)**：`{target_price:.2f}` 元",
                        ])
                    )
                else:
                    st.warning(
                        sep.join([
                            "**【操作策略建議：觀望等待買點 ⏳】**",
                            f"- **目前狀態**：尚未觸發「{entry_label.split('（')[0]}」買進訊號",
                            f"- **觀察重點**：{entry_reason}",
                            f"- **防守停損參考**：`{eff_stop_now:.2f}` 元（跌破需嚴格執行停損紀律）",
                            f"- **風報比目標 (1:2.5)**：`{target_price:.2f}` 元",
                        ])
                    )

    # ==========================================
    # Tab 2: 歷史回測與績效分析
    # ==========================================
    with tab2:
        if df_raw.empty:
            st.warning("請先於左側輸入有效的股票代號。")
        else:
            st.subheader(f"🧪 {stock_id} {stock_name} — 歷史回測報告 ({entry_label})")
            bc1, bc2, bc3 = st.columns([1.8, 1.1, 1.1])
            pm_lbl = bc1.radio(
                "⚖️ 資金控管與移動停利模式",
                ["單筆波段標準模式（原始驗證版）", "🔥 阿魯米 Try & Error（3:5:2 加碼 ＋ Bar by Bar 停利）"],
                horizontal=True,
                key="bt_position_mode_ui",
            )
            is_arami = "阿魯米" in pm_lbl
            bbb_pct = bc2.slider("Bar by Bar 啟動獲利 (%)", 5, 30, 12, 1, disabled=not is_arami)
            bbb_n = bc3.selectbox("Bar by Bar 防守 K 棒數", [1, 2], 0, format_func=lambda x: f"守最近 {x} 根低點", disabled=not is_arami)

            bt_cfg = dataclasses.replace(
                strat_cfg,
                position_mode="arami_352" if is_arami else "single",
                bar_by_bar_trigger_pct=float(bbb_pct) / 100.0,
                bar_by_bar_lookback=int(bbb_n),
            )
            bt_res = TaiwanBacktestEngine(initial_capital=init_capital, strategy_config=bt_cfg).run(df_raw, stock_id=stock_id)
            bench_series = _load_benchmark_close("006208", start_date)
            metrics = PerformanceAnalyzer.evaluate(bt_res, benchmark_series=bench_series if not bench_series.empty else None)

            if is_arami:
                base_cfg = dataclasses.replace(strat_cfg, position_mode="single")
                bm = PerformanceAnalyzer.evaluate(
                    TaiwanBacktestEngine(init_capital, base_cfg).run(df_raw, stock_id=stock_id),
                    benchmark_series=bench_series if not bench_series.empty else None,
                )
                dr = round(float(metrics["總報酬率(%)"]) - float(bm["總報酬率(%)"]), 2)
                dm = round(float(metrics["最大回撤_MDD(%)"]) - float(bm["最大回撤_MDD(%)"]), 2)
                st.info(
                    f"📊 **阿魯米 3:5:2 vs. 單筆模式即時對照**：總報酬 **{metrics['總報酬率(%)']}%**（單筆 `{bm['總報酬率(%)']}%`，差異 **{dr:+.2f}%**）"
                    f"｜盈虧比 **{metrics['盈虧比']}**（單筆 `{bm['盈虧比']}`）"
                    f"｜MDD **{metrics['最大回撤_MDD(%)']}%**（單筆 `{bm['最大回撤_MDD(%)']}%`，變化 **{dm:+.2f}%**）"
                )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("總報酬率", f"{metrics['總報酬率(%)']}%", f"年化 CAGR: {metrics['年化報酬率_CAGR(%)']}%")
            m2.metric("勝率 / 盈虧比", f"{metrics['勝率(%)']}%", f"盈虧比: {metrics['盈虧比']}")
            m3.metric("最大資金回撤 (MDD)", f"{metrics['最大回撤_MDD(%)']}%", f"Sharpe: {metrics['Sharpe_Ratio']}")
            m4.metric("買進持有對照", f"{metrics['買進持有報酬(%)']}%", f"006208基準: {metrics['大盤基準_006208報酬(%)']}%")

            eq_df = bt_res.equity_curve
            fig_eq = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.68, 0.32])
            fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["total_equity"], name="策略總淨值", line=dict(color="#e74c3c", width=2.2)), row=1, col=1)
            fig_eq.add_trace(go.Scatter(x=bt_res.buy_hold_curve.index, y=bt_res.buy_hold_curve, name="買進並持有", line=dict(color="#7f8c8d", width=1.5, dash="dash")), row=1, col=1)
            fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["drawdown_pct"], name="資金回撤 (%)", fill="tozeroy", line=dict(color="#3498db", width=1.2)), row=2, col=1)
            fig_eq.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified", dragmode=False)
            fig_eq.update_yaxes(title_text="資產淨值 (元)", row=1, col=1)
            fig_eq.update_yaxes(title_text="回撤 (%)", row=2, col=1)
            st.plotly_chart(fig_eq, key="jh_backtest_eq_chart")

            col_left, col_right = st.columns([1, 2])
            with col_left:
                st.markdown("**📊 完整績效統計表**")
                stat_df = pd.DataFrame([(k, str(v)) for k, v in metrics.items()], columns=["評估指標", "數值"])
                st.dataframe(stat_df, hide_index=True, width="stretch")
            with col_right:
                st.markdown(f"**📜 歷史交易紀錄明細 (共 {len(bt_res.trades)} 筆)**")
                if not bt_res.trades.empty:
                    st.dataframe(bt_res.trades, hide_index=True, width="stretch")
                else:
                    st.info("此參數設定在回測期間內未觸發完整買賣交易。")

    # ==========================================
    # Tab 3: 每日選股排行榜（統一兩步驟：步驟一準備資料 → 步驟二高併發掃描）
    # ==========================================
    with tab3:
        st.subheader("🏆 每日技術分析選股排行榜")
        st.caption("統一於此頁管理「選股名單 → 資料下載 → 條件掃描」，避免左右兩邊選項衝突而漏掃標的。")

        # --- 區塊一：選擇掃描範圍（單一真相來源） ---
        st.markdown("#### ① 選擇選股範圍與資料完整度")
        sc_col1, sc_col2 = st.columns([2.6, 1.2])
        scan_mode = sc_col1.radio(
            "掃描標的範圍",
            [
                "🌐 台灣全市場（上市＋上櫃）",
                "📌 我的觀察名單",
                "💾 僅掃描本機已快取股票",
                "✏️ 自訂股票代號清單",
            ],
            horizontal=True,
            key="jh_tab3_scan_mode",
        )
        include_etf_ui = sc_col2.checkbox(
            "📈 一併納入 00xxx ETF",
            value=False,
            key="screener_include_etf",
            help="同時控制「步驟一下載」與「步驟二掃描」是否納入所有 00xxx ETF（含債券與主動型 ETF）。",
        )
        exclude_non_stock = not include_etf_ui

        custom_input = ""
        if scan_mode == "✏️ 自訂股票代號清單":
            custom_input = st.text_input(
                "請輸入代號（以逗號分隔，預設為 15 檔精選代表股池）",
                value=", ".join(BLUE_CHIP_POOL),
                key="jh_tab3_custom_input",
            )

        # 即時解析本次目標清單與本機覆蓋率（下載與掃描完全共用同一份清單）
        local_cached_set = _get_local_cached_ticker_set()
        if scan_mode == "🌐 台灣全市場（上市＋上櫃）":
            scope_targets = _get_full_tw_scan_tickers(min_vol_lots=0, smart_prefilter=False, include_etf=include_etf_ui)
        elif scan_mode == "📌 我的觀察名單":
            scope_targets = [x["id"] for x in _load_watchlist()]
            if exclude_non_stock:
                scope_targets = [x for x in scope_targets if not str(x).startswith("00")]
        elif scan_mode == "💾 僅掃描本機已快取股票":
            scope_targets = sorted(local_cached_set, key=lambda x: (1 if x.startswith("00") else 0, x))
            if exclude_non_stock:
                scope_targets = [x for x in scope_targets if not str(x).startswith("00")]
        else:
            scope_targets = [x.strip().upper() for x in re.split(r"[,，\s]+", custom_input) if x.strip()]
            if exclude_non_stock:
                scope_targets = [x for x in scope_targets if not str(x).startswith("00")]

        scope_targets = [t for t in scope_targets if t not in DELISTED_IDS]
        cached_in_scope = [t for t in scope_targets if t in local_cached_set]
        missing_in_scope = [t for t in scope_targets if t not in local_cached_set]
        excluded_unfetchable = sorted(_load_unfetchable_tickers() - local_cached_set)

        k1, k2, k3 = st.columns(3)
        k1.metric("📋 本次目標名單總數", f"{len(scope_targets):,} 檔")
        k2.metric("💾 本機已快取資料", f"{len(cached_in_scope):,} 檔")
        k3.metric("⏳ 尚未下載至本機", f"{len(missing_in_scope):,} 檔")

        # 顯示前一次步驟一下載完成後的回饋訊息（避免被 st.rerun() 洗掉）
        dl_fb = st.session_state.pop("_jh_dl_feedback", None)
        if dl_fb:
            st.success(dl_fb)

        # --- 步驟一：本機資料準備（永遠與上方所選範圍 100% 一致） ---
        if missing_in_scope:
            st.warning(
                f"💡 目前目標名單共 **{len(scope_targets):,}** 檔，其中 **{len(missing_in_scope):,}** 檔尚未下載至本機。"
                "建議先點下方「📥 補下載未快取標的」補齊，再用「純本機極速掃描」即可完整納入所有股票！"
            )
        if excluded_unfetchable and scan_mode == "🌐 台灣全市場（上市＋上櫃）":
            st.caption(
                f"ℹ️ 已自動排除 **{len(excluded_unfetchable)}** 檔已下市、清算或暫無行情來源的標的（3 天後自動複查；如需立即重試請點右側「重整官方名單」）。"
            )
        dl_b1, dl_b2, dl_b3 = st.columns([2.2, 2.2, 1.1])
        btn_dl_missing = dl_b1.button(
            f"📥 步驟一：僅補下載尚未快取的 {len(missing_in_scope):,} 檔" if missing_in_scope else "✅ 本清單已全數下載至本機",
            key="jh_tab3_dl_missing",
            disabled=(len(missing_in_scope) == 0),
            width="stretch",
        )
        btn_dl_all = dl_b2.button(
            f"🔄 步驟一：將本清單全部 {len(scope_targets):,} 檔更新至最新日K",
            key="jh_tab3_dl_all",
            disabled=(len(scope_targets) == 0),
            width="stretch",
        )
        btn_refresh_univ = dl_b3.button(
            "🔁 重整官方名單",
            key="jh_tab3_refresh_univ",
            help="立即向證交所／櫃買中心 OpenAPI 重新同步最新上市櫃＋ETF 現役名單，並清除暫無資料快取。",
            width="stretch",
        )

        if btn_refresh_univ:
            for p_rm in (Path("data/tw_all_tickers_cache.json"), Path("data/unfetchable_tickers.json")):
                try:
                    if p_rm.exists():
                        p_rm.unlink()
                except Exception:
                    pass
            st.cache_data.clear()
            st.session_state["_jh_dl_feedback"] = "✅ 已重新同步證交所／櫃買中心最新現役名單！"
            st.rerun()

        if btn_dl_missing or btn_dl_all:
            dl_list = missing_in_scope if btn_dl_missing else scope_targets
            dl_status = st.empty()
            dl_prog = st.progress(0.0)
            dl_status.caption(f"⏳ 開始批次下載／同步共 {len(dl_list):,} 檔標的（12 執行緒分批併發）...")
            ok_n, err_n = _jh_fast_stage1_download(dl_list, start_date, progress_bar=dl_prog, status_box=dl_status)
            st.cache_data.clear()
            st.session_state["_jh_dl_feedback"] = (
                f"✅ 步驟一資料準備完成（共 {len(dl_list):,} 檔）：成功下載／更新 {ok_n:,} 檔、略過／無行情來源 {err_n:,} 檔。"
                "請接著執行下方「步驟二」掃描！"
            )
            st.rerun()

        st.markdown("---")
        st.markdown("#### ② 設定篩選條件並執行掃描")
        entry_short = entry_label.split("（")[0] if "（" in entry_label else entry_label
        st.info(f"🎯 **目前套用進場策略（完全同步左側邊欄設定）**：`{entry_label}`")

        # 清楚二選一的資料來源模式
        data_fetch_mode = st.radio(
            "資料讀取模式",
            [
                "⚡ 純本機快取極速掃描（推薦：不連網，數秒掃完已下載標的）",
                "🌐 邊掃邊連線補抓／更新（自動補下載缺漏股，全市場耗時較長）",
            ],
            horizontal=True,
            key="jh_tab3_fetch_mode",
        )
        auto_update_ui = data_fetch_mode.startswith("🌐")

        col_s1, col_s2, col_s3 = st.columns(3)
        min_score_ui = col_s1.slider("最低技術評分篩選（0 = 不限）", 0, 90, 60, 5)
        min_lots_ui = col_s2.number_input("最低20日均量 (張，0 = 不限)", min_value=0, max_value=500000, value=200, step=50, key="jh_min_lots")
        use_fast_vol_prefilter = col_s3.checkbox(
            "⚡ 純本機均量初篩加速",
            value=False,
            disabled=(auto_update_ui or min_lots_ui <= 0),
            key="full_tw_fast_vol",
            help="勾選時先讀取快取成交量欄位跳過遠低於均量門檻的冷門股；未勾選則逐檔完整計算，絕不漏算任何一檔。",
        )

        cur_c1, cur_c2 = st.columns(2)
        only_entry_sig = cur_c1.checkbox(
            f"🎯 僅列出觸發「{entry_short}」買進訊號標的",
            value=False,
            key="screener_only_curated_sig",
            help="未勾選：列出所有符合評分與均量門檻的標的，並依左側所選策略標註買賣／觀察訊號；勾選：僅保留今日觸發左側所選策略買訊（或昨日買訊且今日站穩 MA20）之標的。",
        )
        include_nextday_sell = cur_c2.checkbox(
            "🚨 同時列出「明日開盤賣出警戒」標的",
            value=False,
            key="screener_include_nextday_sell",
            help="當日收盤新跌破 MA20 月線或防守停損線時，同步列入提示明日開盤執行賣出。",
        )

        dt_col1, dt_col2 = st.columns([1.3, 1.7])
        screen_date_mode = dt_col1.radio(
            "📅 選股基準日期模式",
            ["最新交易日（即時／最新收盤）", "指定歷史日期（時光機回溯選股）"],
            horizontal=True,
            key="jh_screen_date_mode",
        )
        screen_target_date = None
        if screen_date_mode == "指定歷史日期（時光機回溯選股）":
            today_d = datetime.now(_TZ_TW).date()
            screen_target_date = dt_col2.date_input(
                "選擇歷史基準日期（自動對齊最近交易日）",
                value=today_d - timedelta(days=14),
                min_value=today_d - timedelta(days=270),
                max_value=today_d,
                key="jh_screen_target_date",
            )
        else:
            dt_col2.caption("💡 切換為「指定歷史日期」可回溯過去任一交易日的選股榜單，並自動計算基準日至今漲跌幅。")

        if screen_date_mode == "指定歷史日期（時光機回溯選股）":
            bcol1, bcol2 = st.columns(2)
            run_daily = bcol1.button(f"🚀 步驟二：執行時光機選股（含至今績效，目標 {len(scope_targets):,} 檔）", width="stretch")
            run_hist = bcol2.button(f"🕰️ 步驟二：執行純歷史選股（僅歷史K線，目標 {len(scope_targets):,} 檔）", type="primary", width="stretch")
        else:
            run_daily = st.button(f"🚀 步驟二：開始掃描選股排行榜（共 {len(scope_targets):,} 檔）", type="primary", width="stretch")
            run_hist = False

        if run_daily or run_hist:
            pure_hist = bool(run_hist)
            _sext.begin_scan(pure_hist=pure_hist)
            _sext.set_cutoff(screen_target_date)
            if auto_update_ui:
                st.cache_data.clear()

            slist = _get_stock_list_cached()
            ncol = next((c for c in ("stock_name", "name") if c in slist.columns), None)
            nmap = dict(zip(slist["stock_id"].astype(str), slist[ncol].astype(str))) if (ncol and not slist.empty) else {}
            nmap.update(_load_official_name_map())
            mkt_map = dict(zip(slist["stock_id"].astype(str), slist["type"].astype(str))) if ("type" in slist.columns and not slist.empty) else {}

            targets = list(scope_targets)

            # 若選擇「邊掃邊連線更新」，且為最新交易日，先同步清單（全市場也批次處理，不再因 >150 檔被靜默跳過）
            if auto_update_ui and screen_target_date is None and len(targets) > 0:
                sync_status = st.empty()
                sync_prog = st.progress(0.0)
                sync_status.caption(f"🔄 正在連線同步 {len(targets):,} 檔最新日K資料...")
                _jh_fast_stage1_download(targets, start_date, progress_bar=sync_prog, status_box=sync_status)
                sync_prog.empty()
                sync_status.empty()
                st.cache_data.clear()
                local_cached_set = _get_local_cached_ticker_set()

            # 嚴格依據左側邊欄選擇的進出場策略設定執行（不再私下覆寫為固定策略）
            scan_engine = JHStrategyEngine(strat_cfg)
            require_ma20_today = strat_cfg.entry_type == "CURATED_S3_S6"
            use_m10_s = bool(strat_cfg.exit_ma10)
            use_m20_s = bool(strat_cfg.exit_ma20)
            use_plo_s = bool(strat_cfg.exit_swing_low)
            cutoff_str = screen_target_date.strftime("%Y-%m-%d") if screen_target_date is not None else None

            def _chk_bar_exit(b: pd.Series) -> Tuple[bool, str]:
                bc = float(b["close"])
                bm5 = float(b.get("ma5", bc) or bc)
                bm10 = float(b.get("ma10", bc) or bc)
                bm20 = float(b.get("ma20", bc) or bc)
                bstp = float(b.get("suggested_stop_loss", 0) or 0)
                if bool(b.get("tech_exit_signal", False)):
                    return True, str(b.get("tech_exit_reason", "策略賣出訊號") or "策略賣出訊號")
                if use_m10_s and bm10 > 0 and bc < bm10 and bc < bm5:
                    return True, f"跌破MA10({bm10:.2f})"
                if use_m20_s and bm20 > 0 and bc < bm20:
                    return True, f"跌破MA20({bm20:.2f})"
                if use_plo_s and bstp > 0 and bc < bstp:
                    return True, f"跌破停損({bstp:.2f})"
                return False, ""

            def _scan_one_ticker(sid: str) -> Tuple[str, Optional[Dict[str, Any]], Optional[Tuple[str, float, str]], Optional[str]]:
                """回傳 (status_tag, row_dict, candidate_info, err_msg)。"""
                try:
                    if (not auto_update_ui) and (sid not in local_cached_set):
                        return "no_cache", None, None, None
                    # 僅當使用者明確勾選「純本機均量初篩加速」才執行預篩，絕不私下跳過
                    if use_fast_vol_prefilter and (not auto_update_ui) and min_lots_ui > 0:
                        if not quick_cache_vol_ok(sid, float(min_lots_ui)):
                            return "low_vol", None, None, None

                    m_type_s = mkt_map.get(sid, "twse")
                    # 步驟一或前置同步已完成下載，分析階段直接讀本機快取以達最高併發速度
                    try:
                        df_s = _analyze_stock_core(
                            sid,
                            start_date,
                            pivot_n,
                            min_swing_pct,
                            adjust_split=adjust_split,
                            allow_online_sync=False,
                            market_type=m_type_s,
                            cutoff_date=cutoff_str,
                        )
                    except Exception:
                        df_s = _analyze_stock_core(
                            sid,
                            start_date,
                            pivot_n,
                            min_swing_pct,
                            adjust_split=False,
                            allow_online_sync=False,
                            market_type=m_type_s,
                            cutoff_date=cutoff_str,
                        )
                    if cutoff_str is not None and not df_s.empty:
                        df_s = df_s[df_s.index.strftime("%Y-%m-%d") <= cutoff_str]
                    if df_s.empty or len(df_s) < 20:
                        return "short", None, None, None

                    df_s = scan_engine.apply_signals(df_s)
                    lt = df_s.iloc[-1]
                    prev_bar = df_s.iloc[-2] if len(df_s) >= 2 else lt
                    vma_lots = round(float(lt.get("vma20", 0) or 0), 1)
                    if min_lots_ui > 0 and vma_lots < float(min_lots_ui):
                        return "low_vol", None, None, None

                    ma20_now = float(lt.get("ma20", 0) or 0)
                    close_now_s = float(lt["close"])
                    stp_now = _jh_effective_stop(close_now_s, float(lt.get("suggested_stop_loss", 0) or 0), fixed_sl)
                    above_ma20 = (ma20_now <= 0) or (close_now_s >= ma20_now)
                    sig_today = bool(lt.get("entry_signal", False)) and (above_ma20 if require_ma20_today else True)
                    sig_yest = (len(df_s) >= 2) and bool(prev_bar.get("entry_signal", False)) and above_ma20

                    exit_today, exit_rsn_s = _chk_bar_exit(lt)
                    exit_yest, _ = _chk_bar_exit(prev_bar) if len(df_s) >= 2 else (False, "")
                    fresh_sell = exit_today and (not exit_yest)

                    tot, *_ = _calc_jh_dynamic_scores(df_s, fixed_sl)
                    cand_info = (sid, tot, nmap.get(sid, "")) if cutoff_str is not None else None

                    if only_entry_sig and not (sig_today or sig_yest or (include_nextday_sell and fresh_sell)):
                        return "filtered", None, cand_info, None
                    if tot < float(min_score_ui) and not (include_nextday_sell and fresh_sell):
                        return "filtered", None, cand_info, None

                    if sig_yest and not sig_today:
                        rsn_txt = str(prev_bar.get("entry_reason") or entry_short).strip()
                        next_act = "🔴 明日開盤買進（昨日買訊＋今日站穩MA20）"
                        sig_label = f"✅ 昨日觸發({rsn_txt})/今日站穩MA20"
                    elif sig_today:
                        rsn_txt = str(lt.get("entry_reason") or entry_short).strip()
                        next_act = "🔴 明日開盤買進（今日新觸發，留意開盤站穩MA20）"
                        sig_label = f"🔴 今日觸發({rsn_txt})/待明日確認"
                    elif exit_today:
                        next_act = f"🟢 明日開盤賣出（{exit_rsn_s}）"
                        sig_label = f"🟢 賣出警戒：{exit_rsn_s}"
                    else:
                        next_act = "⏳ 明日續抱／觀望"
                        sig_label = "⏳ 觀察等待"

                    sname = nmap.get(sid)
                    if not sname or sname == sid:
                        sname = _tm.resolve_stock_name(sid)

                    return "matched", {
                        "股票代號": sid,
                        "股票名稱": sname,
                        "明日開盤操作建議": next_act,
                        "資料日期": df_s.index[-1].strftime("%Y-%m-%d"),
                        "收盤價": round(close_now_s, 2),
                        "漲跌幅(%)": round(float(lt.get("daily_return_pct", 0) or 0), 2),
                        "100分制評分": tot,
                        "策略訊號與洗盤確認": sig_label,
                        "K線趨勢": lt.get("trend_label", ""),
                        "均線排列": lt.get("ma_alignment", ""),
                        "股價階段": lt.get("stage", ""),
                        "20日均量(張)": vma_lots,
                        "防守停損": round(stp_now, 2),
                    }, cand_info, None
                except Exception as err:
                    return "error", None, None, f"{sid}: {err}"

            # 高併發純本機掃描（60 檔分批、12 執行緒）並完整統計各階段篩選漏斗
            rows: List[Dict[str, Any]] = []
            scan_errs: List[str] = []
            stat_counts = {"matched": 0, "filtered": 0, "low_vol": 0, "no_cache": 0, "short": 0, "error": 0}
            total_t = len(targets)
            done_t = 0
            chunk_sz = 60
            prog = st.progress(0.0, text=f"⚡ 準備併發掃描 {total_t:,} 檔標的...")

            for start_i in range(0, total_t, chunk_sz):
                batch = targets[start_i : start_i + chunk_sz]
                ex_scan = _cf.ThreadPoolExecutor(max_workers=12)
                try:
                    fmap_scan = {ex_scan.submit(_scan_one_ticker, s): s for s in batch}
                    try:
                        for fut in _cf.as_completed(fmap_scan, timeout=40.0):
                            done_t += 1
                            try:
                                tag, row_out, cand_info, err_msg = fut.result(timeout=6.0)
                                stat_counts[tag] = stat_counts.get(tag, 0) + 1
                                if cand_info is not None:
                                    _sext.record_candidate(*cand_info)
                                if row_out is not None:
                                    rows.append(row_out)
                                if err_msg:
                                    scan_errs.append(err_msg)
                            except Exception as e:
                                stat_counts["error"] += 1
                                scan_errs.append(f"{fmap_scan[fut]}: {e.__class__.__name__}")
                    except _cf.TimeoutError:
                        rem = [s for f, s in fmap_scan.items() if not f.done()]
                        done_t = min(total_t, start_i + len(batch))
                        stat_counts["error"] += len(rem)
                        scan_errs.extend(f"{s}: 逾時略過" for s in rem)
                finally:
                    ex_scan.shutdown(wait=False, cancel_futures=True)

                analyzed_now = stat_counts["matched"] + stat_counts["filtered"] + stat_counts["low_vol"]
                prog.progress(
                    min(1.0, done_t / max(1, total_t)),
                    text=f"⚡ 併發掃描中 ({done_t:,}/{total_t:,})｜已分析 {analyzed_now:,} 檔｜符合條件 {len(rows):,} 檔",
                )

            prog.empty()

            # 完整掃描統計明細（交由統一的 render_cached_scan 渲染，確保點選任一列皆能穩定觸發跳轉）
            analyzed_total = stat_counts["matched"] + stat_counts["filtered"] + stat_counts["low_vol"]
            vol_passed = stat_counts["matched"] + stat_counts["filtered"]
            summary_detail = (
                f"套用策略：**{entry_short}**｜"
                f"目標名單 **{total_t:,}** 檔 → 成功分析 **{analyzed_total:,}** 檔"
                f"（均量達標 **{vol_passed:,}** 檔、低於均量 **{stat_counts['low_vol']:,}** 檔）"
                f"→ 最終符合評分與訊號條件 **{len(rows):,}** 檔"
            )

            if stat_counts["no_cache"] > 0:
                st.warning(
                    f"⚠️ 本次有 **{stat_counts['no_cache']:,}** 檔因本機尚未下載資料而被略過。"
                    "請點擊上方「📥 步驟一：僅補下載尚未快取的標的」即可將全市場所有股票完整納入掃描！"
                )
            if scan_errs:
                with st.expander(f"ℹ️ 已自動略過 {len(scan_errs)} 檔無資料、下市或逾時標的", expanded=False):
                    st.caption("；".join(scan_errs[:80]))

            rank_df = pd.DataFrame(rows).sort_values("100分制評分", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()
            if not rank_df.empty:
                rank_df = _tm.enrich_forward_perf(rank_df)

            if rank_df.empty:
                has_fallback = False
                if cutoff_str is not None:
                    has_fallback = _sext.render_zero_match(min_score_ui, summary_detail=summary_detail)
                if not has_fallback:
                    st.session_state["_jh_cache_cleared"] = True
                    st.info(f"📊 **本次掃描完整統計**：{summary_detail}")
                    st.warning("無符合篩選門檻的標的，可嘗試調低「最低技術評分」或「最低 20 日均量」，或取消「僅列出買進訊號標的」。")
            else:
                Path("data/reports").mkdir(parents=True, exist_ok=True)
                out_csv = Path(f"data/reports/JH_Screener_{rank_df['資料日期'].max()}.csv")
                rank_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
                banner_msg = f"掃描完成！共分析 {analyzed_total:,}/{total_t:,} 檔，篩選出 {len(rank_df):,} 檔合格標的（報告已存檔至 `{out_csv}`）。"

                tm_metrics = None
                if cutoff_str is not None and not pure_hist and "基準日至今漲跌(%)" in rank_df.columns:
                    valid_rets = [float(r) for r in rank_df["基準日至今漲跌(%)"].dropna()]
                    if valid_rets:
                        avg_ret = sum(valid_rets) / len(valid_rets)
                        win_cnt = sum(1 for r in valid_rets if r > 0)
                        best_row = rank_df.loc[rank_df["基準日至今漲跌(%)"].idxmax()]
                        tm_metrics = {
                            "avg_ret": f"{avg_ret:+.2f}%",
                            "win_rate": f"{(win_cnt / len(valid_rets)) * 100:.1f}% ({win_cnt}/{len(valid_rets)}檔)",
                            "best": f"{best_row['股票代號']} ({float(best_row['基準日至今漲跌(%)']):+.2f}%)",
                        }
                _sext.save_scan_cache(
                    rank_df,
                    banner=banner_msg,
                    summary_detail=summary_detail,
                    tm_metrics=tm_metrics,
                )
            _sext.set_cutoff(None)

        _sext.render_cached_scan()

    # 若剛從排行榜點選個股跳轉，自動切回「📊 個股技術診斷與K線」並捲動至頁頂
    if st.session_state.pop("_jh_switch_to_tab1", False):
        _inject_switch_to_tab1_script(f"{stock_id}_{sync_ver}")

    # 下方獨立區塊：多檔相關性與投資組合配置回測
    render_portfolio_correlation_module(default_days=180)


if __name__ == "__main__":
    main()
