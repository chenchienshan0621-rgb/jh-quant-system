import csv
import json
import numbers
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import streamlit as st

from app import _tm_core as _tm
from app.data_manager import DATA_IO_LOCK

_CUTOFF: Optional[str] = None
_CURRENT_CODE = ""
_FWD: Dict[str, dict] = {}
_ALL_SCORES: Dict[str, dict] = {}
_BACKUP_SCORES: Dict[str, dict] = {}
_DIAG = {"checked": 0, "valid": 0, "short": 0}
_SCAN_ACTIVE = False
_JUST_SCANNED = False

_HTTP_SESSION = requests.Session()
_HTTP_SESSION.headers.update({"User-Agent": "Mozilla/5.0"})
_ADAPTER = HTTPAdapter(pool_connections=16, pool_maxsize=32)
_HTTP_SESSION.mount("https://", _ADAPTER)
_HTTP_SESSION.mount("http://", _ADAPTER)

apply_cutoff = _tm.apply_cutoff
enrich_forward_perf = _tm.enrich_forward_perf


def set_current_code(code: str) -> None:
    global _CURRENT_CODE
    c = "".join(ch for ch in str(code or "") if ch.isalnum())
    if c:
        _CURRENT_CODE = c


def set_cutoff(target_date) -> None:
    global _CUTOFF, _CURRENT_CODE, _FWD, _ALL_SCORES, _BACKUP_SCORES, _DIAG
    _CURRENT_CODE = ""
    _FWD, _ALL_SCORES, _BACKUP_SCORES = {}, {}, {}
    _DIAG = {"checked": 0, "valid": 0, "short": 0}
    if target_date is None:
        _CUTOFF = None
    else:
        _CUTOFF = str(target_date)[:10]
        st.info(
            f"🕰️ **時光機回溯選股模式**：已鎖定基準日期 **{_CUTOFF}**（自動對齊最近交易日），"
            "並同步計算基準日至今的實際漲跌幅驗證績效。"
        )


def record_candidate(code, score: float = 0.0, name: str = "") -> None:
    c_key = "".join(ch for ch in str(code or _CURRENT_CODE) if ch.isalnum())
    if not c_key:
        return
    try:
        sc = round(float(score), 1)
    except Exception:
        return
    prev = _ALL_SCORES.get(c_key)
    if isinstance(prev, numbers.Real) and not isinstance(prev, bool):
        prev = {"code": c_key, "name": "", "score": round(float(prev), 1)}
    elif not isinstance(prev, dict):
        prev = None
    if prev is None or sc > prev["score"]:
        _ALL_SCORES[c_key] = {"code": c_key, "name": str(name or (prev["name"] if prev else "")), "score": sc}


def inspect_locals(loc: dict) -> None:
    if _CUTOFF is None or not isinstance(loc, dict):
        return
    code = next(
        (
            loc[k].strip().split(".")[0]
            for k in ("code", "ticker", "symbol", "stock_code", "stock_id", "sid", "c", "t")
            if isinstance(loc.get(k), str) and 4 <= len(loc[k].strip()) <= 8 and loc[k].strip()[:4].isdigit()
        ),
        "",
    )
    if code:
        set_current_code(code)
    name = next((loc[k] for k in ("name", "stock_name", "cname", "股名") if isinstance(loc.get(k), str)), "")
    for k in ("score", "total_score", "tech_score", "final_score", "tot", "技術總分", "總分"):
        v = loc.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            record_candidate(code, v, name)
            break


def screener_column_config(df: pd.DataFrame) -> Dict[str, object]:
    """統一選股排行榜數值欄位格式（維持數值排序功能，漲跌幅強制顯示兩位小數）。"""
    cfg: Dict[str, object] = {}
    if df is None or not isinstance(df, pd.DataFrame):
        return cfg
    pct_cols = ("漲跌幅(%)", "5日後漲跌(%)", "20日後漲跌(%)", "基準日至今漲跌(%)")
    price_cols = ("收盤價", "防守停損", "基準日收盤", "最新收盤")
    score_cols = ("100分制評分", "技術總分", "技術評分")
    for col in pct_cols:
        if col in df.columns:
            cfg[col] = st.column_config.NumberColumn(col, format="%.2f%%")
    for col in price_cols:
        if col in df.columns:
            cfg[col] = st.column_config.NumberColumn(col, format="%.2f")
    for col in score_cols:
        if col in df.columns:
            cfg[col] = st.column_config.NumberColumn(col, format="%.1f")
    return cfg


def _extract_row_stock_id(df: pd.DataFrame, row_idx: int) -> str:
    if df is None or df.empty or not (0 <= row_idx < len(df)):
        return ""
    code_col = next(
        (c for c in df.columns if any(k in str(c) for k in ("股票代號", "代號", "代碼", "code", "Code", "ticker", "id"))),
        None,
    )
    if not code_col:
        return ""
    return str(df.iloc[row_idx][code_col]).strip().upper()


def _handle_table_row_jump(ev, df: pd.DataFrame, tbl_tag: str) -> None:
    """當使用者在選股排行榜點選任一列股票時，觸發連動跳轉至「個股技術診斷與K線」並自動下載最新 K 線。"""
    sel_rows = list(ev.selection.rows) if (ev is not None and getattr(ev, "selection", None) is not None) else []
    state_key = f"_jh_last_sel_{tbl_tag}"
    if not sel_rows:
        st.session_state.pop(state_key, None)
        return
    row_idx = int(sel_rows[0])
    if st.session_state.get(state_key) == row_idx:
        return
    picked_sid = _extract_row_stock_id(df, row_idx)
    if not picked_sid:
        return
    st.session_state[state_key] = row_idx
    st.session_state["_jh_pending_jump_sid"] = picked_sid
    st.rerun()


def render_zero_match(min_score_val: int = 0, summary_detail: str = "") -> bool:
    pool = _ALL_SCORES if _ALL_SCORES else _BACKUP_SCORES
    tm_caption = ""
    if _CUTOFF is not None:
        tm_caption = (
            f"📊 時光機回溯統計：基準日 {_CUTOFF}｜檢查 {_DIAG['checked']} 檔、"
            f"滿 20 日底稿 {_DIAG['valid']} 檔（不足 {_DIAG['short']} 檔）、完成評分 {len(pool)} 檔。"
        )
        st.caption(tm_caption)
    if not pool:
        return False
    norm_items = []
    for k, v in pool.items():
        if isinstance(v, dict):
            norm_items.append({
                "code": str(v.get("code") or k),
                "name": str(v.get("name") or ""),
                "score": float(v.get("score") or 0.0),
            })
        elif isinstance(v, numbers.Real) and not isinstance(v, bool):
            norm_items.append({"code": str(k), "name": "", "score": round(float(v), 1)})
    if not norm_items:
        return False
    top_items = sorted(norm_items, key=lambda x: x["score"], reverse=True)[:15]
    u_names = {}
    u_file = Path("data/all_tw_stocks_universe.json")
    if u_file.exists():
        try:
            u_names = {
                k: v.get("name", "")
                for k, v in json.loads(u_file.read_text(encoding="utf-8")).get("stocks", {}).items()
            }
        except Exception:
            pass
    fb_df = pd.DataFrame([
        {"排名": i, "代號": it["code"], "名稱": it["name"] or u_names.get(it["code"], ""), "技術總分": it["score"]}
        for i, it in enumerate(top_items, 1)
    ])
    fb_enriched = _tm.enrich_forward_perf(fb_df)
    save_scan_cache(
        fb_enriched,
        banner=f"💡 目前門檻無完全達標標的，以下自動列出基準日技術評分最高的前 {len(fb_enriched)} 名候選股供參考：",
        is_fallback=True,
        summary_detail=summary_detail,
    )
    return True


def begin_scan(pure_hist: bool = False) -> None:
    global _SCAN_ACTIVE, _JUST_SCANNED
    st.session_state["_jh_pure_hist_mode"] = bool(pure_hist)
    _SCAN_ACTIVE = True
    _JUST_SCANNED = True
    _tm.sync_cutoff_from_session()
    st.session_state.pop("_jh_last_scan", None)
    st.session_state["_jh_cache_cleared"] = False


def _clear_scan_cache_cb() -> None:
    st.session_state.pop("_jh_last_scan", None)
    st.session_state["_jh_cache_cleared"] = True


def save_scan_cache(
    df: pd.DataFrame,
    banner: str = "",
    is_fallback: bool = False,
    summary_detail: str = "",
    tm_metrics: Optional[Dict[str, str]] = None,
) -> None:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return
    tz_tw = timezone(timedelta(hours=8))
    prev = st.session_state.get("_jh_last_scan") or {}
    c_cut = _tm.get_cutoff()
    tbl_ver = int(st.session_state.get("_jh_scr_tbl_ver", 0)) + 1
    st.session_state["_jh_scr_tbl_ver"] = tbl_ver
    st.session_state.pop(f"_jh_last_sel_scr_{tbl_ver}", None)
    st.session_state["_jh_last_scan"] = {
        "df": df.copy(),
        "cutoff": c_cut,
        "pure_hist": bool(st.session_state.get("_jh_pure_hist_mode", False)),
        "scan_time": datetime.now(tz_tw).strftime("%Y-%m-%d %H:%M:%S"),
        "banner": banner or prev.get("banner", ""),
        "summary_detail": summary_detail,
        "tm_metrics": tm_metrics,
        "is_fallback": is_fallback,
        "from_disk": "",
        "tbl_ver": tbl_ver,
    }
    st.session_state["_jh_cache_cleared"] = False


def render_cached_scan() -> None:
    global _SCAN_ACTIVE, _JUST_SCANNED
    _JUST_SCANNED = False
    _SCAN_ACTIVE = False
    if st.session_state.get("_jh_cache_cleared"):
        return

    cache = st.session_state.get("_jh_last_scan")
    if not cache or cache.get("df") is None or cache["df"].empty:
        rep_dir = Path("data/reports")
        csvs = sorted(rep_dir.glob("JH_Screener_*.csv")) if rep_dir.exists() else []
        if csvs:
            latest_csv = csvs[-1]
            try:
                disk_df = pd.read_csv(latest_csv)
                if not disk_df.empty:
                    disk_df = _tm.enrich_forward_perf(disk_df)
                    d_cut = (
                        str(disk_df["基準交易日"].iloc[0])[:10]
                        if "基準交易日" in disk_df.columns and pd.notna(disk_df["基準交易日"].iloc[0])
                        else None
                    )
                    tbl_ver = int(st.session_state.get("_jh_scr_tbl_ver", 0)) + 1
                    st.session_state["_jh_scr_tbl_ver"] = tbl_ver
                    cache = {
                        "df": disk_df,
                        "cutoff": d_cut,
                        "scan_time": datetime.fromtimestamp(latest_csv.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                        "banner": f"📂 已自動載入最近一次存檔報表：`{latest_csv.name}`（共 {len(disk_df)} 檔）",
                        "summary_detail": "",
                        "tm_metrics": None,
                        "is_fallback": False,
                        "from_disk": latest_csv.name,
                        "tbl_ver": tbl_ver,
                    }
                    st.session_state["_jh_last_scan"] = cache
            except Exception:
                pass

    if not cache or cache.get("df") is None or cache["df"].empty:
        return

    df = cache["df"]
    c_cut = cache.get("cutoff")
    tbl_ver = int(cache.get("tbl_ver") or st.session_state.get("_jh_scr_tbl_ver", 1))
    st.session_state["_jh_pure_hist_mode"] = bool(cache.get("pure_hist", False))
    mode_txt = f"時光機基準日 {c_cut}" if c_cut else "最新交易日"
    c_left, c_right = st.columns([5, 1])
    c_left.caption(f"📌 **選股排行榜結果**（掃描時間：{cache.get('scan_time', '')}｜模式：{mode_txt}）")
    c_right.button("🗑️ 清除暫存", key="_jh_clear_scan_cache", on_click=_clear_scan_cache_cb)

    if cache.get("summary_detail"):
        st.info(f"📊 **本次掃描完整統計**：{cache['summary_detail']}")

    if cache.get("banner"):
        if cache.get("is_fallback"):
            st.info(cache["banner"])
        else:
            st.success(cache["banner"])

    tm_m = cache.get("tm_metrics")
    if isinstance(tm_m, dict) and tm_m:
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("入選股平均報酬（基準日至今）", tm_m.get("avg_ret", "-"))
        mc2.metric("基準日至今上漲勝率", tm_m.get("win_rate", "-"))
        mc3.metric("期間最強表現標的", tm_m.get("best", "-"))

    st.caption("👆 **點擊清單任一列股票（左側勾選欄或該列），即可自動跳轉至「📊 個股技術診斷與K線」並下載最新 K 線圖**")
    ev = st.dataframe(
        df,
        key=f"_jh_scr_tbl_{tbl_ver}",
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config=screener_column_config(df),
    )
    _handle_table_row_jump(ev, df, f"scr_{tbl_ver}")

    fname = cache.get("from_disk") or (
        f"JH_Screener_TM_{c_cut}.csv" if c_cut else f"JH_Screener_{datetime.now().strftime('%Y-%m-%d')}.csv"
    )
    st.download_button(
        "📥 下載本次選股排行榜 CSV 報表",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name=fname,
        mime="text/csv",
        key="_jh_cached_csv_download",
    )


def _fetch_twse_live_bar(code: str, tz_tw) -> Optional[Tuple[str, Tuple[float, float, float, float, float]]]:
    """
    從證交所／櫃買中心即時行情 API (MIS) 取得當日即時開高低收與成交量（股）。
    回傳 (YYYY-MM-DD, (open, high, low, close, volume_shares)) 或 None。
    """
    try:
        url = f"https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex_ch=tse_{code}.tw|otc_{code}.tw&json=1&delay=0&_={int(time.time() * 1000)}"
        resp = _HTTP_SESSION.get(url, timeout=3.5)
        if resp.status_code != 200:
            return None
        arr = resp.json().get("msgArray") or []
        for item in arr:
            if str(item.get("c", "")).strip().upper() != code:
                continue

            def _pf(val) -> Optional[float]:
                s = str(val or "").strip().replace(",", "")
                if s in ("", "-", "--", "None", "null"):
                    return None
                try:
                    v = float(s)
                    return v if v > 0 else None
                except Exception:
                    return None

            d_raw = str(item.get("d", "")).strip()
            if len(d_raw) == 8 and d_raw.isdigit():
                ds = f"{d_raw[:4]}-{d_raw[4:6]}-{d_raw[6:8]}"
            else:
                ds = datetime.now(tz_tw).strftime("%Y-%m-%d")

            # z = 最新成交價；若盤中暫無撮合則取買一/賣一中價或昨收
            c_v = _pf(item.get("z"))
            if c_v is None:
                b_first = str(item.get("b", "")).split("_")[0]
                a_first = str(item.get("a", "")).split("_")[0]
                c_v = _pf(b_first) or _pf(a_first)
            if c_v is None:
                continue

            o_v = _pf(item.get("o")) or c_v
            h_v = max(_pf(item.get("h")) or c_v, o_v, c_v)
            l_v = min(_pf(item.get("l")) or c_v, o_v, c_v)
            # MIS 的 v 欄位單位為「張」，轉為股數與 Yahoo 格式統一
            v_lots = _pf(item.get("v")) or 0.0
            return ds, (round(o_v, 2), round(h_v, 2), round(l_v, 2), round(c_v, 2), v_lots * 1000.0)
    except Exception:
        return None
    return None


def _upsert_bars_into_csv(csv_p: Path, bars: Dict[str, Tuple[float, float, float, float, float]]) -> bool:
    """以欄位名稱安全合併日K並原子寫入 CSV（支援自訂欄位順序與 raw_* 欄位）。"""
    with DATA_IO_LOCK:
        try:
            df = pd.read_csv(csv_p)
            if df is None or df.empty:
                return False
            cols_lower = {str(c).strip().lower(): c for c in df.columns}
            d_col = cols_lower.get("date") or cols_lower.get("日期") or df.columns[0]
            o_col = cols_lower.get("open")
            h_col = cols_lower.get("high")
            l_col = cols_lower.get("low")
            c_col = cols_lower.get("close")
            v_col = cols_lower.get("volume")
            if not all((o_col, h_col, l_col, c_col)):
                return False

            # 判斷既有檔案的成交量單位是「張」還是「股」
            in_lots = "raw" in str(csv_p).lower()
            if v_col and v_col in df.columns:
                v_num = pd.to_numeric(df[v_col], errors="coerce").dropna()
                v_pos = v_num[v_num > 0].tail(30)
                if not v_pos.empty:
                    in_lots = in_lots or (float(v_pos.median()) < 300000.0)

            df[d_col] = df[d_col].astype(str).str.strip().str.slice(0, 10)
            df = df.drop_duplicates(subset=[d_col], keep="last").set_index(d_col)

            for ds, (o, h, l, c, vr) in sorted(bars.items()):
                vol_val = round(vr / 1000.0, 2) if in_lots else int(round(vr))
                if ds in df.index:
                    df.loc[ds, o_col] = o
                    df.loc[ds, h_col] = h
                    df.loc[ds, l_col] = l
                    df.loc[ds, c_col] = c
                    if v_col:
                        df.loc[ds, v_col] = vol_val
                    for rk, rv in (("raw_open", o), ("raw_high", h), ("raw_low", l), ("raw_close", c)):
                        rc = cols_lower.get(rk)
                        if rc:
                            df.loc[ds, rc] = rv
                else:
                    new_row = {col: None for col in df.columns}
                    new_row[o_col] = o
                    new_row[h_col] = h
                    new_row[l_col] = l
                    new_row[c_col] = c
                    if v_col:
                        new_row[v_col] = vol_val
                    for rk, rv in (("raw_open", o), ("raw_high", h), ("raw_low", l), ("raw_close", c)):
                        rc = cols_lower.get(rk)
                        if rc:
                            new_row[rc] = rv
                    df.loc[ds] = new_row

            df = df.sort_index().reset_index()
            tmp = csv_p.with_suffix(f".{threading.get_ident()}.tmp")
            df.to_csv(tmp, index=False, encoding="utf-8-sig")
            os.replace(tmp, csv_p)
            return True
        except Exception:
            return False


def _upsert_bars_into_parquet(pq_p: Path, bars: Dict[str, Tuple[float, float, float, float, float]]) -> bool:
    """同步更新本地 .parquet 快取檔案，避免與 .csv 產生資料不同步。"""
    with DATA_IO_LOCK:
        try:
            df = pd.read_parquet(pq_p)
            if df is None or df.empty:
                return False
            df.index = pd.to_datetime(df.index)
            if getattr(df.index, "tz", None) is not None:
                df.index = df.index.tz_localize(None)
            cols_lower = {str(c).strip().lower(): c for c in df.columns}
            o_col = cols_lower.get("open")
            h_col = cols_lower.get("high")
            l_col = cols_lower.get("low")
            c_col = cols_lower.get("close")
            v_col = cols_lower.get("volume")
            if not all((o_col, h_col, l_col, c_col)):
                return False

            in_lots = False
            if v_col and v_col in df.columns:
                v_num = pd.to_numeric(df[v_col], errors="coerce").dropna()
                v_pos = v_num[v_num > 0].tail(30)
                if not v_pos.empty and float(v_pos.median()) < 300000.0:
                    in_lots = True

            for ds, (o, h, l, c, vr) in sorted(bars.items()):
                ts_idx = pd.Timestamp(ds)
                vol_val = round(vr / 1000.0, 2) if in_lots else float(vr)
                df.loc[ts_idx, o_col] = o
                df.loc[ts_idx, h_col] = h
                df.loc[ts_idx, l_col] = l
                df.loc[ts_idx, c_col] = c
                if v_col:
                    df.loc[ts_idx, v_col] = vol_val
                for rk, rv in (("raw_open", o), ("raw_high", h), ("raw_low", l), ("raw_close", c)):
                    rc = cols_lower.get(rk)
                    if rc:
                        df.loc[ts_idx, rc] = rv

            df = df[~df.index.duplicated(keep="last")].sort_index()
            tmp = pq_p.with_suffix(f".{threading.get_ident()}.tmp")
            df.to_parquet(tmp)
            os.replace(tmp, pq_p)
            return True
        except Exception:
            return False


def _sync_one_ticker(
    code: str,
    data_dir: Path,
    tz_tw,
    market_type: str = "twse",
    range_str: Optional[str] = None,
    include_live_twse: bool = False,
) -> bool:
    """
    從 Yahoo Finance Chart API（搭配時間戳防快取與 meta 最新價）及選用證交所 MIS 即時行情
    同步單檔日K並原子寫入所有本機 CSV/Parquet 快取。
    若本機尚無該股快取，會自動建立 data/raw/{code}.csv（拉取 2y 完整歷史日K）。
    """
    code = str(code).strip().upper()
    if not code:
        return False

    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    existing_csvs = sorted(set(list(data_dir.rglob(f"{code}.csv")) + list(data_dir.rglob(f"{code}_TW*.csv"))))
    existing_pqs = sorted(set(list(data_dir.rglob(f"{code}.parquet"))))
    req_range = range_str or ("10d" if (existing_csvs or existing_pqs) else "2y")
    suffixes = (".TWO", ".TW") if str(market_type).lower() == "tpex" else (".TW", ".TWO")

    bars: Dict[str, Tuple[float, float, float, float, float]] = {}
    cb_ts = int(time.time() * 1000)

    for sym in (f"{code}{sfx}" for sfx in suffixes):
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range={req_range}&interval=1d&_t={cb_ts}"
        try:
            resp = _HTTP_SESSION.get(url, headers={"Cache-Control": "no-cache", "Pragma": "no-cache"}, timeout=4.5)
            if resp.status_code != 200:
                continue
            payload = resp.json()
            res = (payload.get("chart", {}).get("result") or [None])[0]
            if not res:
                continue
            ts_l = res.get("timestamp") or []
            q = (res.get("indicators", {}).get("quote") or [{}])[0]
            opens = q.get("open") or []
            highs = q.get("high") or []
            lows = q.get("low") or []
            closes = q.get("close") or []
            vols = q.get("volume") or []

            for i, ts in enumerate(ts_l):
                if i < len(closes) and closes[i] is not None and i < len(opens) and opens[i] is not None:
                    d_s = datetime.fromtimestamp(ts, tz=tz_tw).strftime("%Y-%m-%d")
                    c_v = round(float(closes[i]), 2)
                    o_v = round(float(opens[i]), 2)
                    h_v = round(float(highs[i]) if i < len(highs) and highs[i] is not None else max(o_v, c_v), 2)
                    l_v = round(float(lows[i]) if i < len(lows) and lows[i] is not None else min(o_v, c_v), 2)
                    v_raw = float(vols[i] or 0) if i < len(vols) else 0.0
                    bars[d_s] = (o_v, h_v, l_v, c_v, v_raw)

            # 以 Yahoo meta 即時報價補齊今日最新點位（避免 quote 陣列延遲）
            meta = res.get("meta") or {}
            rmp = meta.get("regularMarketPrice")
            rmt = meta.get("regularMarketTime")
            if rmp is not None and rmt is not None:
                try:
                    m_ds = datetime.fromtimestamp(int(rmt), tz=tz_tw).strftime("%Y-%m-%d")
                    m_c = round(float(rmp), 2)
                    prev_bar = bars.get(m_ds)
                    m_o = prev_bar[0] if prev_bar else round(float(meta.get("chartPreviousClose") or m_c), 2)
                    m_h = round(max(float(meta.get("regularMarketDayHigh") or m_c), prev_bar[1] if prev_bar else m_c, m_c), 2)
                    m_l = round(min(float(meta.get("regularMarketDayLow") or m_c), prev_bar[2] if prev_bar else m_c, m_c), 2)
                    m_v = float(meta.get("regularMarketVolume") or (prev_bar[4] if prev_bar else 0.0))
                    if m_c > 0:
                        bars[m_ds] = (m_o, m_h, m_l, m_c, m_v)
                except Exception:
                    pass
            if bars:
                break
        except Exception:
            continue

    # 若啟用即時同步，疊加證交所／櫃買中心 MIS 盤中即時行情（最即時無延遲）
    if include_live_twse:
        live = _fetch_twse_live_bar(code, tz_tw)
        if live is not None:
            l_ds, l_bar = live
            bars[l_ds] = l_bar

    if not bars:
        return False

    updated_any = False
    if not existing_csvs:
        target = raw_dir / f"{code}.csv"
        tmp = target.with_suffix(f".{threading.get_ident()}.tmp")
        with DATA_IO_LOCK:
            with tmp.open("w", newline="", encoding="utf-8-sig") as fp:
                w = csv.writer(fp)
                w.writerow(["date", "open", "high", "low", "close", "volume"])
                for ds in sorted(bars):
                    o, h, l, c, vr = bars[ds]
                    if vr > 0 or ds == max(bars):
                        w.writerow([ds, o, h, l, c, round(vr / 1000.0, 2)])
            os.replace(tmp, target)
        updated_any = True
    else:
        for csv_p in existing_csvs:
            if _upsert_bars_into_csv(csv_p, bars):
                updated_any = True

    for pq_p in existing_pqs:
        if _upsert_bars_into_parquet(pq_p, bars):
            updated_any = True

    return updated_any


def quick_sync_active(active_stock_id: Optional[str] = None) -> None:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    active_sid = str(active_stock_id or st.session_state.get("jh_active_stock", "")).strip().upper()

    codes = []
    seen = set()
    if active_sid and 4 <= len(active_sid) <= 6 and active_sid[:4].isdigit():
        codes.append(active_sid)
        seen.add(active_sid)

    wl_file = data_dir / "watchlist.json"
    if wl_file.exists():
        try:
            wl = json.loads(wl_file.read_text(encoding="utf-8"))
            for it in (wl if isinstance(wl, list) else list(wl.keys())):
                c = str((it.get("id") or it.get("code") or "") if isinstance(it, dict) else it).strip().upper()
                if c and 4 <= len(c) <= 6 and c[:4].isdigit() and c not in seen:
                    codes.append(c)
                    seen.add(c)
        except Exception:
            pass

    if not codes:
        codes = ["2330", "2317", "2454", "0050", "00919"]
    tickers = codes[:25]
    tz_tw = timezone(timedelta(hours=8))
    ok_cnt = 0

    with st.sidebar.status(f"🔄 正在即時同步 {len(tickers)} 檔個股最新 K 線（含證交所盤中報價）...", expanded=False) as status:
        ex = ThreadPoolExecutor(max_workers=8)
        try:
            fmap = {
                ex.submit(_sync_one_ticker, c, data_dir, tz_tw, "twse", None, True): c
                for c in tickers
            }
            try:
                for fut in as_completed(fmap, timeout=22.0):
                    try:
                        if fut.result(timeout=5.0):
                            ok_cnt += 1
                    except Exception:
                        pass
            except FuturesTimeoutError:
                pass
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
        status.update(label=f"✅ 同步完成（{ok_cnt}/{len(tickers)} 檔）", state="complete")

    try:
        st.cache_data.clear()
    except Exception:
        pass
    st.session_state["_jh_sync_ver"] = int(st.session_state.get("_jh_sync_ver", 0)) + 1

    # 讀取目前個股最新一筆日期與價格作為同步確認提示
    active_note = ""
    if active_sid:
        for cand in (data_dir / "raw" / f"{active_sid}.csv", data_dir / f"{active_sid}.csv"):
            if cand.exists():
                try:
                    df_chk = pd.read_csv(cand)
                    if not df_chk.empty:
                        lr = df_chk.iloc[-1]
                        d_col = next((c for c in df_chk.columns if str(c).lower() in ("date", "日期")), df_chk.columns[0])
                        c_col = next((c for c in df_chk.columns if str(c).lower() == "close"), None)
                        if c_col:
                            active_note = f"｜{active_sid} 最新 `{str(lr[d_col])[:10]}`：`{float(lr[c_col]):.2f}` 元"
                            break
                except Exception:
                    pass

    st.session_state["_jh_sync_msg"] = (
        f"✅ 已更新 {ok_cnt}/{len(tickers)} 檔最新 K 線（{datetime.now(tz_tw).strftime('%H:%M:%S')}{active_note}），右側圖表已強制重繪！"
    )
