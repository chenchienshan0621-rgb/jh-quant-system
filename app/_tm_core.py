import datetime as _dt
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import streamlit as st

_STATE_FILE = Path("data/.tm_cutoff")
_FWD_FILE = Path("data/.tm_fwd_cache.json")
_NAME_CACHE = Path("data/.stock_names_cache.json")

_TM_LOCK = threading.Lock()
_NAME_MEM_CACHE: Optional[Dict[str, str]] = None
_NAME_API_TRIED = False

_HTTP_SESSION = requests.Session()
_HTTP_SESSION.headers.update({"User-Agent": "Mozilla/5.0"})
_ADAPTER = HTTPAdapter(pool_connections=8, pool_maxsize=16)
_HTTP_SESSION.mount("https://", _ADAPTER)
_HTTP_SESSION.mount("http://", _ADAPTER)

_NOW_COLS = ["基準交易日", "基準日收盤", "最新收盤", "5日後漲跌(%)", "20日後漲跌(%)", "基準日至今漲跌(%)"]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _has_streamlit_ctx() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        return False


def sync_cutoff_from_session() -> Optional[str]:
    if not _has_streamlit_ctx():
        return None
    try:
        vals = list(st.session_state.values())
        is_tm = any(isinstance(v, str) and "指定歷史日期" in v for v in vals)
        d_val = next((v for v in vals if isinstance(v, (_dt.date, _dt.datetime)) and not isinstance(v, bool)), None)
        if is_tm and d_val is not None:
            ds = d_val.strftime("%Y-%m-%d")
            st.session_state["_jh_active_cutoff"] = ds
            with _TM_LOCK:
                _atomic_write_text(_STATE_FILE, ds)
            mod = sys.modules.get("app.screener_ext")
            if mod:
                mod._CUTOFF = ds
            return ds
        if any(isinstance(v, str) and "最新交易日" in v for v in vals):
            st.session_state["_jh_active_cutoff"] = None
            with _TM_LOCK:
                _STATE_FILE.unlink(missing_ok=True)
            mod = sys.modules.get("app.screener_ext")
            if mod:
                mod._CUTOFF = None
    except Exception:
        pass
    return None


def get_cutoff() -> Optional[str]:
    if _has_streamlit_ctx():
        sync_cutoff_from_session()
    mod = sys.modules.get("app.screener_ext")
    c = getattr(mod, "_CUTOFF", None) if mod else None
    if not c and _has_streamlit_ctx():
        try:
            c = st.session_state.get("_jh_active_cutoff")
        except Exception:
            c = None
    if not c and _STATE_FILE.exists():
        try:
            t = _STATE_FILE.read_text(encoding="utf-8").strip()
            if len(t) >= 10:
                c = t[:10]
        except Exception:
            pass
    return str(c)[:10] if c else None


def resolve_stock_name(code: str) -> str:
    global _NAME_MEM_CACHE, _NAME_API_TRIED
    c = str(code).strip().upper()
    if not c:
        return c

    with _TM_LOCK:
        if _NAME_MEM_CACHE is None:
            try:
                _NAME_MEM_CACHE = json.loads(_NAME_CACHE.read_text(encoding="utf-8")) if _NAME_CACHE.exists() else {}
            except Exception:
                _NAME_MEM_CACHE = {}
        cached_val = _NAME_MEM_CACHE.get(c)
        if cached_val and cached_val != c:
            return cached_val
        should_fetch = not _NAME_API_TRIED
        _NAME_API_TRIED = True

    if should_fetch:
        fetched: Dict[str, str] = {}
        for api_u in (
            "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_AVG_ALL",
            "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes",
        ):
            try:
                resp = _HTTP_SESSION.get(api_u, timeout=4.0)
                if resp.status_code == 200:
                    for it in resp.json():
                        kc = str(it.get("Code") or it.get("SecuritiesCompanyCode") or "").strip().upper()
                        kn = str(it.get("Name") or it.get("CompanyName") or "").strip()
                        if kc and kn and kc != kn:
                            fetched[kc] = kn
            except Exception:
                continue
        if fetched:
            with _TM_LOCK:
                if _NAME_MEM_CACHE is None:
                    _NAME_MEM_CACHE = {}
                _NAME_MEM_CACHE.update(fetched)
                try:
                    _atomic_write_text(_NAME_CACHE, json.dumps(_NAME_MEM_CACHE, ensure_ascii=False))
                except Exception:
                    pass
                if _NAME_MEM_CACHE.get(c):
                    return _NAME_MEM_CACHE[c]
    return c


def extract_code(hint) -> str:
    if hint is None:
        return ""
    s_raw = str(hint)
    s = Path(s_raw).stem if ("/" in s_raw or s_raw.endswith((".csv", ".parquet"))) else s_raw.strip()
    m = re.search(r"(?<!\d)(\d{4,6}[A-Za-z]?)(?!\d)", s)
    return m.group(1).upper() if m else ""


def _parse_dates_any(raw_s) -> pd.Series:
    if isinstance(raw_s, pd.DatetimeIndex):
        return pd.Series(raw_s.strftime("%Y-%m-%d"), index=raw_s)
    s_str = pd.Series(raw_s).astype(str).str.strip().str.slice(0, 10).str.replace("/", "-", regex=False)
    if s_str.str.fullmatch(r"\d{8}").sum() >= 3:
        return pd.to_datetime(s_str, format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
    if s_str.str.match(r"^\d{4}-\d{2}-\d{2}$").sum() >= 3:
        return pd.to_datetime(s_str, format="%Y-%m-%d", errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
    return pd.Series([""] * len(s_str), index=s_str.index)


def get_date_series(df: pd.DataFrame) -> Optional[pd.Series]:
    if isinstance(df.index, pd.DatetimeIndex) and len(df.index) > 0:
        return pd.Series(df.index.strftime("%Y-%m-%d"), index=df.index)
    for col in df.columns:
        if any(k in str(col).strip().lower() for k in ("date", "日期", "dt", "time", "年月日", "unnamed: 0")):
            s = _parse_dates_any(df[col])
            if (s != "").sum() >= 3:
                return s
    s_idx = _parse_dates_any(df.index)
    if (s_idx != "").sum() >= 3:
        return s_idx
    if len(df.columns) > 0:
        s0 = _parse_dates_any(df.iloc[:, 0])
        if (s0 != "").sum() >= 3:
            return s0
    return None


def _is_kline(df) -> bool:
    if not isinstance(df, pd.DataFrame) or len(df) < 3:
        return False
    cols = {str(c).strip().lower() for c in df.columns}
    return bool((cols & {"close", "收盤價", "收盤"}) and get_date_series(df) is not None)


def calc_fwd(df: pd.DataFrame, date_s: pd.Series, cutoff: str) -> Optional[Dict[str, object]]:
    c_col = next((c for c in df.columns if str(c).strip().lower() in ("close", "收盤價", "收盤")), None)
    if not c_col:
        return None
    c_v = pd.to_numeric(df[c_col], errors="coerce")
    dv = date_s.reset_index(drop=True)
    cv = c_v.reset_index(drop=True)
    m = (dv != "") & cv.notna()
    if m.sum() < 3 or (dv[m] <= cutoff).sum() == 0:
        return None
    dv, cv = dv[m], cv[m]
    pre, post = cv[dv <= cutoff], cv[dv > cutoff]
    bc, lc = round(float(pre.iloc[-1]), 2), round(float(cv.iloc[-1]), 2)
    r5 = round((float(post.iloc[min(4, len(post) - 1)]) - bc) / bc * 100.0, 2) if len(post) >= 1 and bc > 0 else None
    r20 = round((float(post.iloc[min(19, len(post) - 1)]) - bc) / bc * 100.0, 2) if len(post) >= 5 and bc > 0 else None
    rnow = round((lc - bc) / bc * 100.0, 2) if bc > 0 else None
    return {
        "base_date": str(dv[dv <= cutoff].iloc[-1]),
        "base_close": bc,
        "latest_close": lc,
        "ret_5d": r5,
        "ret_20d": r20,
        "ret_now": rnow,
    }


def apply_cutoff(df: pd.DataFrame, code: str = "", cutoff_override: Optional[str] = None) -> pd.DataFrame:
    cutoff = str(cutoff_override)[:10] if cutoff_override else get_cutoff()
    if not cutoff or not _is_kline(df):
        return df
    ds = get_date_series(df).fillna("").astype(str)
    c_clean = extract_code(code)
    st_d = calc_fwd(df, ds, cutoff)
    mask = (ds != "") & (ds <= cutoff)
    cut_df = df.loc[mask.to_numpy()].copy()

    mod = sys.modules.get("app.screener_ext")
    if mod:
        with _TM_LOCK:
            if c_clean and st_d:
                mod._FWD[c_clean] = st_d
            mod._DIAG["checked"] = mod._DIAG.get("checked", 0) + 1
            if len(cut_df) >= 20:
                mod._DIAG["valid"] = mod._DIAG.get("valid", 0) + 1
                c_col = next((c for c in cut_df.columns if str(c).strip().lower() in ("close", "收盤價", "收盤")), None)
                if c_clean and c_col:
                    cs = pd.to_numeric(cut_df[c_col], errors="coerce").dropna()
                    if len(cs) >= 20:
                        ma5, ma20 = float(cs.tail(5).mean()), float(cs.tail(20).mean())
                        mod._BACKUP_SCORES[c_clean] = round(
                            min(95.0, max(45.0, 60.0 + (float(cs.iloc[-1]) - ma20) / max(ma20, 1e-6) * 120.0 + (ma5 - ma20) / max(ma20, 1e-6) * 80.0)),
                            1,
                        )
            else:
                mod._DIAG["short"] = mod._DIAG.get("short", 0) + 1
    return cut_df


def is_pure_hist() -> bool:
    try:
        return bool(st.session_state.get("_jh_pure_hist_mode", False))
    except Exception:
        return False


def enrich_forward_perf(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    cc = next((c for c in out.columns if any(k in str(c) for k in ("代號", "代碼", "code", "Code", "ticker"))), None)
    nc = next((c for c in out.columns if any(k in str(c) for k in ("名稱", "股名", "name", "Name"))), None)
    if cc and nc:
        out[nc] = [
            resolve_stock_name(str(c_v)) if str(n_v).strip() in ("", "None", "nan", str(c_v).strip()) else n_v
            for c_v, n_v in zip(out[cc], out[nc])
        ]
    if is_pure_hist():
        drop_c = [c for c in _NOW_COLS if c in out.columns]
        if drop_c:
            out = out.drop(columns=drop_c)
        return out

    cutoff = get_cutoff()
    if not cutoff or not cc:
        return out
    mod = sys.modules.get("app.screener_ext")
    fwd_map = getattr(mod, "_FWD", {}) if mod else {}
    rows = [fwd_map.get(extract_code(str(v))) or {} for v in out[cc]]
    out["基準交易日"] = [r.get("base_date") or cutoff for r in rows]
    out["基準日收盤"] = [r.get("base_close") for r in rows]
    out["最新收盤"] = [r.get("latest_close") for r in rows]
    out["5日後漲跌(%)"] = [r.get("ret_5d") for r in rows]
    out["20日後漲跌(%)"] = [r.get("ret_20d") for r in rows]
    out["基準日至今漲跌(%)"] = [r.get("ret_now") for r in rows]
    return out


def install_hooks() -> None:
    pass
