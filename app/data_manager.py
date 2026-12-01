from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import yfinance as yf

DATA_IO_LOCK = threading.Lock()

_HTTP_SESSION = requests.Session()
_HTTP_SESSION.headers.update({"User-Agent": "Mozilla/5.0"})
_ADAPTER = HTTPAdapter(pool_connections=16, pool_maxsize=32)
_HTTP_SESSION.mount("https://", _ADAPTER)
_HTTP_SESSION.mount("http://", _ADAPTER)

DEFAULT_WATCHLIST: List[Dict[str, str]] = [
    {"id": "2330", "name": "台積電"},
    {"id": "2317", "name": "鴻海"},
    {"id": "2454", "name": "聯發科"},
    {"id": "2382", "name": "廣達"},
    {"id": "3231", "name": "緯創"},
    {"id": "3005", "name": "神基"},
    {"id": "6147", "name": "頎邦"},
    {"id": "3213", "name": "茂訊"},
    {"id": "3416", "name": "融程電"},
    {"id": "1537", "name": "廣隆"},
    {"id": "2881", "name": "富邦金"},
    {"id": "2882", "name": "國泰金"},
    {"id": "2603", "name": "長榮"},
    {"id": "2618", "name": "長榮航"},
    {"id": "0050", "name": "元大台灣50"},
    {"id": "00878", "name": "國泰永續高股息"},
    {"id": "00919", "name": "群益台灣精選高息"},
]

BLUE_CHIP_POOL: List[str] = [
    "2330", "2317", "2454", "2382", "3231",
    "3005", "6147", "3213", "3416", "1537",
    "2881", "2882", "2603", "0050", "006208",
]

DELISTED_IDS = {"2391", "2526", "3534", "5349", "6119"}


def get_data_dir() -> Path:
    d = Path("data")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{threading.get_ident()}.tmp")
    with DATA_IO_LOCK:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)


def load_watchlist() -> List[Dict[str, str]]:
    wf = get_data_dir() / "watchlist.json"
    if wf.exists():
        try:
            raw = json.loads(wf.read_text(encoding="utf-8"))
            if isinstance(raw, list) and raw:
                cleaned = [
                    {"id": str(x["id"]).strip().upper(), "name": str(x.get("name", x["id"])).strip()}
                    for x in raw
                    if isinstance(x, dict) and x.get("id")
                ]
                if cleaned:
                    return cleaned
        except Exception:
            pass
    save_watchlist(DEFAULT_WATCHLIST)
    return list(DEFAULT_WATCHLIST)


def save_watchlist(items: List[Dict[str, str]]) -> None:
    wf = get_data_dir() / "watchlist.json"
    _atomic_write_text(wf, json.dumps(items, ensure_ascii=False, indent=2))


def quick_cache_vol_ok(sid: str, min_lots: float) -> bool:
    """Fast 20-day average volume prefilter reading only the volume column when Parquet is available."""
    try:
        req = float(min_lots or 0.0)
        if req <= 0:
            return True
        droot = get_data_dir()
        candidates = [
            droot / f"{sid}.parquet",
            droot / "raw" / f"{sid}.csv",
            droot / f"{sid}.csv",
        ]
        for fp in candidates:
            if not fp.exists():
                continue
            if fp.suffix == ".parquet":
                try:
                    df = pd.read_parquet(fp, columns=["volume"])
                except Exception:
                    df = pd.read_parquet(fp)
            else:
                df = pd.read_csv(fp, usecols=lambda c: str(c).lower() in ("volume", "vol", "trading_volume"))
            if df is None or df.empty:
                return True
            vcol = next((c for c in ("volume", "Volume", "vol", "Trading_Volume") if c in df.columns), None)
            if not vcol:
                return True
            vt = pd.to_numeric(df[vcol].tail(20), errors="coerce").dropna()
            if vt.empty:
                return True
            avg_v = float(vt.mean())
            lots = (avg_v / 1000.0) if avg_v > 200000.0 else avg_v
            return lots >= (req * 0.5)
        return True
    except Exception:
        return True


class TaiwanStockDataManager:
    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = data_dir or get_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.stock_list_path = self.data_dir / "tw_stock_list.csv"
        self._market_map: Dict[str, str] = {}

    def update_stock_list(self, force_refresh: bool = False) -> pd.DataFrame:
        if (not force_refresh) and self.stock_list_path.exists():
            try:
                age_sec = datetime.now().timestamp() - self.stock_list_path.stat().st_mtime
                if age_sec < 86400 * 3:
                    df_cached = pd.read_csv(self.stock_list_path, dtype={"stock_id": str})
                    if not df_cached.empty and "stock_id" in df_cached.columns:
                        if "market" in df_cached.columns:
                            self._market_map = dict(zip(df_cached["stock_id"], df_cached["market"]))
                        return df_cached
            except Exception:
                pass

        rows: List[Dict[str, str]] = []
        endpoints = [
            ("TWSE", "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"),
            ("TPEX", "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes"),
        ]
        for mkt, url in endpoints:
            try:
                resp = _HTTP_SESSION.get(url, timeout=6.0)
                if resp.status_code == 200:
                    for item in resp.json():
                        code = str(item.get("Code") or item.get("SecuritiesCompanyCode") or "").strip().upper()
                        name = str(item.get("Name") or item.get("CompanyName") or code).strip()
                        if code and len(code) in (4, 5, 6) and code[:4].isdigit() and code not in DELISTED_IDS:
                            rows.append({"stock_id": code, "stock_name": name, "market": mkt})
            except Exception:
                continue

        if rows:
            df_out = pd.DataFrame(rows).drop_duplicates(subset=["stock_id"]).sort_values("stock_id")
            self._market_map = dict(zip(df_out["stock_id"], df_out["market"]))
            tmp = self.stock_list_path.with_suffix(f".{threading.get_ident()}.tmp")
            with DATA_IO_LOCK:
                df_out.to_csv(tmp, index=False)
                os.replace(tmp, self.stock_list_path)
            return df_out

        fallback_rows = [{"stock_id": x["id"], "stock_name": x["name"], "market": "TWSE"} for x in load_watchlist()]
        for fp in self.data_dir.rglob("*.*"):
            if fp.suffix in (".parquet", ".csv") and fp.stem.isdigit():
                fallback_rows.append({"stock_id": fp.stem, "stock_name": fp.stem, "market": "TWSE"})
        return pd.DataFrame(fallback_rows).drop_duplicates(subset=["stock_id"]).sort_values("stock_id")

    def get_full_tw_scan_tickers(
        self,
        min_vol_lots: int = 0,
        smart_prefilter: bool = True,
        include_etf: bool = False,
    ) -> List[str]:
        slist = self.update_stock_list()
        if slist.empty or "stock_id" not in slist.columns:
            return [x["id"] for x in load_watchlist()]
        ids = [str(x).strip().upper() for x in slist["stock_id"].tolist() if str(x).strip()[:4].isdigit()]
        if not include_etf:
            ids = [x for x in ids if not x.startswith("00")]
        ids = [x for x in ids if x not in DELISTED_IDS]
        if smart_prefilter and min_vol_lots > 0:
            ids = [x for x in ids if quick_cache_vol_ok(x, min_vol_lots)]
        return sorted(set(ids))

    def _cache_file(self, sid: str) -> Path:
        return self.data_dir / f"{sid}.parquet"

    def load_cached_df(self, sid: str) -> pd.DataFrame:
        fp = self._cache_file(sid)
        if fp.exists():
            try:
                df = pd.read_parquet(fp)
                if not df.empty:
                    df.index = pd.to_datetime(df.index)
                    return df.sort_index()
            except Exception:
                pass
        for csv_fp in (self.data_dir / "raw" / f"{sid}.csv", self.data_dir / f"{sid}.csv"):
            if csv_fp.exists():
                try:
                    df = pd.read_csv(csv_fp, index_col=0, parse_dates=True)
                    if not df.empty:
                        return df.sort_index()
                except Exception:
                    pass
        return pd.DataFrame()

    def sync_one_ticker(self, sid: str, start_date: str = "2024-01-01", adjust_split: bool = True) -> pd.DataFrame:
        sid = str(sid).strip().upper()
        if not sid or sid in DELISTED_IDS:
            return pd.DataFrame()

        mkt = self._market_map.get(sid, "TWSE")
        suffixes = (".TWO", ".TW") if mkt == "TPEX" else (".TW", ".TWO")

        df_new = pd.DataFrame()
        for suffix in suffixes:
            try:
                ticker = yf.Ticker(f"{sid}{suffix}")
                hist = ticker.history(start=start_date, auto_adjust=bool(adjust_split), timeout=5)
                if hist is not None and not hist.empty and len(hist) >= 5:
                    df_new = hist.rename(
                        columns={
                            "Open": "open",
                            "High": "high",
                            "Low": "low",
                            "Close": "close",
                            "Volume": "volume",
                        }
                    )[["open", "high", "low", "close", "volume"]].copy()
                    dt_idx = pd.to_datetime(df_new.index)
                    if getattr(dt_idx, "tz", None) is not None:
                        dt_idx = dt_idx.tz_localize(None)
                    df_new.index = dt_idx
                    df_new = df_new.dropna(subset=["close"])
                    break
            except Exception:
                continue

        if df_new.empty:
            return self.load_cached_df(sid)

        target = self._cache_file(sid)
        tmp = target.with_suffix(f".{threading.get_ident()}.tmp")
        with DATA_IO_LOCK:
            try:
                df_new.to_parquet(tmp)
                os.replace(tmp, target)
            except Exception:
                csv_target = self.data_dir / f"{sid}.csv"
                df_new.to_csv(csv_target)
        return df_new

    def get_stock_data(
        self,
        sid: str,
        start_date: str = "2025-01-01",
        fetch_online: bool = False,
        adjust_split: bool = True,
    ) -> pd.DataFrame:
        df = self.load_cached_df(sid)
        if fetch_online or df.empty:
            df_synced = self.sync_one_ticker(sid, start_date=start_date, adjust_split=adjust_split)
            if not df_synced.empty:
                df = df_synced
        if df.empty:
            return df
        try:
            df = df[df.index >= pd.to_datetime(start_date)]
        except Exception:
            pass
        return df.sort_index()
