import os
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import yfinance as yf

_DATA_IO_LOCK = threading.Lock()
_STOCK_LIST_CACHE: Dict[str, Tuple[float, pd.DataFrame]] = {}
_STOCK_LIST_TTL_SEC = 300.0

_HTTP_SESSION = requests.Session()
_HTTP_SESSION.headers.update({"User-Agent": "Mozilla/5.0"})
_ADAPTER = HTTPAdapter(pool_connections=16, pool_maxsize=32)
_HTTP_SESSION.mount("https://", _ADAPTER)
_HTTP_SESSION.mount("http://", _ADAPTER)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{threading.get_ident()}.tmp")
    with _DATA_IO_LOCK:
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, path)


class TaiwanStockDataManager:
    def __init__(
        self,
        raw_dir: str = "data/raw",
        processed_dir: str = "data/processed",
        list_cache: str = "data/stock_list.csv",
    ):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.list_cache = Path(list_cache)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.list_cache.parent.mkdir(parents=True, exist_ok=True)

    def _ensure_datetime_index(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame() if df is None else df
        df = df.copy()
        if "raw_close" not in df.columns and "close" in df.columns:
            df["raw_close"] = df["close"]
        if "date" in df.columns:
            df.index = pd.to_datetime(df["date"], errors="coerce")
            df = df[df.index.notna()]
            df.index.name = "date"
        elif not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, errors="coerce")
            df = df[df.index.notna()]
            df.index.name = "date"
        if getattr(df.index, "tz", None) is not None:
            df.index = df.index.tz_localize(None)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df

    def _filter_date_range(
        self,
        df: pd.DataFrame,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        out = df
        if start_date:
            try:
                out = out[out.index >= pd.Timestamp(start_date)]
            except Exception:
                pass
        if end_date:
            try:
                out = out[out.index <= pd.Timestamp(end_date)]
            except Exception:
                pass
        return out

    def get_stock_list(self, force_refresh: bool = False) -> pd.DataFrame:
        cache_key = str(self.list_cache.resolve())
        now = time.monotonic()
        if not force_refresh:
            cached = _STOCK_LIST_CACHE.get(cache_key)
            if cached and (now - cached[0]) < _STOCK_LIST_TTL_SEC:
                return cached[1].copy()

        if self.list_cache.exists() and not force_refresh:
            try:
                df_cached = pd.read_csv(self.list_cache, dtype={"stock_id": str})
                if not df_cached.empty and "stock_id" in df_cached.columns:
                    _STOCK_LIST_CACHE[cache_key] = (now, df_cached)
                    return df_cached.copy()
            except Exception:
                pass

        try:
            resp = _HTTP_SESSION.get(
                "https://api.finmindtrade.com/api/v4/data",
                params={"dataset": "TaiwanStockInfo"},
                timeout=10,
            )
            data = resp.json().get("data", []) if resp.status_code == 200 else []
            if data:
                df = pd.DataFrame(data)
                df = df[df["type"].isin(["twse", "tpex"])].copy()
                df["stock_id"] = df["stock_id"].astype(str).str.strip()
                df = df[df["stock_id"].str.match(r"^([1-9][0-9]{3}|00[0-9]{3,4}[A-Z]?)$")]
                df = df[["stock_id", "stock_name", "type"]].drop_duplicates(subset=["stock_id"])
                _atomic_write_csv(df, self.list_cache)
                _STOCK_LIST_CACHE[cache_key] = (now, df)
                return df.copy()
        except Exception:
            pass

        default_stocks = [
            ("2330", "台積電", "twse"), ("2317", "鴻海", "twse"), ("2454", "聯發科", "twse"),
            ("2382", "廣達", "twse"), ("3231", "緯創", "twse"), ("2308", "台達電", "twse"),
            ("2881", "富邦金", "twse"), ("2882", "國泰金", "twse"), ("2603", "長榮", "twse"),
            ("2618", "長榮航", "twse"), ("3518", "柏騰", "twse"), ("6147", "頎邦", "tpex"),
            ("3005", "神基", "twse"), ("3213", "茂訊", "tpex"), ("3416", "融程電", "twse"),
            ("1537", "廣隆", "twse"), ("0050", "元大台灣50", "twse"), ("006208", "富邦台50", "twse"),
            ("00878", "國泰永續高股息", "twse"), ("00919", "群益台灣精選高息", "twse"),
        ]
        df_default = pd.DataFrame(default_stocks, columns=["stock_id", "stock_name", "type"])
        _atomic_write_csv(df_default, self.list_cache)
        _STOCK_LIST_CACHE[cache_key] = (now, df_default)
        return df_default.copy()

    def update_stock_list(self, force_refresh: bool = False) -> pd.DataFrame:
        return self.get_stock_list(force_refresh=force_refresh)

    def get_stock_name(self, stock_id: str) -> str:
        stock_id = str(stock_id).strip()
        df_list = self.get_stock_list()
        matched = df_list[df_list["stock_id"] == stock_id]
        if not matched.empty:
            return str(matched.iloc[0]["stock_name"])
        try:
            for suffix in (".TW", ".TWO"):
                info = yf.Ticker(f"{stock_id}{suffix}").info
                if info and info.get("shortName"):
                    return str(info["shortName"])
        except Exception:
            pass
        return stock_id

    def get_stock_name_map(self) -> Dict[str, str]:
        df_list = self.get_stock_list()
        return dict(zip(df_list["stock_id"], df_list["stock_name"]))

    def _fetch_from_yfinance(
        self,
        stock_id: str,
        start_date: str,
        end_date: Optional[str] = None,
        market_type: Optional[str] = None,
    ) -> pd.DataFrame:
        suffixes = (".TWO", ".TW") if str(market_type or "").lower() == "tpex" else (".TW", ".TWO")
        for suffix in suffixes:
            try:
                ticker = yf.Ticker(f"{stock_id}{suffix}")
                hist = ticker.history(start=start_date, end=end_date, auto_adjust=False, timeout=8)
                if hist is not None and not hist.empty and len(hist) >= 5:
                    hist = hist.reset_index()
                    date_col = "Date" if "Date" in hist.columns else hist.columns[0]
                    dt_s = pd.to_datetime(hist[date_col])
                    if getattr(dt_s.dt, "tz", None) is not None:
                        dt_s = dt_s.dt.tz_localize(None)
                    df = pd.DataFrame({
                        "date": dt_s.dt.strftime("%Y-%m-%d"),
                        "open": hist["Open"].astype(float).round(2),
                        "high": hist["High"].astype(float).round(2),
                        "low": hist["Low"].astype(float).round(2),
                        "close": hist["Close"].astype(float).round(2),
                        "volume": (hist["Volume"].astype(float) / 1000.0).round(0),
                    })
                    df = df.dropna(subset=["close"])
                    df = df[df["volume"] > 0].reset_index(drop=True)
                    if not df.empty:
                        return df
            except Exception:
                continue
        return pd.DataFrame()

    def _fetch_from_finmind(
        self,
        stock_id: str,
        start_date: str,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        try:
            params = {
                "dataset": "TaiwanStockPrice",
                "data_id": stock_id,
                "start_date": start_date,
            }
            if end_date:
                params["end_date"] = end_date
            resp = _HTTP_SESSION.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=10)
            data = resp.json().get("data", []) if resp.status_code == 200 else []
            if data:
                raw = pd.DataFrame(data)
                df = pd.DataFrame({
                    "date": raw["date"].astype(str),
                    "open": raw["open"].astype(float).round(2),
                    "high": raw["max"].astype(float).round(2),
                    "low": raw["min"].astype(float).round(2),
                    "close": raw["close"].astype(float).round(2),
                    "volume": (raw["Trading_Volume"].astype(float) / 1000.0).round(0),
                })
                df = df[df["volume"] > 0].reset_index(drop=True)
                return df
        except Exception:
            pass
        return pd.DataFrame()

    def _read_local_cache(self, stock_id: str) -> pd.DataFrame:
        cache_file = self.raw_dir / f"{stock_id}.csv"
        if cache_file.exists():
            try:
                df_cached = pd.read_csv(cache_file)
                if not df_cached.empty and len(df_cached) >= 5:
                    return self._ensure_datetime_index(df_cached)
            except Exception:
                pass
        # Fallback to parquet cache stored in raw/ or parent data/ directory
        for pq_file in (self.raw_dir / f"{stock_id}.parquet", self.raw_dir.parent / f"{stock_id}.parquet"):
            if pq_file.exists():
                try:
                    df_pq = pd.read_parquet(pq_file)
                    if not df_pq.empty and len(df_pq) >= 5:
                        df_pq = self._ensure_datetime_index(df_pq)
                        if "volume" in df_pq.columns:
                            v = pd.to_numeric(df_pq["volume"], errors="coerce").fillna(0.0)
                            if float(v.median()) > 200000.0:
                                df_pq["volume"] = (v / 1000.0).round(0)
                        return df_pq
                except Exception:
                    pass
        return pd.DataFrame()

    def fetch_stock_data(
        self,
        stock_id: str,
        start_date: str = "2021-01-01",
        end_date: Optional[str] = None,
        use_cache: bool = True,
        force_refresh: bool = False,
        market_type: Optional[str] = None,
        allow_online: bool = True,
        **kwargs,
    ) -> pd.DataFrame:
        stock_id = str(stock_id).strip().upper()
        cache_file = self.raw_dir / f"{stock_id}.csv"

        if use_cache and not force_refresh:
            df_cached = self._read_local_cache(stock_id)
            if not df_cached.empty:
                filtered = self._filter_date_range(df_cached, start_date, end_date)
                if len(filtered) >= 5 or not allow_online:
                    return filtered if len(filtered) >= 5 else df_cached
                # If cache covers a different window than requested, try online; fallback to cache
                df_online = self._fetch_from_yfinance(stock_id, start_date, end_date, market_type=market_type)
                if df_online.empty:
                    df_online = self._fetch_from_finmind(stock_id, start_date, end_date)
                if not df_online.empty:
                    _atomic_write_csv(df_online, cache_file)
                    return self._filter_date_range(self._ensure_datetime_index(df_online), start_date, end_date)
                return df_cached
            if not allow_online:
                return pd.DataFrame()

        df = self._fetch_from_yfinance(stock_id, start_date, end_date, market_type=market_type)
        if df.empty:
            df = self._fetch_from_finmind(stock_id, start_date, end_date)

        if df.empty:
            df_fallback = self._read_local_cache(stock_id)
            if not df_fallback.empty:
                return self._filter_date_range(df_fallback, start_date, end_date)
            raise ValueError(f"無法取得 {stock_id} 的真實股價資料，請確認代號是否正確或網路連線正常。")

        _atomic_write_csv(df, cache_file)
        return self._filter_date_range(self._ensure_datetime_index(df), start_date, end_date)

    def get_stock_data(
        self,
        stock_id: str,
        start_date: str = "2021-01-01",
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.DataFrame:
        return self.fetch_stock_data(stock_id=stock_id, start_date=start_date, end_date=end_date, **kwargs)

    def load_stock_data(
        self,
        stock_id: str,
        start_date: str = "2021-01-01",
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.DataFrame:
        return self.fetch_stock_data(stock_id=stock_id, start_date=start_date, end_date=end_date, **kwargs)

    def download_stock_data(
        self,
        stock_id: str,
        start_date: str = "2021-01-01",
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.DataFrame:
        return self.fetch_stock_data(stock_id=stock_id, start_date=start_date, end_date=end_date, **kwargs)


def fetch_stock_data(
    stock_id: str,
    start_date: str = "2021-01-01",
    end_date: Optional[str] = None,
    **kwargs,
) -> pd.DataFrame:
    return TaiwanStockDataManager().fetch_stock_data(
        stock_id=stock_id, start_date=start_date, end_date=end_date, **kwargs
    )
