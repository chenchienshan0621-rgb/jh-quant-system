from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = DATA_DIR / "reports"

INDICATOR_PARAMS = {
    "ma_short": 5,
    "ma_mid_short": 10,
    "ma_mid": 20,
    "ma_long": 60,
    "atr_period": 14,
    "vma_short": 5,
    "vma_mid": 10,
    "vma_long": 20,
}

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
