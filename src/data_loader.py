# -*- coding: utf-8 -*-
"""
Market data loader with local Stooq CSV priority and Yahoo Finance fallback.
"""
import json
import urllib.request
import numpy as np
import pandas as pd

try:
    from config import DATA_DIR
except ImportError:
    from .config import DATA_DIR


def load_stooq_csv(ticker: str) -> pd.Series | None:
    """Load daily closing prices from a local Stooq CSV file in data/."""
    clean_ticker = ticker.lower().replace(".wa", "").replace(".pl", "")
    candidates = list(DATA_DIR.glob(f"*{clean_ticker}*.csv")) + [
        DATA_DIR / f"{clean_ticker}.csv",
        DATA_DIR / f"{clean_ticker}_d.csv",
        DATA_DIR / f"{clean_ticker}_pl_d.csv",
    ]
    seen = set()
    for path in candidates:
        if path.exists() and path not in seen:
            seen.add(path)
            try:
                df = pd.read_csv(path)
                date_col = "Data" if "Data" in df.columns else "Date"
                close_col = "Zamkniecie" if "Zamkniecie" in df.columns else "Close"
                df[date_col] = pd.to_datetime(df[date_col])
                series = pd.Series(df[close_col].values, index=df[date_col], name=ticker).dropna()
                series = series.sort_index()
                print(f"  [Stooq] Loaded local CSV: {path.name} ({len(series)} sessions)")
                return series
            except Exception as exc:
                print(f"  [Stooq Warning] Failed reading {path.name}: {exc}")
    return None


def fetch_yahoo_daily(ticker: str, range_str: str = "5y") -> pd.Series:
    """Fetch daily closing prices from the Yahoo Finance chart endpoint."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range={range_str}&interval=1d"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=15) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    result = payload["chart"]["result"][0]
    dates = pd.to_datetime(result["timestamp"], unit="s").date
    closes = result["indicators"]["quote"][0]["close"]
    series = pd.Series(closes, index=pd.to_datetime(dates), name=ticker).dropna()
    return series.sort_index()


def fetch_price_series(ticker: str, years: int = 5) -> pd.Series:
    """Return daily price series from local Stooq CSV first, falling back to Yahoo Finance."""
    local_series = load_stooq_csv(ticker)
    if local_series is not None and len(local_series) > 100:
        return local_series
    return fetch_yahoo_daily(ticker, range_str=f"{years}y")


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Compute daily logarithmic returns: R_t = ln(P_t / P_{t-1})."""
    return np.log(prices / prices.shift(1)).dropna()


def prepare_market_dataset(
    company_ticker: str,
    market_ticker: str = "ETFBW20TR.WA",
    years: int = 5,
) -> pd.DataFrame:
    """Align company and market daily closing prices and compute log returns."""
    p_comp = fetch_price_series(company_ticker, years=years)
    p_mkt = fetch_price_series(market_ticker, years=years)

    df = pd.DataFrame({"comp_price": p_comp, "mkt_price": p_mkt}).dropna()
    df["R_comp"] = compute_log_returns(df["comp_price"])
    df["R_mkt"] = compute_log_returns(df["mkt_price"])
    return df.dropna()
