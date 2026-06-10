"""
Data layer: yfinance 5-min OHLCV bars with parquet cache.

NSE symbols are automatically suffixed with .NS if no exchange suffix present.
Cache lives in data/cache/ keyed by (symbol, start, end, interval).
"""
import hashlib
import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

CACHE_DIR = Path("data/cache")


def _cache_path(symbol: str, start: str, end: str, interval: str) -> Path:
    key = hashlib.md5(f"{symbol}|{start}|{end}|{interval}".encode()).hexdigest()
    return CACHE_DIR / f"{symbol.replace('.', '_')}_{interval}_{key[:8]}.parquet"


def fetch_bars(
    symbol: str,
    start: str,
    end: str,
    interval: str = "5m",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Return OHLCV DataFrame for *symbol* between *start* and *end*.

    Parameters
    ----------
    symbol : str
        NSE ticker (e.g. "RELIANCE", "TCS"). ".NS" appended automatically.
    start, end : str
        ISO date strings "YYYY-MM-DD".
    interval : str
        yfinance interval (default "5m"). Other valid values: "1m", "15m", "1h".
    force_refresh : bool
        Bypass cache and re-download.

    Returns
    -------
    pd.DataFrame
        Columns: Open, High, Low, Close, Volume. Index: DatetimeTZ (Asia/Kolkata).

    Notes
    -----
    yfinance only serves 5-min data ~60 days back from today. For longer
    histories use 1-day bars or a paid data provider.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ticker = symbol if "." in symbol else f"{symbol}.NS"
    cache = _cache_path(ticker, start, end, interval)

    if cache.exists() and not force_refresh:
        logger.info("Cache hit: %s", cache)
        df = pd.read_parquet(cache)
        return _clean(df)

    logger.info("Downloading %s [%s – %s] @ %s", ticker, start, end, interval)
    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        progress=False,
        auto_adjust=True,
    )

    if df.empty:
        raise ValueError(
            f"No data returned for {ticker}. "
            "Check the symbol and date range — yfinance 5-min data is limited to ~60 days."
        )

    df = _clean(df)
    df.to_parquet(cache)
    logger.info("Cached %d bars to %s", len(df), cache)
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise columns and drop incomplete bars (NaN close)."""
    # yfinance sometimes returns multi-level columns; flatten
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.dropna(subset=["Close"], inplace=True)
    # Localise to IST if tz-naive
    if df.index.tz is None:
        df.index = df.index.tz_localize("Asia/Kolkata")
    else:
        df.index = df.index.tz_convert("Asia/Kolkata")
    return df


def filter_market_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only bars between 09:15 and 15:30 IST (NSE cash session)."""
    t = df.index.time
    import datetime
    start = datetime.time(9, 15)
    end = datetime.time(15, 30)
    mask = (t >= start) & (t <= end)
    return df.loc[mask].copy()


def fetch_multiple(
    symbols: list[str],
    start: str,
    end: str,
    interval: str = "5m",
) -> dict[str, pd.DataFrame]:
    """Fetch bars for a list of symbols, returning {symbol: df} dict."""
    return {sym: fetch_bars(sym, start, end, interval) for sym in symbols}
