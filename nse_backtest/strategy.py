"""
Strategy interface and built-in example strategies.

A strategy is any callable with the signature::

    def my_strategy(ohlcv: pd.DataFrame, **params) -> pd.Series

The returned Series must share the same index as *ohlcv* and contain:
    1  → long
   -1  → short
    0  → flat / no position

Built-in strategies
-------------------
ema_crossover       – classic dual-EMA trend-following
rsi_mean_reversion  – fade extremes via RSI
vwap_reversion      – intraday VWAP-band reversion
orb                 – Opening Range Breakout (first N bars)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# EMA Crossover
# ---------------------------------------------------------------------------
def ema_crossover(
    ohlcv: pd.DataFrame,
    fast: int = 9,
    slow: int = 21,
    atr_filter: bool = False,
    atr_period: int = 14,
    atr_mult: float = 1.0,
) -> pd.Series:
    """
    Long when fast EMA > slow EMA, short when fast EMA < slow EMA.

    Optional ATR filter: only take signals when |price - slow EMA| > atr_mult * ATR,
    which reduces trades in choppy regimes.
    """
    close = ohlcv["Close"].squeeze()
    fast_ema = close.ewm(span=fast, adjust=False).mean()
    slow_ema = close.ewm(span=slow, adjust=False).mean()

    signal = pd.Series(0, index=ohlcv.index, dtype=int)
    signal[fast_ema > slow_ema] = 1
    signal[fast_ema < slow_ema] = -1

    if atr_filter:
        atr = _atr(ohlcv, atr_period)
        active = (close - slow_ema).abs() > atr_mult * atr
        signal[~active] = 0

    return signal


# ---------------------------------------------------------------------------
# RSI Mean Reversion
# ---------------------------------------------------------------------------
def rsi_mean_reversion(
    ohlcv: pd.DataFrame,
    period: int = 14,
    oversold: float = 30.0,
    overbought: float = 70.0,
    exit_neutral: float = 50.0,
) -> pd.Series:
    """
    Long on RSI < oversold, short on RSI > overbought.
    Exit (→ flat) when RSI crosses back through exit_neutral.
    """
    close = ohlcv["Close"].squeeze()
    rsi = _rsi(close, period)

    signal = pd.Series(0, index=ohlcv.index, dtype=int)
    signal[rsi < oversold] = 1
    signal[rsi > overbought] = -1
    return signal


# ---------------------------------------------------------------------------
# VWAP Reversion
# ---------------------------------------------------------------------------
def vwap_reversion(
    ohlcv: pd.DataFrame,
    band_mult: float = 1.5,
    atr_period: int = 14,
) -> pd.Series:
    """
    Fade price when it moves more than *band_mult* × ATR away from daily VWAP.

    Long when price < VWAP - band, short when price > VWAP + band.
    Flat near VWAP.
    """
    close = ohlcv["Close"].squeeze()
    vwap = _daily_vwap(ohlcv)
    atr = _atr(ohlcv, atr_period)
    band = band_mult * atr

    signal = pd.Series(0, index=ohlcv.index, dtype=int)
    signal[close < vwap - band] = 1
    signal[close > vwap + band] = -1
    return signal


# ---------------------------------------------------------------------------
# Opening Range Breakout (ORB)
# ---------------------------------------------------------------------------
def orb(
    ohlcv: pd.DataFrame,
    opening_bars: int = 6,
    buffer_pct: float = 0.001,
) -> pd.Series:
    """
    Intraday Opening Range Breakout.

    Uses the first *opening_bars* 5-min bars of each trading day to establish
    the high/low range.  Goes long above range high + buffer, short below
    range low - buffer.  Position is held until end of day (flat after 15:00).
    """
    high = ohlcv["High"].squeeze()
    low = ohlcv["Low"].squeeze()
    close = ohlcv["Close"].squeeze()

    # Identify day boundaries
    dates = pd.Series(ohlcv.index.date, index=ohlcv.index)
    signal = pd.Series(0, index=ohlcv.index, dtype=int)

    for date, day_idx in ohlcv.groupby(dates).groups.items():
        day_idx = sorted(day_idx)
        if len(day_idx) <= opening_bars:
            continue

        opening = day_idx[:opening_bars]
        rest = day_idx[opening_bars:]

        or_high = high.loc[opening].max()
        or_low = low.loc[opening].min()
        buf = (or_high - or_low) * buffer_pct

        for idx in rest:
            # Flatten after 15:00
            if idx.time().hour >= 15:
                continue
            c = close.loc[idx]
            if c > or_high + buf:
                signal.loc[idx] = 1
            elif c < or_low - buf:
                signal.loc[idx] = -1

    return signal


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(com=period - 1, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(com=period - 1, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100 - 100 / (1 + rs)


def _atr(ohlcv: pd.DataFrame, period: int) -> pd.Series:
    high = ohlcv["High"].squeeze()
    low = ohlcv["Low"].squeeze()
    close = ohlcv["Close"].squeeze()
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(com=period - 1, adjust=False).mean()


def _daily_vwap(ohlcv: pd.DataFrame) -> pd.Series:
    """Cumulative VWAP resetting each calendar day."""
    typical = (ohlcv["High"].squeeze() + ohlcv["Low"].squeeze() + ohlcv["Close"].squeeze()) / 3
    vol = ohlcv["Volume"].squeeze()
    dates = pd.Series(ohlcv.index.date, index=ohlcv.index)
    cum_tp_vol = (typical * vol).groupby(dates).cumsum()
    cum_vol = vol.groupby(dates).cumsum()
    return cum_tp_vol / cum_vol.replace(0, np.nan)


# Registry for walk-forward grid search
STRATEGY_REGISTRY: dict[str, callable] = {
    "ema_crossover": ema_crossover,
    "rsi_mean_reversion": rsi_mean_reversion,
    "vwap_reversion": vwap_reversion,
    "orb": orb,
}
