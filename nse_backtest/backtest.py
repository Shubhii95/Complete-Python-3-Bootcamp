"""
Core backtesting engine: vectorbt Portfolio with full Indian cost model.

Design
------
- Uses vbt.Portfolio.from_signals() (vectorised, fast).
- Fees wired to IndianCostModel: variable component as ``fees`` fraction,
  fixed ₹20 brokerage as ``fixed_fees`` (per order, both sides).
- Slippage handled inside the variable fee fraction so it scales with
  position size automatically.
- Signal function returns 1/0/-1; engine converts to entries/exits for
  long and short legs separately.
"""
from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import pandas as pd
import vectorbt as vbt

from .costs import IndianCostModel
from .metrics import compute_metrics

logger = logging.getLogger(__name__)

# vectorbt global settings: suppress noise
vbt.settings.plotting["layout"]["template"] = "plotly_white"


def run_backtest(
    ohlcv: pd.DataFrame,
    signal_fn: Callable[..., pd.Series],
    initial_capital: float = 100_000.0,
    cost_model: IndianCostModel | None = None,
    position_size_pct: float = 0.95,
    allow_short: bool = True,
    freq: str = "5min",
    **strategy_params,
) -> dict:
    """
    Run a single backtest.

    Parameters
    ----------
    ohlcv : pd.DataFrame
        OHLCV data from ``fetch_bars()``.
    signal_fn : callable
        Strategy function ``(ohlcv, **params) -> pd.Series`` returning 1/0/-1.
    initial_capital : float
        Starting cash in ₹ (default ₹1 lakh).
    cost_model : IndianCostModel, optional
        Indian cost model instance. Defaults to IndianCostModel() with 0.05% slippage.
    position_size_pct : float
        Fraction of capital allocated per position (default 0.95 leaves buffer for costs).
    allow_short : bool
        Whether to take short positions (default True).
    freq : str
        Bar frequency string (default "5min").
    **strategy_params
        Forwarded verbatim to *signal_fn*.

    Returns
    -------
    dict with keys:
        portfolio   – vbt.Portfolio object
        metrics     – performance metric dict from compute_metrics()
        signal      – pd.Series of raw 1/0/-1 signals
        cost_model  – IndianCostModel used
    """
    if cost_model is None:
        cost_model = IndianCostModel()

    close = ohlcv["Close"].squeeze()

    # Generate signals
    signal = signal_fn(ohlcv, **strategy_params)
    signal = signal.reindex(close.index).fillna(0).astype(int)

    # Estimate representative order size for fee calibration
    avg_price = float(close.median())
    trade_value = initial_capital * position_size_pct   # fixed ₹ per trade
    approx_qty = max(1, int(trade_value / avg_price))

    # Variable fee fraction (per side), excluding fixed brokerage
    var_fee = cost_model.effective_fee_pct(avg_price, approx_qty)
    fixed_fee = cost_model.brokerage_flat  # ₹20 per order

    logger.info(
        "Cost model: variable=%.4f%% per side, fixed=₹%.0f per order | trade value ₹%.0f",
        var_fee * 100,
        fixed_fee,
        trade_value,
    )

    # Build entry/exit masks
    long_entries = (signal == 1).values
    long_exits = (signal != 1).values
    short_entries = (signal == -1).values & allow_short
    short_exits = (signal != -1).values

    # Run vectorbt portfolio.
    # SizeType.Value (fixed ₹ per trade) is used because SizeType.Percent
    # does not support same-bar position reversals (long→short) in vbt 1.x.
    # trade_value stays constant; this is standard for intraday fixed-lot sizing.
    pf = vbt.Portfolio.from_signals(
        close=close,
        entries=long_entries,
        exits=long_exits,
        short_entries=short_entries if allow_short else None,
        short_exits=short_exits if allow_short else None,
        init_cash=initial_capital,
        size=trade_value,
        size_type="Value",
        fees=var_fee,
        fixed_fees=fixed_fee,
        freq=freq,
        upon_long_conflict="Entry",
        upon_short_conflict="Entry",
        upon_opposite_entry="Close",  # close existing leg before opening opposite
    )

    metrics = compute_metrics(pf)

    return {
        "portfolio": pf,
        "metrics": metrics,
        "signal": signal,
        "cost_model": cost_model,
    }


def run_parameter_grid(
    ohlcv: pd.DataFrame,
    signal_fn: Callable[..., pd.Series],
    param_grid: dict[str, list],
    initial_capital: float = 100_000.0,
    cost_model: IndianCostModel | None = None,
    position_size_pct: float = 0.95,
    allow_short: bool = True,
    sort_by: str = "expectancy",
) -> pd.DataFrame:
    """
    Grid-search strategy parameters, returning a DataFrame of metrics
    sorted by *sort_by*.

    Parameters
    ----------
    param_grid : dict
        e.g. {"fast": [5, 9, 13], "slow": [21, 34, 55]}

    Returns
    -------
    pd.DataFrame  Sorted leaderboard with all metrics + param columns.
    """
    import itertools

    keys = list(param_grid.keys())
    values = list(param_grid.values())
    rows = []

    for combo in itertools.product(*values):
        params = dict(zip(keys, combo))
        try:
            result = run_backtest(
                ohlcv, signal_fn,
                initial_capital=initial_capital,
                cost_model=cost_model,
                position_size_pct=position_size_pct,
                allow_short=allow_short,
                **params,
            )
            row = {**params, **result["metrics"]}
            rows.append(row)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Params %s failed: %s", params, exc)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False).reset_index(drop=True)
    return df
