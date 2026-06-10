"""
NSE Intraday Backtesting Framework
===================================
vectorbt-based framework for Indian equity intraday strategies.

Quick start::

    from nse_backtest.data import fetch_bars
    from nse_backtest.backtest import run_backtest
    from nse_backtest.strategy import ema_crossover

    ohlcv = fetch_bars("RELIANCE", "2024-01-01", "2024-06-01")
    result = run_backtest(ohlcv, ema_crossover, fast=9, slow=21)
    print(result["metrics"])
"""
from .data import fetch_bars
from .costs import IndianCostModel
from .backtest import run_backtest
from .metrics import compute_metrics, print_metrics_report
from .walk_forward import walk_forward_backtest
from . import strategy

__all__ = [
    "fetch_bars",
    "IndianCostModel",
    "run_backtest",
    "compute_metrics",
    "print_metrics_report",
    "walk_forward_backtest",
    "strategy",
]
