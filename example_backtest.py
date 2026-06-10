"""
NSE Intraday Backtest — end-to-end example
==========================================

Runs three built-in strategies on RELIANCE 5-min bars, then
performs walk-forward validation on the best one.

Usage::

    python example_backtest.py

Outputs
-------
  • Terminal: metrics table and walk-forward summary
  • Saved to outputs/:
      equity_curve.png
      daily_pnl_distribution.png
      monthly_returns.png
      walk_forward_oos.png
      cost_breakdown.png

Note
----
yfinance 5-min data covers only the last ~60 days.  The date range
below is automatically adjusted to the last 55 days.
"""
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    stream=sys.stdout,
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ── 1. Data ────────────────────────────────────────────────────────────────
from nse_backtest.data import fetch_bars, filter_market_hours
from nse_backtest.costs import IndianCostModel

end = date.today().isoformat()
start = (date.today() - timedelta(days=55)).isoformat()

print(f"\nFetching RELIANCE 5-min bars: {start} → {end}")
try:
    ohlcv = fetch_bars("RELIANCE", start, end, interval="5m")
    ohlcv = filter_market_hours(ohlcv)
    print(f"Loaded {len(ohlcv):,} bars  ({ohlcv.index[0].date()} → {ohlcv.index[-1].date()})")
except ValueError as e:
    print(f"Data error: {e}")
    sys.exit(1)

# ── 2. Cost model demo ─────────────────────────────────────────────────────
cost_model = IndianCostModel(slippage=0.0005)  # 0.05% slippage
price_sample = float(ohlcv["Close"].median())
qty_sample = max(1, int(100_000 / price_sample))
print("\n" + cost_model.cost_summary(price_sample, qty_sample))

# ── 3. Run all built-in strategies ────────────────────────────────────────
from nse_backtest.backtest import run_backtest
from nse_backtest.metrics import print_metrics_report, compare_metrics
from nse_backtest import strategy

STRATEGIES = {
    "EMA Crossover (9/21)": (strategy.ema_crossover, {"fast": 9, "slow": 21}),
    "RSI Mean Rev (14,30/70)": (strategy.rsi_mean_reversion, {"period": 14}),
    "VWAP Reversion (1.5x ATR)": (strategy.vwap_reversion, {"band_mult": 1.5}),
    "ORB (6 bars, 0.1% buf)": (strategy.orb, {"opening_bars": 6, "buffer_pct": 0.001}),
}

results: dict[str, dict] = {}
for name, (fn, params) in STRATEGIES.items():
    print(f"\nRunning: {name}")
    res = run_backtest(
        ohlcv, fn,
        initial_capital=100_000,
        cost_model=cost_model,
        **params,
    )
    results[name] = res["metrics"]
    print_metrics_report(res["metrics"], label=name)

# Comparison table
print("\n\n--- Strategy Comparison ---")
print(compare_metrics(results).to_string())

# ── 4. Walk-forward on EMA crossover ──────────────────────────────────────
print("\n\nRunning walk-forward validation (EMA crossover, n_splits=4)...")
from nse_backtest.walk_forward import walk_forward_backtest

wf = walk_forward_backtest(
    ohlcv,
    strategy.ema_crossover,
    n_splits=4,
    train_frac=0.70,
    mode="rolling",
    param_grid={"fast": [5, 9, 13], "slow": [21, 34]},
    initial_capital=100_000,
    cost_model=cost_model,
    optimise_by="expectancy",
)
wf.print_report()

# ── 5. Save plots ─────────────────────────────────────────────────────────
from nse_backtest.plotting import (
    plot_equity_curve,
    plot_daily_pnl_distribution,
    plot_monthly_returns_heatmap,
    plot_walk_forward_oos,
    plot_cost_breakdown,
)

# Use the EMA crossover full-period portfolio for plots
ema_result = run_backtest(
    ohlcv, strategy.ema_crossover,
    initial_capital=100_000, cost_model=cost_model, fast=9, slow=21,
)
pf = ema_result["portfolio"]
daily_pnl = ema_result["metrics"]["daily_pnl"]

plots = {
    "equity_curve.png": plot_equity_curve(pf, "RELIANCE – EMA Crossover (9/21)"),
    "daily_pnl_distribution.png": plot_daily_pnl_distribution(daily_pnl, "Daily P&L Distribution"),
    "monthly_returns.png": plot_monthly_returns_heatmap(pf),
    "walk_forward_oos.png": plot_walk_forward_oos(wf),
    "cost_breakdown.png": plot_cost_breakdown(cost_model, price=price_sample, qty=qty_sample),
}

for fname, fig in plots.items():
    path = OUTPUT_DIR / fname
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"Saved: {path}")

print("\nDone. Charts saved to outputs/")
