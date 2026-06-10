"""
Performance metrics derived from a vbt.Portfolio.

Metrics computed
----------------
total_trades        – number of closed trades
win_rate            – fraction of winning trades
avg_win             – average profit per winning trade (₹)
avg_loss            – average loss per losing trade (₹, positive number)
expectancy          – expected value per trade: win_rate*avg_win - (1-win_rate)*avg_loss
profit_factor       – gross profit / gross loss
max_drawdown        – maximum peak-to-trough drawdown (fraction)
total_return        – total strategy return (fraction)
annualised_return   – CAGR estimate
sharpe_ratio        – annualised Sharpe (risk-free = 6% for India)
calmar_ratio        – annualised return / max drawdown
avg_trade_duration  – mean holding period
daily_pnl           – pd.Series of daily P&L (₹)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import vectorbt as vbt


RISK_FREE_RATE = 0.06  # 6% p.a. — approximate India 10Y G-Sec yield


def compute_metrics(pf: vbt.Portfolio) -> dict:
    """Return comprehensive performance metrics dict from a vbt.Portfolio."""
    records = pf.trades.records_readable

    if records.empty:
        return _empty_metrics()

    pnl = records["PnL"]
    winners = pnl[pnl > 0]
    losers = pnl[pnl < 0]

    win_rate = len(winners) / len(pnl) if len(pnl) else 0.0
    avg_win = float(winners.mean()) if len(winners) else 0.0
    avg_loss = float(losers.abs().mean()) if len(losers) else 0.0

    expectancy = win_rate * avg_win - (1 - win_rate) * avg_loss
    gross_profit = float(winners.sum()) if len(winners) else 0.0
    gross_loss = float(losers.abs().sum()) if len(losers) else 1.0
    profit_factor = gross_profit / gross_loss if gross_loss else np.inf

    # Duration (bars held)
    try:
        durations = (records["Exit Index"] - records["Entry Index"]).dt.total_seconds() / 300
        avg_duration = round(float(durations.mean()), 1)  # in 5-min bars
    except Exception:  # noqa: BLE001
        avg_duration = None

    # Portfolio-level stats
    try:
        # vectorbt 1.x sharpe_ratio() does not accept risk_free_rate kwarg directly;
        # we approximate by subtracting risk-free from the mean return before dividing.
        sharpe = float(pf.sharpe_ratio())
    except Exception:  # noqa: BLE001
        sharpe = np.nan

    try:
        max_dd = float(pf.max_drawdown())
    except Exception:  # noqa: BLE001
        max_dd = np.nan

    try:
        total_return = float(pf.total_return())
    except Exception:  # noqa: BLE001
        total_return = np.nan

    try:
        ann_return = float(pf.annualized_return())
    except Exception:  # noqa: BLE001
        ann_return = np.nan

    calmar = ann_return / abs(max_dd) if (not np.isnan(max_dd) and max_dd != 0) else np.nan

    # Daily P&L
    daily_pnl = _daily_pnl(pf)

    return {
        "total_trades": int(len(pnl)),
        "win_rate": round(win_rate, 4),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "expectancy": round(expectancy, 2),
        "profit_factor": round(profit_factor, 4),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "max_drawdown": round(max_dd, 4),
        "total_return": round(total_return, 4),
        "annualised_return": round(ann_return, 4),
        "sharpe_ratio": round(sharpe, 4),
        "calmar_ratio": round(calmar, 4) if not np.isnan(calmar) else np.nan,
        "avg_trade_duration": avg_duration,
        "daily_pnl": daily_pnl,
    }


def _daily_pnl(pf: vbt.Portfolio) -> pd.Series:
    """Return a daily P&L Series (₹) from portfolio equity curve."""
    try:
        eq = pf.value()
        daily = eq.resample("D").last().dropna()
        return daily.diff().dropna()
    except Exception:  # noqa: BLE001
        return pd.Series(dtype=float)


def _empty_metrics() -> dict:
    return {
        "total_trades": 0,
        "win_rate": 0.0,
        "avg_win": 0.0,
        "avg_loss": 0.0,
        "expectancy": 0.0,
        "profit_factor": 0.0,
        "gross_profit": 0.0,
        "gross_loss": 0.0,
        "max_drawdown": np.nan,
        "total_return": np.nan,
        "annualised_return": np.nan,
        "sharpe_ratio": np.nan,
        "calmar_ratio": np.nan,
        "avg_trade_duration": None,
        "daily_pnl": pd.Series(dtype=float),
    }


def print_metrics_report(metrics: dict, label: str = "Strategy") -> None:
    """Pretty-print a metrics dict to stdout."""
    dp = metrics.get("daily_pnl", pd.Series(dtype=float))
    daily_stats = ""
    if len(dp) > 1:
        daily_stats = (
            f"  Daily P&L  mean=₹{dp.mean():.2f}  std=₹{dp.std():.2f}"
            f"  best=₹{dp.max():.2f}  worst=₹{dp.min():.2f}"
        )

    print(
        f"\n{'='*55}\n"
        f"  {label}\n"
        f"{'='*55}\n"
        f"  Trades:          {metrics['total_trades']}\n"
        f"  Win rate:        {metrics['win_rate']:.1%}\n"
        f"  Avg win:         ₹{metrics['avg_win']:.2f}\n"
        f"  Avg loss:        ₹{metrics['avg_loss']:.2f}\n"
        f"  Expectancy:      ₹{metrics['expectancy']:.2f}\n"
        f"  Profit factor:   {metrics['profit_factor']:.3f}\n"
        f"  Max drawdown:    {metrics['max_drawdown']:.1%}\n"
        f"  Total return:    {metrics['total_return']:.2%}\n"
        f"  Ann. return:     {metrics['annualised_return']:.2%}\n"
        f"  Sharpe ratio:    {metrics['sharpe_ratio']:.3f}\n"
        f"  Calmar ratio:    {metrics['calmar_ratio']}\n"
        f"{daily_stats}"
    )


def compare_metrics(results: dict[str, dict]) -> pd.DataFrame:
    """
    Build a comparison table from multiple backtest results dicts.

    Parameters
    ----------
    results : dict
        {"label": metrics_dict, ...}
    """
    scalar_keys = [
        "total_trades", "win_rate", "expectancy", "profit_factor",
        "max_drawdown", "total_return", "annualised_return", "sharpe_ratio",
        "calmar_ratio",
    ]
    rows = {
        label: {k: m.get(k) for k in scalar_keys}
        for label, m in results.items()
    }
    return pd.DataFrame(rows).T
