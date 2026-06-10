"""
Visualisation utilities for backtest results.

All functions return matplotlib Figure objects so callers can
save, display, or compose them freely.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter


_INR = FuncFormatter(lambda x, _: f"₹{x:,.0f}")
_PCT = FuncFormatter(lambda x, _: f"{x:.1%}")


def plot_equity_curve(pf, title: str = "Equity Curve") -> plt.Figure:
    """Portfolio equity curve with drawdown shading."""
    eq = pf.value()
    dd = pf.drawdown()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(title, fontsize=14, fontweight="bold")

    ax1.plot(eq.index, eq.values, color="#2196F3", linewidth=1.2, label="Equity")
    ax1.yaxis.set_major_formatter(_INR)
    ax1.set_ylabel("Portfolio Value (₹)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.fill_between(dd.index, dd.values * 100, 0, color="#F44336", alpha=0.6)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    return fig


def plot_daily_pnl_distribution(daily_pnl: pd.Series, title: str = "Daily P&L Distribution") -> plt.Figure:
    """Histogram + KDE of daily P&L with key quantiles marked."""
    if daily_pnl.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        return fig

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Histogram
    ax = axes[0]
    pos = daily_pnl[daily_pnl >= 0]
    neg = daily_pnl[daily_pnl < 0]
    bins = np.linspace(daily_pnl.min(), daily_pnl.max(), 40)
    ax.hist(pos, bins=bins, color="#4CAF50", alpha=0.7, label="Profit days")
    ax.hist(neg, bins=bins, color="#F44336", alpha=0.7, label="Loss days")
    ax.axvline(daily_pnl.mean(), color="navy", linestyle="--", linewidth=1.5,
               label=f"Mean ₹{daily_pnl.mean():.0f}")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.xaxis.set_major_formatter(_INR)
    ax.set_xlabel("Daily P&L (₹)")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Cumulative P&L
    ax2 = axes[1]
    cum = daily_pnl.cumsum()
    ax2.plot(cum.index, cum.values, color="#2196F3", linewidth=1.2)
    ax2.fill_between(cum.index, cum.values, 0,
                     where=cum.values >= 0, color="#4CAF50", alpha=0.2)
    ax2.fill_between(cum.index, cum.values, 0,
                     where=cum.values < 0, color="#F44336", alpha=0.2)
    ax2.yaxis.set_major_formatter(_INR)
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Cumulative P&L (₹)")
    ax2.set_title("Cumulative Daily P&L")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    return fig


def plot_monthly_returns_heatmap(pf, title: str = "Monthly Returns (%)") -> plt.Figure:
    """Calendar heatmap of monthly returns (colour: green positive, red negative)."""
    try:
        eq = pf.value()
        monthly = eq.resample("ME").last().pct_change().dropna() * 100
        if len(monthly) < 2:
            raise ValueError("fewer than 2 monthly bars")
        monthly_df = monthly.to_frame("ret")
        monthly_df["year"] = monthly_df.index.year
        monthly_df["month"] = monthly_df.index.month
        pivot = monthly_df.pivot(index="year", columns="month", values="ret")
        pivot.columns = [_MONTH_ABBR[c] for c in pivot.columns]
        valid = pivot.values[~np.isnan(pivot.values)]
        if len(valid) == 0:
            raise ValueError("no valid monthly returns")
    except Exception:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "Insufficient data for monthly heatmap\n(need ≥2 calendar months)",
                transform=ax.transAxes, ha="center", va="center")
        ax.set_title(title)
        ax.axis("off")
        return fig

    fig, ax = plt.subplots(figsize=(14, max(3, len(pivot) * 0.7)))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    vmax = max(abs(valid).max(), 0.01)
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto",
                   vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for r in range(len(pivot.index)):
        for c in range(len(pivot.columns)):
            val = pivot.values[r, c]
            if not np.isnan(val):
                ax.text(c, r, f"{val:.1f}", ha="center", va="center",
                        fontsize=8, color="black" if abs(val) < vmax * 0.6 else "white")

    plt.colorbar(im, ax=ax, label="Return (%)")
    fig.tight_layout()
    return fig


def plot_walk_forward_oos(wf_result, metric: str = "expectancy") -> plt.Figure:
    """Bar chart of OOS metric across walk-forward splits."""
    splits = wf_result.splits
    if not splits:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No splits", transform=ax.transAxes, ha="center")
        return fig

    labels = [f"S{s.split_id}\n{s.test_start.strftime('%b%y')}" for s in splits]
    is_vals = [s.is_metrics.get(metric, 0) for s in splits]
    oos_vals = [s.oos_metrics.get(metric, 0) for s in splits]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, is_vals, width, label="In-sample", color="#2196F3", alpha=0.8)
    ax.bar(x + width / 2, oos_vals, width, label="Out-of-sample", color="#FF9800", alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"Walk-Forward: {metric.replace('_', ' ').title()} — IS vs OOS")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_cost_breakdown(cost_model, price: float = 1000.0, qty: int = 100) -> plt.Figure:
    """Pie chart of round-trip cost components at given price/qty."""
    buy = cost_model.compute(price, qty, "buy")
    sell = cost_model.compute(price, qty, "sell")

    components = {}
    for k in ("brokerage", "stt", "exchange", "sebi", "stamp", "gst", "slippage"):
        val = buy[k] + sell[k]
        if val > 0:
            components[k.upper()] = val

    fig, ax = plt.subplots(figsize=(7, 7))
    wedges, texts, autotexts = ax.pie(
        components.values(),
        labels=components.keys(),
        autopct="%1.1f%%",
        startangle=90,
        colors=plt.cm.Set3.colors[:len(components)],
    )
    rt = sum(components.values())
    ax.set_title(
        f"Round-trip Cost Breakdown\n"
        f"{qty} shares @ ₹{price:.0f}  |  Total: ₹{rt:.2f}"
        f" ({rt/(price*qty)*100:.3f}%)",
        fontsize=11,
    )
    fig.tight_layout()
    return fig


_MONTH_ABBR = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}
