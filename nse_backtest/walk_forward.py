"""
Walk-forward validation for intraday strategies.

Two modes
---------
anchored    – training window grows forward; test window slides
rolling     – fixed-size training window slides forward

For each split, optionally optimises parameters on the in-sample window
then evaluates on the out-of-sample window (the "true" performance estimate).

Outputs
-------
walk_forward_backtest()  – returns WalkForwardResult with per-split and
                           aggregate stats, plus IS/OOS comparison.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .backtest import run_backtest, run_parameter_grid
from .costs import IndianCostModel
from .metrics import compare_metrics, print_metrics_report

logger = logging.getLogger(__name__)


@dataclass
class WalkForwardSplit:
    split_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    best_params: dict
    is_metrics: dict   # in-sample
    oos_metrics: dict  # out-of-sample


@dataclass
class WalkForwardResult:
    splits: list[WalkForwardSplit] = field(default_factory=list)
    aggregate_oos: dict = field(default_factory=dict)
    degradation: dict = field(default_factory=dict)

    def summary_df(self) -> pd.DataFrame:
        """DataFrame of per-split OOS metrics + best params."""
        rows = []
        for s in self.splits:
            row = {
                "split": s.split_id,
                "test_start": s.test_start.date(),
                "test_end": s.test_end.date(),
                **{f"param_{k}": v for k, v in s.best_params.items()},
                **{k: v for k, v in s.oos_metrics.items() if not isinstance(v, pd.Series)},
            }
            rows.append(row)
        return pd.DataFrame(rows)

    def print_report(self) -> None:
        df = self.summary_df()
        print("\n" + "=" * 65)
        print("  Walk-Forward Validation Summary")
        print("=" * 65)
        print(df.to_string(index=False))

        print("\n--- OOS Aggregate ---")
        for k, v in self.aggregate_oos.items():
            if isinstance(v, (int, float)):
                print(f"  {k:<20} {v}")

        print("\n--- IS→OOS Degradation ---")
        for k, v in self.degradation.items():
            print(f"  {k:<20} {v:.2%}" if isinstance(v, float) else f"  {k:<20} {v}")


def walk_forward_backtest(
    ohlcv: pd.DataFrame,
    signal_fn: Callable[..., pd.Series],
    n_splits: int = 5,
    train_frac: float = 0.70,
    mode: str = "rolling",
    param_grid: dict[str, list] | None = None,
    fixed_params: dict | None = None,
    initial_capital: float = 100_000.0,
    cost_model: IndianCostModel | None = None,
    position_size_pct: float = 0.95,
    allow_short: bool = True,
    optimise_by: str = "expectancy",
) -> WalkForwardResult:
    """
    Walk-forward validation.

    Parameters
    ----------
    ohlcv : pd.DataFrame
        Full history OHLCV.
    signal_fn : callable
        Strategy signal function.
    n_splits : int
        Number of train/test windows (default 5).
    train_frac : float
        Fraction of each window used for training (default 0.70).
    mode : str
        "rolling" (fixed-size windows) or "anchored" (expanding train set).
    param_grid : dict, optional
        Parameter grid for in-sample optimisation.
        e.g. {"fast": [5,9,13], "slow": [21,34]}.
        If None, *fixed_params* are used as-is.
    fixed_params : dict, optional
        Fixed strategy parameters (used when no param_grid).
    initial_capital, cost_model, position_size_pct, allow_short
        Forwarded to run_backtest().
    optimise_by : str
        Metric to maximise during in-sample parameter search.

    Returns
    -------
    WalkForwardResult
    """
    if cost_model is None:
        cost_model = IndianCostModel()
    if fixed_params is None:
        fixed_params = {}

    splits = _make_splits(ohlcv, n_splits, train_frac, mode)
    result = WalkForwardResult()

    for i, (train_df, test_df) in enumerate(splits):
        logger.info(
            "Split %d/%d  IS: %s→%s  OOS: %s→%s",
            i + 1, n_splits,
            train_df.index[0].date(), train_df.index[-1].date(),
            test_df.index[0].date(), test_df.index[-1].date(),
        )

        # In-sample: optimise or use fixed params
        if param_grid:
            grid_df = run_parameter_grid(
                train_df, signal_fn,
                param_grid=param_grid,
                initial_capital=initial_capital,
                cost_model=cost_model,
                position_size_pct=position_size_pct,
                allow_short=allow_short,
                sort_by=optimise_by,
            )
            if grid_df.empty:
                logger.warning("Split %d: all param combos failed in-sample", i + 1)
                continue
            best_row = grid_df.iloc[0]
            param_keys = list(param_grid.keys())
            best_params = {k: best_row[k] for k in param_keys}
            is_metrics = {
                k: best_row[k] for k in best_row.index
                if k not in param_keys and not isinstance(best_row[k], pd.Series)
            }
        else:
            best_params = fixed_params.copy()
            is_result = run_backtest(
                train_df, signal_fn,
                initial_capital=initial_capital,
                cost_model=cost_model,
                position_size_pct=position_size_pct,
                allow_short=allow_short,
                **best_params,
            )
            is_metrics = {
                k: v for k, v in is_result["metrics"].items()
                if not isinstance(v, pd.Series)
            }

        # Out-of-sample evaluation
        oos_result = run_backtest(
            test_df, signal_fn,
            initial_capital=initial_capital,
            cost_model=cost_model,
            position_size_pct=position_size_pct,
            allow_short=allow_short,
            **best_params,
        )
        oos_metrics = {
            k: v for k, v in oos_result["metrics"].items()
            if not isinstance(v, pd.Series)
        }

        result.splits.append(WalkForwardSplit(
            split_id=i + 1,
            train_start=train_df.index[0],
            train_end=train_df.index[-1],
            test_start=test_df.index[0],
            test_end=test_df.index[-1],
            best_params=best_params,
            is_metrics=is_metrics,
            oos_metrics=oos_metrics,
        ))

    # Aggregate OOS performance
    result.aggregate_oos = _aggregate_oos(result.splits)
    result.degradation = _compute_degradation(result.splits)
    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_splits(
    ohlcv: pd.DataFrame,
    n_splits: int,
    train_frac: float,
    mode: str,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Return list of (train_df, test_df) pairs."""
    n = len(ohlcv)
    window = n // n_splits
    splits = []

    for i in range(n_splits):
        if mode == "anchored":
            # Training always starts from the beginning
            train_end_idx = int((i + 1) * window * train_frac)
            test_start_idx = train_end_idx
            test_end_idx = (i + 1) * window
        else:
            # Rolling: fixed-size windows
            start_idx = i * window
            train_end_idx = start_idx + int(window * train_frac)
            test_start_idx = train_end_idx
            test_end_idx = start_idx + window

        if mode == "anchored":
            train_df = ohlcv.iloc[:train_end_idx]
        else:
            train_df = ohlcv.iloc[i * window:train_end_idx]

        test_df = ohlcv.iloc[test_start_idx:test_end_idx]

        if len(train_df) < 50 or len(test_df) < 10:
            logger.warning("Split %d skipped — insufficient data", i + 1)
            continue

        splits.append((train_df, test_df))

    return splits


def _aggregate_oos(splits: list[WalkForwardSplit]) -> dict:
    if not splits:
        return {}
    keys = [k for k in splits[0].oos_metrics if isinstance(splits[0].oos_metrics[k], (int, float))]
    agg = {}
    for k in keys:
        vals = [s.oos_metrics[k] for s in splits if not np.isnan(s.oos_metrics.get(k, np.nan))]
        if vals:
            agg[f"oos_mean_{k}"] = round(float(np.mean(vals)), 4)
            agg[f"oos_std_{k}"] = round(float(np.std(vals)), 4)
    return agg


def _compute_degradation(splits: list[WalkForwardSplit]) -> dict:
    """IS→OOS performance ratio for key metrics."""
    if not splits:
        return {}
    degradation = {}
    for metric in ("expectancy", "profit_factor", "win_rate", "sharpe_ratio"):
        is_vals = [s.is_metrics.get(metric) for s in splits]
        oos_vals = [s.oos_metrics.get(metric) for s in splits]
        is_vals = [v for v in is_vals if v is not None and not np.isnan(v)]
        oos_vals = [v for v in oos_vals if v is not None and not np.isnan(v)]
        if is_vals and oos_vals:
            is_avg = np.mean(is_vals)
            oos_avg = np.mean(oos_vals)
            degradation[f"{metric}_is"] = round(float(is_avg), 4)
            degradation[f"{metric}_oos"] = round(float(oos_avg), 4)
            if is_avg != 0:
                degradation[f"{metric}_ratio"] = round(float(oos_avg / is_avg), 4)
    return degradation
