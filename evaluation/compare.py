"""
evaluation.compare
==================

Cross-run analysis utilities for Phase 5 of the DK1 day-ahead price
forecasting project. The module loads multiple `EvaluationResult`
objects produced by Phase 4 walk-forward runs and produces:

    - pairwise Diebold-Mariano p-value matrices (one per loss type),
    - per-segment metric tables (hour-of-day, day-of-week, season,
      peak/off-peak, calm/spike), in long format ready for plotting.

The module is pure: it accepts in-memory `EvaluationResult`s and
returns DataFrames. Path-to-result resolution lives in the calling
script (`scripts/run_phase5_analysis.py`).

"""

from __future__ import annotations

import logging
from typing import Iterable, Literal, Mapping
import numpy as np
import pandas as pd
from pathlib import Path
from .metrics import all_metrics
from .reports import EvaluationResult
from .statistics import diebold_mariano

LOG = logging.getLogger(__name__)

LossType = Literal["squared", "absolute"]


# region: constants
DEFAULT_MODEL_ORDER: tuple[str, ...] = (
    "Naive",
    "LEAR",
    "LightGBM",
    "DNN",
    "DNN-ens",
    "DNN-multi"
)

# Peak window for DK1 (CET local). 17:00-21:00 
PEAK_HOURS_LOCAL: tuple[int, ...] = (17, 18, 19, 20, 21)
DK1_TIMEZONE = "Europe/Copenhagen"
# endregion

# region: result loading helpers
def build_naive_result_from_peer(
    peer: EvaluationResult,
    naive_name: str = "Naive",
) -> EvaluationResult:
    """
    Synthesise an `EvaluationResult` for the naive benchmark from the
    `y_naive` column embedded in any other model's forecasts.

    Phase 4 stores the same-hour-last-week naive forecasts as a
    sidecar column on every model's `forecasts.parquet`.
    Re-deriving the naive run from there guarantees timestamp
    alignment with the other four runs without re-loading the
    standalone `results/naive_last_week_phase3_smoke/` directory.
    """
    src = peer.forecasts
    forecasts = pd.DataFrame(
        {
            "y_true":     src["y_true"].to_numpy(),
            "y_pred":     src["y_naive"].to_numpy(),
            "y_naive":    src["y_naive"].to_numpy(),
            "block_id":   src["block_id"].to_numpy(),
            "train_size": src["train_size"].to_numpy(),
        },
        index=src.index.copy(),
    )

    metrics = all_metrics(
        y_true=forecasts["y_true"].to_numpy(),
        y_pred=forecasts["y_pred"].to_numpy(),
        y_naive=forecasts["y_naive"].to_numpy(),
    )

    # Per-block recomputation mirrors `runner.run_evaluation`'s aggregation
    per_block_rows: list[dict] = []
    for block_id, block_df in forecasts.groupby("block_id", sort=True):
        m = all_metrics(
            y_true=block_df["y_true"].to_numpy(),
            y_pred=block_df["y_pred"].to_numpy(),
            y_naive=block_df["y_naive"].to_numpy(),
        )
        per_block_rows.append(
            {
                "block_id":    int(block_id),
                "block_start": block_df.index.min(),
                "block_end":   block_df.index.max(),
                "n_obs":       int(len(block_df)),
                **m,
            }
        )
    per_block_metrics = (
        pd.DataFrame(per_block_rows).set_index("block_id", drop=False)
    )

    return EvaluationResult(
        forecasts=forecasts,
        metrics=metrics,
        per_block_metrics=per_block_metrics,
        model_name=naive_name,
    )

def assert_aligned(results: Mapping[str, EvaluationResult]) -> None:
    """
    Assert all results share the same forecast index and `y_true`.
    """
    items = list(results.items())
    if len(items) < 2:
        return
    ref_name, ref = items[0]
    ref_idx = ref.forecasts.index
    ref_y = ref.forecasts["y_true"].to_numpy()
    for name, res in items[1:]:
        if not res.forecasts.index.equals(ref_idx):
            raise ValueError(
                f"Forecast index mismatch: '{name}' differs from "
                f"reference '{ref_name}' "
                f"({len(res.forecasts)} vs {len(ref)} rows)."
            )
        if not np.array_equal(
            res.forecasts["y_true"].to_numpy(), ref_y, equal_nan=True
        ):
            raise ValueError(
                f"`y_true` mismatch between '{name}' and reference "
                f"'{ref_name}'. Phase 4 should produce identical "
                f"targets across runs."
            )
# endregion

# region: pairwise DM-test matrix
def pairwise_dm_matrix(
    results: Mapping[str, EvaluationResult],
    loss: LossType = "squared",
    model_order: Iterable[str] | None = None,
    h: int = 1,
) -> pd.DataFrame:
    """
    Build an asymmetric NxN matrix of one-sided DM-test p-values.
    """
    if model_order is None:
        order = [m for m in DEFAULT_MODEL_ORDER if m in results]
        # Append any unknown model names at the end in insertion order.
        order += [m for m in results if m not in order]
    else:
        order = list(model_order)
        missing = set(order) - set(results)
        if missing:
            raise KeyError(
                f"`model_order` contains models absent from "
                f"`results`: {sorted(missing)}"
            )

    assert_aligned({k: results[k] for k in order})

    # Pre-compute errors once per model to avoid recomputing inside the loop
    errors: dict[str, np.ndarray] = {
        name: (
            results[name].forecasts["y_true"].to_numpy()
            - results[name].forecasts["y_pred"].to_numpy()
        )
        for name in order
    }

    n = len(order)
    matrix = np.full((n, n), np.nan, dtype=float)
    for i, row_model in enumerate(order):
        for j, col_model in enumerate(order):
            if i == j:
                continue
            _, p = diebold_mariano(
                errors_a=errors[row_model],
                errors_b=errors[col_model],
                loss=loss,
                alternative="greater",  # H1: col beats row
                h=h,
            )
            matrix[i, j] = p

    return pd.DataFrame(matrix, index=order, columns=order)
# endregion

# region: per-segment metrics
def compute_global_spike_blocks(
    forecasts: pd.DataFrame,
    quantile: float = 0.75,
) -> set[int]:
    """
    Identify spike blocks from per-block price volatility, defined as
    the standard deviation of hour-to-hour price first differences
    within the block. Returns the set of `block_id`s in the top
    `quantile` of volatility.
    """
    # First differences of y_true within each block.
    block_vol = (
        forecasts.assign(price_diff=forecasts["y_true"].diff())
        .groupby("block_id")["price_diff"]
        .std()
    )
    threshold = block_vol.quantile(quantile)
    return set(block_vol[block_vol >= threshold].index)

def _attach_segment_columns(
    forecasts: pd.DataFrame,
    *,
    spike_block_quantile: float = 0.75,
    per_block_mae: pd.Series | None = None,
    spike_blocks: set[int] | None = None,
) -> pd.DataFrame:
    """
    Return a copy of `forecasts` with segment-membership columns
    attached. Computed once per model and reused across all segment
    aggregations.
    """
    out = forecasts.copy()

    local_idx = out.index.tz_convert(DK1_TIMEZONE)
    out["hour_of_day"] = local_idx.hour.astype("int8")
    out["day_of_week"] = local_idx.dayofweek.astype("int8")
    out["is_weekend"]  = out["day_of_week"] >= 5
    out["quarter"]     = "Q" + local_idx.quarter.astype(str)
    out["peak_window"] = np.where(
        np.isin(local_idx.hour, PEAK_HOURS_LOCAL),
        "peak",
        "off_peak",
    )

    if spike_blocks is not None:
        out["week_regime"] = np.where(
            out["block_id"].isin(spike_blocks), "spike", "calm"
        )
    elif per_block_mae is not None:
        threshold = per_block_mae.quantile(spike_block_quantile)
        per_model_spikes = set(
            per_block_mae[per_block_mae >= threshold].index
        )
        out["week_regime"] = np.where(
            out["block_id"].isin(per_model_spikes), "spike", "calm"
        )
    else:
        out["week_regime"] = "unknown"

    return out

def per_segment_metrics(
    results: Mapping[str, EvaluationResult],
    segment_columns: Iterable[str] = (
        "hour_of_day",
        "day_of_week",
        "quarter",
        "peak_window",
        "week_regime",
    ),
    *,
    spike_blocks: set[int] | None = None,
    spike_block_quantile: float = 0.75,
) -> pd.DataFrame:
    """
    Aggregate per-row errors into segment x model metric tables.

    For each (segment_type, segment_value, model) triple, computes
    MAE, RMSE, sMAPE, and rMAE using the same definitions as
    `evaluation.metrics.all_metrics`. Output is long-format and
    pivot-friendly for plotting.
    """
    assert_aligned(results)
    rows: list[dict] = []
    for model_name, res in results.items():
        per_block_mae = (
            res.per_block_metrics["mae"]
            if (
                spike_blocks is None
                and "mae" in res.per_block_metrics.columns
            )
            else None
        )
        annotated = _attach_segment_columns(
            res.forecasts,
            spike_block_quantile=spike_block_quantile,
            per_block_mae=per_block_mae,
            spike_blocks=spike_blocks,
        )

        for segment_type in segment_columns:
            if segment_type not in annotated.columns:
                LOG.warning(
                    "Segment '%s' not produced by "
                    "_attach_segment_columns; skipping.",
                    segment_type,
                )
                continue
            for segment_value, group in annotated.groupby(
                segment_type, sort=True, observed=True,
            ):
                m = all_metrics(
                    y_true=group["y_true"].to_numpy(),
                    y_pred=group["y_pred"].to_numpy(),
                    y_naive=group["y_naive"].to_numpy(),
                )
                for metric_name, metric_value in m.items():
                    rows.append(
                        {
                            "segment_type":  segment_type,
                            "segment_value": segment_value,
                            "model":         model_name,
                            "metric":        metric_name,
                            "value":         float(metric_value),
                            "n_obs":         int(len(group)),
                        }
                    )

    return pd.DataFrame(rows)
# endregion

# region: residual diagnostics
def residual_diagnostics(
    results: Mapping[str, EvaluationResult],
    segment_columns: Iterable[str] = (
        "hour_of_day",
        "day_of_week",
        "quarter",
        "peak_window",
        "week_regime",
    ),
    *,
    spike_blocks: set[int] | None = None,
    spike_block_quantile: float = 0.75,
    price_bin_quantiles: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> pd.DataFrame:
    """
    Per-segment residual statistics for bias and heteroscedasticity
    inspection.

    Residual is defined as `y_true - y_pred` (the same sign
    convention as `evaluation.statistics.diebold_mariano`). A
    positive mean residual means the model systematically
    *under-forecasts*; negative means systematic *over-forecast*.
    """
    assert_aligned(results)

    # Global price-quantile edges — y_true is shared
    peer_name = next(iter(results))
    peer_y_true = results[peer_name].forecasts["y_true"].to_numpy()
    price_edges = np.quantile(
        peer_y_true,
        price_bin_quantiles,
        method="linear",
    )
    # Bin labels like 'Q1[low]'..'Q4[high]' for readable plot axes.
    n_bins = len(price_bin_quantiles) - 1
    price_labels = [f"P{i+1}" for i in range(n_bins)]

    rows: list[dict] = []
    for model_name, res in results.items():
        per_block_mae = (
            res.per_block_metrics["mae"]
            if (
                spike_blocks is None
                and "mae" in res.per_block_metrics.columns
            )
            else None
        )
        annotated = _attach_segment_columns(
            res.forecasts,
            spike_block_quantile=spike_block_quantile,
            per_block_mae=per_block_mae,
            spike_blocks=spike_blocks,
        )
        # Add the price-quantile segment column. `pd.cut` with
        # include_lowest=True is needed so the global minimum
        # doesn't fall outside the leftmost bin.
        annotated["price_quantile"] = pd.cut(
            annotated["y_true"],
            bins=price_edges,
            labels=price_labels,
            include_lowest=True,
        )
        annotated["residual"] = (
            annotated["y_true"] - annotated["y_pred"]
        )

        all_segments = tuple(segment_columns) + ("price_quantile",)
        for segment_type in all_segments:
            if segment_type not in annotated.columns:
                LOG.warning(
                    "Segment '%s' missing; skipping.", segment_type,
                )
                continue
            for segment_value, group in annotated.groupby(
                segment_type, sort=True, observed=True,
            ):
                r = group["residual"].to_numpy()
                # Drop any non-finite residuals defensively.
                r = r[np.isfinite(r)]
                if r.size == 0:
                    continue
                mean = float(r.mean())
                std = float(r.std(ddof=1)) if r.size > 1 else float("nan")
                # Bias t-statistic with HAC=lag-0 
                t_stat = (
                    mean / (std / np.sqrt(r.size))
                    if std and std > 0 else float("nan")
                )
                rows.append(
                    {
                        "model":         model_name,
                        "segment_type":  segment_type,
                        "segment_value": segment_value,
                        "n_obs":         int(r.size),
                        "res_mean":      mean,
                        "res_std":       std,
                        "res_p10":       float(np.percentile(r, 10)),
                        "res_p50":       float(np.percentile(r, 50)),
                        "res_p90":       float(np.percentile(r, 90)),
                        "bias_t_stat":   float(t_stat),
                    }
                )

    return pd.DataFrame(rows)

def residual_autocorrelation(
    results: Mapping[str, EvaluationResult],
    lags: Iterable[int] = (1, 24, 168),
) -> pd.DataFrame:
    """
    Ljung-Box test on residuals at the given lags, per model.

    The Ljung-Box test (Ljung & Box 1978) is the standard portmanteau
    test for residual autocorrelation. Under H0, residuals up to lag
    `k` are jointly uncorrelated; rejection means the model left
    structured temporal information on the table at that horizon.

    Implementation uses `statsmodels.stats.diagnostic.acorr_ljungbox`
    rather than a hand-rolled version - same algorithm, same result,
    one less function to maintain.
    """
    # Local import keeps statsmodels optional for the rest of the module
    from statsmodels.stats.diagnostic import acorr_ljungbox

    assert_aligned(results)
    lags_list = sorted(set(int(l) for l in lags))

    rows: list[dict] = []
    for model_name, res in results.items():
        residual = (
            res.forecasts["y_true"] - res.forecasts["y_pred"]
        )
        # Reindex onto a continuous hourly grid so lag positions are
        # wall-clock hours rather than row indices. Gaps appear as
        # NaN, which `acorr_ljungbox` tolerates after dropna.
        full_grid = pd.date_range(
            start=residual.index.min(),
            end=residual.index.max(),
            freq="h",
            tz=residual.index.tz,
        )
        gridded = residual.reindex(full_grid)
        # `acorr_ljungbox` does not handle NaN; drop and warn 
        gap_frac = float(gridded.isna().mean())
        if gap_frac > 0.05:
            LOG.warning(
                "%s: %.1f%% of the hourly grid is gap-filled; "
                "Ljung-Box assumes a regularly-spaced series and "
                "may be optimistic.",
                model_name, gap_frac * 100.0,
            )
        clean = gridded.dropna()

        lb = acorr_ljungbox(
            clean,
            lags=lags_list,
            return_df=True,
        )
        # `lb` is indexed by lag. Convert to long format.
        for lag in lags_list:
            rows.append(
                {
                    "model":     model_name,
                    "lag":       lag,
                    "lb_stat":   float(lb.loc[lag, "lb_stat"]),
                    "lb_pvalue": float(lb.loc[lag, "lb_pvalue"]),
                }
            )

    return pd.DataFrame(rows)
# endregion

# region: convenience entry point
def load_all_runs(
    run_dirs: Mapping[str, "Path | None"],
    naive_key: str = "Naive",
) -> dict[str, EvaluationResult]:
    """
    Load every run in `run_dirs`, synthesising the naive entry from a
    peer's `y_naive` column when its directory is `None`.
    """
    from .reports import load_evaluation_result

    out: dict[str, EvaluationResult] = {}
    deferred_naive_key: str | None = None
    for name, run_dir in run_dirs.items():
        if run_dir is None:
            if name != naive_key:
                raise ValueError(
                    f"Only the naive entry ('{naive_key}') may have a "
                    f"None directory; got None for '{name}'."
                )
            deferred_naive_key = name
            continue
        out[name] = load_evaluation_result(run_dir)

    if deferred_naive_key is not None:
        if not out:
            raise ValueError(
                "Cannot derive naive forecasts: no peer model loaded."
            )
        peer_name = next(iter(out))
        out[deferred_naive_key] = build_naive_result_from_peer(
            out[peer_name], naive_name=deferred_naive_key,
        )
        # Re-order so the naive sits at the position it was declared
        out = {k: out[k] for k in run_dirs.keys() if k in out}

    return out
# endregion