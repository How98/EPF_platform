"""Walk-forward orchestrator: model + feature artifact + WalkForwardConfig ->
EvaluationResult (per-timestamp forecasts, global metrics, per-block breakdown).
Splits decide when to fit; benchmarks give the rMAE denominator; metrics score."""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol
import numpy as np
import pandas as pd
from .benchmarks import naive_last_week
from .metrics import all_metrics, crps_series
from .splits import WalkForwardConfig, iterate_walk_forward

LOG = logging.getLogger(__name__)

# Predictive-quantile columns: 'y_q' + the level in per-mille, zero-padded
# (0.01 -> y_q010, 0.5 -> y_q500, 0.99 -> y_q990).
QUANTILE_PREFIX = "y_q"


def quantile_column(level: float) -> str:
    return f"{QUANTILE_PREFIX}{round(level * 1000):03d}"


def quantile_levels(df: pd.DataFrame) -> np.ndarray:
    """Sorted quantile levels carried by a forecasts frame ([] if it has none)."""
    levels = [
        int(c[len(QUANTILE_PREFIX):]) / 1000.0
        for c in df.columns
        if c.startswith(QUANTILE_PREFIX) and c[len(QUANTILE_PREFIX):].isdigit()
    ]
    return np.array(sorted(levels), dtype=np.float64)


def forecast_columns(model: Any) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Every extra column of the model's last `predict` (see ModelProtocol), in the
    forecasts.parquet order, and the quantile levels ([] for a point model)."""
    cols = {f"y_pred_seed_{seed}": p
            for seed, p in (getattr(model, "_last_member_preds", None) or {}).items()}
    quantiles = getattr(model, "_last_quantiles", None) or {}
    levels = np.array(sorted(float(k) for k in quantiles), dtype=np.float64)
    cols |= {quantile_column(level): quantiles[level] for level in levels}
    for attr, col in (("_last_mean_pred", "y_pred_mean"), ("_last_base_pred", "y_pred_base")):
        if (values := getattr(model, attr, None)) is not None:
            cols[col] = values
    return cols | (getattr(model, "_last_extra_cols", None) or {}), levels


def _quantile_matrix(df: pd.DataFrame, levels: np.ndarray) -> np.ndarray | None:
    """(n_obs, n_levels) matrix of quantile columns, or None if absent."""
    if len(levels) == 0:
        return None
    cols = [quantile_column(l) for l in levels]
    if not all(c in df.columns for c in cols):
        return None
    return df[cols].to_numpy(dtype=np.float64)


class ModelProtocol(Protocol):
    """The runner only ever calls `fit` and `predict`; seeding, tuning and input
    reshaping all live inside the model. After `predict`, a model may expose extra
    outputs for the rows it just predicted — all optional, read only by
    `forecast_columns`:

      _last_member_preds  {seed: array}   -> y_pred_seed_<seed>  (ensembles)
      _last_quantiles     {level: array}  -> y_q<per-mille>      (distributional models;
                          the attribute's presence marks one: orchestrate refuses residual-AR)
      _last_mean_pred     array           -> y_pred_mean
      _last_base_pred     array           -> y_pred_base  (residual-AR's uncorrected base)
      _last_extra_cols    {column: array} -> as named     (two_stage's regime diagnostics)
    """
    def fit(self, X: pd.DataFrame, y: pd.Series) -> Any: ...
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class EvaluationResult:
    """One model's full walk-forward run."""
    forecasts: pd.DataFrame
    metrics: dict[str, float]
    per_block_metrics: pd.DataFrame
    model_name: str = "unknown"
    # Written into metadata.yaml: the rMAE benchmark and the artifact's attrs
    # (the imbalance artifact carries its lead time h there).
    info: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        m = self.metrics
        return (
            f"EvaluationResult(model={self.model_name!r}, "
            f"n_obs={len(self.forecasts)}, "
            f"MAE={m.get('mae', float('nan')):.3f}, "
            f"RMSE={m.get('rmse', float('nan')):.3f}, "
            f"rMAE={m.get('rmae', float('nan')):.3f})"
        )

def run_evaluation(
    df: pd.DataFrame,
    model: ModelProtocol,
    cfg: WalkForwardConfig,
    target_col: str = "price_eur_mwh",
    metadata_cols: tuple[str, ...] = ("weather_source",),
    random_seed: int | None = 42,
    benchmark: ModelProtocol | None = None,
) -> EvaluationResult:
    """Drive a full walk-forward evaluation for `model`. `benchmark` supplies
    `y_naive` (the rMAE denominator) through the same fit/predict per block;
    None keeps the 168 h seasonal naive of the day-ahead target."""
    _validate_inputs(df, cfg, target_col, metadata_cols)
    feature_cols = [
        c for c in df.columns
        if c != target_col and c not in metadata_cols
    ]
    LOG.debug(
        "run_evaluation: %d features, target=%s, metadata excluded=%s",
        len(feature_cols), target_col, list(metadata_cols),
    )

    # Planned block count (mirrors iterate_walk_forward's grid) for k/N progress
    n_blocks_planned = len(pd.date_range(
        cfg.test_start, cfg.test_end,
        freq=pd.Timedelta(hours=cfg.recalibration_step_hours)))

    # Naive predictions: computed ONCE over the full target horizon.
    target_full = df[target_col]

    # Accumulators — single-pass, then concat at the end (perf guidance
    # in pandas docs: avoid iterative DataFrame appends).
    block_records: list[pd.DataFrame] = []
    per_block_rows: list[dict[str, Any]] = []

    n_blocks_total = 0
    n_blocks_evaluated = 0
    for block_id, (train_idx, test_idx) in enumerate(iterate_walk_forward(df, cfg)):
        n_blocks_total += 1

        if random_seed is not None:
            np.random.seed(random_seed)

        # Slice the artifact for this block.
        X_train = df.loc[train_idx, feature_cols]
        y_train = df.loc[train_idx, target_col]
        X_test  = df.loc[test_idx, feature_cols]
        y_test  = df.loc[test_idx, target_col]

        # Drop rows with NaN target from training — Lago et al. (2021)
        train_target_finite = y_train.notna()
        if not train_target_finite.all():
            n_dropped = (~train_target_finite).sum()
            LOG.debug(
                "Block %d: dropping %d training rows with NaN target.",
                block_id, n_dropped,
            )
            X_train = X_train.loc[train_target_finite]
            y_train = y_train.loc[train_target_finite]

        # Fit + predict — done even if the test target is entirely NaN,
        # because the forecasts table is also used for diagnostic plots
        test_target_finite = y_test.notna()
        if not test_target_finite.any():
            LOG.warning(
                "Block %d: test target entirely NaN over [%s, %s]; "
                "predictions recorded, per-block metrics skipped.",
                block_id, test_idx.min(), test_idx.max(),
            )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Naive predictions for this block - slice the global computation
        if benchmark is None:
            y_naive_block = naive_last_week(target_full, test_idx).to_numpy()
        else:
            benchmark.fit(X_train, y_train)
            y_naive_block = np.asarray(benchmark.predict(X_test), dtype=np.float64)

        # Assemble block record - keep all test rows
        block_df = pd.DataFrame({
            "y_true":     y_test.to_numpy(),
            "y_pred":     y_pred,
            "y_naive":    y_naive_block,
            "block_id":   block_id,
            "train_size": len(y_train),
        }, index=test_idx)

        # One concat: a 99-percentile grid inserted column-by-column fragments the frame.
        extra_cols, block_levels = forecast_columns(model)
        if extra_cols:
            block_df = pd.concat(
                [block_df, pd.DataFrame(extra_cols, index=block_df.index)], axis=1)
        block_records.append(block_df)

        # Per-block metrics - only computed if there is something to score
        if test_target_finite.any():
            block_q = _quantile_matrix(block_df, block_levels)
            block_m = all_metrics(
                y_test.to_numpy(),
                np.asarray(y_pred, dtype=np.float64),
                y_naive=y_naive_block,
                q_preds=block_q,
                q_levels=block_levels if block_q is not None else None,
            )
            per_block_rows.append({
                "block_id":    block_id,
                "block_start": test_idx.min(),
                "block_end":   test_idx.max(),
                "n_obs":       int(test_target_finite.sum()),
                **block_m,
            })

        n_blocks_evaluated += 1
        LOG.info("Block %d/%d done (test %s)",
                 block_id + 1, n_blocks_planned, test_idx.min().date())

    if n_blocks_evaluated == 0:
        raise RuntimeError(
            f"Walk-forward yielded {n_blocks_total} blocks but none "
            f"produced predictions; nothing to evaluate."
        )
    if not per_block_rows:
        raise RuntimeError(
            f"Walk-forward processed {n_blocks_evaluated} blocks but "
            f"none had any non-NaN target rows to score against."
        )

    # Single concat for the long-format forecasts table.
    forecasts = pd.concat(block_records, axis=0, copy=False)
    forecasts.index.name = "timestamp_utc"

    # Drop NaN-target rows for the GLOBAL metrics computation only;
    valid = forecasts["y_true"].notna()
    levels = quantile_levels(forecasts)
    q_global = _quantile_matrix(forecasts.loc[valid], levels)
    global_metrics = all_metrics(
        forecasts.loc[valid, "y_true"].to_numpy(),
        forecasts.loc[valid, "y_pred"].to_numpy(),
        y_naive=forecasts.loc[valid, "y_naive"].to_numpy(),
        q_preds=q_global,
        q_levels=levels if q_global is not None else None,
    )

    # Per-observation CRPS, so a CRPS-based Diebold-Mariano (the paper's model
    # comparison) is a one-liner off forecasts.parquet later on.
    if q_global is not None:
        crps_col = pd.Series(np.nan, index=forecasts.index, dtype=np.float64)
        crps_col.loc[valid] = crps_series(
            forecasts.loc[valid, "y_true"].to_numpy(), q_global, levels)
        forecasts["crps"] = crps_col

    per_block_df = pd.DataFrame(per_block_rows).set_index("block_id", drop=False)

    LOG.info(
        "run_evaluation complete: %d/%d blocks evaluated, "
        "%d forecasts, MAE=%.3f, rMAE=%.3f",
        n_blocks_evaluated, n_blocks_total,
        int(valid.sum()),
        global_metrics["mae"], global_metrics["rmae"],
    )

    return EvaluationResult(
        forecasts=forecasts,
        metrics=global_metrics,
        per_block_metrics=per_block_df,
        model_name=getattr(model, "name", "unknown"),
        info={"benchmark": getattr(benchmark, "name", "naive_last_week"), **df.attrs},
    )


def _validate_inputs(
    df: pd.DataFrame,
    cfg: WalkForwardConfig,
    target_col: str,
    metadata_cols: tuple[str, ...],
) -> None:
    """Fail fast on malformed inputs."""
    if target_col not in df.columns:
        raise ValueError(
            f"target_col {target_col!r} not in df.columns."
        )
    missing_meta = [c for c in metadata_cols if c not in df.columns]
    if missing_meta:
        # Soft warning - metadata cols may legitimately be absent 
        LOG.warning(
            "metadata_cols not found in df: %s. Continuing without them.",
            missing_meta,
        )

    # Defensive feature-count check
    n_features = len([
        c for c in df.columns
        if c != target_col and c not in metadata_cols
    ])
    if n_features == 0:
        raise ValueError(
            "No feature columns left after excluding target and metadata. "
            "Did you accidentally pass a 1-column DataFrame?"
        )
