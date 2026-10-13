"""
Disk persistence for `EvaluationResult` objects. Writes three artifacts
plus a metadata file to a per-run output directory:

    results/{model_name}_{run_id}/
        forecasts.parquet         long-format per-timestamp forecasts
        per_block_metrics.csv     per-recalibration-block metrics
        metrics.yaml              global MAE / RMSE / sMAPE / rMAE
        metadata.yaml             config snapshot for reproducibility

"""

from __future__ import annotations
import logging
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import yaml

from .runner import EvaluationResult
from .splits import WalkForwardConfig

LOG = logging.getLogger(__name__)

FORECASTS_FILE   = "forecasts.parquet"
PER_BLOCK_FILE   = "per_block_metrics.csv"
METRICS_FILE     = "metrics.yaml"
METADATA_FILE    = "metadata.yaml"
LJUNG_BOX_FILE   = "ljung_box.csv"

def write_evaluation_result(
    result: EvaluationResult,
    cfg: WalkForwardConfig,
    output_root: Path | str = "results",
    run_id: str | None = None,
    model: Any | None = None,
) -> Path:
    """Persist an EvaluationResult under results/{model}_{run_id}/."""
    if run_id is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    out_dir = Path(output_root) / f"{result.model_name}_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    LOG.info("Writing run artifacts to %s", out_dir)

    # 1. Forecasts — parquet preserves dtypes (timestamps, ints, floats)
    forecasts_path = out_dir / FORECASTS_FILE
    result.forecasts.to_parquet(forecasts_path, engine="pyarrow")

    # 2. Per-block metrics — CSV is fine here; the dtypes are simple
    per_block_path = out_dir / PER_BLOCK_FILE
    result.per_block_metrics.to_csv(per_block_path, index=False)

    # 2b. Ljung-Box diagnostics on test residuals. 'before' = uncorrected
    # base prediction (only present for residual-corrected runs), 'after'
    # = the served prediction.
    lb = _ljung_box_table(result.forecasts)
    if lb is not None:
        lb.to_csv(out_dir / LJUNG_BOX_FILE, index=False)

    # 3. Global metrics — YAML, with float() casts to avoid numpy-float
    metrics_path = out_dir / METRICS_FILE
    metrics_clean = {k: float(v) for k, v in result.metrics.items()}
    with open(metrics_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(metrics_clean, fh, sort_keys=True)

    # 4. Metadata — config snapshot + run summary.
    metadata_path = out_dir / METADATA_FILE
    metadata = _build_metadata(result, cfg, run_id, model=model)
    with open(metadata_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(metadata, fh, sort_keys=False)

    LOG.info(
        "Wrote: %s, %s, %s, %s",
        FORECASTS_FILE, PER_BLOCK_FILE, METRICS_FILE, METADATA_FILE,
    )
    return out_dir


def load_evaluation_result(run_dir: Path | str) -> EvaluationResult:
    """Inverse of `write_evaluation_result`."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    forecasts_path = run_dir / FORECASTS_FILE
    per_block_path = run_dir / PER_BLOCK_FILE
    metrics_path   = run_dir / METRICS_FILE
    metadata_path  = run_dir / METADATA_FILE

    for p in (forecasts_path, per_block_path, metrics_path):
        if not p.exists():
            raise FileNotFoundError(f"Required artifact missing: {p}")

    # Forecasts — parquet round-trip. Unpriced hours (the forward tail of a run
    # that forecast past the last published price) are dropped: every consumer of
    # a loaded run scores it, and a NaN y_true breaks the quantile/DM maths.
    forecasts = pd.read_parquet(forecasts_path, engine="pyarrow").dropna(subset=["y_true"])

    # Per-block metrics — CSV round-trip; coerce timestamp cols
    per_block = pd.read_csv(per_block_path)
    for col in ("block_start", "block_end"):
        if col in per_block.columns:
            per_block[col] = pd.to_datetime(per_block[col], utc=True)
    if "block_id" in per_block.columns:
        per_block = per_block.set_index("block_id", drop=False)

    # Metrics — YAML round-trip
    with open(metrics_path, "r", encoding="utf-8") as fh:
        metrics = yaml.safe_load(fh) or {}

    # Model name — prefer metadata.yaml, fall back to directory parsing
    model_name = "unknown"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as fh:
            metadata = yaml.safe_load(fh) or {}
        model_name = metadata.get("model_name", "unknown")

    return EvaluationResult(
        forecasts=forecasts,
        metrics=metrics,
        per_block_metrics=per_block,
        model_name=model_name,
    )


def _ljung_box_table(forecasts: pd.DataFrame) -> pd.DataFrame | None:
    """Long-format Ljung-Box table over the run's test residuals, one block
    per prediction column ('before' correction = y_pred_base, 'after' = y_pred).
    Small p-values mean autocorrelation remains in the residuals."""
    from epf.models.residual import ljung_box

    rows = []
    for col in ("y_pred_base", "y_pred"):
        if col not in forecasts.columns:
            continue
        resid = (forecasts["y_true"] - forecasts[col]).dropna()
        if len(resid) < 169:  # need more rows than the largest test lag
            continue
        table = ljung_box(resid).reset_index(names="lag")
        table.insert(0, "residuals_of", col)
        rows.append(table)
    if not rows:
        return None
    return pd.concat(rows, ignore_index=True)


def _build_metadata(
    result: EvaluationResult,
    cfg: WalkForwardConfig,
    run_id: str,
    model: Any | None = None,
) -> dict[str, Any]:
    """
    Assemble the metadata dict that gets dumped to metadata.yaml.

    Stored as plain Python types so PyYAML emits a clean, readable file
    with no python-object tags. Timestamps are ISO 8601 strings.
    """
    meta: dict[str, Any] = {
        "run_id":     run_id,
        "model_name": result.model_name,
        "written_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "train_start": cfg.train_start.isoformat(),
            "test_start":  cfg.test_start.isoformat(),
            "test_end":    cfg.test_end.isoformat(),
            "recalibration_step_hours": int(cfg.recalibration_step_hours),
            "min_train_hours":          int(cfg.min_train_hours),
            "train_window_hours": (
                int(cfg.train_window_hours)
                if cfg.train_window_hours is not None
                else None
            ),
        },
        "summary": {
            "n_forecasts": int(len(result.forecasts)),
            "n_blocks":    int(len(result.per_block_metrics)),
            # Cast metric values to plain floats for YAML.
            "metrics": {k: float(v) for k, v in result.metrics.items()},
        },
    }

    meta.update(_yaml_safe(result.info))

    if model is not None:
        hparams = _extract_hyperparameters(model)
        if hparams:
            meta["hyperparameters"] = hparams

    return meta


def _extract_hyperparameters(model: Any) -> dict[str, Any]:
    """
    Best-effort capture of a model's hyperparameters for metadata.yaml.
    """
    getter = getattr(model, "get_hyperparameters", None)
    if callable(getter):
        try:
            value = getter()
        except Exception as exc:  
            LOG.warning(
                "model.get_hyperparameters() raised; falling back (%s).", exc,
            )
        else:
            safe = _yaml_safe(value)
            if safe:
                LOG.info("Captured hyperparameters from `get_hyperparameters()`.")
                return safe if isinstance(safe, dict) else {"value": safe}

    out: dict[str, Any] = {}

    history = getattr(model, "_best_params_history", None)
    if history:
        out["per_block"] = _yaml_safe(history)

    for attr in ("_best_params", "best_params", "hyperparams"):
        value = getattr(model, attr, None)
        if value:
            out["final"] = _yaml_safe(value)
            break

    static = getattr(model, "params", None)
    if static:
        out["static"] = _yaml_safe(static)

    if not out:
        LOG.info(
            "No hyperparameters captured from %s (no populated source).",
            type(model).__name__,
        )
    else:
        LOG.info(
            "Captured hyperparameters from %s: keys=%s.",
            type(model).__name__, list(out),
        )
    return out


def _yaml_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _yaml_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_yaml_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_yaml_safe(v) for v in value.tolist()]
    if is_dataclass(value) and not isinstance(value, type):
        return _yaml_safe(asdict(value))
    return repr(value)
