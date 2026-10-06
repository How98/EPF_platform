"""Config-driven orchestration shared by scripts/run_evaluation.py and the
Forecasts page: load the evaluation YAML + artifact, instantiate the model
(optionally wrapped in the residual-correction layer), run the walk-forward
harness, persist the run under results/."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yaml

from epf import PROJECT_ROOT
from epf.models.base import _REGISTRY, ModelConfig, get_forecaster
from epf.models.residual import DEFAULT_LAGS, ResidualCorrector
# Imported for their @register side effect — this is what populates the registry.
from epf.models import (ddnn, dnn, dnn_multi, lear,  # noqa: F401
                        lightgbm_model, two_stage, xgboost_model)
from . import benchmarks  # noqa: F401 — registers the naive
from .reports import write_evaluation_result
from .runner import EvaluationResult, ModelProtocol, run_evaluation
from .splits import WalkForwardConfig

LOG = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "evaluation.yaml"

# Per-day families read every quarter/hour of the day as one input vector, so the
# forecast of the day's first MTU would see lags published hours later. Fine at
# the day-ahead gate; leakage for a target issued h minutes before each MTU.
PER_DAY_FAMILIES = frozenset({"dnn_multi", "ddnn"})


def available_models() -> list[str]:
    """Model family names the CLI and the app can run, from the one registry
    that `@register` populates."""
    return sorted(_REGISTRY)


def load_full_config(path: Path, model_name: str | None = None) -> dict:
    """Load the evaluation YAML, merging in the per-model config if present.
    `model_name` overrides the YAML's model.name before the merge (UI use)."""
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(
            f"Top-level YAML in {path} must be a mapping; got {type(cfg).__name__}."
        )
    for required in ("walk_forward", "artifact", "output", "model"):
        if required not in cfg:
            raise ValueError(
                f"Missing required section '{required}' in {path}."
            )
    if model_name is not None:
        cfg["model"]["name"] = model_name
    model_name = cfg["model"]["name"]
    model_cfg_path = PROJECT_ROOT / "configs" / f"{model_name}.yaml"
    if model_cfg_path.exists():
        with open(model_cfg_path, "r", encoding="utf-8") as fh:
            cfg[model_name] = yaml.safe_load(fh)
    # Per-target tweaks of a family config (e.g. the imbalance target trains on
    # L1 where the day-ahead one uses Berhu), without forking the family YAML.
    override = (cfg.get("model_overrides") or {}).get(model_name)
    if override:
        cfg[model_name] = _deep_merge(cfg.get(model_name) or {}, override)
    return cfg


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_artifact(artifact_cfg: dict) -> pd.DataFrame:
    """Load the parquet artifact; validates tz-aware index and target column."""
    path = Path(artifact_cfg["path"])
    if not path.exists():
        raise FileNotFoundError(
            f"Artifact not found at {path}. "
            f"Build it first via scripts/build_features.py."
        )

    df = pd.read_parquet(path, engine="pyarrow")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"Artifact at {path} has no DatetimeIndex.")
    if df.index.tz is None:
        raise ValueError(f"Artifact at {path} index is not tz-aware.")

    target = artifact_cfg["target_col"]
    if target not in df.columns:
        raise ValueError(
            f"target_col {target!r} not in artifact columns: "
            f"{list(df.columns)[:5]}..."
        )
    return df


def build_walk_forward_config(wf_cfg: dict) -> WalkForwardConfig:
    """YAML dict -> frozen WalkForwardConfig (file already loaded once)."""
    return WalkForwardConfig(
        train_start=pd.Timestamp(wf_cfg["train_start"], tz="UTC"),
        test_start=pd.Timestamp(wf_cfg["test_start"], tz="UTC"),
        test_end=pd.Timestamp(wf_cfg["test_end"], tz="UTC"),
        recalibration_step_hours=int(wf_cfg["recalibration_step_hours"]),
        min_train_hours=int(wf_cfg.get("min_train_hours", 8760)),
        train_window_hours=(
            int(wf_cfg["train_window_hours"])
            if wf_cfg.get("train_window_hours") is not None
            else None
        ),
    )


def instantiate_model(model_cfg: dict, full_cfg: dict) -> ModelProtocol:
    name = model_cfg["name"]
    params = full_cfg.get(name, {})
    cfg = ModelConfig(
        name=name,
        seed=int(model_cfg.get("random_seed") or params.get("seed", 42)),
        target_col=full_cfg["artifact"]["target_col"],
        region=str(full_cfg["artifact"].get("region", "")),
        params=params,
    )
    model: ModelProtocol = get_forecaster(name, cfg)

    if model_cfg.get("residual_correction", False):
        # The corrector shifts the point forecast only; a distributional model's
        # quantile grid would stay uncorrected, so CRPS/coverage would no longer
        # describe the served forecast. Refuse rather than report inconsistent
        # probabilistic metrics.
        if hasattr(model, "_last_quantiles"):
            raise ValueError(
                f"residual_correction is not supported for the distributional "
                f"model '{name}': the AR layer would correct the point forecast "
                f"but not the predictive distribution."
            )
        lags = tuple(model_cfg.get("residual_lags") or DEFAULT_LAGS)
        model = ResidualCorrector(model, lags=lags)
    return model


def run_from_config(cfg: dict, run_id: str | None = None) -> tuple[EvaluationResult, Path]:
    """Full run from a loaded config dict: artifact -> model -> harness -> disk.
    Returns the in-memory result and the run's output directory."""
    LOG.debug("Loading artifact from %s", cfg["artifact"]["path"])
    df = load_artifact(cfg["artifact"])
    LOG.info(
        "Artifact: %d rows, %d columns, range [%s, %s]",
        len(df), len(df.columns), df.index.min(), df.index.max(),
    )

    wf = build_walk_forward_config(cfg["walk_forward"])
    LOG.info(
        "Walk-forward: test [%s -> %s], step %dh, %s window",
        wf.test_start, wf.test_end, wf.recalibration_step_hours,
        "rolling" if wf.train_window_hours else "expanding",
    )

    if "lead_time_min" in df.attrs and cfg["model"]["name"] in PER_DAY_FAMILIES:
        raise ValueError(
            f"'{cfg['model']['name']}' is a per-day family; on an artifact issued "
            f"{df.attrs['lead_time_min']} min before each MTU its day-wide input leaks.")
    model = instantiate_model(cfg["model"], cfg)
    LOG.info("Model: %s", getattr(model, "name", "unknown"))
    bench_name = cfg["artifact"].get("benchmark")
    benchmark = None if bench_name is None else get_forecaster(bench_name, ModelConfig(
        name=bench_name, target_col=cfg["artifact"]["target_col"]))

    LOG.info("Running walk-forward evaluation...")
    result = run_evaluation(
        df=df,
        model=model,
        cfg=wf,
        target_col=cfg["artifact"]["target_col"],
        metadata_cols=tuple(cfg["artifact"].get("metadata_cols", [])),
        random_seed=cfg["model"].get("random_seed", 42),
        benchmark=benchmark,
    )

    out_dir = write_evaluation_result(
        result=result,
        cfg=wf,
        output_root=cfg["output"]["root"],
        run_id=run_id or cfg["output"].get("run_id"),
        model=model,
    )
    return result, out_dir
