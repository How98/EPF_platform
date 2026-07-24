"""Config-driven orchestration shared by scripts/run_evaluation.py and the
Forecasts page: load the evaluation YAML + artifact, instantiate the model
(optionally wrapped in the residual-correction layer), run the walk-forward
harness, persist the run under results/."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

from epf import PROJECT_ROOT
from epf.models.base import ModelConfig, get_forecaster
from epf.models.residual import DEFAULT_LAGS, ResidualCorrector
from epf.models.lear import LEARForecaster
from epf.models.lightgbm_model import LightGBMForecaster
from epf.models.xgboost_model import XGBoostForecaster
from epf.models.dnn import DNNForecaster
from epf.models.dnn_multi import DNNMultiForecaster
from .benchmarks import NaiveLastWeekModel
from .reports import write_evaluation_result
from .runner import EvaluationResult, ModelProtocol, run_evaluation
from .splits import WalkForwardConfig

LOG = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "evaluation.yaml"
MODEL_REGISTRY: dict[str, Callable[[], ModelProtocol]] = {
    "naive_last_week": NaiveLastWeekModel,
    "lear":      LEARForecaster,
    "lightgbm":  LightGBMForecaster,
    "xgboost":   XGBoostForecaster,
    "dnn":       DNNForecaster,
    "dnn_multi": DNNMultiForecaster,
}


# region: config loading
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
    return cfg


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

    # Special-case the naive: zero-arg adapter, no ModelConfig needed.
    if name in MODEL_REGISTRY and name not in _registered_names():
        model: ModelProtocol = MODEL_REGISTRY[name]()
    else:
        params = full_cfg.get(name, {})
        seed = int(model_cfg.get("random_seed") or params.get("seed", 42))
        cfg = ModelConfig(
            name=name,
            seed=seed,
            target_col=full_cfg["artifact"]["target_col"],
            region=str(full_cfg["artifact"].get("region", "")),
            params=params,
        )
        model = get_forecaster(name, cfg)

    if model_cfg.get("residual_correction", False):
        lags = tuple(model_cfg.get("residual_lags") or DEFAULT_LAGS)
        model = ResidualCorrector(model, lags=lags)
    return model


def _registered_names() -> set[str]:
    """Names known to epf.models.base._REGISTRY (LEAR/LightGBM/DNN)."""
    from epf.models.base import _REGISTRY
    return set(_REGISTRY.keys())
# endregion


# region: end-to-end run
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

    model = instantiate_model(cfg["model"], cfg)
    LOG.info("Model: %s", getattr(model, "name", "unknown"))

    LOG.info("Running walk-forward evaluation...")
    result = run_evaluation(
        df=df,
        model=model,
        cfg=wf,
        target_col=cfg["artifact"]["target_col"],
        metadata_cols=tuple(cfg["artifact"].get("metadata_cols", [])),
        random_seed=cfg["model"].get("random_seed", 42),
    )

    out_dir = write_evaluation_result(
        result=result,
        cfg=wf,
        output_root=cfg["output"]["root"],
        run_id=run_id or cfg["output"].get("run_id"),
        model=model,
    )
    return result, out_dir
# endregion
