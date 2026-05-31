"""
scripts/run_evaluation.py
=========================

Phase 3 walk-forward evaluation orchestrator.

Loads the Phase 2 feature artifact and a YAML config, instantiates the
named model from a registry, runs the walk-forward harness, and writes
the four output artifacts to disk under
`{output.root}/{model_name}_{run_id}/`.

Usage
-----
    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --config configs/evaluation.yaml
    python scripts/run_evaluation.py --run-id smoke_test --log-level DEBUG

Exit codes
----------
    0 — success
    1 — failure (see stderr)

Acceptance criteria (handoff §10.3)
-----------------------------------
Running this script with the default config against the Phase 2
artifact should:
    - Process 26 weekly recalibration blocks over H1 2025.
    - Produce results/naive_last_week_<run_id>/ with all four files.
    - Print a one-line MAE summary to stdout.
    - Exit 0.
"""

from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent))
import models.lear           
import models.lightgbm_model 
import models.dnn
import evaluation.benchmarks
import models.dnn_multi   
from evaluation.benchmarks import NaiveLastWeekModel
from evaluation.reports import write_evaluation_result
from evaluation.runner import ModelProtocol, run_evaluation
from evaluation.splits import WalkForwardConfig
from models.base import ModelConfig, get_forecaster
from models.lear import LEARForecaster
from models.lightgbm_model import LightGBMForecaster
from models.dnn import DNNForecaster
from models.dnn_multi import DNNMultiForecaster


# region: constants
DEFAULT_CONFIG_PATH = Path("configs/evaluation.yaml")
MODEL_REGISTRY: dict[str, Callable[[], ModelProtocol]] = {
    "naive_last_week": NaiveLastWeekModel,
    "lear":      LEARForecaster,        
    "lightgbm":  LightGBMForecaster,    
    "dnn":       DNNForecaster,  
    "dnn_multi": DNNMultiForecaster       
}
# endregion


# region: config loading
def load_full_config(path: Path) -> dict:
    """
    Load the evaluation YAML. Returns the full dict; the script slices
    it into sections as needed.
    """
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(
            f"Top-level YAML in {path} must be a mapping; got {type(cfg).__name__}."
        )
    #validation
    for required in ("walk_forward", "artifact", "output", "model"):
        if required not in cfg:
            raise ValueError(
                f"Missing required section '{required}' in {path}."
            )
    #merge per model config if present
    model_name = cfg["model"]["name"]
    model_cfg_path = Path(f"configs/{model_name}.yaml")
    if model_cfg_path.exists():
        with open(model_cfg_path, "r", encoding="utf-8") as fh:
            cfg[model_name] = yaml.safe_load(fh)
    return cfg


def load_artifact(artifact_cfg: dict) -> pd.DataFrame:
    """
    Load the parquet artifact. Validates that it has a
    tz-aware UTC DatetimeIndex and the configured target column.
    """
    path = Path(artifact_cfg["path"])
    if not path.exists():
        raise FileNotFoundError(
            f"Artifact not found at {path}. "
            f"Build it first via scripts/build_features.py."
        )

    df = pd.read_parquet(path, engine="pyarrow")

    #double check the index is a tz datetime index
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
    """
    Bridge from the YAML dict to a frozen WalkForwardConfig. Same
    parsing as `WalkForwardConfig.from_yaml` but takes the already-
    loaded dict (we've already opened the file once).
    """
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

def instantiate_model(model_cfg: dict, full_cfg: dict) -> "ModelProtocol":

    name = model_cfg["name"]

    # Special-case the naive: zero-arg adapter, no ModelConfig needed.
    if name in MODEL_REGISTRY and name not in _registered_names():
        return MODEL_REGISTRY[name]()

    params = full_cfg.get(name, {})
    seed = int(model_cfg.get("random_seed") or params.get("seed", 42))
    cfg = ModelConfig(
        name=name,
        seed=seed,
        target_col=full_cfg["artifact"]["target_col"],
        params=params,
    )
    return get_forecaster(name, cfg)


def _registered_names() -> set[str]:
    """Names known to models.base._REGISTRY (LEAR/LightGBM/DNN)."""
    from models.base import _REGISTRY
    return set(_REGISTRY.keys())
# endregion


# region: main
def main(args: argparse.Namespace) -> int:
    """
    The orchestrator. Returns the process exit code.
    """
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log = logging.getLogger("run_evaluation")

    try:
        load_dotenv()  # load .env if present

        # 1. Load the full config
        log.info("Loading config from %s", args.config)
        cfg = load_full_config(args.config)

        # 2. Load the artifact
        log.info("Loading artifact from %s", cfg["artifact"]["path"])
        df = load_artifact(cfg["artifact"])
        log.info(
            "Artifact: %d rows, %d columns, range [%s, %s]",
            len(df), len(df.columns), df.index.min(), df.index.max(),
        )

        # 3. Build the walk-forward config and the model
        wf = build_walk_forward_config(cfg["walk_forward"])
        log.info(
            "Walk-forward: test [%s -> %s], step %dh, %s window",
            wf.test_start, wf.test_end, wf.recalibration_step_hours,
            "rolling" if wf.train_window_hours else "expanding",
        )

        model = instantiate_model(cfg["model"], cfg)
        log.info("Model: %s", getattr(model, "name", "unknown"))

        # 4. Run the harness
        log.info("Running walk-forward evaluation...")
        result = run_evaluation(
            df=df,
            model=model,
            cfg=wf,
            target_col=cfg["artifact"]["target_col"],
            metadata_cols=tuple(cfg["artifact"].get("metadata_cols", [])),
            random_seed=cfg["model"].get("random_seed", 42),
        )

        # 5. Persist
        run_id = args.run_id or cfg["output"].get("run_id")
        out_dir = write_evaluation_result(
            result=result,
            cfg=wf,
            output_root=cfg["output"]["root"],
            run_id=run_id,
            model=model,
        )

        # 6. Human-readable summary to stdout
        m = result.metrics
        print(
            f"[{result.model_name}] "
            f"n={len(result.forecasts)}  "
            f"MAE={m['mae']:.3f}  "
            f"RMSE={m['rmse']:.3f}  "
            f"sMAPE={m['smape']:.4f}  "
            f"rMAE={m['rmae']:.3f}  "
            f"-> {out_dir}"
        )
        return 0

    except Exception as exc:
        log.exception("Evaluation failed: %s", exc)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
# endregion


# region: CLI entrypoint
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Walk-forward evaluation harness."
    )
    p.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH,
        help=f"Path to the evaluation YAML (default: {DEFAULT_CONFIG_PATH}).",
    )
    p.add_argument(
        "--run-id", type=str, default=None,
        help="Override the run_id from the YAML. Useful for ad-hoc runs.",
    )
    p.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main(parse_args()))
# endregion