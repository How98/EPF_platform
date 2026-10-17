"""Where the imbalance job keeps its inputs and outputs."""

from __future__ import annotations

from pathlib import Path

from epf import FEATURES_DIR, OPERATIONAL_DIR, PROJECT_ROOT
from epf.features.imbalance import ImbalanceConfig

# Served model's inputs first; E1 covers the 1-minute feed's gaps.
ARTIFACT_CONFIGS = {
    "e2": PROJECT_ROOT / "configs" / "dk1_imbalance_features.yaml",
    "e1": PROJECT_ROOT / "configs" / "dk1_imbalance_features_e1.yaml",
}
REGION = ImbalanceConfig.from_yaml(ARTIFACT_CONFIGS["e2"]).region

LIVE_DIR = OPERATIONAL_DIR / "imbalance"         # tails, models, predictions (on the volume)
PREDICTION = LIVE_DIR / "prediction.parquet"     # predict subprocess -> server
BATTERY_CONFIG = PROJECT_ROOT / "configs" / "battery.yaml"


def artifact_path(name: str) -> Path:
    return FEATURES_DIR / ImbalanceConfig.from_yaml(ARTIFACT_CONFIGS[name]).output_path.name


def tail_path(name: str) -> Path:
    return LIVE_DIR / f"tail_{name}.parquet"


def model_path(name: str) -> Path:
    return LIVE_DIR / f"{name}.pkl"
