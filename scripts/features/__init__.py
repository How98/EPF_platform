"""
features/
 
Engineered-feature builders, model-agnostic. Reads the consolidated DuckDB
view from Phase 1 and produces `features_dk1_hourly.parquet` consumed by
all three model adapters (LEAR, LightGBM, LSTM).
 
Single source of truth: every model goes through `load_feature_artifact`,
not through raw fact tables (Lago et al. 2021, §3 — single feature space
across compared models).
"""
 
from features.build_features import (
    FeatureConfig,
    build_feature_frame,
    load_feature_artifact,
)
 
__all__ = [
    "FeatureConfig",
    "build_feature_frame",
    "load_feature_artifact",
]
