"""epf — day-ahead electricity price forecasting: data pipeline, models, app helpers.

Project paths live here, not in `epf.ui`: the feature and model layers need them
too, and nothing below the app layer should import a Streamlit module.

Every writable path is env-overridable so a deployment can point all of them at
one mounted volume — Railway allows a single volume per service, and the paths
below are the only things the app writes. An absolute value replaces the join
(pathlib semantics), so EPF_DB_PATH=/data/energy.duckdb works as written.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# EPF_DB_PATH points the app and scripts at another DuckDB file (e.g. the working
# copy data/database_dev/energy.duckdb); relative paths resolve from the project root.
DB_PATH = PROJECT_ROOT / os.environ.get("EPF_DB_PATH", "data/database/energy.duckdb")
RESULTS_DIR = PROJECT_ROOT / os.environ.get("EPF_RESULTS_DIR", "results")
FEATURES_DIR = PROJECT_ROOT / os.environ.get("EPF_FEATURES_DIR", "data/features")
# Daily operational forecasts live apart from results/: they are published every
# day, so mixing them in would bury the evaluation runs under a year of folders.
OPERATIONAL_DIR = PROJECT_ROOT / os.environ.get("EPF_OPERATIONAL_DIR", "operational")
PARAM_STORE_PATH = PROJECT_ROOT / os.environ.get(
    "EPF_PARAM_STORE", "configs/best_params.yaml")

# Read-only deployment: hides the Data Manager and the in-browser forecast runner.
# Both write to the database or load the model stack, neither of which belongs in
# a public, unauthenticated web process.
READONLY = os.environ.get("EPF_READONLY", "").strip().lower() in {"1", "true", "yes"}
