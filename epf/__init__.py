"""epf — day-ahead electricity price forecasting: data pipeline, models, app helpers.

Project paths live here, not in `epf.ui`: the feature and model layers need them
too, and nothing below the app layer should import a Streamlit module.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# EPF_DB_PATH points the app and scripts at another DuckDB file (e.g. the working
# copy data/database_dev/energy.duckdb); relative paths resolve from the project root.
DB_PATH = PROJECT_ROOT / os.environ.get("EPF_DB_PATH", "data/database/energy.duckdb")
RESULTS_DIR = PROJECT_ROOT / "results"
