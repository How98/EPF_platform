"""epf — day-ahead electricity price forecasting: data pipeline, models, app helpers.

Project paths live here, not in `epf.ui`: the feature and model layers need them
too, and nothing below the app layer should import a Streamlit module.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "database" / "energy.duckdb"
RESULTS_DIR = PROJECT_ROOT / "results"
