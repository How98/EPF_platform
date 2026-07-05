"""Entry point for the energy-market dashboard (run: `streamlit run app/Home.py`)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # make `common` importable

import streamlit as st

from common import DB_PATH, db_exists, run_query
from functions.database import DATA_TABLES

st.set_page_config(page_title="Energy Market Dashboard", page_icon="⚡", layout="wide")

st.title("⚡ Energy Market Dashboard")
st.caption("ENTSO-E + Open-Meteo data · DuckDB · forecasts — inspired by the ENTSO-E Transparency Platform")

st.markdown(
    """
Use the pages in the sidebar:

- **Data Explorer** — browse every table in the database with filters and charts.
- **Data Manager** — create the database and download ENTSO-E reports / weather into it.
- **Forecasts** — visual analysis of model forecast runs (and, later, running new forecasts).
"""
)

st.subheader("Database status")
if not db_exists():
    st.warning(f"No database yet at `{DB_PATH}`. Go to **Data Manager** to create and populate it.")
else:
    st.success(f"Database: `{DB_PATH}`")
    rows = []
    for t in ["dim_region"] + DATA_TABLES:
        try:
            n = run_query(f"SELECT COUNT(*) AS n FROM {t}").iloc[0]["n"]
        except Exception:
            n = "—"
        rows.append({"table": t, "rows": n})
    st.dataframe(rows, hide_index=True, width="stretch")
