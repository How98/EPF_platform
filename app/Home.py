"""Entry point for the energy-market dashboard (run: `streamlit run app/Home.py`)."""

import streamlit as st

from epf import READONLY
from epf.ui import DB_PATH, db_exists, run_query
from epf.data.database import DATA_TABLES

st.set_page_config(page_title="Energy Market Dashboard", page_icon="⚡", layout="wide")

st.title("⚡ Energy Market Dashboard")
st.caption("ENTSO-E + Open-Meteo data · DuckDB · forecasts — inspired by the ENTSO-E Transparency Platform")

st.markdown(
    """
Use the pages in the sidebar:

- **Data Explorer** — browse every table in the database with filters and charts.
- **Data Manager** — create the database and download ENTSO-E reports / weather into it.
- **Forecasts** — the latest daily day-ahead price forecast, and visual analysis of model runs.
"""
)

st.subheader("Database status")
if not READONLY:
    # Dev-only: EPF_DB_PATH may point at a working copy, so say which file this is.
    st.caption(f"Database: `{DB_PATH}`")
if not db_exists():
    st.warning("No database yet. Go to **Data Manager** to create and populate it.")
else:
    rows = []
    for t in ["dim_region"] + DATA_TABLES:
        try:
            n = run_query(f"SELECT COUNT(*) AS n FROM {t}").iloc[0]["n"]
        except Exception:
            n = None  # table not created yet; a str here breaks Arrow typing
        rows.append({"table": t, "rows": n})
    st.dataframe(rows, hide_index=True, width="stretch")
