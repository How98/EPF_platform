"""What is in the database: per-table row counts and the covered window.

Was the landing page; the day-ahead forecast is the landing page now, so this is
the "is the platform actually fed" view rather than the front door.
"""

import streamlit as st

from epf import READONLY
from epf.ui import DB_PATH, db_exists, run_query
from epf.data.database import DATA_TABLES


st.title("Platform status")
st.caption("ENTSO-E · Open-Meteo · Energinet · Yahoo Finance → DuckDB. "
           "Row counts and covered window per table.")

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
