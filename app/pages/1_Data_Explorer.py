"""Browse any table in the database with dimension/date filters and a chart."""

import datetime as dt
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `common` importable

import pandas as pd
import streamlit as st

from common import (
    db_exists, run_query, dimension_columns, value_columns,
    distinct_values, time_bounds, series_label,
)
from functions.database import DATA_TABLES

st.set_page_config(page_title="Data Explorer", page_icon="📊", layout="wide")
st.title("📊 Data Explorer")

if not db_exists():
    st.warning("No database yet. Create one in **Data Manager**.")
    st.stop()

table = st.selectbox("Table", DATA_TABLES)

dims = dimension_columns(table)
vals = value_columns(table)
lo, hi = time_bounds(table)

if lo is None:
    st.info(f"`{table}` is empty. Download data for it in **Data Manager**.")
    st.stop()

# Moving window capped at one year — never load the whole table at once.
WINDOW_LENGTHS = {"1 day": 1, "1 week": 7, "1 month": 30,
                  "3 months": 90, "6 months": 182, "1 year": 365}

# --- Filters ---
with st.sidebar:
    st.header("Filters")
    length_days = WINDOW_LENGTHS[st.selectbox("Window length", list(WINDOW_LENGTHS), index=2)]
    lo_d, hi_d = lo.date(), hi.date()
    start_max = hi_d - dt.timedelta(days=length_days)
    if start_max <= lo_d:
        win_start = lo_d  # data spans less than the window — show all of it
        st.caption("Data spans less than the selected window.")
    else:
        # Slide the window across the timeline; default to the most recent window.
        win_start = st.slider(
            "Window start", min_value=lo_d, max_value=start_max, value=start_max,
            step=dt.timedelta(days=1), format="YYYY-MM-DD",
        )

    dim_selections: dict[str, list] = {}
    for d in dims:
        options = distinct_values(table, d)
        # Default to a small subset for high-cardinality dims to keep charts readable.
        default = options if len(options) <= 8 else options[:4]
        dim_selections[d] = st.multiselect(d, options, default=default)

# --- Build query ---
where = ["timestamp_utc >= ? AND timestamp_utc < ?"]
start = pd.Timestamp(win_start)
end = start + pd.Timedelta(days=length_days)
params: list = [start, end]
for d, chosen in dim_selections.items():
    if chosen:
        where.append(f"{d} IN ({', '.join(['?'] * len(chosen))})")
        params.extend(chosen)

sql = f"SELECT * FROM {table} WHERE {' AND '.join(where)} ORDER BY timestamp_utc"
df = run_query(sql, params)

st.caption(f"{len(df):,} rows · {start.date()} → {end.date()} · {length_days}-day window")

if df.empty:
    st.info("No rows match the current filters.")
    st.stop()

# --- Chart ---
if vals:
    metric = st.selectbox("Metric to chart", vals)
    chart_df = df[["timestamp_utc", metric]].copy()
    chart_df["series"] = series_label(df)
    pivot = chart_df.pivot_table(
        index="timestamp_utc", columns="series", values=metric, aggfunc="mean"
    )
    st.line_chart(pivot)

# --- Raw data ---
with st.expander("Raw data", expanded=False):
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button(
        "Download CSV", df.to_csv(index=False).encode(),
        file_name=f"{table}.csv", mime="text/csv",
    )
