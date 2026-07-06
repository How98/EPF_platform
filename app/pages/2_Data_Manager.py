"""Create the database and download ENTSO-E reports / weather into it.

Downloads run synchronously (Streamlit blocks until done) — fine for a local tool.
Large multi-year, all-report pulls can take a while; pick a narrow window to test.
"""

import calendar
import datetime as dt
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `common` importable

import duckdb
import streamlit as st

from common import DB_PATH, db_exists, run_query, capture_output, live_log
from functions.database import (
    create_database, delete_database, empty_database,
    add_entsoe_reports, add_weather, DATA_TABLES,
)
from functions.entsoe_reports_api import (
    ReportConfig, load_api_token, ZONE_REPORTS, BORDER_REPORTS, ZONE_LABELS,
)

st.set_page_config(page_title="Data Manager", page_icon="⬇️", layout="wide")
st.title("⬇️ Data Manager")

ALL_REPORTS = list(ZONE_REPORTS) + list(BORDER_REPORTS)
ZONES = list(ZONE_LABELS.values())


YEARS = list(range(dt.date.today().year, 2018, -1))  # 2019..current, newest first


def date_window(prefix: str) -> tuple[dt.date, dt.date]:
    """Year / Month / Custom period selector → (start, end_exclusive)."""
    mode = st.radio("Period", ["Year", "Month", "Custom"], horizontal=True, key=f"{prefix}_mode")
    if mode == "Year":
        y = st.selectbox("Year", YEARS, key=f"{prefix}_y")
        return dt.date(y, 1, 1), dt.date(y + 1, 1, 1)
    if mode == "Month":
        c1, c2 = st.columns(2)
        y = c1.selectbox("Year", YEARS, key=f"{prefix}_my")
        m = c2.selectbox("Month", range(1, 13),
                         format_func=lambda m: calendar.month_name[m], key=f"{prefix}_mm")
        end = dt.date(y + 1, 1, 1) if m == 12 else dt.date(y, m + 1, 1)
        return dt.date(y, m, 1), end
    c1, c2 = st.columns(2)
    start = c1.date_input("Start", value=dt.date(2025, 1, 1), key=f"{prefix}_cs")
    end = c2.date_input("End (exclusive)", value=dt.date(2025, 1, 8), key=f"{prefix}_ce")
    return start, end


def show_counts():
    rows = []
    for t in ["dim_region"] + DATA_TABLES:
        try:
            n = run_query(f"SELECT COUNT(*) AS n FROM {t}").iloc[0]["n"]
        except Exception:
            n = "—"
        rows.append({"table": t, "rows": n})
    st.dataframe(rows, hide_index=True, width="stretch")


# ── Lifecycle ──────────────────────────────────────────────────────────────
st.header("Database")
if db_exists():
    st.success(f"`{DB_PATH}`")
    show_counts()
    c1, c2 = st.columns(2)
    if c1.button("Empty (wipe rows, keep schema)"):
        with capture_output() as buf, duckdb.connect(str(DB_PATH)) as con:
            empty_database(con)
        st.code(buf.getvalue() or "done")
        st.rerun()
    if c2.button("Delete database file", type="secondary"):
        with capture_output() as buf:
            delete_database(DB_PATH)
        st.code(buf.getvalue() or "done")
        st.rerun()
else:
    st.warning(f"No database at `{DB_PATH}`.")
    if st.button("Create database (schema + seed regions)", type="primary"):
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        create_database(DB_PATH).close()
        st.rerun()

if not db_exists():
    st.stop()

# ── ENTSO-E download ───────────────────────────────────────────────────────
st.header("Download ENTSO-E reports")
try:
    token = load_api_token()
    st.caption("ENTSOE_API_TOKEN loaded ✓")
except Exception as e:
    token = None
    st.error(f"{e}  Set ENTSOE_API_TOKEN in `.env` to enable ENTSO-E downloads.")

reports = st.multiselect("Reports", ALL_REPORTS, default=["day_ahead_prices"])
zones = st.multiselect("Zones", ZONES, default=ZONES)
e_start, e_end = date_window("entsoe")

if st.button("Download ENTSO-E", type="primary",
             disabled=not (token and reports and zones and e_end > e_start)):
    cfg = ReportConfig(
        api_token=token,
        zones=tuple(zones),
        period_start=e_start.isoformat(),
        period_end=e_end.isoformat(),  # ENTSO-E periodEnd is already exclusive
    )
    st.caption("Live log:")
    log = st.empty()
    with st.spinner("Downloading… (per-report / per-chunk progress streams below)"):
        with live_log(log), duckdb.connect(str(DB_PATH)) as con:
            add_entsoe_reports(con, cfg, only=reports)
    st.success("Done.")

# ── Weather download ───────────────────────────────────────────────────────
st.header("Download weather (Open-Meteo)")
st.caption("No API key needed. Points come from `configs/weather_config.yaml`.")
w_start, w_end = date_window("weather")

if st.button("Download weather", type="primary", disabled=w_end <= w_start):
    st.caption("Live log:")
    log = st.empty()
    with st.spinner("Downloading weather… (per-point progress streams below)"):
        with live_log(log), duckdb.connect(str(DB_PATH)) as con:
            # Open-Meteo end_date is inclusive; subtract a day to match the exclusive picker.
            add_weather(con, w_start.isoformat(), (w_end - dt.timedelta(days=1)).isoformat())
    st.success("Done.")
