"""Create the database and download ENTSO-E reports / weather into it.
Downloads run synchronously — fine for a local tool."""

import calendar
import datetime as dt

import duckdb
import pandas as pd
import streamlit as st

from epf.ui import DB_PATH, db_exists, run_query, capture_output, live_log
from epf.data.database import (
    create_database, delete_database, empty_database,
    add_entsoe_reports, add_weather, add_fuel_prices, DATA_TABLES,
)
from epf.data.fuel import FUEL_SERIES
from epf.data.entsoe import (
    ReportConfig, load_api_token, ZONE_REPORTS, BORDER_REPORTS, ZONE_LABELS,
)
from epf.data.weather import load_weather_points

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


# Marker colour per variable group (checked in priority order so the documented
# "extras" like temperature_2m on a solar point don't reclassify it).
def _point_kind(variables) -> tuple[str, str]:
    v = set(variables)
    if v & {"wind_speed_10m", "wind_speed_120m"}:
        return "wind", "#1f77b4"
    if "shortwave_radiation" in v:
        return "solar", "#ff7f0e"
    if "precipitation" in v:
        return "hydro", "#2ca02c"
    if "temperature_2m" in v:
        return "load", "#d62728"
    return "other", "#7f7f7f"


def weather_points_df() -> pd.DataFrame:
    rows = []
    for p in load_weather_points():
        kind, color = _point_kind(p.variables)
        rows.append({"region": p.region, "point": p.name, "kind": kind,
                     "lat": p.lat, "lon": p.lon, "color": color})
    return pd.DataFrame(rows)


def show_counts():
    rows = []
    for t in ["dim_region"] + DATA_TABLES:
        try:
            n = run_query(f"SELECT COUNT(*) AS n FROM {t}").iloc[0]["n"]
        except Exception:
            n = None  # table not created yet; a str here breaks Arrow typing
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
st.caption("No API key needed. Points come from `configs/weather_config.yaml`. "
           "**Forecast** = archived model runs → `weather_forecast`; "
           "**Actual** = ERA5 reanalysis → `weather_actuals`.")

wp = weather_points_df()
with st.expander(f"🗺️ Sampling points ({len(wp)} across {wp['region'].nunique()} zones)", expanded=True):
    regions = sorted(wp["region"].unique())
    sel = st.multiselect("Zones", regions, default=regions, key="wx_map_zones")
    shown = wp[wp["region"].isin(sel)] if sel else wp
    st.caption(":blue[● wind]  :orange[● solar]  :green[● hydro]  :red[● load]")
    st.map(shown, latitude="lat", longitude="lon", color="color", size=12000)
    st.dataframe(shown.drop(columns="color"), hide_index=True, width="stretch")

w_start, w_end = date_window("weather")

WX_SOURCES = {"Forecast (archived model runs)": "forecast",
              "Actual (ERA5 reanalysis)": "actuals"}
wx_pick = st.multiselect("Weather source", list(WX_SOURCES), default=list(WX_SOURCES),
                         help="Forecast history starts ~late 2022; ERA5 actuals go back decades.")

if st.button("Download weather", type="primary", disabled=w_end <= w_start or not wx_pick):
    st.caption("Live log:")
    log = st.empty()
    with st.spinner("Downloading weather… (per-point progress streams below)"):
        with live_log(log), duckdb.connect(str(DB_PATH)) as con:
            # Open-Meteo end_date is inclusive; subtract a day to match the exclusive picker.
            w_end_incl = (w_end - dt.timedelta(days=1)).isoformat()
            for label in wx_pick:
                print(f"\n=== weather: {WX_SOURCES[label]} ===")
                add_weather(con, w_start.isoformat(), w_end_incl, source=WX_SOURCES[label])
    st.success("Done.")

# ── Fuel & carbon prices ───────────────────────────────────────────────────
st.header("Download fuel & carbon prices (Yahoo Finance)")
st.caption("No API key needed. Daily closes → `fuel_prices` "
           "(EU-wide series, no zone dimension).")

fuel_pick = st.multiselect(
    "Series", list(FUEL_SERIES), default=list(FUEL_SERIES),
    format_func=lambda k: f"{k} — {FUEL_SERIES[k]['label']}",
)
f_start, f_end = date_window("fuel")

if st.button("Download fuel prices", type="primary",
             disabled=f_end <= f_start or not fuel_pick):
    st.caption("Live log:")
    log = st.empty()
    with st.spinner("Downloading fuel prices…"):
        with live_log(log), duckdb.connect(str(DB_PATH)) as con:
            add_fuel_prices(con, f_start.isoformat(), f_end.isoformat(),
                            series=fuel_pick)
    st.success("Done.")
