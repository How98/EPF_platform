"""Create the database and download ENTSO-E reports / weather into it.
Downloads run synchronously — fine for a local tool."""

import calendar
import datetime as dt

import pandas as pd
import streamlit as st

from epf import READONLY
from epf.ui import DB_PATH, db_exists, run_query, table_columns, capture_output, live_log
from epf.data.database import (
    create_database, delete_database, empty_database,
    add_entsoe_reports, add_weather, add_fuel_prices, add_energinet, apply_schema, DATA_TABLES,
    connect as db_connect,
)
from epf.data.energinet import EDS_DATASETS, EDS_REGIONS, REQUEST_INTERVAL_SEC
from epf.data.fuel import FUEL_SERIES
from epf.data.entsoe import (
    ReportConfig, load_api_token, ZONE_REPORTS, BORDER_REPORTS, ZONE_LABELS,
)
from epf.data.weather import load_weather_points

st.title("Data Manager")

if READONLY:
    # A public deployment has no authentication, and this page can empty or delete
    # the database and spend the ENTSO-E token. The scheduled daily update keeps
    # the data current instead (run.py -> scripts.daily_update).
    st.info("Data management is disabled in this deployment. The database is "
            "refreshed automatically by the scheduled daily update.")
    st.stop()

@st.cache_resource
def _apply_schema_once() -> None:
    """A DB that predates a table gains it before this page writes (create_database
    applies the schema to a new one)."""
    if db_exists():
        with db_connect(DB_PATH) as con:
            apply_schema(con)


_apply_schema_once()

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


# Intrinsically non-daily series: reservoirs are weekly, fuel is business-daily,
# so "days with no row" is not a gap for them — skip the missing-days flag.
NON_DAILY = {"water_reservoirs", "fuel_prices"}


def _unit_expr(table: str) -> str:
    """The dimension that identifies one series in a table (zone / border-pair / fuel)."""
    cols = set(table_columns(table))
    if {"from_region", "to_region"} <= cols:
        return "from_region || ' → ' || to_region"
    if "region" in cols:
        return "region"
    if "series" in cols:
        return "series"
    return "'(all)'"


def coverage():
    """Per-table summary + per-unit detail. `missing_days` = calendar days with
    zero rows inside a unit's [from, to] span (cadence-proof: intra-day resolution
    varies by zone, so we count whole missing days, not hours)."""
    detail_frames, summary = [], []
    for t in DATA_TABLES:
        try:
            u = _unit_expr(t)  # DESCRIBE fails here if the table isn't created yet
            df = run_query(f"""
                SELECT {u} AS unit, COUNT(*) AS n_rows,
                       MIN(timestamp_utc)::DATE AS "from", MAX(timestamp_utc)::DATE AS "to",
                       date_diff('day', MIN(timestamp_utc)::DATE, MAX(timestamp_utc)::DATE) + 1
                         - COUNT(DISTINCT timestamp_utc::DATE) AS missing_days
                FROM {t} GROUP BY unit ORDER BY unit""")
        except Exception:
            df = pd.DataFrame(columns=["unit", "n_rows", "from", "to", "missing_days"])
        if t in NON_DAILY:
            df["missing_days"] = pd.NA
        df.insert(0, "table", t)
        detail_frames.append(df)
        summary.append({
            "table": t,
            "zones": len(df),
            "rows": int(df["n_rows"].sum()),
            "from": df["from"].min() if len(df) else None,
            "to": df["to"].max() if len(df) else None,
            "zones w/ gaps": int((df["missing_days"].fillna(0) > 0).sum()),
        })
    return pd.DataFrame(summary), pd.concat(detail_frames, ignore_index=True)


def show_counts():
    summary, detail = coverage()
    st.dataframe(summary, hide_index=True, width="stretch")
    st.caption("**from/to** = date range in the DB · **zones w/ gaps** = series missing "
               "≥1 whole day inside their range (→ re-download those windows). "
               "0 rows / blank dates = nothing downloaded yet. Reservoirs (weekly) and "
               "fuel (business-daily) don't track daily gaps.")
    with st.expander("📋 Coverage by zone / border / series (click a column to sort)"):
        st.dataframe(detail, hide_index=True, width="stretch")


# ── Lifecycle ──────────────────────────────────────────────────────────────
st.header("Database")
if db_exists():
    st.success(f"`{DB_PATH}`")
    show_counts()
    c1, c2 = st.columns(2)
    if c1.button("Empty (wipe rows, keep schema)"):
        with capture_output() as buf, db_connect(DB_PATH) as con:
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

try:
    token = load_api_token()
except Exception:
    token = None

# ── Download everything ────────────────────────────────────────────────────
st.header("Download everything")
st.caption("One window → all ENTSO-E reports (all zones) + both weather sources + "
           "all fuel series + all Energinet balancing datasets (DK1/DK2). Upsert is "
           "idempotent, so re-running to fill the gaps above is safe.")
a_start, a_end = date_window("all")
if st.button("Download all", type="primary", disabled=a_end <= a_start):
    st.caption("Live log:")
    log = st.empty()
    with st.spinner("Downloading everything… (progress streams below)"):
        with live_log(log), db_connect(DB_PATH) as con:
            if token:
                print("=== ENTSO-E (all reports, all zones) ===")
                add_entsoe_reports(con, ReportConfig(
                    api_token=token, zones=tuple(ZONES),
                    period_start=a_start.isoformat(), period_end=a_end.isoformat()))
            else:
                print("!! ENTSO-E skipped: no ENTSOE_API_TOKEN in .env")
            w_end_incl = (a_end - dt.timedelta(days=1)).isoformat()  # Open-Meteo end is inclusive
            for src in ("forecast", "actuals"):
                print(f"\n=== weather: {src} ===")
                add_weather(con, a_start.isoformat(), w_end_incl, source=src)
            print("\n=== fuel & carbon ===")
            add_fuel_prices(con, a_start.isoformat(), a_end.isoformat())
            print("\n=== Energinet balancing ===")
            add_energinet(con, a_start.isoformat(), a_end.isoformat())
    st.success("Done. Refresh the page to update the coverage table above.")

# ── ENTSO-E download ───────────────────────────────────────────────────────
st.header("Download ENTSO-E reports")
if token:
    st.caption("ENTSOE_API_TOKEN loaded ✓")
else:
    st.error("Set ENTSOE_API_TOKEN in `.env` to enable ENTSO-E downloads.")

reports = st.multiselect("Reports", ALL_REPORTS, default=["day_ahead_prices"])
zones = st.multiselect("Zones", ZONES, default=ZONES)
e_start, e_end = date_window("entsoe")
overwrite = st.checkbox(
    "Overwrite existing values (repair)",
    help="By default a download only fills empty values and keeps what is stored. "
         "Tick this to replace stored values with the downloaded ones — needed once "
         "for data ingested before the 2026-09-22 parser fix, which shifted values "
         "after any repeated point.")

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
        with live_log(log), db_connect(DB_PATH) as con:
            add_entsoe_reports(con, cfg, only=reports, overwrite=overwrite)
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
        with live_log(log), db_connect(DB_PATH) as con:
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
        with live_log(log), db_connect(DB_PATH) as con:
            add_fuel_prices(con, f_start.isoformat(), f_end.isoformat(),
                            series=fuel_pick)
    st.success("Done.")

# ── Energinet balancing markets ────────────────────────────────────────────
st.header("Download balancing markets (Energinet)")
st.caption("No API key needed. Energi Data Service bans bursts, so requests are paced "
           f"{REQUEST_INTERVAL_SEC}s apart — a year of every dataset takes several minutes. "
           "Each dataset has its own table; 15-minute and hourly data never share one. "
           "Imbalance prices and mFRR activation start 2025-03-04.")

eds_pick = st.multiselect(
    "Datasets", list(EDS_DATASETS), default=list(EDS_DATASETS), key="eds_datasets",
    format_func=lambda k: f"{k} → {EDS_DATASETS[k].table}",
)
eds_regions = st.multiselect("Price areas", EDS_REGIONS, default=list(EDS_REGIONS),
                             key="eds_regions")
n_start, n_end = date_window("energinet")

if st.button("Download Energinet", type="primary",
             disabled=n_end <= n_start or not (eds_pick and eds_regions)):
    st.caption("Live log:")
    log = st.empty()
    with st.spinner("Downloading Energinet datasets… (paced, progress streams below)"):
        with live_log(log), db_connect(DB_PATH) as con:
            add_energinet(con, n_start.isoformat(), n_end.isoformat(),
                          datasets=eds_pick, regions=tuple(eds_regions))
    st.success("Done.")
