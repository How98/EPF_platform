"""DuckDB schema and loader for the ENTSO-E / Open-Meteo energy market database.

Lifecycle: create_database / empty_database / delete_database.
Ingest: add_entsoe_reports / add_weather / add_fuel_prices / add_energinet
(DataFrames in, no CSV files).
"""

from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path

import duckdb
import pandas as pd

from epf.data.entsoe import (
    ReportConfig,
    download_all_reports,
    download_zone_report,
    download_border_report,
    ZONE_REPORTS,
    BORDER_REPORTS,
)
from epf.data.weather import WEATHER_COLUMNS, download_all_weather
from epf.data.fuel import FUEL_COLUMNS, download_fuel_prices
from epf.data.energinet import EDS_DATASETS, EDS_REGIONS, download_energinet

LOG = logging.getLogger(__name__)

__all__ = [
    "connect",
    "create_database",
    "delete_database",
    "empty_database",
    "seed_regions",
    "add_entsoe_reports",
    "add_weather",
    "add_fuel_prices",
    "add_energinet",
    "DATA_TABLES",
]


REGION_SEED = [
    ("DK1",   "10YDK-1--------W", "DK", "Denmark West"),
    ("DK2",   "10YDK-2--------M", "DK", "Denmark East"),
    ("DE_LU", "10Y1001A1001A82H", "DE", "Germany/Luxembourg"),
    ("NO2",   "10YNO-2--------T", "NO", "Norway South"),
    ("NL",    "10YNL----------L", "NL", "Netherlands"),
    ("GB",    "10YGB----------A", "GB", "Great Britain"),
    ("SE3",   "10Y1001A1001A46L", "SE", "Sweden Central"),
    ("SE4",   "10Y1001A1001A47J", "SE", "Sweden South"),
]

GENERATION_COLUMNS = [
    "biomass", "fossil_brown_coal", "fossil_coal_gas", "fossil_gas",
    "fossil_hard_coal", "fossil_oil", "geothermal", "hydro_pumped",
    "hydro_river", "hydro_reservoir", "marine", "nuclear",
    "other_renewable", "solar", "waste", "wind_offshore",
    "wind_onshore", "other",
]
# A84 activated balancing energy prices (15 min), up/down per reserve product.
BALANCING_COLUMNS = ["afrr_up_eur_mwh", "afrr_down_eur_mwh", "mfrr_up_eur_mwh", "mfrr_down_eur_mwh"]

# Zone tables: one row per (timestamp_utc, region), these DOUBLE columns. The
# Energinet balancing datasets get one table each, from the column maps in
# epf.data.energinet, so 15-minute and hourly datasets never share a table.
ZONE_TABLES: dict[str, list[str]] = {
    "day_ahead_prices": ["price_eur_mwh"],
    "day_ahead_load_forecast": ["load_mw"],
    "total_load": ["load_mw"],
    "generation_by_type": GENERATION_COLUMNS,
    "day_ahead_solar_wind": ["solar", "wind_offshore", "wind_onshore"],
    "water_reservoirs": ["stored_mwh"],
    "balancing_energy_prices": BALANCING_COLUMNS,
    **{ds.table: list(ds.columns.values()) for ds in EDS_DATASETS.values()},
}
# Border tables: one row per (timestamp_utc, from_region, to_region), one DOUBLE column.
BORDER_TABLES = {
    "physical_flows": "flow_mw",
    "scheduled_transmissions": "flow_mw",
    "forecasted_transfer_capacities": "capacity_mw",
}
# Same schema twice: weather_forecast = archived model runs, weather_actuals = ERA5.
WEATHER_TABLES = {"forecast": "weather_forecast", "actuals": "weather_actuals"}

_REGION_FK = "VARCHAR     NOT NULL REFERENCES dim_region(region_code)"


def _zone_table_sql(table: str, columns: list[str]) -> str:
    cols = "".join(f"    {c:<26} DOUBLE,\n" for c in columns)
    return f"""
CREATE TABLE IF NOT EXISTS {table} (
    timestamp_utc TIMESTAMPTZ NOT NULL,
    region        {_REGION_FK},
{cols}    PRIMARY KEY (timestamp_utc, region)
);"""


def _border_table_sql(table: str, column: str) -> str:
    return f"""
CREATE TABLE IF NOT EXISTS {table} (
    timestamp_utc TIMESTAMPTZ NOT NULL,
    from_region   {_REGION_FK},
    to_region     {_REGION_FK},
    {column:<13} DOUBLE,
    PRIMARY KEY (timestamp_utc, from_region, to_region)
);"""


def _weather_table_sql(table: str) -> str:
    return f"""
CREATE TABLE IF NOT EXISTS {table} (
    timestamp_utc    TIMESTAMPTZ NOT NULL,
    region           {_REGION_FK},
    point            VARCHAR     NOT NULL,
    latitude         DOUBLE,
    longitude        DOUBLE,
    wind_speed_120m  DOUBLE,
    wind_speed_10m   DOUBLE,
    ssrd_wm2         DOUBLE,
    temperature_2m   DOUBLE,
    surface_pressure DOUBLE,
    precipitation_mm DOUBLE,
    PRIMARY KEY (timestamp_utc, region, point)
);"""


SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS dim_region (
    region_code   VARCHAR PRIMARY KEY,
    eic_code      VARCHAR,
    country       VARCHAR NOT NULL,
    zone_name     VARCHAR
);

-- Any A44 series other than sequence 1, stored as published. DE_LU carries a
-- second (15-minute) auction as sequence 2 alongside the day-ahead price.
CREATE TABLE IF NOT EXISTS day_ahead_prices_other_sequences (
    timestamp_utc TIMESTAMPTZ NOT NULL,
    region        {_REGION_FK},
    sequence      INTEGER     NOT NULL,
    price_eur_mwh DOUBLE,
    PRIMARY KEY (timestamp_utc, region, sequence)
);

-- EU-wide daily series (TTF gas, EUA carbon): no region key.
CREATE TABLE IF NOT EXISTS fuel_prices (
    timestamp_utc TIMESTAMPTZ NOT NULL,
    series        VARCHAR     NOT NULL,
    price_eur     DOUBLE,
    PRIMARY KEY (timestamp_utc, series)
);
""" + "".join(
    [_zone_table_sql(t, c) for t, c in ZONE_TABLES.items()]
    + [_border_table_sql(t, c) for t, c in BORDER_TABLES.items()]
    + [_weather_table_sql(t) for t in WEATHER_TABLES.values()])

# Every table that holds downloaded data (i.e. everything except the dim_region seed).
DATA_TABLES = [*ZONE_TABLES, "day_ahead_prices_other_sequences", *BORDER_TABLES,
               *WEATHER_TABLES.values(), "fuel_prices"]


# DuckDB sizes its threads and buffer pool from the host, not the container's limits.
# Every open in the process must pass the same config (DuckDB rejects a mismatch),
# so all of them go through connect().
DUCKDB_CONFIG = {k: v for k, v in {
    "threads": os.environ.get("EPF_DUCKDB_THREADS"),
    "memory_limit": os.environ.get("EPF_DUCKDB_MEMORY_LIMIT"),
}.items() if v}


def connect(db_path: Path | str) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(db_path), config=DUCKDB_CONFIG)


def create_database(db_path: Path | str) -> duckdb.DuckDBPyConnection:
    """Open (creating if needed) the DB, apply the schema, and seed dim_region."""
    con = connect(db_path)
    apply_schema(con)
    return con


def apply_schema(con: duckdb.DuckDBPyConnection) -> None:
    """Create every table a DB lacks (all CREATE IF NOT EXISTS) and seed dim_region.
    Run once per process at its entry point (run.py's boot, the job CLIs, the Data
    Manager), so a DB that predates a table gains it before anything writes."""
    con.execute(SCHEMA_SQL)
    seed_regions(con)


def seed_regions(con: duckdb.DuckDBPyConnection) -> None:
    con.executemany(
        """INSERT INTO dim_region (region_code, eic_code, country, zone_name)
           VALUES (?, ?, ?, ?) ON CONFLICT (region_code) DO NOTHING""",
        [list(row) for row in REGION_SEED],
    )


def empty_database(con: duckdb.DuckDBPyConnection) -> None:
    """Delete all downloaded rows but keep the schema and the region seed."""
    for table in DATA_TABLES:
        con.execute(f"DELETE FROM {table};")
    print(f"Emptied {len(DATA_TABLES)} data table(s).")


def delete_database(db_path: Path | str) -> None:
    """Remove the DuckDB file (and its WAL sidecar) from disk."""
    p = Path(db_path)
    for target in (p, p.with_suffix(p.suffix + ".wal")):
        if target.exists():
            target.unlink()
            print(f"Deleted {target}")


_META = ["timestamp_utc", "region"]


_SEQ = re.compile(r"_seq(\d+)$")   # entsoe._build_column_name tags sequences != 1


def _norm_single(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Zone report with a single value column -> [timestamp, region, target].
    Sequence 1 only; other sequences are never merged into it."""
    values = [c for c in df.columns if c not in _META and not _SEQ.search(c)]
    if values:
        df = df.rename(columns={values[0]: target})
    return df[["timestamp_utc", "region", target]]


def _norm_generation(df: pd.DataFrame) -> pd.DataFrame:
    """A75 columns like 'gen_per_type_fossil_gas_actual' -> canonical generation columns."""
    col_map = {}
    for col in df.columns:
        if col in _META:
            continue
        clean = col.replace("gen_per_type_", "")
        for suffix in ("_actual", "_da_forecast", "_intraday"):
            if clean.endswith(suffix):
                clean = clean[: -len(suffix)]
        if clean in GENERATION_COLUMNS:
            col_map[col] = clean
    df = df.rename(columns=col_map)
    for col in GENERATION_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[["timestamp_utc", "region"] + GENERATION_COLUMNS]


def _norm_solar_wind(df: pd.DataFrame) -> pd.DataFrame:
    """A69 columns -> solar / wind_offshore / wind_onshore (offshore/onshore checked first)."""
    col_map = {}
    for col in df.columns:
        if col in _META:
            continue
        low = col.lower()
        if "offshore" in low:
            col_map[col] = "wind_offshore"
        elif "onshore" in low:
            col_map[col] = "wind_onshore"
        elif "solar" in low:
            col_map[col] = "solar"
    df = df.rename(columns=col_map)
    cols = ZONE_TABLES["day_ahead_solar_wind"]
    for col in cols:
        if col not in df.columns:
            df[col] = None
    return df[_META + cols]


def _norm_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Sequence-1 prices. A point the series does not publish is not a row: an
    hourly series joined onto a 15-minute one reads NaN at :15/:30/:45, and those
    NULL rows would make the view take a native hourly price for an incomplete hour."""
    return _norm_single(df, "price_eur_mwh").dropna(subset=["price_eur_mwh"])


def _norm_other_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """Sequence >= 2 price columns -> long [timestamp, region, sequence, price]."""
    cols = {c: int(m[1]) for c in df.columns if (m := _SEQ.search(c))}
    if not cols:
        return pd.DataFrame()
    long = df.melt(id_vars=_META, value_vars=list(cols), var_name="sequence",
                   value_name="price_eur_mwh").dropna(subset=["price_eur_mwh"])
    long["sequence"] = long["sequence"].map(cols)
    return long[_META + ["sequence", "price_eur_mwh"]]


def _norm_balancing(df: pd.DataFrame) -> pd.DataFrame:
    """A84 columns like 'balancing_price_mfrr_up_activation_Price.amount' ->
    <reserve>_<direction>_eur_mwh. FCR/RR series, where a zone publishes them, are dropped."""
    df = df.rename(columns={c: f"{m[1]}_{m[2]}_eur_mwh" for c in df.columns
                            if (m := re.search(r"_(afrr|mfrr)_(up|down)_", c))})
    for col in BALANCING_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[_META + BALANCING_COLUMNS]


def _norm_border(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Border reports already arrive tidy; just select the expected columns."""
    return df[["timestamp_utc", "from_region", "to_region", value_col]]


# report name (== table name) -> (normalizer, primary-key columns for dedup)
REPORT_SPECS = {
    "day_ahead_prices":               (_norm_prices,                               ["timestamp_utc", "region"]),
    "day_ahead_load_forecast":        (lambda d: _norm_single(d, "load_mw"),       ["timestamp_utc", "region"]),
    "total_load":                     (lambda d: _norm_single(d, "load_mw"),       ["timestamp_utc", "region"]),
    "generation_by_type":             (_norm_generation,                           ["timestamp_utc", "region"]),
    "day_ahead_solar_wind":           (_norm_solar_wind,                           ["timestamp_utc", "region"]),
    "water_reservoirs":               (lambda d: _norm_single(d, "stored_mwh"),    ["timestamp_utc", "region"]),
    "balancing_energy_prices":        (_norm_balancing,                            ["timestamp_utc", "region"]),
    "physical_flows":                 (lambda d: _norm_border(d, "flow_mw"),       ["timestamp_utc", "from_region", "to_region"]),
    "scheduled_transmissions":        (lambda d: _norm_border(d, "flow_mw"),       ["timestamp_utc", "from_region", "to_region"]),
    "forecasted_transfer_capacities": (lambda d: _norm_border(d, "capacity_mw"),   ["timestamp_utc", "from_region", "to_region"]),
}


# One writer at a time inside this process (run.py: the daily job, the price top-up
# and the quarter-hourly imbalance job share one DuckDB file). Taken around each
# write, not around a whole refresh: the daily ENTSO-E download holds its
# connection ~10 min, and the quarter job must not wait on network time.
# Reentrant, so a caller may hold it around a batch of writes.
WRITE_LOCK = threading.RLock()


def insert_df(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame,
               pk_cols: list[str], overwrite: bool = False) -> int:
    """Insert a DataFrame; on PK conflict keep existing non-null values and only
    backfill NULLs (COALESCE). overwrite=True flips the precedence: an incoming
    non-null value replaces the stored one (a NULL still never erases data) —
    the repair path for rows ingested wrong. Returns net rows added."""
    if df.empty:
        return 0
    df = df.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.drop_duplicates(subset=pk_cols, keep="last")

    cols = list(df.columns)
    value_cols = [c for c in cols if c not in pk_cols]
    conflict = ", ".join(pk_cols)
    if value_cols:
        first, second = ("EXCLUDED", table) if overwrite else (table, "EXCLUDED")
        set_clause = ", ".join(f"{c} = COALESCE({first}.{c}, {second}.{c})" for c in value_cols)
        on_conflict = f"ON CONFLICT ({conflict}) DO UPDATE SET {set_clause}"
    else:
        on_conflict = f"ON CONFLICT ({conflict}) DO NOTHING"

    col_list = ", ".join(cols)
    with WRITE_LOCK:
        before = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        con.register("_staging", df)
        con.execute(f"INSERT INTO {table} ({col_list}) SELECT {col_list} FROM _staging {on_conflict};")
        con.unregister("_staging")
        after = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    return after - before


def add_entsoe_reports(con: duckdb.DuckDBPyConnection,
                       config: ReportConfig | None = None,
                       reports: dict[str, pd.DataFrame] | None = None,
                       only: list[str] | None = None,
                       overwrite: bool = False) -> int:
    """Download ENTSO-E reports and insert them. `only` restricts to specific
    report names; `reports` supplies pre-downloaded frames instead of the API.
    overwrite=True replaces stored values with the downloaded ones — needed to
    repair rows ingested before the A03 parser fix (2026-09-22), which the
    default fill-missing upsert would keep."""
    if reports is None:
        if config is None:
            raise ValueError("Provide either a ReportConfig or a pre-downloaded reports dict.")
        if only is None:
            reports = download_all_reports(config)
        else:
            reports = {}
            for name in only:
                LOG.debug("=== %s ===", name)
                if name in ZONE_REPORTS:
                    reports[name] = download_zone_report(name, config)
                elif name in BORDER_REPORTS:
                    reports[name] = download_border_report(name, config)
                else:
                    raise ValueError(f"Unknown report name: {name!r}")
    elif only is not None:
        reports = {k: v for k, v in reports.items() if k in only}

    total = 0
    for name, df in reports.items():
        normalizer, pk_cols = REPORT_SPECS[name]
        ndf = normalizer(df) if not df.empty else df
        added = insert_df(con, name, ndf, pk_cols, overwrite=overwrite)
        LOG.debug("%-32s +%s rows", name, f"{added:,}")
        total += added
        if name == "day_ahead_prices" and not df.empty:
            other = "day_ahead_prices_other_sequences"
            added = insert_df(con, other, _norm_other_sequences(df),
                               ["timestamp_utc", "region", "sequence"], overwrite=overwrite)
            LOG.debug("%-32s +%s rows", other, f"{added:,}")
            total += added
    return total


def replace_day_ahead_prices(con: duckdb.DuckDBPyConnection, fresh: pd.DataFrame) -> None:
    """Replace each zone's stored prices with `fresh` (a tagged A44 parse) on the UTC
    days it covers: rows the source does not publish are deleted, the rest upserted
    with overwrite. Days absent from `fresh` (a failed chunk) are never touched.
    The repair for DBs ingested before sequences were kept apart (2026-09-24)."""
    con.execute("SET TimeZone = 'UTC'")
    for zone, df in fresh.groupby("region"):
        con.execute("BEGIN")  # delete + re-insert land together or not at all
        try:
            _replace_zone_prices(con, zone, df)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise


def _replace_zone_prices(con: duckdb.DuckDBPyConnection, zone: str, df: pd.DataFrame) -> None:
    """One zone of replace_day_ahead_prices, inside the caller's transaction."""
    # What the source publishes, split exactly as the ingest splits it.
    for table, keep, keys in (
        ("day_ahead_prices", _norm_prices(df), "timestamp_utc"),
        ("day_ahead_prices_other_sequences", _norm_other_sequences(df), "timestamp_utc, sequence"),
    ):
        con.register("_days", pd.DataFrame({"d": pd.to_datetime(df["timestamp_utc"], utc=True)
                                            .dt.floor("D").unique()}))
        con.register("_keep", keep if not keep.empty else
                     pd.DataFrame(columns=["timestamp_utc", "sequence"]).astype(
                         {"timestamp_utc": "datetime64[ns, UTC]", "sequence": "int64"}))
        n = con.execute(f"""
            DELETE FROM {table}
            WHERE region = ?
              AND date_trunc('day', timestamp_utc) IN (SELECT d FROM _days)
              AND ({keys}) NOT IN (SELECT {keys} FROM _keep)""", [zone]).fetchone()[0]
        con.unregister("_days")
        con.unregister("_keep")
        LOG.debug("%s %s: removed %s rows the source does not publish", zone, table, f"{n:,}")
    add_entsoe_reports(con, reports={"day_ahead_prices": df}, overwrite=True)


def add_weather(con: duckdb.DuckDBPyConnection,
                start_date: str | None = None, end_date: str | None = None,
                weather_df: pd.DataFrame | None = None,
                source: str = "forecast", **download_kwargs) -> int:
    """Download Open-Meteo weather (or use a pre-downloaded `weather_df`) and insert it.

    source="forecast" → historical-forecast API into weather_forecast;
    source="actuals"  → ERA5 archive API into weather_actuals.
    """
    table = WEATHER_TABLES[source]
    if weather_df is None:
        if start_date is None or end_date is None:
            raise ValueError("Provide start_date/end_date or a pre-downloaded weather_df.")
        weather_df = download_all_weather(start_date, end_date, source=source, **download_kwargs)

    added = insert_df(con, table, weather_df[WEATHER_COLUMNS],
                       ["timestamp_utc", "region", "point"])
    LOG.debug("%-32s +%s rows", table, f"{added:,}")
    return added


def add_fuel_prices(con: duckdb.DuckDBPyConnection,
                    start_date: str | None = None, end_date: str | None = None,
                    fuel_df: pd.DataFrame | None = None,
                    series: list[str] | None = None) -> int:
    """Download daily fuel/carbon prices from Yahoo Finance (or use a
    pre-downloaded `fuel_df`) and insert them. `end_date` is exclusive."""
    if fuel_df is None:
        if start_date is None or end_date is None:
            raise ValueError("Provide start_date/end_date or a pre-downloaded fuel_df.")
        fuel_df = download_fuel_prices(start_date, end_date, series=series)

    added = insert_df(con, "fuel_prices", fuel_df[FUEL_COLUMNS],
                       ["timestamp_utc", "series"])
    LOG.debug("%-32s +%s rows", "fuel_prices", f"{added:,}")
    return added


def add_energinet(con: duckdb.DuckDBPyConnection,
                  start_date: str | None = None, end_date: str | None = None,
                  frames: dict[str, pd.DataFrame] | None = None,
                  datasets: list[str] | None = None,
                  regions: tuple[str, ...] = EDS_REGIONS) -> int:
    """Download Energinet balancing datasets (or use pre-downloaded `frames`,
    {dataset name: tidy DataFrame}) and insert each into its own table.
    `end_date` is exclusive."""
    if frames is None:
        if start_date is None or end_date is None:
            raise ValueError("Provide start_date/end_date or pre-downloaded frames.")
        frames = download_energinet(start_date, end_date, datasets=datasets, regions=regions)

    total = 0
    for name, df in frames.items():
        table = EDS_DATASETS[name].table
        added = insert_df(con, table, df, ["timestamp_utc", "region"])
        LOG.debug("%-32s +%s rows", table, f"{added:,}")
        total += added
    return total
