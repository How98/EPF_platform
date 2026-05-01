"""
DuckDB schema definition and data loader for ENTSOE energy market data.

Reads pre-merged CSVs from data/data_csv_merged/ and loads into DuckDB.
Each CSV already contains all regions with a 'region' column.

Usage:
    python db_loader.py --csv-dir ./data/data_csv_merged --db-path ./data/energy_market.duckdb
"""

import argparse
from pathlib import Path

import duckdb
import pandas as pd


#region schema and variables

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS dim_region (
    region_code   VARCHAR PRIMARY KEY,
    eic_code      VARCHAR,
    country       VARCHAR NOT NULL,
    zone_name     VARCHAR
);

CREATE TABLE IF NOT EXISTS day_ahead_prices (
    timestamp_utc TIMESTAMPTZ NOT NULL,
    region        VARCHAR     NOT NULL REFERENCES dim_region(region_code),
    price_eur_mwh DOUBLE,
    PRIMARY KEY (timestamp_utc, region)
);

CREATE TABLE IF NOT EXISTS day_ahead_load_forecast (
    timestamp_utc TIMESTAMPTZ NOT NULL,
    region        VARCHAR     NOT NULL REFERENCES dim_region(region_code),
    load_mw       DOUBLE,
    PRIMARY KEY (timestamp_utc, region)
);

CREATE TABLE IF NOT EXISTS total_load (
    timestamp_utc TIMESTAMPTZ NOT NULL,
    region        VARCHAR     NOT NULL REFERENCES dim_region(region_code),
    load_mw       DOUBLE,
    PRIMARY KEY (timestamp_utc, region)
);

CREATE TABLE IF NOT EXISTS generation_by_type (
    timestamp_utc            TIMESTAMPTZ NOT NULL,
    region                   VARCHAR     NOT NULL REFERENCES dim_region(region_code),
    biomass                  DOUBLE,
    fossil_brown_coal        DOUBLE,
    fossil_coal_gas          DOUBLE,
    fossil_gas               DOUBLE,
    fossil_hard_coal         DOUBLE,
    fossil_oil               DOUBLE,
    geothermal               DOUBLE,
    hydro_pumped             DOUBLE,
    hydro_river              DOUBLE,
    hydro_reservoir          DOUBLE,
    marine                   DOUBLE,
    nuclear                  DOUBLE,
    other_renewable          DOUBLE,
    solar                    DOUBLE,
    waste                    DOUBLE,
    wind_offshore            DOUBLE,
    wind_onshore             DOUBLE,
    other                    DOUBLE,
    PRIMARY KEY (timestamp_utc, region)
);

CREATE TABLE IF NOT EXISTS day_ahead_solar_wind (
    timestamp_utc TIMESTAMPTZ NOT NULL,
    region        VARCHAR     NOT NULL REFERENCES dim_region(region_code),
    solar         DOUBLE,
    wind_offshore DOUBLE,
    wind_onshore  DOUBLE,
    PRIMARY KEY (timestamp_utc, region)
);

CREATE TABLE IF NOT EXISTS physical_flows (
    timestamp_utc TIMESTAMPTZ NOT NULL,
    from_region   VARCHAR     NOT NULL,
    to_region     VARCHAR     NOT NULL,
    flow_mw       DOUBLE,
    PRIMARY KEY (timestamp_utc, from_region, to_region)
);

CREATE TABLE IF NOT EXISTS scheduled_transmissions (
    timestamp_utc TIMESTAMPTZ NOT NULL,
    from_region   VARCHAR     NOT NULL,
    to_region     VARCHAR     NOT NULL,
    flow_mw       DOUBLE,
    PRIMARY KEY (timestamp_utc, from_region, to_region)
);

CREATE TABLE IF NOT EXISTS forecasted_transfer_capacities (
    timestamp_utc TIMESTAMPTZ NOT NULL,
    from_region   VARCHAR     NOT NULL,
    to_region     VARCHAR     NOT NULL,
    capacity_mw   DOUBLE,
    PRIMARY KEY (timestamp_utc, from_region, to_region)
);

CREATE TABLE IF NOT EXISTS water_reservoirs (
    timestamp_utc TIMESTAMPTZ NOT NULL,
    region        VARCHAR     NOT NULL REFERENCES dim_region(region_code),
    stored_mwh    DOUBLE,
    PRIMARY KEY (timestamp_utc, region)
);

CREATE TABLE IF NOT EXISTS weather_actuals (
    timestamp_utc    TIMESTAMPTZ NOT NULL,
    region           VARCHAR     NOT NULL REFERENCES dim_region(region_code),
    source           VARCHAR     NOT NULL DEFAULT 'ERA5',
    latitude         DOUBLE,
    longitude        DOUBLE,
    wind_speed_100m  DOUBLE,
    wind_speed_10m   DOUBLE,
    ssrd_wm2         DOUBLE,
    temperature_2m   DOUBLE,
    surface_pressure DOUBLE,
    precipitation_mm DOUBLE,
    PRIMARY KEY (timestamp_utc, region, source)
);
"""

REGION_SEED = [
    ("DK1",   "10YDK-1--------W", "DK", "Denmark West"),
    ("DK2",   "10YDK-2--------M", "DK", "Denmark East"),
    ("DE",    "10Y1001A1001A82H", "DE", "Germany/Luxembourg"),
    ("DE_LU", "10Y1001A1001A82H", "DE", "Germany/Luxembourg"),
    ("NO2",   "10YNO-2--------T", "NO", "Norway South"),
    ("NL",    "10YNL----------L", "NL", "Netherlands"),
    ("GB",    "10YGB----------A", "GB", "Great Britain"),
    ("SE3",   "10Y1001A1001A46L", "SE", "Sweden Central"),
    ("SE4",   "10Y1001A1001A47J", "SE", "Sweden South"),
]


#file names in data/data_csv_merged/ mapped to target tables
FILE_TABLE_MAP = {
    "day_ahead_prices_merged.csv":              "day_ahead_prices",
    "day_ahead_forecast_merged.csv":            "day_ahead_load_forecast",
    "total_load_merged.csv":                    "total_load",
    "generation_by_type_merged.csv":            "generation_by_type",
    "day_ahead_solar_wind_merged.csv":          "day_ahead_solar_wind",
    "physical_transsmisions_merged.csv":        "physical_flows",
    "scheduled_transsmisions_merged.csv":       "scheduled_transmissions",
    "Forcasted_transfer_capacities_merged.csv": "forecasted_transfer_capacities",
    "water_reservoirs_merged.csv":              "water_reservoirs",
    "ERA5_2019-2025_merged.csv":                "weather_actuals",
    "OpenMeteo_2019-2025_merged.csv":           "weather_actuals",
}

#possible generation types in ENTSOE documentation, used for column normalization
GENERATION_COLUMNS = [
    "biomass", "fossil_brown_coal", "fossil_coal_gas", "fossil_gas",
    "fossil_hard_coal", "fossil_oil", "geothermal", "hydro_pumped",
    "hydro_river", "hydro_reservoir", "marine", "nuclear",
    "other_renewable", "solar", "waste", "wind_offshore",
    "wind_onshore", "other",
]

#endregion

#region functions to rename columns 

def _normalize_generation(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {}
    for col in df.columns:
        if col in ("region", "timestamp_utc"):
            continue
        clean = col.replace("gen_per_type_", "")
        if clean in GENERATION_COLUMNS:
            col_map[col] = clean
    df = df.rename(columns=col_map)
    for col in GENERATION_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[["timestamp_utc", "region"] + GENERATION_COLUMNS]


def _normalize_prices(df: pd.DataFrame) -> pd.DataFrame:
    non_meta = [c for c in df.columns if c not in ("timestamp_utc", "region")]
    if non_meta:
        df = df.rename(columns={non_meta[0]: "price_eur_mwh"})
    return df[["timestamp_utc", "region", "price_eur_mwh"]]


def _normalize_single_value(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    non_meta = [c for c in df.columns if c not in ("timestamp_utc", "region")]
    if non_meta:
        df = df.rename(columns={non_meta[0]: target_col})
    return df[["timestamp_utc", "region", target_col]]


def _normalize_solar_wind(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {}
    for col in df.columns:
        if col in ("timestamp_utc", "region"):
            continue
        lower = col.lower()
        if "offshore" in lower:
            col_map[col] = "wind_offshore"
        elif "onshore" in lower:
            col_map[col] = "wind_onshore"
        elif "solar" in lower:
            col_map[col] = "solar"
    df = df.rename(columns=col_map)
    for c in ["solar", "wind_offshore", "wind_onshore"]:
        if c not in df.columns:
            df[c] = None
    return df[["timestamp_utc", "region", "solar", "wind_offshore", "wind_onshore"]]


def _normalize_cross_border(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """
    Cross-border CSVs are DK1-centric: 'region' is the counterpart zone.

    """
    has_in  = "phys_flow_in"  in df.columns
    has_out = "phys_flow_out" in df.columns
 
    if has_in or has_out:
        # Shape B — bidirectional. Build two halves and concat.
        halves = []
 
        if has_in:
            inbound = df[["timestamp_utc", "region", "phys_flow_in"]].copy()
            inbound = inbound.dropna(subset=["phys_flow_in"])
            inbound = inbound.rename(
                columns={"region": "from_region", "phys_flow_in": value_col}
            )
            inbound["to_region"] = "DK1"
            halves.append(inbound[["timestamp_utc", "from_region", "to_region", value_col]])
 
        if has_out:
            outbound = df[["timestamp_utc", "region", "phys_flow_out"]].copy()
            outbound = outbound.dropna(subset=["phys_flow_out"])
            outbound = outbound.rename(
                columns={"region": "to_region", "phys_flow_out": value_col}
            )
            outbound["from_region"] = "DK1"
            halves.append(outbound[["timestamp_utc", "from_region", "to_region", value_col]])
 
        return pd.concat(halves, axis=0, ignore_index=True)
 
    # Shape A — legacy single-column. Original behavior preserved verbatim.
    non_meta = [c for c in df.columns if c not in ("timestamp_utc", "region")]
    if non_meta:
        df = df.rename(columns={non_meta[0]: value_col})
    df = df.rename(columns={"region": "from_region"})
    df["to_region"] = "DK1"
    return df[["timestamp_utc", "from_region", "to_region", value_col]]


def _normalize_weather(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Add source column to weather data."""
    df["source"] = source
    return df

NORMALIZERS = {
    "day_ahead_prices":              _normalize_prices,
    "day_ahead_load_forecast":       lambda df: _normalize_single_value(df, "load_mw"),
    "total_load":                    lambda df: _normalize_single_value(df, "load_mw"),
    "generation_by_type":            _normalize_generation,
    "day_ahead_solar_wind":          _normalize_solar_wind,
    "physical_flows":                lambda df: _normalize_cross_border(df, "flow_mw"),
    "scheduled_transmissions":       lambda df: _normalize_cross_border(df, "flow_mw"),
    "forecasted_transfer_capacities": lambda df: _normalize_cross_border(df, "capacity_mw"),
    "water_reservoirs":              lambda df: _normalize_single_value(df, "stored_mwh"),
}

#endregion

#region data resampling by hour if needed (check later to maybe move to separate file)

def resample_to_hourly(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Resample sub-hourly data to hourly (mean) per group if needed."""
    if df.empty or "timestamp_utc" not in df.columns:
        return df

    df = df.set_index("timestamp_utc")
    time_diffs = df.index.to_series().diff().dropna()
    if time_diffs.empty or time_diffs.median() >= pd.Timedelta(hours=1):
        return df.reset_index()

    print(f"    Resampling from ~{time_diffs.median()} to hourly...")
    value_cols = [c for c in df.columns if c not in group_cols]
    groups = []
    for key, group in df.groupby(group_cols):
        resampled = group[value_cols].resample("h").mean()
        if isinstance(key, str):
            resampled[group_cols[0]] = key
        else:
            for col, val in zip(group_cols, key):
                resampled[col] = val
        groups.append(resampled)
    return pd.concat(groups).reset_index()


#endregion

#region db creation and loading

def create_database(db_path: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(db_path))
    con.execute("BEGIN TRANSACTION;")
    for stmt in SCHEMA_SQL.strip().split(";"):
        stmt = stmt.strip()
        if stmt:
            con.execute(stmt + ";")
    con.execute("COMMIT;")
    return con


def seed_regions(con: duckdb.DuckDBPyConnection) -> None:
    for code, eic, country, name in REGION_SEED:
        con.execute(
            """INSERT INTO dim_region (region_code, eic_code, country, zone_name)
               VALUES (?, ?, ?, ?) ON CONFLICT (region_code) DO NOTHING""",
            [code, eic, country, name],
        )


def load_file(con: duckdb.DuckDBPyConnection, filepath: Path) -> int:
    """Load a single merged CSV into its target table. Returns row count."""
    table_name = FILE_TABLE_MAP.get(filepath.name)
    if table_name is None:
        print(f"  Skipping unmapped file: {filepath.name}")
        return 0

    print(f"  {filepath.name} -> {table_name}")
    df = pd.read_csv(filepath, parse_dates=["timestamp_utc"])
    # Ensure timestamp is timezone-aware in UTC
    if df['timestamp_utc'].dt.tz is None:
        df['timestamp_utc'] = df['timestamp_utc'].dt.tz_localize('UTC')

    normalizer = NORMALIZERS.get(table_name)
    if normalizer:
        df = normalizer(df)

    # Inject source column for weather_actuals based on filename
    # has to be done here since the normailizer is shared between two different weather sources
    if table_name == "weather_actuals":
        if "source" not in df.columns:
            if "ERA5" in filepath.name:
                df["source"] = "ERA5"
            elif "OpenMeteo" in filepath.name:
                df["source"] = "OpenMeteo"
            else:
                df["source"] = "unknown"

    is_cross_border = table_name in (
        "physical_flows", "scheduled_transmissions", "forecasted_transfer_capacities"
    )
    group_cols = ["from_region", "to_region"] if is_cross_border else ["region"]
    
    #! Avoid to resample data hourly until evaluating the impact 
    # df = resample_to_hourly(df, group_cols)

    dedup_cols = ["timestamp_utc"] + group_cols
    if table_name == "weather_actuals" and "source" in df.columns:
        dedup_cols.append("source")
    df = df.drop_duplicates(subset=dedup_cols, keep="last")

    #need to change the delete strategy for weather_actuals since there are two sources in the same table
    if table_name == "weather_actuals" and "source" in df.columns:
        source_val = df["source"].iloc[0]
        con.execute(f"DELETE FROM {table_name} WHERE source = ?;", [source_val])
    else:
        con.execute(f"DELETE FROM {table_name};")
    con.register("_staging", df)
    cols = ", ".join(df.columns)
    con.execute(f"INSERT INTO {table_name} ({cols}) SELECT {cols} FROM _staging;")
    con.unregister("_staging")

    row_count = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    print(f"    {row_count:,} rows")
    return row_count

#endregion

#region data validation

def validate_database(con: duckdb.DuckDBPyConnection) -> list[str]:
    warnings = []
    region_tables = [
        "day_ahead_prices", "day_ahead_load_forecast", "total_load",
        "generation_by_type", "day_ahead_solar_wind", "water_reservoirs",
        "weather_actuals",
    ]
    for table in region_tables:
        count = con.execute(f"""
            SELECT COUNT(DISTINCT region) FROM {table}
            WHERE region NOT IN (SELECT region_code FROM dim_region)
        """).fetchone()[0]
        if count > 0:
            warnings.append(f"{table}: {count} unknown region(s)")

    for table in ["day_ahead_load_forecast", "total_load"]:
        neg = con.execute(f"SELECT COUNT(*) FROM {table} WHERE load_mw < 0").fetchone()[0]
        if neg > 0:
            warnings.append(f"{table}: {neg} negative load values")

    print("\n── Database summary ──")
    all_tables = ["dim_region"] + region_tables + [
        "physical_flows", "scheduled_transmissions", "forecasted_transfer_capacities",
    ]
    for table in all_tables:
        count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table:40s} {count:>10,} rows")
    return warnings

#endregion

#region database builder function 

def build_database(csv_dir: Path, db_path: Path, extra_dirs: list[Path] = None) -> None:
    print(f"Database: {db_path}")
    print(f"CSV source: {csv_dir}\n")

    con = create_database(db_path)
    seed_regions(con)

    total = 0
    for csv_file in sorted(csv_dir.glob("*_merged.csv")):
        total += load_file(con, csv_file)

    if extra_dirs:
        for extra_dir in extra_dirs:
            print(f"\nProcessing extra CSVs from: {extra_dir}")
            for csv_file in sorted(extra_dir.glob("*_merged.csv")):
                total += load_file(con, csv_file)

    warnings = validate_database(con)
    if warnings:
        print("\n── Warnings ──")
        for w in warnings:
            print(f"  ! {w}")
    else:
        print("\n  All checks passed.")

    print(f"\nTotal: {total:,} rows")
    con.close()

#endregion