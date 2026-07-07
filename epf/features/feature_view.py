"""STALE — pre-rework feature view. Still targets the old ENTSOE.db and the
single weather_actuals-with-source-column design; must be rewritten against
the new energy.duckdb two-table weather split before models can run."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Final
import duckdb
import holidays
import pandas as pd

# region: constants
DEFAULT_DB_PATH: Final[Path] = Path("data/database/ENTSOE.db") #using class final to make it immutable
DEFAULT_TARGET_REGION: Final[str] = "DK1"
LOAD_FORECAST_ZONES: Final[tuple[str, ...]] = ("DK1", "DK2", "DE_LU", "NO2", "NL", "SE3")
WEATHER_SOURCE_CUTOFF: Final[str] = "2022-11-24 00:00:00+00:00" # timestamp when the data switches from ERA5 proxy to Open-Meteo
CROSS_BORDER_NEIGHBORS: Final[tuple[str, ...]] = ("DK2", "DE_LU", "NO2", "NL", "SE3")
# ENTSOE scheduled transmissions to DK1: dropped NL (57% null after
# forward-fill) and NO2 (57% null) — publication-driven missingness
SCHED_FLOW_NEIGHBORS: Final[tuple[str, ...]] = ("DK2", "DE_LU")

# ENTSOE NTC publication for DK1 is too sparse to be useful: DE-LU has
# only ~24% coverage in 2019-2024 and gaps span months at a time.
NTC_NEIGHBORS: Final[tuple[str, ...]] = ()
WEATHER_ZONES: Final[tuple[str, ...]] = ("DK1", "DK2", "DE_LU", "NO2", "NL", "SE3")
#full ENTSOE options
GENERATION_COLUMNS_ALL: Final[tuple[str, ...]] = (
    "biomass", "fossil_brown_coal", "fossil_coal_gas", "fossil_gas",
    "fossil_hard_coal", "fossil_oil", "geothermal", "hydro_pumped",
    "hydro_river", "hydro_reservoir", "marine", "nuclear",
    "other_renewable", "solar", "waste", "wind_offshore",
    "wind_onshore", "other",
)

# Per-zone generation columns to expose in the view.
GENERATION_COLUMNS_BY_ZONE: Final[dict[str, tuple[str, ...]]] = {
    "DK1": (
        "biomass", "fossil_gas", "fossil_hard_coal", "fossil_oil",
        "hydro_river", "other_renewable", "solar", "waste",
        "wind_offshore", "wind_onshore",
    ),
    "DE_LU": (
        "biomass", "fossil_brown_coal", "fossil_gas", "fossil_hard_coal",
        "fossil_oil", "geothermal", "hydro_pumped", "hydro_river",
        "hydro_reservoir", "nuclear", "other_renewable", "solar",
        "waste", "wind_offshore", "wind_onshore",
    ),
    "NO2": (
        "hydro_pumped", "hydro_river", "hydro_reservoir",
        "waste", "wind_onshore",
    ),
}

# Generation columns that report nulls when the actual value is zero
GEN_COLS_COALESCE_ZERO: Final[frozenset[str]] = frozenset({
    "solar",         # null at night
    "fossil_oil",    # null when no peaker plants running
    "nuclear",       # null post-shutdown for DE-LU after April 2023
    "hydro_pumped",  # null during pumping/idle phases
    "hydro_river",   # null during low-flow periods (drought, freeze)
    "waste",         # null when plant offline for maintenance
})
VIEW_NAME: Final[str] = "vw_dk1_hourly_features"
# endregion

# region: config
@dataclass(frozen=True)
class FeatureViewConfig:
    db_path: Path = DEFAULT_DB_PATH
    target_region: str = DEFAULT_TARGET_REGION
    materialize: bool = True #true for CREATE TABLE, False for CREATE VIEW
    holiday_country: str = "DK" #holiday calendar for the target region
# endregion

# region: SQL builders
def _safe_col(region: str) -> str:
    """Region codes like 'DE-LU' need sanitization for column names."""
    return region.replace("-", "_").lower()

def _build_sql(config: FeatureViewConfig) -> str:
    """
    Assemble the CREATE TABLE/VIEW DDL. Uses CTEs so the join chain is
    readable and DuckDB's optimizer can push filters through cleanly.
    """
    ddl_kind = "CREATE OR REPLACE TABLE" if config.materialize else "CREATE OR REPLACE VIEW"
    target = config.target_region

    # Cross-border value columns expand into one column per neighbor.
    cb_flow_cols = ",\n            ".join(
    f"COALESCE(MAX(CASE WHEN from_region = '{n}' AND to_region = '{target}' "
    f"THEN flow_mw END), 0) "
    f"- COALESCE(MAX(CASE WHEN from_region = '{target}' AND to_region = '{n}' "
    f"THEN flow_mw END), 0) "
    f"AS net_flow_{_safe_col(n)}"
    for n in CROSS_BORDER_NEIGHBORS
    )
    cb_sched_cols = ",\n            ".join(
        f"MAX(CASE WHEN st.from_region = '{n}' THEN st.flow_mw END) "
        f"AS sched_from_{_safe_col(n)}"
        for n in SCHED_FLOW_NEIGHBORS
    )
    cb_ntc_cols = ",\n            ".join(
        f"MAX(CASE WHEN ftc.from_region = '{n}' THEN ftc.capacity_mw END) "
        f"AS ntc_from_{_safe_col(n)}"
        for n in NTC_NEIGHBORS
    )
    # Forward-fill column expressions: fall back to the most recent
    # non-null value within a 24-row window (≈24h on hourly data).
    cb_sched_ffill_cols = ",\n            ".join(
        f"COALESCE(sched_from_{_safe_col(n)}, "
        f"LAST_VALUE(sched_from_{_safe_col(n)} IGNORE NULLS) OVER ("
        f"ORDER BY timestamp_utc ROWS BETWEEN 24 PRECEDING AND CURRENT ROW"
        f")) AS sched_from_{_safe_col(n)}"
        for n in SCHED_FLOW_NEIGHBORS
    )
    cb_ntc_ffill_cols = ",\n            ".join(
        f"COALESCE(ntc_from_{_safe_col(n)}, "
        f"LAST_VALUE(ntc_from_{_safe_col(n)} IGNORE NULLS) OVER ("
        f"ORDER BY timestamp_utc ROWS BETWEEN 24 PRECEDING AND CURRENT ROW"
        f")) AS ntc_from_{_safe_col(n)}"
        for n in NTC_NEIGHBORS
    )

    def _gen_cols_for_zone(zone: str) -> str:
        """Build SELECT fragment for one zone's generation columns."""
        cols = GENERATION_COLUMNS_BY_ZONE[zone]
        safe_zone = _safe_col(zone)
        return ",\n            ".join(
            f"COALESCE({c}, 0) AS gen_{safe_zone}_{c}" if c in GEN_COLS_COALESCE_ZERO
            else f"{c} AS gen_{safe_zone}_{c}"
            for c in cols
        )

    dk1_gen_cols   = _gen_cols_for_zone("DK1")
    de_lu_gen_cols = _gen_cols_for_zone("DE_LU")
    no2_gen_cols   = _gen_cols_for_zone("NO2")

    # Solar forecast nulls at night carry the same semantics as generation
    res_pivot_cols = ",\n            ".join(
        clause
        for z in WEATHER_ZONES
        for clause in (
            f"COALESCE(MAX(CASE WHEN region = '{z}' THEN solar END), 0) "
            f"AS rf_solar_mw_{_safe_col(z)}",
            f"MAX(CASE WHEN region = '{z}' THEN wind_offshore END) "
            f"AS rf_wind_offshore_mw_{_safe_col(z)}",
            f"MAX(CASE WHEN region = '{z}' THEN wind_onshore END) "
            f"AS rf_wind_onshore_mw_{_safe_col(z)}",
        )
    )
    res_zones_filter = ", ".join(f"'{z}'" for z in WEATHER_ZONES)
     
    wx_vars = (
        ("temperature_2m",   "wx_temperature_2m_c"),
        ("wind_speed_10m",   "wx_wind_speed_10m_ms"),
        ("wind_speed_100m",  "wx_wind_speed_100m_ms"),
        ("ssrd_wm2",         "wx_ssrd_wm2"),
        ("surface_pressure", "wx_surface_pressure_hpa"),
        ("precipitation_mm", "wx_precipitation_mm"),
    )
    wx_pivot_cols = ",\n            ".join(
        f"MAX(CASE WHEN region = '{z}' THEN {src} END) "
        f"AS {dst}_{_safe_col(z)}"
        for z in WEATHER_ZONES
        for src, dst in wx_vars
    )
    load_fc_pivot_cols = ",\n            ".join(
        f"MAX(CASE WHEN region = '{z}' THEN load_mw END) "
        f"AS {_safe_col(z)}_load_forecast_mw"
        for z in LOAD_FORECAST_ZONES
    )
    load_fc_zones_filter = ", ".join(f"'{z}'" for z in LOAD_FORECAST_ZONES)

    # NTC CTEs are only emitted if any NTC neighbors are configured.
    if NTC_NEIGHBORS:
        ntc_ctes = f""",
        cb_ntc_raw AS (
            SELECT
                ftc.timestamp_utc,
                {cb_ntc_cols}
            FROM forecasted_transfer_capacities ftc
            WHERE ftc.to_region = '{target}'
            AND EXTRACT(MINUTE FROM ftc.timestamp_utc) = 0
            GROUP BY ftc.timestamp_utc
        ),
        cb_ntc AS (
            SELECT
                timestamp_utc,
                {cb_ntc_ffill_cols}
            FROM cb_ntc_raw
        )"""
        ntc_select = "        cn.* EXCLUDE (timestamp_utc),"
        ntc_join   = "    LEFT JOIN cb_ntc          cn  USING (timestamp_utc)"
    else:
        ntc_ctes   = ""
        ntc_select = ""
        ntc_join   = ""

    sql = f"""
    {ddl_kind} {VIEW_NAME} AS
    WITH
    -- 1. Hourly target spine: every UTC hour where DK1 has a price
    spine AS (
    SELECT timestamp_utc
    FROM day_ahead_prices
    WHERE region = '{target}'
      AND EXTRACT(MINUTE FROM timestamp_utc) = 0
    ),
 
    -- 2. DK1 single-region facts
    dk1_price AS (
        SELECT timestamp_utc, price_eur_mwh AS dk1_price_eur_mwh
        FROM day_ahead_prices
        WHERE region = '{target}'
          AND EXTRACT(MINUTE FROM timestamp_utc) = 0
    ),
    load_fc_wide AS (
        SELECT
            timestamp_utc,
            {load_fc_pivot_cols}
        FROM day_ahead_load_forecast
        WHERE region IN ({load_fc_zones_filter})
          AND EXTRACT(MINUTE FROM timestamp_utc) = 0
        GROUP BY timestamp_utc
    ),
    dk1_load_actual AS (
        SELECT timestamp_utc, load_mw AS dk1_load_actual_mw
        FROM total_load
        WHERE region = '{target}'
            AND EXTRACT(MINUTE FROM timestamp_utc) = 0
    ),
    dk1_gen AS (
        SELECT
            timestamp_utc,
            {dk1_gen_cols}
        FROM generation_by_type
        WHERE region = '{target}'
          AND EXTRACT(MINUTE FROM timestamp_utc) = 0
    ),
    de_lu_gen AS (
        SELECT
            timestamp_utc,
            {de_lu_gen_cols}
        FROM generation_by_type
        WHERE region = 'DE_LU'
          AND EXTRACT(MINUTE FROM timestamp_utc) = 0
    ),
    no2_gen AS (
        SELECT
            timestamp_utc,
            {no2_gen_cols}
        FROM generation_by_type
        WHERE region = 'NO2'
          AND EXTRACT(MINUTE FROM timestamp_utc) = 0
    ),
 
    -- 3. Cross-border facts pivoted DK1-as-destination → wide
    cb_flows AS (
    SELECT
        timestamp_utc,
        {cb_flow_cols}
    FROM physical_flows
    WHERE '{target}' IN (from_region, to_region)
      AND EXTRACT(MINUTE FROM timestamp_utc) = 0
    GROUP BY timestamp_utc
    ),
    -- Forward-fill cross-border scheduled flows and NTC within 24h.
    cb_sched_raw AS (
        SELECT
            st.timestamp_utc,
            {cb_sched_cols}
        FROM scheduled_transmissions st
        WHERE st.to_region = '{target}'
          AND EXTRACT(MINUTE FROM st.timestamp_utc) = 0
        GROUP BY st.timestamp_utc
    ),
    cb_sched AS (
        SELECT
            timestamp_utc,
            {cb_sched_ffill_cols}
        FROM cb_sched_raw
    ),
    {ntc_ctes}
    -- 4. RES forecasts pivoted wide across DK1 + neighboring zones
    res_fc_wide AS (
        SELECT
            timestamp_utc,
            {res_pivot_cols}
        FROM day_ahead_solar_wind
        WHERE region IN ({res_zones_filter})
        GROUP BY timestamp_utc
    ),
 
    -- 5. Weather actuals pivoted wide across DK1 + neighboring zones.
    --    Filtered to one source per row before pivoting:
    --      timestamp_utc <  WEATHER_SOURCE_CUTOFF -> source = 'ERA5'
    --      timestamp_utc >= WEATHER_SOURCE_CUTOFF -> source = 'OpenMeteo'
    --
    --    Reason: weather_actuals carries BOTH ERA5 (full historical
    --    backfill) and OpenMeteo (forecast-issued archive) for every
    --    timestamp. Without filtering, MAX(source) ascends to
    --    'OpenMeteo' alphabetically and the per-zone wx_* MAX
    --    aggregates pick non-deterministic values across the two
    --    sources. Filtering before pivot enforces source consistency.
    --    Source: dk1_implementation_plan.md Phase 1 design — ERA5 covers
    --    2019..2022-11-23 (proxy gap), OpenMeteo from 2022-11-24 onward.
    weather_filtered AS (
        SELECT *
        FROM weather_actuals
        WHERE region IN ({res_zones_filter})
          AND (
              (timestamp_utc <  TIMESTAMPTZ '{WEATHER_SOURCE_CUTOFF}'
                  AND source = 'ERA5')
              OR
              (timestamp_utc >= TIMESTAMPTZ '{WEATHER_SOURCE_CUTOFF}'
                  AND source = 'OpenMeteo')
          )
    ),
    weather_wide AS (
        SELECT
            timestamp_utc,
            {wx_pivot_cols},
            MAX(source) AS weather_source
        FROM weather_filtered
        GROUP BY timestamp_utc
    )
 
    -- 6. Final join. spine drives row count; LEFT JOIN preserves rows
    --    even when an upstream fact is missing for a given hour.
    SELECT
        s.timestamp_utc,
 
        -- target
        p.dk1_price_eur_mwh,
 
        -- DK1 actual load + load forecasts (DK1 + neighbors)
        la.dk1_load_actual_mw,
        lf.* EXCLUDE (timestamp_utc),
        g.* EXCLUDE (timestamp_utc),
        gde.* EXCLUDE (timestamp_utc),
        gno.* EXCLUDE (timestamp_utc),
 
        -- cross-border (DK1 as destination)
        cf.* EXCLUDE (timestamp_utc),
        cs.* EXCLUDE (timestamp_utc),
        {ntc_select}
 
        -- RES forecasts: DK1 + neighbors
        rf.* EXCLUDE (timestamp_utc),
 
        -- weather: DK1 + neighbors + source flag
        w.* EXCLUDE (timestamp_utc)
    FROM spine s
    LEFT JOIN dk1_price       p  USING (timestamp_utc)
    LEFT JOIN load_fc_wide    lf USING (timestamp_utc)
    LEFT JOIN dk1_load_actual la USING (timestamp_utc)
    LEFT JOIN dk1_gen         g   USING (timestamp_utc)
    LEFT JOIN de_lu_gen       gde USING (timestamp_utc)
    LEFT JOIN no2_gen         gno USING (timestamp_utc)
    LEFT JOIN cb_flows        cf USING (timestamp_utc)
    LEFT JOIN cb_sched        cs USING (timestamp_utc)
    {ntc_join}
    LEFT JOIN res_fc_wide     rf USING (timestamp_utc)
    LEFT JOIN weather_wide    w  USING (timestamp_utc)
    ORDER BY s.timestamp_utc;
    """
    return sql
# endregion

# region: build entry point
def build_feature_view(config: FeatureViewConfig | None = None) -> int:
    """
    Build (or rebuild) ``vw_dk1_hourly_features`` in the configured DB.

    Returns: Row count of the resulting table, useful as a test.
    """
    cfg = config or FeatureViewConfig()
    if not cfg.db_path.exists():
        raise FileNotFoundError(
            f"DuckDB file not found: {cfg.db_path.resolve()}"
        )

    sql = _build_sql(cfg)
    with duckdb.connect(str(cfg.db_path)) as con:
        con.execute(sql)
        n_rows = con.execute(
            f"SELECT COUNT(*) FROM {VIEW_NAME}"
        ).fetchone()[0]
        n_unique = con.execute(
            f"SELECT COUNT(DISTINCT timestamp_utc) FROM {VIEW_NAME}"
        ).fetchone()[0]

    assert n_rows == n_unique, (
        f"{VIEW_NAME} has {n_rows - n_unique} duplicate timestamps. "
        "Likely a DST handling bug upstream."
    )
    return n_rows
# endregion

# region: query helper
def _add_calendar_columns(df: pd.DataFrame, country: str) -> pd.DataFrame:
    idx = df.index
    local_idx = idx.tz_convert("Europe/Copenhagen")  # for DST detection

    df = df.copy()
    df["hour"]      = idx.hour.astype("int8")
    df["dow"]       = idx.dayofweek.astype("int8")  # Mon=0
    df["month"]     = idx.month.astype("int8")
    df["iso_week"]  = idx.isocalendar().week.astype("int16").to_numpy()
    df["is_dst"]    = (
        local_idx.map(lambda t: bool(t.dst()))
        .astype("bool")
    )

    holiday_cal = getattr(holidays, country)(years=range(idx.year.min(), idx.year.max() + 1))
    df["is_holiday"] = (idx.tz_convert("Europe/Copenhagen").date)
    df["is_holiday"] = pd.Series(df["is_holiday"], index=df.index).map(lambda d: d in holiday_cal).astype("bool")
    return df

def load_feature_frame(
    start: str | pd.Timestamp,
    end:   str | pd.Timestamp,
    config: FeatureViewConfig | None = None,
    *,
    add_calendar: bool = True,
) -> pd.DataFrame:
    """
    Load a slice of the feature view as a pandas DataFrame.

    Calendar columns are appended in pandas (not in SQL) so the holiday
    calendar can use python-holidays without a DuckDB UDF.
    """
    cfg = config or FeatureViewConfig()
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts   = pd.Timestamp(end,   tz="UTC")

    query = f"""
        SELECT *
        FROM {VIEW_NAME}
        WHERE timestamp_utc BETWEEN ? AND ?
        ORDER BY timestamp_utc
    """
    with duckdb.connect(str(cfg.db_path), read_only=True) as con:
        df = con.execute(query, [start_ts, end_ts]).df()

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.set_index("timestamp_utc").sort_index()

    if add_calendar:
        df = _add_calendar_columns(df, cfg.holiday_country)

    return df
# endregion

# region: CLI smoke test
if __name__ == "__main__":
    """
    Run as a module for a quick build + sanity check:
        python -m functions.feature_view
    """
    n = build_feature_view()
    print(f"Built {VIEW_NAME}: {n:,} rows")

    sample = load_feature_frame("2024-01-01", "2024-01-07")
    print(f"Sample week loaded: {sample.shape[0]:,} rows × "
          f"{sample.shape[1]:,} cols")
    print(f"Date range: {sample.index.min()} → {sample.index.max()}")
    print(f"Weather sources present: "
          f"{sample['weather_source'].dropna().unique().tolist()}")
# endregion