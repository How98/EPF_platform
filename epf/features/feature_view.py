"""Region-generic hourly feature view over the reworked energy.duckdb.

All region specifics live in a per-region YAML (configs/<region>_features.yaml):
the `region` key plus the `view:` section parsed by ViewSpec — nothing about a
concrete bidding zone is hardcoded here. Weather columns are derived from
configs/weather_config.yaml, one column per sampling point and variable, from
both tables side by side: `wx_fc_<var>_<zone>_<point>` (weather_forecast,
admissible day-ahead) and `wx_act_<var>_<zone>_<point>` (weather_actuals,
realized — consumed lagged-only downstream; the leakage gate enforces it).

Every source is averaged to the UTC hour (decision 2026-09-15): since the
2025-10-01 15-minute MTU go-live the day-ahead price, and many exogenous series
before it, arrive quarter-hourly, and the hourly value is the mean of the
quarters — not the :00 quarter. Native hourly rows average to themselves.

Building the view writes to the DB file: run with the app closed (DuckDB is
single-writer), and only as a user-invoked step against the real DB.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from epf.data.database import WRITE_LOCK
from epf.data.entsoe import REAL_BORDERS
from epf.data.fuel import FUEL_SERIES
from epf.data.weather import DEFAULT_CONFIG_PATH, OPEN_METEO_COL_MAP, load_weather_points
from epf import DB_PATH
from epf.features.calendar import build_calendar_features

__all__ = ["ViewSpec", "view_name", "build_feature_view", "load_feature_frame"]

# Generation columns that report null when the value is semantically zero
# (solar at night, idle peakers/pumps, offline plants). Extended 2026-09-16 (user
# decision) to the whole dispatchable fleet: ENTSO-E publishes NULL for a unit that
# simply is not running, and once trailing forward-fill was removed a single idle
# plant NULLed its column and truncated the artifact by days —
# gen_dk1_fossil_hard_coal, dark since 2026-09-09, capped the build at 2026-09-10.
# Wind and other_renewable deliberately stay out: they are not dispatchable, so a
# NULL there is likelier a reporting gap than a true zero and should still drop the row.
GEN_COLS_COALESCE_ZERO = frozenset({
    "solar", "fossil_oil", "nuclear", "hydro_pumped", "hydro_river", "waste",
    "fossil_gas", "fossil_hard_coal", "fossil_brown_coal", "biomass", "geothermal",
    "hydro_reservoir",
})

RES_COLUMNS = ("solar", "wind_offshore", "wind_onshore")
# UTC hour bucket via epoch arithmetic: date_trunc on a TIMESTAMPTZ truncates in
# the session time zone, this is UTC by construction.
_HOUR = "to_timestamp(floor(epoch(timestamp_utc) / 3600) * 3600)"

# Open-Meteo stamps these at the END of their interval: hourly shortwave_radiation
# is the mean over the preceding hour, precipitation its sum (verified 2026-09-24:
# hourly(T) = mean of the 15-min values T-45..T, in the forecast archive and ERA5).
# The spine stamps an hour at its START, so they are re-stamped one hour earlier.
# Wind, temperature and pressure are instantaneous and stay where they are.
WX_PERIOD_END_COLS = ("ssrd_wm2", "precipitation_mm")


def _safe(zone: str) -> str:
    return zone.replace("-", "_").lower()


def view_name(region: str) -> str:
    return f"vw_{_safe(region)}_hourly_features"


def _in_list(zones: tuple[str, ...]) -> str:
    return ", ".join(f"'{z}'" for z in zones)


@dataclass(frozen=True)
class ViewSpec:
    """Region-specific inputs of the feature view (`region` + `view:` YAML section)."""

    region: str
    holiday_country: str
    local_tz: str
    load_forecast_zones: tuple[str, ...]
    res_forecast_zones: tuple[str, ...]
    weather_zones: tuple[str, ...]
    generation: dict[str, tuple[str, ...]]  # zone -> generation columns
    flow_neighbors: tuple[str, ...]
    sched_neighbors: tuple[str, ...]
    ntc_neighbors: tuple[str, ...]
    # Neighbour zones whose settled day-ahead price joins the view. They clear in
    # the same auction as the target, so they are lagged-only downstream.
    price_zones: tuple[str, ...] = ()
    # wx_fc_* falls back to the wx_act_* value where weather_forecast has no
    # data (the pre-~2022 era predates the Open-Meteo forecast archive).
    # Fallback rows use realized weather as a "perfect forecast" proxy —
    # standard EPF practice for backtests, but mild look-ahead vs a live run.
    wx_fc_fallback_actuals: bool = False

    @classmethod
    def from_yaml(cls, path: Path | str) -> "ViewSpec":
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        region = raw["region"]
        v = raw.get("view") or {}

        def _t(key: str) -> tuple[str, ...]:
            return tuple(v.get(key) or [])

        return cls(
            region=region,
            holiday_country=v.get("holiday_country", region[:2]),
            local_tz=v["local_tz"],
            load_forecast_zones=_t("load_forecast_zones") or (region,),
            res_forecast_zones=_t("res_forecast_zones") or (region,),
            weather_zones=_t("weather_zones") or (region,),
            generation={z: tuple(c) for z, c in (v.get("generation") or {}).items()},
            # default: every real interconnector of the target region
            flow_neighbors=_t("flow_neighbors")
            or tuple(b for a, b in REAL_BORDERS if a == region),
            sched_neighbors=_t("sched_neighbors"),
            ntc_neighbors=_t("ntc_neighbors"),
            price_zones=_t("price_zones"),
            wx_fc_fallback_actuals=bool(v.get("wx_fc_fallback_actuals", False)),
        )


def _weather_point_vars(zones: tuple[str, ...],
                        config_path: Path | str = DEFAULT_CONFIG_PATH,
                        ) -> list[tuple[str, str, list[str]]]:
    """(zone, point, DB weather columns) per sampling point, from weather_config.yaml."""
    by_zone: dict[str, list[tuple[str, list[str]]]] = {z: [] for z in zones}
    for p in load_weather_points(config_path):
        if p.region in by_zone:
            by_zone[p.region].append(
                (p.name, sorted(OPEN_METEO_COL_MAP[v] for v in p.variables)))
    missing = [z for z, pts in by_zone.items() if not pts]
    if missing:
        raise ValueError(f"No weather sampling points configured for zones: {missing}")
    return [(z, name, cols) for z in zones for name, cols in by_zone[z]]


def _ffill24(col: str) -> str:
    """Fall back to the last non-null value within 24 rows (~24h on hourly data)."""
    return (f"COALESCE({col}, LAST_VALUE({col} IGNORE NULLS) OVER "
            f"(ORDER BY timestamp_utc ROWS BETWEEN 24 PRECEDING AND CURRENT ROW)) AS {col}")


def _build_sql(spec: ViewSpec, materialize: bool,
               wx_points: list[tuple[str, str, list[str]]]) -> str:
    t = spec.region
    ctes: list[str] = []
    joins: list[str] = []
    selects: list[str] = []

    def section(name: str, body: str) -> None:
        """A CTE that joins the spine on timestamp and contributes all its columns."""
        ctes.append(f"{name} AS (\n{body}\n    )")
        joins.append(f"    LEFT JOIN {name} USING (timestamp_utc)")
        selects.append(f"        {name}.* EXCLUDE (timestamp_utc)")

    # Every CTE groups quarter-hourly rows into their UTC hour (GROUP BY 1 = _HOUR)
    # and averages. AVG ignores NULLs, so a pivot CASE picks only its own rows.

    # day-ahead load forecasts pivoted wide
    if spec.load_forecast_zones:
        cols = ",\n            ".join(
            f"AVG(CASE WHEN region = '{z}' THEN load_mw END) AS load_forecast_mw_{_safe(z)}"
            for z in spec.load_forecast_zones)
        section("load_fc", f"""        SELECT {_HOUR} AS timestamp_utc,
            {cols}
        FROM day_ahead_load_forecast
        WHERE region IN ({_in_list(spec.load_forecast_zones)})
        GROUP BY 1""")

    # neighbour day-ahead prices (sequence 1, the table's only content)
    if spec.price_zones:
        cols = ",\n            ".join(
            f"AVG(CASE WHEN region = '{z}' THEN price_eur_mwh END) AS price_eur_mwh_{_safe(z)}"
            for z in spec.price_zones)
        section("nb_price", f"""        SELECT {_HOUR} AS timestamp_utc,
            {cols}
        FROM day_ahead_prices
        WHERE region IN ({_in_list(spec.price_zones)})
        GROUP BY 1""")

    # target-region actual load
    section("load_act", f"""        SELECT {_HOUR} AS timestamp_utc, AVG(load_mw) AS load_actual_mw
        FROM total_load WHERE region = '{t}'
        GROUP BY 1""")

    # generation actuals per configured zone
    for zone, cols in spec.generation.items():
        gen_cols = ",\n            ".join(
            (f"AVG(COALESCE({c}, 0)) AS gen_{_safe(zone)}_{c}" if c in GEN_COLS_COALESCE_ZERO
             else f"AVG({c}) AS gen_{_safe(zone)}_{c}")
            for c in cols)
        section(f"gen_{_safe(zone)}", f"""        SELECT {_HOUR} AS timestamp_utc,
            {gen_cols}
        FROM generation_by_type WHERE region = '{zone}'
        GROUP BY 1""")

    # net physical flow vs each neighbor (imports into the target are positive)
    if spec.flow_neighbors:
        cols = ",\n            ".join(
            f"COALESCE(AVG(CASE WHEN from_region = '{n}' AND to_region = '{t}' THEN flow_mw END), 0)"
            f" - COALESCE(AVG(CASE WHEN from_region = '{t}' AND to_region = '{n}' THEN flow_mw END), 0)"
            f" AS net_flow_{_safe(n)}"
            for n in spec.flow_neighbors)
        section("flows", f"""        SELECT {_HOUR} AS timestamp_utc,
            {cols}
        FROM physical_flows
        WHERE '{t}' IN (from_region, to_region)
        GROUP BY 1""")

    # scheduled exchanges / NTC into the target, forward-filled 24h
    for name, table, value, neighbors, prefix in (
        ("sched", "scheduled_transmissions", "flow_mw", spec.sched_neighbors, "sched_from"),
        ("ntc", "forecasted_transfer_capacities", "capacity_mw", spec.ntc_neighbors, "ntc_from"),
    ):
        if not neighbors:
            continue
        raw_cols = ",\n            ".join(
            f"AVG(CASE WHEN from_region = '{n}' THEN {value} END) AS {prefix}_{_safe(n)}"
            for n in neighbors)
        ctes.append(f"""{name}_raw AS (
        SELECT {_HOUR} AS timestamp_utc,
            {raw_cols}
        FROM {table} WHERE to_region = '{t}'
        GROUP BY 1
    )""")
        ffill_cols = ",\n            ".join(
            _ffill24(f"{prefix}_{_safe(n)}") for n in neighbors)
        section(name, f"""        SELECT timestamp_utc,
            {ffill_cols}
        FROM {name}_raw""")

    # EU-wide daily fuel & carbon prices, one column per series. Rows exist
    # only at each series' daily close (00:00 UTC), so 23/24 hours arrive NULL
    # and the fuel_* fill strategy forward-fills them across the day at build
    # time (capped, like every other exog). Consumed lagged-only downstream —
    # a day's close settles after the day-ahead gate, so at-hour would leak.
    fuel_cols = ",\n            ".join(
        f"MAX(CASE WHEN series = '{s}' THEN price_eur END) AS fuel_{s}_eur"
        for s in FUEL_SERIES)
    section("fuel", f"""        SELECT timestamp_utc,
            {fuel_cols}
        FROM fuel_prices
        GROUP BY timestamp_utc""")

    # day-ahead RES forecasts pivoted wide (solar null means zero)
    if spec.res_forecast_zones:
        cols = ",\n            ".join(
            (f"COALESCE(AVG(CASE WHEN region = '{z}' THEN {c} END), 0)" if c == "solar"
             else f"AVG(CASE WHEN region = '{z}' THEN {c} END)")
            + f" AS rf_{c}_mw_{_safe(z)}"
            for z in spec.res_forecast_zones for c in RES_COLUMNS)
        section("res", f"""        SELECT {_HOUR} AS timestamp_utc,
            {cols}
        FROM day_ahead_solar_wind
        WHERE region IN ({_in_list(spec.res_forecast_zones)})
        GROUP BY 1""")

    # weather: one column per sampling point and variable, both tables side
    # by side — wx_fc_* (forecast, admissible day-ahead) and wx_act_*
    # (realized, lagged-only downstream). The tables are keyed (timestamp,
    # region, point) and hourly, so each CASE averages its single row.
    if spec.weather_zones:
        wx_keys = [f"{var}_{_safe(z)}_{_safe(p)}"
                   for z, p, pvars in wx_points for var in pvars]
        wx_vars = sorted({v for _, _, pvars in wx_points for v in pvars})
        shifted = [v for v in wx_vars if v in WX_PERIOD_END_COLS]
        for prefix, cte, table in (("wx_fc", "wxf", "weather_forecast"),
                                   ("wx_act", "wxa", "weather_actuals")):
            source = table
            if shifted:
                pick = lambda keep: ", ".join(  # noqa: E731
                    v if (v in shifted) == keep else f"NULL::DOUBLE AS {v}" for v in wx_vars)
                source = f"""(
            SELECT timestamp_utc, region, point, {pick(False)} FROM {table}
            UNION ALL
            SELECT timestamp_utc - INTERVAL 1 HOUR, region, point, {pick(True)} FROM {table}
        )"""
            cols = ",\n            ".join(
                f"AVG(CASE WHEN region = '{z}' AND point = '{p}' THEN {var} END)"
                f" AS {prefix}_{var}_{_safe(z)}_{_safe(p)}"
                for z, p, pvars in wx_points for var in pvars)
            body = f"""        SELECT {_HOUR} AS timestamp_utc,
            {cols}
        FROM {source}
        WHERE region IN ({_in_list(spec.weather_zones)})
        GROUP BY 1"""
            if prefix == "wx_fc" and spec.wx_fc_fallback_actuals:
                # pre-forecast-era fallback: pair each wx_fc column with its
                # wx_act sibling (wxa joins below; SQL resolves it fine)
                ctes.append(f"{cte} AS (\n{body}\n    )")
                joins.append(f"    LEFT JOIN {cte} USING (timestamp_utc)")
                selects.extend(
                    f"        COALESCE(wxf.wx_fc_{k}, wxa.wx_act_{k}) AS wx_fc_{k}"
                    for k in wx_keys)
            else:
                section(cte, body)

    ddl = "CREATE OR REPLACE TABLE" if materialize else "CREATE OR REPLACE VIEW"
    # Candidate future hours come from the day-ahead load forecast of ANY configured
    # zone, not just the target: publication times differ per TSO (DK1 has been seen
    # trailing its own published price while DK2/DE_LU were current), and keying on a
    # single series means one late TSO silently costs the day's forecast. Offering an
    # hour is not claiming it is usable — the artifact's no-NaN gate still drops any
    # row whose features are incomplete.
    future_zones = _in_list(spec.load_forecast_zones or (t,))
    cte_sql = ",\n    ".join(ctes)
    select_sql = ",\n".join(selects)
    join_sql = "\n".join(joins)
    # Target hours are complete or absent (drop, don't impute): a quarter-hourly
    # hour needs all 4 prices; a lone :00 row is a native hourly price.
    # ponytail: a post-2025-10 hour holding only its :00 quarter passes as hourly;
    # key completeness on the MTU switch date if that ever shows up in the data.
    return f"""{ddl} {view_name(t)} AS
    WITH
    priced AS (
        SELECT {_HOUR} AS timestamp_utc, AVG(price_eur_mwh) AS price_eur_mwh
        FROM day_ahead_prices WHERE region = '{t}'
        GROUP BY 1
        HAVING COUNT(price_eur_mwh) = 4
            OR (COUNT(*) = 1 AND MIN(EXTRACT(MINUTE FROM timestamp_utc)) = 0)
    ),
    spine AS (
        SELECT timestamp_utc, price_eur_mwh FROM priced
        UNION ALL
        -- Operational rows: hours the day-ahead load forecast already covers but
        -- whose price is not published yet. Without them the artifact stops at the
        -- last settled hour and there is nothing for a day-ahead forecast to predict
        -- on. The target stays NULL: exempt from the no-NaN gate (validation.py),
        -- dropped from training by the runner, and scored only once the price lands.
        SELECT timestamp_utc, NULL AS price_eur_mwh
        FROM (SELECT DISTINCT {_HOUR} AS timestamp_utc
              FROM day_ahead_load_forecast WHERE region IN ({future_zones}))
        WHERE timestamp_utc > COALESCE(
            (SELECT MAX(timestamp_utc) FROM priced), TIMESTAMPTZ '-infinity')
    ),
    {cte_sql}
    SELECT
        spine.timestamp_utc,
        spine.price_eur_mwh,
{select_sql}
    FROM spine
{join_sql}
    ORDER BY spine.timestamp_utc;"""


def build_feature_view(spec: ViewSpec, db_path: Path | str = DB_PATH,
                       materialize: bool = False,
                       weather_config: Path | str = DEFAULT_CONFIG_PATH) -> int:
    """Create or replace the region's hourly feature view. Returns its row count."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB file not found: {db_path.resolve()}")

    sql = _build_sql(spec, materialize,
                     _weather_point_vars(spec.weather_zones, weather_config))
    name = view_name(spec.region)
    with duckdb.connect(str(db_path)) as con:
        with WRITE_LOCK:
            con.execute(sql)
        n_rows, n_unique = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT timestamp_utc) FROM {name}").fetchone()
    if n_rows != n_unique:
        raise AssertionError(
            f"{name} has {n_rows - n_unique} duplicate timestamps — DST bug upstream.")
    return n_rows


def load_feature_frame(start: str | pd.Timestamp, end: str | pd.Timestamp | None,
                       spec: ViewSpec, db_path: Path | str = DB_PATH,
                       *, add_calendar: bool = True) -> pd.DataFrame:
    """Load a [start, end] slice of the region's view as a DataFrame. `end=None`
    is open-ended: a daily rebuild must pick up the newest rows, and a pinned end
    silently truncates the unpriced future hours the spine now carries. Calendar
    columns are appended in pandas so python-holidays needs no DuckDB UDF."""
    query = (f"SELECT * FROM {view_name(spec.region)} "
             "WHERE timestamp_utc BETWEEN ? AND ? ORDER BY timestamp_utc")
    # ponytail: far-future sentinel keeps one query shape; swap for a second
    # statement only if a row ever legitimately sits past 2100.
    end_ts = (pd.Timestamp("2100-01-01", tz="UTC") if end is None
              else pd.Timestamp(end, tz="UTC"))
    # Read-write on purpose: this runs inside the Streamlit process in a
    # deployment, and DuckDB refuses mixed read-only/read-write opens of one file.
    with duckdb.connect(str(db_path)) as con:
        df = con.execute(query, [pd.Timestamp(start, tz="UTC"), end_ts]).df()

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.set_index("timestamp_utc").sort_index()

    if add_calendar:
        cal = build_calendar_features(df.index, spec.holiday_country, spec.local_tz)
        df = pd.concat([df, cal], axis=1)
    return df
