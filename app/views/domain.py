"""The six MARKET DATA pages: Prices, Load, Generation, Transmission, Balancing, Weather.

One renderer, one `DOMAINS` dict. The pages differ only in which tables they group
and what unit they quote, so writing six near-identical files would be six places to
fix the next layout change. `epf.ui`'s introspection does the rest, unchanged.

What counts as "a series" is decided once, here, from the table's own shape:

  1. a dimension beyond `region` (weather `point`, a border's `from`/`to`, a fuel
     `series`)   -> those values are the series, scoped to the selected zone;
  2. otherwise several value columns (generation by fuel, balancing products)
     -> the columns are the series, for the selected zone;
  3. otherwise one value column and only `region` (price, load)
     -> the zones are the series, and comparing them is the whole point.

In every branch the picker starts on **one** series, never all of them: seven zones
switched on at once is an unreadable chart and seven pointless queries.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import streamlit as st

from epf.ui import (
    db_exists, dimension_columns, run_query, series_label,
    time_bounds, value_columns,
)
from shell import MARKET_TZ, chart, context_bar, goto_day, hour_table

RANGES = {"1 day": 1, "7 days": 7, "30 days": 30}


@dataclass(frozen=True)
class Domain:
    title: str
    tables: list[str]
    unit: str
    blurb: str
    step: bool = False           # per-MTU series: a price holds, it does not ramp
    defaults: dict[str, str] = field(default_factory=dict)  # table -> series to open on


DOMAINS: dict[str, Domain] = {
    "prices": Domain(
        "Prices", ["day_ahead_prices", "fuel_prices"], "€/MWh",
        "Day-ahead auction results, and the fuel and carbon prices that set the "
        "marginal cost behind them.", step=True,
        defaults={"fuel_prices": "ttf_gas"},
    ),
    "load": Domain(
        "Load", ["day_ahead_load_forecast", "total_load"], "MW",
        "The TSO's day-ahead load forecast and the load that actually materialised. "
        "Their difference is what drives system imbalance.",
    ),
    "generation": Domain(
        "Generation", ["generation_by_type", "day_ahead_solar_wind", "water_reservoirs"], "MW",
        "Realised generation per production type, the day-ahead wind and solar "
        "forecast, and stored hydro.",
        defaults={"generation_by_type": "wind_onshore", "day_ahead_solar_wind": "wind_onshore"},
    ),
    "transmission": Domain(
        "Transmission", ["physical_flows", "scheduled_transmissions",
                         "forecasted_transfer_capacities"], "MW",
        "Cross-border exchange on the real interconnectors: what flowed, what was "
        "scheduled, and how much capacity the auction was given.",
    ),
    "balancing": Domain(
        "Balancing", ["balancing_energy_prices", "imbalance_prices", "mfrr_energy_activation",
                      "mfrr_capacity", "mfrr_capacity_extra", "afrr_capacity", "fcr_capacity"],
        "€/MWh · MW",
        "Imbalance settlement and the reserve markets (FCR, aFRR, mFRR) — the revenue "
        "stack the battery project trades against.", step=True,
        defaults={"imbalance_prices": "imbalance_price_eur_mwh"},
    ),
    "weather": Domain(
        "Weather", ["weather_forecast", "weather_actuals"], "varies",
        "Open-Meteo at the sampling points behind the features: archived forecast "
        "runs, and ERA5 reanalysis actuals.",
        defaults={"weather_forecast": "wind_speed_120m", "weather_actuals": "wind_speed_120m"},
    ),
}


def _series_options(table: str, dims: list[str], vals: list[str], zone: str,
                    metric: str | None):
    """(kind, options) for the table's shape — see the module docstring.

    `metric` is not decoration: every weather point requests only its own variables
    (configs/weather_config.yaml), so a solar point holds no wind speed at all.
    Offering points that carry nothing for the selected variable opens the page on
    an empty chart, so the options are restricted to series that actually have it.
    """
    has_metric = f"{metric} IS NOT NULL" if metric else "TRUE"
    extra = [d for d in dims if d != "region"]
    if extra:
        if "region" in dims:  # weather: points belong to a zone
            df = run_query(
                f"SELECT DISTINCT {', '.join(extra)} FROM {table} "
                f"WHERE region = ? AND {has_metric} ORDER BY {extra[0]}", [zone])
        else:                 # borders: no plain region column
            df = run_query(f"SELECT DISTINCT {', '.join(extra)} FROM {table} "
                           f"WHERE {has_metric} ORDER BY {', '.join(extra)}")
        labels = series_label(df.assign(region=zone) if "region" in dims else df)
        return "dimension", list(dict.fromkeys(labels))
    if len(vals) > 1:
        return "column", _populated_columns(table, zone, tuple(vals))
    df = run_query(f"SELECT DISTINCT region FROM {table} WHERE {has_metric} ORDER BY region")
    return "region", df["region"].tolist()


@st.cache_data(ttl=300, show_spinner=False)
def _populated_columns(table: str, zone: str, vals: tuple[str, ...]) -> list[str]:
    """Value columns that hold anything at all for this zone.

    A wide table can carry columns that are empty for a given zone — DK1's
    `balancing_energy_prices` has mFRR prices and no aFRR ones at all — and
    offering those opens the page on a blank chart. Cached: it is a full column
    scan, and the answer only moves when new data is downloaded.
    """
    counts = run_query(
        f"SELECT {', '.join(f'COUNT({v}) AS {v}' for v in vals)} FROM {table} "
        "WHERE region = ?", [zone]).iloc[0]
    return [v for v in vals if counts[v] > 0]


def opening_series(kind: str, options: list[str], zone: str,
                   domain_default: str | None) -> list[str]:
    """Which series a page opens on — always exactly one.

    Selecting every zone by default made the first chart unreadable and fired a
    query per zone to draw it. The context bar's zone wins when the zones are the
    series; otherwise the domain names a sensible opener (TTF gas, onshore wind,
    the imbalance price) and anything unrecognised falls back to the first option.
    """
    if kind == "region" and zone in options:
        return [zone]
    if domain_default in options:
        return [domain_default]
    return options[:1]


def render(key: str) -> None:
    dom = DOMAINS[key]
    st.title(dom.title)

    if not db_exists():
        st.warning("No database yet. Create one in **Data Manager**.")
        st.stop()

    ctx = context_bar()

    c_table, c_range = st.columns([3, 2], vertical_alignment="bottom")
    table = c_table.selectbox("Dataset", dom.tables, key=f"{key}_table",
                              format_func=lambda t: t.replace("_", " "))
    span = RANGES[c_range.segmented_control(
        "Range", list(RANGES), default="1 day", key=f"{key}_range") or "1 day"]
    st.caption(dom.blurb)

    lo, hi = time_bounds(table)
    if lo is None:
        st.info(f"`{table}` is empty — download it in **Data Manager**.")
        st.stop()

    dims, vals = dimension_columns(table), value_columns(table)
    wide_table = not [d for d in dims if d != "region"] and len(vals) > 1

    # Metric first, series second: which series are worth offering depends on the
    # metric (see _series_options), not the other way round.
    c_metric, c_pick = st.columns([2, 3], vertical_alignment="bottom")
    metric = (None if wide_table else
              c_metric.selectbox("Metric", vals, key=f"{key}_{table}_metric",
                                 format_func=lambda c: c.replace("_", " ")))
    kind, options = _series_options(table, dims, vals, ctx.zone, metric)
    if not options:
        st.info(f"`{table}` holds no **{metric or 'data'}** for **{ctx.zone}**.")
        st.stop()

    chosen = c_pick.multiselect(
        {"region": "Bidding zones", "column": "Series", "dimension": "Series"}[kind],
        options, default=opening_series(kind, options, ctx.zone, dom.defaults.get(table)),
        key=f"{key}_{table}_series",
        help="Starts on one — add as many as you want to compare.",
    )
    if not chosen:
        st.info("Pick at least one series.")
        st.stop()

    start, end = ctx.window_utc(span)
    where, params = ["timestamp_utc >= ? AND timestamp_utc < ?"], [start, end]
    if kind == "column":
        where.append("region = ?")
        params.append(ctx.zone)
        select = ", ".join(chosen)
    elif kind == "region":
        where.append(f"region IN ({', '.join(['?'] * len(chosen))})")
        params.extend(chosen)
        select = f"region, {metric}"
    else:
        if "region" in dims:
            where.append("region = ?")
            params.append(ctx.zone)
        select = f"{', '.join(dims)}, {metric}"

    df = run_query(
        f"SELECT timestamp_utc, {select} FROM {table} WHERE {' AND '.join(where)} "
        "ORDER BY timestamp_utc", params)

    if df.empty:
        wide = pd.DataFrame()
    elif kind == "column":
        wide = df.set_index("timestamp_utc")[chosen]
    else:
        df["series"] = series_label(df)
        wide = df[df["series"].isin(chosen)].pivot_table(
            index="timestamp_utc", columns="series", values=metric, aggfunc="mean")

    # An all-NaN column survives the query and the pivot, then takes the summary
    # table down with "No objects to concatenate". Drop it here, once, rather than
    # guarding each of the three consumers below.
    wide = wide.dropna(axis=1, how="all")
    if wide.empty:
        st.info(
            f"Nothing for this selection between {start:%Y-%m-%d} and {end:%Y-%m-%d}. "
            f"`{table}` currently covers **{lo:%Y-%m-%d} → {hi:%Y-%m-%d}**."
        )
        # An empty screen with no way out is the worst first impression a page can
        # make, and a dataset trailing today by a day or two is normal here.
        last = hi.tz_convert(MARKET_TZ).date() if hi.tzinfo else hi.date()
        if st.button(f"Jump to {last:%Y-%m-%d}", type="primary", key=f"{key}_jump"):
            goto_day(last)
        st.stop()

    wide = ctx.resample(wide)

    unit = metric.replace("_", " ") if metric else dom.unit
    chart(wide, ctx=ctx, y_label=unit, step=dom.step, height=420)

    c_stats, c_raw = st.columns([1, 2], gap="medium")
    with c_stats:
        st.caption(f"Summary · {len(wide):,} rows · {span}-day window")
        st.dataframe(
            wide.agg(["min", "mean", "max"]).T.rename(
                columns={"min": "Min", "mean": "Mean", "max": "Max"}
            ).style.format("{:.2f}", na_rep="—"), width="stretch")
    with c_raw:
        st.caption(f"Values ({ctx.tz_label})")
        hour_table(wide, ctx=ctx, filename=f"{table}_{ctx.zone}_{ctx.day}.csv")
