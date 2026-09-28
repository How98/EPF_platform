"""Landing page: the day-ahead price for one zone and one delivery day.

Two layers on one page, which is what a market platform's front page is:
  • the *settled* auction result for the selected zone — available for every zone;
  • one *forecast*, picked in a switch: LEAR or DDNN (its 50 % / 90 % intervals
    shaded) as published by the daily job — DK1 only — or the naive benchmark
    (the price one week earlier), which every zone has, so every zone shows
    something. Before the auction clears only the forecast is drawn.

Baseload / peak / off-peak are the standard contract blocks quoted for a delivery
day, so they are the headline numbers rather than a row count.
"""

import pandas as pd
import streamlit as st
import yaml

from epf import OPERATIONAL_DIR, PROJECT_ROOT
from epf.evaluation.mtu import hourly_to_quarters
from epf.evaluation.palette import _WONG, NAIVE_COLOR, SERIES_COLORS
from epf.ui import db_exists, run_query
from shell import chart, context_bar, hour_table, kpi_row, to_display

OPERATIONAL_CONFIG = PROJECT_ROOT / "configs" / "operational.yaml"  # = operational_forecast.DEFAULT_CONFIG
MODELS = {"LEAR": ("lear_ar", "lear"), "DDNN": ("ddnn",)}  # label -> run-folder model names
NAIVE = "Naive (t−168 h)"
QUANTILES = {"P5": "y_q050", "P25": "y_q250", "P75": "y_q750", "P95": "y_q950"}  # per-mille levels
WEEK = pd.Timedelta(days=7)
PRICE_SQL = ("SELECT timestamp_utc, price_eur_mwh FROM day_ahead_prices "
             "WHERE region = ? AND timestamp_utc >= ? AND timestamp_utc < ? ORDER BY timestamp_utc")

st.title("Day-ahead price")

if not db_exists():
    st.warning("No database yet. Create one in **Data Manager**.")
    st.stop()

ctx = context_bar()
start, end = ctx.window_utc()

price = run_query(PRICE_SQL, [ctx.zone, start, end]).set_index("timestamp_utc")["price_eur_mwh"]
# The seasonal-naive benchmark (t − 168 h, the rMAE denominator): the same MTUs a week
# earlier, so it exists for every zone and for a day whose auction has not cleared.
naive = run_query(PRICE_SQL, [ctx.zone, start - WEEK, end - WEEK]).set_index("timestamp_utc")["price_eur_mwh"]
naive.index = naive.index + WEEK

if price.empty and naive.empty:
    st.info(f"No day-ahead price published for **{ctx.zone}** on **{ctx.day}**. "
            "The auction for a delivery day clears around 12:42 CET the day before.")
    st.stop()

if price.empty:
    st.info(f"The auction for **{ctx.day}** has not cleared yet (around 12:42 CET the "
            "day before) — only the forecast is shown.")
else:
    local_hour = to_display(price.index, ctx.tz).hour
    # Peak = 08:00–20:00 market time, the standard European peak block.
    peak, off_peak = price[(local_hour >= 8) & (local_hour < 20)], price[(local_hour < 8) | (local_hour >= 20)]
    kpi_row([
        ("Baseload", f"{price.mean():.2f}", "Mean over every MTU of the delivery day (€/MWh)"),
        ("Peak", f"{peak.mean():.2f}" if len(peak) else "—", "Mean over 08:00–20:00 market time"),
        ("Off-peak", f"{off_peak.mean():.2f}" if len(off_peak) else "—", "Mean outside 08:00–20:00"),
        ("Min", f"{price.min():.2f}", f"At {to_display(price.index, ctx.tz)[price.argmin()]:%H:%M}"),
        ("Max", f"{price.max():.2f}", f"At {to_display(price.index, ctx.tz)[price.argmax()]:%H:%M}"),
        ("Spread", f"{price.max() - price.min():.2f}", "Max − min: the intraday arbitrage window"),
    ])

# ── One forecast at a time, picked in the switch ──
# Run folders are named <model>_<date> and carry no region, so the zone is
# taken from the config the daily job runs (one region per deployment).
FORECAST_ZONE = str(yaml.safe_load(OPERATIONAL_CONFIG.read_text())["artifact"]["region"]).upper()
quarterly = bool(((price if len(price) else naive).index.minute != 0).any())
runs = (sorted(OPERATIONAL_DIR.glob("*_*"), key=lambda p: p.name.rsplit("_", 1)[-1], reverse=True)
        if ctx.zone == FORECAST_ZONE else [])


def _latest(models: tuple[str, ...]) -> pd.DataFrame | None:
    """The newest published run of these models that covers the selected day."""
    for run in runs:
        f = run / "forecasts.parquet"
        if run.name.rsplit("_", 1)[0] not in models or not f.exists():
            continue
        fc = pd.read_parquet(f)
        fc = fc[(fc.index >= start) & (fc.index < end) & fc["y_pred"].notna()]
        if len(fc):
            meta = run / "metadata.yaml"
            fc.attrs["degraded_without"] = ((yaml.safe_load(meta.read_text()) or {})
                                            .get("degraded_without", []) if meta.exists() else [])
            return fc
    return None


def _quarter_steps(df: pd.DataFrame) -> pd.DataFrame:
    """Hold an hourly value across its four quarters — the interval is for the hourly mean."""
    grid = pd.date_range(df.index[0], df.index[-1] + pd.Timedelta(minutes=45), freq="15min")
    return df.reindex(grid, method="ffill", limit=3)


published = {label: fc for label, models in MODELS.items() if (fc := _latest(models)) is not None}
options = [*published, NAIVE]
choice = st.segmented_control("Forecast", options, default=options[0]) or options[0]

bands, quantiles = [], pd.DataFrame()
if choice == NAIVE:
    fc_label, forecast, color = NAIVE, naive, NAIVE_COLOR
else:
    run_df = published[choice]
    fc_label, color = f"Forecast ({choice})", SERIES_COLORS["y_pred"]
    if missing := run_df.attrs.get("degraded_without"):
        st.warning(f"Degraded forecast: {len(missing)} input(s) had not been published "
                   f"when the model ran, so it was fitted without them — "
                   f"{', '.join(missing)}.")
    # The models forecast the hourly mean; a 15-minute market is compared per
    # quarter, so split along the ramp (hourly mean preserved exactly).
    forecast = hourly_to_quarters(run_df["y_pred"]) if quarterly else run_df["y_pred"]
    if set(QUANTILES.values()) <= set(run_df.columns):
        quantiles = run_df[list(QUANTILES.values())].set_axis(list(QUANTILES), axis=1).dropna()
        quantiles = ctx.resample(_quarter_steps(quantiles) if quarterly and len(quantiles) else quantiles)
        bands = [("90 % interval", quantiles[["P5", "P95"]].set_axis(["lo", "hi"], axis=1), _WONG[3], 0.25),
                 ("50 % interval", quantiles[["P25", "P75"]].set_axis(["lo", "hi"], axis=1), _WONG[5], 0.35)]

frame = ctx.resample(pd.DataFrame({"Settled price": price, fc_label: forecast})).dropna(axis=1, how="all")

c_chart, c_table = st.columns([2.2, 1], gap="medium")

with c_chart:
    st.caption(
        f"Day-ahead price for **{ctx.zone}**, {ctx.day:%A %d %B %Y}, {ctx.tz_label}. "
        "Drawn as steps: a price is constant across its market time unit — "
        "interpolating it would draw a ramp that never traded."
        + (" Shaded: the DDNN's 50 % (dark) and 90 % (light) predictive intervals "
           "for the hourly mean." if bands else "")
    )
    chart(frame, ctx=ctx, y_label="€/MWh", step=True, height=420, bands=bands,
          colors={"Settled price": SERIES_COLORS["y_true"], fc_label: color})

with c_table:
    table = frame.join(quantiles) if len(quantiles) else frame
    st.caption(f"{len(table)} rows · {ctx.resolution.lower()}")
    hour_table(table, ctx=ctx, filename=f"day_ahead_{ctx.zone}_{ctx.day}.csv")

common = price.index.intersection(forecast.dropna().index)
if len(common):
    err = (price[common] - forecast[common]).abs()
    st.success(
        f"{fc_label} vs settled on the {len(common)} MTUs already cleared: "
        f"**MAE {err.mean():.2f} €/MWh**, worst {err.max():.2f} €/MWh."
    )
elif price.empty:
    st.caption("This day's auction has not cleared yet — the curve above is the "
               "prediction, made without seeing any of these prices.")
if ctx.zone != FORECAST_ZONE:
    st.caption(f"Model forecasts are published for **{FORECAST_ZONE}** only; "
               f"{ctx.zone} shows the naive benchmark.")
elif not published:
    st.caption("No daily model forecast covers this day yet. The scheduled job publishes "
               "one per delivery day; see **Model performance** for evaluation runs.")
