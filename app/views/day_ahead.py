"""Landing page: the day-ahead price for one zone and one delivery day.

Two layers on one page, which is what a market platform's front page is:
  • the *settled* auction result for the selected zone — available for every zone;
  • the *forecast* published by the daily job — DK1 only, and only once the
    scheduled run has published one.

Baseload / peak / off-peak are the standard contract blocks quoted for a delivery
day, so they are the headline numbers rather than a row count.
"""

import pandas as pd
import streamlit as st
import yaml

from epf import OPERATIONAL_DIR, PROJECT_ROOT
from epf.evaluation.mtu import hourly_to_quarters
from epf.evaluation.palette import SERIES_COLORS
from epf.ui import db_exists, run_query
from shell import chart, context_bar, hour_table, kpi_row, to_display

OPERATIONAL_CONFIG = PROJECT_ROOT / "configs" / "operational.yaml"  # = operational_forecast.DEFAULT_CONFIG

st.title("Day-ahead price")

if not db_exists():
    st.warning("No database yet. Create one in **Data Manager**.")
    st.stop()

ctx = context_bar()
start, end = ctx.window_utc()

prices = run_query(
    "SELECT timestamp_utc, price_eur_mwh FROM day_ahead_prices "
    "WHERE region = ? AND timestamp_utc >= ? AND timestamp_utc < ? ORDER BY timestamp_utc",
    [ctx.zone, start, end],
).set_index("timestamp_utc")

if prices.empty:
    st.info(f"No day-ahead price published for **{ctx.zone}** on **{ctx.day}**. "
            "The auction for a delivery day clears around 12:42 CET the day before.")
    st.stop()

price = prices["price_eur_mwh"]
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

# ── Forecast overlay, when the daily job has published one for this zone/day ──
# Run folders are named <model>_<date> and carry no region, so the zone is
# taken from the config the daily job runs (one region per deployment).
FORECAST_ZONE = str(yaml.safe_load(OPERATIONAL_CONFIG.read_text())["artifact"]["region"]).upper()
series = {"Settled price": price}
runs = (sorted(OPERATIONAL_DIR.glob("*_*"), key=lambda p: p.name.rsplit("_", 1)[-1], reverse=True)
        if ctx.zone == FORECAST_ZONE else [])
forecast = None
for run in runs:
    f = run / "forecasts.parquet"
    if not f.exists():
        continue
    fc = pd.read_parquet(f, columns=["y_pred"])["y_pred"]
    fc = fc[(fc.index >= start) & (fc.index < end)].dropna()
    if len(fc) and (price.index.minute != 0).any():
        # The models forecast the hourly mean; a 15-minute market is compared per
        # quarter, so split along the ramp (hourly mean preserved exactly).
        fc = hourly_to_quarters(fc)
    if len(fc):
        forecast, model = fc, run.name.rsplit("_", 1)[0]
        series[f"Forecast ({model})"] = fc
        break

frame = ctx.resample(pd.DataFrame(series))

c_chart, c_table = st.columns([2.2, 1], gap="medium")

with c_chart:
    st.caption(
        f"Day-ahead price for **{ctx.zone}**, {ctx.day:%A %d %B %Y}, {ctx.tz_label}. "
        "Drawn as steps: a price is constant across its market time unit — "
        "interpolating it would draw a ramp that never traded."
    )
    chart(frame, ctx=ctx, y_label="€/MWh", step=True, height=420,
          colors={"Settled price": SERIES_COLORS["y_true"],
                  **{k: SERIES_COLORS["y_pred"] for k in series if k.startswith("Forecast")}})

with c_table:
    st.caption(f"{len(frame)} rows · {ctx.resolution.lower()}")
    hour_table(frame, ctx=ctx, filename=f"day_ahead_{ctx.zone}_{ctx.day}.csv")

if forecast is not None:
    common = price.index.intersection(forecast.index)
    if len(common):
        err = (price[common] - forecast[common]).abs()
        st.success(
            f"Forecast vs settled on the {len(common)} MTUs already cleared: "
            f"**MAE {err.mean():.2f} €/MWh**, worst {err.max():.2f} €/MWh."
        )
    else:
        st.info("This day's auction has not cleared yet — the forecast above is the "
                "prediction, made without seeing any of these prices.")
elif ctx.zone != FORECAST_ZONE:
    st.caption(f"The daily forecast is published for **{FORECAST_ZONE}** only; "
               f"{ctx.zone} shows the settled auction result.")
elif not runs:
    st.caption("No daily forecast has been published yet. The scheduled job publishes "
               "one per delivery day; see **Model performance** for evaluation runs.")
