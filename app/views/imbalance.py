"""Imbalance price: the quarter-hourly forecast the live job served vs the realised price.

Reads the job's own log (`imbalance_forecasts`, one row per quarter and model) and
Energinet's `imbalance_prices`. "Served" is the fallback chain's pick (E2 -> E1 -> DA
spot) with its PIT-remapped band; E2 / E1 are the raw model rows, which also hold the
seeded backtest before go-live.
"""

import numpy as np
import pandas as pd
import streamlit as st

from epf.evaluation.palette import _WONG, NAIVE_COLOR, SERIES_COLORS
from epf.data.forecasts import has_table
from epf.ui import connect, db_exists, run_query
from shell import chart, context_bar, hour_table, kpi_row

QUANTILES = {"P5": "y_q050", "P25": "y_q250", "P75": "y_q750", "P95": "y_q950"}
MODELS = {"Served": "served", "E2": "e2", "E1": "e1"}

st.title("Imbalance price")

if not db_exists():
    st.warning("No database yet.")
    st.stop()


def _has(table: str) -> bool:
    with connect() as con:
        return has_table(con, table)


if not (_has("fc.imbalance_forecasts") and _has("imbalance_prices")):
    st.info("The live imbalance job has not written any forecast to this database yet.")
    st.stop()

ctx = context_bar(zones=run_query(
    "SELECT DISTINCT region FROM fc.imbalance_forecasts ORDER BY region")["region"].tolist())
start, end = ctx.window_utc()
choice = st.segmented_control("Forecast", list(MODELS), default="Served") or "Served"
st.caption(
    "**Served** is what the live system actually used for each quarter: **E2** when it can run, "
    "else **E1**, else the **DA spot** price.  \n"
    "**E2** — the main model. It learns from recent imbalance prices, the balancing energy "
    "the grid operator activated, and Energinet's minute-by-minute power-system feed (wind, "
    "solar, cross-border flows).  \n"
    "**E1** — the backup: the same model without the minute-by-minute feed, used when that "
    "feed has gaps.  \n"
    "**DA spot** — no model at all: the day-ahead market price of the same quarter.")

fc = run_query(f"""SELECT timestamp_utc, source, status, y_pred, {", ".join(QUANTILES.values())}
    FROM fc.imbalance_forecasts WHERE region = ? AND model = ? AND timestamp_utc >= ?
      AND timestamp_utc < ? ORDER BY timestamp_utc""",
    [ctx.zone, MODELS[choice], start, end]).set_index("timestamp_utc")
real = run_query("""SELECT timestamp_utc, imbalance_price_eur_mwh AS realised, spot_price_eur_mwh AS spot
    FROM imbalance_prices WHERE region = ? AND timestamp_utc >= ? AND timestamp_utc < ?
    ORDER BY timestamp_utc""", [ctx.zone, start, end]).set_index("timestamp_utc")

if fc.empty and real.empty:
    st.info(f"No imbalance forecast or price for **{ctx.day}**.")
    st.stop()

if fc.empty:
    st.caption(f"No {choice.lower()} forecast for this day — before go-live (2026-10-13) "
               "the log holds only the E2 / E1 backtest rows.")
df = real.join(fc, how="outer")
q = df[list(QUANTILES.values())].set_axis(list(QUANTILES), axis=1)
both = df.dropna(subset=["realised", "y_pred"])
err = (both["realised"] - both["y_pred"]).abs()
spot_err = (both["realised"] - both["spot"]).abs()
inside = lambda lo, hi: ((both["realised"] >= both[lo]) & (both["realised"] <= both[hi])).mean()  # noqa: E731

counts = fc["source"].value_counts()
kpi_row([
    ("MAE", f"{err.mean():.2f}" if len(err) else "—",
     f"€/MWh, on the {len(err)} quarters with both a forecast and a realised price"),
    ("MAE of DA spot", f"{spot_err.mean():.2f}" if len(spot_err) else "—",
     "The no-forecaster benchmark on the same quarters"),
    ("50 % band coverage", f"{inside('y_q250', 'y_q750'):.0%}" if len(both) else "—",
     "Share of realised prices inside P25–P75 (target 50 %)"),
    ("90 % band coverage", f"{inside('y_q050', 'y_q950'):.0%}" if len(both) else "—",
     "Share of realised prices inside P5–P95 (target 90 %)"),
    ("From E2", f"{counts.get('e2', 0)} / {len(fc)}" if len(fc) else "—",
     "Quarters forecast by the E2 model, of all forecast quarters. "
     + (" · ".join(f"{s} {n}" for s, n in counts.items()) or "")),
])

frame = ctx.resample(pd.DataFrame({"Realised": df["realised"], f"Forecast ({choice})": df["y_pred"],
                                   "DA spot": df["spot"]})).dropna(axis=1, how="all")
qr = ctx.resample(q).dropna()
bands = [("90 % interval", qr[["P5", "P95"]].set_axis(["lo", "hi"], axis=1), _WONG[3], 0.25),
         ("50 % interval", qr[["P25", "P75"]].set_axis(["lo", "hi"], axis=1), _WONG[5], 0.35)] if len(qr) else []
st.caption(f"{ctx.zone} imbalance price, {ctx.day:%A %d %B %Y}, {ctx.tz_label}. A forecast for a quarter "
           "is issued 15 min before it opens. Shaded: the forecast's 50 % and 90 % intervals.")
chart(frame, ctx=ctx, y_label="€/MWh", step=True, height=420, bands=bands,
      colors={"Realised": SERIES_COLORS["y_true"], f"Forecast ({choice})": SERIES_COLORS["y_pred"],
              "DA spot": NAIVE_COLOR})
if n := int((fc["status"] != "ok").sum()):
    st.warning(f"{n} quarter(s) on a fallback — see the source and status columns in the table.")

table = df[["realised", "y_pred", *QUANTILES.values(), "spot", "source", "status"]].rename(
    columns={"realised": "Realised", "y_pred": "Forecast", "spot": "DA spot",
             **{v: k for k, v in QUANTILES.items()}})
num = table.select_dtypes(np.number).columns
hour_table(table, ctx=ctx, filename=f"imbalance_{ctx.zone}_{ctx.day}.csv", fmt=dict.fromkeys(num, "{:.2f}"))

# The drift check runs once a day after the 00:35 refit, on the 7 days before.
if _has("fc.imbalance_drift"):
    drift = run_query("SELECT * FROM fc.imbalance_drift WHERE region = ? AND timestamp_utc < ? "
                      "ORDER BY timestamp_utc DESC LIMIT 1", [ctx.zone, end])
    if len(drift):
        d = drift.iloc[0]
        pct = lambda v: "—" if pd.isna(v) else f"{v:.0%}"  # noqa: E731
        st.divider()
        st.caption(
            f"**Drift check: {d['status']}.** Once a day the system compares the last 7 days with "
            "the data the model learned from. *warn* means the market has recently behaved "
            "differently, so the forecasts may be less reliable; it is a report only, nothing "
            "is switched off.")
        st.markdown(
            f"Imbalance price below / at / above the day-ahead price, last 7 days: "
            f"**{pct(d['share_down'])} / {pct(d['share_at'])} / {pct(d['share_up'])}** "
            f"(training: {pct(d['train_down'])} / {pct(d['train_at'])} / {pct(d['train_up'])}) · "
            f"forecast error vs backtest: **"
            + ("—" if pd.isna(d["mae_ratio"]) else f"{d['mae_ratio']:.2f}×") + "** "
            f"(MAE {d['mae']:.1f} €/MWh over {int(d['n_served'])} quarters; warns above 1.25×)")
