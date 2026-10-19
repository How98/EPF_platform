"""Battery: the simulated 1 MW / 2 MWh battery the live job dispatches every quarter.

Reads `battery_dispatch` (one row per committed quarter; a quarter with no row was
idle because the job was down). Revenue is settled on the realised imbalance price,
DT * net MW * price, joined here because the job never stores it.
"""

import datetime as dt
from dataclasses import replace

import altair as alt
import pandas as pd
import streamlit as st
import yaml

from epf import PROJECT_ROOT
from epf.battery import DT
from epf.evaluation.palette import _WONG, SERIES_COLORS
from epf.data.forecasts import has_table
from epf.ui import connect, db_exists, run_query
from shell import chart, context_bar, hour_table, kpi_row, to_display

PNL_DAYS = 7
BLOCK_HOURS = 4
TRADE_COLORS = {"Sold": _WONG[1], "Bought": "#CC3311"}
SQL = """SELECT d.*, p.imbalance_price_eur_mwh AS price
    FROM fc.battery_dispatch d LEFT JOIN imbalance_prices p
      ON p.timestamp_utc = d.timestamp_utc AND p.region = d.region
    WHERE d.region = ? AND d.timestamp_utc >= ? AND d.timestamp_utc < ? ORDER BY d.timestamp_utc"""


def load(region: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    df = run_query(SQL, [region, start, end]).set_index("timestamp_utc")
    df.index = pd.to_datetime(df.index, utc=True)
    df["revenue"] = DT * df["net_mw"] * df["price"]
    return df


st.title("Battery dispatch")

def _has(table: str) -> bool:
    with connect() as con:
        return has_table(con, table)


if not db_exists() or not _has("fc.battery_dispatch"):
    st.info("The live imbalance job has not dispatched the battery in this database yet.")
    st.stop()

spec = yaml.safe_load((PROJECT_ROOT / "configs" / "battery.yaml").read_text())["battery"]
ctx = context_bar(zones=run_query(
    "SELECT DISTINCT region FROM fc.battery_dispatch ORDER BY region")["region"].tolist())
start, end = ctx.window_utc()
df = load(ctx.zone, start, end)

if df.empty:
    st.info(f"No dispatch for **{ctx.day}**.")
    st.stop()

settled = df["revenue"].notna()
quarters = pd.date_range(start, min(end, pd.Timestamp.now(tz="UTC").floor("15min")),
                         freq="15min", inclusive="left")
kpi_row([
    ("Revenue", f"{df['revenue'].sum():.2f} €",
     f"Settled on the realised imbalance price; {settled.sum()} of {len(df)} quarters settled so far"),
    ("Discharged", f"{DT * df['discharge_mw'].sum():.2f} MWh", "Energy out of the battery"),
    ("Charged", f"{DT * df['charge_mw'].sum():.2f} MWh", "Energy into the battery"),
    ("Budget left", f"{df['budget_after_mwh'].iloc[-1]:.2f} MWh",
     f"Daily cycle budget {spec['cycles_per_day'] * spec['energy_mwh']:.1f} MWh, reset at local midnight"),
    ("Idle quarters", f"{int((df['status'] != 'ok').sum())}", "Rows with a status other than ok"),
    ("No row", f"{len(quarters.difference(df.index))}", "Quarters so far with no dispatch: the job was down"),
])
st.caption(f"{spec['power_mw']:g} MW / {spec['energy_mwh']:g} MWh, round trip "
           f"{spec['round_trip']:.0%}, {ctx.day:%A %d %B %Y}, {ctx.tz_label}. "
           "Positive power = discharge (selling).")

trades = ctx.resample(df[["price", "forecast", "net_mw"]])
side = (pd.Series(None, index=trades.index, dtype=object)
          .mask(trades["net_mw"] > 1e-6, "Sold").mask(trades["net_mw"] < -1e-6, "Bought"))
st.caption("Imbalance price. Shaded: the quarters the battery sold (green) or bought (red). "
           "Click a quarter to see its values; click it again to clear.")
chart(trades[["price", "forecast"]].set_axis(["Realised imbalance", "Forecast (served)"], axis=1),
      ctx=ctx, y_label="€/MWh", step=True, height=360,
      colors={"Realised imbalance": SERIES_COLORS["y_true"], "Forecast (served)": SERIES_COLORS["y_pred"]},
      spans=side.to_frame("kind"), span_colors=TRADE_COLORS)

c_power, c_soc = st.columns(2, gap="medium")
with c_power:
    chart(ctx.resample(df[["net_mw"]].rename(columns={"net_mw": "Net power"})),
          ctx=ctx, y_label="MW", step=True, colors={"Net power": _WONG[5]})
with c_soc:
    # soc_after is the state at the end of the quarter, so it is drawn at its close.
    soc = df[["soc_after_mwh", "budget_after_mwh"]].set_axis(["SoC", "Budget left"], axis=1)
    soc.index = soc.index + pd.Timedelta(minutes=15)
    chart(ctx.resample(soc), ctx=ctx, y_label="MWh",
          colors={"SoC": _WONG[1], "Budget left": _WONG[0]})

if (idle := df[df["status"] != "ok"]).size:
    st.warning(f"{len(idle)} idle quarter(s): " + ", ".join(sorted(idle["status"].unique())))

table = df[["source", "status", "forecast", "price", "net_mw", "soc_after_mwh",
            "budget_after_mwh", "revenue"]].rename(columns={
    "forecast": "Forecast €/MWh", "price": "Realised €/MWh", "net_mw": "Net MW",
    "soc_after_mwh": "SoC MWh", "budget_after_mwh": "Budget MWh", "revenue": "Revenue €"})
hour_table(table, ctx=ctx, filename=f"battery_{ctx.zone}_{ctx.day}.csv",
           fmt={c: "{:.2f}" for c in table.columns if c not in ("source", "status")})

st.subheader(f"Trading revenue, last {PNL_DAYS} days")
first, last = replace(ctx, day=ctx.day - dt.timedelta(days=PNL_DAYS - 1)).window_utc(PNL_DAYS)
hist = load(ctx.zone, first, last)
# Settled trades summed per 4-hour block of market time: one quarter-wide bar per trade
# over 7 days was too thin to read. Each block starts where the previous one ended.
w = hist[(hist["net_mw"].abs() > 1e-6) & hist["revenue"].notna()].copy()
if len(w):
    w["time"] = to_display(w.index, ctx.tz).floor(f"{BLOCK_HOURS}h")
    w["sold"], w["bought"] = DT * w["net_mw"].clip(lower=0), DT * (-w["net_mw"]).clip(lower=0)
    w["sell_eur"], w["buy_eur"] = w["revenue"].where(w["net_mw"] > 0, 0.0), w["revenue"].where(w["net_mw"] < 0, 0.0)
    b = w.groupby("time").agg(revenue=("revenue", "sum"), sold=("sold", "sum"), bought=("bought", "sum"),
                              sell_eur=("sell_eur", "sum"), buy_eur=("buy_eur", "sum")).reset_index()
    b["sell_price"] = (b["sell_eur"] / b["sold"]).where(b["sold"] > 0)
    b["buy_price"] = (-b["buy_eur"] / b["bought"]).where(b["bought"] > 0)
    b["end"] = b["time"] + pd.Timedelta(hours=BLOCK_HOURS)
    b["total"] = b["revenue"].cumsum()
    b["start"] = b["total"] - b["revenue"]
    b["result"] = b["revenue"].ge(0).map({True: "Gain", False: "Loss"})
    tip = [alt.Tooltip("time:T", title="From", format="%a %d %b %H:%M"),
           alt.Tooltip("end:T", title="To", format="%H:%M"),
           alt.Tooltip("sold:Q", title="MWh sold", format=".2f"),
           alt.Tooltip("sell_price:Q", title="Mean sell €/MWh", format=".2f"),
           alt.Tooltip("bought:Q", title="MWh bought", format=".2f"),
           alt.Tooltip("buy_price:Q", title="Mean buy €/MWh", format=".2f"),
           alt.Tooltip("revenue:Q", title="Block revenue €", format=".2f"),
           alt.Tooltip("total:Q", title="Running total €", format=".2f")]
    domain = [t.isoformat() for t in to_display(pd.DatetimeIndex([first, last]), ctx.tz)]
    st.altair_chart(alt.layer(
        alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#888888", strokeDash=[2, 2]).encode(y="y:Q"),
        alt.Chart(b).mark_rect(stroke="white", strokeWidth=1).encode(
            x=alt.X("time:T", title=None, axis=alt.Axis(format="%a %d %b", labelAngle=0, tickCount="day"),
                    scale=alt.Scale(domain=domain)),
            x2="end:T",
            y=alt.Y("start:Q", title="€, running total"), y2="total:Q",
            color=alt.Color("result:N", title=None, legend=alt.Legend(orient="top", direction="horizontal"))
                     .scale(domain=["Gain", "Loss"], range=[TRADE_COLORS["Sold"], TRADE_COLORS["Bought"]]),
            tooltip=tip),
    ).properties(height=300), width="stretch")
    st.caption(f"Settled trades of the {PNL_DAYS} days to {ctx.day:%d %b}, summed per {BLOCK_HOURS}-hour block. "
               "Each block starts where the previous one left the running revenue: green a net gain "
               "(mostly selling), red a net cost (mostly buying). "
               f"**Total {w['revenue'].sum():.2f} €** from {int((w['net_mw'] > 0).sum())} sell and "
               f"{int((w['net_mw'] < 0).sum())} buy quarters. Hover a block for volumes and prices.")
else:
    st.caption("No settled trade in this period yet.")
