"""Battery: the simulated 1 MW / 2 MWh battery the live job dispatches every quarter.

Reads `battery_dispatch` (one row per committed quarter; a quarter with no row was
idle because the job was down). Revenue is settled on the realised imbalance price,
DT * net MW * price, joined here because the job never stores it.
"""

import altair as alt
import pandas as pd
import streamlit as st
import yaml

from epf import PROJECT_ROOT
from epf.battery import DT, delivery_day
from epf.evaluation.palette import _WONG
from epf.data.forecasts import has_table
from epf.ui import connect, db_exists, run_query
from shell import MARKET_TZ, chart, context_bar, hour_table, kpi_row

PNL_DAYS = 30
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

st.subheader(f"Daily revenue, last {PNL_DAYS} days")
hist = load(ctx.zone, end - pd.Timedelta(days=PNL_DAYS), end)
if hist["revenue"].notna().any():
    daily = (hist.groupby(hist.index.map(lambda t: delivery_day(t)[0].tz_convert(MARKET_TZ).date()))
             .agg(revenue=("revenue", "sum"), settled=("revenue", "count"), quarters=("net_mw", "size"))
             .rename_axis("day").reset_index())
    daily["day"] = pd.to_datetime(daily["day"])
    st.altair_chart(alt.Chart(daily).mark_bar().encode(
        x=alt.X("day:T", title=None, axis=alt.Axis(format="%d %b")),
        y=alt.Y("revenue:Q", title="€"),
        color=alt.condition("datum.revenue >= 0", alt.value(_WONG[1]), alt.value(_WONG[4])),
        tooltip=[alt.Tooltip("day:T", format="%Y-%m-%d"), alt.Tooltip("revenue:Q", format=".2f"),
                 "settled:Q", "quarters:Q"],
    ).properties(height=220), width="stretch")
    st.caption("A day's bar sums its settled quarters only; hover for how many of its rows that is.")
else:
    st.caption("No settled quarter in this period yet.")
