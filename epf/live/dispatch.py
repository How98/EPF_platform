"""Simulated battery dispatch: battery.plan one quarter at a time. State lives in
fc.battery_dispatch; a quarter with no row (job down) was idle. Revenue = 0.25 h ×
net_mw × realised price, joined when read, never stored."""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from epf.battery import Battery, delivery_day, plan, step
from epf.live.paths import BATTERY_CONFIG, REGION
from epf.live.tables import DISPATCH_TABLE, memo_row


def battery() -> Battery:
    with open(BATTERY_CONFIG, encoding="utf-8") as fh:
        return Battery(**yaml.safe_load(fh)["battery"])


def day_spot(con, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """DA price of every quarter in [start, end) (an hourly price, before 2025-10-01,
    held across its own hour only — as serve.spot_price)."""
    grid = pd.date_range(start, end, freq="15min", inclusive="left")
    df = con.execute("""SELECT timestamp_utc, price_eur_mwh FROM day_ahead_prices
        WHERE region = ? AND timestamp_utc > ? AND timestamp_utc < ?""",
        [REGION, start - pd.Timedelta(hours=1), end]).df()
    s = df.set_index(pd.to_datetime(df["timestamp_utc"], utc=True))["price_eur_mwh"].sort_index()
    return s.reindex(s.index.union(grid)).ffill(limit=3).reindex(grid)


def _decide(con, target: pd.Timestamp, forecast: float | None, source: str,
            issued: pd.Timestamp, b: Battery) -> dict:
    day, end = delivery_day(target)
    prev = con.execute(f"""SELECT soc_after_mwh, budget_after_mwh FROM {DISPATCH_TABLE}
        WHERE region = ? AND timestamp_utc >= ? AND timestamp_utc < ?
        ORDER BY timestamp_utc DESC LIMIT 1""", [REGION, day, target]).fetchone()
    soc, budget = prev or (b.soc0 * b.energy_mwh, b.cycles_per_day * b.energy_mwh)
    rest = day_spot(con, day, end).loc[target + pd.Timedelta(minutes=15):]   # the quarters after target
    c = d = 0.0
    status = "ok"
    if forecast is None or not np.isfinite(forecast) or rest.isna().any():
        status = "idle: no forecast" if forecast is None or not np.isfinite(forecast) else "idle: spot missing"
    else:
        try:
            cs, ds = plan(np.r_[forecast, rest.to_numpy()], b, soc, budget)
            c, d = float(cs[0]), float(ds[0])
        except RuntimeError as exc:                       # e.g. after missed quarters
            status = f"idle: {exc}"
    soc2, budget2 = step(b, soc, budget, c, d)
    return {"timestamp_utc": target, "region": REGION, "issued_utc": issued, "source": source,
            "status": status,
            "forecast": forecast, "charge_mw": c, "discharge_mw": d, "net_mw": d - c,
            "soc_before_mwh": soc, "soc_after_mwh": soc2, "budget_before_mwh": budget,
            "budget_after_mwh": budget2}


def dispatch(con, target: pd.Timestamp, forecast: float | None, source: str,
             issued: pd.Timestamp, b: Battery) -> dict:
    """Commit quarter `target`: plan on [forecast, DA spot to the end of the local
    delivery day — published the day before] from the day's last committed state
    (soc0 and a full budget at its start).
    A quarter already decided is returned unchanged; one that cannot be planned
    (no forecast, a missing spot, an infeasible MILP) is idle with a status."""
    return memo_row(con, DISPATCH_TABLE, {"timestamp_utc": target, "region": REGION},
                    lambda: _decide(con, target, forecast, source, issued, b))
