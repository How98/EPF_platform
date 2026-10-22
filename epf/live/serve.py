"""What the imbalance job serves for a quarter: the fallback chain E2 -> E1 -> DA spot,
and the served quantile grid remapped through the day's PIT map."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from epf.evaluation.recalibration import pit_tau, read_at_levels
from epf.live.paths import ARTIFACT_CONFIGS, REGION
from epf.evaluation.runner import PERCENTILE_COLUMNS, PERCENTILES
from epf.live.tables import LOG_TABLE, PIT_TABLE, TAU_COLS, memo_row

LOG = logging.getLogger("imbalance_update")

# Live PIT remap: one map per model per day, from that model's own logged forecasts
# of the PIT_WINDOW_DAYS before the day and the realised prices; fewer than
# PIT_MIN_DAYS days -> the raw grid is served. As the daily fit, a day's map exists
# from DAY_ROLLOVER (the 23:45 price is out by ~00:30); quarters issued earlier use
# the previous day's. Applied to the served row only; y_pred (the dispatch input) is
# never remapped.
PIT_WINDOW_DAYS, PIT_MIN_DAYS = 60, 14
DAY_ROLLOVER = pd.Timedelta(minutes=35)


def spot_price(con, target: pd.Timestamp) -> float | None:
    """DA price of the quarter (quarter-hourly since 2025-10-01, hourly before)."""
    row = con.execute("""SELECT price_eur_mwh FROM day_ahead_prices
        WHERE region = ? AND timestamp_utc <= ? AND timestamp_utc > ?
        ORDER BY timestamp_utc DESC LIMIT 1""",
        [REGION, target, target - pd.Timedelta(hours=1)]).fetchone()
    return None if row is None else row[0]


def serve(pred: pd.DataFrame, spot: float | None) -> dict:
    """Fallback chain E2 -> E1 -> DA spot. The served row carries the chosen model's
    forecast; `status` says why when it is a fallback."""
    by = pred.set_index("model")
    why = []
    for name in ARTIFACT_CONFIGS:
        status = by["status"].get(name, "missing")
        if status == "ok":
            row = by.loc[name].to_dict()
            row.update(model="served", source=name,
                       status="ok" if not why else "fallback: " + "; ".join(why))
            return row
        why.append(f"{name} {status}")
    return {"model": "served", "source": "spot", "y_pred": spot,
            "status": "fallback: " + "; ".join(why) + ("" if spot is not None else "; no spot")}


def _pit_row(con, model: str, day: pd.Timestamp) -> dict | None:
    """The PIT map of (model, day) from the window before `day`; None when too short."""
    cal = con.execute(f"""SELECT f.timestamp_utc, p.imbalance_price_eur_mwh AS y,
            {", ".join(f"f.{c}" for c in PERCENTILE_COLUMNS)}
        FROM {LOG_TABLE} f JOIN imbalance_prices p
          ON p.timestamp_utc = f.timestamp_utc AND p.region = f.region
        WHERE f.region = ? AND f.model = ? AND f.status IN ('ok', 'backtest')
          AND f.timestamp_utc >= ? AND f.timestamp_utc < ?
          AND p.imbalance_price_eur_mwh IS NOT NULL AND f.{PERCENTILE_COLUMNS[0]} IS NOT NULL
        ORDER BY f.timestamp_utc""",
        [REGION, model, day - pd.Timedelta(days=PIT_WINDOW_DAYS), day]).df()
    # .df() hands TIMESTAMPTZ back in the session time zone: count UTC days
    n_days = cal["timestamp_utc"].dt.tz_convert("UTC").dt.floor("D").nunique() if len(cal) else 0
    if n_days < PIT_MIN_DAYS:
        LOG.warning("PIT map %s %s: %d days of history (< %d); serving the raw grid.",
                    model, day.date(), n_days, PIT_MIN_DAYS)
        return None
    tau = pit_tau(cal["y"].to_numpy(float), cal[PERCENTILE_COLUMNS].to_numpy(float), PERCENTILES,
                  seed=int(day.timestamp()) // 86400)
    return {"timestamp_utc": day, "region": REGION, "model": model, "n_days": n_days,
            "n_rows": len(cal), **dict(zip(TAU_COLS, tau))}


def pit_map(con, model: str, day: pd.Timestamp) -> np.ndarray | None:
    """tau' for (model, day): stored, or computed from the window and stored."""
    row = memo_row(con, PIT_TABLE, {"timestamp_utc": day, "region": REGION, "model": model},
                   lambda: _pit_row(con, model, day))
    return None if row is None else np.array([row[c] for c in TAU_COLS], dtype=float)


def remap_served(con, served: dict, now: pd.Timestamp) -> dict:
    """The served model's quantile grid read at its day's tau'. Spot has no grid."""
    if served["source"] not in ARTIFACT_CONFIGS:
        return served
    day = (now - DAY_ROLLOVER).floor("D")
    tau = pit_map(con, served["source"], day)
    if tau is not None:
        Q = np.array([[served[c] for c in PERCENTILE_COLUMNS]], dtype=float)
        served = {**served, **dict(zip(PERCENTILE_COLUMNS, read_at_levels(Q, PERCENTILES, tau)[0])), "pit_day": day}
    return served
