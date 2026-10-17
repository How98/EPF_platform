"""The imbalance job's tables in the forecasts database (`fc`), created once at boot."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from epf import DB_PATH
from epf.data.database import WRITE_LOCK, insert_df
from epf.data.forecasts import connect, has_table
from epf.evaluation.runner import quantile_column
from epf.live.paths import REGION

LOG = logging.getLogger("imbalance_update")

# Forecast log, written by the server (the predict subprocess cannot open the DB).
# One row per (quarter, model): 'e2' / 'e1' as the subprocess returned them, and
# 'served' = the fallback chain's choice, `source` naming the model behind it.
# Realised prices are joined from imbalance_prices when needed, never stored here.
LOG_TABLE = "fc.imbalance_forecasts"
LEVELS = np.arange(1, 100) / 100
QCOLS = [quantile_column(a) for a in LEVELS]
LOG_VALUES = ["y_pred", "y_pred_mixmed", "y_pred_mean", "p_down", "p_at", "p_up",
              "spread_down_med", "spread_up_med", "spread_down_mean", "spread_up_mean",
              *QCOLS]
LOG_COLUMNS = ["timestamp_utc", "region", "model", "issued_utc", "source", "status",
               "model_day", "trained_through", "pit_day", *LOG_VALUES]
LOG_DDL = f"""CREATE TABLE IF NOT EXISTS {LOG_TABLE} (
    timestamp_utc TIMESTAMPTZ NOT NULL, region VARCHAR NOT NULL, model VARCHAR NOT NULL,
    issued_utc TIMESTAMPTZ, source VARCHAR, status VARCHAR, model_day TIMESTAMPTZ,
    trained_through TIMESTAMPTZ, pit_day TIMESTAMPTZ,
    {", ".join(f"{c} DOUBLE" for c in LOG_VALUES)},
    PRIMARY KEY (timestamp_utc, region, model))"""

# One PIT map (tau' per level) per model per day; see serve.pit_map.
PIT_TABLE = "fc.imbalance_pit_map"
TAU_COLS = [f"tau_{c}" for c in QCOLS]
PIT_DDL = f"""CREATE TABLE IF NOT EXISTS {PIT_TABLE} (
    timestamp_utc TIMESTAMPTZ NOT NULL, region VARCHAR NOT NULL, model VARCHAR NOT NULL,
    n_days INTEGER, n_rows INTEGER,
    {", ".join(f"{c} DOUBLE" for c in TAU_COLS)},
    PRIMARY KEY (timestamp_utc, region, model))"""

# Simulated battery, one row per decided quarter; see dispatch.dispatch.
DISPATCH_TABLE = "fc.battery_dispatch"
DISPATCH_DDL = f"""CREATE TABLE IF NOT EXISTS {DISPATCH_TABLE} (
    timestamp_utc TIMESTAMPTZ NOT NULL, region VARCHAR NOT NULL, issued_utc TIMESTAMPTZ,
    source VARCHAR, status VARCHAR, forecast DOUBLE, charge_mw DOUBLE, discharge_mw DOUBLE,
    net_mw DOUBLE, soc_before_mwh DOUBLE, soc_after_mwh DOUBLE, budget_before_mwh DOUBLE,
    budget_after_mwh DOUBLE, PRIMARY KEY (timestamp_utc, region))"""

# One drift report per day; see drift.check_drift.
DRIFT_TABLE = "fc.imbalance_drift"
DRIFT_DDL = f"""CREATE TABLE IF NOT EXISTS {DRIFT_TABLE} (
    timestamp_utc TIMESTAMPTZ NOT NULL, region VARCHAR NOT NULL, status VARCHAR,
    n_quarters INTEGER, share_down DOUBLE, share_at DOUBLE, share_up DOUBLE,
    train_down DOUBLE, train_at DOUBLE, train_up DOUBLE, max_share_diff_pp DOUBLE,
    n_served INTEGER, mae DOUBLE, mae_ratio DOUBLE, pit_cov_50 DOUBLE, pit_cov_90 DOUBLE,
    PRIMARY KEY (timestamp_utc, region))"""

LIVE_TABLES = {LOG_TABLE: LOG_DDL, PIT_TABLE: PIT_DDL, DISPATCH_TABLE: DISPATCH_DDL,
               DRIFT_TABLE: DRIFT_DDL}


def ensure_tables(db_path: Path | str = DB_PATH) -> None:
    """Create the live tables, and move any left in the market database from before
    the forecasts database (adding the region): copy, check the counts, then drop
    the original. One transaction may write to one file only, so the drop is a
    second step; a crash between the two leaves both copies and the next run
    finishes the move. Idempotent; run at boot, before the first quarter."""
    with WRITE_LOCK, connect(db_path) as con:
        for table, ddl in LIVE_TABLES.items():
            con.execute(ddl)
            name = table.removeprefix("fc.")
            if not has_table(con, name):
                continue
            cols = [r[0] for r in con.execute(f"DESCRIBE {name}").fetchall()]
            con.execute(f"""INSERT INTO {table} ({", ".join(cols)}, region)
                SELECT {", ".join(cols)}, ? FROM {name} ON CONFLICT DO NOTHING""", [REGION])
            old, new = (con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in (name, table))
            if new < old:
                raise RuntimeError(f"{name}: {new} rows copied of {old}; the original is kept")
            con.execute(f"DROP TABLE {name}")
            LOG.info("Moved %s to the forecasts database: %d rows.", name, old)


def memo_row(con, table: str, key: dict, compute: Callable[[], dict | None]) -> dict | None:
    """The row of `table` at `key`: stored, or computed, stored and returned. A
    `compute` returning None stores nothing (the next call computes again)."""
    cur = con.execute(f"SELECT * FROM {table} WHERE {' AND '.join(f'{k} = ?' for k in key)}",
                      list(key.values()))
    row = cur.fetchone()
    if row is not None:
        return dict(zip([d[0] for d in cur.description], row))
    row = compute()
    if row is not None:
        insert_df(con, table, pd.DataFrame([row]), list(key))
    return row
