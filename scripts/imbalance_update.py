"""Quarter-hourly imbalance job: refresh the balancing feeds, build the artifact tails,
predict (scripts/imbalance_live.py, in a subprocess), serve through the fallback chain,
log, remap the quantiles and dispatch the battery. run.py runs it every quarter.

    python -m scripts.imbalance_update      # one quarter
    python -m scripts.imbalance_update --seed-backtest   # once, before go-live

Like daily_update, this runs in the process that holds the DuckDB file; it writes
only through `_insert_df`, which takes `WRITE_LOCK` per write.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from epf import DB_PATH, FEATURES_DIR, OPERATIONAL_DIR, PROJECT_ROOT
from epf.battery import Battery, _step, delivery_day, plan
from epf.data.database import WRITE_LOCK, _insert_df, add_energinet
from epf.data.energinet import EDS_DATASETS, download_energinet
from epf.data.forecasts import connect, has_table
from epf.evaluation.runner import quantile_column
from epf.features.imbalance import ImbalanceConfig, build_imbalance_frame, write_artifact
from epf.logs import setup_logging
from scripts.recalibrate_quantiles import pit_tau, pit_values, read_at_levels

LOG = logging.getLogger("imbalance_update")

# The three feeds the features read. PowerSystemRightNow last: the calls are paced
# (REQUEST_INTERVAL_SEC), so the 1-minute feed is fetched freshest.
LIVE_DATASETS = ("ImbalancePrice", "MfrrEnergyActivationMarket", "PowerSystemRightNow")

# Served model's inputs first; E1 covers the 1-minute feed's gaps.
ARTIFACT_CONFIGS = {
    "e2": PROJECT_ROOT / "configs" / "dk1_imbalance_features.yaml",
    "e1": PROJECT_ROOT / "configs" / "dk1_imbalance_features_e1.yaml",
}
REGION = ImbalanceConfig.from_yaml(ARTIFACT_CONFIGS["e2"]).region

LOOKBACK_MIN = 75        # the 60-min realtime window + delay; also re-fills late values
LOOKAHEAD_MIN = 60       # mFRR activation totals are out before the quarter opens
MAX_CATCHUP_DAYS = 7     # after downtime; longer gaps are a Data Manager backfill
LOCK_TIMEOUT_SEC = 180   # then forecast from what is stored
TAIL_DAYS = 2.0          # incremental rebuild; covers rows an earlier build dropped for a late feed
LIVE_DIR = OPERATIONAL_DIR / "imbalance"   # tails, models, predictions (on the volume)
PREDICTION = LIVE_DIR / "prediction.parquet"   # predict subprocess -> server
LEAD_TIME = pd.Timedelta(minutes=15)       # h: issued at W, forecasts the quarter opening at W + h
PREDICT_TIMEOUT_SEC = 300

# Forecast log, written by this process (the predict subprocess cannot open the DB).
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

# Live PIT remap: one map per model per day, from that
# model's own logged forecasts of the PIT_WINDOW_DAYS before the day and the realised
# prices; fewer than PIT_MIN_DAYS days -> the raw grid is served. As the daily fit,
# a day's map exists from DAY_ROLLOVER (the 23:45 price is out by ~00:30); quarters
# issued earlier use the previous day's. Applied to the served row only; y_pred
# (the dispatch input) is never remapped.
PIT_TABLE = "fc.imbalance_pit_map"
PIT_WINDOW_DAYS, PIT_MIN_DAYS = 60, 14
DAY_ROLLOVER = pd.Timedelta(minutes=35)
TAU_COLS = [f"tau_{c}" for c in QCOLS]
PIT_DDL = f"""CREATE TABLE IF NOT EXISTS {PIT_TABLE} (
    timestamp_utc TIMESTAMPTZ NOT NULL, region VARCHAR NOT NULL, model VARCHAR NOT NULL,
    n_days INTEGER, n_rows INTEGER,
    {", ".join(f"{c} DOUBLE" for c in TAU_COLS)},
    PRIMARY KEY (timestamp_utc, region, model))"""
# Simulated dispatch: battery.mpc_day one quarter at a
# time. State lives in the table; a quarter with no row (job down) was idle. Revenue
# = DT * net_mw * realised price, joined when read, never stored.
DISPATCH_TABLE = "fc.battery_dispatch"
DISPATCH_DDL = f"""CREATE TABLE IF NOT EXISTS {DISPATCH_TABLE} (
    timestamp_utc TIMESTAMPTZ NOT NULL, region VARCHAR NOT NULL, issued_utc TIMESTAMPTZ,
    source VARCHAR, status VARCHAR, forecast DOUBLE, charge_mw DOUBLE, discharge_mw DOUBLE,
    net_mw DOUBLE, soc_before_mwh DOUBLE, soc_after_mwh DOUBLE, budget_before_mwh DOUBLE,
    budget_after_mwh DOUBLE, PRIMARY KEY (timestamp_utc, region))"""
BATTERY_CONFIG = PROJECT_ROOT / "configs" / "battery.yaml"

# Drift: daily, the last DRIFT_DAYS' regime shares
# (realised price below / at / above the spot) vs the served model's training sample,
# warn beyond DRIFT_SHARE_PP; and the served forecast's MAE / PIT coverage over the
# same days vs the backtest (two_stage_h15_e2_tuned, weighted rule), warn when the
# MAE is more than DRIFT_MAE_RATIO worse. Report only: nothing is switched off.
DRIFT_TABLE = "fc.imbalance_drift"
DRIFT_DAYS, DRIFT_SHARE_PP, DRIFT_MAE_RATIO = 7, 10.0, 1.25
DRIFT_REF = {"mae": 42.85, "pit_cov_50": 0.50, "pit_cov_90": 0.90}
DRIFT_TOL = 0.01            # EUR/MWh, as two_stage's `tol`: |price - spot| <= tol is "at"
DRIFT_DDL = f"""CREATE TABLE IF NOT EXISTS {DRIFT_TABLE} (
    timestamp_utc TIMESTAMPTZ NOT NULL, region VARCHAR NOT NULL, status VARCHAR,
    n_quarters INTEGER, share_down DOUBLE, share_at DOUBLE, share_up DOUBLE,
    train_down DOUBLE, train_at DOUBLE, train_up DOUBLE, max_share_diff_pp DOUBLE,
    n_served INTEGER, mae DOUBLE, mae_ratio DOUBLE, pit_cov_50 DOUBLE, pit_cov_90 DOUBLE,
    PRIMARY KEY (timestamp_utc, region))"""

BACKTEST_RUNS = {"e2": "results/imbalance/two_stage_h15_e2_tuned",
                 "e1": "results/imbalance/two_stage_h15_e1_grid"}
LIVE_TABLES = {LOG_TABLE: LOG_DDL, PIT_TABLE: PIT_DDL, DISPATCH_TABLE: DISPATCH_DDL,
               DRIFT_TABLE: DRIFT_DDL}


def migrate_live_tables(db_path: Path | str = DB_PATH) -> None:
    """Move the live tables from the market database into the forecasts database,
    adding the region: copy, check the counts, then drop the original. One
    transaction may write to one file only, so the drop is a second step; a crash
    between the two leaves both copies and the next run finishes the move."""
    with WRITE_LOCK, connect(db_path) as con:
        for table, ddl in LIVE_TABLES.items():
            name = table.removeprefix("fc.")
            if not has_table(con, name):
                continue
            con.execute(ddl)
            cols = [r[0] for r in con.execute(f"DESCRIBE {name}").fetchall()]
            con.execute(f"""INSERT INTO {table} ({", ".join(cols)}, region)
                SELECT {", ".join(cols)}, ? FROM {name} ON CONFLICT DO NOTHING""", [REGION])
            old, new = (con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in (name, table))
            if new < old:
                raise RuntimeError(f"{name}: {new} rows copied of {old}; the original is kept")
            con.execute(f"DROP TABLE {name}")
            LOG.info("Moved %s to the forecasts database: %d rows.", name, old)


def fetch_window(now: pd.Timestamp, last_stored: pd.Timestamp | None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[start, end) to download: the trailing LOOKBACK_MIN, reaching back to the
    last stored row after downtime (capped at MAX_CATCHUP_DAYS)."""
    now = now.floor("min")
    start = now - pd.Timedelta(minutes=LOOKBACK_MIN)
    if last_stored is not None:
        start = min(start, max(last_stored, now - pd.Timedelta(days=MAX_CATCHUP_DAYS)))
    return start, now + pd.Timedelta(minutes=LOOKAHEAD_MIN)


def _last_stored(db_path: Path) -> pd.Timestamp | None:
    """Oldest of the live tables' newest rows — where a catch-up has to start."""
    tables = [EDS_DATASETS[d].table for d in LIVE_DATASETS]
    with connect(db_path) as con:
        last = [con.execute(f"SELECT max(timestamp_utc) FROM {t} WHERE region = ?",
                            [REGION]).fetchone()[0] for t in tables]
    if any(t is None for t in last):
        return None
    return pd.Timestamp(min(last)).tz_convert("UTC")


def refresh_balancing(now: pd.Timestamp | None = None, db_path: Path | str = DB_PATH) -> bool:
    """Download the live feeds and upsert them. False when nothing was written
    (lock not obtained) — the caller then builds from what is stored."""
    db_path = Path(db_path)
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    start, end = fetch_window(now, _last_stored(db_path))
    LOG.debug("Balancing feeds %s .. %s (end exclusive)", start, end)
    # Network time outside the lock; download errors are logged per chunk and skipped.
    frames = download_energinet(f"{start:%Y-%m-%dT%H:%M}", f"{end:%Y-%m-%dT%H:%M}",
                                datasets=list(LIVE_DATASETS), regions=(REGION,))
    if not WRITE_LOCK.acquire(timeout=LOCK_TIMEOUT_SEC):
        LOG.warning("DB write lock busy > %d s; this quarter uses the stored data.",
                    LOCK_TIMEOUT_SEC)
        return False
    try:
        with connect(db_path) as con:
            add_energinet(con, frames=frames)
    finally:
        WRITE_LOCK.release()
    return True


def artifact_path(name: str) -> Path:
    return FEATURES_DIR / ImbalanceConfig.from_yaml(ARTIFACT_CONFIGS[name]).output_path.name


def tail_path(name: str) -> Path:
    return LIVE_DIR / f"tail_{name}.parquet"


def build_tails(now: pd.Timestamp | None = None, db_path: Path | str = DB_PATH,
                tail_days: float = TAIL_DAYS) -> dict[str, pd.Timestamp | None]:
    """Rebuild the newest rows of every artifact from the DB into LIVE_DIR/tail_<name>
    -> {name: last quarter it carries} (None when the build failed). Only the
    tail: the predict subprocess splices it into the full artifact (the full
    read/rewrite would stay resident in this process). One failing build must not
    cost the other: E1 exists to cover E2's feed gaps."""
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, path in ARTIFACT_CONFIGS.items():
        try:
            df = build_imbalance_frame(ImbalanceConfig.from_yaml(path), db_path,
                                       since=now - pd.Timedelta(days=tail_days))
            write_artifact(df, tail_path(name))
            out[name] = df.index.max() if len(df) else None
            LOG.debug("Tail %s: %d rows through %s", name, len(df), out[name])
        except Exception:
            LOG.exception("Tail %s: build failed.", name)
            out[name] = None
    return out


def run_predict(target: pd.Timestamp) -> pd.DataFrame:
    """The predict subprocess -> its rows; a crashed or timed-out child (or a stale
    file) becomes an error row per model, so the chain still falls back to spot."""
    PREDICTION.unlink(missing_ok=True)
    try:
        proc = subprocess.run([sys.executable, "-m", "scripts.imbalance_live", "predict",
                               "--target", target.isoformat()], cwd=PROJECT_ROOT,
                              timeout=PREDICT_TIMEOUT_SEC)
        out = pd.read_parquet(PREDICTION)
        if not (out["target_utc"] == target).all():
            raise ValueError(f"prediction file is for {out['target_utc'].iloc[0]}")
        if proc.returncode:   # no model served; the quarter line says why
            LOG.debug("predict exited %d", proc.returncode)
        return out
    except Exception as exc:                              # noqa: BLE001 - becomes a status
        LOG.exception("Predict subprocess failed for %s.", target)
        return pd.DataFrame({"target_utc": target, "model": list(ARTIFACT_CONFIGS),
                             "status": f"error: subprocess: {type(exc).__name__}"})


def spot_price(con, target: pd.Timestamp) -> float | None:
    """DA price of the quarter (quarter-hourly since 2025-10-01, hourly before)."""
    row = con.execute("""SELECT price_eur_mwh FROM day_ahead_prices
        WHERE region = ? AND timestamp_utc <= ? AND timestamp_utc > ?
        ORDER BY timestamp_utc DESC LIMIT 1""",
        [REGION, target, target - pd.Timedelta(hours=1)]).fetchone()
    return None if row is None else row[0]


def serve(pred: pd.DataFrame, spot: float | None) -> dict:
    """Fallback chain E2 -> E1 -> DA spot. The served row
    carries the chosen model's forecast; `status` says why when it is a fallback."""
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


def log_forecasts(rows: list[dict], target: pd.Timestamp, issued: pd.Timestamp,
                  db_path: Path | str = DB_PATH) -> None:
    df = pd.DataFrame(rows).reindex(columns=LOG_COLUMNS)
    df["timestamp_utc"], df["issued_utc"], df["region"] = target, issued, REGION
    df["source"] = df["source"].fillna(df["model"])
    for c in ("model_day", "trained_through", "pit_day"):         # all-NaN when every model failed
        df[c] = pd.to_datetime(df[c], utc=True)
    df[LOG_VALUES] = df[LOG_VALUES].astype("float64")
    with WRITE_LOCK, connect(db_path) as con:
        con.execute(LOG_DDL)
        # Fill-missing upsert: a re-run for the same quarter keeps the forecast as first issued.
        _insert_df(con, LOG_TABLE, df, ["timestamp_utc", "region", "model"])


def pit_map(con, model: str, day: pd.Timestamp) -> np.ndarray | None:
    """tau' for (model, day): stored, or computed from the window and stored."""
    with WRITE_LOCK:
        con.execute(PIT_DDL)
        con.execute(LOG_DDL)
    row = con.execute(f"SELECT {', '.join(TAU_COLS)} FROM {PIT_TABLE} "
                      "WHERE timestamp_utc = ? AND region = ? AND model = ?",
                      [day, REGION, model]).fetchone()
    if row is not None:
        return np.array(row, dtype=float)
    cal = con.execute(f"""SELECT f.timestamp_utc, p.imbalance_price_eur_mwh AS y,
            {", ".join(f"f.{c}" for c in QCOLS)}
        FROM {LOG_TABLE} f JOIN imbalance_prices p
          ON p.timestamp_utc = f.timestamp_utc AND p.region = f.region
        WHERE f.region = ? AND f.model = ? AND f.status IN ('ok', 'backtest')
          AND f.timestamp_utc >= ? AND f.timestamp_utc < ?
          AND p.imbalance_price_eur_mwh IS NOT NULL AND f.{QCOLS[0]} IS NOT NULL""",
        [REGION, model, day - pd.Timedelta(days=PIT_WINDOW_DAYS), day]).df()
    # .df() hands TIMESTAMPTZ back in the session time zone: count UTC days
    n_days = cal["timestamp_utc"].dt.tz_convert("UTC").dt.floor("D").nunique() if len(cal) else 0
    if n_days < PIT_MIN_DAYS:
        LOG.warning("PIT map %s %s: %d days of history (< %d); serving the raw grid.",
                    model, day.date(), n_days, PIT_MIN_DAYS)
        return None
    tau = pit_tau(cal["y"].to_numpy(float), cal[QCOLS].to_numpy(float), LEVELS,
                  seed=int(day.timestamp()) // 86400)
    _insert_df(con, PIT_TABLE, pd.DataFrame([[day, REGION, model, n_days, len(cal), *tau]],
               columns=["timestamp_utc", "region", "model", "n_days", "n_rows", *TAU_COLS]),
               ["timestamp_utc", "region", "model"])
    return tau


def remap_served(con, served: dict, now: pd.Timestamp) -> dict:
    """The served model's quantile grid read at its day's tau'. Spot has no grid."""
    if served["source"] not in ARTIFACT_CONFIGS:
        return served
    day = (now - DAY_ROLLOVER).floor("D")
    tau = pit_map(con, served["source"], day)
    if tau is not None:
        Q = np.array([[served[c] for c in QCOLS]], dtype=float)
        served = {**served, **dict(zip(QCOLS, read_at_levels(Q, LEVELS, tau)[0])), "pit_day": day}
    return served


def seed_log_from_backtest(db_path: Path | str = DB_PATH) -> None:
    """The backtest forecasts enter the log as status
    'backtest' so the PIT remap has its window from the first live day. Fill-missing
    upsert: never overwrites a live row."""
    for model, run in BACKTEST_RUNS.items():
        f = pd.read_parquet(PROJECT_ROOT / run / "forecasts.parquet")
        df = f.reindex(columns=LOG_VALUES).astype("float64")
        df.insert(0, "timestamp_utc", f.index)
        df["region"], df["model"], df["source"], df["status"] = REGION, model, model, "backtest"
        with connect(db_path) as con:
            with WRITE_LOCK:
                con.execute(LOG_DDL)
            n = _insert_df(con, LOG_TABLE, df.reset_index(drop=True),
                           ["timestamp_utc", "region", "model"])
        LOG.info("Seeded %s from %s: +%d rows", model, run, n)


def battery() -> Battery:
    with open(BATTERY_CONFIG, encoding="utf-8") as fh:
        return Battery(**yaml.safe_load(fh)["battery"])


def day_spot(con, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """DA price of every quarter in [start, end) (an hourly price, before 2025-10-01,
    held across its own hour only — as spot_price)."""
    grid = pd.date_range(start, end, freq="15min", inclusive="left")
    df = con.execute("""SELECT timestamp_utc, price_eur_mwh FROM day_ahead_prices
        WHERE region = ? AND timestamp_utc > ? AND timestamp_utc < ?""",
        [REGION, start - pd.Timedelta(hours=1), end]).df()
    s = df.set_index(pd.to_datetime(df["timestamp_utc"], utc=True))["price_eur_mwh"].sort_index()
    return s.reindex(s.index.union(grid)).ffill(limit=3).reindex(grid)


def dispatch(con, target: pd.Timestamp, forecast: float | None, source: str,
             issued: pd.Timestamp, b: Battery) -> dict:
    """Commit quarter `target`: plan on [forecast, DA spot to the end of the local
    delivery day — published the day before] from the day's last committed state
    (soc0 and a full budget at its start).
    A quarter already decided is returned unchanged; one that cannot be planned
    (no forecast, a missing spot, an infeasible MILP) is idle with a status."""
    with WRITE_LOCK:
        con.execute(DISPATCH_DDL)
    cols = [r[0] for r in con.execute(f"DESCRIBE {DISPATCH_TABLE}").fetchall()]
    done = con.execute(f"SELECT * FROM {DISPATCH_TABLE} WHERE timestamp_utc = ? AND region = ?",
                       [target, REGION]).fetchone()
    if done is not None:
        return dict(zip(cols, done))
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
    soc2, budget2 = _step(b, soc, budget, c, d)
    row = {"timestamp_utc": target, "region": REGION, "issued_utc": issued, "source": source,
           "status": status,
           "forecast": forecast, "charge_mw": c, "discharge_mw": d, "net_mw": d - c,
           "soc_before_mwh": soc, "soc_after_mwh": soc2, "budget_before_mwh": budget,
           "budget_after_mwh": budget2}
    _insert_df(con, DISPATCH_TABLE, pd.DataFrame([row]), ["timestamp_utc", "region"])
    return row


def check_drift(con, day: pd.Timestamp) -> dict | None:
    """The drift row for `day` (the DRIFT_DAYS before it): stored once, then returned.
    None until the served model has a training-sample record."""
    with WRITE_LOCK:
        con.execute(DRIFT_DDL)
        con.execute(LOG_DDL)
    cols = [r[0] for r in con.execute(f"DESCRIBE {DRIFT_TABLE}").fetchall()]
    done = con.execute(f"SELECT * FROM {DRIFT_TABLE} WHERE timestamp_utc = ? AND region = ?",
                       [day, REGION]).fetchone()
    if done is not None:
        return dict(zip(cols, done))
    side = LIVE_DIR / f"{next(iter(ARTIFACT_CONFIGS))}.json"
    if not side.exists():
        return None
    train = json.loads(side.read_text())["shares"]
    lo = day - pd.Timedelta(days=DRIFT_DAYS)
    spread = con.execute("""SELECT imbalance_price_eur_mwh - spot_price_eur_mwh FROM imbalance_prices
        WHERE region = ? AND timestamp_utc >= ? AND timestamp_utc < ?
          AND imbalance_price_eur_mwh IS NOT NULL AND spot_price_eur_mwh IS NOT NULL""",
        [REGION, lo, day]).fetchnumpy()
    spread = next(iter(spread.values())) if spread else np.array([])
    row = {"timestamp_utc": day, "region": REGION, "n_quarters": len(spread)}
    warn = []
    if len(spread):
        shares = {"down": np.mean(spread < -DRIFT_TOL), "at": np.mean(np.abs(spread) <= DRIFT_TOL),
                  "up": np.mean(spread > DRIFT_TOL)}
        diff = {k: 100 * (shares[k] - train[k]) for k in shares}
        row |= {f"share_{k}": v for k, v in shares.items()} | {f"train_{k}": train[k] for k in shares}
        row["max_share_diff_pp"] = max(abs(v) for v in diff.values())
        warn += [f"{k} {diff[k]:+.1f} pp" for k in diff if abs(diff[k]) > DRIFT_SHARE_PP]
    served = con.execute(f"""SELECT p.imbalance_price_eur_mwh AS y, f.y_pred, {", ".join(f"f.{c}" for c in QCOLS)}
        FROM {LOG_TABLE} f JOIN imbalance_prices p ON p.timestamp_utc = f.timestamp_utc AND p.region = f.region
        WHERE f.region = ? AND f.model = 'served' AND f.source <> 'spot' AND f.timestamp_utc >= ? AND f.timestamp_utc < ?
          AND p.imbalance_price_eur_mwh IS NOT NULL""", [REGION, lo, day]).df()
    row["n_served"] = len(served)
    if len(served):
        y = served["y"].to_numpy(float)
        row["mae"] = float(np.mean(np.abs(y - served["y_pred"].to_numpy(float))))
        row["mae_ratio"] = row["mae"] / DRIFT_REF["mae"]
        u = pit_values(y, served[QCOLS].to_numpy(float), np.random.default_rng(int(day.timestamp()) // 86400))
        row |= {f"pit_cov_{int(w * 100)}": float(np.mean(np.abs(u - 0.5) <= w / 2)) for w in (0.5, 0.9)}
        if row["mae_ratio"] > DRIFT_MAE_RATIO:
            warn.append(f"MAE {row['mae']:.1f} = {row['mae_ratio']:.2f}x backtest")
    row["status"] = "warn: " + "; ".join(warn) if warn else "ok"
    (LOG.warning if warn else LOG.info)("Drift %s: %s (%d quarters, %d served)",
                                        day.date(), row["status"], row["n_quarters"], row["n_served"])
    _insert_df(con, DRIFT_TABLE, pd.DataFrame([row]), ["timestamp_utc", "region"])
    return row


def run_quarter(now: pd.Timestamp | None = None, db_path: Path | str = DB_PATH) -> dict:
    """One quarter: feeds -> tails -> predict subprocess -> fallback chain -> log -> dispatch.
    Returns the served row."""
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    target = now.floor("15min") + LEAD_TIME
    try:
        refresh_balancing(now, db_path)
    except Exception:                                     # noqa: BLE001 - forecast on stored data
        LOG.exception("Feed refresh failed; forecasting from stored data.")
    build_tails(now, db_path)
    pred = run_predict(target)
    with connect(db_path) as con:
        served = remap_served(con, serve(pred, spot_price(con, target)), now)
    log_forecasts([*pred.to_dict("records"), served], target, now, db_path)
    with connect(db_path) as con:
        act = dispatch(con, target, served["y_pred"], served["source"], now, battery())
        try:
            check_drift(con, (now - DAY_ROLLOVER).floor("D"))   # once a day, after the fit
        except Exception:                                 # noqa: BLE001 - monitoring only
            LOG.exception("Drift check failed.")
    # WARNING on any fallback or idle battery, so an alert can key on the level.
    level = logging.INFO if served["status"] == "ok" and act["status"] == "ok" else logging.WARNING
    LOG.log(level, "Quarter %s: served %s (%s) %.2f; battery %s net %+.3f MW, SoC %.3f MWh",
             target, served["source"], served["status"],
             served["y_pred"] if served["y_pred"] is not None else float("nan"),
             act["status"], act["net_mw"], act["soc_after_mwh"])
    return served


def main() -> int:
    setup_logging()
    migrate_live_tables()
    if sys.argv[1:] == ["--seed-backtest"]:
        seed_log_from_backtest()
        return 0
    served = run_quarter()
    return 0 if served["source"] != "spot" else 1


if __name__ == "__main__":
    sys.exit(main())
