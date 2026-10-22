"""Quarter-hourly imbalance job: refresh the balancing feeds, build the artifact tails,
predict (epf.live.models, in a subprocess), serve through the fallback chain, log,
remap the quantiles and dispatch the battery. run.py runs it every quarter.

    python -m scripts.imbalance_update      # one quarter
    python -m scripts.imbalance_update --seed-backtest   # once, before go-live

Runs in the process that holds the DuckDB file; it writes only through `insert_df`,
which takes `WRITE_LOCK` per write. Never imports the model stack (pinned by
tests/test_imbalance_update.py).
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd

from epf import DB_PATH, PROJECT_ROOT
from epf.data.database import WRITE_LOCK, add_energinet, apply_schema, insert_df
from epf.data.energinet import EDS_DATASETS, download_energinet
from epf.data.forecasts import connect
from epf.features.imbalance import ImbalanceConfig, build_imbalance_frame, write_artifact
from epf.live.dispatch import battery, dispatch
from epf.live.drift import check_drift
from epf.live.paths import ARTIFACT_CONFIGS, LIVE_DIR, PREDICTION, REGION, tail_path
from epf.live.serve import DAY_ROLLOVER, remap_served, serve, spot_price
from epf.live.tables import LOG_COLUMNS, LOG_TABLE, LOG_VALUES, ensure_tables
from epf.logs import setup_logging

LOG = logging.getLogger("imbalance_update")

# The three feeds the features read. PowerSystemRightNow last: the calls are paced
# (REQUEST_INTERVAL_SEC), so the 1-minute feed is fetched freshest.
LIVE_DATASETS = ("ImbalancePrice", "MfrrEnergyActivationMarket", "PowerSystemRightNow")

LOOKBACK_MIN = 75        # the 60-min realtime window + delay; also re-fills late values
LOOKAHEAD_MIN = 60       # mFRR activation totals are out before the quarter opens
MAX_CATCHUP_DAYS = 7     # after downtime; longer gaps are a Data Manager backfill
LOCK_TIMEOUT_SEC = 180   # then forecast from what is stored
TAIL_DAYS = 2.0          # incremental rebuild; covers rows an earlier build dropped for a late feed
LEAD_TIME = pd.Timedelta(minutes=15)       # h: issued at W, forecasts the quarter opening at W + h
PREDICT_TIMEOUT_SEC = 300
BACKTEST_RUNS = {"e2": "results/imbalance/two_stage_h15_e2_tuned",
                 "e1": "results/imbalance/two_stage_h15_e1_grid"}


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
        proc = subprocess.run([sys.executable, "-m", "epf.live.models", "predict",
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


def log_forecasts(rows: list[dict], target: pd.Timestamp, issued: pd.Timestamp,
                  db_path: Path | str = DB_PATH) -> None:
    df = pd.DataFrame(rows).reindex(columns=LOG_COLUMNS)
    df["timestamp_utc"], df["issued_utc"], df["region"] = target, issued, REGION
    df["source"] = df["source"].fillna(df["model"])
    for c in ("model_day", "trained_through", "pit_day"):         # all-NaN when every model failed
        df[c] = pd.to_datetime(df[c], utc=True)
    df[LOG_VALUES] = df[LOG_VALUES].astype("float64")
    with connect(db_path) as con:
        # Fill-missing upsert: a re-run for the same quarter keeps the forecast as first issued.
        insert_df(con, LOG_TABLE, df, ["timestamp_utc", "region", "model"])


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
            n = insert_df(con, LOG_TABLE, df.reset_index(drop=True),
                           ["timestamp_utc", "region", "model"])
        LOG.info("Seeded %s from %s: +%d rows", model, run, n)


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
    with connect(DB_PATH) as con:
        apply_schema(con)
    ensure_tables()
    if sys.argv[1:] == ["--seed-backtest"]:
        seed_log_from_backtest()
        return 0
    served = run_quarter()
    return 0 if served["source"] != "spot" else 1
