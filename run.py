"""Container entry point: the daily job and the Streamlit server in ONE process.

    python run.py

Railway attaches a volume to a single service, and DuckDB refuses a second
process on the database file — a second open is rejected even read-only — so the
scheduler cannot be its own service, a Railway cron service, or a sibling process
in this container. It runs as a thread inside the Streamlit server process, where
DuckDB happily allows a second connection.

It is started here rather than from a page because Streamlit executes a page
script only when a browser connects: started from a page, the job would never run
on a container with no visitors and the forecasts would quietly go stale.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone

from epf import PROJECT_ROOT, READONLY
from epf.logs import setup_logging

LOG = logging.getLogger("run")

# Day-ahead auction results publish ~12:42 CET (10:42/11:42 UTC depending on DST);
# 13:00 UTC clears it year-round.
DEFAULT_HOUR_UTC = 13


# Imbalance job: every quarter at its boundary + a few seconds, and the daily model
# fit at 00:35 UTC (the 23:45 price is out by ~00:30).
QUARTER = timedelta(minutes=15)
QUARTER_OFFSET_SEC = 5
IMBALANCE_FIT_UTC = (0, 35)


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}


def _seconds_until(hour_utc: int) -> float:
    now = datetime.now(timezone.utc)
    nxt = now.replace(hour=hour_utc, minute=0, second=0, microsecond=0)
    if nxt <= now:
        nxt += timedelta(days=1)
    return (nxt - now).total_seconds()


# Future-known top-up after the auction publishes (~12:42 CET = 10:42 UTC in
# summer, 11:42 UTC in winter); 13:00 UTC clears it year-round. -1 disables it.
# The TSO wind/solar forecast comes out later, so it retries until it is complete.
DEFAULT_PRICES_HOUR_UTC = 13
TOPUP_RETRY = timedelta(hours=1)
TOPUP_ATTEMPTS = 9

# A feed that has not published at the scheduled hour gets one targeted second try
# this many minutes after the scheduled start. 0 disables it.
DEFAULT_RETRY_MINUTES = 30


def _release_memory() -> None:
    """Hand back what a finished job left resident, since the idle container is billed
    for it: the heap glibc keeps after a free, and the page cache of the files the job
    read from the data directory (the volume on Railway), which Railway counts as used
    memory."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:  # not glibc
        pass
    from epf import DB_PATH
    for path in (p for p in DB_PATH.parent.rglob("*") if p.is_file()):
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:  # deleted meanwhile
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def _next_quarter(now: datetime) -> datetime:
    """The next quarter boundary strictly after `now`."""
    floor = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)
    return floor + QUARTER


def _fit_due(t: datetime) -> datetime:
    """The latest scheduled fit time at or before `t`."""
    due = t.replace(hour=IMBALANCE_FIT_UTC[0], minute=IMBALANCE_FIT_UTC[1], second=0, microsecond=0)
    return due if due <= t else due - timedelta(days=1)


def _models_fitted_at() -> datetime | None:
    """Oldest model file's mtime (None if one is missing). Read from the file, not by
    unpickling: that would load LightGBM into the web process."""
    from epf.live.paths import ARTIFACT_CONFIGS, model_path
    paths = [model_path(name) for name in ARTIFACT_CONFIGS]
    if not all(p.exists() for p in paths):
        return None
    return datetime.fromtimestamp(min(p.stat().st_mtime for p in paths), timezone.utc)


def _fit_if_due(before: datetime) -> None:
    """Fit when the models predate the last fit time due by `before` — normally at
    00:35, at boot when the container starts with stale or no models, and again after
    each quarter while a fit keeps failing (yesterday's models serve meanwhile)."""
    due = _fit_due(before)
    fitted = _models_fitted_at()
    if fitted is not None and fitted >= due:
        return
    wait = (due - datetime.now(timezone.utc)).total_seconds()
    if wait > 0:
        time.sleep(wait)
    LOG.debug("Imbalance models: daily fit (last %s).", fitted)
    try:
        proc = subprocess.run([sys.executable, "-m", "epf.live.models", "fit"],
                              cwd=PROJECT_ROOT, timeout=1800)
        if proc.returncode:
            LOG.error("Imbalance fit exited %d; the previous models keep serving.", proc.returncode)
    except Exception:
        LOG.exception("Imbalance fit failed; the previous models keep serving.")


def _imbalance_scheduler() -> None:
    """Every quarter: run_quarter (feeds -> forecast -> log -> dispatch). A run that
    overran its quarter makes the thread skip to the next boundary rather than issue
    a late forecast; the skipped quarter has no row (no forecast, battery idle)."""
    from epf.live.quarter import run_quarter
    _fit_if_due(_next_quarter(datetime.now(timezone.utc)))
    last = None
    while True:
        boundary = _next_quarter(datetime.now(timezone.utc))
        time.sleep(max(0.0, (boundary - datetime.now(timezone.utc)).total_seconds() + QUARTER_OFFSET_SEC))
        if last is not None and boundary - last > QUARTER:
            LOG.warning("Imbalance job: %d quarter(s) skipped (previous run overran).",
                        (boundary - last) // QUARTER - 1)
        last = boundary
        try:
            run_quarter()
        except Exception:
            LOG.exception("Imbalance quarter %s failed; next quarter as usual.", boundary)
        _release_memory()
        _fit_if_due(boundary + QUARTER)


def _daily_job(name: str, failure: str):
    """epf.live.daily.<name>, imported on first call. Any exception is logged and
    reads as False: one bad day must never kill a scheduler thread — the site stays
    up and the job runs again at its next time."""
    def call() -> bool:
        try:
            from epf.live import daily
            return bool(getattr(daily, name)())
        except Exception:
            LOG.exception(failure)
            return False
        finally:
            _release_memory()
    return call


def _daily(hour_utc: int, job, retry_job, retry_every: timedelta, attempts: int,
           give_up: str | None = None, run_now: bool = False) -> None:
    """Run `job` daily at `hour_utc`; while it reports False, `retry_job` at
    start + k * retry_every, up to `attempts` runs in all — anchored to the start,
    so a slow first run cannot push a retry later. `give_up` is logged as an ERROR
    when the last attempt fails too. `run_now`: one extra run at boot, no retries."""
    if run_now:
        job()
    while True:
        time.sleep(_seconds_until(hour_utc))
        started = time.monotonic()
        ok = job()
        for k in range(1, attempts):
            if ok:
                break
            wait = max(k * retry_every.total_seconds() - (time.monotonic() - started), 0)
            LOG.info("Tomorrow not complete — retry %d/%d in %.0f min.", k, attempts - 1, wait / 60)
            time.sleep(wait)
            ok = retry_job()
        if not ok and give_up:
            LOG.error(give_up)


def _migrate_forecasts() -> None:
    """Bring the market database to the current schema, create the live imbalance
    tables and move history from before the forecasts database into it (legacy
    live tables, day-ahead run folders). Idempotent."""
    from epf import DB_PATH, OPERATIONAL_DIR
    if not DB_PATH.exists():
        return
    try:
        import yaml

        from epf.data.database import apply_schema
        from epf.data.forecasts import connect, ingest_dir
        from epf.live.tables import ensure_tables
        with connect(DB_PATH) as con:
            apply_schema(con)
        ensure_tables(DB_PATH)
        if OPERATIONAL_DIR.exists():
            # Folders written before the metadata carried a region.
            region = yaml.safe_load((PROJECT_ROOT / "configs" / "operational.yaml")
                                    .read_text())["artifact"]["region"]
            with connect(DB_PATH) as con:
                moved = ingest_dir(con, OPERATIONAL_DIR, default_region=region)
            if moved:
                LOG.info("Stored %d day-ahead run folder(s) in the forecasts database.", len(moved))
    except Exception:
        LOG.exception("Forecasts migration failed; the old tables and folders are kept.")


def main() -> None:
    setup_logging()
    _migrate_forecasts()

    if _truthy("EPF_DISABLE_SCHEDULER"):
        LOG.warning("Scheduler disabled (EPF_DISABLE_SCHEDULER); serving only.")
    else:
        hour = int(os.environ.get("EPF_DAILY_UTC_HOUR", DEFAULT_HOUR_UTC))
        retry = int(os.environ.get("EPF_DAILY_RETRY_MINUTES", DEFAULT_RETRY_MINUTES))
        LOG.info("Daily update scheduled for %02d:00 UTC (retry if short: %s).",
                 hour, f"+{retry} min" if retry else "off")
        if _truthy("EPF_RUN_ON_BOOT"):
            LOG.info("EPF_RUN_ON_BOOT set — running the daily update now.")
        threading.Thread(target=_daily, daemon=True, kwargs=dict(
            hour_utc=hour,
            job=_daily_job("run_once", "Daily update failed; retrying at the next scheduled run."),
            retry_job=_daily_job("retry_missing", "Retry failed; the first run's forecast (if any) stands."),
            retry_every=timedelta(minutes=retry), attempts=2 if retry else 1,
            run_now=_truthy("EPF_RUN_ON_BOOT"))).start()
        prices_hour = int(os.environ.get("EPF_PRICES_UTC_HOUR", DEFAULT_PRICES_HOUR_UTC))
        if prices_hour >= 0:
            LOG.info("Future-known top-up scheduled for %02d:00 UTC.", prices_hour)
            topup = _daily_job("refresh_future_known", "Future-known top-up failed.")
            threading.Thread(target=_daily, daemon=True, kwargs=dict(
                hour_utc=prices_hour, job=topup, retry_job=topup,
                retry_every=TOPUP_RETRY, attempts=TOPUP_ATTEMPTS,
                give_up="Tomorrow's future-known inputs still incomplete: the imbalance "
                        "job falls back from local midnight until the morning run.")).start()

    # Opt-in: a deployment without the balancing history would only log errors every quarter.
    if _truthy("EPF_ENABLE_IMBALANCE") and not _truthy("EPF_DISABLE_SCHEDULER"):
        LOG.info("Imbalance job: every quarter; daily fit %02d:%02d UTC.", *IMBALANCE_FIT_UTC)
        threading.Thread(target=_imbalance_scheduler, daemon=True).start()

    flag_options = {
        "server.port": int(os.environ.get("PORT", 8501)),
        "server.address": "0.0.0.0",
        "server.headless": True,
        "server.fileWatcherType": "none",
        "browser.gatherUsageStats": False,
        # A public deployment shows visitors a generic error, not a traceback full
        # of server paths; the full traceback still goes to the deploy logs.
        "client.showErrorDetails": "none" if READONLY else "full",
    }
    from streamlit.web import bootstrap

    bootstrap.load_config_options(flag_options)
    bootstrap.run(str(PROJECT_ROOT / "app" / "Home.py"), False, [], flag_options)


if __name__ == "__main__":
    main()
