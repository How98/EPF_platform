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

import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone

from epf import PROJECT_ROOT, READONLY

LOG = logging.getLogger("run")

# Day-ahead auction results publish ~12:42 CET (10:42/11:42 UTC depending on DST);
# 13:00 UTC clears it year-round.
DEFAULT_HOUR_UTC = 13


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}


def _seconds_until(hour_utc: int) -> float:
    now = datetime.now(timezone.utc)
    nxt = now.replace(hour=hour_utc, minute=0, second=0, microsecond=0)
    if nxt <= now:
        nxt += timedelta(days=1)
    return (nxt - now).total_seconds()


# Settled-price top-up after the auction publishes (~12:42 CET = 10:42 UTC in
# summer, 11:42 UTC in winter); 13:00 UTC clears it year-round. -1 disables it.
DEFAULT_PRICES_HOUR_UTC = 13

# A feed that has not published at the scheduled hour (2026-09-24: four zones'
# day-ahead load forecasts missing at 09:05 UTC) gets one targeted second try this
# many minutes after the scheduled start. 0 disables it.
DEFAULT_RETRY_MINUTES = 30


def _run_once() -> bool:
    """True when tomorrow is fully covered; False when a feed was short or the run failed."""
    try:
        from scripts.daily_update import run_once
        return run_once()
    except Exception:
        # Never let one bad day kill the thread: the site stays up and the job
        # tries again at the next scheduled time.
        LOG.exception("Daily update failed; retrying at the next scheduled run.")
        return False


def _retry() -> None:
    try:
        from scripts.daily_update import retry_missing
        retry_missing()
    except Exception:
        LOG.exception("Retry failed; the first run's forecast (if any) stands.")


def _prices_scheduler(hour_utc: int) -> None:
    """Afternoon: fetch the auction result so tomorrow's forecast gets its settled
    price the same day. Its own thread and hour; it never overlaps the morning job."""
    while True:
        time.sleep(_seconds_until(hour_utc))
        try:
            from scripts.daily_update import refresh_prices
            refresh_prices()
        except Exception:
            LOG.exception("Settled-price top-up failed; the next morning's run catches up.")


def _scheduler(hour_utc: int, retry_minutes: int) -> None:
    if _truthy("EPF_RUN_ON_BOOT"):
        LOG.info("EPF_RUN_ON_BOOT set — running the daily update now.")
        _run_once()
    while True:
        time.sleep(_seconds_until(hour_utc))
        started = time.monotonic()
        if _run_once() or not retry_minutes:
            continue
        # Anchored to the scheduled start, not to the end of the first run, so a
        # slow first run cannot push the retry past the auction gate.
        wait = retry_minutes * 60 - (time.monotonic() - started)
        LOG.info("Input missing for tomorrow — targeted retry in %.0f min.", max(wait, 0) / 60)
        time.sleep(max(wait, 0))
        _retry()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if _truthy("EPF_DISABLE_SCHEDULER"):
        LOG.warning("Scheduler disabled (EPF_DISABLE_SCHEDULER); serving only.")
    else:
        hour = int(os.environ.get("EPF_DAILY_UTC_HOUR", DEFAULT_HOUR_UTC))
        retry = int(os.environ.get("EPF_DAILY_RETRY_MINUTES", DEFAULT_RETRY_MINUTES))
        LOG.info("Daily update scheduled for %02d:00 UTC (retry if short: %s).",
                 hour, f"+{retry} min" if retry else "off")
        threading.Thread(target=_scheduler, args=(hour, retry), daemon=True).start()
        prices_hour = int(os.environ.get("EPF_PRICES_UTC_HOUR", DEFAULT_PRICES_HOUR_UTC))
        if prices_hour >= 0:
            LOG.info("Settled-price top-up scheduled for %02d:00 UTC.", prices_hour)
            threading.Thread(target=_prices_scheduler, args=(prices_hour,), daemon=True).start()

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
