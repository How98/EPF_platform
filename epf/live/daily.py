"""Daily operational update: refresh the database, rebuild the artifact, forecast.

    python -m scripts.daily_update

The order is the point: every newly downloaded observation must be in the
artifact BEFORE any model reads it, so this runs download -> view -> artifact ->
models, and a failure stops the steps after it.

The download and the artifact rebuild hold the DuckDB file, so they run in THIS
process. In a deployment that process is the Streamlit server (see run.py):
DuckDB allows exactly one process on a database file — a second open is refused
even read-only — so a separate worker service, or a sibling process in the same
container, would take the site down. Each model then runs as a subprocess,
touching only the parquet, which keeps the model stack out of the server's
resident memory.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from epf import DB_PATH, FEATURES_DIR, OPERATIONAL_DIR, PROJECT_ROOT
from epf.battery import LOCAL_TZ, delivery_day
from epf.data.database import add_entsoe_reports, add_fuel_prices, add_weather, connect as db_connect
from epf.data.entsoe import ZONE_LABELS, ReportConfig, load_api_token
from epf.data.forecasts import connect as forecasts_connect, ingest_dir
from epf.features import (
    FeatureConfig,
    ViewSpec,
    build_feature_frame,
    build_feature_view,
    view_name,
)
# The freshness guard applies exactly the build's glob expansion and lag spec, or
# its report would drift from what the artifact actually consumes.
from epf.features.build_features import (assemble_lag_spec, expand_column_globs,
                                          trailing_carry_hours)
from epf.features.imbalance import ImbalanceConfig
from epf.live.paths import ARTIFACT_CONFIGS
from epf.logs import setup_logging

LOG = logging.getLogger("daily_update")

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "dk1_features.yaml"
# ddnn takes ~6 min; a hung child must not block the daily chain (and its retry).
MODEL_TIMEOUT_SEC = 1800
# The Energinet/balancing feeds are the imbalance job's (epf.live.quarter), not this one's.


def refresh_database(days_back: int = 7) -> None:
    """Re-download a trailing window. Ingest is a fill-missing upsert, so
    overlapping already-downloaded days costs nothing and repairs publication
    gaps that were still empty last time."""
    today = dt.date.today()
    start = today - dt.timedelta(days=days_back)
    end = today + dt.timedelta(days=2)     # exclusive; reaches tomorrow's day-ahead
    LOG.info("Refreshing database %s .. %s (end exclusive)", start, end)

    with db_connect(DB_PATH) as con:
        try:
            token = load_api_token()
        except Exception as exc:                      # noqa: BLE001 - reported, not fatal
            LOG.warning("ENTSO-E skipped (no token): %s", exc)
            token = None
        if token:
            t0 = time.monotonic()
            n = add_entsoe_reports(con, ReportConfig(
                api_token=token, zones=tuple(ZONE_LABELS.values()),
                period_start=start.isoformat(), period_end=end.isoformat()))
            LOG.info("ENTSO-E: +%d rows in %.0f min", n, (time.monotonic() - t0) / 60)

        # Open-Meteo's end date is INCLUSIVE; every other window here is exclusive.
        wx_end = end - dt.timedelta(days=1)
        for source in ("forecast", "actuals"):
            # The ERA5 archive endpoint 400s on an end_date past today ("out of
            # allowed range") and that aborted the whole refresh; the forecast
            # endpoint needs tomorrow. Clamp actuals, leave forecast alone.
            src_end = min(wx_end, today) if source == "actuals" else wx_end
            n = add_weather(con, start.isoformat(), src_end.isoformat(), source=source)
            LOG.info("Weather %s: +%d rows through %s", source, n, src_end)

        LOG.info("Fuel & carbon: +%d rows", add_fuel_prices(con, start.isoformat(), end.isoformat()))


def refresh_future_known() -> bool:
    """Afternoon top-up of the inputs known a day ahead, nothing else: settled prices
    for every zone (the Day-ahead page shows them beside tomorrow's forecast), plus the
    load and wind/solar forecasts. The morning job runs before the auction clears and
    before the TSO wind/solar forecast is out. No rebuild, no models.

    Returns True when every future-known column of the imbalance features covers every
    hour of tomorrow's delivery day. The imbalance job drops a quarter missing any of
    them, so without this every quarter falls back from local midnight until the next
    morning's run."""
    cfg = ImbalanceConfig.from_yaml(ARTIFACT_CONFIGS["e2"])
    today = dt.date.today()
    day, end = delivery_day(pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1))
    expected = (end - day) // pd.Timedelta(hours=1)
    with db_connect(DB_PATH) as con:
        added = add_entsoe_reports(con, ReportConfig(
            api_token=load_api_token(), zones=tuple(ZONE_LABELS.values()),
            period_start=today.isoformat(),
            period_end=(today + dt.timedelta(days=2)).isoformat()),
            only=list(cfg.future_known))
        missing = []
        for table, cols in cfg.future_known.items():
            for col in cols:
                n = con.execute(f"""SELECT count(DISTINCT date_trunc('hour', timestamp_utc))
                    FROM {table} WHERE region = ? AND timestamp_utc >= ? AND timestamp_utc < ?
                    AND {col} IS NOT NULL""", [cfg.region, day, end]).fetchone()[0]
                if n < expected:
                    missing.append(f"{table}.{col} {n}/{expected} h")
    (LOG.warning if missing else LOG.info)(
        "Future-known top-up: +%d rows; %s %s: %s.", added, cfg.region,
        day.tz_convert(LOCAL_TZ).date(), "; ".join(missing) or "complete")
    return not missing


def rebuild_artifact(config_path: Path = DEFAULT_CONFIG) -> tuple[Path, int]:
    """Rebuild the feature view (inside the DB) then the parquet artifact.
    Returns the path and how many forward (still unpriced) hours it carries."""
    cfg = FeatureConfig.from_yaml(config_path)
    spec = ViewSpec.from_yaml(config_path)

    LOG.debug("View rows for %s: %d", spec.region, build_feature_view(spec))

    df = build_feature_frame(cfg, spec, forward_until=next_day_end(spec))
    out = FEATURES_DIR / cfg.output_path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, engine="pyarrow", compression="zstd", index=True)

    n_forward = int(df[cfg.target_col].isna().sum())
    LOG.info("Artifact %s: %d rows, %d forward hours, through %s",
             out.name, len(df), n_forward, df.index.max())
    if df.attrs["forward_dropped"]:
        LOG.warning("DEGRADED forecast: built without %s",
                    ", ".join(df.attrs["forward_dropped"]))
    return out, n_forward


def report_freshness(config_path: Path = DEFAULT_CONFIG,
                     top: int | None = 5) -> list[tuple[str, object, object]]:
    """Name the columns that cap how far the artifact can reach, earliest first.

    The freshness guard. Trailing forward-fill is suppressed (build_features)
    except for a column that opts into a bounded carry, so the newest row the
    artifact can carry is

        min over used columns of (last real observation + offset + carry)

    where offset is 0 for an at-hour future-known column and min(lags) for a
    lagged one — every lag must be present, so the smallest binds — and carry is
    the column's trailing_hours (0 for everything but fuel_*). Verified against a
    real rebuild: this predicts the observed artifact tail exactly. Leave the
    carry out and the report names fuel_* every day of the week while the real
    constraint sits further down the list.

    Scanning only the day-ahead tables was actively misleading — it listed ten
    "behind" feeds while the real constraint was a generation column
    (gen_dk1_fossil_hard_coal, NULL since an idle plant stopped reporting). So
    this walks every column the artifact actually consumes.

    top=None returns every column, silently (the retry's input).
    """
    cfg = FeatureConfig.from_yaml(config_path)
    spec = ViewSpec.from_yaml(config_path)

    # Read-write, like epf.ui.connect: a read-only open fails while any page query
    # holds the file read-write in this process (and blocks them while it is open).
    with db_connect(DB_PATH) as con:
        view = view_name(spec.region)
        view_cols = [r[0] for r in con.execute(f"DESCRIBE {view}").fetchall()]
        cfg = expand_column_globs(cfg, pd.Index(view_cols))

        offsets: dict[str, int] = {}
        for col in (list(cfg.future_known_load_forecasts)
                    + list(cfg.future_known_res_forecasts)
                    + list(cfg.future_known_cross_border)
                    + list(cfg.future_known_weather)):
            offsets[col] = 0
        for col, lags in assemble_lag_spec(cfg).items():
            offsets[col] = min(offsets.get(col, min(lags)), min(lags))
        for col in offsets:
            offsets[col] += trailing_carry_hours(col, cfg.fill_strategies)

        cols = [c for c in offsets if c in view_cols]
        selects = ", ".join(
            f'MAX(CASE WHEN "{c}" IS NOT NULL THEN timestamp_utc END) AS "{c}"'
            for c in cols)
        newest = con.execute(f"SELECT {selects} FROM {view}").fetchone()

    capped = [
        (col, last_real,
         pd.Timestamp(last_real) + pd.Timedelta(hours=offsets[col])
         if last_real is not None else None)
        for col, last_real in zip(cols, newest)
    ]
    # An all-NULL column blocks everything, so sort those first, then by reach.
    capped.sort(key=lambda row: (row[2] is not None, row[2]))
    if top is None:
        return capped

    LOG.error("Freshness — the artifact reaches only as far as its stalest input:")
    for col, last_real, reach in capped[:top]:
        LOG.error("  %s: last real %s -> reaches %s (+%dh)",
                  col, last_real, reach, offsets[col])
    return capped[:top]


_Z = "|".join(z.lower() for z in ZONE_LABELS.values())
# Artifact column -> the ENTSO-E report that feeds it; the group, when present, is
# the zone to re-download. Columns without a zone belong to the region itself.
ENTSOE_SOURCES = (
    (rf"load_forecast_mw_({_Z})$", "day_ahead_load_forecast"),
    (rf"gen_({_Z})_", "generation_by_type"),
    (rf"rf_\w+_mw_({_Z})$", "day_ahead_solar_wind"),
    (rf"net_flow_({_Z})$", "physical_flows"),       # the border region <-> zone
    (r"load_actual_mw$", "total_load"),
    (r"price_eur_mwh$", "day_ahead_prices"),
)


def next_day_end(spec: ViewSpec) -> pd.Timestamp:
    """Last hour of the next delivery day (market time) — what a run must cover."""
    # Built from dates, not now + 24 h: a Timedelta is absolute and lands an hour
    # off across a DST switch.
    day_after = pd.Timestamp.now(tz=spec.local_tz).date() + dt.timedelta(days=2)
    return pd.Timestamp(day_after).tz_localize(spec.local_tz) - pd.Timedelta(hours=1)


def missing_inputs(config_path: Path = DEFAULT_CONFIG) -> list[str]:
    """Columns that stop the artifact short of the end of the next delivery day
    (market time). Empty = tomorrow is fully covered, nothing to retry. A short
    column no longer blocks the forecast (the build drops it — a degraded run),
    but it still triggers the retry, which re-forecasts once it arrives."""
    need = next_day_end(ViewSpec.from_yaml(config_path))
    return [col for col, _, reach in report_freshness(config_path, top=None)
            if reach is None or pd.Timestamp(reach) < need]


def sources_for(columns: list[str], region: str) -> tuple[dict[str, set[str]], bool, bool]:
    """Map lagging columns to what must be re-downloaded:
    ({ENTSO-E report: zone labels}, weather forecast?, fuel?)."""
    region = region.upper()
    reports: dict[str, set[str]] = {}
    weather = fuel = False
    for col in columns:
        if col.startswith("wx_fc_"):
            weather = True
        elif col.startswith("fuel_"):
            fuel = True
        elif hit := next(((m, rep) for pat, rep in ENTSOE_SOURCES
                          if (m := re.match(pat, re.sub(r"_lag_\d+$", "", col)))), None):
            m, report = hit
            zone = m.group(1).upper() if m.groups() else region
            reports.setdefault(report, set()).update(
                {region, zone} if report == "physical_flows" else {zone})
        else:
            LOG.warning("No source known for lagging column %s; not retried.", col)
    return reports, weather, fuel


def refresh_sources(reports: dict[str, set[str]], weather: bool, fuel: bool,
                    days_back: int = 3) -> None:
    """The targeted re-download: only the reports/zones that were short. Three
    days back covers every lag the artifact reads at tomorrow's hours (≤ 72 h)."""
    today = dt.date.today()
    start, end = today - dt.timedelta(days=days_back), today + dt.timedelta(days=2)
    with db_connect(DB_PATH) as con:
        if reports:
            token = load_api_token()
            for report, zones in sorted(reports.items()):
                LOG.info("Retry: ENTSO-E %s for %s", report, ", ".join(sorted(zones)))
                add_entsoe_reports(con, ReportConfig(
                    api_token=token, zones=tuple(sorted(zones)),
                    period_start=start.isoformat(), period_end=end.isoformat()),
                    only=[report])
        if weather:
            LOG.info("Retry: weather forecast")
            add_weather(con, start.isoformat(), (end - dt.timedelta(days=1)).isoformat(),
                        source="forecast")
        if fuel:
            LOG.info("Retry: fuel & carbon")
            add_fuel_prices(con, start.isoformat(), end.isoformat())


def _forward_state(path: Path, target_col: str) -> tuple[pd.Timestamp | None, set[str]]:
    """Last unpriced hour the artifact carries (how far a forecast can reach) and
    the features it was built without (a degraded run)."""
    if not path.exists():
        return None, set()
    df = pd.read_parquet(path, columns=[target_col])
    y = df[target_col]
    return (y.index[y.isna()].max() if y.isna().any() else None,
            set(df.attrs.get("forward_dropped", ())))


def retry_missing(config_path: Path = DEFAULT_CONFIG, models: list[str] | None = None,
                  residual_models: list[str] | None = None) -> bool:
    """Second attempt: re-download only the feeds that were short, rebuild, and
    rerun the models only if the artifact now reaches further. Returns True when
    it re-forecast."""
    missing = missing_inputs(config_path)
    if not missing:
        LOG.info("Retry: nothing missing; the first run already covers tomorrow.")
        return False
    cfg = FeatureConfig.from_yaml(config_path)
    artifact = FEATURES_DIR / cfg.output_path.name
    before, dropped_before = _forward_state(artifact, cfg.target_col)
    LOG.info("Retry: %d lagging columns (e.g. %s)", len(missing), ", ".join(missing[:5]))

    refresh_sources(*sources_for(missing, ViewSpec.from_yaml(config_path).region))
    artifact, _ = rebuild_artifact(config_path)
    after, dropped_after = _forward_state(artifact, cfg.target_col)
    reaches_further = after is not None and (before is None or after > before)
    # Same reach but fewer features dropped: a missing feed arrived, so the
    # degraded forecast can be replaced by a full one.
    restored = after is not None and after == before and dropped_after < dropped_before
    if not (reaches_further or restored):
        LOG.warning("Retry: no new forward hours or features (still through %s); the "
                    "published forecast stands.", before)
        report_freshness(config_path)
        return False

    LOG.info("Retry: artifact now reaches %s (was %s), built without %s (was %s) — "
             "re-forecasting.", after, before, sorted(dropped_after) or "nothing",
             sorted(dropped_before) or "nothing")
    run_models(_env_list("EPF_DAILY_MODELS", "lear,ddnn") if models is None else models,
               _env_list("EPF_DAILY_RESIDUAL_MODELS", "lear")
               if residual_models is None else residual_models)
    return True


def run_models(models: list[str], residual_models: list[str]) -> None:
    """Each model in its own process: artifact-only, so no DuckDB lock, and the
    model stack never enters this process's memory."""
    for name in models:
        cmd = [sys.executable, "-m", "scripts.operational_forecast", "--model", name]
        if name in residual_models:
            cmd.append("--residual")
        LOG.debug("Forecasting: %s", name)
        proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT,
                                env={**os.environ, "PYTHONFAULTHANDLER": "1"})
        try:
            code = proc.wait(timeout=MODEL_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            # SIGABRT first: faulthandler writes every thread's stack to the log,
            # which is the only evidence of where a silent hang stopped.
            proc.send_signal(signal.SIGABRT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            LOG.error("%s timed out after %d min (stack above); continuing with the "
                      "remaining models.", name, MODEL_TIMEOUT_SEC // 60)
            continue
        if code != 0:
            # One model failing must not cost the others — a torch OOM should not
            # take down the LEAR forecast too.
            LOG.error("%s exited %d; continuing with the remaining models.", name, code)
    store_runs()


def store_runs() -> None:
    """Load the run folders the forecast subprocesses wrote into the forecasts
    database, then delete them."""
    if OPERATIONAL_DIR.exists():
        with forecasts_connect(DB_PATH) as con:
            for name in ingest_dir(con, OPERATIONAL_DIR):
                LOG.debug("Stored run %s", name)


def _env_list(name: str, default: str) -> list[str]:
    return [s.strip() for s in os.environ.get(name, default).split(",") if s.strip()]


def run_once(
    days_back: int | None = None,
    config_path: Path = DEFAULT_CONFIG,
    models: list[str] | None = None,
    residual_models: list[str] | None = None,
) -> bool:
    """The whole daily chain. Called by run.py's scheduler thread and by main().
    Returns True when tomorrow is fully covered, False when a feed was short
    (run.py then schedules retry_missing)."""
    days_back = int(os.environ.get("EPF_DAILY_DAYS_BACK", 7)) if days_back is None else days_back
    models = _env_list("EPF_DAILY_MODELS", "lear,ddnn") if models is None else models
    residual_models = (_env_list("EPF_DAILY_RESIDUAL_MODELS", "lear")
                       if residual_models is None else residual_models)

    # Strict ordering: a download failure raises here and the forecast never runs
    # on half-refreshed data.
    refresh_database(days_back)
    artifact, n_forward = rebuild_artifact(config_path)

    if n_forward == 0:
        LOG.error(
            "No forward hours in %s — every candidate hour lost a feature to a feed "
            "that has not published yet. Skipping the model runs: a pure backtest "
            "written under today's run_id would read as today's forecast.",
            artifact.name)
        report_freshness(config_path)
        return False

    run_models(models, residual_models)
    LOG.info("Daily update complete: %d forward hours forecast.", n_forward)
    return not missing_inputs(config_path)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Daily operational update.")
    p.add_argument("--days-back", type=int, default=None,
                   help="Trailing download window in days (default: 7).")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--models", default=None,
                   help="Comma-separated model families (default: lear,ddnn).")
    p.add_argument("--future-known-only", action="store_true",
                   help="Afternoon top-up: download today's and tomorrow's settled "
                        "prices, load and wind/solar forecasts; no rebuild, no models.")
    p.add_argument("--retry", action="store_true",
                   help="Second attempt only: re-download the feeds that stop the "
                        "artifact short of tomorrow, re-forecast if it now reaches further.")
    p.add_argument("--skip-download", action="store_true",
                   help="Rebuild and forecast from the database as it stands.")
    p.add_argument("--log-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="Default: EPF_LOG_LEVEL, else INFO.")
    args = p.parse_args(argv)

    setup_logging(args.log_level)
    try:
        if args.future_known_only:
            refresh_future_known()
        elif args.retry:
            retry_missing(args.config,
                          models=args.models.split(",") if args.models else None)
        elif args.skip_download:
            _, n_forward = rebuild_artifact(args.config)
            if n_forward == 0:
                LOG.error("No forward hours — skipping the model runs.")
                report_freshness(args.config)
                return 1
            run_models(_env_list("EPF_DAILY_MODELS", args.models or "lear,ddnn"),
                       _env_list("EPF_DAILY_RESIDUAL_MODELS", "lear"))
        else:
            run_once(days_back=args.days_back, config_path=args.config,
                     models=args.models.split(",") if args.models else None)
        return 0
    except Exception as exc:                          # noqa: BLE001 - CLI boundary
        LOG.exception("Daily update failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
