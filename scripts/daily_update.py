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
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import pandas as pd

from epf import DB_PATH, FEATURES_DIR, OPERATIONAL_DIR, PROJECT_ROOT
from epf.data.database import add_entsoe_reports, add_fuel_prices, add_weather
from epf.data.entsoe import ZONE_LABELS, ReportConfig, load_api_token
from epf.features import (
    FeatureConfig,
    ViewSpec,
    build_feature_frame,
    build_feature_view,
    view_name,
)
# Private, but reused deliberately: the freshness guard must apply exactly the
# same glob expansion and lag spec as the build, or its report would drift from
# what the artifact actually consumes.
from epf.features.build_features import (_assemble_lag_spec, _expand_column_globs,
                                          trailing_carry_hours)

LOG = logging.getLogger("daily_update")

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "dk1_features.yaml"
# The Energinet/balancing datasets are deliberately not refreshed here: the
# imbalance-battery project is not part of this deployment yet.


def refresh_database(days_back: int = 7) -> None:
    """Re-download a trailing window. Ingest is a fill-missing upsert, so
    overlapping already-downloaded days costs nothing and repairs publication
    gaps that were still empty last time."""
    today = dt.date.today()
    start = today - dt.timedelta(days=days_back)
    end = today + dt.timedelta(days=2)     # exclusive; reaches tomorrow's day-ahead
    LOG.info("Refreshing database %s .. %s (end exclusive)", start, end)

    with duckdb.connect(str(DB_PATH)) as con:
        try:
            token = load_api_token()
        except Exception as exc:                      # noqa: BLE001 - reported, not fatal
            LOG.warning("ENTSO-E skipped (no token): %s", exc)
            token = None
        if token:
            LOG.info("ENTSO-E: all reports, all zones")
            add_entsoe_reports(con, ReportConfig(
                api_token=token, zones=tuple(ZONE_LABELS.values()),
                period_start=start.isoformat(), period_end=end.isoformat()))

        # Open-Meteo's end date is INCLUSIVE; every other window here is exclusive.
        wx_end = end - dt.timedelta(days=1)
        for source in ("forecast", "actuals"):
            # The ERA5 archive endpoint 400s on an end_date past today ("out of
            # allowed range") and that aborted the whole refresh; the forecast
            # endpoint needs tomorrow. Clamp actuals, leave forecast alone.
            src_end = min(wx_end, today) if source == "actuals" else wx_end
            LOG.info("Weather: %s (through %s)", source, src_end)
            add_weather(con, start.isoformat(), src_end.isoformat(), source=source)

        LOG.info("Fuel & carbon")
        add_fuel_prices(con, start.isoformat(), end.isoformat())


def rebuild_artifact(config_path: Path = DEFAULT_CONFIG) -> tuple[Path, int]:
    """Rebuild the feature view (inside the DB) then the parquet artifact.
    Returns the path and how many forward (still unpriced) hours it carries."""
    cfg = FeatureConfig.from_yaml(config_path)
    spec = ViewSpec.from_yaml(config_path)

    LOG.info("Rebuilding view for %s", spec.region)
    LOG.info("View rows: %d", build_feature_view(spec))

    df = build_feature_frame(cfg, spec)
    out = FEATURES_DIR / cfg.output_path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, engine="pyarrow", compression="zstd", index=True)

    n_forward = int(df[cfg.target_col].isna().sum())
    LOG.info("Artifact %s: %d rows, %d forward hours, through %s",
             out, len(df), n_forward, df.index.max())
    return out, n_forward


def report_freshness(config_path: Path = DEFAULT_CONFIG,
                     top: int = 5) -> list[tuple[str, object, object]]:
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
    """
    cfg = FeatureConfig.from_yaml(config_path)
    spec = ViewSpec.from_yaml(config_path)

    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        view = view_name(spec.region)
        view_cols = [r[0] for r in con.execute(f"DESCRIBE {view}").fetchall()]
        cfg = _expand_column_globs(cfg, pd.Index(view_cols))

        offsets: dict[str, int] = {}
        for col in (list(cfg.future_known_load_forecasts)
                    + list(cfg.future_known_res_forecasts)
                    + list(cfg.future_known_cross_border)
                    + list(cfg.future_known_weather)):
            offsets[col] = 0
        for col, lags in _assemble_lag_spec(cfg).items():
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

    LOG.error("Freshness — the artifact reaches only as far as its stalest input:")
    for col, last_real, reach in capped[:top]:
        LOG.error("  %s: last real %s -> reaches %s (+%dh)",
                  col, last_real, reach, offsets[col])
    return capped[:top]


def run_models(models: list[str], residual_models: list[str]) -> None:
    """Each model in its own process: artifact-only, so no DuckDB lock, and the
    model stack never enters this process's memory."""
    for name in models:
        cmd = [sys.executable, "-m", "scripts.operational_forecast", "--model", name]
        if name in residual_models:
            cmd.append("--residual")
        LOG.info("Forecasting: %s", name)
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
        if proc.returncode != 0:
            # One model failing must not cost the others — a torch OOM should not
            # take down the LEAR forecast too.
            LOG.error("%s exited %d; continuing with the remaining models.",
                      name, proc.returncode)


def prune(keep_days: int) -> None:
    """Drop operational runs older than keep_days; run_id is the forecast date."""
    if not OPERATIONAL_DIR.exists():
        return
    cutoff = dt.date.today() - dt.timedelta(days=keep_days)
    for path in OPERATIONAL_DIR.iterdir():
        if not path.is_dir():
            continue
        try:
            when = dt.datetime.strptime(path.name.rsplit("_", 1)[-1], "%Y%m%d").date()
        except ValueError:
            continue                       # not one of ours — leave it alone
        if when < cutoff:
            LOG.info("Pruning %s", path.name)
            shutil.rmtree(path, ignore_errors=True)


def _env_list(name: str, default: str) -> list[str]:
    return [s.strip() for s in os.environ.get(name, default).split(",") if s.strip()]


def run_once(
    days_back: int | None = None,
    config_path: Path = DEFAULT_CONFIG,
    models: list[str] | None = None,
    residual_models: list[str] | None = None,
    keep_days: int | None = None,
) -> None:
    """The whole daily chain. Called by run.py's scheduler thread and by main()."""
    days_back = int(os.environ.get("EPF_DAILY_DAYS_BACK", 7)) if days_back is None else days_back
    models = _env_list("EPF_DAILY_MODELS", "lear,ddnn") if models is None else models
    residual_models = (_env_list("EPF_DAILY_RESIDUAL_MODELS", "lear")
                       if residual_models is None else residual_models)
    keep_days = (int(os.environ.get("EPF_OPERATIONAL_KEEP_DAYS", 30))
                 if keep_days is None else keep_days)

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
        return

    run_models(models, residual_models)
    prune(keep_days)
    LOG.info("Daily update complete: %d forward hours forecast.", n_forward)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Daily operational update.")
    p.add_argument("--days-back", type=int, default=None,
                   help="Trailing download window in days (default: 7).")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--models", default=None,
                   help="Comma-separated model families (default: lear,ddnn).")
    p.add_argument("--skip-download", action="store_true",
                   help="Rebuild and forecast from the database as it stands.")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = p.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    try:
        if args.skip_download:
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
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
