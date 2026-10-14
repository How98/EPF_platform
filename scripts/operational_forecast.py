"""One operational forecast: fit on history, predict the hours with no price yet.

    python -m scripts.operational_forecast --model lear --residual

Runs as its own process on purpose. It imports the model stack (torch, LightGBM,
XGBoost — ~800 MB resident), which the Streamlit server must never load: the web
pages only read parquet, and a deployment pays for that memory every hour it is
up. It opens no DuckDB file, only the feature artifact, so it is safe to run
while the app is serving — DuckDB refuses a second process on the database.

The test window comes from the artifact, not from the clock: it ends at the
artifact's last row and reaches back --trailing-days. Those trailing settled days
are load-bearing, not padding — run_evaluation raises if no block has a non-NaN
target, and the unpriced tail alone has none.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

from epf import FEATURES_DIR, OPERATIONAL_DIR, PROJECT_ROOT
from epf.logs import setup_logging

LOG = logging.getLogger("operational_forecast")

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "operational.yaml"


def _iso(ts: pd.Timestamp) -> str:
    """WalkForwardConfig re-parses these with tz='UTC', and pandas rejects a
    tz-aware input combined with tz=, so hand it naive UTC text."""
    return str(ts.tz_convert("UTC").tz_localize(None))


def build_window(idx: pd.DatetimeIndex, trailing_days: int) -> dict[str, str]:
    """Settled tail + unpriced hours: [last midnight - trailing_days, last row]."""
    test_end = idx.max()
    test_start = test_end.floor("D") - pd.Timedelta(days=trailing_days)
    train_start = idx.min()
    if test_start <= train_start:
        raise ValueError(
            f"Artifact spans {train_start} .. {test_end}, too short for a "
            f"{trailing_days}-day trailing window."
        )
    return {
        "train_start": _iso(train_start),
        "test_start": _iso(test_start),
        "test_end": _iso(test_end),
    }


def unpriced_hours(path: Path | str, target_col: str, test_start: str) -> int:
    """Hours in the test window with no published price — what we actually forecast."""
    series = pd.read_parquet(path, columns=[target_col])[target_col]
    return int(series.loc[series.index >= pd.Timestamp(test_start, tz="UTC")].isna().sum())


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    # Every forward block has no target by design; the harness warns about each one.
    logging.getLogger("epf.evaluation.runner").setLevel(logging.ERROR)
    t0 = time.monotonic()
    try:
        load_dotenv()

        # Imported here rather than at module scope: this is the ~800 MB line,
        # and keeping it inside main() means importing this module stays cheap.
        from epf.evaluation.orchestrate import load_full_config, run_from_config

        cfg = load_full_config(args.config, model_name=args.model)
        region = cfg["artifact"]["region"]
        artifact = Path(args.artifact or FEATURES_DIR / f"features_{region}_hourly.parquet")
        if not artifact.exists():
            LOG.error("Artifact not found: %s — run scripts.daily_update first.", artifact)
            return 1

        cfg["artifact"]["path"] = str(artifact)
        cfg["output"]["root"] = str(args.output_root or OPERATIONAL_DIR)
        cfg["model"]["residual_correction"] = bool(args.residual)

        window = build_window(pd.read_parquet(artifact, columns=[]).index,
                              args.trailing_days)
        cfg["walk_forward"].update(window)

        n_unpriced = unpriced_hours(artifact, cfg["artifact"]["target_col"],
                                    window["test_start"])
        LOG.debug("Window %s -> %s (%d unpriced hours)",
                 window["test_start"], window["test_end"], n_unpriced)
        if n_unpriced == 0:
            LOG.warning(
                "No unpriced hours in the artifact: this is a backtest, not a "
                "forward forecast. Is the day-ahead download current?"
            )

        run_id = pd.Timestamp(window["test_end"]).strftime("%Y%m%d")
        result, out_dir = run_from_config(cfg, run_id=run_id)

        # A degraded run (a feed missing for tomorrow, its column dropped by the
        # build) says so where the Day-ahead page reads it.
        dropped = pd.read_parquet(artifact, columns=[]).attrs.get("forward_dropped", [])
        meta_path = Path(out_dir) / "metadata.yaml"
        meta = yaml.safe_load(meta_path.read_text()) or {}
        meta["degraded_without"] = list(dropped)
        meta["region"] = str(region).upper()
        meta_path.write_text(yaml.safe_dump(meta, sort_keys=False))
        LOG.info("%s: %d unpriced hours forecast -> %s in %.0f s", result.model_name,
                 n_unpriced, Path(out_dir).name, time.monotonic() - t0)
        return 0

    except Exception as exc:
        LOG.exception("Operational forecast failed: %s", exc)
        return 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Daily operational forecast.")
    p.add_argument("--model", default="lear",
                   help="Registered model family (default: lear).")
    p.add_argument("--residual", action="store_true",
                   help="Wrap in the residual-AR layer. Refused for ddnn.")
    p.add_argument("--trailing-days", type=int, default=1,
                   help="Settled days scored alongside the unpriced tail (default: 1 — today; "
                        "each extra day is one more full refit on the server). "
                        "At least one is required — the harness needs a scorable block.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--artifact", type=Path, default=None,
                   help="Override the artifact path (default: from EPF_FEATURES_DIR).")
    p.add_argument("--output-root", type=Path, default=None,
                   help="Override the output root (default: from EPF_OPERATIONAL_DIR).")
    p.add_argument("--log-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="Default: EPF_LOG_LEVEL, else INFO.")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
