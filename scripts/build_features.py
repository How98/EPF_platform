"""Build a region's engineered feature parquet:

    python -m scripts.build_features --config configs/dk1_features.yaml

Rebuilds the region's feature view first (writes to the DB — close the app,
DuckDB is single-writer), then the artifact. If any validation gate raises,
exits non-zero and the artifact is not written.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from epf.features import (
    FeatureConfig,
    ViewSpec,
    build_feature_frame,
    build_feature_view,
    view_name,
)

# region: logging
LOG = logging.getLogger("build_features")

def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
# endregion


# region: CLI
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build a region's engineered feature parquet."
    )
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/dk1_features.yaml"),
        help="Per-region feature config (default: configs/dk1_features.yaml).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Override output path; defaults to value in the config.",
    )
    p.add_argument(
        "-v", "--verbose", action="store_true", help="Debug-level logs."
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    _configure_logging(args.verbose)

    LOG.info("Loading feature config from %s", args.config)
    cfg = FeatureConfig.from_yaml(args.config)
    spec = ViewSpec.from_yaml(args.config)

    LOG.info("Rebuilding %s", view_name(spec.region))
    n_view = build_feature_view(spec)
    LOG.info("View ready: %d rows", n_view)

    LOG.info("Building feature frame [%s .. %s]", cfg.start, cfg.end or "max")
    df = build_feature_frame(cfg, spec)

    out_path = args.output or cfg.output_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    LOG.info("Writing %d rows x %d cols -> %s", len(df), df.shape[1], out_path)
    df.to_parquet(out_path, engine="pyarrow", compression="zstd", index=True)

    # --- Summary block (becomes part of the build log) -------------------
    src_counts = df[cfg.weather_source_col].value_counts(dropna=False).to_dict()
    LOG.info("Build summary:")
    LOG.info("  region         : %s", cfg.region)
    LOG.info("  rows           : %d", len(df))
    LOG.info("  features       : %d", df.shape[1] - 1)  # minus target
    LOG.info("  date range     : %s -> %s", df.index.min(), df.index.max())
    LOG.info("  weather_source : %s", src_counts)
    LOG.info("  target NaNs    : %d", int(df[cfg.target_col].isna().sum()))

    return 0


if __name__ == "__main__":
    sys.exit(main())
# endregion
