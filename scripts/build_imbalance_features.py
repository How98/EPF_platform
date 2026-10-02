"""Build the 15-minute imbalance-price feature artifact:

    python -m scripts.build_imbalance_features [--config ...] [--tail-days 2]

Reads the DB only (no view is written). --tail-days rebuilds just the newest
rows and splices them into the existing artifact (the live job's mode).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from epf.features.imbalance import ImbalanceConfig, update_imbalance_artifact


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/dk1_imbalance_features.yaml"))
    p.add_argument("--tail-days", type=float, default=None)
    args = p.parse_args()

    cfg = ImbalanceConfig.from_yaml(args.config)
    df = update_imbalance_artifact(cfg, tail_days=args.tail_days)
    print(f"{cfg.output_path}: {len(df):,} rows x {df.shape[1] - 1} features, "
          f"{df.index.min()} -> {df.index.max()}, h = {cfg.lead_time_min} min, "
          f"target NaN {int(df[cfg.target_col].isna().sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
