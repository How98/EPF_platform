"""Post-hoc recalibration of a run's quantile grid.

    python -m scripts.recalibrate_quantiles --run two_stage_h15_e2_grid [--window-days 60]

Both methods of epf.evaluation.recalibration (pit, cqr), rolling and non-anticipative:
day d is recalibrated from the `window_days` days before it; with fewer than
`min_days` it is left as is.
Writes <runs_root>/<run>_recal/: forecasts.parquet (y_true, y_naive, raw y_pred and
the median of each method, for scripts.run_battery) and metrics.yaml.
`pit_coverage_*`: share of randomised PIT values inside the central interval — the fair
coverage when ~20 % of prices sit exactly on the spot (a closed interval whose edge is
that atom counts all of it as inside, so coverage_50 overstates).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from epf.evaluation.metrics import all_metrics
from epf.evaluation.recalibration import pit_values, recalibrate


def main(args: argparse.Namespace) -> int:
    root = Path(args.runs_root)
    f = pd.read_parquet(root / args.run / "forecasts.parquet")
    qcols = sorted(c for c in f if c.startswith("y_q"))
    levels = np.array([int(c[3:]) / 1000 for c in qcols])
    f = f.dropna(subset=["y_true", *qcols])
    y, Q = f["y_true"].to_numpy(float), f[qcols].to_numpy(float)
    day = f.index.floor("D").to_numpy()
    grids = {"raw": Q, **recalibrate(y, Q, levels, day, args.window_days, args.min_days)}

    i50 = int(np.argmin(np.abs(levels - 0.5)))
    out = f[["y_true", "y_naive", "y_pred"]].copy()
    metrics = {"window_days": args.window_days, "min_days": args.min_days, "rows": len(f),
               "rows_recalibrated": int((grids["pit"] != Q).any(1).sum())}
    for name, G in grids.items():
        out[f"y_med_{name}"] = G[:, i50]
        m = all_metrics(y, G[:, i50], f["y_naive"].to_numpy(float), G, levels)
        u = pit_values(y, G, np.random.default_rng(1))
        m |= {f"pit_coverage_{int(w * 100)}": np.mean(np.abs(u - 0.5) <= w / 2) for w in (0.5, 0.9)}
        metrics[name] = {k: round(float(v), 4) for k, v in m.items()}
    dest = root / f"{args.run}_recal"
    dest.mkdir(exist_ok=True)
    out.to_parquet(dest / "forecasts.parquet")
    (dest / "metrics.yaml").write_text(yaml.safe_dump(metrics, sort_keys=False))
    print(yaml.safe_dump(metrics, sort_keys=False))
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--runs-root", default="results/imbalance")
    p.add_argument("--window-days", type=int, default=60)
    p.add_argument("--min-days", type=int, default=14)
    raise SystemExit(main(p.parse_args()))
