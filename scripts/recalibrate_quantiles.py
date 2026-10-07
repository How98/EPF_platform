"""Post-hoc recalibration of a run's quantile grid (3c, 2026-10-06).

    python -m scripts.recalibrate_quantiles --run two_stage_h15_e2_grid [--window-days 60]

Two methods, both rolling and non-anticipative (day d is recalibrated from the
`window_days` days before it; with fewer than `min_days` it is left as is):
  * pit — probability-space remap (Kuleshov et al. 2018): level tau is read at the
          level tau' = the tau-quantile of the window's PIT values. Monotone by construction.
  * cqr — per-level conformal shift (Romano et al. 2019, one-sided): q_tau + the
          tau-quantile of (y - q_tau) in the window; rows re-sorted if levels cross.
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


def pit_values(y: np.ndarray, Q: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomised PIT on an equidistant grid of L levels j/(L+1): uniform within
    the grid cell holding y, and across a flat run of quantiles equal to y (the atom at spot)."""
    lt, le = (Q < y[:, None]).sum(1), (Q <= y[:, None]).sum(1)
    return (lt + rng.uniform(size=len(y)) * (le - lt + 1)) / (Q.shape[1] + 1)


def read_at_levels(Q: np.ndarray, levels: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Q (n, L) on `levels`, linearly interpolated at the levels `tau`, flat beyond the ends."""
    tau = np.clip(tau, levels[0], levels[-1])
    k = np.clip(np.searchsorted(levels, tau), 1, len(levels) - 1)
    w = (tau - levels[k - 1]) / (levels[k] - levels[k - 1])
    return Q[:, k - 1] * (1 - w) + Q[:, k] * w


def pit_tau(y: np.ndarray, Q: np.ndarray, levels: np.ndarray, seed: int) -> np.ndarray:
    """The PIT remap of one calibration window: level tau is served at tau' =
    the tau-quantile of the window's PIT values. Used live (scripts.imbalance_update)
    once a day; `recalibrate` below computes the same per day from one run-wide draw."""
    return np.quantile(pit_values(y, Q, np.random.default_rng(seed)), levels)


def recalibrate(y: np.ndarray, Q: np.ndarray, levels: np.ndarray, day: np.ndarray,
                window_days: int = 60, min_days: int = 14,
                seed: int = 0) -> dict[str, np.ndarray]:
    """{'pit': Q', 'cqr': Q'} — each day from the days strictly before it."""
    pit = pit_values(y, Q, np.random.default_rng(seed))
    out = {"pit": Q.copy(), "cqr": Q.copy()}
    days = np.unique(day)
    for i, d in enumerate(days):
        cal_days = days[max(0, i - window_days):i]
        if len(cal_days) < min_days:
            continue
        cal, rows = np.isin(day, cal_days), day == d
        out["pit"][rows] = read_at_levels(Q[rows], levels, np.quantile(pit[cal], levels))
        shift = [np.quantile(y[cal] - Q[cal, j], a) for j, a in enumerate(levels)]
        out["cqr"][rows] = np.sort(Q[rows] + np.array(shift), axis=1)
    return out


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
