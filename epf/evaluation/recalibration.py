"""Quantile-grid recalibration (rolling, non-anticipative): the PIT remap the live
imbalance job serves, and the offline comparison of two methods.

  * pit — probability-space remap (Kuleshov et al. 2018): level tau is read at the
          level tau' = the tau-quantile of the window's PIT values. Monotone by construction.
  * cqr — per-level conformal shift (Romano et al. 2019, one-sided): q_tau + the
          tau-quantile of (y - q_tau) in the window; rows re-sorted if levels cross.
"""

from __future__ import annotations

import numpy as np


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
    the tau-quantile of the window's PIT values. Used live (epf.live.serve)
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
