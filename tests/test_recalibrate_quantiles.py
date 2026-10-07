"""3c: rolling quantile recalibration narrows a too-wide grid without peeking ahead."""

import numpy as np
from scipy.stats import norm

from scripts.recalibrate_quantiles import recalibrate


def test_recalibration_fixes_a_too_wide_grid_and_is_non_anticipative():
    rng = np.random.default_rng(0)
    days, per_day = 60, 96
    levels = np.arange(1, 100) / 100
    y = rng.normal(0, 1, days * per_day)
    Q = np.tile(norm.ppf(levels) * 2.0, (len(y), 1))       # sd 2 forecast for sd 1 truth
    day = np.repeat(np.arange(days), per_day)
    out = recalibrate(y, Q, levels, day, window_days=30, min_days=10)
    late = day >= 30
    for G in out.values():
        assert (G[day < 10] == Q[day < 10]).all()                  # warm-up untouched
        cov = ((y >= G[:, 4]) & (y <= G[:, 94]))[late].mean()      # 90 % interval
        assert abs(cov - 0.90) < 0.03                              # raw: ~1.00
        assert (np.diff(G, axis=1) >= -1e-12).all()

    y2 = y.copy()
    y2[day == days - 1] += 100.0                                   # change only the last day
    out2 = recalibrate(y2, Q, levels, day, window_days=30, min_days=10)
    for k in out:
        assert np.array_equal(out[k], out2[k])                     # no day sees itself or later
