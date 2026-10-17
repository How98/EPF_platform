"""Point metrics and the Kupiec test (epf.evaluation.metrics) on hand-computed values.
The probabilistic block (pinball, CRPS, coverage) is covered in test_ddnn.py."""

import numpy as np
import pytest
from scipy import stats

from epf.evaluation.metrics import all_metrics, kupiec_p_value, mae, rmae, rmse, smape


def test_point_metrics_on_known_values():
    y, f, naive = np.array([10.0, -20.0, 0.0, 40.0]), np.array([12.0, -16.0, 0.0, 30.0]), np.array([0.0, 0.0, 0.0, 0.0])
    assert mae(y, f) == pytest.approx((2 + 4 + 0 + 10) / 4)
    assert rmse(y, f) == pytest.approx(np.sqrt((4 + 16 + 0 + 100) / 4))
    # 2|e| / (|y| + |f|); the 0/0 row counts as 0 (both zero: no error)
    assert smape(y, f) == pytest.approx((4 / 22 + 8 / 36 + 0 + 20 / 70) / 4)
    assert rmae(y, f, naive) == pytest.approx(4.0 / (70 / 4))
    assert rmae(y, y, y) != rmae(y, y, y)                       # naive MAE 0 -> NaN


def test_rows_with_any_nan_are_dropped_jointly():
    y, f, naive = np.array([1.0, 2.0, np.nan, 4.0]), np.array([1.0, np.nan, 3.0, 5.0]), np.array([0.0, 0.0, 0.0, np.nan])
    assert mae(y, f) == pytest.approx(0.5)                      # rows 0 and 3
    assert rmae(y, f, naive) == pytest.approx(0.0)              # row 0 only
    assert np.isnan(mae([np.nan], [1.0]))
    assert set(all_metrics(y, f, naive)) == {"mae", "rmse", "smape", "rmae"}
    with pytest.raises(ValueError):
        mae(y, f[:-1])


def test_kupiec_matches_the_likelihood_ratio():
    n, hits, nominal = 100, 80, 0.9
    y = np.r_[np.zeros(hits), np.full(n - hits, 5.0)]           # 80 inside [-1, 1]
    lo, hi = np.full(n, -1.0), np.full(n, 1.0)
    lr = -2 * (hits * np.log(nominal) + (n - hits) * np.log(1 - nominal)
               - hits * np.log(0.8) - (n - hits) * np.log(0.2))
    assert kupiec_p_value(y, lo, hi, nominal) == pytest.approx(stats.chi2.sf(lr, 1))
    assert kupiec_p_value(y, lo, hi, 0.8) == pytest.approx(1.0)  # exact coverage
    assert 0 < kupiec_p_value(np.zeros(n), lo, hi, nominal) < 1  # all inside: degenerate MLE
