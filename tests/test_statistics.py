"""Diebold-Mariano (epf.evaluation.statistics). At h = 1 the HLN-corrected statistic
equals the one-sample t statistic of the loss differential (population variance x
(n-1)/n correction = sample variance), so scipy's t-test is an independent reference."""

import numpy as np
import pytest
from scipy import stats

from epf.evaluation.statistics import diebold_mariano


@pytest.mark.parametrize("loss, f", [("squared", np.square), ("absolute", np.abs)])
def test_h1_matches_one_sample_t_test(loss, f):
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1.0, 500), rng.normal(0, 1.2, 500)
    ref = stats.ttest_1samp(f(a) - f(b), 0.0)
    stat, p = diebold_mariano(a, b, loss=loss)
    assert stat == pytest.approx(ref.statistic, rel=1e-10)
    assert p == pytest.approx(ref.pvalue, rel=1e-10)


def test_one_sided_direction_and_identical_errors():
    rng = np.random.default_rng(1)
    small, large = rng.normal(0, 1, 300), rng.normal(0, 3, 300)
    stat, p_less = diebold_mariano(small, large, alternative="less")   # H1: A beats B
    assert stat < 0 and p_less < 1e-6
    assert diebold_mariano(small, large, alternative="greater")[1] > 0.99
    assert diebold_mariano(small, large)[1] == pytest.approx(2 * p_less)
    assert diebold_mariano(small, small) == (0.0, 1.0)


def test_nans_dropped_pairwise_and_hac_lag():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 1, 400), rng.normal(0, 1.1, 400)
    a_nan = a.copy()
    a_nan[::7] = np.nan
    keep = np.isfinite(a_nan)
    assert diebold_mariano(a_nan, b) == diebold_mariano(a[keep], b[keep])
    # h = 2 adds the lag-1 autocovariance: d_t = (e_t + e_{t-1})^2 - ..., strongly
    # autocorrelated, so the HAC variance grows and |stat| shrinks vs h = 1.
    ma = a + np.r_[0.0, a[:-1]]
    assert abs(diebold_mariano(ma, b, h=2)[0]) < abs(diebold_mariano(ma, b, h=1)[0])
    with pytest.raises(ValueError):
        diebold_mariano(a, b[:-1])
