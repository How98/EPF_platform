"""
evaluation.statistical
======================

Diebold-Mariano test for pairwise comparison of forecast accuracy.

The DM test (Diebold & Mariano 1995) is the EPF-standard significance
test for "is model A's predictive accuracy different from model B's?"
(Weron 2014 §6.4; Lago et al. 2021 §6.3).

Under H0: equal predictive accuracy, the loss differential
    d_t = L(e_{a,t}) - L(e_{b,t})
has mean zero. The DM statistic is the sample mean of d_t scaled by its
HAC standard error and is asymptotically N(0,1) under H0.

This implementation uses:
  - the truncated rectangular HAC variance from Diebold & Mariano (1995),
  - the Harvey-Leybourne-Newbold (1997) small-sample correction,
  - a Student-t reference distribution with (N-1) degrees of freedom.

This is the same configuration used by R's `forecast::dm.test` and by
the `epftoolbox` reference implementation.

References
----------
Diebold, F. X. & Mariano, R. S. (1995). "Comparing Predictive Accuracy."
    Journal of Business & Economic Statistics, 13(3), 253-263.
Harvey, D., Leybourne, S., & Newbold, P. (1997). "Testing the equality
    of prediction mean squared errors." International Journal of
    Forecasting, 13(2), 281-291.
Lago, J., Marcjasz, G., De Schutter, B., & Weron, R. (2021).
    "Forecasting day-ahead electricity prices..." Applied Energy, 293.
Weron, R. (2014). "Electricity price forecasting: A review of the
    state-of-the-art..." International Journal of Forecasting, 30(4).
"""

from __future__ import annotations
import logging
from typing import Literal
import numpy as np
from scipy import stats

LOG = logging.getLogger(__name__)


# region: public API
def diebold_mariano(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    loss: Literal["squared", "absolute"] = "squared",
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    h: int = 1,
) -> tuple[float, float]:
    """
    Diebold-Mariano test of equal predictive accuracy between two models.

    Parameters
    ----------
    errors_a : np.ndarray
        Model A's forecast errors, shape (N,). Errors are
        `y_true - y_pred_a` (sign convention is irrelevant — both
        squared and absolute losses are symmetric).
    errors_b : np.ndarray
        Model B's forecast errors, same shape and alignment as
        `errors_a`. Each index `t` must correspond to the same
        forecast origin in both arrays.
    loss : {"squared", "absolute"}
        Loss function used to construct the differential. Squared is
        the EPF default (Lago et al. 2021 §6.3).
    alternative : {"two-sided", "less", "greater"}
        - "two-sided": H1: predictive accuracies differ (default).
        - "less"     : H1: model A has *smaller* loss than model B
                       (i.e. A is better).
        - "greater"  : H1: model A has *larger* loss than model B
                       (i.e. B is better).
        For pairwise comparison tables, use "two-sided"; for the
        canonical "is my model better than the naive?" test, use "less"
        with model A = challenger, model B = naive.
    h : int
        Forecast horizon in steps. For hourly day-ahead with one-step
        DM (the EPF convention), h=1 — variance reduces to var(d)/N.
        For h>1, the truncated HAC sum runs to lag h-1.

    Returns
    -------
    (statistic, p_value) : tuple[float, float]
        DM statistic (small-sample-corrected) and two-tailed or one-tailed
        p-value depending on `alternative`. Both are Python floats.

    Raises
    ------
    ValueError
        On shape mismatch, h < 1, fewer than 2 finite paired errors,
        or invalid loss / alternative.

    Notes
    -----
    NaN entries in either error array are dropped pairwise — index `t`
    is excluded if either `errors_a[t]` or `errors_b[t]` is non-finite.
    This is the standard treatment for target-gap rows (handoff §7.3).
    """
    e_a, e_b = _validate_and_align(errors_a, errors_b, h)

    # Loss differential
    d = _loss_differential(e_a, e_b, loss)
    n = len(d)

    if n < 2:
        raise ValueError(
            f"Need >=2 paired finite errors for DM test; got {n}."
        )

    # Truncated HAC variance (Diebold & Mariano 1995, eq. 5):
    #   var_hat(d_bar) = (1/N) * (gamma_0 + 2 * sum_{k=1}^{h-1} gamma_k)
    d_mean = float(np.mean(d))
    var_d_bar = _hac_variance(d, h)

    # Defensive: truncated rectangular weighting can produce a
    # negative variance in finite samples. R's dm.test takes the
    # absolute value with a warning; we do the same.
    if var_d_bar <= 0.0:
        LOG.warning(
            "DM HAC variance non-positive (%.3e) at N=%d, h=%d; "
            "using |var| as a fallback. Results in this regime are "
            "unreliable; consider increasing N or h.",
            var_d_bar, n, h,
        )
        var_d_bar = abs(var_d_bar)
        if var_d_bar == 0.0:
            # Errors are identical; the test is degenerate.
            return 0.0, 1.0

    dm_stat = d_mean / np.sqrt(var_d_bar)

    # Harvey-Leybourne-Newbold (1997) small-sample correction.
    # Multiplies DM by sqrt((N + 1 - 2h + h(h-1)/N) / N).
    correction = np.sqrt(
        (n + 1 - 2 * h + h * (h - 1) / n) / n
    )
    dm_stat_corrected = float(dm_stat * correction)

    # P-value from Student-t with (N-1) degrees of freedom.
    p_value = _p_value_from_stat(dm_stat_corrected, df=n - 1, alternative=alternative)

    return dm_stat_corrected, p_value
# endregion


# region: helpers
def _validate_and_align(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Coerce, shape-check, drop pairwise-NaN, return aligned arrays."""
    if h < 1:
        raise ValueError(f"h must be >=1; got {h}.")

    a = np.asarray(errors_a, dtype=np.float64).ravel()
    b = np.asarray(errors_b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(
            f"errors_a and errors_b shape mismatch: {a.shape} vs {b.shape}."
        )

    # Pairwise drop of non-finite entries.
    mask = np.isfinite(a) & np.isfinite(b)
    return a[mask], b[mask]


def _loss_differential(
    e_a: np.ndarray,
    e_b: np.ndarray,
    loss: str,
) -> np.ndarray:
    """Compute d_t = L(e_a) - L(e_b) for the requested loss."""
    if loss == "squared":
        return e_a**2 - e_b**2
    if loss == "absolute":
        return np.abs(e_a) - np.abs(e_b)
    raise ValueError(
        f"loss must be 'squared' or 'absolute'; got {loss!r}."
    )


def _hac_variance(d: np.ndarray, h: int) -> float:
    """
    Diebold-Mariano (1995) truncated rectangular HAC estimator of
    Var(d_bar):

        var_hat = (1/N) * (gamma_0 + 2 * sum_{k=1}^{h-1} gamma_k)

    where gamma_k is the sample autocovariance of d at lag k. For h=1
    this reduces to var(d)/N (the iid case). For h>1, autocorrelation
    in the loss differential — induced by overlapping forecast origins
    — is accounted for via the lag-truncated sum.
    """
    n = len(d)
    d_centered = d - d.mean()

    # gamma_0 = (1/N) * sum d_centered^2  (population variance, not sample)
    gamma_0 = float(np.mean(d_centered**2))

    cov_sum = 0.0
    for k in range(1, h):
        # gamma_k = (1/N) * sum_{t=k+1}^{N} d_centered_t * d_centered_{t-k}
        gamma_k = float(np.mean(d_centered[k:] * d_centered[:-k]))
        cov_sum += gamma_k

    return (gamma_0 + 2.0 * cov_sum) / n


def _p_value_from_stat(stat: float, df: int, alternative: str) -> float:
    """Two-tailed or one-tailed p-value from a Student-t reference."""
    if alternative == "two-sided":
        # 2 * P(T > |stat|) = 2 * sf(|stat|)
        return float(2.0 * stats.t.sf(abs(stat), df=df))
    if alternative == "less":
        # H1: A < B  =>  d < 0  =>  reject for very negative DM
        return float(stats.t.cdf(stat, df=df))
    if alternative == "greater":
        # H1: A > B  =>  d > 0  =>  reject for very positive DM
        return float(stats.t.sf(stat, df=df))
    raise ValueError(
        f"alternative must be 'two-sided', 'less', or 'greater'; "
        f"got {alternative!r}."
    )
# endregion