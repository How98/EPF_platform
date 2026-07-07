"""Diebold-Mariano test (1995) with truncated rectangular HAC variance,
Harvey-Leybourne-Newbold (1997) small-sample correction, and Student-t
reference — the same configuration as R's `forecast::dm.test` and epftoolbox."""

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
    """Diebold-Mariano test of equal predictive accuracy. Returns (statistic, p_value).

    Errors must be index-aligned; NaNs are dropped pairwise. alternative="less"
    tests H1 "A has smaller loss than B" (challenger-vs-naive convention);
    h=1 is the EPF standard, h>1 extends the HAC sum to lag h-1.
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
    """DM (1995) truncated rectangular HAC estimator:
    var_hat = (1/N) * (gamma_0 + 2*sum_{k=1}^{h-1} gamma_k); h=1 -> var(d)/N."""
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