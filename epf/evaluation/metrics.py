"""Forecast accuracy metrics: the four EPF point metrics (Lago et al. 2021)
plus the probabilistic block (Marcjasz et al. 2023)."""

from __future__ import annotations
import numpy as np

ArrayLike = np.typing.ArrayLike


def _as_1d_float_array(x: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D; got shape {arr.shape}.")
    return arr


def _finite(**series: ArrayLike) -> tuple[np.ndarray, ...] | None:
    """Coerce each named series to 1-D float, require a common shape, and return
    them all masked to the rows where EVERY series is finite. None if no row is."""
    arrs = {name: _as_1d_float_array(x, name) for name, x in series.items()}
    shapes = {name: a.shape for name, a in arrs.items()}
    if len(set(shapes.values())) > 1:
        raise ValueError(f"shape mismatch between inputs: {shapes}.")
    mask = np.logical_and.reduce([np.isfinite(a) for a in arrs.values()])
    if not mask.any():
        return None
    return tuple(a[mask] for a in arrs.values())


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error."""
    valid = _finite(y_true=y_true, y_pred=y_pred)
    if valid is None:
        return float("nan")
    y_true, y_pred = valid
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error."""
    valid = _finite(y_true=y_true, y_pred=y_pred)
    if valid is None:
        return float("nan")
    y_true, y_pred = valid
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """sMAPE as a fraction in [0, 2]: mean of 2|y - y_hat| / (|y| + |y_hat|).
    Handles negative prices and zeros — why sMAPE, not MAPE, is the EPF standard."""
    valid = _finite(y_true=y_true, y_pred=y_pred)
    if valid is None:
        return float("nan")
    y_true, y_pred = valid

    numerator = 2.0 * np.abs(y_true - y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred)
    # Where denom == 0 both values are zero, so the absolute error is zero too.
    contributions = np.divide(
        numerator, denominator,
        out=np.zeros_like(numerator), where=denominator > 0.0,
    )
    return float(np.mean(contributions))


def rmae(y_true: ArrayLike, y_pred: ArrayLike, y_naive: ArrayLike) -> float:
    """rMAE = MAE(model) / MAE(naive), scored only on rows where all three are
    finite. The naive is the seasonal one this harness uses — price at t-168h
    (`benchmarks.NAIVE_LAG_HOURS`), not a no-change forecast."""
    valid = _finite(y_true=y_true, y_pred=y_pred, y_naive=y_naive)
    if valid is None:
        return float("nan")
    y_true, y_pred, y_naive = valid

    mae_model = float(np.mean(np.abs(y_true - y_pred)))
    mae_naive = float(np.mean(np.abs(y_true - y_naive)))

    if mae_naive == 0.0:
        return float("nan")

    return mae_model / mae_naive

# `q_preds` is always (n_obs, n_levels), column j holding the forecast quantile
# at level `q_levels[j]`. Rows with a non-finite target or quantile are dropped.
def _valid_q_mask(y_true: np.ndarray, q_preds: np.ndarray) -> np.ndarray:
    return np.isfinite(y_true) & np.isfinite(q_preds).all(axis=1)


def pinball_series(
    y_true: ArrayLike, q_preds: ArrayLike, q_levels: ArrayLike,
) -> np.ndarray:
    """Per-observation pinball loss averaged over the quantile levels.
    PL_tau(y, q) = (tau - 1{y < q}) * (y - q). NaN where the row is unscorable."""
    y_true = _as_1d_float_array(y_true, "y_true")
    q_preds = np.asarray(q_preds, dtype=np.float64)
    q_levels = _as_1d_float_array(q_levels, "q_levels")
    if q_preds.ndim != 2 or q_preds.shape[0] != y_true.shape[0]:
        raise ValueError(
            f"q_preds must be (n_obs, n_levels) matching y_true; "
            f"got {q_preds.shape} vs {y_true.shape}."
        )
    if q_preds.shape[1] != q_levels.shape[0]:
        raise ValueError(
            f"q_preds has {q_preds.shape[1]} levels but q_levels has "
            f"{q_levels.shape[0]}."
        )

    out = np.full(y_true.shape, np.nan)
    mask = _valid_q_mask(y_true, q_preds)
    if not mask.any():
        return out

    err = y_true[mask, None] - q_preds[mask]
    losses = np.where(err >= 0.0, q_levels * err, (q_levels - 1.0) * err)
    out[mask] = losses.mean(axis=1)
    return out


def crps_series(
    y_true: ArrayLike, q_preds: ArrayLike, q_levels: ArrayLike,
) -> np.ndarray:
    """Per-observation CRPS, approximated from the quantile grid as twice the
    mean pinball loss (the paper's `CRPS via pinball score across 99
    percentiles`). Exact in the limit of a dense equidistant grid."""
    return 2.0 * pinball_series(y_true, q_preds, q_levels)


def coverage(y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    """Empirical coverage (PICP): share of observations inside [lower, upper]."""
    y_true = _as_1d_float_array(y_true, "y_true")
    lower = _as_1d_float_array(lower, "lower")
    upper = _as_1d_float_array(upper, "upper")
    mask = np.isfinite(y_true) & np.isfinite(lower) & np.isfinite(upper)
    if not mask.any():
        return float("nan")
    inside = (y_true[mask] >= lower[mask]) & (y_true[mask] <= upper[mask])
    return float(np.mean(inside))


def kupiec_p_value(
    y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike, nominal: float,
) -> float:
    """Kupiec (1995) unconditional-coverage LR test on the prediction interval.
    H0: true coverage == `nominal`. Small p = the PI is mis-calibrated.
    Returns the chi2(1) p-value (NaN if the sample is degenerate)."""
    from scipy import stats

    y_true = _as_1d_float_array(y_true, "y_true")
    lower = _as_1d_float_array(lower, "lower")
    upper = _as_1d_float_array(upper, "upper")
    mask = np.isfinite(y_true) & np.isfinite(lower) & np.isfinite(upper)
    n = int(mask.sum())
    if n == 0:
        return float("nan")

    hits = int(np.sum((y_true[mask] >= lower[mask]) & (y_true[mask] <= upper[mask])))
    pi_hat = hits / n
    if pi_hat in (0.0, 1.0):
        # Degenerate MLE: the unrestricted log-likelihood is 0, so LR reduces to
        # the restricted term alone.
        ll_unrestricted = 0.0
    else:
        ll_unrestricted = hits * np.log(pi_hat) + (n - hits) * np.log(1.0 - pi_hat)
    ll_restricted = hits * np.log(nominal) + (n - hits) * np.log(1.0 - nominal)
    lr = -2.0 * (ll_restricted - ll_unrestricted)
    return float(stats.chi2.sf(max(lr, 0.0), df=1))

def all_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_naive: ArrayLike | None = None,
    q_preds: ArrayLike | None = None,
    q_levels: ArrayLike | None = None,
) -> dict[str, float]:
    """
    One-stop helper returning every metric in a single dict.

    Passing a quantile grid (`q_preds` (n_obs, n_levels) + `q_levels`) adds the
    probabilistic block: CRPS, mean pinball, and coverage + Kupiec p-values for
    the 50% and 90% prediction intervals (Marcjasz et al. 2023).
    """
    out: dict[str, float] = {
        "mae":   mae(y_true, y_pred),
        "rmse":  rmse(y_true, y_pred),
        "smape": smape(y_true, y_pred),
    }
    if y_naive is not None:
        out["rmae"] = rmae(y_true, y_pred, y_naive)
    if q_preds is not None and q_levels is not None:
        out.update(_probabilistic_metrics(y_true, q_preds, q_levels))
    return out


def _probabilistic_metrics(
    y_true: ArrayLike, q_preds: ArrayLike, q_levels: ArrayLike,
) -> dict[str, float]:
    y_true = _as_1d_float_array(y_true, "y_true")
    q_preds = np.asarray(q_preds, dtype=np.float64)
    q_levels = _as_1d_float_array(q_levels, "q_levels")

    pinball = pinball_series(y_true, q_preds, q_levels)
    out = {
        "pinball": float(np.nanmean(pinball)) if np.isfinite(pinball).any() else float("nan"),
        "crps": float(np.nanmean(2.0 * pinball)) if np.isfinite(pinball).any() else float("nan"),
    }

    # Coverage of the central PIs the paper reports, when the grid carries them.
    for width in (0.50, 0.90):
        lo_level, hi_level = (1.0 - width) / 2.0, (1.0 + width) / 2.0
        lo_i, hi_i = _nearest_level(q_levels, lo_level), _nearest_level(q_levels, hi_level)
        if lo_i is None or hi_i is None:
            continue
        pct = int(round(width * 100))
        out[f"coverage_{pct}"] = coverage(y_true, q_preds[:, lo_i], q_preds[:, hi_i])
        out[f"kupiec_p_{pct}"] = kupiec_p_value(
            y_true, q_preds[:, lo_i], q_preds[:, hi_i], nominal=width)
    return out


def _nearest_level(q_levels: np.ndarray, target: float, tol: float = 1e-6) -> int | None:
    """Index of `target` in the grid, or None if the grid does not carry it."""
    i = int(np.argmin(np.abs(q_levels - target)))
    return i if abs(q_levels[i] - target) <= tol else None
