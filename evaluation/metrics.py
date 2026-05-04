
from __future__ import annotations
import numpy as np

# region: types & masking helper
ArrayLike = np.ndarray
def _as_1d_float_array(x: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(
            f"{name} must be 1-D; got shape {arr.shape}."
        )
    return arr

def _valid_mask(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.isfinite(y_true) & np.isfinite(y_pred)

def _check_same_length(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred shape mismatch: "
            f"{y_true.shape} vs {y_pred.shape}."
        )
# endregion

# region: core metrics
def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """
    Mean Absolute Error.
    """
    #checkers
    y_true = _as_1d_float_array(y_true, "y_true")
    y_pred = _as_1d_float_array(y_pred, "y_pred")
    _check_same_length(y_true, y_pred)
    mask = _valid_mask(y_true, y_pred)
    if not mask.any():
        return float("nan")

    err = y_true[mask] - y_pred[mask]
    return float(np.mean(np.abs(err)))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """
    Root Mean Squared Error.
    """
    #checkers
    y_true = _as_1d_float_array(y_true, "y_true")
    y_pred = _as_1d_float_array(y_pred, "y_pred")
    _check_same_length(y_true, y_pred)
    mask = _valid_mask(y_true, y_pred)
    if not mask.any():
        return float("nan")

    err = y_true[mask] - y_pred[mask]
    return float(np.sqrt(np.mean(err ** 2)))


def smape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """
    Symmetric Mean Absolute Percentage Error, expressed as a fraction
    in [0, 2] (multiply by 100 for the percentage form).

        sMAPE = (1/N) * sum  2 * |y_i - y_hat_i| / (|y_i| + |y_hat_i|)

    Handles negative prices and zeros gracefully — the reason sMAPE
    rather than MAPE is the EPF standard (Lago et al. 2021 §6.1).
    """
    y_true = _as_1d_float_array(y_true, "y_true")
    y_pred = _as_1d_float_array(y_pred, "y_pred")
    _check_same_length(y_true, y_pred)
    mask = _valid_mask(y_true, y_pred)
    if not mask.any():
        return float("nan")



    numerator = 2.0 * np.abs(y_true[mask] - y_pred[mask])
    denominator = np.abs(y_true[mask]) + np.abs(y_pred[mask])

    # Where denom == 0, both yt and yp are zero, so the absolute error is also zero.
    contributions = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0.0,
    )
    return float(np.mean(contributions))


def rmae(y_true: ArrayLike, y_pred: ArrayLike, y_naive: ArrayLike) -> float:
    """
    Relative Mean Absolute Error.

        rMAE = MAE(model) / MAE(naive)
    where the naive forecast is typically the "no-change" model (yt+1 = yt).
    """
    y_true = _as_1d_float_array(y_true, "y_true")
    y_pred = _as_1d_float_array(y_pred, "y_pred")
    y_naive = _as_1d_float_array(y_naive, "y_naive")
    _check_same_length(y_true, y_pred)
    _check_same_length(y_true, y_naive)

    # Joint mask — only rows where every series is finite count.
    mask = (
        np.isfinite(y_true)
        & np.isfinite(y_pred)
        & np.isfinite(y_naive)
    )
    if not mask.any():
        return float("nan")

    mae_model = float(np.mean(np.abs(y_true[mask] - y_pred[mask])))
    mae_naive = float(np.mean(np.abs(y_true[mask] - y_naive[mask])))

    if mae_naive == 0.0:
        return float("nan")

    return mae_model / mae_naive
# endregion


# region: aggregator
def all_metrics(y_true: ArrayLike, y_pred: ArrayLike, y_naive: ArrayLike | None = None) -> dict[str, float]:
    """
    One-stop helper returning every metric in a single dict.
    """
    out: dict[str, float] = {
        "mae":   mae(y_true, y_pred),
        "rmse":  rmse(y_true, y_pred),
        "smape": smape(y_true, y_pred),
    }
    if y_naive is not None:
        out["rmae"] = rmae(y_true, y_pred, y_naive)
    return out
# endregion