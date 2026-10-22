"""Residual-autocorrelation correction layer (two-step hybrid).

Step one is any base forecaster on the feature artifact; step two fits a
seasonal-lag AR model on the base model's training residuals and adds its
multi-step forecast to the base prediction. Short lags (1-3h) absorb the
residual autocorrelation an ARMA would; the 24/48/168h lags absorb the
daily/weekly seasonal dynamics a Holt-Winters would — but the fit is plain
OLS (statsmodels AutoReg), fast enough to refit inside every walk-forward
recalibration block.

# ponytail: AR-only sleeve; swap in full ARMA/SARIMA (slow MLE) only if the
# Ljung-Box table says these lags leave structure behind.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.ar_model import AutoReg

from epf.models.base import Forecast

__all__ = ["ResidualAR", "ResidualCorrector", "ljung_box", "DEFAULT_LAGS"]

# 1-3h: short-range autocorrelation; 24/48/168h: daily & weekly seasonality.
DEFAULT_LAGS = (1, 2, 3, 24, 48, 168)


class ResidualAR:
    """Seasonal-lag AR fitted on an hourly residual series (tz-aware index)."""

    def __init__(self, lags: tuple[int, ...] = DEFAULT_LAGS) -> None:
        self.lags = tuple(sorted(lags))
        self._result = None
        self._train_end: pd.Timestamp | None = None

    def fit(self, residuals: pd.Series) -> "ResidualAR":
        # Regular hourly grid; gaps become the residual mean (~0) so OLS lag
        # alignment stays honest across missing hours.
        r = residuals.sort_index().asfreq("h").fillna(0.0)
        if len(r) < 2 * max(self.lags):
            raise ValueError(
                f"Need >= {2 * max(self.lags)} hourly residuals to fit lags "
                f"{self.lags}; got {len(r)}.")
        self._result = AutoReg(r, lags=list(self.lags), trend="c").fit()
        self._train_end = r.index[-1]
        return self

    def forecast(self, until: pd.Timestamp) -> pd.Series:
        """Recursive forecast for every hour in (train_end, until]. Far
        horizons decay to the residual mean, so corrections fade out."""
        if self._result is None:
            raise RuntimeError("ResidualAR.forecast called before fit.")
        steps = int((until - self._train_end) / pd.Timedelta("1h"))
        if steps <= 0:
            return pd.Series(dtype=float)
        idx = pd.date_range(self._train_end + pd.Timedelta("1h"),
                            periods=steps, freq="h")
        return pd.Series(np.asarray(self._result.forecast(steps)), index=idx)


class ResidualCorrector:
    """Wraps any fit/predict base model (evaluation.runner.ModelProtocol) and
    adds the AR residual forecast to its point forecast. X must carry the hourly
    tz-aware DatetimeIndex of the feature frame."""

    def __init__(self, base, lags: tuple[int, ...] = DEFAULT_LAGS) -> None:
        # The AR layer shifts the point forecast only; a quantile grid would stay
        # uncorrected and CRPS/coverage would no longer describe the served forecast.
        if getattr(base, "distributional", False):
            raise ValueError(
                f"residual_correction is not supported for the distributional model "
                f"'{base.name}': the AR layer would correct the point forecast but not "
                f"the predictive distribution.")
        self.base = base
        self.ar = ResidualAR(lags)
        self.name = f"{getattr(base, 'name', 'model')}_ar"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ResidualCorrector":
        self.base.fit(X, y)
        base_pred = pd.Series(self.base.predict(X).y_pred, index=y.index)
        self.ar.fit(y - base_pred)  # NaN targets drop out via the 0-fill in fit
        return self

    def predict(self, X: pd.DataFrame) -> Forecast:
        """The base forecast, its point forecast corrected; the uncorrected one is
        kept as `y_pred_base` for the before/after Ljung-Box table."""
        if not isinstance(X.index, pd.DatetimeIndex):
            raise TypeError("ResidualCorrector needs a DatetimeIndex on X.")
        f = self.base.predict(X)
        correction = (self.ar.forecast(X.index.max())
                      .reindex(X.index).fillna(0.0).to_numpy())
        return replace(f, y_pred=f.y_pred + correction,
                       extra={"y_pred_base": f.y_pred, **f.extra})


def ljung_box(residuals: pd.Series, lags: tuple[int, ...] = (24, 168)) -> pd.DataFrame:
    """Ljung-Box Q-test table (lb_stat / lb_pvalue per lag). Small p-values
    mean autocorrelation remains — run before and after correction."""
    return acorr_ljungbox(residuals.dropna(), lags=list(lags), return_df=True)
