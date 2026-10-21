"""Offline tests for the residual-autocorrelation correction layer."""

import numpy as np
import pandas as pd

import pytest

from epf.models.base import Forecast
from epf.models.residual import ResidualAR, ResidualCorrector, ljung_box


def _ar1(n, phi=0.8, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.Series(x, index=idx)


class _ZeroModel:
    """Base model that never learns the residual structure."""
    def fit(self, X, y):
        return self

    def predict(self, X):
        return Forecast(np.zeros(len(X)))


def test_corrector_refuses_a_distributional_base():
    class _Distributional(_ZeroModel):
        name, distributional = "dist", True

    with pytest.raises(ValueError, match="distributional"):
        ResidualCorrector(_Distributional())


def test_ljung_box_flags_autocorrelation():
    idx = pd.date_range("2024-01-01", periods=2000, freq="h", tz="UTC")
    white = pd.Series(np.random.default_rng(1).normal(size=2000), index=idx)
    assert ljung_box(white, lags=(24,))["lb_pvalue"].iloc[0] > 0.01
    assert ljung_box(_ar1(2000), lags=(24,))["lb_pvalue"].iloc[0] < 1e-6


def test_residual_ar_one_step_tracks_phi():
    s = _ar1(4000, phi=0.8)
    ar = ResidualAR(lags=(1,)).fit(s)
    nxt = ar.forecast(s.index[-1] + pd.Timedelta("1h")).iloc[0]
    assert abs(nxt - 0.8 * s.iloc[-1]) < 0.3


def test_forecast_before_train_end_is_empty():
    s = _ar1(500)
    ar = ResidualAR(lags=(1, 24)).fit(s)
    assert ar.forecast(s.index[0]).empty


def test_corrector_beats_uncorrected_base():
    y = _ar1(3000)
    X = pd.DataFrame(index=y.index)   # featureless: base predicts 0
    X_train, y_train = X.iloc[:-24], y.iloc[:-24]
    X_test, y_test = X.iloc[-24:], y.iloc[-24:]
    # a gap in the test index must not break alignment
    X_test, y_test = X_test.drop(X_test.index[3]), y_test.drop(y_test.index[3])

    model = ResidualCorrector(_ZeroModel()).fit(X_train, y_train)
    f = model.predict(X_test)
    pred = f.y_pred
    assert (f.extra["y_pred_base"] == 0).all()   # the uncorrected base rides along

    base_mae = y_test.abs().mean()
    corrected_mae = (y_test - pred).abs().mean()
    assert corrected_mae < base_mae

    # and the corrected residuals carry less autocorrelation at lag 24
    raw_stat = ljung_box(y_test, lags=(6,))["lb_stat"].iloc[0]
    corr_stat = ljung_box(y_test - pred, lags=(6,))["lb_stat"].iloc[0]
    assert corr_stat < raw_stat
