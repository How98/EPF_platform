"""Offline smoke test for XGBoostForecaster: fit -> predict on synthetic data
(tiny search) and the fit/predict feature-schema guard. Mirrors the LightGBM
contract; no network, no DB."""

import numpy as np
import pandas as pd
import pytest

from epf.models.base import ModelConfig
from epf.models.xgboost_model import XGBoostForecaster


def _synthetic(n=600, seed=0):
    """Hourly price driven by hour-of-day + a numeric feature; tz-aware index."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="h", tz="UTC")
    hod = idx.hour.to_numpy()
    load = rng.normal(size=n)
    y = 50 + 10 * np.sin(2 * np.pi * hod / 24) + 5 * load + rng.normal(scale=0.5, size=n)
    X = pd.DataFrame(
        {"hour_of_day": hod, "day_of_week": idx.dayofweek.to_numpy(), "load": load},
        index=idx,
    )
    return X, pd.Series(y, index=idx, name="price_eur_mwh")


def _config():
    return ModelConfig(
        name="xgboost",
        target_col="price_eur_mwh",
        params={
            "tuning": {"n_trials": 3, "sampler": "random", "sampler_seed": 1,
                       "validation": {"method": "tail_fraction", "fraction": 0.2}},
            "search_space": {
                "learning_rate": {"distribution": "log_uniform", "low": 0.05, "high": 0.3},
                "max_depth": {"distribution": "int_uniform", "low": 3, "high": 6},
            },
            "fixed_params": {"objective": "reg:absoluteerror", "eval_metric": "mae",
                             "tree_method": "hist", "n_estimators": 50,
                             "early_stopping_rounds": 10, "verbosity": 0, "seed": 1},
            "feature_handling": {"categorical_columns": ["hour_of_day", "day_of_week"]},
        },
    )


def test_fit_predict_learns_signal():
    X, y = _synthetic()
    model = XGBoostForecaster(_config())
    model.fit(X.iloc[:500], y.iloc[:500])
    preds = model.predict(X.iloc[500:]).y_pred

    assert preds.shape == (100,)
    assert np.all(np.isfinite(preds))
    # Beats predicting the train mean (the model actually learned something).
    mae = np.abs(preds - y.iloc[500:].to_numpy()).mean()
    baseline = np.abs(y.iloc[500:].to_numpy() - y.iloc[:500].mean()).mean()
    assert mae < baseline


def test_predict_schema_drift_raises():
    X, y = _synthetic()
    model = XGBoostForecaster(_config())
    model.fit(X.iloc[:500], y.iloc[:500])
    with pytest.raises(ValueError, match="schema drift"):
        model.predict(X.iloc[500:].drop(columns=["load"]))
