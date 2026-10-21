"""Berhu (reverse-Huber) loss: self-calibrating, no tunable threshold.

Guards the piecewise math and the autograd/analytic-gradient agreement that the
DNN and the GBDT custom objectives both rely on.
"""
import numpy as np
import pandas as pd

from epf.models.base import (ModelConfig, berhu_error, berhu_grad_hess,
                             berhu_torch)
from epf.models.lightgbm_model import LightGBMForecaster
from epf.models.xgboost_model import XGBoostForecaster


def test_reduces_to_l1_when_all_residuals_equal():
    # delta = median(|e|) = |e|, so every residual sits in the linear region.
    e = np.full(6, 2.0)
    assert berhu_error(e, np.zeros(6)) == 2.0  # == mean(|e|)


def test_spike_penalised_more_than_l1():
    # One spike far above the median absolute residual gets the quadratic push.
    pred = np.array([1.0, 1.0, 1.0, 1.0, 100.0])
    y = np.zeros(5)
    assert berhu_error(pred, y) > float(np.mean(np.abs(pred - y)))


def test_grad_hess_piecewise_and_scale():
    # abs residuals [3,1,1,3] -> delta = median = 2.
    pred = np.array([-3.0, -1.0, 1.0, 3.0])
    y = np.zeros(4)
    grad, hess = berhu_grad_hess(pred, y)
    # linear region: sign(e); quad region: e/delta
    assert np.allclose(grad, [-1.5, -1.0, 1.0, 1.5])
    # constant Hessian = 1/delta everywhere -> price-scale Newton steps
    assert np.allclose(hess, 0.5)


def test_degenerate_perfect_fit_is_finite():
    e = np.zeros(4)
    grad, hess = berhu_grad_hess(e, np.zeros(4))
    assert np.all(np.isfinite(grad)) and np.all(hess > 0)
    assert berhu_error(e, np.zeros(4)) == 0.0


def test_torch_autograd_matches_analytic_gradient():
    import torch

    pred_np = np.array([-3.0, -1.0, 0.5, 4.0])
    y_np = np.zeros(4)
    pred = torch.tensor(pred_np, requires_grad=True)
    berhu_torch(pred, torch.tensor(y_np)).backward()
    grad, _ = berhu_grad_hess(pred_np, y_np)
    # berhu_torch returns the mean, so d/dpred_i = analytic_grad_i / n
    assert np.allclose(pred.grad.numpy(), grad / len(pred_np))


# --- Tree families with objective='berhu' end to end (the custom-objective +
#     mean-y anchor wiring; without the anchor the booster can't reach the price
#     level and predictions collapse toward 0). ---

def _synthetic(n=600, seed=0):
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


def _berhu_config(name, extra_fixed):
    return ModelConfig(
        name=name, target_col="price_eur_mwh",
        params={
            "tuning": {"n_trials": 3, "sampler": "random", "sampler_seed": 1,
                       "validation": {"method": "tail_fraction", "fraction": 0.2}},
            "search_space": {
                "learning_rate": {"distribution": "log_uniform", "low": 0.05, "high": 0.3},
            },
            "fixed_params": {"objective": "berhu", **extra_fixed},
            "feature_handling": {"categorical_columns": ["hour_of_day", "day_of_week"]},
        },
    )


def _assert_learns(model, X, y):
    model.fit(X.iloc[:500], y.iloc[:500])
    preds = model.predict(X.iloc[500:]).y_pred
    yv = y.iloc[500:].to_numpy()
    assert preds.shape == (100,) and np.all(np.isfinite(preds))
    assert preds.mean() > 30.0  # reached the price level (guards the mean-y anchor)
    mae = np.abs(preds - yv).mean()
    baseline = np.abs(yv - y.iloc[:500].mean()).mean()
    assert mae < baseline  # actually learned the signal


def test_xgboost_berhu_end_to_end():
    X, y = _synthetic()
    _assert_learns(XGBoostForecaster(_berhu_config(
        "xgboost", {"eval_metric": "berhu", "tree_method": "hist",
                    "n_estimators": 60, "early_stopping_rounds": 15,
                    "verbosity": 0, "seed": 1})), X, y)


def test_lightgbm_berhu_end_to_end():
    X, y = _synthetic()
    _assert_learns(LightGBMForecaster(_berhu_config(
        "lightgbm", {"metric": "berhu", "n_estimators": 60,
                     "early_stopping_rounds": 15, "verbose": -1, "seed": 1})), X, y)
