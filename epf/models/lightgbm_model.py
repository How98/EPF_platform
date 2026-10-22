"""LightGBM forecaster for day-ahead electricity prices.

Single global model with native categorical handling. Hyperparameters come from
the best-params store per (region, season); Optuna searches only when a season
has no stored entry, so each season is tuned at most once.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from epf.models.base import Forecast, PreparedInputs, berhu_error, berhu_grad_hess, register
from epf.models.gbdt import GBDTForecaster

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _lgb_berhu_objective(preds, dataset):
    return berhu_grad_hess(preds, dataset.get_label())


def _lgb_berhu_eval(preds, dataset):
    return "berhu", berhu_error(preds, dataset.get_label()), False  # lower is better


def _resolve_lgb_objective(params: dict):
    """When objective == 'berhu', swap in the custom callable objective, disable
    LightGBM's built-in metrics and register the Berhu eval so early stopping /
    Optuna select on the same loss. Returns (params, feval, best_score_metric_key).
    Any other objective passes through unchanged (LightGBM stores MAE as 'l1')."""
    p = dict(params)
    if p.get("objective") == "berhu":
        p["objective"] = _lgb_berhu_objective
        p["metric"] = "None"  # built-ins off; feval registers 'berhu'
        return p, _lgb_berhu_eval, "berhu"
    return p, None, "l1"


@register("lightgbm")
class LightGBMForecaster(GBDTForecaster):
    """LightGBM forecaster: one global model over the shared artifact."""

    name = "lightgbm"

    def __init__(self, config=None) -> None:
        super().__init__(config)
        self._init_score: float = 0.0  # mean-y anchor for the Berhu custom objective

    def _make_data(self, prep: PreparedInputs, split: int) -> tuple[lgb.Dataset, lgb.Dataset]:
        """A custom objective boosts from 0, so the Berhu fit is anchored at mean(y)
        through init_score; LightGBM's predict does not add it back (_predict does)."""
        X, y = prep.X, prep.y
        berhu = self._fixed.get("objective") == "berhu"
        self._init_score = float(np.mean(y[:split])) if berhu else 0.0
        init = (np.full(split, self._init_score), np.full(len(y) - split, self._init_score)) \
            if berhu else (None, None)
        cat = prep.extras.get("categorical_cols", [])
        train = lgb.Dataset(X.iloc[:split], label=y[:split], categorical_feature=cat,
                            init_score=init[0], free_raw_data=False)
        val = lgb.Dataset(X.iloc[split:], label=y[split:], categorical_feature=cat,
                          reference=train, init_score=init[1], free_raw_data=False)
        return train, val

    def _train(self, data, params: dict[str, Any], seed: int) -> tuple[lgb.Booster, float]:
        train, val = data
        p = {**self._fixed, **params}
        n_estimators = p.pop("n_estimators", 5000)
        early_stop = p.pop("early_stopping_rounds", 50)
        p, feval, metric_key = _resolve_lgb_objective(p)
        booster = lgb.train(
            params=p, train_set=train, num_boost_round=n_estimators,
            valid_sets=[val], valid_names=["val"], feval=feval,
            callbacks=[lgb.early_stopping(stopping_rounds=early_stop, verbose=False),
                       lgb.log_evaluation(period=0)],
        )
        return booster, float(booster.best_score["val"][metric_key])  # Berhu (or MAE='l1')

    def _predict(self, prep: PreparedInputs, index: pd.DatetimeIndex) -> Forecast:
        return Forecast(self._booster.predict(
            prep.X, num_iteration=self._booster.best_iteration) + self._init_score)
