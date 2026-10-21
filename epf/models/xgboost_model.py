"""XGBoost forecaster for day-ahead electricity prices.

Same lifecycle as LightGBMForecaster (epf/models/gbdt.py); kept as a separate
family so the two gradient-boosting libraries can be compared head to head
(marginal-gain study).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from epf.models.base import Forecast, PreparedInputs, berhu_error, berhu_grad_hess, register
from epf.models.gbdt import GBDTForecaster

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _xgb_berhu_objective(preds, dtrain):
    return berhu_grad_hess(preds, dtrain.get_label())


def _xgb_berhu_metric(preds, dtrain):
    return "berhu", berhu_error(preds, dtrain.get_label())


def _resolve_xgb_objective(params: dict, y_tr: np.ndarray):
    """When objective == 'berhu', strip the string objective/eval_metric and hand
    back the custom callable objective + metric so early stopping / Optuna select
    on the same loss. Also anchors base_score at mean(y) — a custom objective
    otherwise starts boosting from 0.5 and cannot climb to the price level before
    early stopping. Returns (params, obj, custom_metric); passthrough otherwise."""
    p = dict(params)
    if p.get("objective") == "berhu":
        p.pop("objective")
        p.pop("eval_metric", None)
        p.setdefault("base_score", float(np.mean(y_tr)))
        return p, _xgb_berhu_objective, _xgb_berhu_metric
    return p, None, None


@register("xgboost")
class XGBoostForecaster(GBDTForecaster):
    """XGBoost forecaster (`tree_method=hist`, `enable_categorical=True`)."""

    name = "xgboost"

    def _make_data(self, prep: PreparedInputs, split: int):
        X, y = prep.X, prep.y
        return (xgb.DMatrix(X.iloc[:split], label=y[:split], enable_categorical=True),
                xgb.DMatrix(X.iloc[split:], label=y[split:], enable_categorical=True),
                y[:split])

    def _train(self, data, params: dict[str, Any], seed: int) -> tuple[xgb.Booster, float]:
        dtrain, dval, y_tr = data
        p = {**self._fixed, **params}
        n_estimators = int(p.pop("n_estimators", 5000))
        early_stop = int(p.pop("early_stopping_rounds", 50))
        p, obj, custom_metric = _resolve_xgb_objective(p, y_tr)
        booster = xgb.train(
            params=p, dtrain=dtrain, num_boost_round=n_estimators,
            evals=[(dval, "val")], obj=obj, custom_metric=custom_metric,
            maximize=False, early_stopping_rounds=early_stop, verbose_eval=False,
        )
        return booster, float(booster.best_score)  # best val Berhu (or MAE)

    def _predict(self, prep: PreparedInputs, index: pd.DatetimeIndex) -> Forecast:
        return Forecast(self._booster.predict(
            xgb.DMatrix(prep.X, enable_categorical=True),
            iteration_range=(0, self._booster.best_iteration + 1)))
