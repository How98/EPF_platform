"""XGBoost forecaster for day-ahead electricity prices.

Structural twin of LightGBMForecaster: single global model, native
categorical handling, best-params store per (region, season), Optuna search
only when a season has no stored entry. Kept as a separate family so the two
gradient-boosting libraries can be compared head to head (marginal-gain study).
The model-agnostic helpers (YAML->Optuna suggestion, calendar casting,
chronological val split) are reused from lightgbm_model — same behaviour, no
drift.
"""

from __future__ import annotations
import logging
from typing import Any
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from epf.models.base import (BaseForecaster, ModelConfig, PreparedInputs,
                             berhu_error, berhu_grad_hess, register,
                             run_search, suggest_param)
from epf.models.lightgbm_model import _cast_categorical, _chronological_split

LOG = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _xgb_berhu_objective(preds, dtrain):
    return berhu_grad_hess(preds, dtrain.get_label())


def _xgb_berhu_metric(preds, dtrain):
    return "berhu", berhu_error(preds, dtrain.get_label())


def _resolve_xgb_objective(params: dict, y_tr=None):
    """When objective == 'berhu', strip the string objective/eval_metric and hand
    back the custom callable objective + metric so early stopping / Optuna select
    on the same loss. Also anchors base_score at mean(y) — a custom objective
    otherwise starts boosting from 0.5 and cannot climb to the price level before
    early stopping. Returns (params, obj, custom_metric); passthrough otherwise."""
    p = dict(params)
    if p.get("objective") == "berhu":
        p.pop("objective")
        p.pop("eval_metric", None)
        if y_tr is not None:
            p.setdefault("base_score", float(np.mean(y_tr)))
        return p, _xgb_berhu_objective, _xgb_berhu_metric
    return p, None, None


@register("xgboost")
class XGBoostForecaster(BaseForecaster):
    """
    XGBoost forecaster — single global model with native categorical handling
    (`tree_method=hist`, `enable_categorical=True`). Hyperparameters come from
    the best-params store per (region, season); Optuna searches only when a
    season has no stored entry and saves the result, so each season is tuned at
    most once.
    """

    name = "xgboost"

    def __init__(self, config: ModelConfig | None = None) -> None:
        if config is None:
            config = ModelConfig(name=self.name)
        super().__init__(config)

        self._booster: xgb.Booster | None = None
        self._categorical_cols: list[str] | None = None
        self._feature_schema: tuple[str, ...] | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostForecaster":
        """Per-block entry point used by evaluation/runner.py."""
        season, block_idx = self._resolve_season_params(X)
        prepared = self._apply_feature_filter(
            self.prepare_inputs(self._with_target(X, y), self.config), season=season)
        return self._fit_prepared(
            prepared, force_tune=self._best_params is None,
            block_idx=block_idx, season=season,
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        prepared = self._apply_feature_filter(
            self.prepare_inputs(self._with_target(X), self.config))
        return self._predict_prepared(prepared)

    def prepare_inputs(
        self,
        feature_df: pd.DataFrame,
        config: ModelConfig,
    ) -> PreparedInputs:
        """Cast calendar columns to Categorical with fixed domains; everything
        else passes through unchanged (same artifact contract as LightGBM)."""
        target_col = config.target_col

        if target_col not in feature_df.columns:
            raise KeyError(f"target column {target_col!r} not in feature_df.")
        if "weather_source" in feature_df.columns:
            raise ValueError(
                "weather_source must be excluded via evaluation.yaml "
                "metadata_cols before reaching XGBoostForecaster.prepare_inputs."
            )

        params = config.params or {}
        feat_cfg = params.get("feature_handling", {})
        categorical_cols = tuple(feat_cfg.get("categorical_columns", ()))

        df_cast = _cast_categorical(feature_df, categorical_cols)

        y = df_cast[target_col].to_numpy(dtype=np.float64)
        X = df_cast.drop(columns=[target_col])

        self._categorical_cols = [c for c in categorical_cols if c in X.columns]

        # DataFrame (not ndarray): XGBoost reads the category dtype via
        # enable_categorical, which numpy can't carry.
        return PreparedInputs(
            X=X,
            y=y,
            index=df_cast.index,
            feature_names=list(X.columns),
            extras={"categorical_cols": self._categorical_cols},
        )

    def _fit_prepared(
        self,
        prep: PreparedInputs,
        force_tune: bool,
        block_idx: int,
        season: str = "",
    ) -> "XGBoostForecaster":
        """Fit XGBoost on prepared inputs; Optuna-search first if force_tune."""
        if not isinstance(prep.X, pd.DataFrame):
            raise TypeError(
                "XGBoost expects PreparedInputs.X to be a DataFrame "
                f"(for categorical dtype). Got {type(prep.X).__name__}."
            )

        params = self.config.params or {}
        tune_cfg = params.get("tuning", {})
        val_cfg = tune_cfg.get("validation", {"method": "tail_fraction", "fraction": 0.10})
        fixed = dict(params.get("fixed_params", {}))

        X_df = prep.X
        y_ser = pd.Series(prep.y, index=prep.index)

        finite_mask = np.isfinite(y_ser.to_numpy())
        if not finite_mask.all():
            X_df = X_df.loc[finite_mask]
            y_ser = y_ser.loc[finite_mask]

        if len(y_ser) == 0:
            raise ValueError("XGBoost.fit received empty training set.")

        X_tr, y_tr, X_val, y_val = _chronological_split(X_df, y_ser, val_cfg)

        if force_tune or self._best_params is None:
            LOG.info(
                "XGBoost tuning at block %d: season=%s, %d trials",
                block_idx, season, int(tune_cfg.get("n_trials", 50)),
            )
            self._save_tuned(
                self._run_optuna(X_tr, y_tr, X_val, y_val, params), block_idx, season)
        else:
            LOG.debug(
                "XGBoost block_idx=%d (reusing locked params, train=%d, val=%d)",
                block_idx, len(X_tr), len(X_val),
            )

        n_estimators, early_stop, booster_params = _split_train_kwargs(
            {**fixed, **self._best_params}
        )

        dtrain = xgb.DMatrix(X_tr, label=y_tr.to_numpy(), enable_categorical=True)
        dval = xgb.DMatrix(X_val, label=y_val.to_numpy(), enable_categorical=True)

        booster_params, obj, custom_metric = _resolve_xgb_objective(booster_params, y_tr)
        self._booster = xgb.train(
            params=booster_params,
            dtrain=dtrain,
            num_boost_round=n_estimators,
            evals=[(dval, "val")],
            obj=obj,
            custom_metric=custom_metric,
            maximize=False,
            early_stopping_rounds=early_stop,
            verbose_eval=False,
        )

        self._feature_schema = tuple(prep.feature_names)
        self._fitted = True
        return self

    def _run_optuna(
        self,
        X_tr: pd.DataFrame,
        y_tr: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        params: dict,
    ) -> dict[str, Any]:
        """Optuna search returning the best hyperparameter config."""
        search_space = params["search_space"]
        fixed = dict(params.get("fixed_params", {}))

        # Build DMatrices once (Optuna trials reuse them)
        dtrain = xgb.DMatrix(X_tr, label=y_tr.to_numpy(), enable_categorical=True)
        dval = xgb.DMatrix(X_val, label=y_val.to_numpy(), enable_categorical=True)

        n_estimators, early_stop, trainable_fixed = _split_train_kwargs(fixed)

        def objective(trial) -> float:
            sampled = {
                name: suggest_param(trial, name, spec)
                for name, spec in search_space.items()
            }
            trial_params, obj, custom_metric = _resolve_xgb_objective(
                {**trainable_fixed, **sampled}, y_tr
            )
            booster = xgb.train(
                params=trial_params,
                dtrain=dtrain,
                num_boost_round=n_estimators,
                evals=[(dval, "val")],
                obj=obj,
                custom_metric=custom_metric,
                maximize=False,
                early_stopping_rounds=early_stop,
                verbose_eval=False,
            )
            return float(booster.best_score)  # best val Berhu (or MAE)

        return run_search(objective, params["tuning"], LOG)

    def _predict_prepared(self, prep: PreparedInputs) -> np.ndarray:
        self._require_fitted()
        if self._booster is None:
            raise RuntimeError("Booster not fitted.")
        if not isinstance(prep.X, pd.DataFrame):
            raise TypeError("predict expects DataFrame; categoricals required.")
        if tuple(prep.feature_names) != self._feature_schema:
            raise ValueError(
                "Feature schema drift between fit and predict: "
                f"train={len(self._feature_schema)}, "
                f"predict={len(prep.feature_names)}."
            )

        dmat = xgb.DMatrix(prep.X, enable_categorical=True)
        return self._booster.predict(
            dmat,
            iteration_range=(0, self._booster.best_iteration + 1),
        )


def _split_train_kwargs(all_params: dict) -> tuple[int, int, dict]:
    """Pull the two xgb.train-signature kwargs out of the flat param dict so
    they don't leak into the booster params (which would warn). Returns
    (num_boost_round, early_stopping_rounds, booster_params)."""
    p = dict(all_params)
    n_estimators = int(p.pop("n_estimators", 5000))
    early_stop = int(p.pop("early_stopping_rounds", 50))
    return n_estimators, early_stop, p
