"""LightGBM forecaster for day-ahead electricity prices.

Single global model with native categorical handling. Hyperparameters come from
the best-params store per (region, season); Optuna searches only when a season
has no stored entry, so each season is tuned at most once.
"""

from __future__ import annotations
import logging
from typing import Any
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from epf.models.base import (BaseForecaster, ModelConfig, PreparedInputs,
                             berhu_error, berhu_grad_hess, register,
                             run_search, suggest_param)

LOG = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _lgb_berhu_objective(preds, dataset):
    return berhu_grad_hess(preds, dataset.get_label())


def _lgb_berhu_eval(preds, dataset):
    return "berhu", berhu_error(preds, dataset.get_label()), False  # lower is better


def _lgb_init_scores(feval, y_tr, y_val, offset):
    """init_score arrays anchoring a custom objective at `offset` (mean y), or
    (None, None) for a built-in objective that self-centers. LightGBM's predict()
    does NOT add init_score back, so the caller re-adds `offset` at predict time."""
    if feval is None:
        return None, None
    return np.full(len(y_tr), offset), np.full(len(y_val), offset)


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

def _cast_categorical(
    df: pd.DataFrame,
    categorical_cols: tuple[str, ...],
) -> pd.DataFrame:
    """
    Cast specified columns to pandas Categorical dtype with explicit
    domain categories so train/test slices share an identical schema.
    """
    domains: dict[str, list[int]] = {
        "hour_of_day": list(range(24)),
        "day_of_week": list(range(7)),
        "month": list(range(1, 13)),
        "iso_week": list(range(1, 54)),
        "is_dst": [0, 1],
        "is_holiday": [0, 1],
    }

    out = df.copy()
    for col in categorical_cols:
        if col not in out.columns:
            continue
        if col in domains:
            out[col] = pd.Categorical(
                out[col].astype(int),
                categories=domains[col],
                ordered=False,
            )
        else:
            out[col] = out[col].astype("category")
    return out


def _chronological_split(
    X: pd.DataFrame,
    y: pd.Series,
    val_cfg: dict,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Take the tail of the training window as validation. Returns
    (X_train, y_train, X_val, y_val).
    """
    method = val_cfg.get("method", "tail_fraction")
    n = len(X)

    if method == "tail_fraction":
        n_val = max(int(n * float(val_cfg["fraction"])), 168)  # at least 1 week
    elif method == "tail_rows":
        n_val = int(val_cfg["rows"])
    else:
        raise ValueError(f"Unknown validation method: {method!r}")

    if n_val >= n:
        raise ValueError(
            f"Validation size ({n_val}) >= training size ({n}); "
            "training window too short."
        )

    split_idx = n - n_val
    return (
        X.iloc[:split_idx],
        y.iloc[:split_idx],
        X.iloc[split_idx:],
        y.iloc[split_idx:],
    )


@register("lightgbm")
class LightGBMForecaster(BaseForecaster):
    """
    LightGBM forecaster: one global model over the shared artifact."""

    name = "lightgbm"

    def __init__(self, config: ModelConfig | None = None) -> None:
        if config is None:
            config = ModelConfig(name=self.name)
        super().__init__(config)

        self._booster: lgb.Booster | None = None
        self._init_score: float = 0.0  # mean-y anchor for the Berhu custom objective
        self._categorical_cols: list[str] | None = None
        self._feature_schema: tuple[str, ...] | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LightGBMForecaster":
        """Per-block entry point: the runner calls fit() once per walk-forward block."""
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
        """
        Cast calendar columns to Categorical with fixed domains.
        Everything else passes through unchanged. The artifact is
        the single source of truth (same as LEAR).
        """
        target_col = config.target_col

        if target_col not in feature_df.columns:
            raise KeyError(f"target column {target_col!r} not in feature_df.")
        if "weather_source" in feature_df.columns:
            raise ValueError(
                "weather_source must be excluded via evaluation.yaml "
                "metadata_cols before reaching LightGBMForecaster.prepare_inputs."
            )

        params = config.params or {}
        feat_cfg = params.get("feature_handling", {})
        categorical_cols = tuple(feat_cfg.get("categorical_columns", ()))

        df_cast = _cast_categorical(feature_df, categorical_cols)

        y = df_cast[target_col].to_numpy(dtype=np.float64)
        X = df_cast.drop(columns=[target_col])

        # Cache the categorical column list for fit/predict use
        self._categorical_cols = [c for c in categorical_cols if c in X.columns]

        # Pass X as a DataFrame (not numpy array) — LightGBM needs the
        # category dtype info, which numpy can't carry.
        return PreparedInputs(
            X=X,                          # DataFrame, not ndarray
            y=y,
            index=df_cast.index,
            feature_names=list(X.columns),
            extras={
                "categorical_cols": self._categorical_cols,
            },
        )

    def _fit_prepared(
        self,
        prep: PreparedInputs,
        force_tune: bool,
        block_idx: int,
        season: str = "",
    ) -> "LightGBMForecaster":
        """
        Fit LightGBM on prepared inputs. If force_tune, run Optuna search
        first, update self._best_params and persist them to the store;
        otherwise reuse the locked params.
        """
        if not isinstance(prep.X, pd.DataFrame):
            raise TypeError(
                "LightGBM expects PreparedInputs.X to be a DataFrame "
                "(for categorical dtype). Got "
                f"{type(prep.X).__name__}."
            )

        params = self.config.params or {}
        tune_cfg = params.get("tuning", {})
        val_cfg = tune_cfg.get("validation", {"method": "tail_fraction", "fraction": 0.10})
        fixed = dict(params.get("fixed_params", {}))

        X_df = prep.X
        y_ser = pd.Series(prep.y, index=prep.index)
        cat_cols = prep.extras.get("categorical_cols", [])

        # Drop training rows where target is NaN (defensive)
        finite_mask = np.isfinite(y_ser.to_numpy())
        if not finite_mask.all():
            X_df = X_df.loc[finite_mask]
            y_ser = y_ser.loc[finite_mask]

        if len(y_ser) == 0:
            raise ValueError("LightGBM.fit received empty training set.")

        # Chronological train/val split (last 10% as val)
        X_tr, y_tr, X_val, y_val = _chronological_split(X_df, y_ser, val_cfg)

        if force_tune or self._best_params is None:
            LOG.info(
                "LightGBM tuning at block %d: season=%s, %d trials",
                block_idx, season,
                int(tune_cfg.get("n_trials", 50)),
            )
            self._save_tuned(
                self._run_optuna(X_tr, y_tr, X_val, y_val, cat_cols, params),
                block_idx, season,
            )
        else:
            LOG.debug(
                "LightGBM block_idx=%d (reusing locked params, train=%d, val=%d)",
                block_idx, len(X_tr), len(X_val),
            )

        # Final fit with locked hyperparameters + early stopping on val
        full_params = {**fixed, **self._best_params}
        # Pop n_estimators out - passed as num_boost_round to lgb.train
        n_estimators = full_params.pop("n_estimators", 5000)
        early_stop = full_params.pop("early_stopping_rounds", 50)

        full_params, feval, _ = _resolve_lgb_objective(full_params)
        # A custom objective boosts from 0; anchor it at mean(y) via init_score
        # so it starts at the price level (added back in _predict_prepared).
        self._init_score = float(y_tr.mean()) if feval is not None else 0.0
        init_tr, init_val = _lgb_init_scores(feval, y_tr, y_val, self._init_score)

        train_set = lgb.Dataset(
            X_tr, label=y_tr.to_numpy(),
            categorical_feature=cat_cols,
            init_score=init_tr,
            free_raw_data=False,
        )
        val_set = lgb.Dataset(
            X_val, label=y_val.to_numpy(),
            categorical_feature=cat_cols,
            reference=train_set,
            init_score=init_val,
            free_raw_data=False,
        )

        self._booster = lgb.train(
            params=full_params,
            train_set=train_set,
            num_boost_round=n_estimators,
            valid_sets=[val_set],
            valid_names=["val"],
            feval=feval,
            callbacks=[
                lgb.early_stopping(stopping_rounds=early_stop, verbose=False),
                lgb.log_evaluation(period=0),  # silent
            ],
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
        cat_cols: list[str],
        params: dict,
    ) -> dict[str, Any]:
        """Optuna search returning the best hyperparameter config."""
        search_space = params["search_space"]
        fixed = dict(params.get("fixed_params", {}))

        # Build datasets once (Optuna trials reuse them). Same init_score anchor
        # as the final fit so the tuned val score is on the real prediction scale.
        _berhu = fixed.get("objective") == "berhu"
        init_tr, init_val = _lgb_init_scores(
            _berhu or None, y_tr, y_val, float(y_tr.mean()) if _berhu else 0.0
        )
        train_set = lgb.Dataset(
            X_tr, label=y_tr.to_numpy(),
            categorical_feature=cat_cols,
            init_score=init_tr,
            free_raw_data=False,
        )
        val_set = lgb.Dataset(
            X_val, label=y_val.to_numpy(),
            categorical_feature=cat_cols,
            reference=train_set,
            init_score=init_val,
            free_raw_data=False,
        )

        n_estimators = fixed.get("n_estimators", 5000)
        early_stop = fixed.get("early_stopping_rounds", 50)
        # Strip these so they don't conflict with lgb.train signature
        trainable_fixed = {
            k: v for k, v in fixed.items()
            if k not in {"n_estimators", "early_stopping_rounds"}
        }

        def objective(trial) -> float:
            sampled = {
                name: suggest_param(trial, name, spec)
                for name, spec in search_space.items()
            }
            full_params, feval, metric_key = _resolve_lgb_objective(
                {**trainable_fixed, **sampled}
            )

            booster = lgb.train(
                params=full_params,
                train_set=train_set,
                num_boost_round=n_estimators,
                valid_sets=[val_set],
                valid_names=["val"],
                feval=feval,
                callbacks=[
                    lgb.early_stopping(stopping_rounds=early_stop, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )
            best_score = booster.best_score["val"][metric_key]  # Berhu (or MAE='l1')
            return float(best_score)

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

        # Re-add the init_score anchor (LightGBM's predict omits it); 0.0 unless Berhu.
        return self._booster.predict(
            prep.X,
            num_iteration=self._booster.best_iteration,
        ) + self._init_score
