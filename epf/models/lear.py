"""LEAR forecaster: 24 per-hour regularized regressions with arcsinh-median
("Invariant") variance stabilisation (Uniejewski et al. 2018).

Penalty is controlled by `alpha_selection.l1_ratio`:
- 1.0  -> pure LASSO, two-stage alpha selection (LassoLarsIC -> Lasso
  refit), matching epftoolbox's _lear.py.
- <1.0 -> elastic net (Uniejewski et al. 2016: alpha=0.75 beats pure
  LASSO/Ridge on correlated feature groups), alpha selected per hour via
  ElasticNetCV on chronological (unshuffled) folds.
ConvergenceWarning is silenced in fit(), as in the reference implementation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV, Lasso, LassoLarsIC
from sklearn.utils._testing import ignore_warnings

from epf.models.base import (BaseForecaster, InvariantScaler, ModelConfig,
                             PreparedInputs, one_hot_calendar, register,
                             split_continuous_vs_dummy)

LOG = logging.getLogger(__name__)

def _drop_constant_columns(X: np.ndarray, atol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """
    Identify columns with zero (or near-zero) variance and return both
    the trimmed matrix and the boolean keep-mask.
    """
    col_std = X.std(axis=0)
    keep = col_std > atol
    return X[:, keep], keep

@register("lear")
class LEARForecaster(BaseForecaster):
    """LEAR: 24 per-hour LASSO or elastic-net models (alpha_selection.l1_ratio)
    with Invariant scaling."""
    name = "lear"

    def __init__(self, config: ModelConfig | None = None) -> None:
        if config is None:
            config = ModelConfig(name=self.name)
        super().__init__(config)

        # Per-hour state, populated in fit():
        self._models: dict[int, Lasso | ElasticNetCV] = {}
        self._x_scalers: dict[int, InvariantScaler] = {}
        self._y_scalers: dict[int, InvariantScaler] = {}

        # Resolved at prepare_inputs time, kept for predict() routing:
        self._feature_names: list[str] | None = None
        self._cont_idx: list[int] | None = None
        # Hash of the training feature schema; fit() vs predict() schema
        # mismatch is caught early.
        self._feature_schema: tuple[str, ...] | None = None
        self._keep_masks: dict[int, np.ndarray] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LEARForecaster":
        return self._fit_prepared(
            self.prepare_inputs(self._with_target(X, y), self.config))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._predict_prepared(
            self.prepare_inputs(self._with_target(X), self.config))

    def prepare_inputs(
        self,
        feature_df: pd.DataFrame,
        config: ModelConfig,
    ) -> PreparedInputs:
        """
        Reshape the shared artifact into LEAR's expected form:
        """
        target_col = config.target_col

        if target_col not in feature_df.columns:
            raise KeyError(
                f"target column {target_col!r} not in feature_df. "
                f"Got: {list(feature_df.columns)[:5]}..."
            )

        # The runner is responsible for stripping metadata.
        if "weather_source" in feature_df.columns:
            raise ValueError(
                "weather_source must be excluded via evaluation.yaml "
                "metadata_cols before reaching LEAR.prepare_inputs."
            )

        # Per-hour split needs the integer hour column; keep a copy
        if "hour_of_day" not in feature_df.columns:
            raise KeyError("LEAR requires the integer 'hour_of_day' column.")
        hour_series = feature_df["hour_of_day"].astype(np.int8)

        # Apply the LEAR-specific encoding
        params = config.params or {}
        feat_cfg = params.get("feature_handling", {})
        one_hot_cols = tuple(feat_cfg.get("one_hot_columns", ("day_of_week", "month")))

        df_encoded = one_hot_calendar(feature_df, one_hot_cols)

        # Split target / features
        y = df_encoded[target_col].to_numpy(dtype=np.float64)
        X = df_encoded.drop(columns=[target_col])

        feature_names = list(X.columns)
        X_arr = X.to_numpy(dtype=np.float64)

        return PreparedInputs(
            X=X_arr,
            y=y,
            index=df_encoded.index,        # reusable as a 1D index
            feature_names=feature_names,
            extras={"hour": hour_series.to_numpy()},
        )

    @ignore_warnings(category=ConvergenceWarning)
    def _fit_prepared(self, prep: PreparedInputs) -> "LEARForecaster":
        """Per hour h: slice rows, fit Invariant scalers on X/y, then either the
        pure-LASSO two-stage path (LassoLarsIC -> Lasso refit) or ElasticNetCV,
        depending on alpha_selection.l1_ratio. Cache the fit under h."""
        if prep.feature_names is None:
            raise RuntimeError("PreparedInputs.feature_names required for LEAR")

        params = self.config.params or {}
        alpha_cfg = params.get("alpha_selection", {})
        criterion = alpha_cfg.get("criterion", "aic")
        max_iter = int(alpha_cfg.get("max_iter", 2500))
        # l1_ratio 1.0 = pure LASSO (LARS-IC path); <1.0 = elastic net
        # with per-hour ElasticNetCV alpha selection. Scalar or list
        # (a list makes CV also pick the ratio).
        l1_ratio = alpha_cfg.get("l1_ratio", 1.0)
        cv_folds = int(alpha_cfg.get("cv", 5))
        lasso_path = (not isinstance(l1_ratio, (list, tuple))
                      and float(l1_ratio) == 1.0)
        feat_cfg = params.get("feature_handling", {})

        # Resolve continuous vs dummy column indices once per fit
        # LEAR passes its full passthrough_calendar: hour_of_day and iso_week are
        # low-cardinality integers it treats as dummies, not scaled continuous columns.
        cont_idx, _ = split_continuous_vs_dummy(
            feature_names=prep.feature_names,
            one_hot_cols=tuple(feat_cfg.get("one_hot_columns", ("day_of_week", "month"))),
            passthrough=tuple(
                feat_cfg.get("passthrough_calendar",
                             ("hour_of_day", "iso_week", "is_dst", "is_holiday"))
            ),
        )

        X = prep.X
        y = prep.y
        hours = prep.extras["hour"]

        # Drop training rows where target is NaN (predict-time placeholder
        # rows leak in if fit() is misused; defensive)
        finite_y = np.isfinite(y)
        if not finite_y.all():
            X = X[finite_y]
            y = y[finite_y]
            hours = hours[finite_y]

        if len(y) == 0:
            raise ValueError("LEAR.fit received empty training set after NaN-target drop.")
        
        n_features = X.shape[1]
        # LARS-IC only: AIC noise-variance estimation needs n_h > p per hour.
        # The elastic-net CV path regularizes p > n by design — no volume gate.
        if lasso_path:
            min_rows_per_hour = n_features + 10  # +10 safety margin for AIC
            min_total_rows = min_rows_per_hour * 24
            if len(y) < min_total_rows:
                raise ValueError(
                    f"LEAR.fit: training window too short for the pure-LASSO "
                    f"(LARS-IC) path. Got {len(y)} rows total ({len(y) // 24} "
                    f"per hour); need >= {min_total_rows} ({min_rows_per_hour} "
                    f"per hour) for AIC noise-variance estimation with "
                    f"{n_features} features. Increase evaluation.yaml's "
                    f"min_train_hours / train_window_hours, or set "
                    f"alpha_selection.l1_ratio < 1.0 (elastic net handles p > n)."
                )

        # Reset state — every block refits from cold.
        self._models.clear()
        self._x_scalers.clear()
        self._y_scalers.clear()

        for h in range(24):
            mask = hours == h
            n_h = mask.sum()
            if lasso_path and n_h <= n_features:
                raise ValueError(
                    f"LEAR.fit: hour={h} has only {n_h} rows but the "
                    f"design matrix has {n_features} features — the LARS-IC "
                    f"path needs n > p per hour. Use a longer window or "
                    f"alpha_selection.l1_ratio < 1.0."
                )

            X_h = X[mask]
            y_h = y[mask]

            # Per-hour scaler on continuous columns only
            x_scaler = InvariantScaler().fit(X_h[:, cont_idx])
            X_h_scaled = X_h.copy()
            X_h_scaled[:, cont_idx] = x_scaler.transform(X_h[:, cont_idx])

            # Drop columns that are constant within this hour's slice
            X_h_pruned, keep_mask = _drop_constant_columns(X_h_scaled)

            # Per-hour y scaler
            y_scaler = InvariantScaler().fit(y_h.reshape(-1, 1))
            y_h_scaled = y_scaler.transform(y_h.reshape(-1, 1)).ravel()

            if lasso_path:
                # Stage 1: alpha selection on the LARS path (effective p < n_h)
                ic = LassoLarsIC(criterion=criterion, max_iter=max_iter)
                ic.fit(X_h_pruned, y_h_scaled)
                alpha_star = float(ic.alpha_)

                # Stage 2: refit with coordinate-descent Lasso, same pruned space
                model = Lasso(alpha=alpha_star, max_iter=max_iter)
                model.fit(X_h_pruned, y_h_scaled)
            else:
                # Elastic net: CV alpha path (KFold without shuffling ->
                # chronological folds on the per-hour slice), refit on the
                # full slice at the selected alpha happens inside CV.
                model = ElasticNetCV(
                    l1_ratio=l1_ratio, cv=cv_folds, max_iter=max_iter,
                )
                model.fit(X_h_pruned, y_h_scaled)

            self._models[h] = model
            self._x_scalers[h] = x_scaler
            self._y_scalers[h] = y_scaler
            # cache per-hour keep mask for predict
            self._keep_masks[h] = keep_mask

        # Cache resolved schema for predict-time validation
        self._feature_names = list(prep.feature_names)
        self._cont_idx = cont_idx
        self._feature_schema = tuple(prep.feature_names)
        self._fitted = True
        return self

    def _predict_prepared(self, prep: PreparedInputs) -> np.ndarray:
        """
        Vectorized per-hour prediction. For each hour h with a fitted
        model, predict on the slice of rows where hour == h, inverse-
        transform, and scatter back into a y_pred array aligned with
        the input index order.
        """
        self._require_fitted()

        if prep.feature_names is None:
            raise RuntimeError("PreparedInputs.feature_names required for LEAR")
        if tuple(prep.feature_names) != self._feature_schema:
            raise ValueError(
                "Feature schema drift between fit and predict. "
                f"Train: {len(self._feature_schema)} cols, "
                f"Predict: {len(prep.feature_names)} cols. "
                "Check that prepare_inputs is deterministic across folds."
            )
        if self._cont_idx is None:
            raise RuntimeError("Internal state lost; refit required.")

        X = prep.X
        hours = prep.extras["hour"]
        y_pred = np.full(X.shape[0], np.nan, dtype=np.float64)

        for h, model in self._models.items():
            mask = hours == h
            if not mask.any():
                continue

            X_h = X[mask]
            X_h_scaled = X_h.copy()
            X_h_scaled[:, self._cont_idx] = self._x_scalers[h].transform(
                X_h[:, self._cont_idx]
            )
            X_h_pruned = X_h_scaled[:, self._keep_masks[h]]

            y_h_scaled = model.predict(X_h_pruned)
            y_h = self._y_scalers[h].inverse_transform(
                y_h_scaled.reshape(-1, 1)
            ).ravel()
            y_pred[mask] = y_h

        # Sanity: any rows whose hour had no model? Should be impossible
        if np.isnan(y_pred).any():
            n_missing = int(np.isnan(y_pred).sum())
            LOG.warning(
                "LEAR.predict: %d/%d rows have no model match (likely "
                "unseen hours).", n_missing, len(y_pred),
            )

        return y_pred
