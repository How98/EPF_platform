"""
models/lear.py

LEAR (LASSO-Estimated Auto-Regressive) forecaster for DK1 day-ahead
electricity prices.

Architecture (Lago et al. 2021 §4.2; canonical reference: epftoolbox):
    - 24 independent per-hour LASSO regressions.
    - Variance stabilization via arcsinh-median ("Invariant") transform
      on both X (continuous features only) and y (target), per
      Uniejewski, Weron & Ziel (2018) §III.
    - Two-stage alpha selection: LassoLarsIC(criterion='aic') picks
      alpha along the LARS path; Lasso(alpha=alpha*, max_iter=2500)
      refits with coordinate descent. This matches the reference
      implementation in
      github.com/jeslago/epftoolbox/blob/master/epftoolbox/models/_lear.py
      lines 67-73.
    - Cold-restart recalibration: recalibrate() calls fit() on the new
      training window. Weekly cadence (controlled by evaluation.yaml's
      recalibration_step_hours=168).

Optimization notes
------------------
- Per-hour scalers and models are stored in dicts keyed on hour-of-day.
- predict() routes rows to their hour's model in a single vectorized
  pass (no Python-level loop over rows; see _predict_per_hour).
- The Invariant scaler uses numpy.arcsinh / numpy.sinh (vectorized);
  median and MAD are computed per-hour at fit time.
- ConvergenceWarning from sklearn is silenced inside fit() — LEAR
  runs against ill-conditioned design matrices when the LARS path
  selects very small alphas; the resulting coefficients are still
  valid (Lago reference does the same via @ignore_warnings).
"""

from __future__ import annotations

# region: imports
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoLarsIC
from sklearn.utils._testing import ignore_warnings

from models.base import BaseForecaster, ModelConfig, PreparedInputs, register

LOG = logging.getLogger(__name__)
# endregion

# region: invariant scaler (arcsinh-median)
@dataclass
class _InvariantScaler:
    """
    arcsinh-median variance stabilizer (Uniejewski, Weron & Ziel 2018).

        z = arcsinh((x - median) / MAD)
        x = sinh(z) * MAD + median

    Robust to spikes (median/MAD vs mean/std) and reduces heavy-tail
    influence (arcsinh ~ identity near zero, ~ log far from zero).
    Fit once per (hour, channel-group); inverse_transform via sinh.

    `mad_floor` guards against zero-MAD pathologies on near-constant
    columns (e.g. a binary feature that happens to be all-zero in some
    training fold).
    """

    median_: np.ndarray | None = None
    mad_: np.ndarray | None = None
    mad_floor: float = 1e-8

    def fit(self, X: np.ndarray) -> "_InvariantScaler":
        # axis=0 -> per-column statistics
        self.median_ = np.nanmedian(X, axis=0)
        # MAD per scipy/statsmodels convention: median(|x - median|) * 1.4826
        #equals std for normal data
        deviations = np.abs(X - self.median_)
        self.mad_ = np.nanmedian(deviations, axis=0) * 1.4826
        # Floor protects against /0 on constant columns
        self.mad_ = np.where(self.mad_ < self.mad_floor, 1.0, self.mad_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.median_ is None or self.mad_ is None:
            raise RuntimeError("_InvariantScaler.transform before fit")
        return np.arcsinh((X - self.median_) / self.mad_)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        if self.median_ is None or self.mad_ is None:
            raise RuntimeError("_InvariantScaler.inverse_transform before fit")
        return np.sinh(Z) * self.mad_ + self.median_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
# endregion

# region: feature reshape helpers
_CALENDAR_CATEGORIES: dict[str, list[int]] = {
    "dow":   list(range(7)),    # 0=Mon..6=Sun
    "month": list(range(1, 13)),
}

def _one_hot_calendar(
    df: pd.DataFrame,
    one_hot_cols: tuple[str, ...],
) -> pd.DataFrame:
    """
    Replace integer calendar columns with one-hot columns. Returns a
    new DataFrame with one_hot_cols removed and `<col>_<value>` columns
    added (drop_first=False to retain Lago's full-dummy convention).

    Categories are *fixed* by domain (dow: 0..6, month: 1..12) so the
    dummy schema is identical across train/test slices. Without this,
    pd.get_dummies emits different columns for slices that don't
    contain every category, breaking predict() schema drift checks.
    """
    present = [c for c in one_hot_cols if c in df.columns]
    if not present:
        return df

    # Coerce to Categorical with full domain BEFORE get_dummies
    df = df.copy()
    for col in present:
        if col in _CALENDAR_CATEGORIES:
            df[col] = pd.Categorical(
                df[col], categories=_CALENDAR_CATEGORIES[col], ordered=False
            )
        # If a column is in one_hot_cols but not in _CALENDAR_CATEGORIES,
        # we fall through and use whatever values appear (caller's risk).

    return pd.get_dummies(
        df,
        columns=present,
        prefix=present,
        prefix_sep="_",
        drop_first=False,
        dtype=np.int8,
    )


def _split_continuous_vs_dummy(
    feature_names: list[str],
    one_hot_cols: tuple[str, ...],
    passthrough_calendar: tuple[str, ...],
) -> tuple[list[int], list[int]]:
    """
    Return (continuous_idx, dummy_idx) — column indices into the
    feature matrix. Continuous columns get scaled; dummy columns
    pass through untransformed.
    """
    one_hot_prefixes = tuple(f"{c}_" for c in one_hot_cols)
    passthrough_set = set(passthrough_calendar)

    dummy_idx = []
    cont_idx = []
    for i, name in enumerate(feature_names):
        is_dummy = (
            name.startswith(one_hot_prefixes)
            or name in passthrough_set
        )
        (dummy_idx if is_dummy else cont_idx).append(i)
    return cont_idx, dummy_idx

def _drop_constant_columns(X: np.ndarray, atol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """
    Identify columns with zero (or near-zero) variance and return both
    the trimmed matrix and the boolean keep-mask.
    """
    col_std = X.std(axis=0)
    keep = col_std > atol
    return X[:, keep], keep
# endregion

# region: LEARForecaster
@register("lear")
class LEARForecaster(BaseForecaster):
    """
    LASSO-Estimated AR forecaster — 24 per-hour models with arcsinh-median
    variance stabilization and AIC-selected alpha (LARS path) refit via
    coordinate-descent Lasso.

    Lifecycle (called by evaluation/runner.py):
        prepare_inputs(feature_df, config) -> PreparedInputs
        fit(X, y, config)                  -> self          (24 models trained)
        predict(X)                         -> np.ndarray    (1D, len == n_rows)
        recalibrate(new_data, config)      -> self          (cold restart)
    """
    name = "lear"

    def __init__(self, config: ModelConfig | None = None) -> None:
        # Default config tolerated for MODEL_REGISTRY's zero-arg factory;
        # real config is passed at fit time by the runner.
        if config is None:
            config = ModelConfig(name=self.name)
        super().__init__(config)

        # Per-hour state, populated in fit():
        self._models: dict[int, Lasso] = {}
        self._x_scalers: dict[int, _InvariantScaler] = {}
        self._y_scalers: dict[int, _InvariantScaler] = {}

        # Resolved at prepare_inputs time, kept for predict() routing:
        self._feature_names: list[str] | None = None
        self._cont_idx: list[int] | None = None
        self._dummy_idx: list[int] | None = None
        # Hash of the training feature schema; fit() vs predict() schema
        # mismatch is caught early.
        self._feature_schema: tuple[str, ...] | None = None
        self._keep_masks: dict[int, np.ndarray] = {}

    # region: ModelProtocol surface (used by runner)
    def fit(  # type: ignore[override]
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> "LEARForecaster":
        """
        ModelProtocol-compliant entry point used by the runner. Reshapes
        via prepare_inputs() internally so the runner can pass the raw
        DataFrame slice without knowing about LEAR's encoding.
        """
        prepared = self.prepare_inputs(
            feature_df=pd.concat([y.rename(self.config.target_col), X], axis=1),
            config=self.config,
        )
        return self._fit_prepared(prepared)

    def predict(  # type: ignore[override]
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
        """
        ModelProtocol-compliant entry point used by the runner. The
        target column is not present at predict time; we synthesize a
        NaN target so prepare_inputs can run unchanged.
        """
        target_placeholder = pd.Series(
            np.nan, index=X.index, name=self.config.target_col
        )
        prepared = self.prepare_inputs(
            feature_df=pd.concat([target_placeholder, X], axis=1),
            config=self.config,
        )
        return self._predict_prepared(prepared)
    # endregion

    # region: BaseForecaster contract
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
        if "hour" not in feature_df.columns:
            raise KeyError("LEAR requires the integer 'hour' column.")
        hour_series = feature_df["hour"].astype(np.int8)

        # Apply the LEAR-specific encoding
        params = config.params or {}
        feat_cfg = params.get("feature_handling", {})
        one_hot_cols = tuple(feat_cfg.get("one_hot_columns", ("dow", "month")))

        df_encoded = _one_hot_calendar(feature_df, one_hot_cols)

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

    def recalibrate(
        self,
        new_data: pd.DataFrame,
        config: ModelConfig,
    ) -> "LEARForecaster":
        """
        Cold restart: refit on the new training window. Per the Phase 4
        handover, LEAR uses fit-from-scratch on each weekly recalibration
        block (cheap: 24 LARS path fits + 24 Lasso refits on ~50k rows).
        """
        prepared = self.prepare_inputs(new_data, config)
        return self._fit_prepared(prepared)
    # endregion

    # region: internals — fit / predict on PreparedInputs
    @ignore_warnings(category=ConvergenceWarning)
    def _fit_prepared(self, prep: PreparedInputs) -> "LEARForecaster":
        """
        Fit 24 per-hour LASSO models. Workflow per hour h:
            1. Slice rows where hour == h
            2. Fit Invariant scaler on continuous-X columns and on y
            3. LassoLarsIC(criterion='aic') -> alpha*
            4. Lasso(alpha=alpha*) refit
            5. Cache (model, x_scaler, y_scaler) under key h
        """
        if prep.feature_names is None:
            raise RuntimeError("PreparedInputs.feature_names required for LEAR")

        params = self.config.params or {}
        alpha_cfg = params.get("alpha_selection", {})
        criterion = alpha_cfg.get("criterion", "aic")
        max_iter = int(alpha_cfg.get("max_iter", 2500))
        feat_cfg = params.get("feature_handling", {})

        # Resolve continuous vs dummy column indices once per fit
        cont_idx, dummy_idx = _split_continuous_vs_dummy(
            feature_names=prep.feature_names,
            one_hot_cols=tuple(feat_cfg.get("one_hot_columns", ("dow", "month"))),
            passthrough_calendar=tuple(
                feat_cfg.get("passthrough_calendar",
                             ("hour", "iso_week", "is_dst", "is_holiday"))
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
        min_rows_per_hour = n_features + 10  # +10 safety margin for AIC
        min_total_rows = min_rows_per_hour * 24
        if len(y) < min_total_rows:
            raise ValueError(
                f"LEAR.fit: training window too short. "
                f"Got {len(y)} rows total ({len(y) // 24} per hour); "
                f"need >= {min_total_rows} ({min_rows_per_hour} per hour) "
                f"for AIC noise-variance estimation with {n_features} features. "
                f"Increase evaluation.yaml's min_train_hours / train_window_hours."
            )

        # Reset state (cold restart per recalibrate())
        self._models.clear()
        self._x_scalers.clear()
        self._y_scalers.clear()

        for h in range(24):
            mask = hours == h
            n_h = mask.sum()
            if n_h <= n_features:
                raise ValueError(
                    f"LEAR.fit: hour={h} has only {n_h} rows but the "
                    f"design matrix has {n_features} features. "
                    f"(rule of thumb: >= {n_features * 24} total rows = "
                    f"{n_features * 24 // 24} days minimum)."
                )

            X_h = X[mask]
            y_h = y[mask]

            # Per-hour scaler on continuous columns only
            x_scaler = _InvariantScaler().fit(X_h[:, cont_idx])
            X_h_scaled = X_h.copy()
            X_h_scaled[:, cont_idx] = x_scaler.transform(X_h[:, cont_idx])

            # Drop columns that are constant within this hour's slice
            X_h_pruned, keep_mask = _drop_constant_columns(X_h_scaled)

            # Per-hour y scaler
            y_scaler = _InvariantScaler().fit(y_h.reshape(-1, 1))
            y_h_scaled = y_scaler.transform(y_h.reshape(-1, 1)).ravel()

            # Stage 1: alpha selection on the LARS path (with effective p < n_h)
            ic = LassoLarsIC(criterion=criterion, max_iter=max_iter)
            ic.fit(X_h_pruned, y_h_scaled)
            alpha_star = float(ic.alpha_)

            # Stage 2: refit with coordinate-descent Lasso on same pruned space
            model = Lasso(alpha=alpha_star, max_iter=max_iter)
            model.fit(X_h_pruned, y_h_scaled)

            self._models[h] = model
            self._x_scalers[h] = x_scaler
            self._y_scalers[h] = y_scaler
            # cache per-hour keep mask for predict
            self._keep_masks[h] = keep_mask

        # Cache resolved schema for predict-time validation
        self._feature_names = list(prep.feature_names)
        self._cont_idx = cont_idx
        self._dummy_idx = dummy_idx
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
    # endregion
# endregion