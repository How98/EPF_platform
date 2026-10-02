"""Per-row single-output DNN forecaster (Catalão et al. 2007; Optuna-tuned).

Deliberately single-output (vs Lago et al. 2021 §4.5 multi-output, ~1-2% MAE
penalty) so all models share the per-row artifact contract for DM comparison.
Hyperparameters come from the best-params store per (region, season); Optuna
searches only for seasons with no stored entry and saves the result.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch

from epf.models._nets import train_one
from epf.models.base import (BaseForecaster, InvariantScaler, ModelConfig,
                             PreparedInputs, one_hot_calendar, register,
                             resolve_device, run_search,
                             split_continuous_vs_dummy, suggest_param)

LOG = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

@register("dnn")
class DNNForecaster(BaseForecaster):
    """
    Per-row single-output deep feedforward neural network forecaster.
    Optuna-tuned hyperparameters re-tuned at scheduled blocks.
    """
    name = "dnn"

    def __init__(self, config: ModelConfig | None = None) -> None:
        if config is None:
            config = ModelConfig(name=self.name)
        super().__init__(config)

        self._models: list[Any] = []            # one MLP per ensemble seed
        self._ensemble_seeds: list[int] = []
        self._x_scaler: InvariantScaler | None = None
        self._y_scaler: Any = None
        self._cont_idx: list[int] | None = None
        self._feature_schema: tuple[str, ...] | None = None
        self._last_member_preds: dict[int, np.ndarray] = {}
        self._device: torch.device | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DNNForecaster":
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

    def _loss_fn(self) -> Any:
        """Trainer loss. None -> resolved from `training.loss`."""
        return None

    def _new_y_scaler(self) -> Any:
        """Target scaler; ddnn_row needs a linear one (see DDNNForecaster)."""
        return InvariantScaler()

    def _head_outputs(self) -> int:
        """Output neurons: 1 point forecast (ddnn_row: the k distribution params)."""
        return 1

    def prepare_inputs(
        self,
        feature_df: pd.DataFrame,
        config: ModelConfig,
    ) -> PreparedInputs:
        """
        DNN-specific reshape: one-hot calendar columns, drop metadata.
        Returns the standard per-row layout — same as LEAR consumes.
        """
        target_col = config.target_col

        if target_col not in feature_df.columns:
            raise KeyError(f"target column {target_col!r} not in feature_df.")
        if "weather_source" in feature_df.columns:
            raise ValueError(
                "weather_source must be excluded via evaluation.yaml "
                "metadata_cols before reaching DNN.prepare_inputs."
            )

        params = config.params or {}
        feat_cfg = params.get("feature_handling", {})
        one_hot_cols = tuple(feat_cfg.get("one_hot_columns", ("day_of_week", "month")))

        df_encoded = one_hot_calendar(feature_df, one_hot_cols)

        y = df_encoded[target_col].to_numpy(dtype=np.float64)
        X = df_encoded.drop(columns=[target_col])

        return PreparedInputs(
            X=X.to_numpy(dtype=np.float64),
            y=y,
            index=df_encoded.index,
            feature_names=list(X.columns),
            extras={},
        )

    def _fit_prepared(
        self,
        prep: PreparedInputs,
        force_tune: bool,
        block_idx: int,
        season: str = "",
    ) -> "DNNForecaster":
        params = self.config.params or {}
        training = params.get("training", {})
        ensemble_cfg = params.get("ensemble", {"seeds": [42]})
        device_setting = params.get("device", "auto")
        deterministic = bool(params.get("deterministic", True))
        self._device = resolve_device(device_setting)
        LOG.info("DNN device resolved: %s (cuda available: %s)",
                 self._device, torch.cuda.is_available())

        # Resolve continuous vs dummy column indices once
        feat_cfg = params.get("feature_handling", {})
        # Only the binaries pass through unscaled here — unlike LEAR, the DNN
        # scales hour_of_day / iso_week along with the rest.
        self._cont_idx, _ = split_continuous_vs_dummy(
            feature_names=prep.feature_names,
            one_hot_cols=tuple(feat_cfg.get("one_hot_columns", ("day_of_week", "month"))),
        )

        # Drop training rows where target is NaN 
        X_full = prep.X
        y_full = prep.y
        finite_mask = np.isfinite(y_full)
        if not finite_mask.all():
            X_full = X_full[finite_mask]
            y_full = y_full[finite_mask]
        if len(y_full) == 0:
            raise ValueError("DNN.fit received empty training set.")

        # Chronological 90/10 split on rows (per-row, not per-day)
        val_cfg = params.get("tuning", {}).get(
            "validation", {"method": "tail_fraction", "fraction": 0.10}
        )
        n = len(y_full)
        n_val = max(int(n * float(val_cfg["fraction"])), 168)  # >= 1 week of hours
        if n_val >= n:
            raise ValueError(f"Val size {n_val} >= train size {n}")
        split = n - n_val

        X_tr_raw, X_val_raw = X_full[:split], X_full[split:]
        y_tr,     y_val     = y_full[:split], y_full[split:]

        LOG.debug(
            "DNN block_idx=%d: %d total rows (n_features=%d)",
            block_idx, n, X_full.shape[1],
        )

        # Per-fold Invariant scaler on continuous columns only
        self._x_scaler = InvariantScaler().fit(X_tr_raw[:, self._cont_idx])
        X_tr = X_tr_raw.copy()
        X_val = X_val_raw.copy()
        X_tr[:, self._cont_idx]  = self._x_scaler.transform(X_tr_raw[:, self._cont_idx])
        X_val[:, self._cont_idx] = self._x_scaler.transform(X_val_raw[:, self._cont_idx])

        # Target scaler — same Invariant transform; train in
        # transformed space, inverse-transform predictions at output
        self._y_scaler = self._new_y_scaler().fit(y_tr.reshape(-1, 1))
        y_tr  = self._y_scaler.transform(y_tr.reshape(-1, 1)).ravel()
        y_val = self._y_scaler.transform(y_val.reshape(-1, 1)).ravel()

        n_features = X_tr.shape[1]

        # Tune (or reuse locked params)
        if force_tune:
            LOG.info(
                "DNN tuning at block %d: season=%s, %d trials",
                block_idx, season,
                int(params.get("tuning", {}).get("n_trials", 50)),
            )
            self._save_tuned(
                self._run_optuna(X_tr, y_tr, X_val, y_val, n_features, params),
                block_idx, season,
            )
        else:
            LOG.debug(
                "DNN block_idx=%d (reusing locked params, train_rows=%d, val_rows=%d)",
                block_idx, len(X_tr), len(X_val),
            )

        # Ensemble training: one model per seed
        seeds = list(ensemble_cfg.get("seeds", [42]))
        self._models = []
        self._ensemble_seeds = seeds
        for seed in seeds:
            model, val_loss = train_one(
                X_tr=X_tr, y_tr=y_tr, X_val=X_val, y_val=y_val,
                n_features=n_features, hyperparams=self._best_params,
                training=training, device=self._device,
                seed=int(seed), deterministic=deterministic,
                **self._head_kwargs(),
            )
            LOG.debug("  seed=%d trained, best val loss=%.4f", seed, val_loss)
            self._models.append(model)

        self._feature_schema = tuple(prep.feature_names)
        self._fitted = True
        return self

    def _head_kwargs(self) -> dict[str, Any]:
        n = self._head_outputs()
        return {"n_outputs": n, "squeeze_output": n == 1, "loss_fn": self._loss_fn()}

    def _run_optuna(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        n_features: int,
        params: dict,
    ) -> dict[str, Any]:
        search_space = params["search_space"]
        training = params.get("training", {})
        deterministic = bool(params.get("deterministic", True))

        def objective(trial) -> float:
            sampled = {
                name: suggest_param(trial, name, spec)
                for name, spec in search_space.items()
            }
            _, val_loss = train_one(
                X_tr=X_tr, y_tr=y_tr, X_val=X_val, y_val=y_val,
                n_features=n_features, hyperparams=sampled,
                training=training, device=self._device,
                seed=42 + trial.number, deterministic=deterministic,
                **self._head_kwargs(),
            )
            return val_loss

        return run_search(objective, params["tuning"], LOG)

    def _predict_prepared(self, prep: PreparedInputs) -> np.ndarray:
        """
        Per-row prediction: for each row, run all ensemble models,
        average the predictions. Returns a 1D array aligned with the
        input row order 
        """
        self._require_fitted()
        if not self._models:
            raise RuntimeError("No models in ensemble; refit required.")
        if tuple(prep.feature_names) != self._feature_schema:
            raise ValueError(
                "Feature schema drift between fit and predict: "
                f"train={len(self._feature_schema)}, "
                f"predict={len(prep.feature_names)}."
            )

        # Apply per-fold scaler to continuous columns
        X_scaled = prep.X.copy()
        X_scaled[:, self._cont_idx] = self._x_scaler.transform(prep.X[:, self._cont_idx])

        X_t = torch.tensor(X_scaled, dtype=torch.float32, device=self._device)

        # Per-seed predictions (single forward pass per model)
        ensemble_pred = torch.zeros(
            X_scaled.shape[0], dtype=torch.float32, device=self._device
        )
        self._last_member_preds = {}
        for seed, model in zip(self._ensemble_seeds, self._models):
            model.to(self._device).eval()
            with torch.no_grad():
                seed_pred = model(X_t)
            ensemble_pred += seed_pred
            member_scaled = seed_pred.cpu().numpy().astype(np.float64)
            self._last_member_preds[seed] = self._y_scaler.inverse_transform(
                member_scaled.reshape(-1, 1)
            ).ravel()
        ensemble_pred /= len(self._models)

        y_scaled = ensemble_pred.cpu().numpy().astype(np.float64)
        return self._y_scaler.inverse_transform(
            y_scaled.reshape(-1, 1)
        ).ravel()
