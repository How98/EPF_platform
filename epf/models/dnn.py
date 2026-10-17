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
                             resolve_device, split_continuous_vs_dummy)
from epf.models.heads import DistributionalHead, PointHead

LOG = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


@register("dnn")
class DNNForecaster(BaseForecaster):
    """Per-row feed-forward network; a seed ensemble combined by the head at predict.
    Also the training/scaling base of the per-day `dnn_multi` (y of shape (n_days, 24)).
    `distributional` swaps the point head for the probability layer (ddnn, ddnn_row)."""
    name = "dnn"
    distributional = False

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__(config)
        self._models: list[Any] = []            # one MLP per ensemble seed
        self._ensemble_seeds: list[int] = []
        self._x_scaler: InvariantScaler | None = None
        self._y_scaler: Any = None
        self._cont_idx: list[int] | None = None
        self._last_member_preds: dict[int, np.ndarray] = {}
        self._device: torch.device | None = None
        self._head = (DistributionalHead.from_params(self._params) if self.distributional
                      else PointHead())
        if self.distributional:   # the runner records a grid when these exist
            self._last_quantiles: dict[float, np.ndarray] = {}
            self._last_mean_pred: np.ndarray | None = None

    def prepare_inputs(
        self,
        feature_df: pd.DataFrame,
        config: ModelConfig,
    ) -> PreparedInputs:
        """One-hot the calendar columns; the per-row layout LEAR also consumes."""
        df_encoded = one_hot_calendar(feature_df, self._one_hot_cols())
        X = df_encoded.drop(columns=[config.target_col])
        return PreparedInputs(
            X=X.to_numpy(dtype=np.float64),
            y=df_encoded[config.target_col].to_numpy(dtype=np.float64),
            index=df_encoded.index,
            feature_names=list(X.columns),
        )

    def _make_data(self, prep: PreparedInputs, split: int) -> tuple[np.ndarray, ...]:
        """Scalers fitted on the train rows: InvariantScaler on the continuous
        columns (only the binaries pass through unscaled — unlike LEAR, the DNN
        scales hour_of_day / iso_week), the target scaler on y."""
        self._device = resolve_device(self._params.get("device", "auto"))
        self._log.info("%s device resolved: %s (cuda available: %s)",
                       self.name, self._device, torch.cuda.is_available())
        self._cont_idx, _ = split_continuous_vs_dummy(
            feature_names=prep.feature_names, one_hot_cols=self._one_hot_cols())
        X, y, c = prep.X, prep.y, self._cont_idx
        self._x_scaler = InvariantScaler().fit(X[:split][:, c])
        self._y_scaler = self._head.y_scaler().fit(y[:split].reshape(-1, 1))

        def scale(Xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            Xs = Xs.copy()
            Xs[:, c] = self._x_scaler.transform(Xs[:, c])
            return Xs, self._y_scaler.transform(ys.reshape(-1, 1)).reshape(ys.shape)

        return (*scale(X[:split], y[:split]), *scale(X[split:], y[split:]))

    def _train(self, data, params: dict[str, Any], seed: int) -> tuple[Any, float]:
        X_tr, y_tr, X_val, y_val = data
        n_outputs = self._head.n_outputs(1 if y_tr.ndim == 1 else y_tr.shape[1])
        return train_one(
            X_tr=X_tr, y_tr=y_tr, X_val=X_val, y_val=y_val,
            n_features=X_tr.shape[1], hyperparams=params,
            training=self._params.get("training", {}), device=self._device,
            seed=int(seed), deterministic=bool(self._params.get("deterministic", True)),
            n_outputs=n_outputs, squeeze_output=y_tr.ndim == 1 and n_outputs == 1,
            loss_fn=self._head.loss_fn(),
        )

    def _fit_final(self, data, params: dict[str, Any]) -> None:
        self._ensemble_seeds = list(self._params.get("ensemble", {}).get("seeds", [42]))
        self._models = [self._train(data, params, seed)[0] for seed in self._ensemble_seeds]

    def _forward(self, prep: PreparedInputs) -> list[torch.Tensor]:
        """Each ensemble member's raw output on the scaled inputs."""
        X = prep.X.copy()
        if len(X):
            X[:, self._cont_idx] = self._x_scaler.transform(prep.X[:, self._cont_idx])
        X_t = torch.tensor(X, dtype=torch.float32, device=self._device)
        out = []
        for model in self._models:
            model.to(self._device).eval()
            with torch.no_grad():
                out.append(model(X_t))
        return out

    def _decode(self, prep: PreparedInputs, back) -> np.ndarray:
        """The head's forecasts from the members' outputs; `back` inverse-scales the
        layout and aligns it with the predicted rows."""
        d = self._head.decode(self._forward(prep), self._ensemble_seeds, back)
        self._last_member_preds = d.members
        if d.quantiles is not None:
            self._last_quantiles, self._last_mean_pred = d.quantiles, d.mean
        return d.y_pred

    def _predict(self, prep: PreparedInputs, index: pd.DatetimeIndex) -> np.ndarray:
        return self._decode(prep, lambda a: self._y_scaler.inverse_transform(
            a.reshape(-1, 1)).ravel())
