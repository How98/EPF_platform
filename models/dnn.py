"""
models/dnn.py

Deep Feedforward Neural Network forecaster for DK1 day-ahead electricity
prices.

Architecture (Lago et al. 2021 §4.5; reference implementation
github.com/jeslago/epftoolbox/blob/master/epftoolbox/models/_dnn.py):
    - 2-3 hidden layers of [50..1000] neurons (Optuna-tuned)
    - Optional batch normalization between layers
    - Configurable activation: relu / elu / selu / tanh
    - Configurable dropout in [0.0..0.5]
    - Single-shot multi-output: predicts 24-hour vector for day d+1
    - StandardScaler on continuous features (per fold)
    - L1 (MAE) loss + Adam optimizer + early stopping
    - Optuna 50-trial Bayesian search at blocks 0 and 26
    - Optional ensemble: train N models with different seeds and average

Why DNN (not LSTM)
------------------
Lago et al. (2021) §4.5 explicitly tests both DNN and LSTM and selects DNN
as the canonical neural reference: with engineered lag features, the
recurrence in LSTM offers little marginal benefit. Marcjasz et al. (2023)
follows the same choice. See phase4_decisions.md §D.1.

Block counter
-------------
Mirrors LightGBM's mechanism (see models/lightgbm_model.py): the
evaluation runner calls fit() per block, so block_idx is tracked via
self._fit_call_count, incremented on each fit() invocation. retune
happens when (block_idx in retune_blocks) or (best_params is None).
"""

from __future__ import annotations

# region: imports
import logging
import math
import random
from dataclasses import dataclass
from typing import Any
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from optuna.samplers import RandomSampler, TPESampler
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.base import BaseForecaster, ModelConfig, PreparedInputs, register

LOG = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)
# endregion


# region: fixed-domain calendar categories (matches LEAR + LightGBM)
_CALENDAR_CATEGORIES: dict[str, list[int]] = {
    "dow":   list(range(7)),
    "month": list(range(1, 13)),
}
# endregion

# region: device resolution
def _resolve_device(device_setting: str) -> torch.device:
    """Translate config 'auto' / 'cuda' / 'cpu' into a torch.device."""
    if device_setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_setting == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA unavailable.")
        return torch.device("cuda")
    if device_setting == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unknown device setting: {device_setting!r}")
# endregion

# region: search-space sampler (mirrors lightgbm_model._suggest_param)
def _suggest_param(trial: optuna.Trial, name: str, spec: dict) -> Any:
    dist = spec["distribution"]
    if dist == "log_uniform":
        return trial.suggest_float(name, spec["low"], spec["high"], log=True)
    if dist == "uniform":
        return trial.suggest_float(name, spec["low"], spec["high"])
    if dist == "int_uniform":
        return trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
    if dist == "int_log_uniform":
        return trial.suggest_int(name, int(spec["low"]), int(spec["high"]), log=True)
    if dist == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    raise ValueError(f"Unknown distribution {dist!r} for param {name!r}")
# endregion

# region: feature reshape (mirrors LEAR's _one_hot_calendar)
def _one_hot_calendar(
    df: pd.DataFrame,
    one_hot_cols: tuple[str, ...],
) -> pd.DataFrame:
    """Replace integer calendar columns with one-hot dummies, fixed-domain."""
    present = [c for c in one_hot_cols if c in df.columns]
    if not present:
        return df

    df = df.copy()
    for col in present:
        if col in _CALENDAR_CATEGORIES:
            df[col] = pd.Categorical(
                df[col], categories=_CALENDAR_CATEGORIES[col], ordered=False
            )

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
    Indices of continuous (StandardScaler-able) vs dummy/binary columns.
    Dummies = one-hot expansions + binary passthroughs (is_dst, is_holiday).
    """
    one_hot_prefixes = tuple(f"{c}_" for c in one_hot_cols)
    binary_passthrough = {"is_dst", "is_holiday"}

    cont, dummy = [], []
    for i, name in enumerate(feature_names):
        is_dummy = name.startswith(one_hot_prefixes) or name in binary_passthrough
        (dummy if is_dummy else cont).append(i)
    return cont, dummy
# endregion

# region: 24-hour panel reshape
@dataclass(frozen=True)
class _DailyPanel:
    """
    Multi-output reshape: rows where hour==0 carry the target vector for
    that whole calendar day. X at hour=0 is the feature row at hour=0.

    Attributes
    ----------
    X : np.ndarray
        Shape (n_days, n_features) — features at hour=0 of each day.
    Y : np.ndarray
        Shape (n_days, 24) — target prices for hours 0..23 of each day.
    day_index : pd.DatetimeIndex
        Midnight UTC timestamp of each day. Length n_days.
    """
    X: np.ndarray
    Y: np.ndarray
    day_index: pd.DatetimeIndex

def _to_daily_panel(
    X_hourly: np.ndarray,
    y_hourly: np.ndarray,
    index: pd.DatetimeIndex,
    feature_names: list[str],
) -> _DailyPanel:
    """
    Group hourly rows into (day, 24-hour) panels. Days where any of the 24
    target hours are NaN, OR where the hour=0 feature row is NaN, are
    dropped — DNN cannot accept NaN targets in its loss.

    DST handling: spring-forward days have 23 hours, fall-back has 25.
    These days are dropped from the panel (cannot form a clean 24-vector).
    Lago's reference does the same.
    """
    if "hour" not in feature_names:
        raise KeyError("DNN multi-output reshape requires the 'hour' column.")
    hour_idx = feature_names.index("hour")
    hours = X_hourly[:, hour_idx].astype(np.int64)

    # Floor each timestamp to its UTC date
    dates = index.floor("D")
    unique_dates = pd.DatetimeIndex(sorted(set(dates)))

    rows_X, rows_Y, kept_dates = [], [], []
    for d in unique_dates:
        mask = dates == d
        n = int(mask.sum())
        if n != 24:
            continue  # DST day or partial day at edges of training window
        d_hours = hours[mask]
        if not (d_hours == np.arange(24)).all():
            continue  # missing or duplicated hour; drop
        d_y = y_hourly[mask]
        if not np.isfinite(d_y).all():
            continue  # NaN target -> drop the day

        # Feature row at hour=0
        d_X_at_0 = X_hourly[mask][0]
        if not np.isfinite(d_X_at_0).all():
            continue

        rows_X.append(d_X_at_0)
        rows_Y.append(d_y)
        kept_dates.append(d)

    if not rows_X:
        raise ValueError("Daily-panel reshape produced 0 valid days.")

    return _DailyPanel(
        X=np.stack(rows_X, axis=0),
        Y=np.stack(rows_Y, axis=0),
        day_index=pd.DatetimeIndex(kept_dates),
    )
# endregion

# region: PyTorch model
class _DNNModule(nn.Module):
    """
    Feedforward MLP. Layer block:  Linear -> [BatchNorm] -> Activation -> Dropout
    Output head: Linear(_, 24) — one neuron per hour of day d+1.
    """

    _ACTIVATIONS: dict[str, type[nn.Module]] = {
        "relu": nn.ReLU,
        "elu":  nn.ELU,
        "selu": nn.SELU,
        "tanh": nn.Tanh,
    }

    def __init__(
        self,
        n_features: int,
        n_layers: int,
        n_neurons: int,
        dropout_rate: float,
        batch_normalization: bool,
        activation: str,
        n_outputs: int = 24,
    ) -> None:
        super().__init__()
        if activation not in self._ACTIVATIONS:
            raise ValueError(f"Unsupported activation: {activation!r}")
        Act = self._ACTIVATIONS[activation]

        layers: list[nn.Module] = []
        in_dim = n_features
        for _ in range(n_layers):
            layers.append(nn.Linear(in_dim, n_neurons))
            if batch_normalization:
                layers.append(nn.BatchNorm1d(n_neurons))
            layers.append(Act())
            if dropout_rate > 0.0:
                layers.append(nn.Dropout(dropout_rate))
            in_dim = n_neurons

        layers.append(nn.Linear(in_dim, n_outputs))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
# endregion

# region: deterministic seeding helper
def _seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Caveat: this slows down some CUDA kernels. Acceptable for thesis project
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
# endregion

# region: trainer
def _train_one(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    n_features: int,
    hyperparams: dict,
    training: dict,
    device: torch.device,
    seed: int,
    deterministic: bool,
) -> tuple[_DNNModule, float]:
    """
    Train a single DNN with the given hyperparameters. Returns the trained
    model and the best validation MAE achieved.

    Used by both the Optuna trial loop and the final fit (with locked
    hyperparameters). Ensembling calls this multiple times with different
    seeds.
    """
    _seed_everything(seed, deterministic)

    model = _DNNModule(
        n_features=n_features,
        n_layers=int(hyperparams["n_layers"]),
        n_neurons=int(hyperparams["n_neurons"]),
        dropout_rate=float(hyperparams["dropout_rate"]),
        batch_normalization=bool(hyperparams["batch_normalization"]),
        activation=str(hyperparams["activation"]),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(hyperparams["learning_rate"]),
        weight_decay=float(hyperparams["weight_decay"]),
    )
    loss_fn = nn.L1Loss() if training.get("loss", "l1") == "l1" else nn.MSELoss()
    grad_clip = float(training.get("gradient_clip_norm", 0.0))

    bs = int(hyperparams["batch_size"])
    train_ds = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(Y_tr, dtype=torch.float32),
    )
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True,
        num_workers=int(training.get("num_workers", 0)),
        # drop_last keeps batch sizes uniform;
        drop_last=True,
    )

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    Y_val_t = torch.tensor(Y_val, dtype=torch.float32, device=device)

    max_epochs = int(training.get("max_epochs", 1500))
    patience = int(training.get("early_stopping_patience", 40))

    best_val = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    for epoch in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_mae = nn.functional.l1_loss(val_pred, Y_val_t).item()

        if val_mae < best_val - 1e-6:
            best_val = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Move to CPU for storage; predict() moves it back to device on demand
    model = model.cpu()
    return model, best_val
# endregion


# region: DNNForecaster
@register("dnn")
class DNNForecaster(BaseForecaster):
    """
    Deep feedforward neural network forecaster — multi-output 24-hour
    head, single-shot per-day forecasting, Optuna-tuned hyperparameters
    re-tuned at scheduled blocks.

    Block counter mirrors LightGBM (see models/lightgbm_model.py): runner
    calls fit() per block; we increment _fit_call_count on each call.
    """
    name = "dnn"

    def __init__(self, config: ModelConfig | None = None) -> None:
        if config is None:
            config = ModelConfig(name=self.name)
        super().__init__(config)

        # Block-counter state
        self._fit_call_count: int = -1
        self._best_params: dict[str, Any] | None = None

        # Per-fold trained state
        self._models: list[_DNNModule] = []   # one per ensemble seed
        self._x_scaler: StandardScaler | None = None
        self._cont_idx: list[int] | None = None
        self._dummy_idx: list[int] | None = None
        self._feature_schema: tuple[str, ...] | None = None
        self._device: torch.device | None = None

    # region: ModelProtocol surface
    def fit(  # type: ignore[override]
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> "DNNForecaster":
        self._fit_call_count += 1
        block_idx = self._fit_call_count

        retune_blocks = set(
            (self.config.params or {}).get("tuning", {}).get("retune_at_blocks", [0])
        )
        force_tune = (self._best_params is None) or (block_idx in retune_blocks)

        prepared = self.prepare_inputs(
            feature_df=pd.concat([y.rename(self.config.target_col), X], axis=1),
            config=self.config,
        )
        return self._fit_prepared(prepared, force_tune=force_tune, block_idx=block_idx)

    def predict(  # type: ignore[override]
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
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
        DNN-specific reshape: one-hot calendar columns, drop metadata.
        """
        target_col = config.target_col

        if target_col not in feature_df.columns:
            raise KeyError(f"target column {target_col!r} not in feature_df.")
        if "weather_source" in feature_df.columns:
            raise ValueError(
                "weather_source must be excluded via evaluation.yaml "
                "metadata_cols before reaching DNN.prepare_inputs."
            )
        if "hour" not in feature_df.columns:
            raise KeyError("DNN requires the integer 'hour' column.")

        params = config.params or {}
        feat_cfg = params.get("feature_handling", {})
        one_hot_cols = tuple(feat_cfg.get("one_hot_columns", ("dow", "month")))

        df_encoded = _one_hot_calendar(feature_df, one_hot_cols)

        y = df_encoded[target_col].to_numpy(dtype=np.float64)
        X = df_encoded.drop(columns=[target_col])

        return PreparedInputs(
            X=X.to_numpy(dtype=np.float64),
            y=y,
            index=df_encoded.index,
            feature_names=list(X.columns),
            extras={"hour": X["hour"].to_numpy(dtype=np.int8)},
        )

    def recalibrate(
        self,
        new_data: pd.DataFrame,
        config: ModelConfig,
    ) -> "DNNForecaster":
        """ModelProtocol completeness; runner uses fit() instead."""
        target_col = config.target_col
        X = new_data.drop(columns=[target_col])
        y = new_data[target_col]
        return self.fit(X, y)
    # endregion

    # region: internals
    def _fit_prepared(
        self,
        prep: PreparedInputs,
        force_tune: bool,
        block_idx: int,
    ) -> "DNNForecaster":
        params = self.config.params or {}
        training = params.get("training", {})
        ensemble_cfg = params.get("ensemble", {"seeds": [42]})
        device_setting = params.get("device", "auto")
        deterministic = bool(params.get("deterministic", True))
        self._device = _resolve_device(device_setting)

        # Resolve continuous vs dummy column indices once
        feat_cfg = params.get("feature_handling", {})
        self._cont_idx, self._dummy_idx = _split_continuous_vs_dummy(
            feature_names=prep.feature_names,
            one_hot_cols=tuple(feat_cfg.get("one_hot_columns", ("dow", "month"))),
            passthrough_calendar=tuple(
                feat_cfg.get("passthrough_calendar",
                             ("hour", "iso_week", "is_dst", "is_holiday"))
            ),
        )

        # Reshape hourly -> (n_days, n_features) at hour=0, (n_days, 24) targets
        panel = _to_daily_panel(prep.X, prep.y, prep.index, prep.feature_names)
        LOG.info(
            "DNN block_idx=%d: %d daily panels (n_features=%d)",
            block_idx, panel.X.shape[0], panel.X.shape[1],
        )

        # Chronological 90/10 split on DAYS (not hours)
        val_cfg = params.get("tuning", {}).get(
            "validation", {"method": "tail_fraction", "fraction": 0.10}
        )
        n_days = panel.X.shape[0]
        n_val = max(int(n_days * float(val_cfg["fraction"])), 7)  # >= 1 week of days
        if n_val >= n_days:
            raise ValueError(f"Val size {n_val} >= train size {n_days}")
        split = n_days - n_val

        X_tr_raw, X_val_raw = panel.X[:split], panel.X[split:]
        Y_tr,     Y_val     = panel.Y[:split], panel.Y[split:]

        # Per-fold StandardScaler on continuous columns only
        self._x_scaler = StandardScaler()
        X_tr = X_tr_raw.copy()
        X_val = X_val_raw.copy()
        X_tr[:, self._cont_idx]  = self._x_scaler.fit_transform(X_tr_raw[:, self._cont_idx])
        X_val[:, self._cont_idx] = self._x_scaler.transform(X_val_raw[:, self._cont_idx])

        n_features = X_tr.shape[1]

        # Tune (or reuse locked params)
        if force_tune:
            LOG.info(
                "DNN tuning at block_idx=%d (n_trials=%d, train_days=%d, val_days=%d)",
                block_idx,
                int(params.get("tuning", {}).get("n_trials", 50)),
                len(X_tr), len(X_val),
            )
            self._best_params = self._run_optuna(
                X_tr, Y_tr, X_val, Y_val, n_features, params,
            )
            LOG.info("DNN tuned params @ block_idx=%d: %s", block_idx, self._best_params)
        else:
            LOG.info(
                "DNN block_idx=%d (reusing locked params, train_days=%d, val_days=%d)",
                block_idx, len(X_tr), len(X_val),
            )

        # Ensemble training: one model per seed
        seeds = list(ensemble_cfg.get("seeds", [42]))
        self._models = []
        for seed in seeds:
            model, val_mae = _train_one(
                X_tr=X_tr, Y_tr=Y_tr, X_val=X_val, Y_val=Y_val,
                n_features=n_features,
                hyperparams=self._best_params,
                training=training,
                device=self._device,
                seed=int(seed),
                deterministic=deterministic,
            )
            LOG.info("  seed=%d trained, best val MAE=%.4f", seed, val_mae)
            self._models.append(model)

        self._feature_schema = tuple(prep.feature_names)
        self._fitted = True
        return self

    def _run_optuna(
        self,
        X_tr: np.ndarray,
        Y_tr: np.ndarray,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        n_features: int,
        params: dict,
    ) -> dict[str, Any]:
        tune_cfg = params["tuning"]
        search_space = params["search_space"]
        training = params.get("training", {})
        deterministic = bool(params.get("deterministic", True))

        sampler_name = tune_cfg.get("sampler", "tpe")
        sampler_seed = int(tune_cfg.get("sampler_seed", 42))
        if sampler_name == "tpe":
            sampler = TPESampler(seed=sampler_seed)
        elif sampler_name == "random":
            sampler = RandomSampler(seed=sampler_seed)
        else:
            raise ValueError(f"Unknown sampler {sampler_name!r}")

        def objective(trial: optuna.Trial) -> float:
            sampled = {
                name: _suggest_param(trial, name, spec)
                for name, spec in search_space.items()
            }
            # Train with a fixed Optuna-trial seed so the trial is reproducible
            # but each trial is decorrelated from the others
            _, val_mae = _train_one(
                X_tr=X_tr, Y_tr=Y_tr, X_val=X_val, Y_val=Y_val,
                n_features=n_features,
                hyperparams=sampled,
                training=training,
                device=self._device,
                seed=42 + trial.number,    # unique per trial
                deterministic=deterministic,
            )
            return val_mae

        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.optimize(
            objective,
            n_trials=int(tune_cfg.get("n_trials", 50)),
            show_progress_bar=False,
        )
        return dict(study.best_params)

    def _predict_prepared(self, prep: PreparedInputs) -> np.ndarray:
        """
        Per-row prediction. Reshape the prediction frame into daily panels,
        run each ensemble model, average across seeds, scatter back to
        per-hour predictions aligned with the input index.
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

        # Per-hour output buffer in the input row order
        y_pred_hourly = np.full(prep.X.shape[0], np.nan, dtype=np.float64)

        # Reshape the predict slice into daily panels — re-uses _to_daily_panel.
        if "hour" not in prep.feature_names:
            raise KeyError("DNN predict requires 'hour' column.")
        hour_idx_col = prep.feature_names.index("hour")
        hours = prep.X[:, hour_idx_col].astype(np.int64)
        dates = prep.index.floor("D")
        unique_dates = pd.DatetimeIndex(sorted(set(dates)))

        rows_X, day_starts, day_indices_in_input = [], [], []
        for d in unique_dates:
            mask = dates == d
            n = int(mask.sum())
            if n != 24:
                continue
            d_hours = hours[mask]
            if not (d_hours == np.arange(24)).all():
                continue
            d_X_at_0 = prep.X[mask][0]
            if not np.isfinite(d_X_at_0).all():
                continue

            rows_X.append(d_X_at_0)
            # Indices into y_pred_hourly where this day's 24 predictions go
            day_indices_in_input.append(np.where(mask)[0])

        if not rows_X:
            LOG.warning("DNN predict: 0 valid daily panels in slice; returning all-NaN.")
            return y_pred_hourly

        X_block = np.stack(rows_X, axis=0)
        # Apply per-fold scaler to continuous cols
        X_block_scaled = X_block.copy()
        X_block_scaled[:, self._cont_idx] = self._x_scaler.transform(
            X_block[:, self._cont_idx]
        )

        X_t = torch.tensor(X_block_scaled, dtype=torch.float32, device=self._device)

        # Average ensemble predictions
        ensemble_pred = torch.zeros(
            X_block_scaled.shape[0], 24, dtype=torch.float32, device=self._device
        )
        for model in self._models:
            model.to(self._device).eval()
            with torch.no_grad():
                ensemble_pred += model(X_t)
        ensemble_pred /= len(self._models)
        ensemble_pred_np = ensemble_pred.cpu().numpy()

        # Scatter back into hourly buffer
        for daily_pred, idx_in_input in zip(ensemble_pred_np, day_indices_in_input):
            # idx_in_input is sorted ascending (hour 0..23 for that day)
            y_pred_hourly[idx_in_input] = daily_pred

        n_missing = int(np.isnan(y_pred_hourly).sum())
        if n_missing > 0:
            LOG.info(
                "DNN predict: %d/%d hourly rows have no panel match (DST / partial day / NaN feature).",
                n_missing, len(y_pred_hourly),
            )

        return y_pred_hourly
    # endregion
# endregion