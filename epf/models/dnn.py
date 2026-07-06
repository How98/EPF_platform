"""
models/dnn.py

Per-row single-output Deep Feedforward Neural Network forecaster for
DK1 day-ahead electricity prices.

Architecture (Catalão et al. 2007 §3; adapted to consume the lag-rich
feature artifact of Phase 2):
    - 2-3 hidden layers of [50..1000] neurons (Optuna-tuned)
    - Optional batch normalization between layers
    - Configurable activation: relu / elu / selu / tanh
    - Configurable dropout in [0.0..0.5]
    - Per-row single-output: predicts y[t] from X[t] for any hour t
    - StandardScaler on continuous features (per fold)
    - L1 (MAE) loss + Adam optimizer + early stopping
    - Optuna 50-trial Bayesian search at blocks 0 and 26
    - Optional ensemble: train N models with different seeds and average

Departure from Lago et al. (2021) §4.5 multi-output reference
-------------------------------------------------------------
Lago's reference DNN predicts a 24-vector for day d+1 from features
aggregated through day d. Our artifact stores per-hour features (Phase 2
design: each row at time t carries lags + day-ahead-published exogenous
forecasts for hour t). LEAR and LightGBM use this per-row mapping. The
DNN here matches that contract for harness compatibility and apples-to-
apples DM-test comparison. Per Lago et al. (2021) §4.5, the empirical
penalty of single-output vs multi-output is ~1-2% MAE; we accept this
for methodological consistency. Documented in phase4_decisions.md §D.2.

Block counter
-------------
Mirrors LightGBM's mechanism (see models/lightgbm_model.py): the
evaluation runner calls fit() per block, so block_idx is tracked via
self._fit_call_count, incremented on each fit() invocation. Retune
happens when (block_idx in retune_blocks) or (best_params is None).
"""

from __future__ import annotations

# region: imports
import logging
import math
import random
from typing import Any
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from optuna.samplers import RandomSampler, TPESampler
# from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from models.base import BaseForecaster, ModelConfig, PreparedInputs, register
from models.lear import _InvariantScaler #not a great idea to import a _class from other module but it works well in this case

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

# region: PyTorch model
class _DNNModule(nn.Module):
    """
    Feedforward MLP. Layer block:  Linear -> [BatchNorm] -> Activation -> Dropout
    Output head: Linear(_, 1) — single neuron emitting the price forecast.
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

        layers.append(nn.Linear(in_dim, 1))     # single-output head
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Squeeze trailing dim so output is shape (n_rows,) not (n_rows, 1)
        return self.net(x).squeeze(-1)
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
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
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

    Per-row single-output: y_tr and y_val are 1D arrays.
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
        torch.tensor(y_tr, dtype=torch.float32),
    )
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True,
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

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
            val_mae = nn.functional.l1_loss(val_pred, y_val_t).item()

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

    model = model.cpu()
    del train_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return model, best_val
# endregion

# region: DNNForecaster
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

        # Block-counter state
        self._fit_call_count: int = -1
        self._best_params: dict[str, Any] | None = None
        # Snapshot of (block_idx, params) every time Optuna re-tunes,
        # so we can persist the full retune trace in metadata.yaml.
        self._best_params_history: list[dict[str, Any]] = []

        # Per-fold trained state
        self._models: list[_DNNModule] = []     # one per ensemble seed
        self._ensemble_seeds: list[int] = []
        # self._x_scaler: StandardScaler | None = None
        self._x_scaler: _InvariantScaler | None = None
        self._y_scaler: _InvariantScaler | None = None
        self._cont_idx: list[int] | None = None
        self._dummy_idx: list[int] | None = None
        self._feature_schema: tuple[str, ...] | None = None
        self._last_member_preds: dict[int, np.ndarray] = {}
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
        one_hot_cols = tuple(feat_cfg.get("one_hot_columns", ("dow", "month")))

        df_encoded = _one_hot_calendar(feature_df, one_hot_cols)

        y = df_encoded[target_col].to_numpy(dtype=np.float64)
        X = df_encoded.drop(columns=[target_col])

        return PreparedInputs(
            X=X.to_numpy(dtype=np.float64),
            y=y,
            index=df_encoded.index,
            feature_names=list(X.columns),
            extras={},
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
        LOG.info("DNN device resolved: %s (cuda available: %s)",
                 self._device, torch.cuda.is_available())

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

        LOG.info(
            "DNN block_idx=%d: %d total rows (n_features=%d)",
            block_idx, n, X_full.shape[1],
        )

        # Per-fold Invariant scaler on continuous columns only
        self._x_scaler = _InvariantScaler().fit(X_tr_raw[:, self._cont_idx])
        X_tr = X_tr_raw.copy()
        X_val = X_val_raw.copy()
        X_tr[:, self._cont_idx]  = self._x_scaler.transform(X_tr_raw[:, self._cont_idx])
        X_val[:, self._cont_idx] = self._x_scaler.transform(X_val_raw[:, self._cont_idx])

        # Target scaler — same Invariant transform; train in
        # transformed space, inverse-transform predictions at output
        self._y_scaler = _InvariantScaler().fit(y_tr.reshape(-1, 1))
        y_tr  = self._y_scaler.transform(y_tr.reshape(-1, 1)).ravel()
        y_val = self._y_scaler.transform(y_val.reshape(-1, 1)).ravel()

        n_features = X_tr.shape[1]

        # Tune (or reuse locked params)
        if force_tune:
            LOG.info(
                "DNN tuning at block_idx=%d (n_trials=%d, train_rows=%d, val_rows=%d)",
                block_idx,
                int(params.get("tuning", {}).get("n_trials", 50)),
                len(X_tr), len(X_val),
            )
            self._best_params = self._run_optuna(
                X_tr, y_tr, X_val, y_val, n_features, params,
            )
            self._best_params_history.append(
                {"block_idx": int(block_idx), "params": dict(self._best_params)},
            )
            LOG.info("DNN tuned params @ block_idx=%d: %s", block_idx, self._best_params)
        else:
            LOG.info(
                "DNN block_idx=%d (reusing locked params, train_rows=%d, val_rows=%d)",
                block_idx, len(X_tr), len(X_val),
            )

        # Ensemble training: one model per seed
        seeds = list(ensemble_cfg.get("seeds", [42]))
        self._models = []
        self._ensemble_seeds = seeds
        for seed in seeds:
            model, val_mae = _train_one(
                X_tr=X_tr, y_tr=y_tr, X_val=X_val, y_val=y_val,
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
        y_tr: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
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
            _, val_mae = _train_one(
                X_tr=X_tr, y_tr=y_tr, X_val=X_val, y_val=y_val,
                n_features=n_features,
                hyperparams=sampled,
                training=training,
                device=self._device,
                seed=42 + trial.number,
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
    # endregion
# endregion