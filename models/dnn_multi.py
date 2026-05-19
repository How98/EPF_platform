"""
models/dnn_multi.py

Per-day multi-output Deep Feedforward Neural Network forecaster for DK1
day-ahead electricity prices.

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
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from models.base import BaseForecaster, ModelConfig, PreparedInputs, register
LOG = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)
# endregion


# region: fixed-domain calendar categories (matches LEAR / DNN per-row)
_CALENDAR_CATEGORIES: dict[str, list[int]] = {
    "dow":   list(range(7)),
    "month": list(range(1, 13)),
}
# endregion


# region: invariant scaler (local copy of LEAR's; kept local to avoid
#         leading-underscore cross-module import)
@dataclass
class _InvariantScaler:
    """
    arcsinh-median variance stabilizer (Uniejewski, Weron & Ziel 2018).
    Robust to spikes; reduces heavy-tail influence on regression loss.
    """
    median_: np.ndarray | None = None
    mad_: np.ndarray | None = None
    mad_floor: float = 1e-8

    def fit(self, X: np.ndarray) -> "_InvariantScaler":
        self.median_ = np.nanmedian(X, axis=0)
        deviations = np.abs(X - self.median_)
        self.mad_ = np.nanmedian(deviations, axis=0) * 1.4826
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


# region: helpers — device, search-space sampling, seeding
def _resolve_device(device_setting: str) -> torch.device:
    if device_setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_setting == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA unavailable.")
        return torch.device("cuda")
    if device_setting == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unknown device setting: {device_setting!r}")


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


def _seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
# endregion


# region: PyTorch model — multi-output head
class _DNNMultiModule(nn.Module):
    """
    Feedforward MLP with 24-neuron output head.
    Layer block:  Linear -> [BatchNorm] -> Activation -> Dropout
    Head:         Linear(_, 24) — no activation; predicts a 24-vector.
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
        # Output shape: (batch, n_outputs=24)
        return self.net(x)
# endregion


# region: per-day reshape
def _split_feature_columns(
    df_columns: list[str],
    target_col: str,
    per_day_cols: tuple[str, ...],
    drop_cols: tuple[str, ...],
) -> tuple[list[str], list[str]]:
    """
    Partition df.columns into (per_hour_cols, per_day_cols_present).
    Anything in drop_cols or equal to target_col is excluded entirely.
    """
    drop_set = set(drop_cols) | {target_col}
    per_day_set = set(per_day_cols)
    per_hour: list[str] = []
    per_day: list[str] = []
    for c in df_columns:
        if c in drop_set:
            continue
        if c in per_day_set:
            per_day.append(c)
        else:
            per_hour.append(c)
    return per_hour, per_day


def _widen_per_day(
    feature_df: pd.DataFrame,
    target_col: str,
    per_hour_cols: list[str],
    per_day_cols: list[str],
    one_hot_cols: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, pd.DatetimeIndex,
           list[str], np.ndarray]:
    """
    Reshape a per-hour DataFrame into per-day (samples, features) layout.

    Returns
    -------
    X_wide      : (n_days, wide_n_features) float64
    y_wide      : (n_days, 24)              float64  (NaN-safe; full-day filter applied)
    full_index  : pd.DatetimeIndex  -- the per-hour index of *kept* rows
                  (i.e. all hours of all full days, in chronological order)
    day_index   : pd.DatetimeIndex  -- one entry per kept day (UTC date floor)
    wide_cols   : list[str]         -- name of each column in X_wide (for schema check)
    keep_mask   : (n_hours,) bool   -- mask over the input feature_df.index
                  showing which rows survived the full-day filter (used so
                  predict() can scatter NaNs back to dropped hours)
    """
    if not isinstance(feature_df.index, pd.DatetimeIndex):
        raise TypeError("feature_df must be DatetimeIndex-indexed (UTC).")
    if feature_df.index.tz is None:
        raise ValueError("feature_df.index must be tz-aware UTC.")
    if not feature_df.index.is_monotonic_increasing:
        raise ValueError("feature_df.index must be sorted ascending.")

    # Day floor (UTC) and hour-of-day
    day = feature_df.index.floor("D")
    hour = feature_df.index.hour

    # Group hours by day and keep only days that have all 24 hours
    # AND none of those 24 hours has a NaN in the per-hour feature stack
    # AND (training side only) a fully finite 24-vector target. The
    # target finiteness is enforced upstream by the runner for fit,
    # and naturally permitted at predict time (target is a NaN placeholder).
    df_compact = pd.DataFrame(
        {"_day": day, "_hour": hour}, index=feature_df.index,
    )
    counts = df_compact.groupby("_day")["_hour"].nunique()
    full_days = counts.index[counts == 24]

    # Also require contiguous hours 0..23 per day (defensive against gappy input)
    contiguous = df_compact.groupby("_day")["_hour"].agg(
        lambda h: bool(np.array_equal(np.sort(h.unique()), np.arange(24)))
    )
    full_days = full_days.intersection(contiguous.index[contiguous])

    if len(full_days) == 0:
        raise ValueError(
            "dnn_multi: no complete UTC days (24 hours each) in input slice. "
            f"Got {len(feature_df)} rows spanning "
            f"[{feature_df.index.min()}, {feature_df.index.max()}]."
        )

    # Boolean mask of kept rows over the ORIGINAL feature_df.index
    keep_mask = day.isin(full_days)
    df = feature_df.loc[keep_mask].copy()
    day = day[keep_mask]
    hour = hour[keep_mask]

    # Recompute per-day grouping after filtering
    n_days = len(full_days)
    n_hours = n_days * 24
    if len(df) != n_hours:
        raise AssertionError(
            f"dnn_multi internal: post-filter row count {len(df)} != "
            f"24 * n_days ({n_hours}). Indicates non-unique timestamps "
            "or DST oddity."
        )

    # Sort key for deterministic reshape: (day, hour). df.index is already sorted.
    full_index = df.index

    # ---- Per-hour features: reshape (n_hours, n_ph) -> (n_days, 24 * n_ph)
    X_ph = df[per_hour_cols].to_numpy(dtype=np.float64)
    # Reshape to (n_days, 24, n_ph) then move hour to fastest-varying axis
    X_ph_3d = X_ph.reshape(n_days, 24, len(per_hour_cols))
    # Result column order: f0_h00, f0_h01, ..., f0_h23, f1_h00, ..., f{P-1}_h23
    X_ph_wide = X_ph_3d.transpose(0, 2, 1).reshape(n_days, -1)
    ph_wide_cols = [
        f"{c}_h{h:02d}" for c in per_hour_cols for h in range(24)
    ]

    # ---- Per-day features: take from hour 00 of each day
    pd_at_h00 = df.loc[hour == 0, per_day_cols].copy()
    pd_at_h00.index = day[hour == 0]

    # One-hot the calendar columns named in one_hot_cols, fixed-domain
    one_hot_present = [c for c in one_hot_cols if c in per_day_cols]
    for col in one_hot_present:
        if col in _CALENDAR_CATEGORIES:
            pd_at_h00[col] = pd.Categorical(
                pd_at_h00[col].astype(int),
                categories=_CALENDAR_CATEGORIES[col],
                ordered=False,
            )
    pd_encoded = pd.get_dummies(
        pd_at_h00,
        columns=one_hot_present,
        prefix=one_hot_present,
        prefix_sep="_",
        drop_first=False,
        dtype=np.int8,
    ) if one_hot_present else pd_at_h00

    pd_wide_cols = list(pd_encoded.columns)
    X_pd_wide = pd_encoded.to_numpy(dtype=np.float64)

    # Concatenate per-hour + per-day blocks
    X_wide = np.concatenate([X_ph_wide, X_pd_wide], axis=1) \
        if X_pd_wide.size else X_ph_wide
    wide_cols = ph_wide_cols + pd_wide_cols

    # ---- Target reshape (n_hours,) -> (n_days, 24)
    y_arr = df[target_col].to_numpy(dtype=np.float64)
    y_wide = y_arr.reshape(n_days, 24)

    day_index = pd.DatetimeIndex(full_days, name="day_utc")

    return X_wide, y_wide, full_index, day_index, wide_cols, np.asarray(keep_mask, dtype=bool)
# endregion


# region: trainer
def _train_one(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_features: int,
    n_outputs: int,
    hyperparams: dict,
    training: dict,
    device: torch.device,
    seed: int,
    deterministic: bool,
) -> tuple[_DNNMultiModule, float]:
    """
    Train one multi-output DNN with the given hyperparameters. Returns
    (trained_model, best_validation_MAE_across_24_outputs).
    """
    _seed_everything(seed, deterministic)

    model = _DNNMultiModule(
        n_features=n_features,
        n_layers=int(hyperparams["n_layers"]),
        n_neurons=int(hyperparams["n_neurons"]),
        dropout_rate=float(hyperparams["dropout_rate"]),
        batch_normalization=bool(hyperparams["batch_normalization"]),
        activation=str(hyperparams["activation"]),
        n_outputs=n_outputs,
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
        torch.tensor(X_tr,  dtype=torch.float32),
        torch.tensor(y_tr,  dtype=torch.float32),
    )
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True,
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=(device.type == "cuda"),
        drop_last=True,  # mandatory when BN is on (size-1 final batch crashes
                          # BatchNorm1d); matches per-row DNN at models/dnn.py.
    )

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    max_epochs = int(training.get("max_epochs", 1500))
    patience = int(training.get("early_stopping_patience", 40))

    best_val = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    for _ in range(max_epochs):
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


# region: DNNMultiForecaster
@register("dnn_multi")
class DNNMultiForecaster(BaseForecaster):
    """
    Multi-output (24-vector) feedforward DNN. Per-day samples, Lago-style.
    """
    name = "dnn_multi"

    def __init__(self, config: ModelConfig | None = None) -> None:
        if config is None:
            config = ModelConfig(name=self.name)
        super().__init__(config)

        # Block-counter state (mirrors DNN / LightGBM)
        self._fit_call_count: int = -1
        self._best_params: dict[str, Any] | None = None

        # Per-fold trained state
        self._models: list[_DNNMultiModule] = []
        self._x_scaler: StandardScaler | None = None
        self._y_scaler: _InvariantScaler | None = None
        self._wide_schema: tuple[str, ...] | None = None
        self._device: torch.device | None = None

    # region: ModelProtocol surface (used by evaluation/runner.py)
    def fit(  # type: ignore[override]
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> "DNNMultiForecaster":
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
        return self._predict_with_index(
            feature_df=pd.concat([target_placeholder, X], axis=1),
            original_index=X.index,
        )
    # endregion

    # region: BaseForecaster contract
    def prepare_inputs(
        self,
        feature_df: pd.DataFrame,
        config: ModelConfig,
    ) -> PreparedInputs:
        target_col = config.target_col
        if target_col not in feature_df.columns:
            raise KeyError(f"target column {target_col!r} not in feature_df.")
        if "weather_source" in feature_df.columns:
            raise ValueError(
                "weather_source must be excluded via evaluation.yaml "
                "metadata_cols before reaching DNNMultiForecaster.prepare_inputs."
            )

        params = config.params or {}
        feat_cfg = params.get("feature_handling", {})
        per_day_cols = tuple(feat_cfg.get("per_day_columns",
                                          ("dow", "month", "iso_week",
                                           "is_dst", "is_holiday")))
        drop_cols = tuple(feat_cfg.get("drop_columns", ("hour",)))
        one_hot_cols = tuple(feat_cfg.get("one_hot_columns", ("dow", "month")))

        # Partition columns
        per_hour_cols, per_day_present = _split_feature_columns(
            df_columns=list(feature_df.columns),
            target_col=target_col,
            per_day_cols=per_day_cols,
            drop_cols=drop_cols,
        )

        # Leakage guard: assert target (un-lagged) never appears in per_hour_cols
        for c in per_hour_cols:
            if c == target_col:
                raise AssertionError(
                    f"dnn_multi: target column {target_col!r} leaked into "
                    "per_hour feature list."
                )

        X_wide, y_wide, full_index, day_index, wide_cols, keep_mask = _widen_per_day(
            feature_df=feature_df,
            target_col=target_col,
            per_hour_cols=per_hour_cols,
            per_day_cols=per_day_present,
            one_hot_cols=one_hot_cols,
        )

        # If any rows were dropped (partial days), warn once
        n_dropped = int((~keep_mask).sum())
        if n_dropped > 0:
            LOG.warning(
                "dnn_multi.prepare_inputs: dropped %d row(s) belonging to "
                "incomplete UTC days.", n_dropped,
            )

        return PreparedInputs(
            X=X_wide,
            y=y_wide,
            index=full_index,
            feature_names=wide_cols,
            extras={
                "day_index":  day_index,
                "keep_mask":  keep_mask,            # over ORIGINAL feature_df.index
                "original_index": feature_df.index,
            },
        )

    def recalibrate(
        self,
        new_data: pd.DataFrame,
        config: ModelConfig,
    ) -> "DNNMultiForecaster":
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
    ) -> "DNNMultiForecaster":
        params = self.config.params or {}
        training = params.get("training", {})
        ensemble_cfg = params.get("ensemble", {"seeds": [42]})
        device_setting = params.get("device", "auto")
        deterministic = bool(params.get("deterministic", True))
        self._device = _resolve_device(device_setting)
        LOG.info("dnn_multi device resolved: %s (cuda available: %s)",
                 self._device, torch.cuda.is_available())

        X_full = prep.X
        y_full = prep.y
        # Drop any day with even one NaN in y_wide (defensive — the runner
        # already removes NaN-target hours, but a stray NaN day could
        # leak through). Same for any NaN in X_wide.
        finite_rows = (
            np.isfinite(y_full).all(axis=1) & np.isfinite(X_full).all(axis=1)
        )
        if not finite_rows.all():
            n_dropped_days = int((~finite_rows).sum())
            LOG.warning(
                "dnn_multi.fit: dropping %d day(s) with NaN in X or y.",
                n_dropped_days,
            )
            X_full = X_full[finite_rows]
            y_full = y_full[finite_rows]
        if len(y_full) == 0:
            raise ValueError("dnn_multi.fit received empty training set.")

        # Chronological 90/10 split on DAYS
        val_cfg = params.get("tuning", {}).get(
            "validation", {"method": "tail_fraction", "fraction": 0.10}
        )
        n_days = len(y_full)
        n_val = max(int(n_days * float(val_cfg.get("fraction", 0.10))), 7)
        if n_val >= n_days:
            raise ValueError(
                f"dnn_multi: validation size {n_val} days >= train size "
                f"{n_days} days; training window too short."
            )
        split = n_days - n_val

        X_tr_raw, X_val_raw = X_full[:split], X_full[split:]
        y_tr_raw, y_val_raw = y_full[:split], y_full[split:]

        LOG.info(
            "dnn_multi block_idx=%d: %d total days (n_features=%d), "
            "train_days=%d, val_days=%d",
            block_idx, n_days, X_full.shape[1], len(X_tr_raw), len(X_val_raw),
        )

        # X scaler — StandardScaler over the entire wide row.
        # Lago's faithful "per-(variable, hour-position) scaler" is a follow-up.
        self._x_scaler = StandardScaler()
        X_tr  = self._x_scaler.fit_transform(X_tr_raw)
        X_val = self._x_scaler.transform(X_val_raw)

        # y scaler — arcsinh-median fitted on the flattened training y
        # (one MAD across all 24 output positions). Matches LEAR's spirit
        # of robust variance stabilization on the target.
        self._y_scaler = _InvariantScaler().fit(y_tr_raw.reshape(-1, 1))
        y_tr = self._y_scaler.transform(y_tr_raw.reshape(-1, 1)).reshape(y_tr_raw.shape)
        y_val = self._y_scaler.transform(y_val_raw.reshape(-1, 1)).reshape(y_val_raw.shape)

        n_features = X_tr.shape[1]
        n_outputs = y_tr.shape[1]
        if n_outputs != 24:
            raise AssertionError(
                f"dnn_multi: expected 24 output positions; got {n_outputs}."
            )

        # Tune (or reuse locked params)
        if force_tune:
            LOG.info(
                "dnn_multi tuning at block_idx=%d (n_trials=%d)",
                block_idx, int(params.get("tuning", {}).get("n_trials", 50)),
            )
            self._best_params = self._run_optuna(
                X_tr, y_tr, X_val, y_val, n_features, n_outputs, params,
            )
            LOG.info("dnn_multi tuned params @ block_idx=%d: %s",
                     block_idx, self._best_params)
        else:
            LOG.info("dnn_multi block_idx=%d (reusing locked params)", block_idx)

        # Ensemble training
        seeds = list(ensemble_cfg.get("seeds", [42]))
        self._models = []
        for seed in seeds:
            model, val_mae = _train_one(
                X_tr=X_tr, y_tr=y_tr, X_val=X_val, y_val=y_val,
                n_features=n_features, n_outputs=n_outputs,
                hyperparams=self._best_params,
                training=training, device=self._device,
                seed=int(seed), deterministic=deterministic,
            )
            LOG.info("  seed=%d trained, best val MAE (scaled)=%.4f",
                     seed, val_mae)
            self._models.append(model)

        self._wide_schema = tuple(prep.feature_names)
        self._fitted = True
        return self

    def _run_optuna(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        n_features: int,
        n_outputs: int,
        params: dict,
    ) -> dict[str, Any]:
        tune_cfg = params["tuning"]
        search_space = params["search_space"]
        training = params.get("training", {})
        deterministic = bool(params.get("deterministic", True))

        sampler_name = tune_cfg.get("sampler", "tpe")
        sampler_seed = int(tune_cfg.get("sampler_seed", 42))
        sampler: optuna.samplers.BaseSampler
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
                n_features=n_features, n_outputs=n_outputs,
                hyperparams=sampled, training=training,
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

    def _predict_with_index(
        self,
        feature_df: pd.DataFrame,
        original_index: pd.DatetimeIndex,
    ) -> np.ndarray:
        """
        Reshape -> predict -> flatten -> scatter back to original per-hour
        index. Hours dropped by the full-day filter receive NaN.
        """
        self._require_fitted()
        if not self._models:
            raise RuntimeError("No models in ensemble; refit required.")

        prep = self.prepare_inputs(feature_df, self.config)

        if tuple(prep.feature_names) != self._wide_schema:
            raise ValueError(
                "dnn_multi feature schema drift between fit and predict: "
                f"train={len(self._wide_schema)} cols, "
                f"predict={len(prep.feature_names)} cols."
            )

        X_scaled = self._x_scaler.transform(prep.X)
        X_t = torch.tensor(X_scaled, dtype=torch.float32, device=self._device)

        # Ensemble average in scaled space, then inverse-transform once
        ensemble = torch.zeros(
            X_scaled.shape[0], 24, dtype=torch.float32, device=self._device,
        )
        for model in self._models:
            model.to(self._device).eval()
            with torch.no_grad():
                ensemble += model(X_t)
        ensemble /= len(self._models)
        y_scaled = ensemble.cpu().numpy().astype(np.float64)  # (n_days, 24)

        # Inverse-transform target
        y_days = self._y_scaler.inverse_transform(
            y_scaled.reshape(-1, 1)
        ).reshape(y_scaled.shape)

        # Flatten (n_days, 24) -> (n_days*24,) in row-major order
        # (day 0 hour 00, day 0 hour 01, ..., day 0 hour 23, day 1 hour 00, ...)
        y_flat = y_days.reshape(-1)
        if len(y_flat) != len(prep.index):
            raise AssertionError(
                "dnn_multi: flattened prediction length "
                f"({len(y_flat)}) != prep.index length ({len(prep.index)})."
            )

        # Build a series indexed by the per-hour timestamps that survived
        # the full-day filter, then reindex to the ORIGINAL X.index. Hours
        # dropped due to partial days appear as NaN.
        y_series = pd.Series(y_flat, index=prep.index)
        y_out = y_series.reindex(original_index).to_numpy(dtype=np.float64)

        if np.isnan(y_out).any():
            n_nan = int(np.isnan(y_out).sum())
            LOG.warning(
                "dnn_multi.predict: %d/%d hours have NaN prediction "
                "(belong to partial UTC days).", n_nan, len(y_out),
            )
        return y_out
    # endregion
# endregion
