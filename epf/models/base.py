

# region: imports
from __future__ import annotations

import fnmatch
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)
# endregion


# region: config container
@dataclass(frozen=True)
class ModelConfig:
    """Immutable per-experiment config (frozen for reproducibility).
    Cross-cutting fields are first-class attributes; model-family
    hyperparameters go in `params`."""
    name: str
    seed: int = 42
    target_col: str = "price_eur_mwh"
    region: str = ""  # bidding zone of the artifact; keys the best-params store
    recalibration_freq: str = "W" # pandas offset alias (e.g. 'W' for weekly, 'MS' for monthly start)
    train_window_years: int = 3
    params: Mapping[str, Any] = field(default_factory=dict)
# endregion


# region: prepared-input container
@dataclass
class PreparedInputs:
    """
    Output of `prepare_inputs`. Holds whatever shape each model family needs:
    - LEAR / LightGBM: X is a 2D array (n_samples, n_features), y is a 1D
      array (n_samples,).
    - LSTM: X is a 3D array (n_samples, n_encoder_steps, n_features), y is a 3D array
      (n_samples, n_decoder_steps, 1) — the final dimension is 1 for the univariate target.
    """
    X: Any
    y: Any
    index: pd.MultiIndex
    feature_names: list[str] | None = None # for LEAR / LightGBM; ignored for LSTM
    extras: dict[str, Any] = field(default_factory=dict)
# endregion


# region: MI feature pre-filter
def mi_select_features(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    top_k: int,
    always_keep: tuple[str, ...] = (),
    seed: int = 42,
) -> list[str]:
    """Rank features by mutual information with the target (Kapoor &
    Wichitaksorn 2023: MI pre-filter for nonlinear models) and keep the
    top_k plus every name matching an always_keep fnmatch pattern.
    Fit on the training slice ONLY. Returns names in artifact order."""
    from sklearn.feature_selection import mutual_info_regression

    finite = np.isfinite(y)
    X, y = X[finite], y[finite]

    protected = {
        name for name in feature_names
        if any(fnmatch.fnmatch(name, pat) for pat in always_keep)
    }
    if top_k >= len(feature_names):
        return list(feature_names)

    mi = mutual_info_regression(X, y, random_state=seed)
    ranked = [
        feature_names[i] for i in np.argsort(mi)[::-1]
        if feature_names[i] not in protected
    ]
    keep = protected | set(ranked[:top_k])
    return [n for n in feature_names if n in keep]


def subset_prepared(prep: PreparedInputs, keep: list[str]) -> PreparedInputs:
    """Column-subset a PreparedInputs (DataFrame or ndarray X), preserving
    artifact column order. Updates extras['categorical_cols'] if present."""
    keep_set = set(keep)
    names = [n for n in prep.feature_names if n in keep_set]
    if isinstance(prep.X, pd.DataFrame):
        X = prep.X[names]
    else:
        idx = [i for i, n in enumerate(prep.feature_names) if n in keep_set]
        X = prep.X[:, idx]
    extras = dict(prep.extras)
    if "categorical_cols" in extras:
        extras["categorical_cols"] = [
            c for c in extras["categorical_cols"] if c in keep_set
        ]
    return PreparedInputs(
        X=X, y=prep.y, index=prep.index, feature_names=names, extras=extras,
    )
# endregion


# region: Berhu (reverse-Huber) loss — self-calibrating, no tunable threshold
# Residuals up to the median absolute residual keep the L1 penalty (good median
# calibration on ordinary hours); larger residuals — the price spikes — get a
# quadratic penalty so the model stops shrinking their magnitude. The transition
# delta = median(|residual|) is recomputed from the residuals on every call
# (each SGD batch / each boosting round), so it auto-calibrates to the current
# error scale and shrinks as the fit improves. No magic numbers.

def _berhu_delta(abs_e: np.ndarray) -> float:
    """Self-calibrating transition point: the median absolute residual."""
    return float(np.median(abs_e))


def berhu_grad_hess(pred: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Hessian of the Berhu loss for GBDT custom objectives
    (LightGBM/XGBoost). The Hessian is the quadratic-region curvature 1/delta
    *everywhere* — this keeps Newton leaf steps in target (price) units so the
    booster climbs to the price level immediately and needs no init/base score;
    delta auto-calibrates from the current residuals each boosting round."""
    e = pred - y
    abs_e = np.abs(e)
    delta = _berhu_delta(abs_e)
    if delta <= 0.0:  # degenerate (near-perfect fit) -> plain L1 step
        return np.sign(e), np.ones_like(e)
    grad = np.where(abs_e <= delta, np.sign(e), e / delta)
    hess = np.full_like(e, 1.0 / delta)
    return grad, hess


def berhu_error(pred: np.ndarray, y: np.ndarray) -> float:
    """Mean Berhu loss — the self-consistent model-selection metric to pair with
    `berhu_grad_hess` (tree early stopping / Optuna objective)."""
    e = pred - y
    abs_e = np.abs(e)
    delta = _berhu_delta(abs_e)
    if delta <= 0.0:
        return float(np.mean(abs_e))
    quad = (e * e + delta * delta) / (2.0 * delta)
    return float(np.mean(np.where(abs_e <= delta, abs_e, quad)))


def berhu_torch(pred, target):
    """Berhu loss for the DNN families. Autograd supplies the gradient; delta is
    detached so it acts as a constant scale (its own gradient is meaningless).
    `torch` is imported lazily so `base` stays importable without the [ml] extra."""
    import torch

    e = pred - target
    abs_e = e.abs()
    # torch.quantile(.5) interpolates like np.median; torch.median would take the
    # lower median, giving the DNN a different delta than the GBDT objectives.
    delta = torch.quantile(abs_e, 0.5).detach()
    if delta <= 0:  # degenerate batch -> plain L1
        return abs_e.mean()
    quad = (e * e + delta * delta) / (2.0 * delta)
    return torch.where(abs_e <= delta, abs_e, quad).mean()
# endregion


# region: abstract base class
class BaseForecaster(ABC):
    """Abstract contract every model family implements: prepare_inputs -> fit ->
    predict, with recalibrate between blocks. Rules: prepare_inputs is the ONLY
    place a model may reshape the shared artifact (identical features across
    models); fit trains from cold, recalibrate updates a fitted model; no disk
    I/O outside config-supplied paths — the harness owns forecast I/O.
    Subclasses set `self._fitted = True` in fit/recalibrate and call
    `self._require_fitted()` in predict."""

    name: str = "base"

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._fitted: bool = False
        # MI pre-filter state (see _apply_feature_filter)
        self._selected_features: list[str] | None = None
        self._filter_season: str | None = None
        self._set_seed(config.seed)

    # region: required interface
    @abstractmethod
    def prepare_inputs(
        self,
        feature_df: pd.DataFrame,
        config: ModelConfig,
    ) -> PreparedInputs:
        """Reshape the shared hourly feature DataFrame into this family's
        PreparedInputs (see class docstring for shape conventions)."""
        raise NotImplementedError

    @abstractmethod
    def fit(
        self,
        X: Any,
        y: Any,
        config: ModelConfig,
    ) -> "BaseForecaster":
        """
        Cold-start training over the current rolling window. Must set
        `self._fitted = True` on success and return `self` for chaining.

        Implementations must respect `config.seed` for any stochastic step.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: Any) -> np.ndarray:
        """Point forecasts as a 1D array aligned with `PreparedInputs.index`
        (flatten any (n_days, 24) output to n_days*24 in index order)."""
        raise NotImplementedError

    @abstractmethod
    def recalibrate(
        self,
        new_data: pd.DataFrame,
        config: ModelConfig,
    ) -> "BaseForecaster":
        """Update the fitted model at a recalibration step (LEAR/LightGBM: cold
        refit on the window; DNN: warm-start fine-tune). Returns `self`."""
        raise NotImplementedError
    # endregion

    # region: optional hooks
    def save(self, path: Path) -> None:
        return None

    def load(self, path: Path) -> "BaseForecaster":
        """
        Restore a previously saved model. Override per family.
        """
        return self
    # endregion

    # region: shared utilities
    def _apply_feature_filter(
        self,
        prep: PreparedInputs,
        season: str | None = None,
    ) -> PreparedInputs:
        """MI top-k pre-filter, driven by the `feature_filter` config block
        (absent/null top_k = no-op). Selection is recomputed when the season
        changes (same cadence as the best-params store) at fit time; predict
        passes season=None and reuses the fitted selection unchanged."""
        cfg = (self.config.params or {}).get("feature_filter") or {}
        top_k = cfg.get("top_k")
        if not top_k:
            return prep

        if season is not None and (
            self._selected_features is None or season != self._filter_season
        ):
            X = prep.X
            if isinstance(X, pd.DataFrame):
                X = X.astype(np.float64).to_numpy()
            self._selected_features = mi_select_features(
                X=X,
                y=np.asarray(prep.y, dtype=np.float64),
                feature_names=prep.feature_names,
                top_k=int(top_k),
                always_keep=tuple(cfg.get("always_keep", ())),
                seed=self.config.seed,
            )
            self._filter_season = season
            LOG.info(
                "%s MI filter (season=%s): kept %d/%d features",
                self.name, season,
                len(self._selected_features), len(prep.feature_names),
            )

        if self._selected_features is None:
            raise RuntimeError(
                "feature_filter enabled but no selection fitted; "
                "predict called before fit."
            )
        return subset_prepared(prep, self._selected_features)

    def _require_fitted(self) -> None:
        """Guard rail for `predict`. Call at the top of every override."""
        if not self._fitted:
            raise RuntimeError(
                f"{self.__class__.__name__}.predict called before fit / "
                "recalibrate. Ensure the model is fitted before predicting."
            )

    @staticmethod
    def _set_seed(seed: int) -> None:
        """
        Centralized seeding.
        """
        import random
        random.seed(seed)
        np.random.seed(seed)
    # endregion
# endregion


def tuning_log_callback(log, n_trials: int):
    """Optuna per-trial callback: streams search progress through `log` (INFO),
    so it reaches the app's live log (Optuna's own handler writes to stderr and
    never propagates to the root logger)."""
    def _cb(study, trial) -> None:
        value = float("nan") if trial.value is None else trial.value
        log.info("  trial %d/%d: val MAE=%.4f (best=%.4f)",
                 trial.number + 1, n_trials, value, study.best_value)
    return _cb


# region: registry (optional convenience)
_REGISTRY: dict[str, type[BaseForecaster]] = {}


def register(name: str):
    """Decorator (`@register("lear")`) so the orchestrator can resolve a model
    family from a config string without hardcoded imports."""
    def _decorator(cls: type[BaseForecaster]) -> type[BaseForecaster]:
        if not issubclass(cls, BaseForecaster):
            raise TypeError(
                f"{cls.__name__} must subclass BaseForecaster to be registered."
            )
        if name in _REGISTRY:
            raise ValueError(f"Model family '{name}' already registered.")
        _REGISTRY[name] = cls
        cls.name = name
        return cls
    return _decorator


def get_forecaster(name: str, config: ModelConfig) -> BaseForecaster:
    """Instantiate a registered forecaster by name."""
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown model family '{name}'. "
            f"Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name](config)
# endregion