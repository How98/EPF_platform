

# region: imports
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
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