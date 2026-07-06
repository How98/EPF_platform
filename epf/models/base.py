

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
    """
    Immutable per-experiment configuration loaded from a YAML/TOML file in
    configs/. Frozen to enforce reproducibility — once a run starts, the
    config cannot mutate.

    The params mapping holds model-family-specific hyperparameters
    (e.g. LASSO alpha grid, LightGBM num_leaves, LSTM hidden size). Keep
    cross-cutting fields (seed, recalibration cadence, feature lag spec)
    as first-class attributes; everything else goes in `params`.
    """
    name: str
    seed: int = 42
    target_col: str = "dk1_price"
    recalibration_freq: str = "W" # pandas offset alias (e.g. 'W' for weekly, 'MS' for monthly start)
    train_window_years: int = 3
    feature_config_path: Path = field(
        default_factory=lambda: Path("configs/features.yaml")
    )
    artifact_dir: Path = field(
        default_factory=lambda: Path("results/artifacts")
    )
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
    """
    Abstract contract every model family must implement.

    Lifecycle inside the walk-forward harness:

        for train_window, calib_day, test_day in harness:
            train_inputs = model.prepare_inputs(feature_df_train, config)
            model.fit(train_inputs.X, train_inputs.y, config)
            # ... walk forward ...
            if recalibration_due(calib_day):
                model.recalibrate(new_data, config)
            test_inputs = model.prepare_inputs(feature_df_test, config)
            y_pred = model.predict(test_inputs.X)

    Subclasses set `self._fitted = True` inside `fit` / `recalibrate` and
    check `self._require_fitted()` at the top of `predict`.

    Notes on the contract
    ---------------------
    1. `prepare_inputs` is the ONLY place a model is allowed to reshape the
       shared feature artifact (`features_dk1_hourly.parquet`). This
       guarantees LEAR, LightGBM, and LSTM consume identical underlying
       features (Lago et al. 2021, §3 — single source of truth).

    2. `fit` trains from cold; `recalibrate` updates an already-fitted model
       with new data. For LEAR / LightGBM, `recalibrate` will typically
       call `fit` on the new rolling window. For LSTM, `recalibrate`
       warm-starts from the previous month's weights and fine-tunes for a
       few epochs (Lago et al. 2021, §4.3).

    3. No method may read from disk except via paths supplied through the
       config. No method may write outside `config.artifact_dir`. The
       evaluation harness owns all I/O of forecasts.
    """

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
        """
        Reshape the shared feature DataFrame into the structure this model
        family expects.

        Parameters
        ----------
        feature_df : pd.DataFrame
            Output of `load_feature_frame(start, end)` — hourly DK1 panel
            indexed on `timestamp_utc`, including the target column and
            all engineered features.
        config : ModelConfig
            Active run config; same instance passed to `fit`.

        Returns
        -------
        PreparedInputs
            See class docstring for shape conventions per family.
        """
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
        """
        Produce point forecasts. Returns a 1D array aligned with the input's
        forecast-origin / target-timestamp index. The harness reattaches
        the index from the matching `PreparedInputs.index`.

        For 24-hour day-ahead forecasts, return one value per target hour
        (i.e. flatten any (n_days, 24) decoder output to length n_days*24
        in the same order as `PreparedInputs.index`).
        """
        raise NotImplementedError

    @abstractmethod
    def recalibrate(
        self,
        new_data: pd.DataFrame,
        config: ModelConfig,
    ) -> "BaseForecaster":
        """
        Update the fitted model with newly available data at the current
        recalibration step.

        Default semantics by family:
        - LEAR / LightGBM: refit from cold on the rolling window.
        - LSTM: warm-start from current weights; fine-tune a few epochs
          on the latest month per Lago et al. (2021), §4.3.

        Must return `self` for chaining and keep `self._fitted = True`.
        """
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


# region: registry (optional convenience)
_REGISTRY: dict[str, type[BaseForecaster]] = {}


def register(name: str):
    """
    Decorator for registering concrete subclasses so the experiment
    orchestrator (`experiments/run_all.py`) can resolve a model family
    from a config string without hardcoded imports.

    Example
    -------
        @register("lear")
        class LEARForecaster(BaseForecaster):
            ...
    """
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