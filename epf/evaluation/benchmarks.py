"""The rMAE denominator: last week, same hour."""

from __future__ import annotations
import numpy as np
import pandas as pd

from epf.models.base import ModelConfig, register

NAIVE_LAG_HOURS: int = 168  # one week; the canonical EPF naive benchmark


def naive_last_week(target: pd.Series, test_idx: pd.DatetimeIndex) -> pd.Series:
    """Naive last-week-this-hour forecast for every timestamp in `test_idx`."""
    _validate_inputs(target, test_idx)

    # Vectorised lookup: build the lookup index once, then reindex.
    lookup_idx = test_idx - pd.Timedelta(hours=NAIVE_LAG_HOURS)
    naive_values = target.reindex(lookup_idx).to_numpy()

    return pd.Series(naive_values, index=test_idx)


@register("naive_last_week")
class NaiveLastWeekModel:
    """The naive benchmark as a first-class model, so it runs through the same
    harness as every other family. Not a BaseForecaster: it has no features to
    prepare and nothing to tune."""
    name: str = "naive_last_week"

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config
        self._target: pd.Series | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "NaiveLastWeekModel":
        """Cache the training-window target. `X` is ignored — the benchmark is
        purely autoregressive on the target."""
        if not isinstance(y, pd.Series):
            raise TypeError(
                f"NaiveLastWeekModel.fit expects y as pd.Series; "
                f"got {type(y).__name__}."
            )
        self._target = y.copy()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Naive forecasts for the index of `X` (only its index is used).
        Returns an ndarray; the runner reattaches the index."""
        if self._target is None:
            raise RuntimeError(
                "NaiveLastWeekModel.predict called before fit()."
            )
        if not isinstance(X.index, pd.DatetimeIndex):
            raise TypeError(
                f"NaiveLastWeekModel.predict expects DatetimeIndex on X; "
                f"got {type(X.index).__name__}."
            )
        return naive_last_week(self._target, X.index).to_numpy()


def _validate_inputs(target: pd.Series, test_idx: pd.DatetimeIndex) -> None:
    """Fail fast with informative messages on malformed inputs."""
    if not isinstance(target.index, pd.DatetimeIndex):
        raise ValueError(
            f"target must have a DatetimeIndex; got {type(target.index).__name__}."
        )
    if target.index.tz is None:
        raise ValueError("target index must be tz-aware (expected UTC).")
    if test_idx.tz is None:
        raise ValueError("test_idx must be tz-aware (expected UTC).")
    if len(test_idx) == 0:
        raise ValueError("test_idx is empty.")

    #the first test timestamp must be at least 168h after
    earliest_required = test_idx.min() - pd.Timedelta(hours=NAIVE_LAG_HOURS)
    if target.index.min() > earliest_required:
        raise ValueError(
            f"target series starts at {target.index.min()}, but the "
            f"naive benchmark requires data back to "
            f"{earliest_required} (test_idx.min() - {NAIVE_LAG_HOURS}h)."
        )
