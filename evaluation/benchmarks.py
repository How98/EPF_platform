from __future__ import annotations
import numpy as np
import pandas as pd

NAIVE_LAG_HOURS: int = 168  # one week; canonical EPF naive 



# region: core function
def naive_last_week(target: pd.Series, test_idx: pd.DatetimeIndex) -> pd.Series:
    """
    Produce naive last-week-this-hour forecasts for every timestamp in
    `test_idx`.
    """
    _validate_inputs(target, test_idx)

    # Vectorised lookup: build the lookup index once, then reindex.
    lookup_idx = test_idx - pd.Timedelta(hours=NAIVE_LAG_HOURS)
    naive_values = target.reindex(lookup_idx).to_numpy()

    return pd.Series(naive_values, index=test_idx, name=f"{target.name}_naive_lag{NAIVE_LAG_HOURS}h"
            if target.name is not None
            else f"naive_lag{NAIVE_LAG_HOURS}h",
        )
# endregion


# region: ModelProtocol adapter
class NaiveLastWeekModel:
    """
    Thin adapter wrapping `naive_last_week` in the `ModelProtocol`
    interface expected by the runner. This allows us to treat the naive benchmark
    as a first-class model, putting it on equal footing with more sophisticated
    baselines and custom user models in the evaluation pipeline.
    """
    name: str = "naive_last_week"

    def __init__(self) -> None:
        self._target: pd.Series | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "NaiveLastWeekModel":
        """
        Cache the training-window target. `X` is ignored — the naive
        benchmark is purely autoregressive on the target.
        """
        if not isinstance(y, pd.Series):
            raise TypeError(
                f"NaiveLastWeekModel.fit expects y as pd.Series; "
                f"got {type(y).__name__}."
            )
        self._target = y.copy()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Produce naive forecasts for the test index supplied via `X`.

        The runner passes the test feature matrix; we use only its
        index. Returning ndarray (not Series) matches the protocol
        contract — index reattachment happens in the runner.
        """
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
# endregion


# region: validation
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
# endregion