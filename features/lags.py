"""
features/lags.py

Builds lag columns for the target and selected actuals.

Optimization note
-----------------
We build all lag columns in a *list of Series* and concat in one shot at
the end. Iteratively assigning `df[name] = df[col].shift(h)` triggers a
BlockManager copy on every assignment, which costs O(n_rows * n_cols^2)
on a wide hourly frame (~50k rows x ~150 cols here). A single concat
along axis=1 is roughly 5-10x faster on this shape — see pandas
performance guide:
https://pandas.pydata.org/docs/user_guide/enhancingperf.html
and the underlying BlockManager discussion:
https://pandas.pydata.org/pdeps/0010-required-pyarrow-dependency.html

Naming convention
-----------------
`<column>_lag_<h>` — flat snake_case, no nested structures. These names
appear directly in LEAR coefficients and LightGBM feature-importance
plots, so they must be stable and self-documenting.
"""

from __future__ import annotations
from typing import Iterable, Mapping
import pandas as pd


# region: public API
def build_lag_features(df: pd.DataFrame, lag_spec: Mapping[str, Iterable[int]]) -> pd.DataFrame:
    """
    Generate lag columns for each (column, lag_hours) pair in `lag_spec`.

    Parameters
    ----------
    df : pd.DataFrame
        Hourly DataFrame indexed on a unique, sorted DatetimeIndex (UTC).
        Must contain every column referenced as a key of `lag_spec`.
    lag_spec : Mapping[str, Iterable[int]]
        Column-name -> iterable of positive integer lag hours.
        Example: ``{"dk1_price": [24, 48, 72, 168], "load_actual": [24]}``.

    Returns
    -------
    pd.DataFrame
        Same index as `df`, one column per (column, lag) pair, named
        ``f"{col}_lag_{h}"``. Does NOT include the original columns —
        the caller concats this with whatever subset of `df` should
        survive into the final feature frame.

    Notes
    -----
    Lag direction follows the EPF convention: `shift(+h)` so the row at
    timestamp `t` carries the value from `t - h hours`. This is the same
    convention as Lago et al. (2021) §4.2 and pandas `Series.shift`
    (https://pandas.pydata.org/docs/reference/api/pandas.Series.shift.html).
    """
    _validate_inputs(df, lag_spec)

    pieces: list[pd.Series] = []
    for col, lags in lag_spec.items():
        base = df[col]
        for h in lags:
            pieces.append(base.shift(h).rename(f"{col}_lag_{h}"))

    if not pieces:
        # Empty spec is legal (e.g. unit tests); return an empty frame
        # aligned to the input index so concat downstream still works.
        return pd.DataFrame(index=df.index)

    return pd.concat(pieces, axis=1, copy=False)
# endregion


# region: internals
def _validate_inputs(df: pd.DataFrame, lag_spec: Mapping[str, Iterable[int]]) -> None:
    """Cheap guards — fail fast with a useful message before doing work."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("build_lag_features requires a DatetimeIndex.")
    if not df.index.is_unique:
        raise ValueError(
            "Non-unique timestamps in input — DST handling must run "
            "upstream (Phase 1 view enforces this)."
        )
    if not df.index.is_monotonic_increasing:
        raise ValueError("Input index must be sorted ascending.")

    missing = [c for c in lag_spec.keys() if c not in df.columns]
    if missing:
        raise KeyError(f"Lag spec references missing columns: {missing}")

    for col, lags in lag_spec.items():
        for h in lags:
            if not isinstance(h, int) or h <= 0:
                raise ValueError(
                    f"Lag hours must be positive integers; got {h!r} for {col!r}."
                )
# endregion