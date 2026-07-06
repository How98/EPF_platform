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

Naming convention
-----------------
`<column>_lag_<h>` — flat snake_case, no nested structures. These names
appear directly in LEAR coefficients and LightGBM feature-importance
plots, so they must be stable and self-documenting.

Gap-safety
----------
Lag construction uses **timestamp-aware** lookup, NOT positional shift.
Per Lago et al. (2021) §3.1 and the Phase 3 §7.2 leakage discipline,
`Series.shift(h)` shifts by `h` *rows*; on a frame with any missing
hours upstream, this no longer corresponds to `h` *clock hours* and
silently produces misaligned lag values. We use index arithmetic
instead so that missing source hours produce explicit NaN rather than
silent misalignment, and `dropna(subset=feature_cols)` downstream then
correctly removes the affected rows.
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
        Hourly DataFrame indexed on a unique, sorted, tz-aware UTC
        DatetimeIndex. Must contain every column referenced as a key
        of `lag_spec`. The index need NOT be a perfectly dense hourly
        grid — gaps are tolerated and propagate as NaN in the output
        lag columns at affected rows.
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
    Lag direction follows the EPF convention: the row at timestamp `t`
    carries the value from `t - h hours` (Lago et al. 2021 §4.2).
    Implementation uses index-based reindex rather than positional
    `shift(+h)` so that gaps in the source index do not silently
    misalign lag values — this is the same gap-safety principle as
    `evaluation/benchmarks.py:naive_last_week`.
    """
    _validate_inputs(df, lag_spec)

    pieces: list[pd.Series] = []
    for col, lags in lag_spec.items():
        base = df[col]
        for h in lags:
            lookup_idx = df.index - pd.Timedelta(hours=h)
            lagged = (
                base.reindex(lookup_idx)
                    .set_axis(df.index)
                    .rename(f"{col}_lag_{h}")
            )
            pieces.append(lagged)

    if not pieces:
        # Empty spec is legal (e.g. unit tests); return an empty frame
        return pd.DataFrame(index=df.index)
    return pd.concat(pieces, axis=1, copy=False)
# endregion


# region: internals
def _validate_inputs(df: pd.DataFrame, lag_spec: Mapping[str, Iterable[int]]) -> None:
    """Cheap guards — fail fast with a useful message before doing work."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("build_lag_features requires a DatetimeIndex.")
    if df.index.tz is None:
        raise ValueError(
            "build_lag_features requires a tz-aware index (expected UTC). "
            "Naive timestamps cannot be safely subtracted from with Timedelta."
        )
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