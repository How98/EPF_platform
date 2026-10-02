"""Lag columns (`<column>_lag_<h>`) for the target and selected actuals.

Gap-safety: lags use timestamp-aware reindex, NOT positional shift(h) —
with missing hours, shift misaligns silently; reindex yields explicit NaN.
Perf: columns collected in a list and concat'd once (avoids per-assignment
BlockManager copies, ~5-10x faster on this shape).
"""

from __future__ import annotations
from typing import Iterable, Mapping
import pandas as pd


def build_lag_features(df: pd.DataFrame, lag_spec: Mapping[str, Iterable[int]],
                       step: pd.Timedelta = pd.Timedelta(hours=1),
                       suffix: str = "") -> pd.DataFrame:
    """One column per (column, lag) pair in `lag_spec` ({col: [lags in steps]}),
    named `{col}_lag_{h}{suffix}`; row at t carries the value from t - h*step
    (hours by default; the imbalance artifact uses 15-minute steps, suffix "q").
    Original columns are not included. Index gaps propagate as NaN (reindex, not shift)."""
    _validate_inputs(df, lag_spec)

    pieces: list[pd.Series] = []
    for col, lags in lag_spec.items():
        base = df[col]
        for h in lags:
            lookup_idx = df.index - h * step
            lagged = (
                base.reindex(lookup_idx)
                    .set_axis(df.index)
                    .rename(f"{col}_lag_{h}{suffix}")
            )
            pieces.append(lagged)

    if not pieces:
        # Empty spec is legal (e.g. unit tests); return an empty frame
        return pd.DataFrame(index=df.index)
    return pd.concat(pieces, axis=1, copy=False)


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
            "upstream (the feature view enforces this)."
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
