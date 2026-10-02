"""Assertion gates run before the feature artifact is written; a failed gate
aborts the build so no model ever trains on a broken artifact (Lago et al. 2021)."""

from __future__ import annotations

from typing import Iterable, Mapping
import pandas as pd


def assert_index_is_unique(df: pd.DataFrame) -> None:
    """No duplicate timestamps. DST collapses must be handled upstream."""
    if not df.index.is_unique:
        dupes = df.index[df.index.duplicated()].unique()
        raise AssertionError(
            f"Non-unique timestamps in feature frame ({len(dupes)} dupes). "
            f"First few: {list(dupes[:5])}"
        )


def assert_no_leakage(df: pd.DataFrame, actuals_lagged_only: Iterable[str], target_col: str) -> None:
    """The most important gate: `actuals_lagged_only` columns may only appear
    lagged as features (un-lagged actuals = leakage, the dominant EPF bug per
    Lago et al. 2021 §3.5). The un-lagged target is exempt — it is y, not a feature."""
    forbidden = set(actuals_lagged_only) - {target_col}
    leaked = sorted(forbidden & set(df.columns))
    if leaked:
        raise AssertionError(
            f"Leakage guard failed: actuals appear un-lagged in features: {leaked}. "
            "Either lag them or drop them from the output frame."
        )


def assert_no_feature_nans(df: pd.DataFrame, target_col: str) -> None:
    """The target is exempt: the most recent rows may legitimately lack a
    settled price (the day-ahead gate has not closed yet)."""
    feature_cols = [c for c in df.columns if c != target_col]
    nan_counts = df[feature_cols].isna().sum()
    bad = nan_counts[nan_counts > 0]
    if not bad.empty:
        raise AssertionError(
            f"NaNs remain in {len(bad)} feature columns after warm-up trim:\n"
            f"{bad.to_string()}"
        )


def assert_lead_time_admissible(realized: Mapping[str, tuple[int, Iterable[int]]],
                                lead_time_min: int, step_min: int = 15) -> None:
    """The T−h profile of an intraday target: {source: (publication delay min,
    lags in steps)}. Issued h minutes before quarter t opens at T, the forecast
    sees quarter t−k only if it closed (T − (k−1)·step) and was published by
    T − h: (k−1)·step ≥ delay + h, i.e. k·step ≥ step + delay + h."""
    bad = {src: [k for k in lags if k * step_min < step_min + delay + lead_time_min]
           for src, (delay, lags) in realized.items()}
    bad = {src: ks for src, ks in bad.items() if ks}
    if bad:
        raise AssertionError(
            f"Lags not yet published {lead_time_min} min before delivery: {bad}. "
            f"Each lag k needs k*{step_min} >= {step_min} + publication delay + lead time.")


def run_all_gates(df: pd.DataFrame, target_col: str, actuals_lagged_only: Iterable[str]) -> None:
    """Run every gate in order; first failure raises. No continuity/row-count
    gate: genuine ENTSO-E publication gaps would fail it on valid data
    (drop, don't impute — Lago et al. 2021 §3.1)."""
    assert_index_is_unique(df)
    assert_no_leakage(df, actuals_lagged_only, target_col)
    assert_no_feature_nans(df, target_col)
