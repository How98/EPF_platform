"""Assertion gates run before the feature artifact is written; a failed gate
aborts the build so no model ever trains on a broken artifact (Lago et al. 2021)."""

from __future__ import annotations


from typing import Iterable
import pandas as pd

# region: public API
def assert_index_is_unique(df: pd.DataFrame) -> None:
    """No duplicate timestamps. DST collapses must be handled upstream."""
    if not df.index.is_unique:
        dupes = df.index[df.index.duplicated()].unique()
        raise AssertionError(
            f"Non-unique timestamps in feature frame ({len(dupes)} dupes). "
            f"First few: {list(dupes[:5])}"
        )


def assert_index_is_continuous(df: pd.DataFrame, freq: str = "h") -> None:
    """Every hour between min and max is present."""
    expected = pd.date_range(df.index.min(), df.index.max(), freq=freq, tz=df.index.tz)
    gaps = expected.difference(df.index)
    if len(gaps) > 0:
        raise AssertionError(
            f"Feature frame has {len(gaps)} missing hours. "
            f"First few gaps: {list(gaps[:5])}"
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
    """
    After the warm-up trim, no feature column may contain NaNs. The
    target column is exempt because the most recent rows may legitimately
    lack a settled price (gate has not yet closed).
    """
    feature_cols = [c for c in df.columns if c != target_col]
    nan_counts = df[feature_cols].isna().sum()
    bad = nan_counts[nan_counts > 0]
    if not bad.empty:
        raise AssertionError(
            f"NaNs remain in {len(bad)} feature columns after warm-up trim:\n"
            f"{bad.to_string()}"
        )


def assert_row_count_matches_range(df: pd.DataFrame) -> None:
    """Sanity: row count == hours between first and last index inclusive."""
    expected = int(
        (df.index.max() - df.index.min()) / pd.Timedelta("1h")
    ) + 1
    if len(df) != expected:
        raise AssertionError(
            f"Row-count mismatch: got {len(df)}, expected {expected} hours "
            f"between {df.index.min()} and {df.index.max()}."
        )


def run_all_gates(df: pd.DataFrame, target_col: str, actuals_lagged_only: Iterable[str]) -> None:
    """Run every gate in order; first failure raises. Continuity/row-count gates
    are deliberately excluded — genuine ENTSO-E publication gaps would fail them
    on valid data (drop, don't impute: Lago et al. 2021 §3.1)."""
    assert_index_is_unique(df)
    assert_no_leakage(df, actuals_lagged_only, target_col)
    assert_no_feature_nans(df, target_col)
# endregion