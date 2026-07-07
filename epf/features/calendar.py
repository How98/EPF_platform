"""Calendar features from a tz-aware DatetimeIndex, computed in the market's
local timezone (participants bid in local time — Lago et al. 2021 §3.4). Raw
ints/bools; per-model encoding belongs in each model's `prepare_inputs`."""

from __future__ import annotations

import pandas as pd

try:
    import holidays as _holidays
except ImportError as exc:  # pragma: no cover - environment guard
    raise ImportError(
        "The 'holidays' package is required for calendar features. "
        "Install with: pip install holidays"
    ) from exc


def build_calendar_features(index: pd.DatetimeIndex, country: str, tz: str) -> pd.DataFrame:
    """hour_of_day / day_of_week / month / iso_week / is_holiday / is_dst,
    aligned to `index`; `country` and `tz` come from the region's view config."""
    if index.tz is None:
        raise ValueError("Calendar features require a tz-aware (UTC) index.")
    if index.empty:
        return pd.DataFrame(index=index)

    local = index.tz_convert(tz)
    cal = _holidays.country_holidays(
        country, years=range(local.year.min(), local.year.max() + 1))
    return pd.DataFrame({
        "hour_of_day": pd.Series(local.hour, index=index, dtype="int8"),
        "day_of_week": pd.Series(local.dayofweek, index=index, dtype="int8"),  # Mon=0
        "month": pd.Series(local.month, index=index, dtype="int8"),
        "iso_week": pd.Series(local.isocalendar().week.values, index=index, dtype="int8"),
        "is_holiday": pd.Series(local.normalize().date, index=index).isin(cal).astype("bool"),
        "is_dst": pd.Series([bool(ts.dst()) for ts in local], index=index, dtype="bool"),
    }, index=index)
