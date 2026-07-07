"""Calendar features from the DatetimeIndex, stored as raw ints/bools —
per-model encoding belongs in each model's `prepare_inputs`. Holidays via
`python-holidays`; DST read from the index timezone, not heuristically."""

from __future__ import annotations
from typing import Mapping
import pandas as pd
try:
    import holidays as _holidays
except ImportError as exc:  # pragma: no cover - environment guard
    raise ImportError(
        "The 'holidays' package is required for calendar features. "
        "Install with: pip install holidays"
    ) from exc


# region: public API
def build_calendar_features(index: pd.DatetimeIndex, cfg: Mapping[str, bool], country: str = "DK") -> pd.DataFrame:
    """Calendar-feature DataFrame aligned to a tz-aware `index`. `cfg` toggles
    hour_of_day / day_of_week / month / iso_week / is_holiday / is_dst;
    `country` feeds `holidays.country_holidays`."""
    if index.tz is None:
        raise ValueError(
            "Calendar features require a tz-aware index (UTC). "
            "Got naive index — fix upstream in feature_view.load_feature_frame."
        )

    # Convert to local (Europe/Copenhagen) for hour_of_day / day_of_week —
    # market participants bid in local time, so seasonality is local.
    # Source: Lago et al. (2021) §3.4 uses local-time hour-of-day dummies.
    local = index.tz_convert("Europe/Copenhagen")

    out: dict[str, pd.Series] = {}

    if cfg.get("hour_of_day", False):
        out["hour_of_day"] = pd.Series(local.hour, index=index, dtype="int8")
    if cfg.get("day_of_week", False):
        out["day_of_week"] = pd.Series(local.dayofweek, index=index, dtype="int8")
    if cfg.get("month", False):
        out["month"] = pd.Series(local.month, index=index, dtype="int8")
    if cfg.get("iso_week", False):
        out["iso_week"] = pd.Series(local.isocalendar().week.values, index=index, dtype="int8")

    if cfg.get("is_holiday", False):
        years = range(local.year.min(), local.year.max() + 1)
        cal = _holidays.country_holidays(country, years=years)
        # `local.normalize()` strips hour to compare against date keys
        flags = pd.Series(local.normalize().date, index=index).isin(cal)
        out["is_holiday"] = flags.astype("bool")

    if cfg.get("is_dst", False):
        # `dst()` returns a non-zero timedelta during CEST.
        out["is_dst"] = pd.Series(
            [bool(ts.dst()) for ts in local], index=index, dtype="bool"
        )

    return pd.DataFrame(out, index=index)
# endregion