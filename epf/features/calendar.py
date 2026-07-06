"""
features/calendar.py

Calendar features derived from the DatetimeIndex.

Stored as raw integers (and one bool for is_holiday / is_dst). Encoding
choices — one-hot for LEAR, native categorical for LightGBM, embedding
or one-hot for LSTM — belong to each model's `prepare_inputs`, not here.

Sources
-------
- Danish public holiday calendar via `python-holidays` (covers Store
  Bededag abolition from 2024 correctly):
  https://python-holidays.readthedocs.io/en/latest/
- DST in Denmark follows EU Directive 2000/84/EC; CET/CEST transitions
  are read from the index timezone, not heuristically.
"""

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
    """
    Build a calendar-feature DataFrame aligned to `index`.

    Parameters
    ----------
    index : pd.DatetimeIndex
        UTC-localized hourly index from the consolidated feature view.
        Must be tz-aware so DST detection is unambiguous.
    cfg : Mapping[str, bool]
        Switches under the `calendar:` block of `features.yaml`. Any key
        set to False is omitted from the output.
        Recognized keys: hour_of_day, day_of_week, month, iso_week,
        is_holiday, is_dst.
    country : str
        Country code for the holidays calendar (default "DK"). Passed to
        `holidays.country_holidays`.

    Returns
    -------
    pd.DataFrame
        Index identical to `index`. Integer columns where applicable;
        is_holiday / is_dst are bool.
    """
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