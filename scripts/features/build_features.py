"""
features/build_features.py

Top-level orchestrator for Phase 2. Reads the consolidated DuckDB view
from Phase 1 (`vw_dk1_hourly_features` via `load_feature_frame`), assembles
the engineered feature frame per `configs/features.yaml`, runs the
validation gates, and writes `features_dk1_hourly.parquet`.

This module is import-clean — no I/O at import time. The CLI lives in
`scripts/build_features.py`.

References
----------
- Lag set {24, 48, 72, 168} and at-hour exogenous: Lago et al. (2021)
  §3.4, §4.2; Ziel & Weron (2018) §3.
- Future-known leakage discipline: Lago et al. (2021) §3.5.
- Single-source-of-truth feature pipeline across compared models:
  Lago et al. (2021) §3, §5.
"""

from __future__ import annotations

# region: imports
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml  # type: ignore[import-not-found]

from features.calendar import build_calendar_features
from features.lags import build_lag_features
from features.validation import run_all_gates
# endregion


# region: config dataclass
@dataclass(frozen=True)
class FeatureConfig:
    """
    Frozen view of `configs/features.yaml`. Loaded once at the top of
    `build_feature_frame`; passed by value to every helper.

    Frozen because once a build starts, the config cannot mutate — this
    is what makes the artifact reproducible (Lago et al. 2021, §3,
    reproducibility envelope).
    """
    target_col: str
    index_col: str
    region: str

    price_lags_h: tuple[int, ...]
    load_lags_h: tuple[int, ...]
    res_lags_h: tuple[int, ...]

    future_known_exog: tuple[str, ...]
    weather_features_at_hour: tuple[str, ...]
    actuals_lagged_only: tuple[str, ...]

    cross_border_at_hour: tuple[str, ...]
    cross_border_lagged_only: tuple[str, ...]
    cross_border_lags_h: tuple[int, ...]

    calendar: Mapping[str, bool]

    weather_actuals_cutoff: str
    start: str
    end: str | None
    output_path: Path

    @classmethod
    def from_yaml(cls, path: Path | str) -> "FeatureConfig":
        """Load and freeze a config file. List values become tuples."""
        with open(path, "r", encoding="utf-8") as fh:
            raw: dict[str, Any] = yaml.safe_load(fh)

        def _tuple(key: str) -> tuple:
            return tuple(raw.get(key, []) or [])

        return cls(
            target_col=raw["target_col"],
            index_col=raw["index_col"],
            region=raw["region"],
            price_lags_h=_tuple("price_lags_h"),
            load_lags_h=_tuple("load_lags_h"),
            res_lags_h=_tuple("res_lags_h"),
            future_known_exog=_tuple("future_known_exog"),
            weather_features_at_hour=_tuple("weather_features_at_hour"),
            actuals_lagged_only=_tuple("actuals_lagged_only"),
            cross_border_at_hour=_tuple("cross_border_at_hour"),
            cross_border_lagged_only=_tuple("cross_border_lagged_only"),
            cross_border_lags_h=_tuple("cross_border_lags_h"),
            calendar=dict(raw.get("calendar", {})),
            weather_actuals_cutoff=raw["weather_actuals_cutoff"],
            start=raw["start"],
            end=raw.get("end"),
            output_path=Path(raw["output_path"]),
        )
# endregion


# region: public API
def build_feature_frame(cfg: FeatureConfig) -> pd.DataFrame:
    """
    Build the engineered feature frame end-to-end.

    Steps
    -----
    1. Load the consolidated DuckDB view via `functions.feature_view`.
    2. Build lag features for target + exogenous actuals.
    3. Build calendar features from the index.
    4. Carry through future-known exogenous (load/wind/solar forecasts),
       weather features at the forecast hour, NTC, and scheduled flows.
    5. Add a `weather_source` flag for the ERA5 / Open-Meteo split.
    6. Trim the warm-up rows (first `max_lag` hours have NaN lags).
    7. Run validation gates.

    Returns
    -------
    pd.DataFrame
        Indexed on `timestamp_utc` (tz-aware UTC), one row per hour, no
        duplicates, no leakage, no feature NaNs after warm-up.
    """
    # Lazy import keeps the features package decoupled from the DuckDB
    # layer for unit testing — tests can monkeypatch `load_feature_frame`
    # to return a synthetic frame.
    from functions.feature_view import load_feature_frame

    base = load_feature_frame(start=cfg.start, end=cfg.end)
    base = base.sort_index()

    # --- 2. Lags ----------------------------------------------------------
    lag_spec = _assemble_lag_spec(cfg)
    lags_df = build_lag_features(base, lag_spec)

    # --- 3. Calendar ------------------------------------------------------
    cal_df = build_calendar_features(base.index, cfg.calendar)

    # --- 4. At-hour columns (no shift) -----------------------------------
    at_hour_cols = (
        list(cfg.future_known_exog)
        + list(cfg.weather_features_at_hour)
        + list(cfg.cross_border_at_hour)
    )
    _check_columns_present(base, at_hour_cols, role="at-hour exogenous")
    at_hour_df = base[at_hour_cols].copy()

    # --- 5. Target + weather source flag ---------------------------------
    target = base[[cfg.target_col]].copy()
    weather_src = pd.Series(
        pd.NA, index=base.index, dtype="string", name="weather_source"
    )
    cutoff = pd.Timestamp(cfg.weather_actuals_cutoff, tz="UTC")
    weather_src.loc[base.index < cutoff] = "era5"
    weather_src.loc[base.index >= cutoff] = "open_meteo"

    # --- 6. Assemble ------------------------------------------------------
    out = pd.concat(
        [target, lags_df, at_hour_df, cal_df, weather_src.to_frame()],
        axis=1,
        copy=False,
    )

    # --- 7. Warm-up trim --------------------------------------------------
    max_lag = _max_lag_hours(cfg)
    cutoff_warmup = base.index.min() + pd.Timedelta(hours=max_lag)
    out = out.loc[out.index >= cutoff_warmup].copy()

    # --- 8. Validation gates ---------------------------------------------
    run_all_gates(
        out,
        target_col=cfg.target_col,
        actuals_lagged_only=cfg.actuals_lagged_only + cfg.cross_border_lagged_only,
    )

    return out


def load_feature_artifact(path: Path | str | None = None) -> pd.DataFrame:
    """
    Read the pre-built parquet artifact. Used by every model adapter
    in Phase 4 (LEAR, LightGBM, LSTM all start here).

    Default path matches `configs/features.yaml::output_path`.
    """
    if path is None:
        path = Path("data/features/features_dk1_hourly.parquet")
    return pd.read_parquet(path, engine="pyarrow")
# endregion


# region: internals
def _assemble_lag_spec(cfg: FeatureConfig) -> dict[str, tuple[int, ...]]:
    """
    Map config columns -> lag tuples. The mapping is explicit rather than
    implicit so a reviewer can check exactly which columns get lagged
    against which set of hours, without chasing config inheritance.
    """
    spec: dict[str, tuple[int, ...]] = {
        cfg.target_col: cfg.price_lags_h,
        "load_actual": cfg.load_lags_h,
        "wind_generation_actual": cfg.res_lags_h,
        "solar_generation_actual": cfg.res_lags_h,
    }
    for col in cfg.cross_border_lagged_only:
        spec[col] = cfg.cross_border_lags_h
    return spec


def _max_lag_hours(cfg: FeatureConfig) -> int:
    """Largest lag across all groups — defines the warm-up trim length."""
    pools = (
        cfg.price_lags_h,
        cfg.load_lags_h,
        cfg.res_lags_h,
        cfg.cross_border_lags_h,
    )
    return max((max(p) for p in pools if p), default=0)


def _check_columns_present(
    df: pd.DataFrame, cols: list[str], role: str
) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"Phase 1 view is missing {role} columns: {missing}. "
            "Update functions/feature_view.py before rebuilding features."
        )
# endregion