"""
features/build_features.py

Top-level orchestrator for Phase 2. Reads the consolidated DuckDB view
from Phase 1 (`vw_dk1_hourly_features` via `load_feature_frame`),
assembles the engineered feature frame per `configs/features.yaml`,
runs the validation gates, and writes `features_dk1_hourly.parquet`.

Pipeline order (matters for correctness):
    1. Load the view.
    2. Apply per-group fill strategies (BEFORE lagging — ensures lags
       inherit filled values, not propagated NaNs).
    3. Build lag features for the target + selected actuals.
    4. Carry through future-known exogenous (load forecasts, RES
       forecasts, scheduled flows, weather) unchanged.
    5. Carry through calendar passthrough columns.
    6. Trim warm-up rows (first `max_lag` hours have NaN lags).
    7. Run validation gates.

References
----------
- Lag set, future-known discipline, single source of truth: Lago et al.
  (2021) §3.4, §4.2, §3.5.
- Per-group ENTSOE null-fill with weekly cap: Lago et al. (2021) §3.4.
- Filename and column-naming convention follows Phase 1's
  vw_dk1_hourly_features schema after the Step 3-6d cleanup.
"""

from __future__ import annotations

# region: imports
import fnmatch
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml

from features.lags import build_lag_features
from features.validation import run_all_gates

LOG = logging.getLogger(__name__)
# endregion


# region: config dataclasses
@dataclass(frozen=True)
class FillRule:
    """How to fill nulls for a group of columns."""
    method: str                  # "ffill" or "zero"
    max_consecutive_hours: int   # cap on ffill run length

    def __post_init__(self) -> None:
        if self.method not in {"ffill", "zero"}:
            raise ValueError(f"Unknown fill method: {self.method!r}")
        if self.max_consecutive_hours < 0:
            raise ValueError(
                f"max_consecutive_hours must be non-negative; got "
                f"{self.max_consecutive_hours}"
            )


@dataclass(frozen=True)
class FeatureConfig:
    """
    Frozen view of `configs/features.yaml`. Loaded once at the top of
    `build_feature_frame`; passed by value to every helper.
    """
    target_col: str
    index_col: str
    region: str

    start: str
    end: str
    output_path: Path

    price_lags_h: tuple[int, ...]
    load_lags_h: tuple[int, ...]
    gen_lags_h: tuple[int, ...]
    flow_lags_h: tuple[int, ...]

    future_known_load_forecasts: tuple[str, ...]
    future_known_res_forecasts: tuple[str, ...]
    future_known_cross_border: tuple[str, ...]
    future_known_weather: tuple[str, ...]

    actuals_lagged_only: tuple[str, ...]
    load_columns_to_lag: tuple[str, ...]
    gen_columns_to_lag_dk1: tuple[str, ...]
    gen_columns_to_lag_de_lu: tuple[str, ...]
    gen_columns_to_lag_no2: tuple[str, ...]
    flow_columns_to_lag: tuple[str, ...]
    exogenous_lags_h: tuple[int, ...]
    exog_columns_to_lag_dk1: tuple[str, ...]
    exog_columns_to_lag_de_lu: tuple[str, ...]
    exog_columns_to_lag_no2: tuple[str, ...]

    calendar_passthrough: tuple[str, ...]
    weather_source_col: str

    fill_strategies: Mapping[str, FillRule]

    @classmethod
    def from_yaml(cls, path: Path | str) -> "FeatureConfig":
        """Load and freeze a config file. List values become tuples."""
        with open(path, "r", encoding="utf-8") as fh:
            raw: dict[str, Any] = yaml.safe_load(fh)

        def _t(key: str) -> tuple:
            return tuple(raw.get(key, []) or [])

        # Parse fill_strategies into typed FillRule objects keyed on
        # the glob pattern. Frozen mapping via dict literal is fine
        # because dataclass is frozen (no rebinding) — Python doesn't
        # require the inner dict to be hashable.
        fills_raw = raw.get("fill_strategies", {}) or {}
        fills = {
            pattern: FillRule(
                method=spec["method"],
                max_consecutive_hours=int(spec["max_consecutive_hours"]),
            )
            for pattern, spec in fills_raw.items()
        }

        return cls(
            target_col=raw["target_col"],
            index_col=raw["index_col"],
            region=raw["region"],
            start=raw["start"],
            end=raw["end"],
            output_path=Path(raw["output_path"]),
            price_lags_h=_t("price_lags_h"),
            load_lags_h=_t("load_lags_h"),
            gen_lags_h=_t("gen_lags_h"),
            flow_lags_h=_t("flow_lags_h"),
            future_known_load_forecasts=_t("future_known_load_forecasts"),
            future_known_res_forecasts=_t("future_known_res_forecasts"),
            future_known_cross_border=_t("future_known_cross_border"),
            future_known_weather=_t("future_known_weather"),
            actuals_lagged_only=_t("actuals_lagged_only"),
            load_columns_to_lag=_t("load_columns_to_lag"),
            gen_columns_to_lag_dk1=_t("gen_columns_to_lag_dk1"),
            gen_columns_to_lag_de_lu=_t("gen_columns_to_lag_de_lu"),
            gen_columns_to_lag_no2=_t("gen_columns_to_lag_no2"),
            flow_columns_to_lag=_t("flow_columns_to_lag"),
            exogenous_lags_h=_t("exogenous_lags_h"),
            exog_columns_to_lag_dk1=_t("exog_columns_to_lag_dk1"),
            exog_columns_to_lag_de_lu=_t("exog_columns_to_lag_de_lu"),
            exog_columns_to_lag_no2=_t("exog_columns_to_lag_no2"),
            calendar_passthrough=_t("calendar_passthrough"),
            weather_source_col=raw["weather_source_col"],
            fill_strategies=fills,
        )
# endregion


# region: public API
def build_feature_frame(cfg: FeatureConfig) -> pd.DataFrame:
    """
    Build the engineered feature frame end-to-end.

    Returns
    -------
    pd.DataFrame
        Indexed on `timestamp_utc` (tz-aware UTC), one row per hour, no
        duplicates, no leakage, no feature NaNs after warm-up.
    """
    # Lazy import keeps the features package decoupled from the DuckDB
    # layer for unit testing.
    from functions.feature_view import load_feature_frame

    LOG.info("Loading view rows %s..%s", cfg.start, cfg.end)
    base = load_feature_frame(start=cfg.start, end=cfg.end).sort_index()
    LOG.info("Loaded %d rows x %d cols from view", len(base), base.shape[1])

    # 1. Validate the view exposes everything we need
    _check_view_columns(base, cfg)

    # 2. Apply fill strategies BEFORE lagging
    base_filled = _apply_fill_strategies(base, cfg.fill_strategies)

    # 3. Lags
    lag_spec = _assemble_lag_spec(cfg)
    lags_df = build_lag_features(base_filled, lag_spec)

    # 4. Future-known passthrough (filled, no shift)
    future_known_cols = (
        list(cfg.future_known_load_forecasts)
        + list(cfg.future_known_res_forecasts)
        + list(cfg.future_known_cross_border)
        + list(cfg.future_known_weather)
    )
    future_known_df = base_filled[future_known_cols].copy()

    # 5. Calendar + weather source passthrough
    calendar_df = base_filled[list(cfg.calendar_passthrough)].copy()
    weather_src = base_filled[[cfg.weather_source_col]].copy()

    # 6. Target (un-filled — leave any trailing NaNs intact so the no-NaN
    #    gate, which exempts the target, can correctly identify them)
    target = base[[cfg.target_col]].copy()

    # 7. Concat in one shot (axis=1, copy=False per pandas perf guide)
    out = pd.concat(
        [target, lags_df, future_known_df, calendar_df, weather_src],
        axis=1,
        copy=False,
    )

    # 8. Warm-up trim
    max_lag = _max_lag_hours(cfg)
    cutoff = base.index.min() + pd.Timedelta(hours=max_lag)
    out = out.loc[out.index >= cutoff].copy()
    LOG.info("After warm-up trim (%dh): %d rows", max_lag, len(out))

    # 9. Drop rows where any feature column is still NaN.
    feature_cols = [c for c in out.columns if c != cfg.target_col]
    rows_before = len(out)
    out = out.dropna(subset=feature_cols)
    rows_dropped = rows_before - len(out)
    if rows_dropped > 0:
        pct = 100 * rows_dropped / rows_before
        LOG.info(
            "Dropped %d rows (%.1f%%) with NaN feature values; "
            "%d rows remain.",
            rows_dropped, pct, len(out),
        )

    # 10. Validation gates
    run_all_gates(
        out,
        target_col=cfg.target_col,
        actuals_lagged_only=cfg.actuals_lagged_only,
    )

    return out


def load_feature_artifact(path: Path | str | None = None) -> pd.DataFrame:
    """
    Read the pre-built parquet artifact. Used by every model adapter
    in Phase 4 (LEAR, LightGBM, LSTM all start here).
    """
    if path is None:
        path = Path("data/features/features_dk1_hourly.parquet")
    return pd.read_parquet(path, engine="pyarrow")
# endregion


# region: internals
def _assemble_lag_spec(cfg: FeatureConfig) -> dict[str, tuple[int, ...]]:
    """
    Map column -> lag-hours tuple. Three actuals pools (load, generation,
    flows) carry the lagged-only EPF tradition (Lago et al. 2021 §4.2).
    Three exogenous pools (DK1, DE-LU, NO2 future-known forecasts) add
    the parameter-rich LEAR exogenous lag block (Lago §4.2 — D-1/D-7;
    extended to include D-2 per Ziel & Weron 2018 §3).
    """
    spec: dict[str, tuple[int, ...]] = {cfg.target_col: cfg.price_lags_h}

    # Actuals (lagged-only — no leakage)
    for col in cfg.load_columns_to_lag:
        spec[col] = cfg.load_lags_h
    for col in cfg.gen_columns_to_lag_dk1:
        spec[col] = cfg.gen_lags_h
    for col in cfg.gen_columns_to_lag_de_lu:
        spec[col] = cfg.gen_lags_h
    for col in cfg.gen_columns_to_lag_no2:
        spec[col] = cfg.gen_lags_h
    for col in cfg.flow_columns_to_lag:
        spec[col] = cfg.flow_lags_h

    # Future-known exogenous (also passed through at-hour; lagged)
    for col in cfg.exog_columns_to_lag_dk1:
        spec[col] = cfg.exogenous_lags_h
    for col in cfg.exog_columns_to_lag_de_lu:
        spec[col] = cfg.exogenous_lags_h
    for col in cfg.exog_columns_to_lag_no2:
        spec[col] = cfg.exogenous_lags_h

    return spec


def _max_lag_hours(cfg: FeatureConfig) -> int:
    pools = (
        cfg.price_lags_h,
        cfg.load_lags_h,
        cfg.gen_lags_h,
        cfg.flow_lags_h,
        cfg.exogenous_lags_h,
    )
    return max((max(p) for p in pools if p), default=0)


def _check_view_columns(base: pd.DataFrame, cfg: FeatureConfig) -> None:
    """Fail fast if the view is missing any column the config references."""
    needed = (
        [cfg.target_col, cfg.weather_source_col]
        + list(cfg.future_known_load_forecasts)
        + list(cfg.future_known_res_forecasts)
        + list(cfg.future_known_cross_border)
        + list(cfg.future_known_weather)
        + list(cfg.calendar_passthrough)
        + list(cfg.load_columns_to_lag)
        + list(cfg.gen_columns_to_lag_dk1)
        + list(cfg.gen_columns_to_lag_de_lu)
        + list(cfg.gen_columns_to_lag_no2)
        + list(cfg.flow_columns_to_lag)
        + list(cfg.exog_columns_to_lag_dk1)
        + list(cfg.exog_columns_to_lag_de_lu)
        + list(cfg.exog_columns_to_lag_no2)
    )
    missing = sorted(set(needed) - set(base.columns))
    if missing:
        raise KeyError(
            "Phase 1 view (vw_dk1_hourly_features) is missing columns "
            f"referenced by features.yaml: {missing}"
        )


def _apply_fill_strategies(
    df: pd.DataFrame,
    strategies: Mapping[str, FillRule],
) -> pd.DataFrame:
    """
    Apply per-group fill rules. Patterns are matched against column
    names with `fnmatch`; first matching rule wins (stable order from
    YAML). Columns matched by no pattern are left untouched.

    Forward-fill is bounded: a run of NaNs longer than the cap stays
    NaN. This prevents fabricating data across multi-week publication
    absences (Lago et al. 2021 §3.4).
    """
    out = df.copy()
    matched_cols: dict[str, FillRule] = {}

    for pattern, rule in strategies.items():
        for col in out.columns:
            if col in matched_cols:
                continue  # first-match-wins
            if fnmatch.fnmatchcase(col, pattern):
                matched_cols[col] = rule

    if not matched_cols:
        LOG.warning("No columns matched any fill strategy.")
        return out

    LOG.info("Applying fill strategies to %d columns", len(matched_cols))

    # Group columns by rule for vectorized application
    by_rule: dict[FillRule, list[str]] = {}
    for col, rule in matched_cols.items():
        by_rule.setdefault(rule, []).append(col)

    for rule, cols in by_rule.items():
        if rule.method == "zero":
            out[cols] = out[cols].fillna(0)
        elif rule.method == "ffill":
            out[cols] = out[cols].ffill(limit=rule.max_consecutive_hours)
        # else: validated in FillRule.__post_init__

    return out
# endregion