"""Feature-frame orchestrator: reads the DuckDB feature view, applies fills
(before lagging, so lags inherit filled values), builds lags, carries through
future-known exogenous + calendar columns, trims warm-up rows, runs validation
gates, and writes the parquet artifact. Lag/exogenous discipline: Lago et al. (2021).
"""

from __future__ import annotations

import fnmatch
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml

from epf.features.lags import build_lag_features
from epf.features.validation import run_all_gates

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class FillRule:
    """How to fill nulls for a group of columns."""
    method: str                  # "ffill" or "zero"
    max_consecutive_hours: int   # cap on ffill run length
    # Hours the fill may run PAST the last real observation. 0 (the default, and
    # the rule for every measured series) means never: see the trailing mask in
    # _apply_fill_strategies. Only a step-constant series may opt out — a daily
    # settlement price holds until the next settle, so carrying it is reading the
    # series correctly, not inventing a tail.
    trailing_hours: int = 0

    def __post_init__(self) -> None:
        if self.method not in {"ffill", "zero"}:
            raise ValueError(f"Unknown fill method: {self.method!r}")
        if self.max_consecutive_hours < 0:
            raise ValueError(
                f"max_consecutive_hours must be non-negative; got "
                f"{self.max_consecutive_hours}"
            )
        if self.trailing_hours < 0:
            raise ValueError(
                f"trailing_hours must be non-negative; got {self.trailing_hours}")


@dataclass(frozen=True)
class FeatureConfig:
    """
    Frozen view of a per-region config (configs/<region>_features.yaml).
    Loaded once at the top of `build_feature_frame`; passed by value to
    every helper. The `view:` section of the same file is parsed separately
    by `feature_view.ViewSpec`. Column-list entries may be fnmatch patterns
    (e.g. "wx_fc_*"), expanded against the view's columns at build time.
    """
    region: str
    target_col: str

    start: str
    end: str | None          # None = open-ended (daily rebuilds; see load_feature_frame)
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
    gen_columns_to_lag: tuple[str, ...]
    flow_columns_to_lag: tuple[str, ...]
    price_columns_to_lag: tuple[str, ...]
    exogenous_lags_h: tuple[int, ...]
    exog_columns_to_lag: tuple[str, ...]
    res_lags_h: tuple[int, ...]
    res_columns_to_lag: tuple[str, ...]

    calendar_passthrough: tuple[str, ...]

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
                trailing_hours=int(spec.get("trailing_hours", 0)),
            )
            for pattern, spec in fills_raw.items()
        }

        region = raw["region"]
        return cls(
            region=region,
            target_col=raw.get("target_col", "price_eur_mwh"),
            start=raw["start"],
            end=raw.get("end"),
            output_path=Path(raw.get("output_path")
                             or f"data/features/features_{region.lower()}_hourly.parquet"),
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
            gen_columns_to_lag=_t("gen_columns_to_lag"),
            flow_columns_to_lag=_t("flow_columns_to_lag"),
            price_columns_to_lag=_t("price_columns_to_lag"),
            exogenous_lags_h=_t("exogenous_lags_h"),
            exog_columns_to_lag=_t("exog_columns_to_lag"),
            res_lags_h=_t("res_lags_h"),
            res_columns_to_lag=_t("res_columns_to_lag"),
            calendar_passthrough=_t("calendar_passthrough"),
            fill_strategies=fills,
        )


def build_feature_frame(cfg: FeatureConfig, spec: "ViewSpec", # type: ignore
                        forward_until: pd.Timestamp | None = None) -> pd.DataFrame:
    """Build the engineered feature frame end-to-end: tz-aware hourly index,
    no duplicates, no leakage, no feature NaNs after warm-up. `spec` is the
    ViewSpec parsed from the same per-region config file.

    forward_until (operational builds only): the unpriced hours up to this stamp
    are the ones a forecast must cover. A feature column with any gap there is
    DROPPED rather than letting the no-NaN gate delete those hours — one feed
    that has not published (2026-09-28: DE_LU's load forecast) would otherwise
    cost the whole delivery day. Nothing is imputed; the models refit without
    the column. The dropped names travel in `attrs["forward_dropped"]`, which
    parquet preserves."""
    # Lazy import keeps the features package decoupled from the DuckDB
    # layer for unit testing.
    from epf.features.feature_view import load_feature_frame

    LOG.info("Loading view rows %s..%s", cfg.start, cfg.end or "max")
    base = load_feature_frame(cfg.start, cfg.end, spec).sort_index()
    LOG.info("Loaded %d rows x %d cols from view", len(base), base.shape[1])

    # 1. Expand glob patterns in the column lists, then validate the view
    #    exposes everything we need
    cfg = _expand_column_globs(cfg, base.columns)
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

    # 5. Calendar passthrough
    calendar_df = base_filled[list(cfg.calendar_passthrough)].copy()

    # 6. Target (un-filled — leave any trailing NaNs intact so the no-NaN
    #    gate, which exempts the target, can correctly identify them)
    target = base[[cfg.target_col]].copy()

    # 7. Concat in one shot (axis=1, copy=False per pandas perf guide)
    out = pd.concat(
        [target, lags_df, future_known_df, calendar_df],
        axis=1,
        copy=False,
    )

    # 8. Warm-up trim
    max_lag = _max_lag_hours(cfg)
    cutoff = base.index.min() + pd.Timedelta(hours=max_lag)
    out = out.loc[out.index >= cutoff].copy()
    LOG.info("After warm-up trim (%dh): %d rows", max_lag, len(out))

    # 9a. Degrade, don't go dark: columns with a gap in the hours to forecast go.
    dropped: list[str] = []
    if forward_until is not None:
        last_priced = out[cfg.target_col].last_valid_index()
        fwd = out.index <= forward_until
        if last_priced is not None:
            fwd &= out.index > last_priced
        dropped = [c for c in out.columns
                   if c != cfg.target_col and out.loc[fwd, c].isna().any()]
        if dropped:
            LOG.warning("Forward hours lack %d feature(s); forecasting without them: %s",
                        len(dropped), ", ".join(dropped))
            out = out.drop(columns=dropped)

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

    out.attrs["forward_dropped"] = dropped
    return out


def load_feature_artifact(path: Path | str) -> pd.DataFrame:
    """Read a pre-built parquet artifact (every model adapter starts here)."""
    return pd.read_parquet(path, engine="pyarrow")


_COLUMN_LIST_FIELDS = (
    "future_known_load_forecasts", "future_known_res_forecasts",
    "future_known_cross_border", "future_known_weather",
    "actuals_lagged_only", "load_columns_to_lag", "gen_columns_to_lag",
    "flow_columns_to_lag", "price_columns_to_lag", "exog_columns_to_lag",
    "res_columns_to_lag",
)


def _expand_column_globs(cfg: FeatureConfig, columns: "pd.Index") -> FeatureConfig:
    """Expand fnmatch patterns in the column-list fields against the view's
    columns (sorted, deduplicated). A pattern matching nothing fails fast —
    it means the view and the config disagree."""
    def _is_pattern(entry: str) -> bool:
        return any(ch in entry for ch in "*?[")

    updates: dict[str, tuple[str, ...]] = {}
    for field in _COLUMN_LIST_FIELDS:
        entries = getattr(cfg, field)
        if not any(_is_pattern(e) for e in entries):
            continue
        expanded: list[str] = []
        for entry in entries:
            matches = sorted(fnmatch.filter(columns, entry)) if _is_pattern(entry) else [entry]
            if not matches:
                raise KeyError(
                    f"{field}: pattern {entry!r} matched no view column.")
            expanded.extend(m for m in matches if m not in expanded)
        updates[field] = tuple(expanded)
    return replace(cfg, **updates) if updates else cfg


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
    for col in cfg.gen_columns_to_lag:
        spec[col] = cfg.gen_lags_h
    for col in cfg.flow_columns_to_lag:
        spec[col] = cfg.flow_lags_h
    # Neighbour prices: realized in the same auction as the target, so they
    # share its lag set (tomorrow's lag 24 is today's already-cleared price).
    for col in cfg.price_columns_to_lag:
        spec[col] = cfg.price_lags_h

    # Future-known exogenous (also passed through at-hour; lagged)
    for col in cfg.exog_columns_to_lag:
        spec[col] = cfg.exogenous_lags_h

    # RES forecasts: their own pool because they publish later than the rest of
    # the exogenous block (see res_lags_h in the config), so its lags start later.
    for col in cfg.res_columns_to_lag:
        spec[col] = cfg.res_lags_h

    return spec


def _max_lag_hours(cfg: FeatureConfig) -> int:
    pools = (
        cfg.price_lags_h,
        cfg.load_lags_h,
        cfg.gen_lags_h,
        cfg.flow_lags_h,
        cfg.exogenous_lags_h,
        cfg.res_lags_h,
    )
    return max((max(p) for p in pools if p), default=0)


def _check_view_columns(base: pd.DataFrame, cfg: FeatureConfig) -> None:
    """Fail fast if the view is missing any column the config references."""
    needed = (
        [cfg.target_col]
        + list(cfg.future_known_load_forecasts)
        + list(cfg.future_known_res_forecasts)
        + list(cfg.future_known_cross_border)
        + list(cfg.future_known_weather)
        + list(cfg.calendar_passthrough)
        + list(cfg.load_columns_to_lag)
        + list(cfg.gen_columns_to_lag)
        + list(cfg.flow_columns_to_lag)
        + list(cfg.price_columns_to_lag)
        + list(cfg.exog_columns_to_lag)
        + list(cfg.res_columns_to_lag)
    )
    missing = sorted(set(needed) - set(base.columns))
    if missing:
        raise KeyError(
            f"Feature view for {cfg.region} is missing columns referenced "
            f"by the config: {missing}"
        )


def trailing_carry_hours(col: str, strategies: Mapping[str, FillRule]) -> int:
    """Hours `col` may be carried past its last real value (first match wins).

    The freshness guard needs this: a column's reach is its last real value plus
    its lag, and a carried series reaches that much further again.
    """
    for pattern, rule in strategies.items():
        if fnmatch.fnmatchcase(col, pattern):
            return rule.trailing_hours
    return 0


def _apply_fill_strategies(
    df: pd.DataFrame,
    strategies: Mapping[str, FillRule],
) -> pd.DataFrame:
    """Apply per-group fill rules (fnmatch patterns, first match wins).
    Forward-fill is capped: NaN runs longer than the cap stay NaN, so
    multi-week publication gaps are never fabricated."""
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
            # Bridge interior gaps only — never extend past a column's last real
            # observation. Forward-filling into the future fabricates data: with the
            # day-ahead publication still missing, tomorrow's rows passed the no-NaN
            # gate carrying a flat copy of the last settled value (measured on DK1:
            # load_forecast_mw_dk1 held a single constant across every hour of the
            # next day, i.e. the load *shape* replaced by a line). Masking the
            # trailing fill drops those rows instead, which is this pipeline's
            # standing rule: drop, don't impute. Historical rows are untouched —
            # their column's last observation lies far ahead of them.
            #
            # rule.trailing_hours reopens exactly this door for a step-constant
            # series (fuel: a daily close that holds until the next one), bounded
            # so the carry can still go stale and drop out.
            last_real = out[cols].apply(lambda s: s.last_valid_index())
            carry = pd.Timedelta(hours=rule.trailing_hours)
            trailing = pd.DataFrame(
                {c: (out.index > last_real[c] + carry) if pd.notna(last_real[c]) else True
                 for c in cols},
                index=out.index,
            )
            out[cols] = out[cols].ffill(limit=rule.max_consecutive_hours).mask(trailing)
        # else: validated in FillRule.__post_init__

    return out
