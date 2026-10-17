"""Per-day multi-output DNN forecaster (24-vector per day, Lago et al. 2021 §4.5).

A second DNN family alongside the per-row `dnn`: one training sample per UTC day,
a 24-neuron output head predicting the whole day's prices at once. The input is a
*curated* Lago-canonical vector, not the full artifact — `prepare_inputs` widens
only the per-hour columns matching `feature_handling.per_hour_columns` globs
(price lags + day-ahead generation/load forecasts) across the day's 24 hours,
then appends per-day calendar. Hyperparameters come from the best-params store per
(region, season); Optuna searches only seasons with no stored entry.
"""

from __future__ import annotations

import fnmatch
import logging

import numpy as np
import optuna
import pandas as pd
import torch

from epf.models.base import CALENDAR_CATEGORIES, ModelConfig, PreparedInputs, register
from epf.models.dnn import DNNForecaster

LOG = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _match_globs(columns: list[str], patterns: tuple[str, ...]) -> list[str]:
    """Columns matching any include pattern and no exclude pattern, preserving
    input order. A pattern prefixed with '!' is an exclusion — e.g.
    ['wx_fc_*', '!wx_fc_*_lag_*'] keeps at-hour weather forecasts but drops
    their lag variants (which widening would duplicate uselessly)."""
    includes = [p for p in patterns if not p.startswith("!")]
    excludes = [p[1:] for p in patterns if p.startswith("!")]
    return [
        c for c in columns
        if any(fnmatch.fnmatch(c, p) for p in includes)
        and not any(fnmatch.fnmatch(c, p) for p in excludes)
    ]


def _widen_per_day(
    feature_df: pd.DataFrame,
    target_col: str,
    per_hour_cols: list[str],
    per_day_cols: list[str],
    one_hot_cols: tuple[str, ...],
    min_hours: int = 20,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, list[str], np.ndarray]:
    """Per-hour DataFrame -> per-day layout. Returns (X_wide (n_days, F),
    y_wide (n_days, 24), full_index of the (filled) 24h grid of kept days,
    wide_cols, keep_mask over the input rows). A UTC day is kept if it has at
    least `min_hours` of its 24 hours present; it is then reindexed to the full
    0..23 grid and the few missing hours are time-interpolated (the DK1 artifact
    loses ~1 evening hour on 36% of days — dropping the whole day threw away 10k
    rows). Days below the threshold, and a slice with zero kept days, yield
    correctly-shaped (possibly empty) arrays so predict scatters NaN, not raise.
    On predict the interpolated hours are discarded when scattered back to the
    real per-row index, so a fabricated hour is never scored."""
    if not isinstance(feature_df.index, pd.DatetimeIndex):
        raise TypeError("feature_df must be DatetimeIndex-indexed (UTC).")
    if feature_df.index.tz is None:
        raise ValueError("feature_df.index must be tz-aware UTC.")
    if not feature_df.index.is_monotonic_increasing:
        raise ValueError("feature_df.index must be sorted ascending.")

    day = feature_df.index.floor("D")
    hour = feature_df.index.hour

    # Keep days with >= min_hours present; then fill each to a full 24h grid.
    counts = pd.Series(hour, index=feature_df.index).groupby(day).nunique()
    keep_days = counts.index[counts >= min_hours]
    keep_mask = day.isin(keep_days)
    n_days = len(keep_days)

    # Full 0..23 UTC grid for the kept days, then time-interpolate the gaps.
    # ponytail: missing hours are the interior evening (UTC 21/22), flanked by
    # real 20 & 23, so global time-interpolation stays within-day. Upgrade path
    # if boundary hours (0/23) start dropping: interpolate per-day group.
    if n_days:
        grid = pd.DatetimeIndex(
            np.concatenate([
                pd.date_range(d, periods=24, freq="h", tz="UTC").to_numpy()
                for d in keep_days
            ])
        )
        df = feature_df.reindex(grid)
        num = df.select_dtypes(include=[np.number]).columns
        df[num] = df[num].interpolate(method="time", limit_direction="both")
    else:
        df = feature_df.iloc[:0]
        grid = df.index
    hour_k = df.index.hour
    day_k = df.index.floor("D")
    if len(df) != n_days * 24:
        raise AssertionError(
            f"dnn_multi internal: gridded rows {len(df)} != 24*n_days "
            f"({n_days * 24})."
        )
    full_index = df.index

    # ---- Per-hour features -> (n_days, 24*P), column order f0_h00..f0_h23,f1_h00..
    X_ph = df[per_hour_cols].to_numpy(dtype=np.float64)
    # explicit width (not -1) so a 0-day predict block reshapes cleanly
    X_ph_wide = (X_ph.reshape(n_days, 24, len(per_hour_cols))
                     .transpose(0, 2, 1)
                     .reshape(n_days, 24 * len(per_hour_cols)))
    ph_wide_cols = [f"{c}_h{h:02d}" for c in per_hour_cols for h in range(24)]

    # ---- Per-day features taken from hour 00 (fixed-domain one-hot).
    pd_at_h00 = df.loc[hour_k == 0, per_day_cols].copy()
    pd_at_h00.index = day_k[hour_k == 0]
    one_hot_present = [c for c in one_hot_cols if c in per_day_cols]
    for col in one_hot_present:
        if col in CALENDAR_CATEGORIES:
            pd_at_h00[col] = pd.Categorical(
                pd_at_h00[col].astype(int),
                categories=CALENDAR_CATEGORIES[col], ordered=False,
            )
    pd_encoded = pd.get_dummies(
        pd_at_h00, columns=one_hot_present, prefix=one_hot_present,
        prefix_sep="_", drop_first=False, dtype=np.int8,
    ) if one_hot_present else pd_at_h00
    X_pd_wide = pd_encoded.to_numpy(dtype=np.float64)
    pd_wide_cols = list(pd_encoded.columns)

    # guard on column count, not .size (a 0-row block has size 0 but real columns)
    X_wide = np.concatenate([X_ph_wide, X_pd_wide], axis=1) if X_pd_wide.shape[1] else X_ph_wide
    wide_cols = ph_wide_cols + pd_wide_cols

    y_wide = df[target_col].to_numpy(dtype=np.float64).reshape(n_days, 24)
    return X_wide, y_wide, full_index, wide_cols, np.asarray(keep_mask, dtype=bool)


@register("dnn_multi")
class DNNMultiForecaster(DNNForecaster):
    """Multi-output (24-vector) feedforward DNN. Per-day samples, Lago-style,
    curated narrow input. dnn's training, scaling and ensembling on a per-day
    layout: the validation tail is counted in days, the MI filter ranks against
    the daily mean price, and predict scatters the days back onto the hours."""
    name = "dnn_multi"
    min_val_rows = 7            # days

    def prepare_inputs(
        self, feature_df: pd.DataFrame, config: ModelConfig,
    ) -> PreparedInputs:
        """Curate + widen the artifact into the Lago-canonical per-day input."""
        target_col = config.target_col
        feat_cfg = self._params.get("feature_handling", {})
        per_hour_patterns = tuple(feat_cfg.get("per_hour_columns", ()))
        per_day_cols = tuple(feat_cfg.get(
            "per_day_columns",
            ("day_of_week", "month", "iso_week", "is_dst", "is_holiday"),
        ))

        if not per_hour_patterns:
            raise ValueError(
                "dnn_multi requires feature_handling.per_hour_columns (fnmatch "
                "patterns curating the per-day driver set)."
            )

        cols = list(feature_df.columns)
        # Globs allowed here too (same convention as per_hour_columns), so a
        # daily-cadence driver group like 'fuel_*' can be taken once per day
        # instead of widened into 24 near-identical copies.
        per_day_present = [
            c for c in _match_globs(cols, per_day_cols) if c != target_col
        ]
        drop = set(per_day_present) | {target_col}
        per_hour_cols = [c for c in _match_globs(cols, per_hour_patterns) if c not in drop]
        if not per_hour_cols:
            raise ValueError(
                f"dnn_multi: per_hour_columns {list(per_hour_patterns)} matched no "
                "artifact columns after excluding target/calendar."
            )

        X_wide, y_wide, full_index, wide_cols, keep_mask = _widen_per_day(
            feature_df=feature_df, target_col=target_col,
            per_hour_cols=per_hour_cols, per_day_cols=per_day_present,
            one_hot_cols=self._one_hot_cols(),
            min_hours=int(feat_cfg.get("min_hours_per_day", 20)),
        )
        n_dropped = int((~keep_mask).sum())
        if n_dropped > 0:
            self._log.debug("dnn_multi.prepare_inputs: dropped %d row(s) in UTC days with "
                            "fewer than min_hours present.", n_dropped)

        return PreparedInputs(X=X_wide, y=y_wide, index=full_index, feature_names=wide_cols)

    def _finite_rows(self, prep: PreparedInputs) -> np.ndarray:
        keep = np.isfinite(prep.y).all(axis=1) & np.isfinite(prep.X).all(axis=1)
        if not keep.all():
            self._log.warning("%s.fit: dropping %d day(s) with NaN in X or y.",
                              self.name, int((~keep).sum()))
        return keep

    def _mi_target(self, y: np.ndarray) -> np.ndarray:
        return y.mean(axis=1)

    def _scatter(self, day_mat: np.ndarray, prep: PreparedInputs,
                 index: pd.DatetimeIndex) -> np.ndarray:
        """(n_days, 24) in scaled units -> per-hour prices aligned to `index`.
        Hours of days the widening dropped get NaN (per-row runner contract)."""
        if day_mat.size == 0:     # no complete UTC day; sklearn scalers reject 0 rows
            return np.full(len(index), np.nan)
        y_days = self._y_scaler.inverse_transform(
            day_mat.reshape(-1, 1)).reshape(day_mat.shape)
        return (pd.Series(y_days.reshape(-1), index=prep.index)
                .reindex(index).to_numpy(dtype=np.float64))

    def _predict(self, prep: PreparedInputs, index: pd.DatetimeIndex) -> np.ndarray:
        outs = self._forward(prep)
        ensemble = torch.zeros_like(outs[0])
        for o in outs:
            ensemble += o
        days = lambda t: t.cpu().numpy().astype(np.float64)
        self._last_member_preds = {s: self._scatter(days(o), prep, index)
                                   for s, o in zip(self._ensemble_seeds, outs)}
        y_out = self._scatter(days(ensemble / len(outs)), prep, index)
        if np.isnan(y_out).any():
            self._log.warning("%s.predict: %d/%d hours NaN (incomplete UTC days).",
                              self.name, int(np.isnan(y_out).sum()), len(y_out))
        return y_out
