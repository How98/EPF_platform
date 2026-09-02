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
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch

from epf.models._nets import train_one
from epf.models.base import (CALENDAR_CATEGORIES, BaseForecaster, InvariantScaler,
                             ModelConfig, PreparedInputs, mi_select_features,
                             register, resolve_device, run_search,
                             split_continuous_vs_dummy, subset_prepared,
                             suggest_param)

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
class DNNMultiForecaster(BaseForecaster):
    """Multi-output (24-vector) feedforward DNN. Per-day samples, Lago-style,
    curated narrow input. Params per (region, season) from the best-params store."""
    name = "dnn_multi"

    def __init__(self, config: ModelConfig | None = None) -> None:
        if config is None:
            config = ModelConfig(name=self.name)
        super().__init__(config)

        self._models: list[Any] = []
        self._ensemble_seeds: list[int] = []
        self._x_scaler: InvariantScaler | None = None
        self._y_scaler: InvariantScaler | None = None
        self._cont_idx: list[int] | None = None
        self._wide_schema: tuple[str, ...] | None = None
        self._last_member_preds: dict[int, np.ndarray] = {}
        self._device: torch.device | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DNNMultiForecaster":
        season, block_idx = self._resolve_season_params(X)
        return self._fit_prepared(
            self.prepare_inputs(self._with_target(X, y), self.config),
            force_tune=self._best_params is None,
            block_idx=block_idx, season=season,
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._predict_with_index(self._with_target(X), original_index=X.index)

    def _loss_fn(self) -> Any:
        """Trainer loss. None -> resolved from `training.loss`."""
        return None

    def _new_y_scaler(self) -> Any:
        """Target scaler (fit/transform/inverse_transform). arcsinh-median here;
        ddnn needs a LINEAR one so its distribution family survives the inverse."""
        return InvariantScaler()

    def _head_outputs(self, n_hours: int) -> int:
        """Output neurons for `n_hours` predicted hours (ddnn: n_hours*n_params)."""
        return n_hours

    def prepare_inputs(
        self, feature_df: pd.DataFrame, config: ModelConfig,
    ) -> PreparedInputs:
        """Curate + widen the artifact into the Lago-canonical per-day input."""
        target_col = config.target_col
        if target_col not in feature_df.columns:
            raise KeyError(f"target column {target_col!r} not in feature_df.")
        if "weather_source" in feature_df.columns:
            raise ValueError(
                "weather_source must be excluded via evaluation.yaml "
                "metadata_cols before reaching DNNMultiForecaster.prepare_inputs."
            )

        params = config.params or {}
        feat_cfg = params.get("feature_handling", {})
        per_hour_patterns = tuple(feat_cfg.get("per_hour_columns", ()))
        per_day_cols = tuple(feat_cfg.get(
            "per_day_columns",
            ("day_of_week", "month", "iso_week", "is_dst", "is_holiday"),
        ))
        one_hot_cols = tuple(feat_cfg.get("one_hot_columns", ("day_of_week", "month")))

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
            one_hot_cols=one_hot_cols,
            min_hours=int(feat_cfg.get("min_hours_per_day", 20)),
        )
        n_dropped = int((~keep_mask).sum())
        if n_dropped > 0:
            self._log.debug("dnn_multi.prepare_inputs: dropped %d row(s) in UTC days with "
                      "fewer than min_hours present.", n_dropped)

        return PreparedInputs(
            X=X_wide, y=y_wide, index=full_index, feature_names=wide_cols,
            extras={"original_index": feature_df.index},
        )

    def _fit_prepared(
        self, prep: PreparedInputs, force_tune: bool, block_idx: int, season: str = "",
    ) -> "DNNMultiForecaster":
        params = self.config.params or {}
        training = params.get("training", {})
        ensemble_cfg = params.get("ensemble", {"seeds": [42]})
        deterministic = bool(params.get("deterministic", True))
        self._device = resolve_device(params.get("device", "auto"))
        self._log.info("%s device resolved: %s (cuda available: %s)",
                 self.name, self._device, torch.cuda.is_available())

        X_full, y_full = prep.X, prep.y
        finite_rows = np.isfinite(y_full).all(axis=1) & np.isfinite(X_full).all(axis=1)
        if not finite_rows.all():
            self._log.warning("dnn_multi.fit: dropping %d day(s) with NaN in X or y.",
                        int((~finite_rows).sum()))
            X_full, y_full = X_full[finite_rows], y_full[finite_rows]
        if len(y_full) == 0:
            raise ValueError("dnn_multi.fit received empty training set (no complete days).")

        # MI top-k pre-filter on the (finite) widened matrix, recomputed on
        # season change; cont/dummy split + scaler then key off the kept subset.
        X_full, feature_names = self._mi_select(
            X_full, y_full, list(prep.feature_names), season)

        self._cont_idx, _ = split_continuous_vs_dummy(
            feature_names=feature_names,
            one_hot_cols=tuple(params.get("feature_handling", {}).get(
                "one_hot_columns", ("day_of_week", "month"))),
        )

        # Chronological split on DAYS.
        val_cfg = params.get("tuning", {}).get(
            "validation", {"method": "tail_fraction", "fraction": 0.10})
        n_days = len(y_full)
        n_val = max(int(n_days * float(val_cfg.get("fraction", 0.10))), 7)
        if n_val >= n_days:
            raise ValueError(
                f"dnn_multi: validation size {n_val} days >= train size {n_days}; "
                "training window too short.")
        split = n_days - n_val
        X_tr_raw, X_val_raw = X_full[:split], X_full[split:]
        y_tr_raw, y_val_raw = y_full[:split], y_full[split:]

        self._log.info("%s block_idx=%d: %d days (n_features=%d), train=%d val=%d",
                 self.name, block_idx, n_days, X_full.shape[1], len(X_tr_raw), len(X_val_raw))

        # Invariant scaler on continuous columns only (calendar dummies untouched).
        self._x_scaler = InvariantScaler().fit(X_tr_raw[:, self._cont_idx])
        X_tr, X_val = X_tr_raw.copy(), X_val_raw.copy()
        X_tr[:, self._cont_idx]  = self._x_scaler.transform(X_tr_raw[:, self._cont_idx])
        X_val[:, self._cont_idx] = self._x_scaler.transform(X_val_raw[:, self._cont_idx])

        # y scaler — one transform across all 24 output positions.
        self._y_scaler = self._new_y_scaler().fit(y_tr_raw.reshape(-1, 1))
        y_tr  = self._y_scaler.transform(y_tr_raw.reshape(-1, 1)).reshape(y_tr_raw.shape)
        y_val = self._y_scaler.transform(y_val_raw.reshape(-1, 1)).reshape(y_val_raw.shape)

        n_features = X_tr.shape[1]
        n_hours = y_tr.shape[1]
        if n_hours != 24:
            raise AssertionError(f"{self.name}: expected 24 target hours; got {n_hours}.")
        n_outputs = self._head_outputs(n_hours)

        if force_tune:
            self._log.info("%s tuning at block %d: season=%s, %d trials",
                     self.name, block_idx, season, int(params.get("tuning", {}).get("n_trials", 50)))
            self._save_tuned(
                self._run_optuna(X_tr, y_tr, X_val, y_val, n_features, n_outputs, params),
                block_idx, season,
            )
        else:
            self._log.debug("dnn_multi block_idx=%d (reusing locked params)", block_idx)

        seeds = list(ensemble_cfg.get("seeds", [42]))
        self._models = []
        self._ensemble_seeds = seeds
        for seed in seeds:
            model, val_loss = train_one(
                X_tr=X_tr, y_tr=y_tr, X_val=X_val, y_val=y_val,
                n_features=n_features, n_outputs=n_outputs,
                hyperparams=self._best_params, training=training,
                device=self._device, seed=int(seed), deterministic=deterministic,
                loss_fn=self._loss_fn(),
            )
            self._log.debug("  seed=%d trained, best val loss (scaled)=%.4f", seed, val_loss)
            self._models.append(model)

        self._wide_schema = tuple(feature_names)
        self._fitted = True
        return self

    def _mi_select(
        self, X: np.ndarray, y2d: np.ndarray, feature_names: list[str], season: str,
    ) -> tuple[np.ndarray, list[str]]:
        """MI top-k pre-filter over the widened features (config `feature_filter`,
        absent/null top_k = no-op). dnn_multi's y is (n_days, 24), so the shared
        1D-target `mi_select_features` is ranked against the per-day MEAN price.
        Selection is recomputed on a season change (fit) and reused unchanged on
        predict (which calls _mi_apply with the stored names)."""
        cfg = (self.config.params or {}).get("feature_filter") or {}
        top_k = cfg.get("top_k")
        if not top_k:
            return X, feature_names
        if self._selected_features is None or season != self._filter_season:
            self._selected_features = mi_select_features(
                X=X, y=y2d.mean(axis=1), feature_names=feature_names,
                top_k=int(top_k), always_keep=tuple(cfg.get("always_keep", ())),
                seed=self.config.seed,
            )
            self._filter_season = season
            self._log.info("%s MI filter (season=%s): kept %d/%d widened features",
                     self.name, season, len(self._selected_features), len(feature_names))
        keep = set(self._selected_features)
        idx = [i for i, n in enumerate(feature_names) if n in keep]
        return X[:, idx], [feature_names[i] for i in idx]

    def _run_optuna(
        self, X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
        n_features: int, n_outputs: int, params: dict,
    ) -> dict[str, Any]:
        search_space = params["search_space"]
        training = params.get("training", {})
        deterministic = bool(params.get("deterministic", True))

        def objective(trial) -> float:
            sampled = {n: suggest_param(trial, n, spec) for n, spec in search_space.items()}
            _, val_loss = train_one(
                X_tr=X_tr, y_tr=y_tr, X_val=X_val, y_val=y_val,
                n_features=n_features, n_outputs=n_outputs,
                hyperparams=sampled, training=training, device=self._device,
                seed=42 + trial.number, deterministic=deterministic,
                loss_fn=self._loss_fn(),
            )
            return val_loss

        return run_search(objective, params["tuning"], self._log)

    def _predict_with_index(
        self, feature_df: pd.DataFrame, original_index: pd.DatetimeIndex,
    ) -> np.ndarray:
        """Reshape -> ensemble predict -> flatten -> scatter back to the per-hour
        index. Hours in incomplete UTC days receive NaN (per-row runner contract)."""
        self._require_fitted()
        if not self._models:
            raise RuntimeError("No models in ensemble; refit required.")

        prep = self.prepare_inputs(feature_df, self.config)
        if self._selected_features is not None:
            prep = subset_prepared(prep, self._selected_features)
        if tuple(prep.feature_names) != self._wide_schema:
            raise ValueError(
                "dnn_multi feature schema drift between fit and predict: "
                f"train={len(self._wide_schema)} cols, predict={len(prep.feature_names)}.")

        X_scaled = prep.X.copy()
        if len(X_scaled):
            X_scaled[:, self._cont_idx] = self._x_scaler.transform(prep.X[:, self._cont_idx])
        X_t = torch.tensor(X_scaled, dtype=torch.float32, device=self._device)

        # Per-seed forward passes; average for the point forecast, keep members.
        ensemble = torch.zeros(X_scaled.shape[0], 24, dtype=torch.float32, device=self._device)
        member_days: dict[int, np.ndarray] = {}
        for seed, model in zip(self._ensemble_seeds, self._models):
            model.to(self._device).eval()
            with torch.no_grad():
                seed_pred = model(X_t)
            ensemble += seed_pred
            member_days[seed] = seed_pred.cpu().numpy().astype(np.float64)
        ensemble /= len(self._models)
        y_scaled = ensemble.cpu().numpy().astype(np.float64)   # (n_days, 24)

        def _scatter(day_mat: np.ndarray) -> np.ndarray:
            """(n_days, 24) scaled -> per-hour array aligned to original_index."""
            y_days = self._y_scaler.inverse_transform(
                day_mat.reshape(-1, 1)).reshape(day_mat.shape)
            y_flat = y_days.reshape(-1)
            if len(y_flat) != len(prep.index):
                raise AssertionError(
                    f"dnn_multi: flattened len {len(y_flat)} != index len {len(prep.index)}.")
            return (pd.Series(y_flat, index=prep.index)
                    .reindex(original_index).to_numpy(dtype=np.float64))

        y_out = _scatter(y_scaled)
        self._last_member_preds = {s: _scatter(m) for s, m in member_days.items()}

        if np.isnan(y_out).any():
            self._log.warning("dnn_multi.predict: %d/%d hours NaN (incomplete UTC days).",
                        int(np.isnan(y_out).sum()), len(y_out))
        return y_out
