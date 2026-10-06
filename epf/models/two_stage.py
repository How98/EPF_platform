"""Two-stage imbalance-price model (E3, 2026-10-05; docs/imbalance-battery-project.md §0.5).

The DK1 imbalance price is the spot in a neutral quarter, at or above it when the
system is short, at or below it when long (98.6 % exact on stored components). So:

  stage 1 — a classifier for the regime of quarter q: price below / at / above the
            DA spot, labelled from the target itself (|y - spot| <= tol is "at");
  stage 2 — per side (down, up), quantile regressors of the spread y - spot at
            `side_levels` (0.5 = the conditional median) and an L2 regressor (mean).

Served:
  * `y_pred` = spot + P(down)·med_down + P(up)·med_up — probability-weighted medians
    (decided 2026-10-05: MAE 43.4 vs 47.6 for the three-atom median it replaced; the
    atom pick was all-or-nothing between regimes);
  * `y_pred_mean` = spot + P(up)·E[s|up] + P(down)·E[s|down] — the mixture mean;
  * with more than one side level (E): the mixture's quantile grid (CRPS, coverage)
    and its exact median `y_pred_mixmed`. Within a side, quantiles are interpolated
    linearly and held flat beyond the outermost level.
ponytail: fixed LightGBM params from configs/two_stage.yaml, no Optuna.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from epf.models.base import ModelConfig, register

DOWN, AT, UP = 0, 1, 2


def regimes(spread: np.ndarray, tol: float) -> np.ndarray:
    return np.where(spread > tol, UP, np.where(spread < -tol, DOWN, AT))


def _interp_rows(tau: np.ndarray, x: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Row i: Y[i] (on the shared grid x) interpolated at tau[i], flat beyond the ends."""
    k = np.clip(np.searchsorted(x, tau), 1, len(x) - 1)
    w = np.clip((tau - x[k - 1]) / (x[k] - x[k - 1]), 0.0, 1.0)
    r = np.arange(len(tau))
    return Y[r, k - 1] * (1 - w) + Y[r, k] * w


def mixture_quantiles(p: np.ndarray, q_down: np.ndarray, q_up: np.ndarray,
                      side_levels: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Spread quantiles (n, len(levels)) of the mixture: the down side holds the
    lowest P(down) of the mass, the atom at 0 the next P(at), the up side the rest."""
    pd_, pa, pu = p[:, DOWN], p[:, AT], p[:, UP]
    out = np.empty((len(p), len(levels)))
    for j, a in enumerate(levels):
        down = _interp_rows(np.clip(a / np.maximum(pd_, 1e-12), 0, 1), side_levels, q_down)
        up = _interp_rows(np.clip((a - pd_ - pa) / np.maximum(pu, 1e-12), 0, 1), side_levels, q_up)
        out[:, j] = np.where(a < pd_, down, np.where(a <= pd_ + pa, 0.0, up))
    return out


@register("two_stage")
class TwoStageForecaster:
    name = "two_stage"

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig(name=self.name, target_col="imbalance_price_eur_mwh")
        p = self.config.params or {}
        self._side_levels = np.array(sorted(p.get("side_levels", [0.5])), dtype=float)
        if 0.5 not in self._side_levels:
            raise ValueError("two_stage: side_levels must contain 0.5 (the served median).")
        n = int(p.get("n_percentiles", 99))
        self._levels = np.arange(1, n + 1) / (n + 1)
        self._last_mean_pred: np.ndarray | None = None
        self._last_quantiles: dict[float, np.ndarray] = {}

    def _train(self, params: dict, X: pd.DataFrame, y: np.ndarray) -> lgb.Booster:
        """Fit with early stopping on the chronological tail."""
        p = self.config.params
        n_val = max(int(len(X) * p.get("validation_fraction", 0.10)), 1)
        tr = lgb.Dataset(X.iloc[:-n_val], label=y[:-n_val])
        va = lgb.Dataset(X.iloc[-n_val:], label=y[-n_val:], reference=tr)
        return lgb.train({"seed": self.config.seed, "verbose": -1, **params}, tr,
                         num_boost_round=p.get("n_estimators", 5000), valid_sets=[va],
                         callbacks=[lgb.early_stopping(p.get("early_stopping_rounds", 50),
                                                       verbose=False)])

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TwoStageForecaster":
        p = self.config.params
        spread = y.to_numpy(dtype=float) - X[p["spot_col"]].to_numpy(dtype=float)
        ok = np.isfinite(spread)
        X, spread = X.loc[ok], spread[ok]
        r = regimes(spread, p.get("tol", 0.01))
        self._clf = self._train({**p["classifier"], "objective": "multiclass", "num_class": 3},
                                X, r)
        objectives = [("q", float(a)) for a in self._side_levels] + [("l2", None)]
        self._reg = {
            (side, obj): self._train(
                {**p["regressor"], "objective": "quantile" if obj[0] == "q" else "l2",
                 **({"alpha": obj[1]} if obj[0] == "q" else {})},
                X.loc[r == side], spread[r == side])
            for side in (DOWN, UP) for obj in objectives}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        spot = X[self.config.params["spot_col"]].to_numpy(dtype=float)
        pr = lambda b: b.predict(X, num_iteration=b.best_iteration)
        proba = pr(self._clf)
        # Per side: sorted quantile grid (no crossing), down <= 0 <= up.
        q = {side: np.sort(np.column_stack([pr(self._reg[side, ("q", float(a))])
                                            for a in self._side_levels]), axis=1)
             for side in (DOWN, UP)}
        q[DOWN], q[UP] = np.minimum(q[DOWN], 0.0), np.maximum(q[UP], 0.0)
        mean = {side: pr(self._reg[side, ("l2", None)]) for side in (DOWN, UP)}
        i50 = int(np.searchsorted(self._side_levels, 0.5))
        med_down, med_up = q[DOWN][:, i50], q[UP][:, i50]

        self._last_mean_pred = spot + proba[:, UP] * np.maximum(mean[UP], 0.0) \
            + proba[:, DOWN] * np.minimum(mean[DOWN], 0.0)
        # Written to forecasts.parquet by the runner, for the error decomposition.
        self._last_extra_cols = {
            "p_down": proba[:, DOWN], "p_at": proba[:, AT], "p_up": proba[:, UP],
            "spread_down_med": med_down, "spread_up_med": med_up,
            "spread_down_mean": mean[DOWN], "spread_up_mean": mean[UP]}
        if len(self._side_levels) > 1:
            mq = mixture_quantiles(proba, q[DOWN], q[UP], self._side_levels, self._levels)
            self._last_quantiles = {float(a): spot + mq[:, j] for j, a in enumerate(self._levels)}
            self._last_extra_cols["y_pred_mixmed"] = spot + mixture_quantiles(
                proba, q[DOWN], q[UP], self._side_levels, np.array([0.5]))[:, 0]
        return spot + proba[:, DOWN] * med_down + proba[:, UP] * med_up
