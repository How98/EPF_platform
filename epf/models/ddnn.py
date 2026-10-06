"""Distributional DNN (Marcjasz, Narajewski, Weron & Ziel 2023, Energy Economics
126, 106843 — https://doi.org/10.1016/j.eneco.2023.106843).

Same per-day network as `dnn_multi` with the point head swapped for a
*probability layer*: instead of 24 prices the net emits 24 x k distribution
parameters (k=2 Normal, k=4 Johnson's SU) and is trained on the negative
log-likelihood. Predictions are a full predictive distribution per hour, from
which the harness gets:

  * `y_pred`      — the MEDIAN  (the paper scores MAE on the median)
  * `y_pred_mean` — the MEAN    (the paper scores RMSE on the mean)
  * `_last_quantiles` — the percentile grid the runner writes to forecasts.parquet
    and CRPS / pinball / coverage are computed from.

Everything else — per-day widening, MI pre-filter, season-keyed best-params
store, Optuna, ensembling, scatter back to the per-row runner contract — is
inherited unchanged from DNNMultiForecaster.

Deviations from the paper, all deliberate (see configs/ddnn.yaml):
  * Optuna runs 100 trials per season, not 2048 per recalibration batch.
  * Feature selection is this platform's MI top-k filter, not the paper's 14
    binary feature-group switches inside the Optuna search.
  * Ensemble members are combined by quantile averaging (the paper's qEns);
    the mixture variant (pEns) is the upgrade path noted in `_combine`.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler

from epf.models.base import ModelConfig, register, subset_prepared
from epf.models.dnn import DNNForecaster
from epf.models.dnn_multi import DNNMultiForecaster

LOG = logging.getLogger(__name__)

# Parameters emitted per hour by the probability layer.
PARAM_COUNT: dict[str, int] = {"normal": 2, "jsu": 4}

# Floor added after softplus so scale/tail parameters stay strictly positive.
_EPS = 1e-6
_LOG_2PI = float(np.log(2.0 * np.pi))


def _unpack(raw: torch.Tensor, distribution: str,
            min_tail: float = _EPS) -> tuple[torch.Tensor, ...]:
    """Flat head (..., 24*k) -> per-hour parameter tensors, each (..., 24).
    Softplus enforces positivity of the scale (and JSU's tail) parameter.
    `min_tail` floors JSU's delta: as delta -> 0 the median sinh(-gamma/delta)
    overflows (ddnn_row on the imbalance price, 2026-10-05)."""
    k = PARAM_COUNT[distribution]
    p = raw.reshape(*raw.shape[:-1], raw.shape[-1] // k, k)
    if distribution == "normal":
        return p[..., 0], torch.nn.functional.softplus(p[..., 1]) + _EPS
    # Johnson's SU: xi (location), lam (scale>0), gamma (skew), delta (tail>0)
    return (
        p[..., 0],
        torch.nn.functional.softplus(p[..., 1]) + _EPS,
        p[..., 2],
        torch.nn.functional.softplus(p[..., 3]) + min_tail,
    )


def nll(raw: torch.Tensor, target: torch.Tensor, distribution: str,
        min_tail: float = _EPS) -> torch.Tensor:
    """Mean negative log-likelihood of `target` (batch, 24) under the distribution
    parameterised by the flat head `raw` (batch, 24*k). This is the paper's
    training loss; it also drives early stopping and the Optuna objective, so
    training and model selection stay consistent (the house rule from `dnn`)."""
    if distribution == "normal":
        mu, sigma = _unpack(raw, distribution)
        z = (target - mu) / sigma
        log_pdf = -0.5 * _LOG_2PI - torch.log(sigma) - 0.5 * z * z
    else:
        xi, lam, gamma, delta = _unpack(raw, distribution, min_tail)
        z = (target - xi) / lam
        r = gamma + delta * torch.asinh(z)
        log_pdf = (
            torch.log(delta) - torch.log(lam) - 0.5 * _LOG_2PI
            - 0.5 * torch.log1p(z * z) - 0.5 * r * r
        )
    return -log_pdf.mean()


def quantiles_np(
    params: tuple[np.ndarray, ...], levels: np.ndarray, distribution: str,
) -> np.ndarray:
    """Closed-form inverse CDF. params are (n_days, 24) arrays; returns
    (n_days, 24, n_levels). Both families invert analytically, so no sampling."""
    z = norm.ppf(levels)                       # (n_levels,)
    if distribution == "normal":
        mu, sigma = params
        return mu[..., None] + sigma[..., None] * z
    xi, lam, gamma, delta = params
    return xi[..., None] + lam[..., None] * np.sinh(
        (z - gamma[..., None]) / delta[..., None]
    )


def mean_np(params: tuple[np.ndarray, ...], distribution: str) -> np.ndarray:
    """Distribution mean, (n_days, 24)."""
    if distribution == "normal":
        return params[0]
    xi, lam, gamma, delta = params
    # E[X] = xi - lam * exp(1/(2*delta^2)) * sinh(gamma/delta).
    # ponytail: the exponent is clipped at 50 — as delta -> 0 the JSU tails get so
    # heavy the mean diverges (it is genuinely near-undefined there), and an inf
    # would poison RMSE. The headline metric is MAE on the median, which is always
    # finite. Upgrade path if this ever clips in practice: report the mean as NaN.
    return xi - lam * np.exp(np.minimum(0.5 / (delta * delta), 50.0)) * np.sinh(
        gamma / delta
    )


def _distribution_settings(params) -> tuple[str, np.ndarray]:
    """(distribution, quantile levels) from a ddnn/ddnn_row config."""
    params = params or {}
    distribution = str(params.get("distribution", "jsu")).lower()
    if distribution not in PARAM_COUNT:
        raise ValueError(
            f"ddnn: unknown distribution {distribution!r}; "
            f"choose one of {sorted(PARAM_COUNT)}.")
    n_pct = int(params.get("n_percentiles", 99))
    # Upper bound: the runner names quantile columns in per-mille, so levels
    # denser than 1/1000 would collide.
    if not 3 <= n_pct <= 999:
        raise ValueError(f"ddnn: n_percentiles must be in [3, 999]; got {n_pct}.")
    # Evaluation grid: the paper's 99 percentiles (CRPS = 2 x mean pinball).
    return distribution, np.arange(1, n_pct + 1) / (n_pct + 1)


@register("ddnn")
class DDNNForecaster(DNNMultiForecaster):
    """Distributional per-day DNN. Inherits dnn_multi's per-day pipeline and
    swaps three things: the head width, the loss (NLL) and the target scaler."""
    name = "ddnn"

    def __init__(self, config: ModelConfig | None = None) -> None:
        if config is None:
            config = ModelConfig(name=self.name)
        super().__init__(config)

        self._distribution, self._levels = _distribution_settings(config.params)

        self._last_quantiles: dict[float, np.ndarray] = {}
        self._last_mean_pred: np.ndarray | None = None

    def _loss_fn(self) -> Any:
        dist = self._distribution
        return lambda raw, target: nll(raw, target, dist)

    def _new_y_scaler(self) -> Any:
        """LINEAR standardisation, unlike dnn_multi's arcsinh-median scaler.
        A distribution head must be inverted exactly: under a linear map both
        quantiles AND the mean transform through, and Normal/JSU stay in their
        own family. Under arcsinh they would not (and JSU, being itself a
        sinh-transformed normal, would be composed with its own inverse)."""
        return StandardScaler()

    def _head_outputs(self, n_hours: int) -> int:
        return n_hours * PARAM_COUNT[self._distribution]

    def _predict_with_index(
        self, feature_df: pd.DataFrame, original_index: pd.DatetimeIndex,
    ) -> np.ndarray:
        """Per-day forward pass -> per-hour predictive distribution. Returns the
        median (the runner's `y_pred`); the quantile grid and the mean are left
        on `self` for the runner to record. Hours in dropped UTC days get NaN."""
        self._require_fitted()
        if not self._models:
            raise RuntimeError("No models in ensemble; refit required.")

        prep = self.prepare_inputs(feature_df, self.config)
        if self._selected_features is not None:
            prep = subset_prepared(prep, self._selected_features)
        if tuple(prep.feature_names) != self._wide_schema:
            raise ValueError(
                "ddnn feature schema drift between fit and predict: "
                f"train={len(self._wide_schema)} cols, predict={len(prep.feature_names)}.")

        X_scaled = prep.X.copy()
        if len(X_scaled):
            X_scaled[:, self._cont_idx] = self._x_scaler.transform(prep.X[:, self._cont_idx])
        X_t = torch.tensor(X_scaled, dtype=torch.float32, device=self._device)

        # Per-seed predictive distributions, evaluated on the quantile grid.
        member_q: list[np.ndarray] = []      # each (n_days, 24, n_levels)
        member_mean: list[np.ndarray] = []   # each (n_days, 24)
        median_level = np.array([0.5])
        member_median: dict[int, np.ndarray] = {}
        for seed, model in zip(self._ensemble_seeds, self._models):
            model.to(self._device).eval()
            with torch.no_grad():
                raw = model(X_t)
            params = tuple(
                t.cpu().numpy().astype(np.float64)
                for t in _unpack(raw, self._distribution)
            )
            member_q.append(quantiles_np(params, self._levels, self._distribution))
            member_mean.append(mean_np(params, self._distribution))
            member_median[int(seed)] = quantiles_np(
                params, median_level, self._distribution)[..., 0]

        q_days, mean_days = self._combine(member_q, member_mean)

        # Scale back (linear -> exact for every quantile and for the mean) and
        # scatter each series onto the per-hour index the runner expects.
        def _scatter(day_mat: np.ndarray) -> np.ndarray:
            # No complete UTC day in this block: sklearn's scaler rejects a
            # 0-row array, and every hour is unpredictable anyway.
            if day_mat.size == 0:
                return np.full(len(original_index), np.nan)
            y_days = self._y_scaler.inverse_transform(
                day_mat.reshape(-1, 1)).reshape(day_mat.shape)
            y_flat = y_days.reshape(-1)
            if len(y_flat) != len(prep.index):
                raise AssertionError(
                    f"ddnn: flattened len {len(y_flat)} != index len {len(prep.index)}.")
            return (pd.Series(y_flat, index=prep.index)
                    .reindex(original_index).to_numpy(dtype=np.float64))

        self._last_quantiles = {
            float(lvl): _scatter(q_days[..., i])
            for i, lvl in enumerate(self._levels)
        }
        self._last_mean_pred = _scatter(mean_days)
        self._last_member_preds = {s: _scatter(m) for s, m in member_median.items()}

        # Point forecast served to the harness = the median of the combined
        # distribution (Marcjasz et al. score MAE on the median, RMSE on the mean).
        y_out = self._median_from_grid(q_days, _scatter)

        if np.isnan(y_out).any():
            LOG.warning("ddnn.predict: %d/%d hours NaN (incomplete UTC days).",
                        int(np.isnan(y_out).sum()), len(y_out))
        return y_out

    def _combine(
        self, member_q: list[np.ndarray], member_mean: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Aggregate the ensemble members. Quantile averaging = the paper's qEns
        (`Mean of values for a given quantile`).
        ponytail: the paper's other scheme, pEns (equally-weighted mixture of the
        member distributions), needs a numeric inversion of the averaged CDF —
        add it here if the thesis wants both schemes compared."""
        return np.mean(member_q, axis=0), np.mean(member_mean, axis=0)

    @staticmethod
    def _median_from_grid(q_days: np.ndarray, scatter) -> np.ndarray:
        """Median of the combined forecast, interpolated off the quantile grid so
        it stays consistent with the quantiles the metrics are computed from."""
        n_levels = q_days.shape[-1]
        mid = (n_levels - 1) // 2
        if n_levels % 2 == 1:                 # odd grid -> the middle level IS 0.5
            return scatter(q_days[..., mid])
        return scatter(0.5 * (q_days[..., mid] + q_days[..., mid + 1]))


@register("ddnn_row")
class DDNNRowForecaster(DNNForecaster):
    """Per-row distributional DNN: the `dnn` body (one sample per MTU) with
    ddnn's probability layer, NLL loss and linear target scaler. Exists for
    targets issued h minutes before each MTU (the imbalance price), where the
    per-day `ddnn` input — the whole day in one vector — would leak lags that
    are published after the day's first MTU. Same outputs as `ddnn`: median as
    y_pred, the mean, and the quantile grid; qEns across seeds."""
    name = "ddnn_row"

    def __init__(self, config: ModelConfig | None = None) -> None:
        if config is None:
            config = ModelConfig(name=self.name)
        super().__init__(config)
        self._distribution, self._levels = _distribution_settings(config.params)
        self._min_tail = float((config.params or {}).get("min_tail", _EPS))
        self._last_quantiles: dict[float, np.ndarray] = {}
        self._last_mean_pred: np.ndarray | None = None

    def _loss_fn(self) -> Any:
        dist, floor = self._distribution, self._min_tail
        # Head (batch, k) reads as (batch, 1, k): one "hour" per row.
        return lambda raw, target: nll(raw, target.unsqueeze(-1), dist, floor)

    def _new_y_scaler(self) -> Any:
        return StandardScaler()   # linear, for the reason given in DDNNForecaster

    def _head_outputs(self) -> int:
        return PARAM_COUNT[self._distribution]

    def _predict_prepared(self, prep) -> np.ndarray:
        self._require_fitted()
        if tuple(prep.feature_names) != self._feature_schema:
            raise ValueError(
                "ddnn_row feature schema drift between fit and predict: "
                f"train={len(self._feature_schema)}, predict={len(prep.feature_names)}.")
        X_scaled = prep.X.copy()
        X_scaled[:, self._cont_idx] = self._x_scaler.transform(prep.X[:, self._cont_idx])
        X_t = torch.tensor(X_scaled, dtype=torch.float32, device=self._device)

        def inv(a: np.ndarray) -> np.ndarray:
            return self._y_scaler.inverse_transform(a.reshape(-1, 1)).ravel()

        member_q, member_mean, member_median = [], [], {}
        for seed, model in zip(self._ensemble_seeds, self._models):
            model.to(self._device).eval()
            with torch.no_grad():
                raw = model(X_t)
            params = tuple(t.cpu().numpy().astype(np.float64)[:, 0]
                           for t in _unpack(raw, self._distribution, self._min_tail))
            member_q.append(quantiles_np(params, self._levels, self._distribution))
            member_mean.append(mean_np(params, self._distribution))
            member_median[int(seed)] = inv(
                quantiles_np(params, np.array([0.5]), self._distribution)[:, 0])

        q, mean = np.mean(member_q, axis=0), np.mean(member_mean, axis=0)   # qEns
        self._last_quantiles = {float(l): inv(q[:, i]) for i, l in enumerate(self._levels)}
        self._last_mean_pred = inv(mean)
        self._last_member_preds = member_median
        return DDNNForecaster._median_from_grid(q, inv)
