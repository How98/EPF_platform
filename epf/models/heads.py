"""Output heads of the DNN families: what the network emits, the loss it trains on,
the target scaler, and how the ensemble members' outputs become forecasts.

  * PointHead — one value per target; the members are averaged (dnn, dnn_multi).
  * DistributionalHead — k distribution parameters per target, trained on the NLL
    (Marcjasz, Narajewski, Weron & Ziel 2023, Energy Economics 126, 106843); the
    members are combined by quantile averaging (qEns) and the median is served
    (ddnn, ddnn_row).

A head works on the layout's scaled outputs; the forecaster supplies `back`, which
inverse-scales an array of that layout and aligns it with the rows predicted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler

from epf.models.base import InvariantScaler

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
    overflows (ddnn_row on the imbalance price)."""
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


def distribution_settings(params) -> tuple[str, np.ndarray]:
    """(distribution, quantile levels) from a ddnn/ddnn_row config."""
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


def median_from_grid(q_days: np.ndarray, scatter) -> np.ndarray:
    """Median of the combined forecast, interpolated off the quantile grid so
    it stays consistent with the quantiles the metrics are computed from."""
    n_levels = q_days.shape[-1]
    mid = (n_levels - 1) // 2
    if n_levels % 2 == 1:                 # odd grid -> the middle level IS 0.5
        return scatter(q_days[..., mid])
    return scatter(0.5 * (q_days[..., mid] + q_days[..., mid + 1]))



@dataclass
class Decoded:
    """A head's forecasts, each aligned with the predicted rows."""
    y_pred: np.ndarray
    members: dict[int, np.ndarray]
    quantiles: dict[float, np.ndarray] | None = None
    mean: np.ndarray | None = None


class PointHead:
    """One output per target, an arcsinh-median target scaler, the configured loss."""

    def n_outputs(self, n_targets: int) -> int:
        return n_targets

    def loss_fn(self) -> Any:
        return None                     # -> training.loss

    def y_scaler(self) -> Any:
        return InvariantScaler()

    def decode(self, outs: list[torch.Tensor], seeds: list[int],
               back: Callable[[np.ndarray], np.ndarray]) -> Decoded:
        """Members averaged in scaled space, then inverse-scaled."""
        f64 = lambda t: t.cpu().numpy().astype(np.float64)
        ensemble = torch.zeros_like(outs[0])
        for o in outs:
            ensemble += o
        return Decoded(y_pred=back(f64(ensemble / len(outs))),
                       members={s: back(f64(o)) for s, o in zip(seeds, outs)})


@dataclass
class DistributionalHead:
    """k parameters of `distribution` per target, trained on the NLL. The target
    scaler is LINEAR: a distribution head must be inverted exactly — under a linear
    map both quantiles AND the mean transform through, and Normal/JSU stay in their
    own family. Under arcsinh they would not (and JSU, being itself a
    sinh-transformed normal, would be composed with its own inverse)."""
    distribution: str
    levels: np.ndarray
    min_tail: float = _EPS

    @classmethod
    def from_params(cls, params) -> "DistributionalHead":
        distribution, levels = distribution_settings(params)
        return cls(distribution, levels, float(params.get("min_tail", _EPS)))

    def n_outputs(self, n_targets: int) -> int:
        return n_targets * PARAM_COUNT[self.distribution]

    def loss_fn(self) -> Any:
        dist, floor = self.distribution, self.min_tail
        # A per-row head (batch, k) reads as (batch, 1, k): one target per row.
        return lambda raw, target: nll(raw, target if target.ndim == 2 else target.unsqueeze(-1),
                                       dist, floor)

    def y_scaler(self) -> Any:
        return StandardScaler()

    def decode(self, outs: list[torch.Tensor], seeds: list[int],
               back: Callable[[np.ndarray], np.ndarray]) -> Decoded:
        """Each member's distribution on the quantile grid; members combined by
        quantile averaging (the paper's qEns). y_pred = the combined median.
        ponytail: the paper's other scheme, pEns (equally-weighted mixture of the
        member distributions), needs a numeric inversion of the averaged CDF."""
        member_q, member_mean, member_median = [], [], {}
        for seed, raw in zip(seeds, outs):
            params = tuple(t.cpu().numpy().astype(np.float64)
                           for t in _unpack(raw, self.distribution, self.min_tail))
            member_q.append(quantiles_np(params, self.levels, self.distribution))
            member_mean.append(mean_np(params, self.distribution))
            member_median[int(seed)] = back(
                quantiles_np(params, np.array([0.5]), self.distribution)[..., 0])
        q, mean = np.mean(member_q, axis=0), np.mean(member_mean, axis=0)
        return Decoded(
            y_pred=median_from_grid(q, back), members=member_median,
            quantiles={float(lvl): back(q[..., i]) for i, lvl in enumerate(self.levels)},
            mean=back(mean))
