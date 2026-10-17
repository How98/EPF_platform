"""Distributional DNNs (Marcjasz, Narajewski, Weron & Ziel 2023, Energy Economics
126, 106843 — https://doi.org/10.1016/j.eneco.2023.106843): `dnn_multi` / `dnn` with
the point head swapped for a *probability layer* (epf/models/heads.py). Instead of a
price the net emits k distribution parameters per target (k=2 Normal, k=4 Johnson's
SU), trained on the negative log-likelihood. The harness gets:

  * `y_pred`      — the MEDIAN  (the paper scores MAE on the median)
  * `y_pred_mean` — the MEAN    (the paper scores RMSE on the mean)
  * `_last_quantiles` — the percentile grid the runner writes to forecasts.parquet
    and CRPS / pinball / coverage are computed from.

Deviations from the paper, all deliberate (see configs/ddnn.yaml):
  * Optuna runs 100 trials per season, not 2048 per recalibration batch.
  * Feature selection is this platform's MI top-k filter, not the paper's 14
    binary feature-group switches inside the Optuna search.
  * Ensemble members are combined by quantile averaging (the paper's qEns).
"""

from __future__ import annotations

from epf.models.base import register
from epf.models.dnn import DNNForecaster
from epf.models.dnn_multi import DNNMultiForecaster


@register("ddnn")
class DDNNForecaster(DNNMultiForecaster):
    """Per-day distributional DNN: dnn_multi's pipeline with a DistributionalHead."""
    name = "ddnn"
    distributional = True


@register("ddnn_row")
class DDNNRowForecaster(DNNForecaster):
    """Per-row distributional DNN: the `dnn` body (one sample per MTU) with ddnn's
    probability layer. Exists for targets issued h minutes before each MTU (the
    imbalance price), where the per-day `ddnn` input — the whole day in one vector —
    would leak lags that are published after the day's first MTU. `min_tail` floors
    JSU's tail parameter (config)."""
    name = "ddnn_row"
    distributional = True
