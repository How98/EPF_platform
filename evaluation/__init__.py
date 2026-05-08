"""
evaluation
==========

Phase 3 walk-forward evaluation harness for day-ahead electricity price
forecasting (DK1 bidding zone).

This package provides a methodologically rigorous test bed for
comparing forecasting models. The design follows Lago et al. (2021)
§3.7 (walk-forward + recalibration), §6.1 (the four EPF metrics), and
§6.3 (Diebold-Mariano significance testing).
"""

from __future__ import annotations

# region: configuration & split iteration
from .splits import (
    WalkForwardConfig,
    iterate_walk_forward,
)
# endregion

# region: metrics
from .metrics import (
    mae,
    rmse,
    smape,
    rmae,
    all_metrics,
)
# endregion

# region: benchmarks
from .benchmarks import (
    naive_last_week,
    NaiveLastWeekModel,
    NAIVE_LAG_HOURS,
)
# endregion

# region: statistical tests
from .statistics import (
    diebold_mariano,
)
# endregion

# region: orchestration
from .runner import (
    ModelProtocol,
    EvaluationResult,
    run_evaluation,
)
# endregion

# region: persistence
from .reports import (
    write_evaluation_result,
    load_evaluation_result,
)
# endregion

from .compare import (
    DEFAULT_MODEL_ORDER,
    build_naive_result_from_peer,
    load_all_runs,
    pairwise_dm_matrix,
    per_segment_metrics,
    residual_diagnostics,
    residual_autocorrelation,
)

from .viz import (
    MODEL_COLORS,
    figure_dm_heatmap,
    figure_mae_per_block,
    figure_mae_per_hour_quarter,
    figure_residual_histograms,
    figure_residual_vs_price_quantile,
    figure_spike_residuals,
)


# Public API surface — keeps `from evaluation import *` predictable and
__all__ = [
    # Configuration & splits
    "WalkForwardConfig",
    "iterate_walk_forward",
    # Metrics
    "mae",
    "rmse",
    "smape",
    "rmae",
    "all_metrics",
    # Benchmarks
    "naive_last_week",
    "NaiveLastWeekModel",
    "NAIVE_LAG_HOURS",
    # Statistical tests
    "diebold_mariano",
    # Orchestration
    "ModelProtocol",
    "EvaluationResult",
    "run_evaluation",
    # Persistence
    "write_evaluation_result",
    "load_evaluation_result",
    # Comparison
    "DEFAULT_MODEL_ORDER",
    "build_naive_result_from_peer",
    "load_all_runs",
    "pairwise_dm_matrix",
    "per_segment_metrics",
    "residual_diagnostics",
    "residual_autocorrelation",\
    # Visualization
    "MODEL_COLORS",
    "figure_dm_heatmap",
    "figure_mae_per_block",
    "figure_mae_per_hour_quarter",
    "figure_residual_histograms",
    "figure_residual_vs_price_quantile",
    "figure_spike_residuals",
]