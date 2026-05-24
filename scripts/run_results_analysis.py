"""

orchestration: loads all four model runs plus the
naive baseline (synthesised from any model's `y_naive` column) and
produces the cross-run analysis artifacts under `results/analysis/`.
"""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from evaluation.compare import (
    DEFAULT_MODEL_ORDER,
    compute_global_spike_blocks,
    load_all_runs,
    pairwise_dm_matrix,
    per_segment_metrics,
    residual_autocorrelation,
    residual_diagnostics,
)
from evaluation.viz import (
    figure_dm_heatmap,
    figure_mae_per_block,
    figure_mae_per_day_of_week,
    figure_mae_per_hour_quarter,
    figure_residual_histograms,
    figure_residual_vs_price_quantile,
    figure_spike_residuals,
)

LOG = logging.getLogger("results_analysis")


# region: paths and run registry
RESULTS_ROOT = Path("results")
ANALYSIS_DIR = RESULTS_ROOT / "analysis"
PHASE5_FIGURES_DIR = ANALYSIS_DIR / "figures"
PHASE5_TABLES_DIR  = ANALYSIS_DIR / "tables"

# Domain-meaningful ordering for the segment axes. Anything missing
# from this dict falls back to the natural sort produced by pivot_table.
SEGMENT_VALUE_ORDER: dict[str, list] = {
    "hour_of_day":    list(range(24)),
    "day_of_week":    list(range(7)),
    "quarter":        ["Q1", "Q2", "Q3", "Q4"],
    "peak_window":    ["off_peak", "peak"],
    "week_regime":    ["calm", "spike"],
    "price_quantile": ["P1", "P2", "P3", "P4"],
}

# Labels used when an axis has a non-obvious integer encoding
SEGMENT_VALUE_LABELS: dict[str, dict] = {
    "day_of_week": {
        0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu",
        4: "Fri", 5: "Sat", 6: "Sun",
    },
}

METRIC_ORDER: tuple[str, ...] = ("mae", "rmse", "smape", "rmae")
BIAS_STAT_ORDER: tuple[str, ...] = (
    "n_obs", "res_mean", "res_std",
    "res_p10", "res_p50", "res_p90", "bias_t_stat",
)

# # Single source of truth for which run directory each model name corresponds to.
# RUN_DIRS: dict[str, Path | None] = {
#     "Naive":    None,
#     "LEAR":     RESULTS_ROOT / "lear_20260505_123557",
#     "LightGBM": RESULTS_ROOT / "lightgbm_20260505_162129",
#     "DNN":      RESULTS_ROOT / "dnn_20260506_102144",
#     "DNN-ens":  RESULTS_ROOT / "dnn_20260506_111247",
# }

# # Single source of truth for which run directory each model name corresponds to.
# RUN_DIRS: dict[str, Path | None] = {
#     "Naive":    None,
#     "LEAR":     RESULTS_ROOT / "lear_new_weather_coords",
#     "LightGBM": RESULTS_ROOT / "lightgbm_new_weather_coords",
#     "DNN":      RESULTS_ROOT / "dnn_new_weather_coords_single",
#     "DNN-ens":  RESULTS_ROOT / "dnn_new_weather_coords_ensamble",
# }

# RUN_DIRS: dict[str, Path | None] = {
#     "Naive":     None,
#     "LEAR":      RESULTS_ROOT / "lear_new_weather_coords",
#     "LightGBM":  RESULTS_ROOT / "lightgbm_new_weather_coords_lightgbm_150",
#     "DNN":       RESULTS_ROOT / "dnn_new_weather_coords_dnn_single_150",
#     "DNN-ens":  RESULTS_ROOT / "dnn_new_weather_coords_dnn_ensemble_l4_150",
# }

RUN_DIRS: dict[str, Path | None] = {
    "Naive":     None,
    "LEAR":      RESULTS_ROOT / "lear_rolling4",
    "LightGBM":  RESULTS_ROOT / "lightgbm_rolling4",
    "DNN":       RESULTS_ROOT / "dnn_rolling4_new_scaler",
    "DNN-ens":   RESULTS_ROOT / "dnn_rolling4_new_scaler_ensemble",
}
# endregion


# region: stage 1 — DM matrices
def stage_dm_matrices(
    results: dict,
    out_dir: Path,
) -> dict[str, pd.DataFrame]:
    """
    Write `dm_pvalues_squared.csv` and `dm_pvalues_absolute.csv` to
    `out_dir`. Returns the two matrices in a dict keyed by loss name
    so the caller can log / inspect them without re-reading the CSVs.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    matrices: dict[str, pd.DataFrame] = {}

    for loss in ("squared", "absolute"):
        LOG.info("Computing %d-model DM matrix on %s loss...",
                 len(results), loss)
        m = pairwise_dm_matrix(results, loss=loss)
        out_path = out_dir / f"dm_pvalues_{loss}.csv"
        # `index=True` keeps the row labels (model names) in the CSV.
        m.to_csv(out_path, float_format="%.6e")
        LOG.info("  Wrote %s", out_path)
        matrices[loss] = m

    return matrices
# endregion

# region: stage 2 — per-segment metrics
def stage_per_segment(
    results: dict,
    out_dir: Path,
    spike_blocks: set[int],
) -> pd.DataFrame:
    """
    Write `per_segment_metrics.csv` to `out_dir`. The `spike_blocks`
    set is computed once in `main()` and reused across stages 2 and
    3 so the calm/spike segmentation is consistent across artifacts.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    df = per_segment_metrics(results, spike_blocks=spike_blocks)
    out_path = out_dir / "per_segment_metrics.csv"
    df.to_csv(out_path, index=False, float_format="%.6f")
    LOG.info("  Wrote %s (%d rows)", out_path, len(df))

    spike_path = out_dir / "spike_blocks.csv"
    pd.Series(sorted(spike_blocks), name="block_id").to_csv(
        spike_path, index=False,
    )
    LOG.info("  Wrote %s", spike_path)

    return df
# endregion

# region: stage 3 — residual diagnostics
def stage_residuals(
    results: dict,
    out_dir: Path,
    spike_blocks: set[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Write `residual_diagnostics.csv` and `residual_autocorrelation.csv`
    to `out_dir`. Returns both DataFrames for inline inspection.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    LOG.info("Computing per-segment residual diagnostics...")
    diag = residual_diagnostics(results, spike_blocks=spike_blocks)
    diag_path = out_dir / "residual_diagnostics.csv"
    diag.to_csv(diag_path, index=False, float_format="%.6f")
    LOG.info("  Wrote %s (%d rows)", diag_path, len(diag))

    LOG.info("Computing residual Ljung-Box autocorrelation...")
    autocorr = residual_autocorrelation(results, lags=(1, 24, 168))
    autocorr_path = out_dir / "residual_autocorrelation.csv"
    autocorr.to_csv(autocorr_path, index=False, float_format="%.6e")
    LOG.info("  Wrote %s", autocorr_path)

    return diag, autocorr
# endregion

# region: stage 4 — visualizations
def stage_visualizations(
    results: dict,
    seg_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    dm_matrices: dict[str, pd.DataFrame],
    spike_blocks: set[int],
    out_dir: Path,
) -> dict[str, tuple[Path, Path]]:
    """
    Render the six result analysis figures from already-computed artifacts.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    LOG.info("Rendering 6 figures into %s/ ...", out_dir)

    paths: dict[str, tuple[Path, Path]] = {}

    paths["dm_heatmap"] = figure_dm_heatmap(
        matrices=dm_matrices, out_dir=out_dir,
    )

    paths["mae_per_hour_quarter"] = figure_mae_per_hour_quarter(
        seg_df=seg_df, out_dir=out_dir,
    )

    paths["mae_per_day_of_week"] = figure_mae_per_day_of_week(
        seg_df=seg_df, out_dir=out_dir,
    )

    paths["mae_per_block"] = figure_mae_per_block(
        results=results, spike_blocks=spike_blocks, out_dir=out_dir,
    )

    paths["residual_vs_price_quantile"] = (
        figure_residual_vs_price_quantile(
            diag_df=diag_df, out_dir=out_dir,
        )
    )

    paths["residual_histograms"] = figure_residual_histograms(
        results=results, out_dir=out_dir,
    )

    paths["spike_residuals"] = figure_spike_residuals(
        results=results, spike_blocks=spike_blocks, out_dir=out_dir,
    )

    for stem, (pdf_path, png_path) in paths.items():
        LOG.info("  %-30s -> %s", stem, pdf_path.name)

    return paths
# endregion

# region: stage 5 — publication-ready tables
def _reorder_segment_index(df: pd.DataFrame, axis: str) -> pd.DataFrame:
    """Apply domain-meaningful row order; relabel integer codes."""
    if axis in SEGMENT_VALUE_ORDER:
        wanted = [v for v in SEGMENT_VALUE_ORDER[axis] if v in df.index]
        df = df.reindex(index=wanted)
    if axis in SEGMENT_VALUE_LABELS:
        df = df.rename(index=SEGMENT_VALUE_LABELS[axis])
    df.index.name = axis
    return df

def _segment_metric_table(
    seg_df: pd.DataFrame,
    axis: str,
    model_order: list[str],
) -> pd.DataFrame:
    """One axis -> wide table with MultiIndex (metric, model) columns."""
    sub = seg_df[seg_df["segment_type"] == axis]
    wide = sub.pivot_table(
        index="segment_value",
        columns=["metric", "model"],
        values="value",
    )
    present_metrics = [
        m for m in METRIC_ORDER
        if m in wide.columns.get_level_values(0)
    ]
    present_models = [
        m for m in model_order
        if m in wide.columns.get_level_values(1)
    ]
    wide = wide.reindex(
        columns=pd.MultiIndex.from_product(
            [present_metrics, present_models],
            names=["metric", "model"],
        )
    )
    return _reorder_segment_index(wide, axis)

def _bias_table(
    diag_df: pd.DataFrame,
    axis: str,
    model_order: list[str],
) -> pd.DataFrame:
    """One axis -> wide bias table with MultiIndex (stat, model) columns."""
    sub = diag_df[diag_df["segment_type"] == axis]
    wide = sub.pivot_table(
        index="segment_value",
        columns="model",
        values=list(BIAS_STAT_ORDER),
    )
    present_models = [m for m in model_order if m in sub["model"].unique()]
    wide = wide.reindex(
        columns=pd.MultiIndex.from_product(
            [list(BIAS_STAT_ORDER), present_models],
            names=["stat", "model"],
        )
    )
    return _reorder_segment_index(wide, axis)

def _ljung_box_table(
    autocorr_df: pd.DataFrame,
    model_order: list[str],
) -> pd.DataFrame:
    """Pivot the long Ljung-Box frame into a model x (stat, lag) table."""
    wide = autocorr_df.pivot(
        index="model", columns="lag", values=["lb_stat", "lb_pvalue"],
    )
    wide.columns.set_names(["stat", "lag"], inplace=True)
    present_models = [m for m in model_order if m in wide.index]
    return wide.reindex(index=present_models)

def stage_publication_tables(
    seg_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    autocorr_df: pd.DataFrame,
    dm_matrices: dict[str, pd.DataFrame],
    out_dir: Path,
) -> None:
    """
    Write thesis-ready CSV tables to `out_dir`:
      - `metrics_<axis>.csv` per segmentation axis (rows=segment value,
        cols=MultiIndex(metric, model)),
      - `bias_<axis>.csv` per axis with the residual-diagnostic stats,
      - `ljung_box.csv` with the per-model Q-statistics and p-values
        at lags {1, 24, 168},
      - `dm_pvalues_<loss>.csv` copies of the DM matrices so the
        directory is self-contained.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    model_order = [
        m for m in DEFAULT_MODEL_ORDER if m in seg_df["model"].unique()
    ]

    # Per-segment metric tables.
    for axis in seg_df["segment_type"].unique():
        table = _segment_metric_table(seg_df, axis, model_order)
        path = out_dir / f"metrics_{axis}.csv"
        table.to_csv(path, float_format="%.4f")
        LOG.info("  Wrote %s (%d rows)", path, len(table))

    # Bias-diagnostic tables (includes `price_quantile`).
    for axis in diag_df["segment_type"].unique():
        table = _bias_table(diag_df, axis, model_order)
        path = out_dir / f"bias_{axis}.csv"
        table.to_csv(path, float_format="%.4f")
        LOG.info("  Wrote %s (%d rows)", path, len(table))

    # Ljung-Box portmanteau table.
    lb_table = _ljung_box_table(autocorr_df, model_order)
    lb_path = out_dir / "ljung_box.csv"
    lb_table.to_csv(lb_path, float_format="%.4e")
    LOG.info("  Wrote %s", lb_path)

    # DM-test matrices.
    for loss, m in dm_matrices.items():
        path = out_dir / f"dm_pvalues_{loss}.csv"
        m.to_csv(path, float_format="%.4e")
        LOG.info("  Wrote %s", path)
# endregion

# region: reporting helpers
def _log_matrix(name: str, m: pd.DataFrame) -> None:
    """Pretty-print a matrix at INFO level for the run log."""
    formatted = m.to_string(
        float_format=lambda x: "   nan  " if pd.isna(x) else f"{x: .3e}",
    )
    LOG.info("%s\n%s", name, formatted)

def _summarise_significance(
    m: pd.DataFrame,
    alpha: float = 0.05,
) -> pd.Series:
    """
    Count how many off-diagonal cells per row are significant at the
    given alpha. Each cell `(row=A, col=B)` is the p-value of "B
    beats A", so the *column-wise* count answers "how many models
    does this column significantly outperform?".
    """
    return (m < alpha).sum(axis=0)
# endregion


# region: main
def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    LOG.info("Loading %d runs...", len(RUN_DIRS))
    results = load_all_runs(RUN_DIRS)

    # Sanity: model order in the loaded dict should match DEFAULT_MODEL_ORDER
    expected = [m for m in DEFAULT_MODEL_ORDER if m in RUN_DIRS]
    actual = list(results.keys())
    if actual != expected:
        LOG.warning(
            "Model order from load_all_runs (%s) differs from "
            "DEFAULT_MODEL_ORDER filtered to RUN_DIRS (%s). "
            "Matrices will use DEFAULT_MODEL_ORDER.",
            actual, expected,
        )

    # Stage 1: DM matrices.
    matrices = stage_dm_matrices(results, ANALYSIS_DIR)
    for loss, m in matrices.items():
        _log_matrix(f"{loss}-loss DM p-values", m)
        sig = _summarise_significance(m, alpha=0.05)
        LOG.info(
            "%s loss — significant wins per model (alpha=0.05): %s",
            loss, sig.to_dict(),
        )

    LOG.info("stage 1 complete. Artifacts in %s/", ANALYSIS_DIR)

    # Stage 2: per-segment metrics.
    peer_name = next(iter(results))
    spike_blocks = compute_global_spike_blocks(
        results[peer_name].forecasts, quantile=0.75,
    )
    LOG.info(
        "Identified %d spike blocks (top 25%% by per-block "
        "first-difference std): %s",
        len(spike_blocks), sorted(spike_blocks),
    )
    seg_df = stage_per_segment(
        results, ANALYSIS_DIR, spike_blocks=spike_blocks,
    )
    # Quick aggregate preview: MAE per model, per segment_type
    preview = (
        seg_df[seg_df["metric"] == "mae"]
        .pivot_table(
            index=["segment_type", "segment_value"],
            columns="model",
            values="value",
        )
        .reindex(columns=[m for m in DEFAULT_MODEL_ORDER if m in results])
    )
    LOG.info("MAE per segment (preview):\n%s", preview.round(2).to_string())

    # Stage 3: residual diagnostics.
    diag_df, autocorr_df = stage_residuals(
        results, ANALYSIS_DIR, spike_blocks=spike_blocks,
    )

    # Bias preview: which (model, segment_type, segment_value)
    # combinations have a |t-stat| > 3 (significant systematic bias).
    biased = (
        diag_df.assign(abs_t=diag_df["bias_t_stat"].abs())
        .query("abs_t > 3")
        .sort_values("abs_t", ascending=False)
        [["model", "segment_type", "segment_value",
          "n_obs", "res_mean", "bias_t_stat"]]
        .head(20)
    )
    LOG.info(
        "Top 20 segments with |bias t-stat| > 3:\n%s",
        biased.to_string(index=False),
    )

    # Autocorrelation preview. P-values floor at 0 for all models at
    # this sample size, so the Q-statistic itself is the more useful
    # ranking metric
    model_order = [m for m in DEFAULT_MODEL_ORDER if m in results]
    qstat_pivot = (
        autocorr_df.pivot(index="model", columns="lag", values="lb_stat")
        .reindex(index=model_order)
    )
    pvalue_pivot = (
        autocorr_df.pivot(index="model", columns="lag", values="lb_pvalue")
        .reindex(index=model_order)
    )
    LOG.info(
        "Ljung-Box Q-statistics (lower = less residual structure):\n%s",
        qstat_pivot.to_string(float_format="%.1f"),
    )
    LOG.info(
        "Ljung-Box p-values (uniformly < 1e-300 at this N):\n%s",
        pvalue_pivot.to_string(float_format="%.3e"),
    )

    # Stage 4: visualizations.
    stage_visualizations(
        results=results,
        seg_df=seg_df,
        diag_df=diag_df,
        dm_matrices=matrices,
        spike_blocks=spike_blocks,
        out_dir=PHASE5_FIGURES_DIR,
    )

    # Stage 5: publication-ready tables.
    LOG.info("Writing publication-ready tables to %s/ ...", PHASE5_TABLES_DIR)
    stage_publication_tables(
        seg_df=seg_df,
        diag_df=diag_df,
        autocorr_df=autocorr_df,
        dm_matrices=matrices,
        out_dir=PHASE5_TABLES_DIR,
    )

    LOG.info(
        "results visualization complete. "
        "CSV artifacts in %s/, publication tables in %s/, figures in %s/",
        ANALYSIS_DIR, PHASE5_TABLES_DIR, PHASE5_FIGURES_DIR,
    )
# endregion


if __name__ == "__main__":
    main()