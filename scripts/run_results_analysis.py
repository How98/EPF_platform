"""

orchestration: loads all four model runs plus the
naive baseline (synthesised from any model's `y_naive` column) and
produces the cross-run analysis artifacts under `results/analysis/`.

Stage 1 (this commit) — pairwise Diebold-Mariano matrices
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
)

LOG = logging.getLogger("results_analysis")


# region: paths and run registry
RESULTS_ROOT = Path("results")
ANALYSIS_DIR = RESULTS_ROOT / "analysis"

# Single source of truth for which run directory each model name corresponds to.
RUN_DIRS: dict[str, Path | None] = {
    "Naive":    None,
    "LEAR":     RESULTS_ROOT / "lear_20260505_123557",
    "LightGBM": RESULTS_ROOT / "lightgbm_20260505_162129",
    "DNN":      RESULTS_ROOT / "dnn_20260506_102144",
    "DNN-ens":  RESULTS_ROOT / "dnn_20260506_111247",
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
    spike_quantile: float = 0.75,
) -> pd.DataFrame:
    """
    Write `per_segment_metrics.csv` to `out_dir` and return the
    long-format DataFrame for inline inspection.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Any model's forecasts work; pick the first available.
    peer_name = next(iter(results))
    spike_blocks = compute_global_spike_blocks(
        results[peer_name].forecasts,
        quantile=spike_quantile,
    )
    LOG.info(
        "Identified %d spike blocks (top %.0f%% by per-block "
        "first-difference std): %s",
        len(spike_blocks),
        (1.0 - spike_quantile) * 100,
        sorted(spike_blocks),
    )

    df = per_segment_metrics(results, spike_blocks=spike_blocks)
    out_path = out_dir / "per_segment_metrics.csv"
    df.to_csv(out_path, index=False, float_format="%.6f")
    LOG.info("  Wrote %s (%d rows)", out_path, len(df))

    # Persist the spike-block roster too, so the figure captions can
    # cite which weeks were flagged without re-running this script.
    spike_path = out_dir / "spike_blocks.csv"
    pd.Series(sorted(spike_blocks), name="block_id").to_csv(
        spike_path, index=False,
    )
    LOG.info("  Wrote %s", spike_path)

    return df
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
    seg_df = stage_per_segment(results, ANALYSIS_DIR, spike_quantile=0.75)

    # Quick aggregate preview: MAE per model, per segment_type, for
    # the discussion chapter's first-look table.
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
# endregion


if __name__ == "__main__":
    main()