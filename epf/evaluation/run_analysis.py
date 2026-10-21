"""Pure helpers for the "Analyse a run" page: discover runs on disk, label them
and align them to a shared timestamp index (loading is `compare.load_all_runs`).
No Streamlit here — rendering stays in the page; the heavy compute is
reused from `compare`/`viz`. Kept import-light so it stays unit-testable."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .metrics import all_metrics
from .reports import EvaluationResult


def discover_runs(results_dir: Path, max_depth: int = 2) -> list[Path]:
    """Directories holding a `forecasts.parquet` up to `max_depth` levels under
    `results_dir` (so archived runs like `thesis_old_analysis/<run>` show up),
    newest first."""
    runs: set[Path] = set()
    for f in results_dir.rglob("forecasts.parquet"):
        # parts include the filename; depth 1 == direct child dir.
        if len(f.relative_to(results_dir).parts) <= max_depth + 1:
            runs.add(f.parent)
    return sorted(runs, key=lambda d: d.stat().st_mtime, reverse=True)


def label_runs(paths, results_dir: Path) -> dict[str, Path]:
    """Short unique label per run: the leaf directory name, falling back to the
    path relative to `results_dir` when two selections share a leaf name."""
    leaves = [p.name for p in paths]
    out: dict[str, Path] = {}
    for p in paths:
        lbl = p.name if leaves.count(p.name) == 1 else str(p.relative_to(results_dir))
        out[lbl] = p
    return out


def common_index(results: dict[str, EvaluationResult]) -> pd.DatetimeIndex:
    """Intersection of every run's forecast index (sorted)."""
    idxs = [r.forecasts.index for r in results.values()]
    common = idxs[0]
    for i in idxs[1:]:
        common = common.intersection(i)
    return common.sort_values()


def align_results(
    results: dict[str, EvaluationResult],
) -> tuple[dict[str, EvaluationResult], pd.DatetimeIndex]:
    """Subset every run to the shared timestamp index so paired comparisons
    (Diebold-Mariano, per-segment) are valid. Metrics are recomputed on the
    shared window; `per_block_metrics` is kept as-is (the timeline overlays by
    date and needs no alignment). Returns (aligned, common_index)."""
    common = common_index(results)
    aligned: dict[str, EvaluationResult] = {}
    for name, r in results.items():
        f = r.forecasts.reindex(common)
        y_naive = f["y_naive"].to_numpy() if "y_naive" in f.columns else None
        aligned[name] = EvaluationResult(
            forecasts=f,
            metrics=all_metrics(f["y_true"].to_numpy(), f["y_pred"].to_numpy(), y_naive),
            per_block_metrics=r.per_block_metrics,
            model_name=r.model_name,
        )
    return aligned, common


def seg_pivot(seg_df: pd.DataFrame, segment_type: str, metric: str = "mae") -> pd.DataFrame:
    """Pivot the long per-segment table to index=segment_value, columns=model."""
    d = seg_df[(seg_df["segment_type"] == segment_type) & (seg_df["metric"] == metric)]
    return d.pivot_table(index="segment_value", columns="model", values="value")
