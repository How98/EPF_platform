"""Pure helpers for the "Analyse a run" page: discover runs on disk, load and
align them to a shared timestamp index, and build the palette the app renders
with. No Streamlit here — rendering stays in the page; the heavy compute is
reused from `compare`/`viz`. Kept import-light so it stays unit-testable."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .compare import build_naive_result_from_peer
from .metrics import all_metrics
from .reports import EvaluationResult, load_evaluation_result

# Colorblind-safe cycle (Wong 2011), mirroring viz.MODEL_COLORS; naive pinned grey.
_CYCLE = [
    "#E69F00", "#009E73", "#56B4E9", "#D55E00",
    "#0072B2", "#CC79A7", "#F0E442", "#000000",
]
NAIVE_LABEL = "Naive"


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


def build_palette(labels) -> dict[str, str]:
    """Assign each label a stable colour; anything named like the naive baseline
    is pinned to grey so it always reads as the benchmark."""
    out: dict[str, str] = {}
    ci = 0
    for lbl in labels:
        if str(lbl).lower().startswith("naive"):
            out[lbl] = "#888888"
        else:
            out[lbl] = _CYCLE[ci % len(_CYCLE)]
            ci += 1
    return out


def load_runs(
    labelled: dict[str, Path],
    *,
    include_naive: bool = False,
    naive_label: str = NAIVE_LABEL,
) -> dict[str, EvaluationResult]:
    """Load each labelled run; optionally prepend the naive baseline synthesised
    from the first run's `y_naive` sidecar (guarantees timestamp alignment)."""
    results = {lbl: load_evaluation_result(p) for lbl, p in labelled.items()}
    if include_naive and results:
        peer = next(iter(results.values()))
        results = {naive_label: build_naive_result_from_peer(peer, naive_label), **results}
    return results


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
