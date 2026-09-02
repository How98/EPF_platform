"""Pure helpers behind the Analyse-a-run page: discovery, labelling, palette,
and shared-window alignment. No Streamlit, no real DB."""

import numpy as np
import pandas as pd

from epf.evaluation.reports import EvaluationResult
from epf.evaluation.run_analysis import (
    align_results,
    build_palette,
    discover_runs,
    label_runs,
)


def _result(start: str, n: int, y_pred_offset: float = 1.0) -> EvaluationResult:
    idx = pd.date_range(start, periods=n, freq="h", tz="UTC")
    idx.name = "timestamp_utc"
    y_true = np.arange(n, dtype=float)
    f = pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": y_true + y_pred_offset,
            "y_naive": y_true + 5.0,
            "block_id": np.zeros(n, dtype=int),
            "train_size": np.full(n, 100),
        },
        index=idx,
    )
    return EvaluationResult(forecasts=f, metrics={}, per_block_metrics=pd.DataFrame(), model_name="m")


def test_label_runs_disambiguates_shared_leaf(tmp_path):
    root = tmp_path
    (root / "a" / "dnn").mkdir(parents=True)
    (root / "b" / "dnn").mkdir(parents=True)
    (root / "lear").mkdir()
    labels = label_runs([root / "a" / "dnn", root / "b" / "dnn", root / "lear"], root)
    # colliding leaf "dnn" falls back to the relative path; unique leaf stays short.
    assert set(labels) == {"a/dnn", "b/dnn", "lear"}


def test_build_palette_pins_naive_grey_and_is_distinct():
    pal = build_palette(["Naive", "dnn_ar", "lear_ar"])
    assert pal["Naive"] == "#888888"
    assert pal["dnn_ar"] != pal["lear_ar"]
    assert "#888888" not in {pal["dnn_ar"], pal["lear_ar"]}


def test_align_results_intersects_and_recomputes(tmp_path):
    # Two runs, second starts 6h later -> 6h of non-overlap on each end.
    a = _result("2024-01-01", 24)
    b = _result("2024-01-01 06:00", 24)
    aligned, common = align_results({"a": a, "b": b})
    assert len(common) == 18  # 24 - 6 shared hours
    assert common.equals(a.forecasts.index.intersection(b.forecasts.index).sort_values())
    # metrics recomputed on the shared window: |y_pred - y_true| == 1 everywhere.
    assert aligned["a"].metrics["mae"] == 1.0
    assert set(aligned["a"].forecasts.index) == set(common)


def test_discover_runs_respects_depth(tmp_path):
    empty = pd.DataFrame({"x": [1]})
    for rel in ("top", "nested/run", "too/deep/run"):
        d = tmp_path / rel
        d.mkdir(parents=True)
        empty.to_parquet(d / "forecasts.parquet")
    found = {p.relative_to(tmp_path).as_posix() for p in discover_runs(tmp_path, max_depth=2)}
    assert found == {"top", "nested/run"}  # depth-3 "too/deep/run" excluded


def test_palette_resolves_real_run_directory_names():
    """Run labels reach the figures as `<family>[_ar]_<runid>`. Each must land on
    its own family colour — `lear` must survive its own trailing 'ar'."""
    from epf.evaluation.palette import MODEL_COLORS, color_for

    expected = {
        "lear_ar_20260722222925": "LEAR",
        "xgboost_ar_20260722215246": "XGBoost",
        "dnn_multi_ar_20260724141448": "DNN-multi",
        "ddnn_20260805173649": "DDNN",
        "lightgbm": "LightGBM",
        "naive_last_week": "Naive",
        "lear": "LEAR",
    }
    for label, family in expected.items():
        assert color_for(label) == MODEL_COLORS[family], label


def test_ordered_models_keeps_unknown_families():
    """MODEL_COLORS is a palette, not a whitelist: an unlisted family must still
    appear in the figures (it used to be silently dropped)."""
    from epf.evaluation.palette import ordered_models

    out = ordered_models(["DDNN", "MysteryNet", "Naive", "LEAR"])
    assert out[0] == "Naive" and "MysteryNet" in out
    assert set(out) == {"DDNN", "MysteryNet", "Naive", "LEAR"}
