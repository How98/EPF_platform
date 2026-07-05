"""Visual analysis of model forecast runs (results/*/), plus a placeholder to run new ones."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `common` importable

import yaml
import pandas as pd
import streamlit as st

from common import RESULTS_DIR

st.set_page_config(page_title="Forecasts", page_icon="📈", layout="wide")
st.title("📈 Forecasts")


def list_runs() -> list:
    if not RESULTS_DIR.exists():
        return []
    return sorted(p for p in RESULTS_DIR.iterdir()
                  if (p / "forecasts.parquet").exists())


tab_view, tab_run = st.tabs(["Analyse a run", "Run a forecast"])

# ── Visual analysis ────────────────────────────────────────────────────────
with tab_view:
    runs = list_runs()
    if not runs:
        st.warning(f"No forecast runs found under `{RESULTS_DIR}`.")
    else:
        run = st.selectbox("Run", runs, format_func=lambda p: p.name)

        meta_path, metrics_path = run / "metadata.yaml", run / "metrics.yaml"
        if metrics_path.exists():
            metrics = yaml.safe_load(metrics_path.read_text())
            cols = st.columns(len(metrics))
            for col, (k, v) in zip(cols, metrics.items()):
                col.metric(k.upper(), f"{v:.3f}")
        if meta_path.exists():
            with st.expander("Run metadata"):
                st.json(yaml.safe_load(meta_path.read_text()))

        df = pd.read_parquet(run / "forecasts.parquet")
        idx = pd.to_datetime(df.index)

        lo, hi = idx.min().date(), idx.max().date()
        dr = st.date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi)
        mask = (idx.date >= dr[0]) & (idx.date <= dr[-1])
        view = df.loc[mask]

        series_cols = [c for c in ("y_true", "y_pred", "y_naive") if c in view.columns]
        chosen = st.multiselect("Series", series_cols, default=series_cols)
        if chosen:
            st.line_chart(view[chosen])

        with st.expander("Raw forecasts"):
            st.dataframe(view, width="stretch")

# ── Placeholder: run a new forecast ────────────────────────────────────────
with tab_run:
    st.info(
        "Running forecasts from the UI is not wired up yet. The training/model code "
        "(`models/`, `evaluation/`) needs adapting to the reworked database first. "
        "For now, run forecasts via the existing scripts (e.g. `scripts/run_evaluation.py`) "
        "and view the results in the **Analyse a run** tab."
    )
    st.selectbox("Model", ["dnn", "dnn_multi", "lear", "lightgbm", "naive"], disabled=True)
    st.button("Run forecast", disabled=True)
