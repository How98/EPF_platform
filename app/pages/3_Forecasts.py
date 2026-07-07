"""Visual analysis of model forecast runs (results/*/), plus running new ones."""

import contextlib
import logging
import sys

import yaml
import pandas as pd
import streamlit as st

from epf import PROJECT_ROOT
from epf.ui import RESULTS_DIR, live_log

st.set_page_config(page_title="Forecasts", page_icon="📈", layout="wide")
st.title("📈 Forecasts")


def list_runs() -> list:
    if not RESULTS_DIR.exists():
        return []
    return sorted(p for p in RESULTS_DIR.iterdir()
                  if (p / "forecasts.parquet").exists())


tab_view, tab_run, tab_params = st.tabs(
    ["Analyse a run", "Run a forecast", "Hyperparameters"])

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

# ── Run a new forecast ─────────────────────────────────────────────────────
@st.cache_data
def artifact_bounds(path: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    idx = pd.read_parquet(path, columns=[]).index
    return idx.min(), idx.max()


@contextlib.contextmanager
def stream_logs(placeholder):
    """live_log + a root-logger handler so harness INFO logs stream into the page."""
    with live_log(placeholder):
        handler = logging.StreamHandler(sys.stdout)  # sys.stdout is the live writer here
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s", "%H:%M:%S"))
        root = logging.getLogger()
        old_level = root.level
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        try:
            yield
        finally:
            root.removeHandler(handler)
            root.setLevel(old_level)


with tab_run:
    from epf.evaluation.orchestrate import (
        DEFAULT_CONFIG_PATH, MODEL_REGISTRY, load_full_config, run_from_config,
    )

    region_cfgs = sorted((PROJECT_ROOT / "configs").glob("*_features.yaml"))
    if not region_cfgs:
        st.warning("No per-region config found under `configs/*_features.yaml`.")
        st.stop()

    c1, c2 = st.columns(2)
    region_cfg = c1.selectbox(
        "Region config", region_cfgs,
        format_func=lambda p: p.stem.removesuffix("_features").upper(),
    )
    model_name = c2.selectbox("Model", list(MODEL_REGISTRY))
    residual = st.checkbox(
        "Residual-AR correction",
        help="Wrap the model in the seasonal-lag AR layer (epf/models/residual.py). "
             "Not applicable to the naive benchmark.",
        disabled=(model_name == "naive_last_week"),
    )

    region = region_cfg.stem.removesuffix("_features")
    artifact_path = PROJECT_ROOT / "data" / "features" / f"features_{region}_hourly.parquet"
    if not artifact_path.exists():
        st.error(f"Artifact `{artifact_path.name}` not built yet — run "
                 f"`python -m scripts.build_features --config {region_cfg.name}` first (app closed).")
        st.stop()

    lo, hi = artifact_bounds(str(artifact_path))
    st.caption(f"Artifact range: {lo:%Y-%m-%d %H:%M} → {hi:%Y-%m-%d %H:%M} UTC")
    d1, d2 = st.columns(2)
    test_start = d1.date_input(
        "Test start", value=max(lo.date(), (hi - pd.Timedelta(days=180)).date()),
        min_value=lo.date(), max_value=hi.date(),
    )
    test_end = d2.date_input(
        "Test end (inclusive date)", value=hi.date(),
        min_value=lo.date(), max_value=hi.date(),
    )

    if st.button("Run forecast", type="primary"):
        cfg = load_full_config(DEFAULT_CONFIG_PATH, model_name=model_name)
        cfg["artifact"]["path"] = str(artifact_path)
        cfg["artifact"]["region"] = region
        cfg["output"]["root"] = str(RESULTS_DIR)
        cfg["model"]["residual_correction"] = residual
        cfg["walk_forward"]["train_start"] = str(lo.date())
        cfg["walk_forward"]["test_start"] = str(test_start)
        cfg["walk_forward"]["test_end"] = str(min(pd.Timestamp(test_end) + pd.Timedelta(hours=23), hi.tz_localize(None)))

        log_box = st.empty()
        with st.spinner("Running walk-forward evaluation…"), stream_logs(log_box):
            result, out_dir = run_from_config(cfg)

        # Rerun so the freshly written run shows up in the Analyse tab
        # (tab contents render top-down, before this run existed).
        st.session_state["last_run"] = (out_dir.name, result.metrics)
        st.rerun()

    if "last_run" in st.session_state:
        run_name, metrics = st.session_state.pop("last_run")
        st.success(f"Run written to `{run_name}` — see the **Analyse a run** tab.")
        cols = st.columns(len(metrics))
        for col, (k, v) in zip(cols, metrics.items()):
            col.metric(k.upper(), f"{v:.3f}")

# ── Best hyperparameters per model · region · season ───────────────────────
with tab_params:
    from epf.models.param_store import STORE_PATH, delete_entry, load_store

    st.caption(
        f"Best hyperparameters found by Optuna, stored in `{STORE_PATH.name}` per "
        "model · region · season. A run reuses its season's stored entry without "
        "searching; only seasons missing here trigger a search (max 4 per year). "
        "Delete an entry to force a fresh search on the next run."
    )
    store = load_store()
    if not store:
        st.info("Nothing stored yet — run a tunable model (lightgbm, dnn) and the "
                "search results will land here.")
    for m_name, regions in sorted(store.items()):
        for m_region, seasons in sorted(regions.items()):
            for m_season, entry in sorted(seasons.items()):
                label = f"{m_name} · {m_region} · {m_season}"
                with st.expander(f"{label} — tuned {entry.get('tuned_at', '?')}"):
                    st.json(entry.get("params", {}))
                    if st.button("Delete", key=f"del {label}"):
                        delete_entry(m_name, m_region, m_season)
                        st.rerun()
