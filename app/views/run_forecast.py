"""Run a walk-forward evaluation in-process, with the harness logs streaming live.

Split out of the old Forecasts page. Dev-only: the imports below pull
torch/LightGBM/XGBoost (~800 MB resident) into the web process, which is exactly
what the deployment's subprocess model exists to avoid.
"""

import contextlib
import logging
import sys

import pandas as pd
import streamlit as st

from epf import FEATURES_DIR, PROJECT_ROOT, READONLY
from epf.ui import RESULTS_DIR, live_log

st.title("Run a forecast")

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


if READONLY:
    # The import below pulls torch/LightGBM/XGBoost (~800 MB resident) into
    # the web process. The scheduled daily update runs models in a subprocess
    # instead, so the server never carries that memory.
    st.info(
        "Running a forecast from the browser is disabled in this deployment. "
        "The scheduled daily update publishes forecasts automatically — see "
        "the **Day-ahead price** page."
    )
    st.stop()

from epf.evaluation.orchestrate import (
    DEFAULT_CONFIG_PATH, available_models, load_full_config, run_from_config,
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
model_name = c2.selectbox("Model", available_models())
residual = st.checkbox(
    "Residual-AR correction",
    help="Wrap the model in the seasonal-lag AR layer (epf/models/residual.py). "
         "Not applicable to the naive benchmark.",
    disabled=(model_name == "naive_last_week"),
)

region = region_cfg.stem.removesuffix("_features")
artifact_path = FEATURES_DIR / f"features_{region}_hourly.parquet"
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
    st.success(f"Run written to `{run_name}` — see **Model performance**.")
    cols = st.columns(len(metrics))
    for col, (k, v) in zip(cols, metrics.items()):
        col.metric(k.upper(), f"{v:.3f}")

