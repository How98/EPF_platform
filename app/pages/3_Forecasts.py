"""The latest daily forecast (operational/*/), visual analysis of model forecast
runs (results/*/), plus running new ones.

The "Analyse a run" tab has two modes that share one loader:
  • pick a single run  -> deep-dive diagnostics (error over time / by hour-day /
    residual bias / price context) that point at *where* the model is weak;
  • add runs under "Compare with" -> cross-model aggregates (metrics table,
    Diebold-Mariano significance heatmaps, error profiles, per-block timeline,
    spike-vs-calm) — the thesis results-analysis figures, made interactive.
Heavy compute is reused from epf.evaluation.compare/viz; only rendering lives here.
"""

import contextlib
import logging
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from epf import FEATURES_DIR, OPERATIONAL_DIR, PROJECT_ROOT, READONLY
from epf.ui import RESULTS_DIR, live_log
from epf.evaluation import viz  # noqa: F401 — applies the thesis matplotlib style on import
from epf.evaluation.compare import (
    DK1_TIMEZONE,
    compute_global_spike_blocks,
    per_segment_metrics,
    residual_autocorrelation,
    residual_diagnostics,
)
from epf.evaluation.palette import SERIES_COLORS
from epf.evaluation.run_analysis import (
    align_results,
    build_palette,
    discover_runs,
    label_runs,
    load_runs,
    seg_pivot,
)

st.set_page_config(page_title="Forecasts", page_icon="📈", layout="wide")
st.title("📈 Forecasts")

TZ = DK1_TIMEZONE  # ponytail: segment tz is DK1's CET; per-region tz is the upgrade path.
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Matplotlib figures that read on the light AND the dark theme without knowing
# which one the viewer has: st.context.theme is unreliable on a session's first
# run (streamlit#11920), i.e. on exactly the first page a visitor sees. So a
# transparent background plus the one grey with the best worst-case contrast on
# both surfaces (#7A7A7A: 4.3:1 on #FFFFFF, 4.4:1 on #0E1117).
# ponytail: rcParams are process-global; fine while this page is the only plotter
# in the server process.
INK = "#7A7A7A"
plt.rcParams.update({
    "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "grid.color": INK,
})



def list_runs() -> list[Path]:
    return discover_runs(RESULTS_DIR) if RESULTS_DIR.exists() else []


def _metric_cards(metrics: dict) -> None:
    order = [k for k in ("mae", "rmse", "smape", "rmae") if k in metrics]
    for col, k in zip(st.columns(len(order)), order):
        v = metrics[k]
        col.metric(k.upper(), f"{v:.3f}" if pd.notna(v) else "—")


def _colors(df: pd.DataFrame, palette: dict) -> list[str]:
    return [palette.get(c, "#888888") for c in df.columns]


# ── single-run deep dive ────────────────────────────────────────────────────
def render_single(label: str, path: Path) -> None:
    results = load_runs({label: path}, include_naive=True)  # -> {Naive, label}
    res = results[label]
    naive = results["Naive"]
    f = res.forecasts
    color = build_palette([label])[label]
    spike = compute_global_spike_blocks(f)
    seg = per_segment_metrics(results, spike_blocks=spike)

    t_over, t_time, t_prof, t_res, t_ctx, t_meta = st.tabs(
        ["Overview", "Errors over time", "Error profile",
         "Residuals & bias", "Price context", "Metadata"])

    with t_over:
        _metric_cards(res.metrics)
        idx = f.index
        lo, hi = idx.min().date(), idx.max().date()
        dr = st.date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi)
        mask = (idx.date >= dr[0]) & (idx.date <= dr[-1])
        view = f.loc[mask]
        present = [c for c in ("y_true", "y_pred", "y_pred_base", "y_naive") if c in view.columns]
        chosen = st.multiselect("Series", present,
                                default=[c for c in present if c != "y_naive"])
        if chosen:
            st.line_chart(view[chosen], color=[SERIES_COLORS[c] for c in chosen])

        st.caption("Calibration — predicted vs actual (points on the diagonal are perfect).")
        r = f[["y_true", "y_pred"]].dropna()
        fig, ax = plt.subplots(figsize=(3.4, 3.4))
        ax.scatter(r["y_true"], r["y_pred"], s=4, alpha=0.15, color=color, linewidths=0)
        lim = [float(r.min().min()), float(r.max().max())]
        ax.plot(lim, lim, color=INK, lw=0.8)
        ax.set_xlabel("Actual (€/MWh)"); ax.set_ylabel("Predicted (€/MWh)")
        ax.set_aspect("equal", "box")
        # Fixed width: "stretch" blew a square up to the full wide-layout page.
        st.pyplot(fig, width=380); plt.close(fig)

    with t_time:
        pb = res.per_block_metrics.copy()
        if "block_start" in pb.columns and "mae" in pb.columns:
            pb = pb.sort_values("block_start").set_index("block_start")
            st.caption("Per-recalibration-block MAE over the test window.")
            st.line_chart(pb[["mae"]], color=[color])
            if "rmae" in pb.columns:
                st.caption("Per-block rMAE — below the dashed 1.0 line means it beats the naive.")
                rm = pb[["rmae"]].copy(); rm["naive = 1.0"] = 1.0
                st.line_chart(rm, color=[color, "#888888"])
        else:
            st.info("No per-block metrics recorded for this run.")

        st.caption("Worst forecast days (by daily MAE) — where to look first.")
        err = (f["y_true"] - f["y_pred"]).abs()
        daily = pd.DataFrame({
            "date": f.index.tz_convert(TZ).date,
            "abs_err": err.to_numpy(), "price": f["y_true"].to_numpy(),
        })
        worst = (daily.groupby("date")
                 .agg(MAE=("abs_err", "mean"), mean_price=("price", "mean"),
                      hours=("abs_err", "size"))
                 .sort_values("MAE", ascending=False).head(12))
        st.dataframe(worst.style.format({"MAE": "{:.1f}", "mean_price": "{:.1f}"}),
                     width="stretch")

    with t_prof:
        st.caption("MAE by hour of day (model vs naive) — the naive envelope shows "
                   "where the ramps/peaks are hardest.")
        hour = seg_pivot(seg, "hour_of_day").reindex(columns=[label, "Naive"])
        st.line_chart(hour, color=_colors(hour, {label: color, "Naive": "#888888"}))

        c1, c2 = st.columns(2)
        dow = seg_pivot(seg, "day_of_week").reindex(index=range(7), columns=[label, "Naive"])
        dow.index = DOW
        c1.caption("MAE by day of week")
        c1.bar_chart(dow, stack=False, color=_colors(dow, {label: color, "Naive": "#888888"}))
        qtr = seg_pivot(seg, "quarter").reindex(columns=[label, "Naive"])
        c2.caption("MAE by quarter")
        c2.bar_chart(qtr, stack=False, color=_colors(qtr, {label: color, "Naive": "#888888"}))

    with t_res:
        c1, c2 = st.columns(2)
        resid = (f["y_true"] - f["y_pred"]).dropna().to_numpy()
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        lo, hi = np.quantile(resid, [0.005, 0.995])
        ax.hist(resid, bins=60, range=(lo, hi), color=color, rwidth=0.85)
        ax.axvline(0, color=INK, lw=0.8)
        ax.axvline(float(resid.mean()), color=INK, lw=1.0, ls="--")
        ax.set_xlabel("Residual  y_true − y_pred  (€/MWh)"); ax.set_ylabel("Count")
        ax.set_title("Residual distribution (dashed = mean bias)")
        c1.pyplot(fig); plt.close(fig)

        diag = residual_diagnostics(results, spike_blocks=spike)
        pq = (diag[diag["segment_type"] == "price_quantile"]
              .pivot_table(index="segment_value", columns="model", values="res_mean")
              .reindex(columns=[label, "Naive"]))
        c2.caption("Mean residual by price quartile (P1 low → P4 high). "
                   "Positive = under-forecast; a downward slope = it clips spikes.")
        c2.bar_chart(pq, stack=False, color=_colors(pq, {label: color, "Naive": "#888888"}))

        st.caption("Residual autocorrelation (Ljung-Box). Tiny p-values = temporal "
                   "structure still left in the errors (a residual-AR layer can help).")
        lb_file = path / "ljung_box.csv"
        if lb_file.exists():
            st.dataframe(pd.read_csv(lb_file), width="stretch", hide_index=True)
        else:
            try:
                st.dataframe(residual_autocorrelation({label: res}),
                             width="stretch", hide_index=True)
            except Exception as exc:  # too few rows / gaps
                st.info(f"Autocorrelation unavailable: {exc}")

    with t_ctx:
        st.caption("What the prices looked like over this test window — context for "
                   "the errors above.")
        y = f["y_true"].dropna()
        c1, c2 = st.columns(2)
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        ax.hist(y.to_numpy(), bins=60, color="#0072B2", rwidth=0.85)
        ax.axvline(0, color=INK, lw=0.7)
        ax.set_xlabel("Price (€/MWh)"); ax.set_ylabel("Count")
        ax.set_title("Price distribution")
        c1.pyplot(fig); plt.close(fig)

        loc = y.index.tz_convert(TZ)
        prof = pd.DataFrame({"price": y.to_numpy()},
                            index=pd.Index(loc.hour, name="hour")).groupby("hour")["price"].mean()
        c2.caption("Mean price by hour of day (CET)")
        c2.line_chart(prof, color=["#0072B2"])

    with t_meta:
        meta_path = path / "metadata.yaml"
        if meta_path.exists():
            st.json(yaml.safe_load(meta_path.read_text()))
        with st.expander("Raw forecasts"):
            st.dataframe(f, width="stretch")


# ── cross-model comparison ──────────────────────────────────────────────────
def render_compare(labelled: dict[str, Path], include_naive: bool) -> None:
    results = load_runs(labelled, include_naive=include_naive)
    aligned, common = align_results(results)
    if len(common) == 0:
        st.error("Selected runs share no timestamps — pick runs from the same test window.")
        return
    palette = build_palette(aligned)
    sizes = {k: int(v.forecasts.index.notna().sum()) for k, v in results.items()}
    st.caption(f"Aligned on {len(common)} shared hours "
               f"({common.min():%Y-%m-%d} → {common.max():%Y-%m-%d}). "
               f"Per-run rows before alignment: {sizes}.")

    try:
        spike = compute_global_spike_blocks(next(iter(aligned.values())).forecasts)
        seg = per_segment_metrics(aligned, spike_blocks=spike)
    except ValueError as exc:
        st.error(f"Runs aren't comparable (different target/window): {exc}")
        return

    t_met, t_dm, t_prof, t_time = st.tabs(
        ["Metrics", "Significance (DM)", "Error profile", "Timeline"])

    with t_met:
        table = pd.DataFrame({k: v.metrics for k, v in aligned.items()}).T
        table = table[[c for c in ("mae", "rmse", "smape", "rmae") if c in table.columns]]
        st.caption("Global metrics on the shared window — best per column highlighted "
                   "(lower is better for all four).")
        st.dataframe(table.style.highlight_min(axis=0, color="#1b5e20").format("{:.3f}"),
                     width="stretch")

    with t_dm:
        if len(aligned) < 2:
            st.info("Add at least one more run to compare.")
        else:
            st.caption("Diebold-Mariano one-sided p-values: a green cell means the "
                       "**column** model significantly beats the **row** model "
                       "(p < 0.05). Grey diagonal = self.")
            from epf.evaluation.compare import pairwise_dm_matrix
            mats = {loss: pairwise_dm_matrix(aligned, loss=loss)
                    for loss in ("squared", "absolute")}
            with tempfile.TemporaryDirectory() as td:
                _, png = viz.figure_dm_heatmap(mats, Path(td))
                st.image(str(png))

    with t_prof:
        st.caption("MAE by hour of day.")
        hour = seg_pivot(seg, "hour_of_day").reindex(columns=list(aligned))
        st.line_chart(hour, color=_colors(hour, palette))
        c1, c2 = st.columns(2)
        dow = seg_pivot(seg, "day_of_week").reindex(index=range(7), columns=list(aligned))
        dow.index = DOW
        c1.caption("MAE by day of week")
        c1.bar_chart(dow, stack=False, color=_colors(dow, palette))
        diag = residual_diagnostics(aligned, spike_blocks=spike)
        pq = (diag[diag["segment_type"] == "price_quantile"]
              .pivot_table(index="segment_value", columns="model", values="res_mean")
              .reindex(columns=list(aligned)))
        c2.caption("Mean residual by price quartile (bias)")
        c2.bar_chart(pq, stack=False, color=_colors(pq, palette))

        wr = seg_pivot(seg, "block_regime").reindex(columns=list(aligned))
        if not wr.empty:
            st.caption("MAE on calm vs. spike recalibration blocks (top quartile by intra-block volatility).")
            st.dataframe(wr.T.style.format("{:.2f}"), width="stretch")

    with t_time:
        st.caption("Per-block MAE over time (each run overlaid by block date).")
        cols = {}
        for name, r in results.items():
            pb = r.per_block_metrics
            if {"block_start", "mae"} <= set(pb.columns):
                s = pb.dropna(subset=["block_start"]).set_index("block_start")["mae"]
                cols[name] = s.groupby(level=0).mean()
        if cols:
            timeline = pd.concat(cols, axis=1).sort_index()
            st.line_chart(timeline, color=_colors(timeline, palette))
        else:
            st.info("No per-block metrics available for the selected runs.")


tab_latest, tab_view, tab_run, tab_params = st.tabs(
    ["Latest forecast", "Analyse a run", "Run a forecast", "Hyperparameters"])

# ── Latest daily forecast (operational/) ────────────────────────────────────
with tab_latest:
    # Daily runs are named <model>_<YYYYMMDD> (the forecast date). Sort on that
    # suffix, not mtime: re-running a day rewrites files in place, which leaves the
    # directory's mtime behind.
    daily = sorted(discover_runs(OPERATIONAL_DIR) if OPERATIONAL_DIR.exists() else [],
                   key=lambda p: p.name.rsplit("_", 1)[-1], reverse=True)
    if not daily:
        st.info("No daily forecast has been published yet.")
    else:
        run = st.selectbox(
            "Forecast", daily,
            format_func=lambda p: "{} · {}".format(*p.name.rsplit("_", 1)))
        f = pd.read_parquet(run / "forecasts.parquet", columns=["y_true", "y_pred"])
        f.index = f.index.tz_convert(TZ).tz_localize(None)  # naive local: charts don't re-shift it
        ahead = f[f["y_true"].isna()]
        settled = f.dropna(subset=["y_true"])

        c1, c2 = st.columns(2)
        c1.metric("Hours forecast ahead", len(ahead))
        mae = (settled["y_true"] - settled["y_pred"]).abs().mean()
        c2.metric("MAE on the settled hours (€/MWh)", f"{mae:.1f}" if len(settled) else "—")

        st.caption("Day-ahead price, Copenhagen time. Where the actual line stops, the "
                   "auction has not cleared yet; the forecast beyond it is the prediction. "
                   "Every forecast was made without seeing that hour's price.")
        st.line_chart(f.rename(columns={"y_true": "Actual", "y_pred": "Forecast"}),
                      color=[SERIES_COLORS["y_true"], SERIES_COLORS["y_pred"]],
                      y_label="€/MWh")
        if len(ahead):
            st.dataframe(ahead[["y_pred"]].rename(columns={"y_pred": "Forecast (€/MWh)"})
                         .rename_axis("Hour").style.format("{:.2f}"), width="stretch")

# ── Analyse a run ───────────────────────────────────────────────────────────
with tab_view:
    runs = list_runs()
    if not runs:
        st.warning("No evaluation runs found"
                   + ("." if READONLY else f" under `{RESULTS_DIR}`."))
    else:
        rel = {str(p.relative_to(RESULTS_DIR)): p for p in runs}
        primary_key = st.selectbox("Run", list(rel), format_func=lambda s: s)
        primary = rel[primary_key]

        others = [k for k in rel if k != primary_key]
        compare_keys = st.multiselect(
            "Compare with (optional)", others,
            help="Select one or more other runs to switch to cross-model comparison. "
                 "Runs must share the same test window.")

        if compare_keys:
            include_naive = st.checkbox("Include naive baseline", value=True)
            chosen = [primary] + [rel[k] for k in compare_keys]
            render_compare(label_runs(chosen, RESULTS_DIR), include_naive)
        else:
            render_single(primary.name, primary)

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


# ── Best hyperparameters per model · region · season ───────────────────────
# Written before the run tab on purpose: the READONLY guard below calls st.stop(),
# which halts the whole script run, so anything written after it would never
# render. Tabs display in the order st.tabs() declared them, not write order.
with tab_params:
    from epf.models.param_store import STORE_PATH, delete_entry, load_store

    st.caption(
        "Best hyperparameters found by Optuna per model · region · season. A run "
        "reuses its season's stored entry without searching; only seasons missing "
        "here trigger a search (max 4 per year)."
        + ("" if READONLY else
           f" Stored in `{STORE_PATH.name}`. Delete an entry to force a fresh "
           "search on the next run.")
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
                    # Read-only: a public delete would force a paid Optuna search.
                    if not READONLY and st.button("Delete", key=f"del {label}"):
                        delete_entry(m_name, m_region, m_season)
                        st.rerun()


with tab_run:
    if READONLY:
        # The import below pulls torch/LightGBM/XGBoost (~800 MB resident) into
        # the web process. The scheduled daily update runs models in a subprocess
        # instead, so the server never carries that memory.
        st.info(
            "Running a forecast from the browser is disabled in this deployment. "
            "The scheduled daily update publishes forecasts automatically — see "
            "the **Latest forecast** tab."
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
        st.success(f"Run written to `{run_name}` — see the **Analyse a run** tab.")
        cols = st.columns(len(metrics))
        for col, (k, v) in zip(cols, metrics.items()):
            col.metric(k.upper(), f"{v:.3f}")

