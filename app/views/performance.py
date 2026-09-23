"""Visual analysis of walk-forward evaluation runs under `results/*/`.

Two modes sharing one loader:
  • pick a single run  -> deep-dive diagnostics (error over time / by hour-day /
    residual bias / price context) that point at *where* the model is weak;
  • add runs under "Compare with" -> cross-model aggregates (metrics table,
    Diebold-Mariano significance heatmaps, error profiles, per-block timeline,
    spike-vs-calm) — the thesis results-analysis figures, made interactive.
Heavy compute is reused from epf.evaluation.compare/viz; only rendering lives here.

This page answers "which model is better, and where" — it reads only `results/`
and never opens the database. The *published* daily forecast is the Day-ahead
price page; these are backtests and must not be read as today's prediction.
"""

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from epf import READONLY
from epf.ui import RESULTS_DIR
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

st.title("Model performance")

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

