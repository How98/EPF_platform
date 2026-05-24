"""
evaluation.viz
==============
Cross-run visualization for result analysis. Produces six figures that
anchor the discussion-chapter findings
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import Mapping, Sequence
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from .reports import EvaluationResult

LOG = logging.getLogger(__name__)


# region: style and palette
BASE_BLACK     = "#000000"
BASE_ORANGE    = "#E69F00"
BASE_SKY_BLUE  = "#56B4E9"
BASE_GREEN     = "#009E73"
BASE_YELLOW    = "#F0E442"  
BASE_BLUE      = "#0072B2"
BASE_VERMILION = "#D55E00"
BASE_PURPLE    = "#CC79A7"

MODEL_COLORS: dict[str, str] = {
    "Naive":    "#888888",          # neutral grey, signals "baseline"
    "LEAR":     BASE_ORANGE,
    "LightGBM": BASE_GREEN,
    "DNN":      BASE_SKY_BLUE,
    "DNN-ens":  BASE_VERMILION,
    "DNN-multi": BASE_PURPLE
}

def _apply_style() -> None:
    """
    Pin matplotlib rcParams. Called at module import. Idempotent.
    """
    plt.rcParams.update({
        # Fonts: serif with CM math, mirroring LaTeX defaults 
        "font.family":        "serif",
        "font.size":          10.0,
        "mathtext.fontset":   "cm",
        "axes.labelsize":     10.0,
        "axes.titlesize":     11.0,
        "xtick.labelsize":     9.0,
        "ytick.labelsize":     9.0,
        "legend.fontsize":     9.0,
        "figure.titlesize":   12.0,
        # Layout: tight by default, with sensible padding.
        "figure.constrained_layout.use": True,
        # Saving: 300 dpi raster, vector PDF, no extraneous whitespace.
        "savefig.dpi":        300,
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.05,
        # Axes: no top/right spines for a cleaner look.
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.grid":          True,
        "grid.alpha":         0.25,
        "grid.linewidth":     0.5,
    })

_apply_style()

def _save(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    """
    Write `fig` to `{out_dir}/{stem}.pdf` and `{out_dir}/{stem}.png`.
    Returns the two paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    return pdf_path, png_path

def _ordered_models(present: Sequence[str]) -> list[str]:
    """Filter MODEL_COLORS keys to those present, preserving order."""
    return [m for m in MODEL_COLORS if m in present]
# endregion

# region: DM heatmap
def figure_dm_heatmap(
    matrices: Mapping[str, pd.DataFrame],
    out_dir: Path,
    *,
    significance_threshold: float = 0.05,
    stem: str = "dm_heatmap",
) -> tuple[Path, Path]:
    """
    Side-by-side asymmetric DM-test p-value heatmaps, one per loss.

    Color encoding: matches the epftoolbox convention where the heatmap reads at a glance:
    "green column = significant winner over the corresponding row".
    """
    n_panels = len(matrices)
    fig, axes = plt.subplots(
        1, n_panels, figsize=(5.4 * n_panels, 4.6), squeeze=False,
    )
    axes = axes[0]

    # log10 transform: p=0.05 -> -1.30, p=0.5 -> -0.30, p=0.95 -> -0.022.
    threshold_log = np.log10(significance_threshold)
    vmin, vmax = -3.0, 0.0
    cmap = plt.get_cmap("RdYlGn_r")

    for ax, (loss_name, matrix) in zip(axes, matrices.items()):
        models = list(matrix.index)
        p_floor = 10 ** (vmin - 1.0)  # 10x below the displayed range
        clipped_p = np.clip(matrix.to_numpy().astype(float), p_floor, 1.0)
        log_matrix = np.log10(clipped_p)
        log_matrix = np.clip(log_matrix, vmin, vmax)

        im = ax.imshow(
            log_matrix,
            cmap=cmap,
            vmin=vmin, vmax=vmax,
            aspect="equal",
        )

        # Annotate each cell with the actual p-value. 
        n = len(models)
        for i in range(n):
            for j in range(n):
                p = matrix.iat[i, j]
                if np.isnan(p):
                    ax.add_patch(
                        plt.Rectangle(
                            (j - 0.5, i - 0.5), 1, 1,
                            facecolor="#dddddd",
                            hatch="///",
                            edgecolor="#999999",
                            linewidth=0,
                        )
                    )
                    continue
                logp = np.clip(
                    np.log10(max(p, p_floor)), vmin, vmax,
                )
                cell_lightness = 1.0 - abs(logp - (vmin + vmax) / 2) / (
                    (vmax - vmin) / 2
                )
                text_color = "black" if cell_lightness > 0.4 else "white"
                # Format: scientific for very small, fixed for the readable range.
                if p < p_floor:
                    label = r"$<10^{%d}$" % (int(vmin) - 1)
                elif p < 1e-3:
                    mantissa, exponent = f"{p:.0e}".split("e")
                    label = r"$10^{%d}$" % int(exponent)
                else:
                    label = f"{p:.3f}"
                ax.text(
                    j, i, label,
                    ha="center", va="center",
                    color=text_color, fontsize=9,
                )

        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(models, rotation=30, ha="right")
        ax.set_yticklabels(models)
        ax.set_xlabel("Column model (alternative: better than row)")
        ax.set_ylabel("Row model")
        ax.set_title(f"{loss_name.capitalize()}-loss DM p-values")
        ax.tick_params(length=0)
        ax.grid(False)

    cbar = fig.colorbar(
        im, ax=axes, shrink=0.85, location="right",
        label=r"$\log_{10}(p)$",
        pad=0.04,
    )
    cbar.ax.axhline(
        threshold_log, color="black", linewidth=1.0, linestyle="--",
    )
    existing_ticks = list(cbar.get_ticks())
    new_ticks = sorted(set(existing_ticks + [threshold_log]))
    cbar.set_ticks(new_ticks)
    tick_labels = [
        r"$\alpha{=}0.05$" if abs(t - threshold_log) < 1e-6 else f"{t:.1f}"
        for t in new_ticks
    ]
    cbar.set_ticklabels(tick_labels)

    return _save(fig, out_dir, stem)
# endregion

# region: figure 2 — MAE per hour and per quarter
def figure_mae_per_hour_quarter(
    seg_df: pd.DataFrame,
    out_dir: Path,
    *,
    stem: str = "mae_per_hour_quarter",
) -> tuple[Path, Path]:
    """
    Two-panel figure: MAE by hour-of-day (line plot) and by quarter
    (grouped bar chart).
    """
    mae = seg_df[seg_df["metric"] == "mae"]
    models = _ordered_models(mae["model"].unique())

    fig, (ax_hour, ax_quarter) = plt.subplots(
        1, 2, figsize=(11.0, 4.2),
        gridspec_kw={"width_ratios": [1.4, 1.0]},
    )

    # Hour-of-day panel.
    hour = mae[mae["segment_type"] == "hour_of_day"]
    for model in models:
        d = (
            hour[hour["model"] == model]
            .sort_values("segment_value")
        )
        ax_hour.plot(
            d["segment_value"].astype(int).to_numpy(),
            d["value"].to_numpy(),
            label=model,
            color=MODEL_COLORS[model],
            linewidth=1.6 if model != "Naive" else 1.2,
            linestyle="-" if model != "Naive" else "--",
            marker="o" if model != "Naive" else None,
            markersize=3.0,
        )
    ax_hour.set_xlabel("Hour of day (CET)")
    ax_hour.set_ylabel("MAE (€/MWh)")
    ax_hour.set_title("MAE by hour of day")
    ax_hour.set_xticks(range(0, 24, 3))
    ax_hour.legend(loc="upper left", frameon=False, ncol=2)

    # Quarter panel — grouped bars, naive omitted.
    quarter = mae[
        (mae["segment_type"] == "quarter") & (mae["model"] != "Naive")
    ]
    ml_models = [m for m in models if m != "Naive"]
    quarter_order = ["Q1", "Q2", "Q3", "Q4"]
    pivot = (
        quarter.pivot_table(
            index="segment_value", columns="model", values="value",
        )
        .reindex(index=quarter_order, columns=ml_models)
    )
    n_groups = len(quarter_order)
    n_bars   = len(ml_models)
    bar_w    = 0.78 / n_bars
    x_base   = np.arange(n_groups)
    for i, model in enumerate(ml_models):
        ax_quarter.bar(
            x_base + (i - (n_bars - 1) / 2) * bar_w,
            pivot[model].to_numpy(),
            width=bar_w,
            color=MODEL_COLORS[model],
            label=model,
        )
    ax_quarter.set_xticks(x_base)
    ax_quarter.set_xticklabels(quarter_order)
    ax_quarter.set_xlabel("Quarter")
    ax_quarter.set_ylabel("MAE (€/MWh)")
    ax_quarter.set_title("MAE by quarter (ML models)")
    handles_seen: dict = {}
    for ax_obj in (ax_hour, ax_quarter):
        for h, lbl in zip(*ax_obj.get_legend_handles_labels()):
            if lbl not in handles_seen:
                handles_seen[lbl] = h
    # fig.legend(
    #     handles=list(handles_seen.values()),
    #     labels=list(handles_seen.keys()),
    #     loc="outside lower center", ncol=5, frameon=False,
    # )

    return _save(fig, out_dir, stem)
# endregion

# region: figure 2b — MAE per day of week
def figure_mae_per_day_of_week(
    seg_df: pd.DataFrame,
    out_dir: Path,
    *,
    stem: str = "mae_per_day_of_week",
) -> tuple[Path, Path]:
    """
    Grouped bar chart of MAE by day of week (Mon-Sun) per model.
    Naive included as grey bars to anchor the relative comparison.
    """
    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    mae = seg_df[
        (seg_df["metric"] == "mae")
        & (seg_df["segment_type"] == "day_of_week")
    ]
    models = _ordered_models(mae["model"].unique())

    pivot = (
        mae.pivot_table(
            index="segment_value", columns="model", values="value",
        )
        .reindex(index=range(7), columns=models)
    )

    fig, ax = plt.subplots(figsize=(8.5, 4.2))

    n_groups = 7
    n_bars   = len(models)
    bar_w    = 0.82 / n_bars
    x_base   = np.arange(n_groups)
    for i, model in enumerate(models):
        ax.bar(
            x_base + (i - (n_bars - 1) / 2) * bar_w,
            pivot[model].to_numpy(),
            width=bar_w,
            color=MODEL_COLORS[model],
            label=model,
        )

    # Faint vertical band over the weekend group for quick visual reference.
    ax.axvspan(4.5, 6.5, color="#000000", alpha=0.04, linewidth=0)

    ax.set_xticks(x_base)
    ax.set_xticklabels(day_labels)
    ax.set_xlabel("Day of week (CET)")
    ax.set_ylabel("MAE (€/MWh)")
    ax.set_title("MAE by day of week")
    ax.legend(loc="upper right", frameon=False, ncol=2)

    return _save(fig, out_dir, stem)
# endregion

# region: figure 3 — MAE per block (timeline)
def figure_mae_per_block(
    results: Mapping[str, EvaluationResult],
    spike_blocks: set[int],
    out_dir: Path,
    *,
    stem: str = "mae_per_block",
) -> tuple[Path, Path]:
    """
    Timeline of per-block MAE for each model. Spike blocks
    are highlighted with a faint red shaded band so the cold-snap
    weeks are visible at a glance.The naive series is plotted but auto-clipped 
    """
    models = _ordered_models(list(results))

    fig, ax = plt.subplots(figsize=(11.0, 4.4))

    # Spike-block bands first so they sit underneath the lines.
    for b in sorted(spike_blocks):
        ax.axvspan(b - 0.5, b + 0.5, color="#D55E00", alpha=0.10, linewidth=0)

    for model in models:
        block_df = results[model].per_block_metrics
        if "mae" not in block_df.columns:
            LOG.warning("'mae' not in per_block_metrics for %s; skipping", model)
            continue
        d = block_df.sort_index()
        ax.plot(
            d.index.to_numpy(),
            d["mae"].to_numpy(),
            label=model,
            color=MODEL_COLORS[model],
            linewidth=1.4 if model != "Naive" else 1.0,
            linestyle="-" if model != "Naive" else "--",
            alpha=0.95 if model != "Naive" else 0.7,
            marker="o", markersize=2.5,
        )

    ax.set_xlabel("Block ID (weekly units)")
    ax.set_ylabel("Block MAE (€/MWh)")
    ax.set_title("Per-block MAE timeline (spike weeks shaded)")
    fig.legend(
        loc="outside lower center", ncol=5, frameon=False,
    )

    return _save(fig, out_dir, stem)
# endregion

# region: figure 4 — residual vs price quantile
def figure_residual_vs_price_quantile(
    diag_df: pd.DataFrame,
    out_dir: Path,
    *,
    stem: str = "residual_vs_price_quantile",
) -> tuple[Path, Path]:
    """
    Mean residual per price-quantile bin, with a zero reference.
    """
    pq = diag_df[diag_df["segment_type"] == "price_quantile"].copy()
    bin_order = sorted(pq["segment_value"].unique())
    models = _ordered_models(pq["model"].unique())

    fig, ax = plt.subplots(figsize=(8.0, 4.4))

    n_groups = len(bin_order)
    n_bars   = len(models)
    bar_w    = 0.82 / n_bars
    x_base   = np.arange(n_groups)
    for i, model in enumerate(models):
        d = (
            pq[pq["model"] == model]
            .set_index("segment_value")
            .reindex(bin_order)
        )
        ax.bar(
            x_base + (i - (n_bars - 1) / 2) * bar_w,
            d["res_mean"].to_numpy(),
            width=bar_w,
            color=MODEL_COLORS[model],
            label=model,
        )

    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(x_base)
    ax.set_xticklabels(bin_order)
    ax.set_xlabel("Price quantile (P1 = lowest 25%, P4 = highest 25%)")
    ax.set_ylabel(r"Mean residual $\;y_{\rm true} - \hat{y}\;$ (€/MWh)")
    ax.set_title("Heteroscedastic bias by price quantile")
    fig.legend(
        loc="outside lower center", ncol=5, frameon=False,
    )

    return _save(fig, out_dir, stem)
# endregion

# region: figure 5 — residual histograms
def figure_residual_histograms(
    results: Mapping[str, EvaluationResult],
    out_dir: Path,
    *,
    bins: int = 60,
    clip_quantile: float = 0.005,
    stem: str = "residual_histograms",
) -> tuple[Path, Path]:
    """
    1xN horizontal panels of per-model residual histograms with
    overlaid mean and zero reference lines. X-range is shared
    across panels and clipped to [q_low, q_high] to exclude outliers
    """
    models = _ordered_models(list(results))
    n = len(models)

    # Shared x-range from the union of clipped residuals.
    all_residuals = []
    per_model: dict[str, np.ndarray] = {}
    for model in models:
        f = results[model].forecasts
        r = (f["y_true"] - f["y_pred"]).to_numpy()
        r = r[np.isfinite(r)]
        per_model[model] = r
        all_residuals.append(r)
    pool = np.concatenate(all_residuals)
    x_lo = np.quantile(pool, clip_quantile)
    x_hi = np.quantile(pool, 1.0 - clip_quantile)

    fig, axes = plt.subplots(
        1, n, figsize=(2.4 * n + 0.6, 3.2), sharex=True, sharey=True,
    )
    if n == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        r = per_model[model]
        ax.hist(
            r,
            bins=bins,
            range=(x_lo, x_hi),
            color=MODEL_COLORS[model],
            edgecolor="white",
            linewidth=0.3,
        )
        ax.axvline(0, color="black", linewidth=0.7)
        ax.axvline(
            float(r.mean()), color="black", linewidth=1.0, linestyle="--",
        )
        ax.set_title(model)
        ax.set_xlabel("Residual (€/MWh)")

    axes[0].set_ylabel("Count")
    fig.suptitle(
        "Residual distributions (dashed line = mean, solid = 0)",
    )

    return _save(fig, out_dir, stem)
# endregion

# region: figure 6 — spike-week residuals (violin)
def figure_spike_residuals(
    results: Mapping[str, EvaluationResult],
    spike_blocks: set[int],
    out_dir: Path,
    *,
    stem: str = "spike_residuals",
) -> tuple[Path, Path]:
    """
    Violin-with-median plot of residuals on spike weeks only, side
    by side per model. The asymmetric upward skew shows as the wide upper bell of each violin.
    """
    models = _ordered_models(list(results))

    spike_residuals: list[np.ndarray] = []
    for model in models:
        f = results[model].forecasts
        in_spike = f["block_id"].isin(spike_blocks)
        r = (f.loc[in_spike, "y_true"] - f.loc[in_spike, "y_pred"]).to_numpy()
        r = r[np.isfinite(r)]
        spike_residuals.append(r)

    fig, ax = plt.subplots(figsize=(8.5, 4.4))

    parts = ax.violinplot(
        spike_residuals,
        positions=range(len(models)),
        showmeans=False,
        showmedians=False,
        showextrema=False,
        widths=0.78,
    )
    # Color each violin body by its model.
    for body, model in zip(parts["bodies"], models):
        body.set_facecolor(MODEL_COLORS[model])
        body.set_edgecolor("black")
        body.set_alpha(0.75)
        body.set_linewidth(0.6)

    # Overlay quartile and median lines.
    for i, r in enumerate(spike_residuals):
        q1, med, q3 = np.percentile(r, [25, 50, 75])
        # IQR box as a thick black line, median as a white dot.
        ax.vlines(i, q1, q3, color="black", linewidth=4.0)
        ax.plot(i, med, marker="o",
                markerfacecolor="white", markeredgecolor="black",
                markersize=5.0, zorder=5)
        # Whiskers at 5th/95th for an outlier-tolerant range.
        p5, p95 = np.percentile(r, [5, 95])
        ax.vlines(i, p5, p95, color="black", linewidth=1.0)

    ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
    pool = np.concatenate(spike_residuals)
    y_lo = np.percentile(pool, 1)
    y_hi = np.percentile(pool, 99)
    # Symmetric around zero gives the eye an easier reference for the asymmetry.
    y_abs = max(abs(y_lo), abs(y_hi))
    ax.set_ylim(-y_abs, y_abs)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models)
    ax.set_xlabel("Model")
    ax.set_ylabel(r"Spike-week residual $\;y_{\rm true} - \hat{y}\;$ (€/MWh)")
    ax.set_title(
        f"Residual distributions on {len(spike_blocks)} spike weeks "
        f"(top 25% volatility)"
    )

    return _save(fig, out_dir, stem)
# endregion