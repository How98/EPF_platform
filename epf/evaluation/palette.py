"""The one colour palette: models, series and the fallback cycle.

Dependency-free on purpose — `viz` (matplotlib) and `run_analysis` (deliberately
import-light) both need it, so it cannot live in either.
"""

from __future__ import annotations

import re

# Colourblind-safe qualitative palette (Wong 2011, Nature Methods 8:441).
# Yellow (#F0E442) is deliberately unused: too low-contrast on white.
_WONG = (
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#D55E00",  # vermillion
    "#0072B2",  # blue
    "#000000",  # black
)
NAIVE_COLOR = "#888888"  # neutral grey — always reads as "the baseline"

# Canonical display name -> colour, in the order figures should present them.
MODEL_COLORS: dict[str, str] = {
    "Naive":     NAIVE_COLOR,
    "LEAR":      _WONG[0],
    "LightGBM":  _WONG[1],
    "XGBoost":   _WONG[2],
    "DNN":       _WONG[3],
    "DNN-ens":   _WONG[4],
    "DNN-multi": _WONG[5],
    "DDNN":      _WONG[6],
}

# Registry names, run-directory labels and display names all reach the figures,
# so match on a normalised key rather than requiring an exact display name.
_ALIASES = {
    "naive_last_week": "Naive", "naivelastweek": "Naive", "naive": "Naive",
    "lear": "LEAR", "lightgbm": "LightGBM", "xgboost": "XGBoost",
    "dnn": "DNN", "dnnens": "DNN-ens", "dnnmulti": "DNN-multi", "ddnn": "DDNN",
}


def _canonical(name: str) -> str | None:
    """Map any model label onto a MODEL_COLORS key. Run labels arrive as
    `lear_ar_20260722222925`, so strip one trailing run-id / `_ar` suffix at a
    time — always trying the full key FIRST, or `lear` would lose its own `ar`."""
    key = re.sub(r"[^a-z0-9]", "", str(name).lower())
    while key:
        if key in _ALIASES:
            return _ALIASES[key]
        stripped = re.sub(r"(?:ar|\d{6,})$", "", key)
        if stripped == key:
            return None
        key = stripped
    return None


def color_for(name: str, fallback_index: int = 0) -> str:
    """Colour for a model label. Unknown labels get a stable cycle colour
    instead of being dropped — MODEL_COLORS is a palette, never a whitelist."""
    if str(name).lower().startswith("naive"):
        return NAIVE_COLOR
    canonical = _canonical(name)
    if canonical is not None:
        return MODEL_COLORS[canonical]
    return _WONG[fallback_index % len(_WONG)]


def palette_for(names) -> dict[str, str]:
    """Stable label -> colour map for an arbitrary set of run labels."""
    out, spare = {}, 0
    for name in names:
        known = str(name).lower().startswith("naive") or _canonical(name) is not None
        out[name] = color_for(name, spare)
        if not known:
            spare += 1
    return out



# Per-series colours for single-run charts (not models — forecast components).
# Only the dashboard reads these, and its background follows the viewer's theme:
# black vanished on dark. Bluish green passes contrast on both Streamlit surfaces
# (#FFFFFF / #0E1117) and stays CVD-separable from y_pred's blue.
SERIES_COLORS: dict[str, str] = {
    "y_true": _WONG[1],
    "y_pred": _WONG[5],
    "y_naive": NAIVE_COLOR,
    "y_pred_base": _WONG[4],
}


def ordered_models(present) -> list[str]:
    """Known models in MODEL_COLORS order, then any unrecognised label. Nothing
    is dropped: an unlisted family used to vanish from every figure silently."""
    present = list(present)
    known = [m for m in MODEL_COLORS if m in present]
    return known + [m for m in present if m not in known]
