"""The imbalance-price regimes two_stage models: the price below / at / above the DA
spot of its quarter, |price - spot| <= tol being "at". numpy only, so the live
server's drift check applies the model's own rule without loading LightGBM."""

from __future__ import annotations

import numpy as np

DOWN, AT, UP = 0, 1, 2
REGIME_NAMES = {"down": DOWN, "at": AT, "up": UP}


def regimes(spread: np.ndarray, tol: float) -> np.ndarray:
    """Regime per row of `spread` (price - spot)."""
    return np.where(spread > tol, UP, np.where(spread < -tol, DOWN, AT))


def regime_shares(spread: np.ndarray, tol: float) -> dict[str, float]:
    """Share of rows in each regime, keyed by name."""
    r = regimes(spread, tol)
    return {name: float(np.mean(r == code)) for name, code in REGIME_NAMES.items()}
