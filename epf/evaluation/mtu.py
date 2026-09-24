from __future__ import annotations

import numpy as np
import pandas as pd

RAMP_COEF = 2.0

_POS = (np.arange(4) - 1.5) / 4


def hourly_to_quarters(hourly: pd.Series, coef: float = RAMP_COEF) -> pd.Series:
    """Split an hourly (:00-stamped, UTC) series into 15-minute quarters."""
    if hourly.empty:
        return hourly
    grid = hourly.sort_index().asfreq("h")  # a gap becomes NaN, so no slope spans it
    ahead, behind = grid.shift(-1) - grid, grid - grid.shift(1)
    # Centred where both neighbours exist; one-sided at an edge; flat if isolated.
    slope = ((ahead + behind) / 2).fillna(ahead).fillna(behind).fillna(0.0)
    n = len(grid)
    idx = grid.index.repeat(4) + pd.to_timedelta(np.tile([0, 15, 30, 45], n), unit="min")
    values = np.repeat(grid.to_numpy(), 4) + coef * np.repeat(slope.to_numpy(), 4) * np.tile(_POS, n)
    return pd.Series(values, index=idx, name=hourly.name).dropna()
