import numpy as np
import pandas as pd

from epf.evaluation.mtu import hourly_to_quarters


def test_split_preserves_hourly_mean_follows_ramp_and_respects_gaps():
    idx = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    # 03:00 missing: 02:00 must take a one-sided slope, not one across the gap.
    h = pd.Series([10.0, 20.0, 40.0, 0.0], index=idx).drop(idx[3])
    h.loc[pd.Timestamp("2026-01-01 04:00", tz="UTC")] = 100.0

    q = hourly_to_quarters(h)

    assert len(q) == 4 * len(h)
    assert np.allclose(q.resample("1h").mean().dropna(), h.sort_index())
    first = q[:4].to_numpy()
    assert (np.diff(first) > 0).all()             # rising ramp -> rising quarters
    assert np.allclose(q["2026-01-01 04:00":], 100.0)  # isolated hour stays flat
    assert np.allclose(q["2026-01-01 02:00":"2026-01-01 02:45"].diff().dropna(),
                       2.0 * 20.0 / 4)             # one-sided slope 40-20
