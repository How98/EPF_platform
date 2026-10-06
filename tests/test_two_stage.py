"""Two-stage imbalance model (E3): regime mixture around the spot."""

import numpy as np
import pandas as pd

from epf.models.base import ModelConfig
from epf.models.two_stage import TwoStageForecaster, mixture_quantiles

PARAMS = {"spot_col": "spot", "n_estimators": 200, "early_stopping_rounds": 20,
          "side_levels": [0.1, 0.5, 0.9], "n_percentiles": 9,
          "classifier": {"learning_rate": 0.1, "num_leaves": 7, "num_threads": 1},
          "regressor": {"learning_rate": 0.1, "num_leaves": 7, "num_threads": 1}}


def test_mixture_quantiles_split_the_mass_by_regime():
    p = np.array([[0.3, 0.2, 0.5]])                  # down 0-0.3, at 0.3-0.5, up 0.5-1
    side = np.array([0.1, 0.5, 0.9])
    qd, qu = np.array([[-30.0, -20.0, -10.0]]), np.array([[10.0, 40.0, 70.0]])
    out = mixture_quantiles(p, qd, qu, side, np.array([0.15, 0.4, 0.75, 0.99]))[0]
    assert out[0] == -20.0                           # 0.15 / 0.3 = the down median
    assert out[1] == 0.0                             # inside the at-spot atom
    assert out[2] == 40.0                            # (0.75 - 0.5) / 0.5 = the up median
    assert out[3] == 70.0                            # held flat beyond the top level


def test_two_stage_learns_regime_and_spreads():
    rng = np.random.default_rng(0)
    n = 6000
    X = pd.DataFrame({"spot": rng.normal(80, 20, n), "state": rng.integers(-1, 2, n)})
    y = X["spot"] + np.select([X["state"] > 0, X["state"] < 0], [50.0, -30.0], 0.0)
    m = TwoStageForecaster(ModelConfig(name="two_stage", params=PARAMS)).fit(X, pd.Series(y))
    pred = m.predict(X)
    assert np.abs(pred - y).mean() < 2.0                       # regime known -> near exact
    assert np.abs(m._last_mean_pred - y).mean() < 2.0
    assert np.abs(m._last_extra_cols["y_pred_mixmed"] - y).mean() < 2.0
    assert set(m._last_extra_cols) >= {"p_down", "p_at", "p_up"}
    q = np.column_stack([m._last_quantiles[l] for l in sorted(m._last_quantiles)])
    assert len(m._last_quantiles) == 9 and (np.diff(q, axis=1) >= -1e-9).all()  # monotone
