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


def test_two_stage_tunes_each_stage_once_per_season(tmp_path, monkeypatch):
    from epf.models import param_store
    monkeypatch.setattr(param_store, "STORE_PATH", tmp_path / "store.yaml")
    rng = np.random.default_rng(1)
    n = 3000
    idx = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    X = pd.DataFrame({"spot": rng.normal(80, 20, n), "state": rng.integers(-1, 2, n)}, index=idx)
    y = pd.Series(X["spot"] + np.select([X["state"] > 0, X["state"] < 0], [50.0, -30.0], 0.0))
    params = {**PARAMS, "side_levels": [0.5], "tuning": {"n_trials": 2},
              "search_space": {"num_leaves": {"distribution": "int_uniform", "low": 4, "high": 8}}}
    cfg = ModelConfig(name="two_stage", region="r", params=params)
    m = TwoStageForecaster(cfg).fit(X, y).fit(X, y)              # same season: one search
    assert len(m._best_params_history) == 1
    stored = param_store.load_best("two_stage", "r", "winter")
    assert set(stored) == {"classifier", "down", "up"} and 4 <= stored["up"]["num_leaves"] <= 8
    assert not TwoStageForecaster(cfg).fit(X, y)._best_params_history  # a new model loads it


def test_recency_weights_follow_a_level_shift_and_month_keys_the_store(tmp_path, monkeypatch):
    from epf.models import param_store
    monkeypatch.setattr(param_store, "STORE_PATH", tmp_path / "store.yaml")
    rng = np.random.default_rng(2)
    n = 6000                                                   # ~62 days
    idx = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    X = pd.DataFrame({"spot": rng.normal(80, 20, n), "state": np.ones(n)}, index=idx)
    X.iloc[::3, 1] = 0                                         # keep an at-spot regime
    up = np.where(np.arange(n) < n // 2, 50.0, 10.0)           # the up spread drops mid-sample
    y = pd.Series(X["spot"] + np.where(X["state"] > 0, up, 0.0) + rng.normal(0, 1, n), index=idx)
    head = X.iloc[[-1]].assign(state=1.0)
    lift = lambda p: float(TwoStageForecaster(ModelConfig(name="two_stage", params={
        **PARAMS, "side_levels": [0.5], **p})).fit(X, y).predict(head)[0] - head["spot"].iloc[0])
    recent, flat = lift({"recency_half_life_days": 3}), lift({})
    assert abs(recent - 10) < 1 and abs(recent - 10) < abs(flat - 10)   # recent level dominates
    params = {**PARAMS, "side_levels": [0.5], "tuning": {"n_trials": 1, "period": "month"},
              "search_space": {"num_leaves": {"distribution": "int_uniform", "low": 4, "high": 8}}}
    TwoStageForecaster(ModelConfig(name="two_stage", region="r", params=params)).fit(X, y)
    assert param_store.load_best("two_stage", "r", "2026-03") is not None
