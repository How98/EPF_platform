"""Offline tests for the distributional DNN (Marcjasz et al. 2023).

Two layers of checking:
  1. the hand-rolled Johnson's SU / Normal math against scipy (this is the part
     that would be silently wrong and still "train"), and
  2. the fit -> predict -> harness contract: median as y_pred, a monotone
     quantile grid, and the probabilistic metrics computed off it.

Tiny nets, no network/DB. The best-params store is monkeypatched off so tests
never touch configs/best_params.yaml.
"""

import re

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import johnsonsu, norm

from epf.evaluation.metrics import (all_metrics, coverage, crps_series,
                                    kupiec_p_value, pinball_series)
from epf.models.base import ModelConfig
from epf.models.ddnn import DDNNForecaster
from epf.models.heads import (_EPS, _unpack, mean_np, nll,
                             quantiles_np)

from test_dnn_multi import _artifact   # sibling test module (rootdir on sys.path)


@pytest.fixture(autouse=True)
def _no_store(monkeypatch):
    monkeypatch.setattr("epf.models.base.load_best", lambda *a, **k: None)
    monkeypatch.setattr("epf.models.base.save_best", lambda *a, **k: None)


def _config(distribution="jsu", n_percentiles=99):
    return ModelConfig(
        name="ddnn", target_col="price_eur_mwh", region="dk1",
        params={
            "distribution": distribution,
            "n_percentiles": n_percentiles,
            "tuning": {"n_trials": 2, "sampler": "random", "sampler_seed": 1,
                       "validation": {"method": "tail_fraction", "fraction": 0.35}},
            "search_space": {
                "n_layers": {"distribution": "int_uniform", "low": 2, "high": 2},
                "n_neurons": {"distribution": "int_uniform", "low": 16, "high": 16},
                "learning_rate": {"distribution": "log_uniform", "low": 0.01, "high": 0.01},
                "dropout_rate": {"distribution": "uniform", "low": 0.0, "high": 0.0},
                "l1_rate": {"distribution": "log_uniform", "low": 1e-8, "high": 1e-8},
                "weight_decay": {"distribution": "log_uniform", "low": 1e-8, "high": 1e-8},
                "batch_size": {"distribution": "int_uniform", "low": 4, "high": 4},
                "batch_normalization": {"distribution": "categorical", "choices": [False]},
                "activation": {"distribution": "categorical", "choices": ["relu"]},
            },
            "training": {"max_epochs": 40, "early_stopping_patience": 8,
                         "gradient_clip_norm": 1.0, "num_workers": 0},
            "ensemble": {"seeds": [42]},
            "feature_handling": {
                "per_hour_columns": ["price_eur_mwh_lag_*", "rf_*_mw_dk1",
                                     "load_forecast_mw_dk1_lag_24"],
                "per_day_columns": ["day_of_week", "month", "iso_week",
                                    "is_dst", "is_holiday"],
                "one_hot_columns": ["day_of_week", "month"],
            },
            "device": "cpu", "deterministic": True,
        },
    )


def _raw_from_params(params, distribution):
    """Invert the softplus in _unpack so a known (xi, lam, gamma, delta) can be
    fed through the head layout the loss actually consumes. _unpack computes
    softplus(raw) + _EPS, so the inverse must subtract the floor first."""
    inv_softplus = lambda x: np.log(np.expm1(x - _EPS))
    if distribution == "normal":
        mu, sigma = params
        stack = np.stack([mu, inv_softplus(sigma)], axis=-1)
    else:
        xi, lam, gamma, delta = params
        stack = np.stack(
            [xi, inv_softplus(lam), gamma, inv_softplus(delta)], axis=-1)
    return torch.tensor(stack.reshape(*stack.shape[:-2], -1), dtype=torch.float64)


def test_jsu_nll_matches_scipy():
    """The hand-rolled JSU log-density must equal scipy.stats.johnsonsu."""
    rng = np.random.default_rng(0)
    n_days, n_hours = 5, 24
    xi = rng.normal(scale=2.0, size=(n_days, n_hours))
    lam = rng.uniform(0.5, 3.0, size=(n_days, n_hours))
    gamma = rng.normal(scale=1.0, size=(n_days, n_hours))
    delta = rng.uniform(0.5, 3.0, size=(n_days, n_hours))
    y = rng.normal(scale=5.0, size=(n_days, n_hours))

    raw = _raw_from_params((xi, lam, gamma, delta), "jsu")
    got = nll(raw, torch.tensor(y, dtype=torch.float64), "jsu").item()

    # scipy: a = gamma (skew), b = delta (tail), loc = xi, scale = lam
    expected = -johnsonsu.logpdf(y, a=gamma, b=delta, loc=xi, scale=lam).mean()
    assert got == pytest.approx(expected, rel=1e-9)


def test_normal_nll_matches_scipy():
    rng = np.random.default_rng(1)
    mu = rng.normal(size=(4, 24))
    sigma = rng.uniform(0.5, 2.0, size=(4, 24))
    y = rng.normal(scale=3.0, size=(4, 24))

    raw = _raw_from_params((mu, sigma), "normal")
    got = nll(raw, torch.tensor(y, dtype=torch.float64), "normal").item()
    assert got == pytest.approx(-norm.logpdf(y, loc=mu, scale=sigma).mean(), rel=1e-9)


def test_quantiles_and_mean_match_scipy():
    """Closed-form inverse CDF and mean, both families."""
    rng = np.random.default_rng(2)
    xi = rng.normal(size=(3, 24))
    lam = rng.uniform(0.5, 2.0, size=(3, 24))
    gamma = rng.normal(size=(3, 24))
    delta = rng.uniform(1.0, 3.0, size=(3, 24))
    levels = np.array([0.05, 0.25, 0.5, 0.75, 0.95])

    got = quantiles_np((xi, lam, gamma, delta), levels, "jsu")
    for i, lvl in enumerate(levels):
        expected = johnsonsu.ppf(lvl, a=gamma, b=delta, loc=xi, scale=lam)
        assert got[..., i] == pytest.approx(expected, rel=1e-9)

    expected_mean = johnsonsu.mean(a=gamma, b=delta, loc=xi, scale=lam)
    assert mean_np((xi, lam, gamma, delta), "jsu") == pytest.approx(expected_mean, rel=1e-9)

    mu, sigma = xi, lam
    got_n = quantiles_np((mu, sigma), levels, "normal")
    assert got_n[..., 2] == pytest.approx(mu, rel=1e-9)          # median == mu
    assert mean_np((mu, sigma), "normal") == pytest.approx(mu)


def test_unpack_enforces_positive_scale():
    """Whatever the head emits, scale (and JSU's tail) come out strictly > 0."""
    raw = torch.full((2, 24 * 4), -50.0)     # extreme negatives
    xi, lam, gamma, delta = _unpack(raw, "jsu")
    assert torch.all(lam > 0) and torch.all(delta > 0)
    assert torch.isfinite(lam).all() and torch.isfinite(delta).all()
    assert xi.shape == (2, 24) and gamma.shape == (2, 24)


def test_pinball_at_median_is_half_mae():
    """PL_0.5 == |y - q| / 2, the identity that anchors the pinball formula."""
    y = np.array([1.0, -2.0, 3.5])
    q = np.array([[0.0], [0.0], [0.0]])
    got = pinball_series(y, q, np.array([0.5]))
    assert got == pytest.approx(np.abs(y) / 2.0)


def test_crps_and_coverage_on_a_known_normal():
    """A perfectly-specified Normal forecast: coverage hits nominal and Kupiec
    does not reject; a deliberately over-narrow one is rejected."""
    rng = np.random.default_rng(3)
    n = 4000
    y = rng.normal(loc=10.0, scale=2.0, size=n)
    levels = np.arange(1, 100) / 100.0

    good = 10.0 + 2.0 * norm.ppf(levels)[None, :].repeat(n, axis=0)
    m = all_metrics(y, np.full(n, 10.0), q_preds=good, q_levels=levels)
    assert m["coverage_90"] == pytest.approx(0.90, abs=0.02)
    assert m["coverage_50"] == pytest.approx(0.50, abs=0.03)
    assert m["kupiec_p_90"] > 0.05
    # CRPS of a correct N(mu, sigma) forecast is sigma*(2*phi(0) - 1/sqrt(pi))
    # ~= 0.2337*sigma*2; just assert it is positive and well below the MAE scale.
    assert 0.0 < m["crps"] < m["mae"]

    narrow = 10.0 + 0.2 * norm.ppf(levels)[None, :].repeat(n, axis=0)
    m_bad = all_metrics(y, np.full(n, 10.0), q_preds=narrow, q_levels=levels)
    assert m_bad["coverage_90"] < 0.20
    assert m_bad["kupiec_p_90"] < 0.01
    assert m_bad["crps"] > m["crps"]          # mis-calibration costs CRPS


def test_probabilistic_metrics_absent_without_quantiles():
    """Point models keep their exact old metric dict — no new keys."""
    y = np.array([1.0, 2.0, 3.0])
    out = all_metrics(y, y, y_naive=y)
    assert set(out) == {"mae", "rmse", "smape", "rmae"}


def test_metrics_ignore_unscorable_rows():
    y = np.array([1.0, np.nan, 3.0])
    q = np.array([[0.5, 1.5], [0.5, 1.5], [np.nan, 1.5]])
    got = pinball_series(y, q, np.array([0.25, 0.75]))
    assert np.isfinite(got[0]) and np.isnan(got[1]) and np.isnan(got[2])
    assert np.isnan(coverage([np.nan], [0.0], [1.0]))
    assert np.isnan(kupiec_p_value([np.nan], [0.0], [1.0], nominal=0.9))


def test_fit_predict_yields_median_and_quantile_grid():
    df, y = _artifact()
    model = DDNNForecaster(_config())
    model.fit(df.iloc[: 15 * 24], y.iloc[: 15 * 24])

    X_test = df.iloc[15 * 24 : 19 * 24]          # 4 complete days
    preds = model.predict(X_test)

    assert preds.shape == (4 * 24,)
    assert np.all(np.isfinite(preds))
    # Full percentile grid, per-hour, aligned with the point forecast.
    assert len(model._last_quantiles) == 99
    grid = np.column_stack([model._last_quantiles[l]
                            for l in sorted(model._last_quantiles)])
    assert grid.shape == (4 * 24, 99)
    # Quantiles must be non-decreasing across levels for every hour.
    assert np.all(np.diff(grid, axis=1) >= -1e-9)
    # y_pred IS the median of that grid (level 0.50 sits at index 49).
    assert preds == pytest.approx(grid[:, 49], rel=1e-9)
    assert model._last_mean_pred.shape == (4 * 24,)
    assert np.all(np.isfinite(model._last_mean_pred))


def test_normal_head_is_narrower_than_jsu():
    """distribution: normal halves the head width (2 params/hour, not 4)."""
    df, y = _artifact()
    for dist, k in (("normal", 2), ("jsu", 4)):
        model = DDNNForecaster(_config(distribution=dist))
        model.fit(df.iloc[: 15 * 24], y.iloc[: 15 * 24])
        head = list(model._models[0].net)[-1]
        assert head.out_features == 24 * k
        assert np.all(np.isfinite(model.predict(df.iloc[15 * 24 : 17 * 24])))


def test_incomplete_day_predicts_nan():
    """The per-row runner contract survives: no complete UTC day -> NaN, not a raise."""
    df, y = _artifact()
    model = DDNNForecaster(_config())
    model.fit(df.iloc[: 15 * 24], y.iloc[: 15 * 24])

    preds = model.predict(df.iloc[15 * 24 : 15 * 24 + 12])
    assert preds.shape == (12,)
    assert np.all(np.isnan(preds))
    assert all(np.all(np.isnan(v)) for v in model._last_quantiles.values())


def test_fuel_taken_once_per_day_not_widened():
    """Daily fuel/carbon closes belong in per_day_columns: 1 column each, not 24.
    Widening a ffilled daily series x24 would add ~140 near-identical columns."""
    df, y = _artifact()
    # Daily closes, constant within each UTC day, as the artifact carries them.
    day_index = df.index.floor("D")
    for col, base in (("fuel_ttf_gas_eur_lag_24", 40.0),
                      ("fuel_eua_co2_eur_lag_24", 70.0)):
        df[col] = base + pd.Series(day_index.dayofyear, index=df.index) * 0.5

    cfg = _config()
    cfg.params["feature_handling"]["per_day_columns"].append("fuel_*")
    prep = DDNNForecaster(cfg).prepare_inputs(pd.concat([y, df], axis=1), cfg)

    names = prep.feature_names
    assert "fuel_ttf_gas_eur_lag_24" in names and "fuel_eua_co2_eur_lag_24" in names
    # Taken once per day -> no _h00.._h23 widened copies.
    assert not any(n.startswith("fuel_") and re.search(r"_h\d\d$", n) for n in names)
    assert sum(n.startswith("fuel_") for n in names) == 2
    # And the per-day value is the day's close, not a hour-00 artefact of NaN.
    fuel_col = names.index("fuel_ttf_gas_eur_lag_24")
    assert np.all(np.isfinite(prep.X[:, fuel_col]))


def test_unknown_distribution_raises():
    cfg = _config()
    cfg.params["distribution"] = "cauchy"
    with pytest.raises(ValueError, match="unknown distribution"):
        DDNNForecaster(cfg)


def test_linear_y_scaler_keeps_the_distribution_family():
    """ddnn must NOT inherit dnn_multi's arcsinh target scaler: a distribution
    head is only invertible exactly under a linear map."""
    from sklearn.preprocessing import StandardScaler
    df, y = _artifact()
    model = DDNNForecaster(_config())
    model.fit(df.iloc[: 15 * 24], y.iloc[: 15 * 24])
    assert isinstance(model._y_scaler, StandardScaler)


def test_runner_records_quantiles_and_crps():
    """A ddnn run writes y_q### + y_pred_mean + crps into the forecasts frame
    and the probabilistic metrics into the run's metric dict."""
    from epf.evaluation.runner import quantile_levels, run_evaluation
    from epf.evaluation.splits import WalkForwardConfig

    df, y = _artifact(n_days=30)
    full = pd.concat([y, df], axis=1)
    cfg = WalkForwardConfig(
        train_start=full.index[0],
        test_start=full.index[24 * 25],
        test_end=full.index[24 * 27],
        recalibration_step_hours=24,
        min_train_hours=24 * 20,
        train_window_hours=None,
    )
    result = run_evaluation(
        df=full, model=DDNNForecaster(_config()), cfg=cfg,
        target_col="price_eur_mwh", metadata_cols=(),
    )

    levels = quantile_levels(result.forecasts)
    assert len(levels) == 99
    assert "y_pred_mean" in result.forecasts.columns
    assert "crps" in result.forecasts.columns
    assert result.forecasts["crps"].notna().any()
    for key in ("crps", "pinball", "coverage_50", "coverage_90",
                "kupiec_p_50", "kupiec_p_90"):
        assert key in result.metrics
    assert result.metrics["crps"] > 0.0
    # Point metrics still work, so DM comparison against the point families holds.
    assert np.isfinite(result.metrics["mae"])


def test_ddnn_row_per_row_distribution_contract():
    """ddnn_row: per-row fit/predict, median served, monotone grid, runner hooks."""
    from epf.models.ddnn import DDNNRowForecaster
    idx = pd.date_range("2025-01-01", periods=600, freq="15min", tz="UTC")
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, len(idx))
    df = pd.DataFrame({"y": 80 + 20 * x + rng.standard_t(3, len(idx)) * 5, "x": x,
                       "day_of_week": idx.dayofweek, "month": idx.month}, index=idx)
    cfg = _config()
    params = {**cfg.params, "feature_handling": {"one_hot_columns": ["day_of_week", "month"]}}
    model = DDNNRowForecaster(ModelConfig(name="ddnn_row", target_col="y", params=params))
    train, test = df.iloc[:500], df.iloc[500:]
    y_pred = model.fit(train.drop(columns="y"), train["y"]).predict(test.drop(columns="y"))

    q = np.column_stack([model._last_quantiles[l] for l in sorted(model._last_quantiles)])
    assert y_pred.shape == (100,) and q.shape == (100, 99)
    assert (np.diff(q, axis=1) >= -1e-9).all()                       # monotone grid
    np.testing.assert_allclose(y_pred, q[:, 49])                      # median served
    assert np.corrcoef(y_pred, test["x"])[0, 1] > 0.8                 # learned the signal
    assert model._last_mean_pred.shape == (100,)


def test_ddnn_row_tail_floor_keeps_quantiles_finite():
    """delta -> 0 overflows the median; the floor bounds it."""
    raw = torch.tensor([[0.0, 0.0, 30.0, -1e4]], dtype=torch.float64)   # delta logit -> 0
    xi, lam, gamma, delta = _unpack(raw, "jsu", min_tail=0.1)
    assert delta.item() >= 0.1
    params = tuple(t.numpy()[:, 0] if t.dim() > 1 else t.numpy() for t in (xi, lam, gamma, delta))
    from epf.models.heads import quantiles_np
    assert np.isfinite(quantiles_np(params, np.array([0.01, 0.5, 0.99]), "jsu")).all()
    assert np.isfinite(mean_np(params, "jsu")).all()
