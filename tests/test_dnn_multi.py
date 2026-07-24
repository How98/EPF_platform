"""Offline test for DNNMultiForecaster (per-day 24-output DNN): the curated
per-hour->per-day widen, the fit->predict scatter back to the per-row runner
contract, and the incomplete-day NaN path. Tiny net, no network/DB. The
best-params store is monkeypatched off so tests never touch configs/best_params.yaml."""

import re

import numpy as np
import pandas as pd
import pytest

from epf.models.base import ModelConfig
from epf.models.dnn_multi import DNNMultiForecaster


@pytest.fixture(autouse=True)
def _no_store(monkeypatch):
    """Keep the season store out of tests: always tune, never persist."""
    monkeypatch.setattr("epf.models.dnn_multi.load_best", lambda *a, **k: None)
    monkeypatch.setattr("epf.models.dnn_multi.save_best", lambda *a, **k: None)


def _artifact(n_days=20, seed=0):
    """Complete-UTC-day hourly artifact: price driven by hour-of-day, plus the
    curated Lago drivers and calendar. Index starts on a Monday 00:00 UTC."""
    rng = np.random.default_rng(seed)
    n = n_days * 24
    idx = pd.date_range("2022-01-03", periods=n, freq="h", tz="UTC")  # Monday 00:00
    hod = idx.hour.to_numpy()
    y = 50 + 10 * np.sin(2 * np.pi * hod / 24) + rng.normal(scale=1.0, size=n)
    df = pd.DataFrame(
        {
            "price_eur_mwh_lag_24": np.r_[np.full(24, 50.0), y[:-24]],
            "price_eur_mwh_lag_48": np.r_[np.full(48, 50.0), y[:-48]],
            "rf_wind_onshore_mw_dk1": rng.normal(size=n),
            "rf_solar_mw_dk1": np.clip(np.sin(2 * np.pi * hod / 24), 0, None),
            "load_forecast_mw_dk1_lag_24": rng.normal(size=n),
            "gen_dk1_wind_onshore_lag_24": rng.normal(size=n),   # NOT in globs -> dropped
            "hour_of_day": hod,
            "day_of_week": idx.dayofweek.to_numpy(),
            "month": idx.month.to_numpy(),
            "iso_week": idx.isocalendar().week.to_numpy().astype(int),
            "is_dst": np.zeros(n, dtype=int),
            "is_holiday": np.zeros(n, dtype=int),
        },
        index=idx,
    )
    return df, pd.Series(y, index=idx, name="price_eur_mwh")


def _config():
    return ModelConfig(
        name="dnn_multi", target_col="price_eur_mwh", region="dk1",
        params={
            "tuning": {"n_trials": 2, "sampler": "random", "sampler_seed": 1,
                       "validation": {"method": "tail_fraction", "fraction": 0.35}},
            "search_space": {
                "n_layers": {"distribution": "int_uniform", "low": 2, "high": 2},
                "n_neurons": {"distribution": "int_uniform", "low": 16, "high": 16},
                "learning_rate": {"distribution": "log_uniform", "low": 0.01, "high": 0.01},
                "dropout_rate": {"distribution": "uniform", "low": 0.0, "high": 0.0},
                "weight_decay": {"distribution": "log_uniform", "low": 1e-5, "high": 1e-5},
                "batch_size": {"distribution": "int_uniform", "low": 4, "high": 4},
                "batch_normalization": {"distribution": "categorical", "choices": [False]},
                "activation": {"distribution": "categorical", "choices": ["relu"]},
            },
            "training": {"max_epochs": 40, "early_stopping_patience": 8, "loss": "l1",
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


def test_curated_widen_layout():
    """prepare_inputs widens only globbed per-hour cols x24 + calendar dummies."""
    df, y = _artifact()
    model = DNNMultiForecaster(_config())
    prep = model.prepare_inputs(pd.concat([y, df], axis=1), model.config)

    names = prep.feature_names
    # 5 matched per-hour cols x 24 hours = 120 widened columns.
    assert sum(n.startswith("price_eur_mwh_lag_24_h") for n in names) == 24
    assert "price_eur_mwh_lag_24_h00" in names and "rf_solar_mw_dk1_h23" in names
    assert sum(bool(re.search(r"_h\d\d$", n)) for n in names) == 5 * 24  # widened cols
    # Unmatched driver and hour_of_day are dropped; calendar is per-day one-hot.
    assert not any("gen_dk1_wind_onshore" in n for n in names)
    assert "hour_of_day" not in names
    assert "day_of_week_0" in names and "month_1" in names and "iso_week" in names
    assert prep.X.shape == (20, 5 * 24 + 22)  # 120 + (7+12 dummies + iso_week+is_dst+is_holiday)


def test_fit_predict_scatter_to_per_row():
    """fit on early days, predict a multi-day block -> one value per test hour."""
    df, y = _artifact()
    model = DNNMultiForecaster(_config())
    model.fit(df.iloc[: 15 * 24], y.iloc[: 15 * 24])

    X_test = df.iloc[15 * 24 : 19 * 24]        # 4 complete days
    preds = model.predict(X_test)
    assert preds.shape == (4 * 24,)
    assert np.all(np.isfinite(preds))
    # Per-seed member predictions are exposed for the runner's ensemble columns.
    assert set(model._last_member_preds) == {42}
    assert model._last_member_preds[42].shape == (4 * 24,)


def test_incomplete_day_predicts_nan():
    """A block with no complete UTC day scatters NaN instead of raising."""
    df, y = _artifact()
    model = DNNMultiForecaster(_config())
    model.fit(df.iloc[: 15 * 24], y.iloc[: 15 * 24])

    half_day = df.iloc[15 * 24 : 15 * 24 + 12]   # only 12 hours of a day
    preds = model.predict(half_day)
    assert preds.shape == (12,)
    assert np.all(np.isnan(preds))


def test_missing_per_hour_columns_raises():
    cfg = _config()
    cfg.params["feature_handling"]["per_hour_columns"] = []
    df, y = _artifact()
    with pytest.raises(ValueError, match="per_hour_columns"):
        DNNMultiForecaster(cfg).prepare_inputs(pd.concat([y, df], axis=1), cfg)


def test_negative_glob_excludes_lags():
    """'!<pat>' excludes; at-hour cols kept, their _lag_ copies dropped."""
    from epf.models.dnn_multi import _match_globs
    cols = ["rf_solar_mw_dk1", "rf_solar_mw_dk1_lag_24", "wx_fc_temp_dk1_p0",
            "wx_fc_temp_dk1_p0_lag_48", "price_eur_mwh_lag_24"]
    kept = _match_globs(cols, ("rf_*", "!rf_*_lag_*", "wx_fc_*", "!wx_fc_*_lag_*"))
    assert kept == ["rf_solar_mw_dk1", "wx_fc_temp_dk1_p0"]


def test_partial_day_interpolated_and_kept():
    """A day missing 1 evening hour is filled to 24h and predicted (not dropped)."""
    df, y = _artifact()
    model = DNNMultiForecaster(_config())
    model.fit(df.iloc[: 15 * 24], y.iloc[: 15 * 24])

    # Day 16 with UTC hour 21 removed -> 23 real hours (>= min_hours 20).
    block = df.iloc[16 * 24 : 17 * 24]
    block = block[block.index.hour != 21]
    assert len(block) == 23
    preds = model.predict(block)
    assert preds.shape == (23,)                 # scattered to the 23 real hours
    assert np.all(np.isfinite(preds))           # day kept + filled, not NaN-dropped


def test_mi_filter_trims_widened_features():
    """feature_filter.top_k caps the widened schema; predict stays consistent."""
    cfg = _config()
    cfg.params["feature_filter"] = {"top_k": 10,
                                    "always_keep": ["price_eur_mwh_lag_*"]}
    df, y = _artifact()
    model = DNNMultiForecaster(cfg)
    model.fit(df.iloc[: 15 * 24], y.iloc[: 15 * 24])
    # 48 price-lag hours protected + 10 MI-ranked others, well under the 142 widened.
    assert model._selected_features is not None
    assert 10 < len(model._wide_schema) < 142
    assert sum(n.startswith("price_eur_mwh_lag_") for n in model._wide_schema) == 48
    preds = model.predict(df.iloc[15 * 24 : 17 * 24])
    assert preds.shape == (2 * 24,) and np.all(np.isfinite(preds))
