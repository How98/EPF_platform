"""Per-row DNN: head contract and a fit->predict round trip.

The family shares `_nets.MLP` with dnn_multi/ddnn, so the single-output head
must keep squeezing its trailing dim — the runner expects one value per row.
"""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from epf.models._nets import MLP
from epf.models.base import ModelConfig
from epf.models.dnn import DNNForecaster


@pytest.fixture(autouse=True)
def _no_store(monkeypatch):
    """Keep the season store out of tests: always tune, never persist."""
    monkeypatch.setattr("epf.models.base.load_best", lambda *a, **k: None)
    monkeypatch.setattr("epf.models.base.save_best", lambda *a, **k: None)


def test_single_output_head_is_squeezed_but_multi_output_is_not():
    x = torch.randn(7, 5)
    kw = dict(n_features=5, n_layers=2, n_neurons=8, dropout_rate=0.0,
              batch_normalization=False, activation="relu")
    assert MLP(**kw, n_outputs=1, squeeze_output=True)(x).shape == (7,)
    assert MLP(**kw, n_outputs=24)(x).shape == (7, 24)


def test_layer_block_order():
    """Linear -> BatchNorm -> Activation -> Dropout per layer, then the head."""
    net = MLP(n_features=3, n_layers=1, n_neurons=4, dropout_rate=0.1,
              batch_normalization=True, activation="relu", n_outputs=1)
    assert [type(m).__name__ for m in net.net] == [
        "Linear", "BatchNorm1d", "ReLU", "Dropout", "Linear"]


def _config():
    fixed = lambda lo: {"distribution": "int_uniform", "low": lo, "high": lo}
    return ModelConfig(name="dnn", region="test", params={
        "training": {"max_epochs": 3, "early_stopping_patience": 2, "loss": "berhu",
                     "gradient_clip_norm": 1.0, "num_workers": 0},
        "tuning": {"n_trials": 1, "sampler": "random",
                   "validation": {"method": "tail_fraction", "fraction": 0.1}},
        "search_space": {
            "n_layers": fixed(2), "n_neurons": fixed(16), "batch_size": fixed(64),
            "learning_rate": {"distribution": "log_uniform", "low": 1e-3, "high": 1e-3},
            "dropout_rate": {"distribution": "uniform", "low": 0.0, "high": 0.0},
            "weight_decay": {"distribution": "log_uniform", "low": 1e-5, "high": 1e-5},
            "batch_normalization": {"distribution": "categorical", "choices": [False]},
            "activation": {"distribution": "categorical", "choices": ["relu"]},
        },
        "ensemble": {"seeds": [42, 7]}, "device": "cpu", "deterministic": True,
        "feature_handling": {"one_hot_columns": ["day_of_week", "month"]},
    })


def _frame(n_hours=24 * 40):
    idx = pd.date_range("2024-01-01", periods=n_hours, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "price_eur_mwh_lag_24": rng.normal(50, 10, n_hours),
        "load_actual_mw_lag_24": rng.normal(3000, 200, n_hours),
        "hour_of_day": idx.hour, "day_of_week": idx.dayofweek, "month": idx.month,
        "iso_week": idx.isocalendar().week.astype(int), "is_dst": 0, "is_holiday": 0,
    }, index=idx)
    y = pd.Series(df["price_eur_mwh_lag_24"] * 1.1 + rng.normal(0, 2, n_hours), index=idx)
    return df, y


def test_fit_predict_returns_one_finite_value_per_row():
    df, y = _frame()
    model = DNNForecaster(_config())
    model.fit(df.iloc[:800], y.iloc[:800])
    pred = model.predict(df.iloc[800:])

    assert pred.shape == (len(df) - 800,)
    assert np.isfinite(pred).all()
    # ensemble members are kept for the runner's per-seed columns
    assert sorted(model._last_member_preds) == [7, 42]


def test_predict_before_fit_raises():
    df, _ = _frame(48)
    with pytest.raises(RuntimeError, match="before fit"):
        DNNForecaster(_config()).predict(df)
