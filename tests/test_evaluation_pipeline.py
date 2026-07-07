"""Offline checks for the models/evaluation adaptation to the reworked
artifact schema (region-neutral target, hour_of_day/day_of_week calendar)."""

import numpy as np
import pandas as pd

from epf.evaluation.orchestrate import instantiate_model
from epf.evaluation.reports import write_evaluation_result
from epf.evaluation.runner import run_evaluation
from epf.evaluation.splits import WalkForwardConfig
from epf.models.base import ModelConfig
from epf.models.lear import LEARForecaster
from epf.models.residual import ResidualCorrector


def _synthetic_artifact(n_days: int = 42) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n_days * 24, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    price = 50 + 10 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 1, len(idx))
    return pd.DataFrame({
        "price_eur_mwh": price,
        "price_eur_mwh_lag_24": np.roll(price, 24),
        "load_forecast_mw_dk1": rng.normal(1000, 50, len(idx)),
        "hour_of_day": idx.hour,
        "day_of_week": idx.dayofweek,
        "month": idx.month,
        "iso_week": idx.isocalendar().week.to_numpy(dtype=int),
        "is_dst": 0,
        "is_holiday": 0,
        "weather_source": "forecast",
    }, index=idx)


class _MeanModel:
    """Minimal ModelProtocol base for exercising the residual wrapper."""
    name = "mean"

    def fit(self, X, y):
        self._mean = float(y.mean())
        return self

    def predict(self, X):
        return np.full(len(X), self._mean)


def test_lear_prepare_inputs_accepts_new_schema():
    df = _synthetic_artifact().drop(columns=["weather_source"])
    model = LEARForecaster(ModelConfig(name="lear"))
    prep = model.prepare_inputs(df, model.config)
    assert (prep.extras["hour"] == df["hour_of_day"].to_numpy()).all()
    names = set(prep.feature_names)
    assert "day_of_week_0" in names and "month_1" in names  # one-hot applied
    assert "price_eur_mwh" not in names


def test_instantiate_model_wraps_residual_corrector():
    full_cfg = {"artifact": {"target_col": "price_eur_mwh"}}
    model = instantiate_model(
        {"name": "lear", "residual_correction": True, "random_seed": 1}, full_cfg,
    )
    assert isinstance(model, ResidualCorrector)
    assert model.name == "lear_ar"
    assert model.config.target_col == "price_eur_mwh"  # delegated to base


def test_runner_and_reports_with_residual_correction(tmp_path):
    df = _synthetic_artifact()
    cfg = WalkForwardConfig(
        train_start=df.index[0],
        test_start=df.index[0] + pd.Timedelta(days=28),
        test_end=df.index[-1],
        recalibration_step_hours=168,
        min_train_hours=168,
    )
    result = run_evaluation(df, ResidualCorrector(_MeanModel()), cfg)
    assert "y_pred_base" in result.forecasts.columns
    assert np.isfinite(result.metrics["mae"])
    # Corrected prediction differs from the base (AR layer is active).
    assert not np.allclose(result.forecasts["y_pred"], result.forecasts["y_pred_base"])

    out_dir = write_evaluation_result(result, cfg, output_root=tmp_path)
    lb = pd.read_csv(out_dir / "ljung_box.csv")
    assert set(lb["residuals_of"]) == {"y_pred_base", "y_pred"}
    assert {"lag", "lb_stat", "lb_pvalue"} <= set(lb.columns)
