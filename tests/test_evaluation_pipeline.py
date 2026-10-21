"""Offline checks for the models/evaluation adaptation to the reworked
artifact schema (region-neutral target, hour_of_day/day_of_week calendar)."""

import numpy as np
import pandas as pd
import pytest

import epf.models.param_store as param_store
from epf.evaluation.orchestrate import instantiate_model
from epf.evaluation.reports import load_evaluation_result, write_evaluation_result
from epf.evaluation.runner import run_evaluation
from epf.evaluation.splits import WalkForwardConfig
from epf.models.base import Forecast, ModelConfig
from epf.models.lear import LEARForecaster
from epf.models.param_store import delete_entry, load_best, load_store, save_best, season_of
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
        return Forecast(np.full(len(X), self._mean))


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
    assert model.base.config.target_col == "price_eur_mwh"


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


def test_loaded_run_drops_unpriced_tail(tmp_path):
    # An operational run forecasts past the last price; the analysis loader must
    # hand back only scored hours (a NaN y_true crashed the Analyse tab's pd.cut).
    df = _synthetic_artifact()
    df.iloc[-24:, df.columns.get_loc("price_eur_mwh")] = np.nan
    cfg = WalkForwardConfig(
        train_start=df.index[0],
        test_start=df.index[-72],
        test_end=df.index[-1],
        recalibration_step_hours=24,
        min_train_hours=168,
    )
    result = run_evaluation(df, _MeanModel(), cfg)
    assert result.forecasts["y_true"].isna().sum() == 24  # written with the tail

    loaded = load_evaluation_result(write_evaluation_result(result, cfg, output_root=tmp_path))
    assert len(loaded.forecasts) == 48
    assert loaded.forecasts["y_true"].notna().all()


def test_season_of_boundaries():
    assert season_of(pd.Timestamp("2024-12-01")) == "winter"
    assert season_of(pd.Timestamp("2024-02-29")) == "winter"
    assert season_of(pd.Timestamp("2024-03-01")) == "spring"
    assert season_of(pd.Timestamp("2024-06-15")) == "summer"
    assert season_of(pd.Timestamp("2024-11-30")) == "autumn"


def test_param_store_round_trip(tmp_path):
    p = tmp_path / "best.yaml"
    assert load_best("lightgbm", "dk1", "winter", path=p) is None
    save_best("lightgbm", "dk1", "winter", {"num_leaves": np.int64(31)}, path=p)
    assert load_best("lightgbm", "dk1", "winter", path=p) == {"num_leaves": 31}
    save_best("lightgbm", "dk1", "winter", {"num_leaves": 63}, path=p)  # overwrite
    assert load_best("lightgbm", "dk1", "winter", path=p) == {"num_leaves": 63}
    delete_entry("lightgbm", "dk1", "winter", path=p)
    assert load_best("lightgbm", "dk1", "winter", path=p) is None
    assert load_store(path=p) == {}  # empty levels pruned


def test_lightgbm_reuses_stored_params(tmp_path, monkeypatch):
    monkeypatch.setattr(param_store, "STORE_PATH", tmp_path / "best.yaml")
    df = _synthetic_artifact().drop(columns=["weather_source"])
    X, y = df.drop(columns=["price_eur_mwh"]), df["price_eur_mwh"]

    # Jan-Feb 2024 data -> the upcoming test block is 'winter'.
    save_best("lightgbm", "dk1", "winter", {"learning_rate": 0.1, "num_leaves": 15})

    from epf.models.lightgbm_model import LightGBMForecaster
    cfg = ModelConfig(name="lightgbm", region="dk1", params={
        "fixed_params": {"objective": "regression_l1", "metric": "mae", "verbose": -1,
                         "n_estimators": 30, "early_stopping_rounds": 5},
        "feature_handling": {"categorical_columns": ["hour_of_day", "day_of_week"]},
    })
    model = LightGBMForecaster(cfg)
    monkeypatch.setattr(
        model, "_search",
        lambda *a, **k: pytest.fail("Optuna search ran despite stored params"),
    )
    model.fit(X, y)
    assert model._params_season == "winter"
    assert np.isfinite(model.predict(X).y_pred).all()
    # metadata.yaml records the stored params, also through the residual wrapper
    from epf.evaluation.reports import _hyperparameters
    expected = {"final": {"learning_rate": 0.1, "num_leaves": 15}}
    assert _hyperparameters(model) == _hyperparameters(ResidualCorrector(model)) == expected
    assert _hyperparameters(_MeanModel()) == {}


def test_operational_run_files_its_region_and_degraded_inputs(tmp_path):
    """The run's metadata.yaml carries the artifact's forward_dropped and the
    configured region, and the forecasts database stores the run under them."""
    from epf.data.forecasts import connect, ingest_dir
    from epf.evaluation.orchestrate import run_from_config

    df = _synthetic_artifact().drop(columns=["weather_source"])
    df.attrs["forward_dropped"] = ["load_forecast_mw_de_lu"]
    art = tmp_path / "features.parquet"
    df.to_parquet(art)
    cfg = {"artifact": {"path": str(art), "target_col": "price_eur_mwh", "region": "dk1"},
           "walk_forward": {"train_start": "2024-01-01", "test_start": "2024-02-05",
                            "test_end": "2024-02-11 23:00", "recalibration_step_hours": 168,
                            "min_train_hours": 168},
           "output": {"root": str(tmp_path / "op")}, "model": {"name": "naive_last_week"}}

    _, out_dir = run_from_config(cfg, run_id="20240211")
    with connect(tmp_path / "t.duckdb") as con:
        assert ingest_dir(con, tmp_path / "op") == [out_dir.name]
        assert con.execute("SELECT region, degraded_without FROM fc.da_forecast_runs").fetchone() \
            == ("DK1", ["load_forecast_mw_de_lu"])
