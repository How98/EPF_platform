"""Offline tests for the MI feature pre-filter and LEAR's elastic-net path."""

import numpy as np
import pandas as pd
import pytest

from epf.models.base import (ModelConfig, PreparedInputs, mi_select_features,
                             subset_prepared)
from epf.models.lear import LEARForecaster


def _mi_data(n=500, seed=0):
    """y depends on col 'signal' only; 'noise_*' are independent."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    X = np.column_stack([signal] + [rng.normal(size=n) for _ in range(4)])
    y = signal * 3.0 + rng.normal(scale=0.1, size=n)
    names = ["signal", "noise_a", "noise_b", "is_holiday", "month_5"]
    return X, y, names


def test_mi_select_keeps_informative_and_protected():
    X, y, names = _mi_data()
    kept = mi_select_features(X, y, names, top_k=1,
                              always_keep=("is_holiday", "month*"))
    assert "signal" in kept              # top-1 by MI
    assert "is_holiday" in kept          # protected literal
    assert "month_5" in kept             # protected via glob
    assert "noise_a" not in kept and "noise_b" not in kept
    # artifact column order preserved
    assert kept == [n for n in names if n in set(kept)]


def test_mi_select_is_deterministic_and_drops_nan_targets():
    X, y, names = _mi_data()
    y = y.copy()
    y[:10] = np.nan  # predict-placeholder rows must not break MI
    assert (mi_select_features(X, y, names, top_k=2)
            == mi_select_features(X, y, names, top_k=2))


def test_mi_select_top_k_at_least_n_features_keeps_all():
    X, y, names = _mi_data()
    assert mi_select_features(X, y, names, top_k=99) == names


def test_subset_prepared_ndarray_and_dataframe():
    X, y, names = _mi_data(n=50)
    idx = pd.RangeIndex(50)
    keep = ["signal", "is_holiday"]

    prep_arr = PreparedInputs(X=X, y=y, index=idx, feature_names=names)
    out = subset_prepared(prep_arr, keep)
    assert out.feature_names == keep
    np.testing.assert_array_equal(out.X, X[:, [0, 3]])

    df = pd.DataFrame(X, columns=names)
    prep_df = PreparedInputs(
        X=df, y=y, index=idx, feature_names=names,
        extras={"categorical_cols": ["is_holiday", "month_5"]},
    )
    out = subset_prepared(prep_df, keep)
    assert list(out.X.columns) == keep
    assert out.extras["categorical_cols"] == ["is_holiday"]


def test_lear_elastic_net_fit_predict():
    """l1_ratio < 1 routes through ElasticNetCV; round-trip must recover a
    linear signal on a small synthetic hourly frame."""
    rng = np.random.default_rng(42)
    n_days = 60
    idx = pd.date_range("2024-01-01", periods=n_days * 24, freq="h", tz="UTC")
    driver = rng.normal(size=len(idx))
    df = pd.DataFrame(
        {
            "price_eur_mwh": 50 + 10 * driver + rng.normal(scale=0.5, size=len(idx)),
            "load_actual_mw": driver,
            "noise": rng.normal(size=len(idx)),
            "hour_of_day": idx.hour,
            "day_of_week": idx.dayofweek,
            "month": idx.month,
        },
        index=idx,
    )
    cfg = ModelConfig(
        name="lear",
        params={"alpha_selection": {"l1_ratio": 0.75, "cv": 3}},
    )
    model = LEARForecaster(cfg)
    X = df.drop(columns=["price_eur_mwh"])
    model.fit(X.iloc[:-24], df["price_eur_mwh"].iloc[:-24])
    pred = model.predict(X.iloc[-24:]).y_pred

    assert pred.shape == (24,)
    assert np.isfinite(pred).all()
    mae = np.abs(pred - df["price_eur_mwh"].iloc[-24:].to_numpy()).mean()
    assert mae < 3.0  # signal std is 10; anything close to that = broken fit


def test_lear_p_greater_than_n_elastic_ok_lasso_raises():
    """Short window with p > n per hour: elastic net fits, the LARS-IC
    pure-LASSO path refuses with its volume guard."""
    rng = np.random.default_rng(7)
    n_days = 20                                   # n_h = 20 rows per hour
    idx = pd.date_range("2024-01-01", periods=n_days * 24, freq="h", tz="UTC")
    noise = {f"noise_{i}": rng.normal(size=len(idx)) for i in range(40)}
    df = pd.DataFrame(
        {"price_eur_mwh": rng.normal(size=len(idx)), **noise,
         "hour_of_day": idx.hour, "day_of_week": idx.dayofweek,
         "month": idx.month},
        index=idx,
    )                                             # ~61 features after one-hot
    X, y = df.drop(columns=["price_eur_mwh"]), df["price_eur_mwh"]

    elastic = LEARForecaster(ModelConfig(
        name="lear", params={"alpha_selection": {"l1_ratio": 0.75, "cv": 3}}))
    pred = elastic.fit(X, y).predict(X.iloc[-24:]).y_pred
    assert np.isfinite(pred).all()

    lasso = LEARForecaster(ModelConfig(
        name="lear", params={"alpha_selection": {"l1_ratio": 1.0}}))
    with pytest.raises(ValueError, match="LARS-IC"):
        lasso.fit(X, y)


def test_every_model_can_see_fuel_prices():
    """All families ingest the SAME artifact, so all must be able to see the
    fuel/carbon columns it carries. Two ways a family can lose them:
      * a curated per-day input list (dnn_multi/ddnn) that never globs them in;
      * an MI top-k filter that is free to drop them — and since the ranking is
        recomputed per season, it could keep them in one season and drop them in
        the next, which silently breaks cross-model comparison.
    LEAR is exempt from the second: it runs unfiltered (LASSO self-selects).
    """
    import yaml
    from epf import PROJECT_ROOT

    curated_input_models = {"dnn_multi", "ddnn"}   # narrow, glob-curated inputs

    for name in ("lear", "lightgbm", "xgboost", "dnn", "dnn_multi", "ddnn"):
        path = PROJECT_ROOT / "configs" / f"{name}.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

        filt = cfg.get("feature_filter") or {}
        if filt.get("top_k"):
            protected = [str(p) for p in filt.get("always_keep", [])]
            assert any(p.startswith("fuel") for p in protected), (
                f"{name}.yaml runs an MI top_k filter but does not protect "
                f"fuel_*; the per-season ranking could drop it."
            )

        if name in curated_input_models:
            handling = cfg.get("feature_handling") or {}
            listed = [str(c) for c in (handling.get("per_day_columns") or [])]
            listed += [str(c) for c in (handling.get("per_hour_columns") or [])]
            assert any(c.startswith("fuel") for c in listed), (
                f"{name}.yaml curates its inputs but never globs in fuel_*, "
                f"so the model cannot see it at all."
            )
