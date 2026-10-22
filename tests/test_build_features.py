"""Glob expansion of config column lists — synthetic config, no DB, no network."""

from dataclasses import replace

import pandas as pd
import pytest

from epf.features.build_features import (
    FeatureConfig,
    FillRule,
    LagPool,
    _apply_fill_strategies,
    assemble_lag_spec,
    expand_column_globs,
)

MINIMAL = """\
region: DK1
start: "2024-01-01T00:00:00Z"
end: "2024-02-01T00:00:00Z"
future_known:
  - "wx_fc_*"
lag_pools:
  exog:
    lags_h: [24]
    columns:
      - load_forecast_mw_dk1
      - "wx_*"
actuals_lagged_only:
  - price_eur_mwh
"""

COLS = pd.Index([
    "price_eur_mwh",
    "load_forecast_mw_dk1",
    "wx_fc_temperature_2m_dk1_p2",
    "wx_fc_temperature_2m_dk1_p1",
    "wx_act_temperature_2m_dk1_p1",
])


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text(MINIMAL)
    return FeatureConfig.from_yaml(path)


def test_globs_expand_sorted_literals_kept(cfg):
    out = expand_column_globs(cfg, COLS)
    assert out.future_known == (
        "wx_fc_temperature_2m_dk1_p1", "wx_fc_temperature_2m_dk1_p2")
    # literal first, then the pattern's sorted matches (act before fc)
    assert out.lag_pools["exog"].columns == (
        "load_forecast_mw_dk1",
        "wx_act_temperature_2m_dk1_p1",
        "wx_fc_temperature_2m_dk1_p1",
        "wx_fc_temperature_2m_dk1_p2")
    # pattern-free lists pass through untouched
    assert out.actuals_lagged_only == ("price_eur_mwh",)


def test_a_column_in_two_lag_pools_fails(cfg):
    """Which lags it would get would depend on pool order."""
    two = replace(cfg, lag_pools={**cfg.lag_pools,
                                  "res": LagPool(lags_h=(48,), columns=("load_forecast_mw_dk1",))})
    with pytest.raises(ValueError, match="load_forecast_mw_dk1"):
        assemble_lag_spec(two)


def test_unmatched_pattern_fails_fast(cfg):
    with pytest.raises(KeyError, match="matched no view column"):
        expand_column_globs(cfg, pd.Index(["load_forecast_mw_dk1"]))


def test_ffill_bridges_gaps_but_never_runs_past_the_last_real_value():
    """Interior publication gaps are bridged; the tail is not fabricated.

    Forward-filling past the last real observation invented a day-ahead forecast
    for hours that had none — tomorrow's rows survived the no-NaN gate holding a
    flat copy of the last settled value. They must drop instead.
    """
    idx = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
    df = pd.DataFrame(
        {"load_forecast_mw_dk1": [10.0, None, 12.0, None, None, None]}, index=idx)

    out = _apply_fill_strategies(
        df, {"load_forecast_mw_*": FillRule(method="ffill", max_consecutive_hours=168)})
    got = out["load_forecast_mw_dk1"]

    assert got.iloc[:3].tolist() == [10.0, 10.0, 12.0]   # interior gap bridged
    assert got.iloc[3:].isna().all()                     # trailing hours NOT invented


def test_trailing_hours_carries_a_step_constant_series_but_stays_bounded():
    """fuel_* opts into a bounded carry; the carry still expires.

    A daily settlement price holds until the next settle, so hours after Friday's
    close are not fabricated — but the carry is capped so a feed that dies stops
    producing rows instead of holding a stale price forever.
    """
    idx = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
    df = pd.DataFrame({"fuel_ttf_gas_eur": [10.0, None, None, None, None, None]},
                      index=idx)

    out = _apply_fill_strategies(df, {"fuel_*": FillRule(
        method="ffill", max_consecutive_hours=168, trailing_hours=3)})
    got = out["fuel_ttf_gas_eur"]

    assert got.iloc[:4].tolist() == [10.0] * 4   # carried 3h past the last real value
    assert got.iloc[4:].isna().all()             # and no further

    # The default is unchanged: every other series still stops at its last value.
    same = _apply_fill_strategies(
        df, {"fuel_*": FillRule(method="ffill", max_consecutive_hours=168)})
    assert same["fuel_ttf_gas_eur"].iloc[1:].isna().all()


def test_ffill_cap_still_applies_to_interior_gaps():
    idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame(
        {"load_forecast_mw_dk1": [10.0, None, None, None, 20.0]}, index=idx)

    out = _apply_fill_strategies(
        df, {"load_forecast_mw_*": FillRule(method="ffill", max_consecutive_hours=2)})
    got = out["load_forecast_mw_dk1"]

    assert got.iloc[1] == 10.0 and got.iloc[2] == 10.0   # within the cap
    assert pd.isna(got.iloc[3])                          # beyond it, left NaN
    assert got.iloc[4] == 20.0


def test_a_feed_missing_for_tomorrow_degrades_the_run_instead_of_blanking_it(tmp_path, monkeypatch):
    """A feed missing for tomorrow must not let the no-NaN gate delete all 24 forward
    hours. An operational build (forward_until) drops the gapped column instead; a
    backtest build still drops the rows."""
    from epf.features import build_features as bf
    from epf.features import feature_view

    idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    base = pd.DataFrame({
        "price_eur_mwh": 50.0,
        "load_forecast_mw_dk1": 2400.0,
        "load_forecast_mw_de_lu": 60000.0,
        "hour": idx.hour,
    }, index=idx)
    base.iloc[-24:, 0] = float("nan")                   # tomorrow: unpriced
    base.iloc[-24:, 2] = float("nan")                   # DE_LU not published
    monkeypatch.setattr(feature_view, "load_feature_frame", lambda *a, **k: base.copy())

    path = tmp_path / "cfg.yaml"
    path.write_text(
        'region: DK1\nstart: "2024-01-01T00:00:00Z"\n'
        "future_known: [load_forecast_mw_dk1, load_forecast_mw_de_lu]\n"
        "calendar_passthrough: [hour]\n")
    cfg = FeatureConfig.from_yaml(path)

    backtest = bf.build_feature_frame(cfg, None)
    assert backtest["price_eur_mwh"].isna().sum() == 0  # forward day gone, as before

    live = bf.build_feature_frame(cfg, None, forward_until=idx[-1])
    assert live["price_eur_mwh"].isna().sum() == 24     # forward day kept
    assert "load_forecast_mw_de_lu" not in live         # ...without the missing feed
    assert "load_forecast_mw_dk1" in live               # and nothing else
    assert live.attrs["forward_dropped"] == ["load_forecast_mw_de_lu"]
    assert live.notna().drop(columns="price_eur_mwh").all().all()  # nothing imputed
