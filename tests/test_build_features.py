"""Glob expansion of config column lists — synthetic config, no DB, no network."""

import pandas as pd
import pytest

from epf.features.build_features import (
    FeatureConfig,
    FillRule,
    _apply_fill_strategies,
    _expand_column_globs,
)

MINIMAL = """\
region: DK1
start: "2024-01-01T00:00:00Z"
end: "2024-02-01T00:00:00Z"
future_known_weather:
  - "wx_fc_*"
exog_columns_to_lag:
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
    out = _expand_column_globs(cfg, COLS)
    assert out.future_known_weather == (
        "wx_fc_temperature_2m_dk1_p1", "wx_fc_temperature_2m_dk1_p2")
    # literal first, then the pattern's sorted matches (act before fc)
    assert out.exog_columns_to_lag == (
        "load_forecast_mw_dk1",
        "wx_act_temperature_2m_dk1_p1",
        "wx_fc_temperature_2m_dk1_p1",
        "wx_fc_temperature_2m_dk1_p2")
    # pattern-free lists pass through untouched
    assert out.actuals_lagged_only == ("price_eur_mwh",)


def test_unmatched_pattern_fails_fast(cfg):
    with pytest.raises(KeyError, match="wx_fc_"):
        _expand_column_globs(cfg, pd.Index(["load_forecast_mw_dk1"]))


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
