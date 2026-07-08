"""Glob expansion of config column lists — synthetic config, no DB, no network."""

import pandas as pd
import pytest

from epf.features.build_features import FeatureConfig, _expand_column_globs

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
