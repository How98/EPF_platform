"""Feature-view tests on a pytest tmp_path DB — NEVER the real data/database/."""

import duckdb
import pandas as pd
import pytest

from epf import PROJECT_ROOT
from epf.data.database import create_database
from epf.features.build_features import FeatureConfig
from epf.features.feature_view import (
    ViewSpec,
    build_feature_view,
    load_feature_frame,
    view_name,
)

T0, T1, T2 = ("2024-01-01 00:00:00+00", "2024-01-01 01:00:00+00",
              "2024-01-01 02:00:00+00")

SPEC = ViewSpec(
    region="DK1", holiday_country="DK", local_tz="Europe/Copenhagen",
    load_forecast_zones=("DK1", "DK2"), res_forecast_zones=("DK1",),
    weather_zones=("DK1",), generation={"DK1": ("solar", "wind_onshore")},
    flow_neighbors=("DK2",), sched_neighbors=(), ntc_neighbors=(),
    price_zones=("DK2",),
)


@pytest.fixture
def wx_config(tmp_path):
    """Two DK1 sampling points, temperature only — hermetic, not the real config."""
    path = tmp_path / "weather_config.yaml"
    path.write_text(
        "regions:\n"
        "  DK1:\n"
        "    - {name: p1, lat: 55.0, lon: 8.0, variables: [temperature_2m]}\n"
        "    - {name: p2, lat: 56.0, lon: 9.0, variables: [temperature_2m]}\n"
    )
    return path


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "test.duckdb"
    con = create_database(path)
    con.executemany("INSERT INTO day_ahead_prices VALUES (?, 'DK1', ?)",
                    [(T0, 50.0), (T1, 60.0), (T2, 55.0)])
    # DK2 quarter-hourly at T0 -> hourly mean; its second sequence never joins
    con.executemany("INSERT INTO day_ahead_prices VALUES (?, 'DK2', ?)",
                    [(T0, 40.0), ("2024-01-01 00:15:00+00", 44.0)])
    con.execute("INSERT INTO day_ahead_prices_other_sequences VALUES (?, 'DK2', 2, 999.0)", [T0])
    con.executemany("INSERT INTO total_load VALUES (?, 'DK1', ?)",
                    [(T0, 2500.0), (T1, 2600.0)])
    con.executemany("INSERT INTO day_ahead_load_forecast VALUES (?, ?, ?)",
                    [(T0, "DK1", 2400.0), (T0, "DK2", 1200.0)])
    con.executemany(
        "INSERT INTO generation_by_type (timestamp_utc, region, solar, wind_onshore) "
        "VALUES (?, 'DK1', ?, ?)",
        [(T0, None, 900.0), (T1, 150.0, 800.0)])  # solar null at night -> 0
    con.executemany("INSERT INTO physical_flows VALUES (?, ?, ?, ?)",
                    [(T0, "DK2", "DK1", 100.0), (T0, "DK1", "DK2", 30.0)])
    con.executemany("INSERT INTO day_ahead_solar_wind VALUES (?, 'DK1', ?, ?, ?)",
                    [(T0, None, 700.0, 650.0)])   # solar forecast null -> 0
    # weather: forecast covers T1/T2 (points p1/p2 at T1), actuals T0/T1 (p1 only)
    con.executemany(
        "INSERT INTO weather_forecast (timestamp_utc, region, point, temperature_2m) "
        "VALUES (?, 'DK1', ?, ?)",
        [(T1, "p1", 4.0), (T1, "p2", 6.0), (T2, "p1", 7.0)])
    con.executemany(
        "INSERT INTO weather_actuals (timestamp_utc, region, point, temperature_2m) "
        "VALUES (?, 'DK1', ?, ?)",
        [(T0, "p1", 1.0), (T1, "p1", 99.0)])
    # fuel: EU-wide daily close at 00:00 only (T0); later hours ffill downstream
    con.executemany("INSERT INTO fuel_prices VALUES (?, ?, ?)",
                    [(T0, "ttf_gas", 30.0), (T0, "eua_co2", 65.0)])
    con.close()
    return path


def test_view_columns_and_values(db, wx_config):
    assert build_feature_view(SPEC, db_path=db, weather_config=wx_config) == 3

    con = duckdb.connect(str(db), read_only=True)
    df = con.execute(f"SELECT * FROM {view_name('DK1')}").df()
    con.close()
    row0, row1 = df.iloc[0], df.iloc[1]

    assert row0["price_eur_mwh"] == 50.0
    assert row0["price_eur_mwh_dk2"] == 42.0       # neighbour price, sequence 1 only
    assert row0["load_actual_mw"] == 2500.0
    assert row0["load_forecast_mw_dk2"] == 1200.0
    assert row0["gen_dk1_solar"] == 0.0            # null coalesced to zero
    assert row1["gen_dk1_solar"] == 150.0
    assert row0["net_flow_dk2"] == 70.0            # 100 in - 30 out
    assert row0["rf_solar_mw_dk1"] == 0.0
    assert row0["rf_wind_onshore_mw_dk1"] == 650.0
    # weather: per-point columns, forecast and actuals side by side (no merge)
    assert pd.isna(row0["wx_fc_temperature_2m_dk1_p1"])   # no forecast at T0
    assert row0["wx_act_temperature_2m_dk1_p1"] == 1.0
    assert row1["wx_fc_temperature_2m_dk1_p1"] == 4.0
    assert row1["wx_fc_temperature_2m_dk1_p2"] == 6.0     # points stay separate
    assert row1["wx_act_temperature_2m_dk1_p1"] == 99.0   # actual kept, not shadowed
    assert pd.isna(row1["wx_act_temperature_2m_dk1_p2"])  # p2 has no actuals rows
    assert "weather_source" not in df.columns             # merge flag is gone
    # empty sched/ntc sections are omitted entirely
    assert not [c for c in df.columns if c.startswith(("sched_from", "ntc_from"))]
    # fuel: one column per series, daily close lands on the 00:00 row (T0),
    # NULL at later hours (the fuel_* ffill runs in build_features, not the view)
    assert row0["fuel_ttf_gas_eur"] == 30.0
    assert row0["fuel_eua_co2_eur"] == 65.0
    assert pd.isna(row1["fuel_ttf_gas_eur"])


def test_wx_fc_fallback_actuals(db, wx_config):
    import dataclasses
    spec = dataclasses.replace(SPEC, wx_fc_fallback_actuals=True)
    build_feature_view(spec, db_path=db, weather_config=wx_config)

    con = duckdb.connect(str(db), read_only=True)
    df = con.execute(f"SELECT * FROM {view_name('DK1')}").df()
    con.close()
    row0, row1 = df.iloc[0], df.iloc[1]

    assert row0["wx_fc_temperature_2m_dk1_p1"] == 1.0    # fallback to actuals
    assert row1["wx_fc_temperature_2m_dk1_p1"] == 4.0    # forecast wins when present
    assert pd.isna(row0["wx_fc_temperature_2m_dk1_p2"])  # neither source has p2@T0
    assert row1["wx_act_temperature_2m_dk1_p1"] == 99.0  # act columns untouched


def test_idle_dispatchable_coalesces_to_zero_but_wind_stays_unknown(db, wx_config):
    """ENTSO-E reports NULL for a plant that simply is not running. Once trailing
    forward-fill was removed, treating that as missing truncated the artifact by days,
    so the dispatchable fleet coalesces NULL -> 0 (user decision 2026-09-16).
    Non-dispatchable types keep NULL meaning 'unknown' and still drop the row."""
    import dataclasses

    con = duckdb.connect(str(db))
    con.executemany(
        "INSERT INTO generation_by_type (timestamp_utc, region, fossil_gas, wind_onshore) "
        "VALUES (?, 'DK1', ?, ?)", [(T2, None, None)])
    con.close()

    spec = dataclasses.replace(SPEC, generation={"DK1": ("fossil_gas", "wind_onshore")})
    build_feature_view(spec, db_path=db, weather_config=wx_config)

    con = duckdb.connect(str(db), read_only=True)
    df = con.execute(
        f"SELECT * FROM {view_name('DK1')} ORDER BY timestamp_utc").df()
    con.close()
    row_t2 = df.iloc[2]

    assert row_t2["gen_dk1_fossil_gas"] == 0.0        # idle dispatchable -> zero
    assert pd.isna(row_t2["gen_dk1_wind_onshore"])    # not dispatchable -> unknown


def test_quarter_hours_average_to_the_hour(db, wx_config):
    """15-minute MTU: quarters average to their UTC hour; a quarter-hourly hour
    missing a price is dropped from the spine (drop, don't impute)."""
    q3 = [f"2024-01-01 03:{m:02d}:00+00" for m in (0, 15, 30, 45)]
    q4 = [f"2024-01-01 04:{m:02d}:00+00" for m in (0, 15, 30)]   # one quarter short
    con = duckdb.connect(str(db))
    con.executemany("INSERT INTO day_ahead_prices VALUES (?, 'DK1', ?)",
                    list(zip(q3, [100.0, 90.0, 80.0, 70.0])) + [(t, 50.0) for t in q4])
    con.executemany(
        "INSERT INTO generation_by_type (timestamp_utc, region, solar, wind_onshore) "
        "VALUES (?, 'DK1', ?, ?)", [(q3[0], None, 400.0), (q3[1], 20.0, 600.0)])
    con.executemany("INSERT INTO physical_flows VALUES (?, 'DK2', 'DK1', ?)",
                    [(q3[0], 100.0), (q3[1], 50.0)])
    con.close()

    assert build_feature_view(SPEC, db_path=db, weather_config=wx_config) == 4
    df = load_feature_frame(T0, q4[-1], SPEC, db_path=db, add_calendar=False)
    row = df.loc[pd.Timestamp(q3[0])]
    assert row["price_eur_mwh"] == 85.0
    assert row["gen_dk1_solar"] == 10.0           # null quarter still counts as zero
    assert row["gen_dk1_wind_onshore"] == 500.0
    assert row["net_flow_dk2"] == 75.0
    assert pd.Timestamp(q4[0]) not in df.index
    assert (df.index.minute == 0).all()


def test_load_feature_frame_adds_calendar(db, wx_config):
    build_feature_view(SPEC, db_path=db, weather_config=wx_config)
    df = load_feature_frame(T0, T2, SPEC, db_path=db)
    assert len(df) == 3
    assert df.index.tz is not None
    # 00:00 UTC on New Year = 01:00 Copenhagen, a DK holiday
    assert df["hour_of_day"].iloc[0] == 1
    assert bool(df["is_holiday"].iloc[0])


def test_load_feature_frame_while_a_page_holds_the_db(db, wx_config):
    """The daily job runs inside the Streamlit process; a visitor's query holds a
    read-write connection, and DuckDB refuses a read-only open beside it."""
    build_feature_view(SPEC, db_path=db, weather_config=wx_config)
    with duckdb.connect(str(db)):
        assert len(load_feature_frame(T0, T2, SPEC, db_path=db)) == 3


def test_dk1_config_parses():
    config = PROJECT_ROOT / "configs" / "dk1_features.yaml"
    spec = ViewSpec.from_yaml(config)
    assert spec.region == "DK1"
    assert "GB" not in spec.flow_neighbors      # explicitly excluded
    assert set(spec.generation) == {"DK1", "DE_LU", "NO2"}
    assert spec.wx_fc_fallback_actuals          # pre-2022 era

    cfg = FeatureConfig.from_yaml(config)
    assert cfg.target_col == "price_eur_mwh"    # default kicks in
    assert cfg.output_path.name == "features_dk1_hourly.parquet"
    # every column the artifact references uses the region-neutral names
    pools = cfg.lag_pools
    assert "load_actual_mw" in pools["load"].columns
    # the target is lagged, at the price lags
    assert pools["price"].columns == ("price_eur_mwh",)
    # weather enters via globs: forecast at-hour + lagged, actuals lagged-only
    assert "wx_fc_*" in cfg.future_known
    assert "wx_act_*" not in cfg.future_known
    assert "wx_fc_*" in pools["exog"].columns
    # ERA5 actuals are lagged-only as a guard but never enter the feature set:
    # a ~5-day publication delay would NaN out the newest rows (see the config).
    assert not any("wx_act_*" in p.columns for p in pools.values())
    assert "wx_act_*" in cfg.actuals_lagged_only
    # fuel prices: lagged-only (in exog + leakage guard, never future-known)
    assert "fuel_*" in pools["exog"].columns
    assert "fuel_*" in cfg.actuals_lagged_only
    assert "fuel_*" not in cfg.future_known
    # TSO wind/solar forecasts publish after the gate (until 18:00 CET on d-1),
    # so an operational run never has tomorrow's: never at-hour, lagged from 48h,
    # and guarded so putting them back at-hour fails the build.
    assert not any(c.startswith("rf_") for c in cfg.future_known)
    assert min(pools["res"].lags_h) >= 48
    assert "rf_*" in cfg.actuals_lagged_only
    assert not any(c.startswith("rf_") for c in pools["exog"].columns)


def test_flow_neighbors_default_derivation(tmp_path):
    cfg = tmp_path / "min.yaml"
    cfg.write_text("region: DK1\nview:\n  local_tz: Europe/Copenhagen\n")
    spec = ViewSpec.from_yaml(cfg)
    # derived from the real interconnectors in epf.data.entsoe
    assert set(spec.flow_neighbors) == {"DK2", "DE_LU", "NO2", "SE3", "NL", "GB"}
    assert spec.holiday_country == "DK"
    assert spec.load_forecast_zones == ("DK1",)


def test_period_end_weather_is_restamped_to_the_hour_it_describes(db, tmp_path):
    # Open-Meteo stamps radiation at the END of its hour: the value at 01:00 is
    # the 00:00-01:00 mean, so it belongs to the 00:00 price hour. Temperature
    # is instantaneous and stays put.
    cfg = tmp_path / "wx_sw.yaml"
    cfg.write_text("regions:\n  DK1:\n"
                   "    - {name: p1, lat: 55.0, lon: 8.0, "
                   "variables: [temperature_2m, shortwave_radiation]}\n")
    con = duckdb.connect(str(db))
    con.execute("DELETE FROM weather_forecast")
    con.executemany(
        "INSERT INTO weather_forecast (timestamp_utc, region, point, temperature_2m, ssrd_wm2) "
        "VALUES (?, 'DK1', 'p1', ?, ?)", [(T0, 1.0, 0.0), (T1, 2.0, 300.0), (T2, 3.0, 500.0)])
    con.close()

    build_feature_view(SPEC, db_path=db, weather_config=cfg)
    con = duckdb.connect(str(db), read_only=True)
    df = con.execute(f"SELECT * FROM {view_name('DK1')}").df().set_index("timestamp_utc")
    con.close()

    assert df["wx_fc_ssrd_wm2_dk1_p1"].tolist()[:2] == [300.0, 500.0]
    assert pd.isna(df["wx_fc_ssrd_wm2_dk1_p1"].iloc[2])      # needs the 03:00 stamp
    assert df["wx_fc_temperature_2m_dk1_p1"].tolist() == [1.0, 2.0, 3.0]
