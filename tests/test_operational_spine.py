"""The view's spine must carry hours with no published price yet.

Without them the artifact stops at the last settled hour and a day-ahead forecast
has nothing to predict on. tmp_path DB only — NEVER data/database/.
"""

import duckdb
import pytest

from epf.data.database import create_database
from epf.features.feature_view import ViewSpec, build_feature_view, view_name


def _t(hour: int) -> str:
    return f"2024-01-01 {hour:02d}:00:00+00"


SPEC = ViewSpec(
    region="DK1", holiday_country="DK", local_tz="Europe/Copenhagen",
    load_forecast_zones=("DK1",), res_forecast_zones=(), weather_zones=("DK1",),
    generation={}, flow_neighbors=(), sched_neighbors=(), ntc_neighbors=(),
)


@pytest.fixture
def wx_config(tmp_path):
    path = tmp_path / "weather_config.yaml"
    path.write_text(
        "regions:\n"
        "  DK1:\n"
        "    - {name: p1, lat: 55.0, lon: 8.0, variables: [temperature_2m]}\n"
    )
    return path


@pytest.fixture
def db(tmp_path):
    """Prices settle through 01:00; the day-ahead load forecast already covers 03:00."""
    path = tmp_path / "operational.duckdb"
    con = create_database(path)
    con.executemany("INSERT INTO day_ahead_prices VALUES (?, 'DK1', ?)",
                    [(_t(0), 50.0), (_t(1), 60.0)])
    con.executemany("INSERT INTO day_ahead_load_forecast VALUES (?, 'DK1', ?)",
                    [(_t(h), 2400.0 + h) for h in range(4)])
    con.close()
    return path


def test_spine_carries_unpriced_future_hours(db, wx_config):
    assert build_feature_view(SPEC, db_path=db, weather_config=wx_config) == 4

    con = duckdb.connect(str(db), read_only=True)
    df = con.execute(
        f"SELECT * FROM {view_name('DK1')} ORDER BY timestamp_utc").df()
    con.close()

    assert df["price_eur_mwh"].notna().tolist() == [True, True, False, False]
    # The future rows still carry their day-ahead features — otherwise the
    # artifact's no-NaN gate would drop the very rows we want to forecast.
    assert df["load_forecast_mw_dk1"].iloc[-1] == 2403.0


def test_no_future_rows_when_nothing_outruns_the_price(db, wx_config):
    """No load-forecast hours past the last price -> exactly the old spine."""
    con = duckdb.connect(str(db))
    con.execute("DELETE FROM day_ahead_load_forecast WHERE timestamp_utc > ?", [_t(1)])
    con.close()

    assert build_feature_view(SPEC, db_path=db, weather_config=wx_config) == 2


def test_a_neighbour_zone_can_supply_the_future_hours(db, wx_config):
    """Publication times differ per TSO: if the target zone's own load forecast
    lags its published price (observed for DK1), a configured neighbour still
    extends the spine. Completeness stays the no-NaN gate's job."""
    import dataclasses

    con = duckdb.connect(str(db))
    # DK1 itself stops at the last priced hour; DK2 already covers 02:00/03:00.
    con.execute("DELETE FROM day_ahead_load_forecast WHERE timestamp_utc > ?", [_t(1)])
    con.executemany("INSERT INTO day_ahead_load_forecast VALUES (?, 'DK2', ?)",
                    [(_t(h), 1200.0) for h in range(4)])
    con.close()

    spec = dataclasses.replace(SPEC, load_forecast_zones=("DK1", "DK2"))
    assert build_feature_view(spec, db_path=db, weather_config=wx_config) == 4
