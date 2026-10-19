"""DB schema round-trip on a pytest tmp_path — NEVER the real data/database/ path."""

import pandas as pd

from epf.data.database import (
    DATA_TABLES,
    create_database,
    delete_database,
    empty_database,
    add_entsoe_reports,
    add_weather,
)
from epf.data.weather import WEATHER_COLUMNS, format_weather_df


def _count(con, table):
    return con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def _load_df(price):
    return pd.DataFrame({
        "timestamp_utc": ["2024-01-01 00:00:00+00:00"],
        "region": ["DK1"],
        "load": [price],
    })


def test_schema_roundtrip_and_upsert(tmp_path):
    con = create_database(tmp_path / "test.duckdb")

    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    assert set(DATA_TABLES) <= tables
    assert _count(con, "dim_region") == 8

    # fill-missing upsert: NULL inserted, then backfilled, then NOT overwritten
    add_entsoe_reports(con, reports={"day_ahead_load_forecast": _load_df(float("nan"))})
    assert _count(con, "day_ahead_load_forecast") == 1
    assert con.execute("SELECT load_mw FROM day_ahead_load_forecast").fetchone()[0] is None

    add_entsoe_reports(con, reports={"day_ahead_load_forecast": _load_df(50.0)})
    add_entsoe_reports(con, reports={"day_ahead_load_forecast": _load_df(99.0)})
    assert _count(con, "day_ahead_load_forecast") == 1
    assert con.execute("SELECT load_mw FROM day_ahead_load_forecast").fetchone()[0] == 50.0

    # overwrite (the A03 repair path): a downloaded value replaces the stored
    # one, but a downloaded NULL never erases it
    add_entsoe_reports(con, reports={"day_ahead_load_forecast": _load_df(99.0)}, overwrite=True)
    assert con.execute("SELECT load_mw FROM day_ahead_load_forecast").fetchone()[0] == 99.0
    add_entsoe_reports(con, reports={"day_ahead_load_forecast": _load_df(float("nan"))}, overwrite=True)
    assert con.execute("SELECT load_mw FROM day_ahead_load_forecast").fetchone()[0] == 99.0

    # weather source routing: actuals df lands only in weather_actuals
    wdf = format_weather_df(pd.DataFrame({
        "timestamp_utc": ["2024-01-01T00:00", "2024-01-01T01:00"],
        "region": ["DK1", "DK1"], "point": ["p1", "p1"],
        "latitude": [56.0, 56.0], "longitude": [8.0, 8.0],
        "temperature_2m": [1.5, 2.5],
    }))
    add_weather(con, weather_df=wdf, source="actuals")
    assert _count(con, "weather_actuals") == 2
    assert _count(con, "weather_forecast") == 0

    empty_database(con)
    assert all(_count(con, t) == 0 for t in DATA_TABLES)
    assert _count(con, "dim_region") == 8  # seed survives emptying
    con.close()


def test_delete_database_removes_file(tmp_path):
    db = tmp_path / "test.duckdb"
    create_database(db).close()
    assert db.exists()
    delete_database(db)
    assert not db.exists()


def test_every_open_shares_the_duckdb_limits(tmp_path, monkeypatch):
    """With limits set, the three open paths share one file (DuckDB rejects a second
    open with a different config), and the limits hold."""
    from epf.data import database, forecasts
    monkeypatch.setitem(database.DUCKDB_CONFIG, "threads", "2")
    monkeypatch.setitem(database.DUCKDB_CONFIG, "memory_limit", "256MB")
    path = tmp_path / "test.duckdb"
    with create_database(path) as a, forecasts.connect(path) as b, database.connect(path) as c:
        assert a.execute("SELECT current_setting('threads')").fetchone()[0] == 2
        assert b.execute("SELECT current_setting('memory_limit')").fetchone()[0].startswith("244")
        c.execute("SELECT 1")
