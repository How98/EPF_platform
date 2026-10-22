"""Offline tests for the fuel price downloader and its DB ingest.
DB tests run on a pytest tmp_path — NEVER the real data/database/ path."""

import pandas as pd
import pytest

from epf.data.database import add_fuel_prices, apply_schema, create_database
from epf.data.fuel import FUEL_COLUMNS, parse_chart


def _chart_payload(ts_closes):
    """Minimal Yahoo v8 chart JSON with the given (unix_ts, close) pairs."""
    return {"chart": {"result": [{
        "timestamp": [t for t, _ in ts_closes],
        "indicators": {"quote": [{"close": [c for _, c in ts_closes]}]},
    }], "error": None}}


def test_parse_chart_normalizes_and_drops_nulls():
    # 2024-01-02 14:30 UTC session open + a null-close holiday bar
    df = parse_chart(_chart_payload([(1704205800, 32.5), (1704292200, None)]),
                     "ttf_gas")
    assert list(df.columns) == FUEL_COLUMNS
    assert len(df) == 1
    assert df["timestamp_utc"].iloc[0] == pd.Timestamp("2024-01-02", tz="UTC")
    assert df["series"].iloc[0] == "ttf_gas"
    assert df["price_eur"].iloc[0] == 32.5


def test_parse_chart_raises_on_error_payload():
    payload = {"chart": {"result": None,
                         "error": {"description": "No data found"}}}
    with pytest.raises(ValueError, match="No data found"):
        parse_chart(payload, "ttf_gas")


def _fuel_df(price, ts="2024-01-02"):
    return pd.DataFrame({
        "timestamp_utc": [pd.Timestamp(ts, tz="UTC")],
        "series": ["ttf_gas"],
        "price_eur": [price],
    })


def test_fuel_ingest_upsert_and_table_autocreate(tmp_path):
    con = create_database(tmp_path / "test.duckdb")

    # fill-missing upsert: NULL inserted, backfilled, then NOT overwritten
    add_fuel_prices(con, fuel_df=_fuel_df(float("nan")))
    add_fuel_prices(con, fuel_df=_fuel_df(30.0))
    add_fuel_prices(con, fuel_df=_fuel_df(99.0))
    assert con.execute("SELECT count(*), max(price_eur) FROM fuel_prices"
                       ).fetchone() == (1, 30.0)

    # A DB created before the fuel schema gets the table from apply_schema
    con.execute("DROP TABLE fuel_prices")
    apply_schema(con)
    add_fuel_prices(con, fuel_df=_fuel_df(30.0))
    assert con.execute("SELECT count(*) FROM fuel_prices").fetchone()[0] == 1
    con.close()
