"""Offline tests for the Energinet downloader and its DB ingest.
DB tests run on a pytest tmp_path — NEVER the real data/database/ path."""

import pandas as pd

from epf.data.database import add_energinet, apply_schema, create_database
from epf.data.energinet import EDS_DATASETS, parse_records


def _imbalance_record(price):
    """A real ImbalancePrice record (2026-09-15), DKK columns included as the API sends them."""
    return {"TimeUTC": "2026-09-15T17:30:00", "TimeDK": "2026-09-15T19:30:00",
            "PriceArea": "DK1", "SatisfiedDemand": 0.0, "ImbalancePriceEUR": price,
            "ImbalancePriceDKK": None, "SpotPriceEUR": 248.3, "DominatingDirection": 0,
            "aFRRUpMW": 0.0, "aFRRVWAUpEUR": 0.0, "aFRRVWAUpDKK": 0.0,
            "aFRRDownMW": -3.92, "aFRRVWADownEUR": 145.23, "aFRRVWADownDKK": 1085.62,
            "mFRRMarginalPriceUpEUR": 248.3, "mFRRMarginalPriceUpDKK": 1856.09,
            "mFRRMarginalPriceDownEUR": 179.0, "mFRRMarginalPriceDownDKK": 1338.06}


def test_parse_records_keeps_eur_columns_in_utc():
    df = parse_records("ImbalancePrice", [_imbalance_record(None)])
    assert list(df.columns) == ["timestamp_utc", "region",
                                *EDS_DATASETS["ImbalancePrice"].columns.values()]
    assert df["timestamp_utc"].iloc[0] == pd.Timestamp("2026-09-15 17:30", tz="UTC")
    assert df["region"].iloc[0] == "DK1"
    assert pd.isna(df["imbalance_price_eur_mwh"].iloc[0])   # quarter not settled yet
    assert df["afrr_down_mwh"].iloc[0] == -3.92
    assert not [c for c in df.columns if "dkk" in c]


def test_parse_records_single_area_dataset_gets_fixed_region():
    rec = {"HourUTC": "2026-09-16T21:00:00", "HourDK": "2026-09-16T23:00:00",
           "FCRdomestic_MW": 4.0, "FCRabroad_MW": 25.0, "FCRcross_EUR": 21.25,
           "FCRcross_DKK": 158.85, "FCRdk_EUR": 21.25, "FCRdk_DKK": 158.85}
    df = parse_records("FcrDK1", [rec])
    assert df["region"].tolist() == ["DK1"]
    assert df["dk_price_eur_mw"].iloc[0] == 21.25


def test_parse_records_empty_response():
    df = parse_records("mFRRCapacityMarket", [])
    assert df.empty and "up_price_eur_mw" in df.columns


def test_energinet_ingest_upsert_and_table_autocreate(tmp_path):
    con = create_database(tmp_path / "test.duckdb")

    def ingest(price):
        add_energinet(con, frames={"ImbalancePrice": parse_records(
            "ImbalancePrice", [_imbalance_record(price)])})

    # fill-missing upsert: unsettled NULL inserted, backfilled, then NOT overwritten
    ingest(None)
    ingest(250.0)
    ingest(999.0)
    assert con.execute("SELECT count(*), max(imbalance_price_eur_mwh) FROM imbalance_prices"
                       ).fetchone() == (1, 250.0)

    # A DB created before the Energinet schema gets the table from apply_schema
    con.execute("DROP TABLE imbalance_prices")
    apply_schema(con)
    ingest(250.0)
    assert con.execute("SELECT count(*) FROM imbalance_prices").fetchone()[0] == 1
    con.close()
