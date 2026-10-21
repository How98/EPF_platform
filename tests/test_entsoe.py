"""Offline tests for the ENTSO-E XML parser and window chunking."""

import pandas as pd

from epf.data.database import add_entsoe_reports, create_database, replace_day_ahead_prices
from epf.data.entsoe import REAL_BORDERS, _period_chunks, _tag_zone, parse_xml_bytes

PRICE_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<Publication_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3">
  <type>A44</type>
  <TimeSeries>
    <in_Domain.mRID>10YDK-1--------W</in_Domain.mRID>
    <out_Domain.mRID>10YDK-1--------W</out_Domain.mRID>
    <Period>
      <timeInterval><start>2024-01-01T00:00Z</start><end>2024-01-01T03:00Z</end></timeInterval>
      <resolution>PT60M</resolution>
      <Point><position>1</position><price.amount>50.10</price.amount></Point>
      <Point><position>2</position><price.amount>48.00</price.amount></Point>
      <Point><position>3</position><price.amount>55.30</price.amount></Point>
    </Period>
  </TimeSeries>
</Publication_MarketDocument>
"""

LOAD_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<GL_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0">
  <type>A65</type>
  <TimeSeries>
    <process.processType>A16</process.processType>
    <outBiddingZone_Domain.mRID>10YDK-1--------W</outBiddingZone_Domain.mRID>
    <Period>
      <timeInterval><start>2024-01-01T00:00Z</start><end>2024-01-01T02:00Z</end></timeInterval>
      <resolution>PT60M</resolution>
      <Point><position>1</position><quantity>3000</quantity></Point>
      <Point><position>2</position><quantity>3100</quantity></Point>
    </Period>
  </TimeSeries>
</GL_MarketDocument>
"""


# Trimmed from a real DK1 A84 response (2026-09-01): mFRR up (A01) and down (A02).
BALANCING_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<Balancing_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:balancingdocument:4:1">
  <type>A84</type>
  <process.processType>A16</process.processType>
  <TimeSeries>
    <businessType>A97</businessType>
    <mktPSRType.psrType>A03</mktPSRType.psrType>
    <flowDirection.direction>A01</flowDirection.direction>
    <Period>
      <timeInterval><start>2026-09-01T00:00Z</start><end>2026-09-01T00:30Z</end></timeInterval>
      <resolution>PT15M</resolution>
      <Point><position>1</position><activation_Price.amount>135.96</activation_Price.amount></Point>
      <Point><position>2</position><activation_Price.amount>140.82</activation_Price.amount></Point>
    </Period>
  </TimeSeries>
  <TimeSeries>
    <businessType>A97</businessType>
    <mktPSRType.psrType>A03</mktPSRType.psrType>
    <flowDirection.direction>A02</flowDirection.direction>
    <Period>
      <timeInterval><start>2026-09-01T00:00Z</start><end>2026-09-01T00:30Z</end></timeInterval>
      <resolution>PT15M</resolution>
      <Point><position>1</position><activation_Price.amount>127.3</activation_Price.amount></Point>
      <Point><position>2</position><activation_Price.amount>126.6</activation_Price.amount></Point>
    </Period>
  </TimeSeries>
</Balancing_MarketDocument>
"""


def test_balancing_prices_parse_and_ingest(tmp_path):
    """A84 -> one column per reserve/direction -> balancing_energy_prices (tmp_path DB)."""
    df = parse_xml_bytes(BALANCING_XML)
    assert df.shape == (2, 2)

    con = create_database(tmp_path / "test.duckdb")
    add_entsoe_reports(con, reports={"balancing_energy_prices": _tag_zone(df, "DK1")})
    rows = con.execute("SELECT mfrr_up_eur_mwh, mfrr_down_eur_mwh, afrr_up_eur_mwh "
                       "FROM balancing_energy_prices ORDER BY timestamp_utc").fetchall()
    con.close()
    assert rows == [(135.96, 127.3, None), (140.82, 126.6, None)]


def test_parse_price_document():
    df = parse_xml_bytes(PRICE_XML)
    assert df.shape == (3, 1)
    assert df.index.name == "timestamp_utc"
    assert list(df.index) == list(
        pd.date_range("2024-01-01T00:00Z", periods=3, freq="h"))
    assert df.iloc[:, 0].tolist() == [50.10, 48.00, 55.30]


def test_parse_load_document_column_label():
    df = parse_xml_bytes(LOAD_XML)
    # A65 + processType A16 -> "load_actual"
    assert list(df.columns) == ["load_actual"]
    assert df["load_actual"].tolist() == [3000.0, 3100.0]


def _price_doc(curve: str, points: str) -> bytes:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<Publication_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3">
  <type>A44</type>
  <TimeSeries>
    <in_Domain.mRID>10YDK-1--------W</in_Domain.mRID>
    <out_Domain.mRID>10YDK-1--------W</out_Domain.mRID>
    {curve}
    <Period>
      <timeInterval><start>2022-06-06T22:00Z</start><end>2022-06-07T04:00Z</end></timeInterval>
      <resolution>PT60M</resolution>
      {points}
    </Period>
  </TimeSeries>
</Publication_MarketDocument>""".encode()


def test_a03_omitted_repeats_hold_until_next_position():
    # The real failure (DK1 2022-06-07): position 3 repeats position 2 and the
    # tail repeats position 5, so ENTSO-E omits both. List order put 40.0 at
    # slot 3 and dropped the last hour; positions + hold must give the full day.
    pts = "".join(f"<Point><position>{p}</position><price.amount>{v}</price.amount></Point>"
                  for p, v in ((1, 10.0), (2, 20.0), (4, 40.0), (5, 50.0)))
    df = parse_xml_bytes(_price_doc("<curveType>A03</curveType>", pts))
    assert list(df.index) == list(pd.date_range("2022-06-06T22:00Z", periods=6, freq="h"))
    assert df.iloc[:, 0].tolist() == [10.0, 20.0, 20.0, 40.0, 50.0, 50.0]

    # Without A03 an absent position is a genuine gap: no hold, but no shift either.
    df = parse_xml_bytes(_price_doc("<curveType>A01</curveType>", pts))
    assert df.iloc[:, 0].to_dict() == {
        pd.Timestamp("2022-06-06T22:00Z"): 10.0, pd.Timestamp("2022-06-06T23:00Z"): 20.0,
        pd.Timestamp("2022-06-07T01:00Z"): 40.0, pd.Timestamp("2022-06-07T02:00Z"): 50.0}


def test_parse_empty_document():
    xml = b'<doc xmlns="urn:x"><type>A44</type></doc>'
    assert parse_xml_bytes(xml).empty


def test_period_chunks_max_one_year_exclusive_end():
    chunks = _period_chunks(pd.Timestamp("2019-01-01"), pd.Timestamp("2021-06-01"))
    assert chunks == [
        ("201901010000", "202001010000"),
        ("202001010000", "202101010000"),
        ("202101010000", "202106010000"),
    ]


def test_real_borders_are_symmetric():
    assert len(REAL_BORDERS) == len(set(REAL_BORDERS))
    for a, b in REAL_BORDERS:
        assert (b, a) in REAL_BORDERS


# Shape of the real DE_LU A44 response (2024-06-03, values trimmed): the hourly
# day-ahead price is sequence 1, a second 15-minute auction sequence 2.
DE_LU_TWO_SEQUENCES_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<Publication_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3">
  <type>A44</type>
  <TimeSeries>
    <classificationSequence_AttributeInstanceComponent><classificationSequence_AttributeInstanceComponent.position>2</classificationSequence_AttributeInstanceComponent.position></classificationSequence_AttributeInstanceComponent>
    <Period>
      <timeInterval><start>2024-06-02T22:00Z</start><end>2024-06-02T23:00Z</end></timeInterval>
      <resolution>PT15M</resolution>
      <Point><position>1</position><price.amount>89.60</price.amount></Point>
      <Point><position>2</position><price.amount>79.50</price.amount></Point>
      <Point><position>3</position><price.amount>52.78</price.amount></Point>
      <Point><position>4</position><price.amount>22.59</price.amount></Point>
    </Period>
  </TimeSeries>
  <TimeSeries>
    <classificationSequence_AttributeInstanceComponent><classificationSequence_AttributeInstanceComponent.position>1</classificationSequence_AttributeInstanceComponent.position></classificationSequence_AttributeInstanceComponent>
    <Period>
      <timeInterval><start>2024-06-02T22:00Z</start><end>2024-06-02T23:00Z</end></timeInterval>
      <resolution>PT60M</resolution>
      <Point><position>1</position><price.amount>98.26</price.amount></Point>
    </Period>
  </TimeSeries>
</Publication_MarketDocument>
"""


def test_price_sequences_stay_apart_and_land_in_their_own_tables(tmp_path):
    con = create_database(tmp_path / "t.duckdb")
    df = _tag_zone(parse_xml_bytes(DE_LU_TWO_SEQUENCES_XML), "DE_LU")
    add_entsoe_reports(con, reports={"day_ahead_prices": df})

    # sequence 1 exactly as published: one hourly point, no NULL quarter rows
    assert con.execute("SELECT minute(timestamp_utc), price_eur_mwh FROM day_ahead_prices"
                       ).fetchall() == [(0, 98.26)]
    other = con.execute("SELECT sequence, price_eur_mwh FROM day_ahead_prices_other_sequences "
                        "ORDER BY timestamp_utc").fetchall()
    assert other == [(2, 89.60), (2, 79.50), (2, 52.78), (2, 22.59)]


def test_repair_prices_removes_the_blend_and_keeps_undownloaded_days(tmp_path):
    con = create_database(tmp_path / "t.duckdb")
    # The pre-fix blend: sequence 1 at :00, sequence 2 at :15-:45, all in one table,
    # plus a day the fresh download does not cover (a failed chunk must delete nothing).
    con.executemany("INSERT INTO day_ahead_prices VALUES (?, 'DE_LU', ?)", [
        ("2024-06-02 22:00:00+00", 98.26), ("2024-06-02 22:15:00+00", 79.50),
        ("2024-06-02 22:30:00+00", 52.78), ("2024-06-02 22:45:00+00", 22.59),
        ("2024-06-01 12:15:00+00", 11.0)])
    fresh = _tag_zone(parse_xml_bytes(DE_LU_TWO_SEQUENCES_XML), "DE_LU")

    replace_day_ahead_prices(con, fresh)

    rows = con.execute("SELECT strftime(timestamp_utc AT TIME ZONE 'UTC', '%d %H:%M'), price_eur_mwh "
                       "FROM day_ahead_prices ORDER BY timestamp_utc").fetchall()
    assert rows == [("01 12:15", 11.0), ("02 22:00", 98.26)]
    assert con.execute("SELECT COUNT(*) FROM day_ahead_prices_other_sequences").fetchone()[0] == 4


def test_repair_prices_failure_rolls_the_zone_back(tmp_path, monkeypatch):
    """The delete and the re-insert land together or not at all, and a failure
    leaves no open transaction on the caller's connection."""
    import pytest

    import epf.data.database as db

    con = create_database(tmp_path / "t.duckdb")
    con.executemany("INSERT INTO day_ahead_prices VALUES (?, 'DE_LU', ?)", [
        ("2024-06-02 22:00:00+00", 98.26), ("2024-06-02 22:15:00+00", 79.50)])
    fresh = _tag_zone(parse_xml_bytes(DE_LU_TWO_SEQUENCES_XML), "DE_LU")

    def fail(*a, **k):                  # the re-insert fails after the delete ran
        raise RuntimeError("insert failed")
    monkeypatch.setattr(db, "add_entsoe_reports", fail)
    with pytest.raises(RuntimeError, match="insert failed"):
        db.replace_day_ahead_prices(con, fresh)

    assert con.execute("SELECT COUNT(*) FROM day_ahead_prices").fetchone()[0] == 2   # delete undone
    con.execute("BEGIN")                # no transaction left open
    con.execute("COMMIT")
