"""Offline tests for the ENTSO-E XML parser and window chunking."""

import pandas as pd

from epf.data.database import add_entsoe_reports, create_database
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
