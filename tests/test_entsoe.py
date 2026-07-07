"""Offline tests for the ENTSO-E XML parser and window chunking."""

import pandas as pd

from epf.data.entsoe import REAL_BORDERS, _period_chunks, parse_xml_bytes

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
