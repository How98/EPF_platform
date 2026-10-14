"""ENTSO-E Transparency downloader: tidy DataFrames for every DB report.

Requests are chunked to <=1 year (ENTSO-E per-request cap); period_end is exclusive.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from dotenv import load_dotenv
from lxml import etree
from requests.adapters import HTTPAdapter, Retry

__all__ = [
    "ReportConfig",
    "load_api_token",
    "download_zone_report",
    "download_border_report",
    "download_all_reports",
    "parse_xml_bytes",
    "ZONE_REPORTS",
    "BORDER_REPORTS",
    "ZONE_LABELS",
    "LABEL_TO_EIC",
    "INTERCONNECTORS",
    "REAL_BORDERS",
]


DOC_TYPE_LABELS = {
    "A44": "price",
    "A65": "load",
    "A69": "wind_solar",
    "A71": "gen_forecast",
    "A75": "gen_per_type",
    "A11": "phys_flow",
    "A09": "sched_exchange",
    "A61": "ntc",
    "A25": "alloc_result",
    "A72": "reservoir",
    "A70": "load_forecast_margin",
    "A84": "balancing_price",
}

# A84 balancing TimeSeries: reserve product (businessType) and flowDirection.
RESERVE_LABELS = {"A95": "fcr", "A96": "afrr", "A97": "mfrr", "A98": "rr"}
DIRECTION_LABELS = {"A01": "up", "A02": "down"}

PSR_TYPE_LABELS = {
    "B01": "biomass",
    "B02": "fossil_brown_coal",
    "B03": "fossil_coal_gas",
    "B04": "fossil_gas",
    "B05": "fossil_hard_coal",
    "B06": "fossil_oil",
    "B09": "geothermal",
    "B10": "hydro_pumped",
    "B11": "hydro_river",
    "B12": "hydro_reservoir",
    "B13": "marine",
    "B14": "nuclear",
    "B15": "other_renewable",
    "B16": "solar",
    "B17": "waste",
    "B18": "wind_offshore",
    "B19": "wind_onshore",
    "B20": "other",
}

# NOTE: SE4 is commented out below but still appears in INTERCONNECTORS (and so
# in REAL_BORDERS) and in the DB region seed. ViewSpec.flow_neighbors defaults to
# REAL_BORDERS, so a region config bordering SE4 would ask the view for a
# net_flow_se4 column that can never be populated. Re-enable it here, or drop it
# from INTERCONNECTORS, before modelling DK2 / DE_LU.
ZONE_LABELS = {
    "10YDK-1--------W": "DK1",
    "10YDK-2--------M": "DK2",
    "10Y1001A1001A82H": "DE_LU",
    "10YNO-2--------T": "NO2",
    "10YNL----------L": "NL",
    "10YGB----------A": "GB",
    "10Y1001A1001A46L": "SE3",
    # "10Y1001A1001A47J": "SE4",
}

LABEL_TO_EIC = {label: eic for eic, label in ZONE_LABELS.items()}

# Real interconnectors between the modelled bidding zones (undirected physical links).
INTERCONNECTORS = (
    ("DK1", "DK2"),     # Great Belt
    ("DK1", "DE_LU"),   # Jutland–Germany
    ("DK1", "NO2"),     # Skagerrak
    ("DK1", "SE3"),     # Konti-Skan
    ("DK1", "NL"),      # COBRAcable
    ("DK1", "GB"),      # Viking Link
    ("DK2", "DE_LU"),   # Kontek
    ("DK2", "SE4"),     # Öresund
    ("DE_LU", "NL"),    # AC border
    ("DE_LU", "NO2"),   # NordLink
    ("DE_LU", "SE4"),   # Baltic Cable
    ("NO2", "NL"),      # NorNed
    ("NO2", "GB"),      # North Sea Link
    ("NL", "GB"),       # BritNed
    ("SE3", "SE4"),     # internal Swedish zone boundary
)

# Both flow directions for every real link — the only meaningful cross-border pairs.
REAL_BORDERS = tuple(pair for a, b in INTERCONNECTORS for pair in ((a, b), (b, a)))


ENTSOE_API_URL = "https://web-api.tp.entsoe.eu/api"
REQUEST_TIMEOUT_SEC = 60

# Exponential backoff on 429/5xx and connection errors; 4xx raises immediately.
_session = requests.Session()
_session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=3, backoff_factor=5, status_forcelist=(429, 500, 502, 503, 504))))
# urllib3's retry warnings print the full URL, token included (seen in the Railway
# logs 2026-10-14); the final error still surfaces, token masked, via _request_with_retry.
logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)
LOG = logging.getLogger(__name__)


def load_api_token(env_path: Path | None = None) -> str:
    load_dotenv(env_path)  # None: walks up from CWD looking for .env
    token = os.environ.get("ENTSOE_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError("ENTSOE_API_TOKEN is not set.")
    return token


def _resolve_window(config: "ReportConfig") -> tuple[pd.Timestamp, pd.Timestamp]:
    """The [start, end) window to download: explicit period_* if set, else the year range."""
    if config.period_start is not None and config.period_end is not None:
        return pd.Timestamp(config.period_start), pd.Timestamp(config.period_end)
    if config.period_start is not None or config.period_end is not None:
        raise ValueError("Set both period_start and period_end, or neither.")
    return (pd.Timestamp(f"{config.start_year}-01-01"),
            pd.Timestamp(f"{config.end_year + 1}-01-01"))


def _period_chunks(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[str, str]]:
    """Split [start, end) into <=1-year (periodStart, periodEnd) strings — ENTSO-E's per-request cap."""
    chunks = []
    cur = start
    while cur < end:
        nxt = min(cur + pd.DateOffset(years=1), end)
        chunks.append((cur.strftime("%Y%m%d%H%M"), nxt.strftime("%Y%m%d%H%M")))
        cur = nxt
    return chunks


def _request_with_retry(params: dict, api_token: str) -> bytes:
    """GET the ENTSO-E API (retries handled by the session). Error responses raise
    with the ENTSO-E reason text included."""
    try:
        resp = _session.get(ENTSOE_API_URL, params={**params, "securityToken": api_token},
                            timeout=REQUEST_TIMEOUT_SEC)
    except requests.RequestException as exc:   # its message carries the URL, token included
        raise requests.RequestException(str(exc).replace(api_token, "***")) from None
    if not resp.ok:
        raise requests.HTTPError(f"ENTSO-E API returned {resp.status_code}: {resp.text[:500]}")
    return resp.content


def _detect_namespace(root: etree._Element) -> str:
    match = re.match(r"\{(.+?)\}", root.tag)
    return match.group(1) if match else ""


def _tag(ns: str, local: str) -> str:
    return f"{{{ns}}}{local}" if ns else local


def _find_text(el: etree._Element, ns: str, path: str) -> Optional[str]:
    """Find element text by dot-path: literal tag (<price.amount>) then nested traversal."""
    literal = el.find(_tag(ns, path))
    if literal is not None:
        return literal.text

    parts = path.split(".")
    if len(parts) == 1:
        return None
    current = el
    for part in parts:
        current = current.find(_tag(ns, part))
        if current is None:
            return None
    return current.text


def _resolve_timestamps(start_str: str, end_str: str, resolution: str) -> pd.DatetimeIndex:
    """Every slot of a Period: [start, end) at its resolution. Position p is slot p-1."""
    freq_map = {
        "PT15M": "15min", "PT30M": "30min", "PT60M": "h",
        "P1D": "D", "P7D": "7D", "P1M": "MS", "P1Y": "YS",
    }
    freq = freq_map.get(resolution)
    if freq is None:
        raise ValueError(f"Unsupported resolution: {resolution}")
    return pd.date_range(pd.Timestamp(start_str), pd.Timestamp(end_str), freq=freq,
                         inclusive="left")


@dataclass
class TimeSeriesMetadata:
    doc_type: str
    process_type: Optional[str]
    psr_type: Optional[str]
    in_domain: Optional[str]
    out_domain: Optional[str]
    business_type: Optional[str]
    flow_direction: Optional[str] = None
    # classificationSequence position. DE_LU A44 carries the day-ahead price as
    # sequence 1 and a second auction as sequence 2; an unnumbered series is 1.
    sequence: int = 1


def _extract_ts_metadata(ts: etree._Element, ns: str, doc_type: str) -> TimeSeriesMetadata:
    process_type = _find_text(ts, ns, "process.processType")
    business_type = _find_text(ts, ns, "businessType")
    flow_direction = _find_text(ts, ns, "flowDirection.direction")

    psr_el = ts.find(_tag(ns, "MktPSRType"))
    psr_type = _find_text(psr_el, ns, "psrType") if psr_el is not None else None

    in_domain = (_find_text(ts, ns, "inBiddingZone_Domain.mRID")
                 or _find_text(ts, ns, "in_Domain.mRID"))
    out_domain = (_find_text(ts, ns, "outBiddingZone_Domain.mRID")
                  or _find_text(ts, ns, "out_Domain.mRID"))

    return TimeSeriesMetadata(
        doc_type=doc_type, process_type=process_type, psr_type=psr_type,
        in_domain=in_domain, out_domain=out_domain, business_type=business_type,
        flow_direction=flow_direction,
        sequence=int(ts.findtext(".//" + _tag(ns, "classificationSequence_AttributeInstanceComponent.position")) or 1),
    )


def _build_column_name(meta: TimeSeriesMetadata, value_field: str) -> str:
    parts = [DOC_TYPE_LABELS.get(meta.doc_type, meta.doc_type)]

    if meta.psr_type:
        parts.append(PSR_TYPE_LABELS.get(meta.psr_type, meta.psr_type))

    if meta.business_type in RESERVE_LABELS:
        parts.append(RESERVE_LABELS[meta.business_type])
    if meta.flow_direction:
        parts.append(DIRECTION_LABELS.get(meta.flow_direction, meta.flow_direction))

    if meta.in_domain and meta.out_domain and meta.in_domain != meta.out_domain:
        in_label = ZONE_LABELS.get(meta.in_domain, meta.in_domain)
        out_label = ZONE_LABELS.get(meta.out_domain, meta.out_domain)
        parts.append(f"{out_label}_to_{in_label}")

    process_labels = {"A01": "da_forecast", "A16": "actual", "A18": "intraday"}
    if meta.process_type and meta.process_type in process_labels:
        parts.append(process_labels[meta.process_type])

    if value_field != "quantity":
        parts.append(value_field)

    # Keep every published series apart: merging sequences under one name let
    # the last-parsed series overwrite the other at shared timestamps.
    if meta.sequence != 1:
        parts.append(f"seq{meta.sequence}")

    return "_".join(parts)


def parse_xml_bytes(content: bytes) -> pd.DataFrame:
    """Parse raw ENTSOE XML bytes (an API response) into a timestamp-indexed DataFrame."""
    root = etree.fromstring(content)
    ns = _detect_namespace(root)
    doc_type = root.findtext(_tag(ns, "type"), default="")

    all_series: dict[str, pd.Series] = {}

    for ts in root.iter(_tag(ns, "TimeSeries")):
        meta = _extract_ts_metadata(ts, ns, doc_type)
        # A03 ("variable sized block") OMITS a point whose value repeats the one
        # before it: each value holds until the next listed position, the last one
        # until the period ends. ENTSO-E serves every report this way. Reading the
        # points in list order instead shifted every value after an omission to an
        # earlier timestamp and dropped the period's tail (verified: DK1 prices on
        # 2022-06-07 from 11:00 UTC on were one hour early, 21:00 missing).
        compressed = _find_text(ts, ns, "curveType") == "A03"

        for period in ts.iter(_tag(ns, "Period")):
            ti = period.find(_tag(ns, "timeInterval"))
            if ti is None:
                continue
            grid = _resolve_timestamps(ti.findtext(_tag(ns, "start"), default=""),
                                       ti.findtext(_tag(ns, "end"), default=""),
                                       period.findtext(_tag(ns, "resolution"), default=""))

            points = list(period.iter(_tag(ns, "Point")))
            if not points:
                continue
            positions = [int(_find_text(pt, ns, "position")) for pt in points]

            # GL/Transmission docs use "quantity"; A44 prices use "price.amount";
            # A84 balancing prices use "activation_Price.amount".
            for value_field in ("quantity", "price.amount", "activation_Price.amount"):
                by_pos = {p: float(v) for p, v in
                          ((p, _find_text(pt, ns, value_field)) for p, pt in zip(positions, points))
                          if v is not None}
                if not by_pos:
                    continue

                # Timestamps come from <position>, never from list order.
                values = pd.Series(by_pos).reindex(range(1, len(grid) + 1))
                if compressed:
                    values = values.ffill()
                col_name = _build_column_name(meta, value_field)
                series = pd.Series(values.to_numpy(), index=grid, name=col_name).dropna()

                if col_name in all_series:
                    all_series[col_name] = pd.concat([all_series[col_name], series])
                else:
                    all_series[col_name] = series

    if not all_series:
        LOG.debug("No time series found in API response")
        return pd.DataFrame()

    # Dedup before joining — A75 can repeat timestamps across TimeSeries of one PSR type.
    for col_name in all_series:
        s = all_series[col_name]
        if s.index.has_duplicates:
            all_series[col_name] = s.groupby(s.index).last()

    df = pd.DataFrame(all_series)
    df.index.name = "timestamp_utc"
    df = df.sort_index()
    return df[~df.index.duplicated(keep="last")]


@dataclass(frozen=True)
class ReportConfig:
    api_token: str
    start_year: int = 2019
    end_year: int = 2025
    # Zone labels for per-zone reports; defaults to every known zone.
    zones: tuple[str, ...] = tuple(ZONE_LABELS.values())
    # (from, to) label pairs; None = real interconnectors (REAL_BORDERS) within `zones`.
    borders: tuple[tuple[str, str], ...] | None = None
    # Explicit UTC [start, end) window; overrides start/end_year. period_end is exclusive.
    period_start: str | None = None
    period_end: str | None = None


def _resolve_borders(config: ReportConfig) -> list[tuple[str, str]]:
    if config.borders is not None:
        return list(config.borders)
    zones = set(config.zones)
    return [(a, b) for a, b in REAL_BORDERS if a in zones and b in zones]


# Domain param names differ per document type — see the ENTSO-E API Guide §4.
def _price_params(eic: str) -> dict:            # A44 day-ahead prices
    return {"documentType": "A44", "in_Domain": eic, "out_Domain": eic}

def _load_forecast_params(eic: str) -> dict:    # A65/A01 day-ahead load forecast
    return {"documentType": "A65", "processType": "A01", "outBiddingZone_Domain": eic}

def _total_load_params(eic: str) -> dict:       # A65/A16 actual total load
    return {"documentType": "A65", "processType": "A16", "outBiddingZone_Domain": eic}

def _gen_by_type_params(eic: str) -> dict:      # A75/A16 actual generation per type
    return {"documentType": "A75", "processType": "A16", "in_Domain": eic}

def _solar_wind_params(eic: str) -> dict:       # A69/A01 wind & solar forecast
    return {"documentType": "A69", "processType": "A01", "in_Domain": eic}

def _reservoir_params(eic: str) -> dict:        # A72 water reservoir filling
    return {"documentType": "A72", "in_Domain": eic}

def _balancing_price_params(eic: str) -> dict:  # A84/A16 activated balancing energy prices
    # ponytail: queries the control area with the bidding-zone EIC — verified for DK1.
    # DE_LU's control area is its LFC block (10YCB-GERMANY--8) and returns nothing here;
    # add a zone -> control-area EIC map when a DE_LU imbalance config exists.
    return {"documentType": "A84", "processType": "A16", "controlArea_Domain": eic}

def _physical_flow_params(out_eic: str, in_eic: str) -> dict:   # A11 physical flow
    return {"documentType": "A11", "out_Domain": out_eic, "in_Domain": in_eic}

def _scheduled_params(out_eic: str, in_eic: str) -> dict:       # A09 scheduled exchange (day-ahead)
    return {"documentType": "A09", "out_Domain": out_eic, "in_Domain": in_eic,
            "contract_MarketAgreement.Type": "A01"}

def _ntc_params(out_eic: str, in_eic: str) -> dict:            # A61 forecasted transfer capacity (day-ahead)
    return {"documentType": "A61", "out_Domain": out_eic, "in_Domain": in_eic,
            "contract_MarketAgreement.Type": "A01"}

ZONE_REPORTS = {
    "day_ahead_prices":        _price_params,
    "day_ahead_load_forecast": _load_forecast_params,
    "total_load":              _total_load_params,
    "generation_by_type":      _gen_by_type_params,
    "day_ahead_solar_wind":    _solar_wind_params,
    "water_reservoirs":        _reservoir_params,
    "balancing_energy_prices": _balancing_price_params,
}

BORDER_REPORTS = {  # name -> (params builder, value column name)
    "physical_flows":                 (_physical_flow_params, "flow_mw"),
    "scheduled_transmissions":        (_scheduled_params,     "flow_mw"),
    "forecasted_transfer_capacities": (_ntc_params,           "capacity_mw"),
}


def _download_period(params_base: dict, config: ReportConfig, ctx: str) -> pd.DataFrame:
    """Fetch one query over the configured window (chunked to <=1yr). Errors are
    logged per chunk and skipped (a zone may lack data for a period)."""
    start, end = _resolve_window(config)
    chunks = _period_chunks(start, end)
    frames = []
    for i, (period_start, period_end) in enumerate(chunks, 1):
        LOG.debug("%s  %s-%s  (chunk %d/%d)", ctx, period_start[:8], period_end[:8], i, len(chunks))
        params = {**params_base, "periodStart": period_start, "periodEnd": period_end}
        try:
            df = parse_xml_bytes(_request_with_retry(params, config.api_token))
            frames.append(df)
            if not df.empty:
                LOG.debug("  -> %s rows", f"{len(df):,}")
        except Exception as e:
            LOG.warning("ENTSO-E %s %s-%s: %s", ctx, period_start, period_end, e)
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="last")]


def _tag_zone(df: pd.DataFrame, label: str) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.reset_index()          # timestamp_utc index -> column
    df.insert(1, "region", label)
    return df


def _tag_cross_border(df: pd.DataFrame, from_label: str, to_label: str, value_col: str) -> pd.DataFrame:
    """Reshape a single-border parse into tidy [timestamp, from, to, value] rows."""
    if df.empty:
        return df
    df = df.reset_index()          # timestamp_utc index -> column
    data_cols = [c for c in df.columns if c != "timestamp_utc"]
    if len(data_cols) > 1:
        LOG.warning("%s->%s: %d value columns, using %r", from_label, to_label,
                    len(data_cols), data_cols[0])
    df = df[["timestamp_utc", data_cols[0]]].rename(columns={data_cols[0]: value_col})
    df.insert(1, "from_region", from_label)
    df.insert(2, "to_region", to_label)
    return df


def download_zone_report(name: str, config: ReportConfig) -> pd.DataFrame:
    """Download one per-zone report for every zone; tidy long DataFrame with a `region` column."""
    build = ZONE_REPORTS[name]
    parts = [
        _tag_zone(_download_period(build(LABEL_TO_EIC[label]), config, f"{name} {label}"), label)
        for label in config.zones
    ]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def download_border_report(name: str, config: ReportConfig) -> pd.DataFrame:
    """Download one cross-border report for every configured border direction.

    Returns tidy long rows: [timestamp_utc, from_region, to_region, <value_col>].
    """
    build, value_col = BORDER_REPORTS[name]
    parts = []
    for from_lbl, to_lbl in _resolve_borders(config):
        df = _download_period(
            build(LABEL_TO_EIC[from_lbl], LABEL_TO_EIC[to_lbl]),
            config, f"{name} {from_lbl}->{to_lbl}",
        )
        parts.append(_tag_cross_border(df, from_lbl, to_lbl, value_col))
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def download_all_reports(config: ReportConfig) -> dict[str, pd.DataFrame]:
    """Download every database report. Returns {report_name: DataFrame}."""
    frames: dict[str, pd.DataFrame] = {}
    for name in ZONE_REPORTS:
        LOG.debug("=== %s ===", name)
        frames[name] = download_zone_report(name, config)
    for name in BORDER_REPORTS:
        LOG.debug("=== %s ===", name)
        frames[name] = download_border_report(name, config)
    return frames
