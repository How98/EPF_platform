from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from dotenv import load_dotenv
from lxml import etree  # type: ignore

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


# region: labels & zones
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
}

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
# endregion


# region: ENTSO-E HTTP client
ENTSOE_API_URL = "https://web-api.tp.entsoe.eu/api"
REQUEST_TIMEOUT_SEC = 60
MAX_RETRIES = 3
RETRY_BACKOFF_SEC = 5


def load_api_token(env_path: Path | None = None) -> str:
    if env_path is not None:
        load_dotenv(env_path)
    else:
        load_dotenv()  # walks up from CWD looking for .env

    token = os.environ.get("ENTSOE_API_TOKEN", "").strip()
    if not token or token == "your-token-here":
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
    """GET the ENTSO-E API with exponential backoff on 5xx/429/timeouts. 4xx raises."""
    params_with_token = {**params, "securityToken": api_token}
    backoff = RETRY_BACKOFF_SEC
    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(
                ENTSOE_API_URL,
                params=params_with_token,
                timeout=REQUEST_TIMEOUT_SEC,
            )

            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                raise requests.HTTPError(
                    f"ENTSO-E API returned {resp.status_code}: {resp.text[:500]}"
                )

            if resp.status_code >= 500 or resp.status_code == 429:
                last_error = requests.HTTPError(f"ENTSO-E API returned {resp.status_code}")
                if attempt < MAX_RETRIES:
                    print(f"    Attempt {attempt}/{MAX_RETRIES}: "
                          f"HTTP {resp.status_code}, retrying in {backoff}s...")
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                raise last_error

            return resp.content

        except (requests.Timeout, requests.ConnectionError) as e:
            last_error = e
            if attempt < MAX_RETRIES:
                print(f"    Attempt {attempt}/{MAX_RETRIES}: {type(e).__name__}, "
                      f"retrying in {backoff}s...")
                time.sleep(backoff)
                backoff *= 2
                continue
            raise

    if last_error is not None:
        raise last_error
    raise RuntimeError("Download failed without a recorded error.")
# endregion


# region: XML -> DataFrame parser (bytes path only)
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


def _resolve_timestamps(start_str: str, resolution: str, n_points: int) -> pd.DatetimeIndex:
    start = pd.Timestamp(start_str)
    freq_map = {
        "PT15M": "15min", "PT30M": "30min", "PT60M": "h",
        "P1D": "D", "P7D": "7D", "P1M": "MS", "P1Y": "YS",
    }
    freq = freq_map.get(resolution)
    if freq is None:
        raise ValueError(f"Unsupported resolution: {resolution}")
    return pd.date_range(start=start, periods=n_points, freq=freq)


@dataclass
class TimeSeriesMetadata:
    doc_type: str
    process_type: Optional[str]
    psr_type: Optional[str]
    in_domain: Optional[str]
    out_domain: Optional[str]
    business_type: Optional[str]


def _extract_ts_metadata(ts: etree._Element, ns: str, doc_type: str) -> TimeSeriesMetadata:
    process_type = _find_text(ts, ns, "process.processType")
    business_type = _find_text(ts, ns, "businessType")

    psr_el = ts.find(_tag(ns, "MktPSRType"))
    psr_type = _find_text(psr_el, ns, "psrType") if psr_el is not None else None

    in_domain = (_find_text(ts, ns, "inBiddingZone_Domain.mRID")
                 or _find_text(ts, ns, "in_Domain.mRID"))
    out_domain = (_find_text(ts, ns, "outBiddingZone_Domain.mRID")
                  or _find_text(ts, ns, "out_Domain.mRID"))

    return TimeSeriesMetadata(
        doc_type=doc_type, process_type=process_type, psr_type=psr_type,
        in_domain=in_domain, out_domain=out_domain, business_type=business_type,
    )


def _build_column_name(meta: TimeSeriesMetadata, value_field: str) -> str:
    parts = [DOC_TYPE_LABELS.get(meta.doc_type, meta.doc_type)]

    if meta.psr_type:
        parts.append(PSR_TYPE_LABELS.get(meta.psr_type, meta.psr_type))

    if meta.in_domain and meta.out_domain and meta.in_domain != meta.out_domain:
        in_label = ZONE_LABELS.get(meta.in_domain, meta.in_domain)
        out_label = ZONE_LABELS.get(meta.out_domain, meta.out_domain)
        parts.append(f"{out_label}_to_{in_label}")

    process_labels = {"A01": "da_forecast", "A16": "actual", "A18": "intraday"}
    if meta.process_type and meta.process_type in process_labels:
        parts.append(process_labels[meta.process_type])

    if value_field != "quantity":
        parts.append(value_field)

    return "_".join(parts)


def parse_xml_bytes(content: bytes) -> pd.DataFrame:
    """Parse raw ENTSOE XML bytes (an API response) into a timestamp-indexed DataFrame."""
    root = etree.fromstring(content)
    ns = _detect_namespace(root)
    doc_type = root.findtext(_tag(ns, "type"), default="")

    all_series: dict[str, pd.Series] = {}

    for ts in root.iter(_tag(ns, "TimeSeries")):
        meta = _extract_ts_metadata(ts, ns, doc_type)

        for period in ts.iter(_tag(ns, "Period")):
            ti = period.find(_tag(ns, "timeInterval"))
            if ti is None:
                continue
            start_str = ti.findtext(_tag(ns, "start"), default="")
            resolution = period.findtext(_tag(ns, "resolution"), default="")

            points = list(period.iter(_tag(ns, "Point")))
            if not points:
                continue

            timestamps = _resolve_timestamps(start_str, resolution, len(points))

            # Different doc types name the value field differently:
            # GL/Transmission docs use "quantity"; A44 prices use "price.amount".
            for value_field in ("quantity", "price.amount"):
                values = []
                for pt in points:
                    val = _find_text(pt, ns, value_field)
                    if val is not None:
                        values.append(float(val))

                if not values:
                    continue
                if len(values) != len(timestamps):
                    min_len = min(len(values), len(timestamps))
                    values = values[:min_len]
                    ts_index = timestamps[:min_len]
                else:
                    ts_index = timestamps

                col_name = _build_column_name(meta, value_field)
                series = pd.Series(values, index=ts_index, name=col_name)

                if col_name in all_series:
                    all_series[col_name] = pd.concat([all_series[col_name], series])
                else:
                    all_series[col_name] = series

    if not all_series:
        print("  WARNING: No time series found in API response")
        return pd.DataFrame()

    # Deduplicate each series before joining — A75 can have overlapping timestamps
    # from multiple TimeSeries with the same PSR type.
    for col_name in all_series:
        s = all_series[col_name]
        if s.index.has_duplicates:
            all_series[col_name] = s.groupby(s.index).last()

    df = pd.DataFrame(all_series)
    df.index.name = "timestamp_utc"
    df = df.sort_index()
    return df[~df.index.duplicated(keep="last")]
# endregion


@dataclass(frozen=True)
class ReportConfig:
    api_token: str
    start_year: int = 2019
    end_year: int = 2025
    # Zone labels to fetch per-zone reports for. Defaults to every known zone.
    zones: tuple[str, ...] = tuple(ZONE_LABELS.values())
    # (from_label, to_label) pairs for cross-border reports. None = the real
    # interconnectors (REAL_BORDERS) that fall within `zones`.
    borders: tuple[tuple[str, str], ...] | None = None
    # Explicit UTC window; when both are set they override start_year/end_year.
    # Accepts "YYYY-MM-DD" or "YYYYMMDDhhmm"; period_end is exclusive. This is what
    # enables arbitrary intervals (a year, a month, a day) for production loads.
    period_start: str | None = None
    period_end: str | None = None


def _resolve_borders(config: ReportConfig) -> list[tuple[str, str]]:
    if config.borders is not None:
        return list(config.borders)
    zones = set(config.zones)
    return [(a, b) for a, b in REAL_BORDERS if a in zones and b in zones]


# region: per-report ENTSO-E query parameters (documentType + processType + domains)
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
}

BORDER_REPORTS = {  # name -> (params builder, value column name)
    "physical_flows":                 (_physical_flow_params, "flow_mw"),
    "scheduled_transmissions":        (_scheduled_params,     "flow_mw"),
    "forecasted_transfer_capacities": (_ntc_params,           "capacity_mw"),
}
# endregion


# region: fetch + tag helpers
def _download_period(params_base: dict, config: ReportConfig, ctx: str) -> pd.DataFrame:
    """Fetch one query over the configured window (chunked to <=1yr) and return the DataFrame.

    Errors are logged per chunk and skipped (a zone may lack data for a given period,
    e.g. reservoirs outside hydro zones).
    """
    start, end = _resolve_window(config)
    chunks = _period_chunks(start, end)
    frames = []
    for i, (period_start, period_end) in enumerate(chunks, 1):
        print(f"    {ctx}  {period_start[:8]}-{period_end[:8]}  (chunk {i}/{len(chunks)})")
        params = {**params_base, "periodStart": period_start, "periodEnd": period_end}
        try:
            df = parse_xml_bytes(_request_with_retry(params, config.api_token))
            frames.append(df)
            if not df.empty:
                print(f"      -> {len(df):,} rows")
        except Exception as e:
            print(f"  [error] {ctx} {period_start}-{period_end}: {e}")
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
        print(f"  [warn] {from_label}->{to_label}: {len(data_cols)} value columns, "
              f"using {data_cols[0]!r}")
    df = df[["timestamp_utc", data_cols[0]]].rename(columns={data_cols[0]: value_col})
    df.insert(1, "from_region", from_label)
    df.insert(2, "to_region", to_label)
    return df
# endregion


# region: public downloaders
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
        print(f"\n=== {name} ===")
        frames[name] = download_zone_report(name, config)
    for name in BORDER_REPORTS:
        print(f"\n=== {name} ===")
        frames[name] = download_border_report(name, config)
    return frames
# endregion

