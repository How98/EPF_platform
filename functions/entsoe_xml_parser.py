"""
ENTSOE XML to CSV converter.

Parses ENTSOE Transparency Platform XML responses into pandas DataFrames,
then merges all data items per zone into one CSV file.

Usage:
    python entsoe_xml_parser.py --input-dir ./xml_data --output-dir ./csv_output

Expected input file naming: {documentType}_{zone}.xml
    e.g. A44_DK1.xml, A65_forecast_DK1.xml, A69_DK1.xml, A11_DK1_DE.xml

Supports: GL_MarketDocument, Publication_MarketDocument,
          TransmissionNetwork_MarketDocument
"""

import argparse
import re
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

import pandas as pd
from lxml import etree # type: ignore



#region constant labels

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
    "10Y1001A1001A47J": "SE4",
}

CROSS_BORDER_FLOW_DIRS = {
    "physical_transmissions",  
    "physical_transsmisions",  
    "physical_transmisions",   
    "schedule_transmision",    
} #bad spelling in the raw data folders

FOLDER_REGION_CANONICAL = {
    "DE": "DE_LU",
} #again problems with the convention in names
#endregion

#region xml parsing functions

def _detect_namespace(root: etree._Element) -> str:
    """Extract the default namespace from the root element."""
    match = re.match(r"\{(.+?)\}", root.tag)
    return match.group(1) if match else ""


def _tag(ns: str, local: str) -> str:
    """Build a namespaced tag string."""
    return f"{{{ns}}}{local}" if ns else local


def _find_text(el: etree._Element, ns: str, path: str) -> Optional[str]:
    """
    Find element text using dot-separated path.

    First tries to find a literal element with dots in the name
    (e.g. <price.amount>), then falls back to nested traversal
    (e.g. <price><amount>).
    """
    # Try literal tag name first (handles <price.amount>, etc.)
    literal = el.find(_tag(ns, path))
    if literal is not None:
        return literal.text

    # Fall back to nested traversal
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
    """Generate a DatetimeIndex from a start time and ISO 8601 resolution."""
    start = pd.Timestamp(start_str)
    freq_map = {
        "PT15M": "15min",
        "PT30M": "30min",
        "PT60M": "h",
        "P1D": "D",
        "P7D": "7D",
        "P1M": "MS",
        "P1Y": "YS",
    }
    freq = freq_map.get(resolution)
    if freq is None:
        raise ValueError(f"Unsupported resolution: {resolution}")
    return pd.date_range(start=start, periods=n_points, freq=freq)


@dataclass
class TimeSeriesMetadata:
    """Extracted metadata from a single TimeSeries element."""
    doc_type: str
    process_type: Optional[str]
    psr_type: Optional[str]
    in_domain: Optional[str]
    out_domain: Optional[str]
    business_type: Optional[str]


def _extract_ts_metadata(ts: etree._Element, ns: str, doc_type: str) -> TimeSeriesMetadata:
    """Extract metadata fields from a TimeSeries element."""
    process_type = _find_text(ts, ns, "process.processType")
    business_type = _find_text(ts, ns, "businessType")

    # PSR type can be nested under MktPSRType
    psr_el = ts.find(_tag(ns, "MktPSRType"))
    psr_type = _find_text(psr_el, ns, "psrType") if psr_el is not None else None

    # Domain extraction — varies by document type
    in_domain = (
        _find_text(ts, ns, "inBiddingZone_Domain.mRID")
        or _find_text(ts, ns, "in_Domain.mRID")
    )
    out_domain = (
        _find_text(ts, ns, "outBiddingZone_Domain.mRID")
        or _find_text(ts, ns, "out_Domain.mRID")
    )

    return TimeSeriesMetadata(
        doc_type=doc_type,
        process_type=process_type,
        psr_type=psr_type,
        in_domain=in_domain,
        out_domain=out_domain,
        business_type=business_type,
    )


def _build_column_name(meta: TimeSeriesMetadata, value_field: str) -> str:
    """Build a descriptive column name from metadata."""
    doc_label = DOC_TYPE_LABELS.get(meta.doc_type, meta.doc_type)

    parts = [doc_label]

    # For generation data, append the PSR type
    if meta.psr_type:
        psr_label = PSR_TYPE_LABELS.get(meta.psr_type, meta.psr_type)
        parts.append(psr_label)

    # For cross-border data, append direction
    if meta.in_domain and meta.out_domain and meta.in_domain != meta.out_domain:
        in_label = ZONE_LABELS.get(meta.in_domain, meta.in_domain)
        out_label = ZONE_LABELS.get(meta.out_domain, meta.out_domain)
        parts.append(f"{out_label}_to_{in_label}")

    # Distinguish forecast vs actual via process type
    process_labels = {"A01": "da_forecast", "A16": "actual", "A18": "intraday"}
    if meta.process_type and meta.process_type in process_labels:
        parts.append(process_labels[meta.process_type])

    # Append the value field name for clarity when multiple exist
    if value_field != "quantity":
        parts.append(value_field)

    return "_".join(parts)


def parse_xml_file(filepath: Path) -> pd.DataFrame:
    """
    Parse a single ENTSOE XML file into a DataFrame.
 
    Handles GL_MarketDocument, Publication_MarketDocument,
    and TransmissionNetwork_MarketDocument root types.
 
    Returns a DataFrame indexed by UTC timestamp with one column
    per TimeSeries found in the document.
    """
    root = etree.parse(str(filepath)).getroot()
    return _dataframe_from_root(root, source=filepath.name)


def parse_xml_bytes(content: bytes) -> pd.DataFrame:
    """Parse raw ENTSOE XML bytes (e.g. an API response) into a DataFrame."""
    return _dataframe_from_root(etree.fromstring(content), source="<api response>")


def _dataframe_from_root(root: "etree._Element", source: str) -> pd.DataFrame:
    ns = _detect_namespace(root)
 
    # Document-level type code
    doc_type = root.findtext(_tag(ns, "type"), default="")
    # print(f"    DEBUG: ns='{ns}', doc_type='{doc_type}', root.tag='{root.tag}'")
    # print(f"    DEBUG: looking for tag='{_tag(ns, 'TimeSeries')}'")
    # print(f"    DEBUG: direct children: {[c.tag for c in root][:5]}")
 
    all_series: dict[str, pd.Series] = {}
 
    for ts in root.iter(_tag(ns, "TimeSeries")):
        meta = _extract_ts_metadata(ts, ns, doc_type)
        # print(f"    DEBUG: Found TimeSeries, doc_type={doc_type}")
        
        for period in ts.iter(_tag(ns, "Period")):
            # Time interval
            ti = period.find(_tag(ns, "timeInterval"))
            if ti is None:
                continue
            start_str = ti.findtext(_tag(ns, "start"), default="")
            resolution = period.findtext(_tag(ns, "resolution"), default="")
 
            points = list(period.iter(_tag(ns, "Point")))
            if not points:
                continue
            
            # print(f"    DEBUG: Period start={start_str}, {len(points)} points")
 
            timestamps = _resolve_timestamps(start_str, resolution, len(points))
 
            # Extract value fields — different doc types use different names
            # Publication_MarketDocument (A44 prices): price.amount
            # GL_MarketDocument (load, gen): quantity
            # TransmissionNetwork (flows, NTC): quantity
            for value_field in ("quantity", "price.amount"):
                values = []
                for pt in points:
                    val = _find_text(pt, ns, value_field)
                    if val is not None:
                        values.append(float(val))
 
                if not values:
                    # if points:                                                   
                    #     raw = etree.tostring(points[0], encoding="unicode")      
                    #     print(f"    DEBUG: '{value_field}' not found. "           
                    #       f"First Point XML: {raw[:300]}") 
                    continue
                if len(values) != len(timestamps):
                    # Truncate to min length in case of mismatch
                    min_len = min(len(values), len(timestamps))
                    values = values[:min_len]
                    ts_index = timestamps[:min_len]
                else:
                    ts_index = timestamps
 
                col_name = _build_column_name(meta, value_field)
                series = pd.Series(values, index=ts_index, name=col_name)
 
                # Handle duplicate column names (e.g. multiple periods)
                if col_name in all_series:
                    all_series[col_name] = pd.concat([all_series[col_name], series])
                else:
                    all_series[col_name] = series
 
    if not all_series:
        print(f"  WARNING: No time series found in {source}")
        return pd.DataFrame()
 
    # Deduplicate each series before joining into a DataFrame —
    # generation_by_type (A75) can have overlapping timestamps from
    # multiple TimeSeries with the same PSR type (e.g. multiple units)
    for col_name in all_series:
        s = all_series[col_name]
        if s.index.has_duplicates:
            all_series[col_name] = s.groupby(s.index).last()
 
    df = pd.DataFrame(all_series)
    df.index.name = "timestamp_utc"
    df = df.sort_index()
 
    # Remove duplicate timestamps (keep last = most recent revision)
    df = df[~df.index.duplicated(keep="last")]
 
    return df


def _rename_flow_columns(df: pd.DataFrame, target_zone: str = "DK1") -> pd.DataFrame:
    """
    Collapse direction-encoded cross-border columns into the canonical
    flow_in / flow_out schema, regardless of the doc type prefix.
    """
    rename_map: dict[str, str] = {}
    target_in_suffix  = f"_to_{target_zone}"
    target_out_prefix_marker = f"_{target_zone}_to_"

    for col in df.columns:
        if col.endswith(target_in_suffix):
            rename_map[col] = "flow_in"
        elif target_out_prefix_marker in col:
            rename_map[col] = "flow_out"
    return df.rename(columns=rename_map) if rename_map else df

#endregion


def _extract_zone_from_filename(filename: str) -> Optional[str]:
    """
    Extract zone identifier from filename.

    Supports patterns like:
        A44_DK1.xml -> DK1
        A65_forecast_DK1.xml -> DK1
        A11_DK1_DE_LU.xml -> DK1  (first zone = "from" perspective)
    """
    stem = Path(filename).stem
    # Split on underscore, look for known zone tokens
    known_zones = {
        "DK1", "DK2", "DE_LU", "DE", "NO2", "NL", "GB", "SE3", "SE4",
    }
    parts = stem.split("_")

    # Try multi-token zones first (DE_LU)
    for i in range(len(parts) - 1):
        candidate = f"{parts[i]}_{parts[i+1]}"
        if candidate in known_zones:
            return candidate

    # Single token zones
    for part in parts:
        if part in known_zones:
            return part

    # Fallback: return everything after first underscore-separated doc code
    if len(parts) > 1:
        return "_".join(parts[1:])

    return None


def process_directory(input_dir: Path, output_dir: Path, region: Optional[str] = None) -> pd.DataFrame:
    """
    Parse all XML files in input_dir (one report type, one region)
    and concatenate them into a single CSV.
 
    Expected structure:
        data_raw/day_ahead_forecast/DK1/
            Day-ahead Total Load Forecast_201902010000-202002010000.xml
            Day-ahead Total Load Forecast_202002010000-202102010000.xml
 
    Region is derived from the folder name (input_dir.name) unless
    explicitly passed via the region argument.
 
    Returns the merged DataFrame.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
 
    if region is None:
        region = input_dir.name
    region = FOLDER_REGION_CANONICAL.get(region, region) #handle folder naming issues
 
    xml_files = sorted(input_dir.glob("*.xml"))
    if not xml_files:
        print(f"No XML files found in {input_dir}")
        return pd.DataFrame()
 
    print(f"Found {len(xml_files)} XML files in {input_dir}")
    print(f"Region: {region}\n")
 
    dfs = []
    for f in xml_files:
        print(f"  Parsing {f.name}...")
        df = parse_xml_file(f)
        if not df.empty:
            dfs.append(df)
 
    if not dfs:
        print(f"  No data extracted.\n")
        return pd.DataFrame()
 
    # Concatenate all periods (row-wise for same columns)
    merged = pd.concat(dfs, axis=0)
    merged = merged.sort_index()
 
    # Remove duplicate timestamps (keep last = most recent revision)
    merged = merged[~merged.index.duplicated(keep="last")]

    print(f'DEBUG: parent dir: {input_dir.parent.name}')
    if input_dir.parent.name in CROSS_BORDER_FLOW_DIRS:
        print("  Detected cross-border flow data, renaming columns...")
        merged = _rename_flow_columns(merged, target_zone="DK1")


    # Add region column
    merged.insert(0, "region", region)
 
    out_path = output_dir / f"{region}.csv"
    merged.to_csv(out_path)
    print(f"  -> Saved {out_path} ({len(merged)} rows, {len(merged.columns)} columns)\n")
 
    return merged


def merge_per_region_csvs(per_region_dir: Path, merged_output_path: Path) -> pd.DataFrame:
    """
    Concatenate per-region CSVs from ``per_region_dir`` into a single
    merged CSV at ``merged_output_path``.
    """
    csv_files = sorted(per_region_dir.glob("*.csv"))
    if not csv_files:
        print(f"No per-region CSVs found in {per_region_dir}")
        return pd.DataFrame()
 
    print(f"Merging {len(csv_files)} per-region CSV(s) from {per_region_dir}")
    dfs = []
    for f in csv_files:
        df = pd.read_csv(f, parse_dates=["timestamp_utc"])
        # print(f"  {f.name}: {len(df):,} rows x {len(df.columns)} cols")
        dfs.append(df)
 
    merged = pd.concat(dfs, axis=0, ignore_index=True)
 
    # Sort for determinism. Useful when comparing rebuilds.
    merged = merged.sort_values(["region", "timestamp_utc"]).reset_index(drop=True)
 
    merged_output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(merged_output_path, index=False)
    print(f"  -> Saved {merged_output_path} "
          f"({len(merged):,} rows × {len(merged.columns)} cols)\n")
    return merged


