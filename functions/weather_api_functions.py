import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import cdsapi
import xarray as xr
import requests
import time

#region era5 variables
DATASET = "reanalysis-era5-single-levels-timeseries"
VARIABLES = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "surface_solar_radiation_downwards",  # accumulated J/m² 
    "2m_temperature",
    "total_precipitation",               # accumulated m 
    "surface_pressure",
]
NETCDF_VAR_MAP = {
    "u10":   "wind_u_10m",
    "v10":   "wind_v_10m",
    "u100":  "wind_u_100m",
    "v100":  "wind_v_100m",
    "ssrd":  "ssrd_acc",       # raw accumulated; post-processed later
    "t2m":   "temperature_2m",
    "tcc":   "total_cloud_cover",
    "tp":    "precip_acc",     # raw accumulated; post-processed later
    "sp":    "surface_pressure",
}
DERIVED_COLUMNS = [
    "wind_speed_10m",    # sqrt(u² + v²) at 10m
    "wind_speed_100m",   # sqrt(u² + v²) at 100m
    "ssrd_wm2",          # de-accumulated SSRD in W/m²
    "precipitation_mm",  # de-accumulated precip in mm
]
ALL_HOURS = [f"{h:02d}:00" for h in range(24)]
ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]
ALL_MONTHS = [f"{m:02d}" for m in range(1, 13)]

@dataclass(frozen=True)
class ZonePoint:
    """Representative grid point for a bidding zone."""
    region: str
    lat: float
    lon: float
    description: str

ZONE_POINTS = [
    ZonePoint("DK1",   55.75,   7.75, "Horns Rev"),
    ZonePoint("DK2",   54.75,  11.75, "between Rødsand and onshore Lolland/Falster wind areas"),
    ZonePoint("DE_LU", 54.00,   7.00, "German North Sea offshore cluster"),
    ZonePoint("NO2",   59.00,   5.75, "Stavanger / Rogaland hydro region"),
    ZonePoint("NL",    52.50,   4.75, "IJmuiden / North Sea coast"),
    ZonePoint("SE3",   59.25,  18.00, "Stockholm load center"),
]
#endregion

#region ERA5 data retrieval functions

def build_request(zone: ZonePoint) -> dict:
    """
    Build a CDS API request dict for the entire period for a single point and all variables.
    """
    return {
        "variable": VARIABLES,
        "location": {
            "latitude": zone.lat,
            "longitude": zone.lon
        },
        "date": ["2019-01-01/2025-12-31"],
        "data_format": "csv",
    }
    

def download_era5_zone(zone: ZonePoint, output_path: Path, client: Optional[cdsapi.Client] = None) -> Optional[Path]:
    """
    Download ERA5 data for a single zone for the entire period (2019-2025) and save as a single csv file
    """
    if output_path.exists():
        print(f"  [skip] {output_path.name} already exists")
        return output_path

    if client is None:
        client = cdsapi.Client()

    request = build_request(zone)

    print(f"  Downloading {zone.region} ...")
    try:
        client.retrieve(DATASET, request, str(output_path))
    except Exception as e:
        print(f"  [ERROR] {zone.region}: {e}")

    print(f"  [done] Downloaded {zone.region} -> {output_path.name}")
    return output_path
    
#endregion

#region ERA5 data processing functions

def nc_to_dataframe(nc_path: Path, region: str) -> pd.DataFrame:
    """
    Read a single ERA5 NetCDF file and return a clean DataFrame.

    transformations performed:
        -variable renaming
        -de-accumulation of SSRD and precipitation
        -wind speed derivation from u/v components
        -unit conversions
        -UTC timezone assignment
    """
    ds = xr.open_dataset(nc_path)
 
    # Squeeze spatial dims (single grid point)
    for dim in ("latitude", "longitude", "lat", "lon"):
        if dim in ds.dims and ds.dims[dim] == 1:
            ds = ds.squeeze(dim)
 
    df = ds.to_dataframe().reset_index()
    time_col = "valid_time" if "valid_time" in df.columns else "time"
    df = df.rename(columns={time_col: "timestamp_utc"})
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.set_index("timestamp_utc").sort_index()
 
    # drop unnecessary spatial columns and metadata
    for col in ("latitude", "longitude", "lat", "lon", "number", "expver",
                "step", "surface"):
        if col in df.columns:
            df = df.drop(columns=col)
 
    # Rename variables
    rename_map = {key: var for key, var in NETCDF_VAR_MAP.items() if key in df.columns}
    df = df.rename(columns=rename_map)
 
    if "wind_u_10m" in df.columns and "wind_v_10m" in df.columns:
        df["wind_speed_10m"] = np.sqrt(df["wind_u_10m"]**2 + df["wind_v_10m"]**2)
        df = df.drop(columns=["wind_u_10m", "wind_v_10m"])
    if "wind_u_100m" in df.columns and "wind_v_100m" in df.columns:
        df["wind_speed_100m"] = np.sqrt(df["wind_u_100m"]**2 + df["wind_v_100m"]**2)
        df = df.drop(columns=["wind_u_100m", "wind_v_100m"])
 
    # the steps in ERA5 are hourly accumulations, no need to de-accumulate
    # Unit conversion J/m2 to W/m2 by dividing by 3600 seconds.
    if "ssrd_acc" in df.columns:
        df["ssrd_wm2"] = (df["ssrd_acc"] / 3600.0).clip(lower=0) #clip = ReLU function
        df = df.drop(columns="ssrd_acc")
 
    # Same as above, no de-accumulation needed, just unit conversion m to mm
    if "precip_acc" in df.columns:
        df["precipitation_mm"] = (df["precip_acc"] * 1000.0).clip(lower=0)
        df = df.drop(columns="precip_acc")
 
    # Temperature unit conversion kelvin to celsius
    if "temperature_2m" in df.columns:
        df["temperature_2m"] = df["temperature_2m"] - 273.15
 
    # surface pressure unit conversion Pa to hPa
    if "surface_pressure" in df.columns:
        df["surface_pressure"] = df["surface_pressure"] / 100.0
 
    df.insert(0, "region", region)
    df = df[~df.index.duplicated(keep="last")]
 
    return df

def wind_vector_calculator(u: pd.Series, v: pd.Series) -> pd.Series:
    """
    Calculate wind speed from u and v components.
    """
    return np.sqrt(u**2 + v**2)

def merge_and_rename_all_zones_csv(input_dir: Path, output_csv: Path) -> Optional[pd.DataFrame]:
    '''
    Reads all the csv files from the ERA5 time series dataset and merges them into a single csv file with addition of the region column
    '''
    all_dfs = []
    for csv_file in input_dir.glob("*.csv"):
        if "OpenMeteo" in csv_file.name:
            continue  # skip Open-Meteo files in this function
        region_name = csv_file.stem.split("_2019-2025", 1)[0]  # Extract region from filename
        print(f'  Processing {csv_file.name} for region {region_name} ...') #! debug print
        df = pd.read_csv(csv_file, parse_dates=["valid_time"], index_col="valid_time")
        df.insert(0, "region", region_name)
        # preprocessing the data
        
        # Transform wind components to wind speed
        if "u100" in df.columns and "v100" in df.columns:
            df["wind_speed_100m"] = wind_vector_calculator(df["u100"], df["v100"])
            df = df.drop(columns=["u100", "v100"])
        if "u10" in df.columns and "v10" in df.columns:
            df["wind_speed_10m"] = wind_vector_calculator(df["u10"], df["v10"])
            df = df.drop(columns=["u10", "v10"])

        # unit conversion for surface solar radiation downwards from J/m2 to W/m2
        if "ssrd" in df.columns:
            df["ssrd_wm2"] = (df["ssrd"] / 3600.0).clip(lower=0) #clip = ReLU function
            df = df.drop(columns="ssrd")

        # unit conversion for the temperature from Kelvin to Celsius
        if "t2m" in df.columns:
            df["temperature_2m"] = df["t2m"] - 273.15
            df = df.drop(columns="t2m")

        # unit conversion for the surface pressure from Pa to hPa
        if "sp" in df.columns:
            df["surface_pressure"] = df["sp"] / 100.0
            df = df.drop(columns="sp")
        
        # unit conversion for the total precipitation from m to mm
        if "tp" in df.columns:
            df["precipitation_mm"] = (df["tp"] * 1000.0).clip(lower=0)
            df = df.drop(columns="tp")

        # rename the time to timestamp_utc for consistency
        df = df.rename(columns={"valid_time": "timestamp_utc"})
        df.index.name = "timestamp_utc"

        all_dfs.append(df)

    if not all_dfs:
        print("No CSV files found in the input directory.")
        return None
    merged_df = pd.concat(all_dfs).sort_index()
    merged_df.to_csv(output_csv)
    print(f"Merged {len(all_dfs)} files into {output_csv.name}")
    return merged_df
    



#endregion

#region open meteo variables

OPEN_METEO_BASE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

OPEN_METEO_HOURLY_VARIABLES = [
    "temperature_2m",
    "wind_speed_10m",
    "wind_speed_120m",
    "surface_pressure",
    "precipitation",
    "shortwave_radiation",
]

OPEN_METEO_COL_MAP = {
    "temperature_2m":       "temperature_2m",
    "wind_speed_10m":       "wind_speed_10m",
    "wind_speed_120m":      "wind_speed_100m",     # approximate 100m with 120m variable
    "surface_pressure":     "surface_pressure",
    "precipitation":        "precipitation_mm",
    "shortwave_radiation":  "ssrd_wm2",
}

#endregion

#region open meteo data retrieval functions

def download_open_meteo_zone(zone: ZonePoint, start_date: str, end_date: str, output_path: Optional[Path] = None, max_retries: int = 3) -> pd.DataFrame:
    """
    Download historical forecast data for a single zone from Open-Meteo.
    No API key required for non-commercial use.
    """
    params = {
        "latitude": zone.lat,
        "longitude": zone.lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(OPEN_METEO_HOURLY_VARIABLES),
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
 
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(OPEN_METEO_BASE_URL, params=params, timeout=180)
            response.raise_for_status()
            data = response.json()
            break
        except requests.exceptions.RequestException as e:
            if attempt == max_retries:
                print(f"  [ERROR] {zone.region}: {e}")
                return pd.DataFrame()
            wait = 2 ** attempt
            print(f"  [RETRY] {zone.region} attempt {attempt}/{max_retries}, "
                  f"waiting {wait}s: {e}")
            time.sleep(wait)
 
    if "hourly" not in data:
        print(f"  [ERROR] {zone.region}: no 'hourly' key in response")
        return pd.DataFrame()
 
    hourly = data["hourly"]
    df = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(hourly["time"], utc=True),
        **{var: hourly[var] for var in OPEN_METEO_HOURLY_VARIABLES if var in hourly},
    })
    df.insert(0, "region", zone.region)
    df["latitude"] = data.get("latitude", zone.lat)
    df["longitude"] = data.get("longitude", zone.lon)
 
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"  [done] {zone.region} → {output_path.name} ({len(df)} rows)")
 
    return df

def download_open_meteo_all_zones(start_date: str, end_date: str, output_dir: Path, zones: Optional[list[ZonePoint]] = None, delay: float = 1.0) -> list[pd.DataFrame]:
    """
    Download historical forecast data for all zones sequentially.
    Skips zones whose output file already exists.
    """
    if zones is None:
        zones = ZONE_POINTS
 
    output_dir.mkdir(parents=True, exist_ok=True)
    dfs = []
 
    for zone in zones:
        filename = f"{zone.region}_{start_date.split('-', 1)[0]}_{end_date.split('-', 1)[0]}_OpenMeteo.csv"
        out_path = output_dir / filename
 
        if out_path.exists():
            print(f"  [skip] {filename} already exists")
            df = pd.read_csv(out_path, parse_dates=["timestamp_utc"])
            dfs.append(df)
            continue
 
        print(f"  Downloading {zone.region} ...")
        df = download_open_meteo_zone(zone, start_date, end_date, out_path)
        if not df.empty:
            dfs.append(df)
 
        if delay > 0:
            time.sleep(delay)
 
    return dfs

#endregion

#region open meteo data processing functions

def format_open_meteo_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename columns from Open-Meteo names to weather_actuals schema names.
    No unit conversion needed
    """
    out = pd.DataFrame()
    out["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    out["region"] = df["region"]
    out["latitude"] = df["latitude"]
    out["longitude"] = df["longitude"]
 
    for src_col, dst_col in OPEN_METEO_COL_MAP.items():
        if src_col in df.columns:
            out[dst_col] = df[src_col].astype(float)
        else:
            out[dst_col] = None
 
    out = out.drop_duplicates(subset=["timestamp_utc", "region"], keep="last")
    out = out.sort_values(["region", "timestamp_utc"]).reset_index(drop=True)
    return out

def merge_and_format_open_meteo(input_dir: Path, output_csv: Path) -> Optional[pd.DataFrame]:
    """
    Read all per-zone Open-Meteo CSVs, format, merge, and save.
    Mirrors merge_and_rename_all_zones_csv for ERA5.
    """
    all_dfs = []
    for csv_file in sorted(input_dir.glob("*OpenMeteo.csv")):
        df = pd.read_csv(csv_file, parse_dates=["timestamp_utc"])
        all_dfs.append(df)
 
    if not all_dfs:
        print("No CSV files found in the input directory.")
        return None
 
    merged = pd.concat(all_dfs, ignore_index=True)
    formatted = format_open_meteo_df(merged)
 
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    formatted.to_csv(output_csv, index=False)
    print(f"Merged {len(all_dfs)} files into {output_csv.name} "
          f"({len(formatted)} rows, {formatted['region'].nunique()} zones)")
 
    return formatted












#endregion