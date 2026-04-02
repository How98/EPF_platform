import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import cdsapi
import xarray as xr

#region era5 variables
DATASET = "reanalysis-era5-single-levels-timeseries"
VARIABLES = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "surface_solar_radiation_downwards",  # accumulated J/m² 
    "2m_temperature",
    "total_cloud_cover",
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
    ZonePoint("DK1",   56.20,   8.10, "Jutland onshore wind belt"),
    ZonePoint("DK2",   55.40,  12.30, "Zealand"),
    ZonePoint("DE_LU", 54.00,   8.50, "North Sea coast / offshore wind"),
    ZonePoint("NO2",   59.00,   5.70, "Stavanger / hydro region"),
    ZonePoint("NL",    52.50,   4.80, "North Sea coast"),
    ZonePoint("SE3",   59.30,  18.10, "Stockholm region"),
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


#TODO: add function to combine multiple years by zone and save 


#endregion



























#endregion