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
DATASET = "reanalysis-era5-single-levels"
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

def build_request(year: int, zone: ZonePoint) -> dict:
    """
    Build a CDS API request dict for one year and one zone point.
    """
    delta = 0.01 # ~1km buffer around the point to ensure we get data for that grid cell
    return {
        "product_type": "reanalysis",
        "variable": VARIABLES,
        "year": str(year),
        "month": ALL_MONTHS,
        "day": ALL_DAYS,
        "time": ALL_HOURS,
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": [
            zone.lat + delta,  # North
            zone.lon - delta,  # West
            zone.lat - delta,  # South
            zone.lon + delta,  # East
        ],
    }

#!WIP: starting with the download_era5_year()















#endregion