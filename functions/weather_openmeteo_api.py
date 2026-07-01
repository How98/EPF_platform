"""
Download historical weather (Open-Meteo) for every bidding zone as one DataFrame.

Self-contained, Open-Meteo only — replaces the OpenMeteo half of
weather_api_functions.py (the ERA5/CDS/xarray path is dropped). No CSV files and no
merging: download_all_weather() returns a single tidy DataFrame already in the
weather_actuals schema, ready for the DB loader.

    from functions.weather_openmeteo_api import download_all_weather
    df = download_all_weather("2019-01-01", "2025-12-31")
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd
import requests

__all__ = [
    "ZonePoint",
    "ZONE_POINTS",
    "SOURCE",
    "WEATHER_COLUMNS",
    "download_zone",
    "format_open_meteo_df",
    "download_all_weather",
]


# region: config
OPEN_METEO_BASE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

OPEN_METEO_HOURLY_VARIABLES = [
    "temperature_2m",
    "wind_speed_10m",
    "wind_speed_120m",
    "surface_pressure",
    "precipitation",
    "shortwave_radiation",
]

# Open-Meteo variable name -> weather_actuals schema column.
OPEN_METEO_COL_MAP = {
    "temperature_2m":      "temperature_2m",
    "wind_speed_10m":      "wind_speed_10m",
    "wind_speed_120m":     "wind_speed_100m",     # approximate 100m with the 120m variable
    "surface_pressure":    "surface_pressure",
    "precipitation":       "precipitation_mm",
    "shortwave_radiation": "ssrd_wm2",
}

SOURCE = "OpenMeteo"

# Final column order — matches the weather_actuals table.
WEATHER_COLUMNS = [
    "timestamp_utc", "region", "source", "latitude", "longitude",
    "wind_speed_100m", "wind_speed_10m", "ssrd_wm2",
    "temperature_2m", "surface_pressure", "precipitation_mm",
]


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
# endregion


# region: download + format
def download_zone(zone: ZonePoint, start_date: str, end_date: str, max_retries: int = 3) -> pd.DataFrame:
    """Download raw hourly Open-Meteo data for one zone. No API key needed."""
    params = {
        "latitude": zone.lat,
        "longitude": zone.lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(OPEN_METEO_HOURLY_VARIABLES),
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }

    data = None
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
            print(f"  [RETRY] {zone.region} attempt {attempt}/{max_retries}, waiting {wait}s: {e}")
            time.sleep(wait)

    if not data or "hourly" not in data:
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
    return df


def format_open_meteo_df(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw Open-Meteo columns to the weather_actuals schema (no unit conversion needed)."""
    out = pd.DataFrame()
    out["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    out["region"] = df["region"]
    out["source"] = SOURCE
    out["latitude"] = df["latitude"]
    out["longitude"] = df["longitude"]

    for src_col, dst_col in OPEN_METEO_COL_MAP.items():
        out[dst_col] = df[src_col].astype(float) if src_col in df.columns else None

    out = out.drop_duplicates(subset=["timestamp_utc", "region"], keep="last")
    out = out.sort_values(["region", "timestamp_utc"]).reset_index(drop=True)
    return out[WEATHER_COLUMNS]


def download_all_weather(start_date: str, end_date: str,
                         zones: list[ZonePoint] | None = None,
                         delay: float = 1.0) -> pd.DataFrame:
    """Download every zone and return one formatted DataFrame in the weather_actuals schema."""
    zones = zones if zones is not None else ZONE_POINTS
    frames = []
    for zone in zones:
        print(f"  Downloading {zone.region} ...")
        df = download_zone(zone, start_date, end_date)
        if not df.empty:
            frames.append(df)
        if delay > 0:
            time.sleep(delay)

    if not frames:
        return pd.DataFrame(columns=WEATHER_COLUMNS)
    return format_open_meteo_df(pd.concat(frames, ignore_index=True))
# endregion
