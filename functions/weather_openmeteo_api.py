"""
Download historical weather (Open-Meteo) for every bidding zone as one DataFrame.

Self-contained, Open-Meteo only — replaces the OpenMeteo half of
weather_api_functions.py (the ERA5/CDS/xarray path is dropped). No CSV files and no
merging: download_all_weather() returns a single tidy DataFrame in the
weather_actuals schema (plus a `point` column), ready for the DB loader.

Sampling points come from configs/weather_config.yaml: each region has one or more
points, and each point requests only its own set of hourly variables.

    from functions.weather_openmeteo_api import download_all_weather, download_region
    df = download_all_weather("2019-01-01", "2025-12-31")   # all regions/points
    dk1 = download_region("DK1", "2019-01-01", "2025-12-31")
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests
import yaml

__all__ = [
    "WeatherPoint",
    "SOURCE",
    "WEATHER_COLUMNS",
    "DEFAULT_CONFIG_PATH",
    "load_weather_points",
    "download_point",
    "download_region",
    "download_all_weather",
    "format_weather_df",
]


# region: config
OPEN_METEO_BASE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

# Open-Meteo variable name -> weather_actuals schema column.
OPEN_METEO_COL_MAP = {
    "temperature_2m":      "temperature_2m",
    "wind_speed_10m":      "wind_speed_10m",
    "wind_speed_120m":     "wind_speed_100m",     # 120m approximates hub height
    "surface_pressure":    "surface_pressure",
    "precipitation":       "precipitation_mm",
    "shortwave_radiation": "ssrd_wm2",
}

SOURCE = "OpenMeteo"

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "weather_config.yaml"

# Final column order: metadata + every schema variable.
WEATHER_COLUMNS = [
    "timestamp_utc", "region", "point", "source", "latitude", "longitude",
    "wind_speed_100m", "wind_speed_10m", "ssrd_wm2",
    "temperature_2m", "surface_pressure", "precipitation_mm",
]


@dataclass(frozen=True)
class WeatherPoint:
    """One sampling coordinate and the Open-Meteo variables to fetch there."""
    region: str
    name: str
    lat: float
    lon: float
    variables: tuple[str, ...]


def load_weather_points(config_path: Path | str = DEFAULT_CONFIG_PATH) -> list[WeatherPoint]:
    """Flatten configs/weather_config.yaml into a list of WeatherPoint."""
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    points: list[WeatherPoint] = []
    for region, plist in cfg["regions"].items():
        for p in plist:
            points.append(WeatherPoint(
                region=region,
                name=p["name"],
                lat=p["lat"],
                lon=p["lon"],
                variables=tuple(p["variables"]),
            ))
    return points
# endregion


# region: download + format
def download_point(point: WeatherPoint, start_date: str, end_date: str, max_retries: int = 3) -> pd.DataFrame:
    """Download raw hourly Open-Meteo data for one point (only its variables). No API key needed."""
    if not point.variables:
        print(f"  [skip] {point.region}/{point.name}: no variables configured")
        return pd.DataFrame()

    params = {
        "latitude": point.lat,
        "longitude": point.lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(point.variables),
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
                print(f"  [ERROR] {point.region}/{point.name}: {e}")
                return pd.DataFrame()
            wait = 2 ** attempt
            print(f"  [RETRY] {point.region}/{point.name} attempt {attempt}/{max_retries}, "
                  f"waiting {wait}s: {e}")
            time.sleep(wait)

    if not data or "hourly" not in data:
        print(f"  [ERROR] {point.region}/{point.name}: no 'hourly' key in response")
        return pd.DataFrame()

    hourly = data["hourly"]
    df = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(hourly["time"], utc=True),
        **{var: hourly[var] for var in point.variables if var in hourly},
    })
    df.insert(0, "region", point.region)
    df.insert(1, "point", point.name)
    df["latitude"] = data.get("latitude", point.lat)
    df["longitude"] = data.get("longitude", point.lon)
    return df


def format_weather_df(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw Open-Meteo columns to the weather_actuals schema (no unit conversion needed).

    Variables not requested for a given point stay NaN. One row per (point, timestamp).
    """
    out = pd.DataFrame()
    out["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    out["region"] = df["region"]
    out["point"] = df["point"]
    out["source"] = SOURCE
    out["latitude"] = df["latitude"]
    out["longitude"] = df["longitude"]

    for src_col, dst_col in OPEN_METEO_COL_MAP.items():
        out[dst_col] = df[src_col].astype(float) if src_col in df.columns else None

    out = out.drop_duplicates(subset=["timestamp_utc", "region", "point"], keep="last")
    out = out.sort_values(["region", "point", "timestamp_utc"]).reset_index(drop=True)
    return out[WEATHER_COLUMNS]


def _download_points(points: list[WeatherPoint], start_date: str, end_date: str,
                     delay: float) -> pd.DataFrame:
    frames = []
    for point in points:
        print(f"  Downloading {point.region}/{point.name} ...")
        df = download_point(point, start_date, end_date)
        if not df.empty:
            frames.append(df)
        if delay > 0:
            time.sleep(delay)

    if not frames:
        return pd.DataFrame(columns=WEATHER_COLUMNS)
    return format_weather_df(pd.concat(frames, ignore_index=True))


def download_region(region: str, start_date: str, end_date: str,
                    config_path: Path | str = DEFAULT_CONFIG_PATH,
                    delay: float = 1.0) -> pd.DataFrame:
    """Download every configured point for one region into a formatted DataFrame."""
    points = [p for p in load_weather_points(config_path) if p.region == region]
    if not points:
        raise ValueError(f"No points configured for region {region!r} in {config_path}")
    return _download_points(points, start_date, end_date, delay)


def download_all_weather(start_date: str, end_date: str,
                         config_path: Path | str = DEFAULT_CONFIG_PATH,
                         regions: list[str] | None = None,
                         delay: float = 1.0) -> pd.DataFrame:
    """Download every configured point (optionally limited to `regions`) as one DataFrame."""
    points = load_weather_points(config_path)
    if regions is not None:
        wanted = set(regions)
        points = [p for p in points if p.region in wanted]
    return _download_points(points, start_date, end_date, delay)
# endregion
