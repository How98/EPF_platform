"""Open-Meteo weather downloader: one tidy DataFrame in the shared weather schema.

Sampling points come from configs/weather_config.yaml. `source` selects the endpoint:
"forecast" (archived model runs → weather_forecast) or "actuals" (ERA5 → weather_actuals).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests
import yaml
from requests.adapters import HTTPAdapter, Retry

from epf import PROJECT_ROOT

__all__ = [
    "WeatherPoint",
    "WEATHER_COLUMNS",
    "SOURCE_URLS",
    "DEFAULT_CONFIG_PATH",
    "load_weather_points",
    "download_point",
    "download_region",
    "download_all_weather",
    "format_weather_df",
]


# region: config
# forecast → archived model runs (history from ~late 2022); actuals → ERA5 reanalysis.
SOURCE_URLS = {
    "forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast",
    "actuals": "https://archive-api.open-meteo.com/v1/archive",
}

# ERA5 has no 120m wind: request its native 100m, stored in the same wind_speed_120m column.
SOURCE_VAR_ALIASES = {
    "actuals": {"wind_speed_120m": "wind_speed_100m"},
}

# Open-Meteo variable name -> weather schema column (shared by both tables).
OPEN_METEO_COL_MAP = {
    "temperature_2m":      "temperature_2m",
    "wind_speed_10m":      "wind_speed_10m",
    "wind_speed_120m":     "wind_speed_120m",
    "surface_pressure":    "surface_pressure",
    "precipitation":       "precipitation_mm",
    "shortwave_radiation": "ssrd_wm2",
}

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "weather_config.yaml"

# Final column order: metadata + every schema variable.
WEATHER_COLUMNS = [
    "timestamp_utc", "region", "point", "latitude", "longitude",
    "wind_speed_120m", "wind_speed_10m", "ssrd_wm2",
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
_session = requests.Session()
_session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))))


def download_point(point: WeatherPoint, start_date: str, end_date: str,
                   source: str = "forecast") -> pd.DataFrame:
    """Download raw hourly Open-Meteo data for one point (only its own variables).

    SOURCE_VAR_ALIASES are applied transparently: an aliased variable is requested
    under the source's API name but stored under the point's configured name.
    """
    if not point.variables:
        print(f"  [skip] {point.region}/{point.name}: no variables configured")
        return pd.DataFrame()

    aliases = SOURCE_VAR_ALIASES.get(source, {})
    req = {var: aliases.get(var, var) for var in point.variables}  # config name -> API name

    params = {
        "latitude": point.lat,
        "longitude": point.lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(req.values()),
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }

    try:
        response = _session.get(SOURCE_URLS[source], params=params, timeout=180)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        print(f"  [ERROR] {point.region}/{point.name}: {e}")
        return pd.DataFrame()

    if not data or "hourly" not in data:
        print(f"  [ERROR] {point.region}/{point.name}: no 'hourly' key in response")
        return pd.DataFrame()

    hourly = data["hourly"]
    df = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(hourly["time"], utc=True),
        # store under the configured var name even when an aliased var was fetched
        **{var: hourly[api_var] for var, api_var in req.items() if api_var in hourly},
    })
    df.insert(0, "region", point.region)
    df.insert(1, "point", point.name)
    df["latitude"] = data.get("latitude", point.lat)
    df["longitude"] = data.get("longitude", point.lon)
    return df


def format_weather_df(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw Open-Meteo columns to the weather schema; unrequested variables stay NaN."""
    out = pd.DataFrame()
    out["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    out["region"] = df["region"]
    out["point"] = df["point"]
    out["latitude"] = df["latitude"]
    out["longitude"] = df["longitude"]

    for src_col, dst_col in OPEN_METEO_COL_MAP.items():
        out[dst_col] = df[src_col].astype(float) if src_col in df.columns else None

    out = out.drop_duplicates(subset=["timestamp_utc", "region", "point"], keep="last")
    out = out.sort_values(["region", "point", "timestamp_utc"]).reset_index(drop=True)
    return out[WEATHER_COLUMNS]


def _download_points(points: list[WeatherPoint], start_date: str, end_date: str,
                     delay: float, source: str = "forecast") -> pd.DataFrame:
    frames = []
    for point in points:
        print(f"  Downloading {point.region}/{point.name} ...")
        df = download_point(point, start_date, end_date, source=source)
        if not df.empty:
            frames.append(df)
        if delay > 0:
            time.sleep(delay)

    if not frames:
        return pd.DataFrame(columns=WEATHER_COLUMNS)
    return format_weather_df(pd.concat(frames, ignore_index=True))


def download_region(region: str, start_date: str, end_date: str,
                    config_path: Path | str = DEFAULT_CONFIG_PATH,
                    delay: float = 1.0, source: str = "forecast") -> pd.DataFrame:
    """Download every configured point for one region into a formatted DataFrame."""
    points = [p for p in load_weather_points(config_path) if p.region == region]
    if not points:
        raise ValueError(f"No points configured for region {region!r} in {config_path}")
    return _download_points(points, start_date, end_date, delay, source=source)


def download_all_weather(start_date: str, end_date: str,
                         config_path: Path | str = DEFAULT_CONFIG_PATH,
                         regions: list[str] | None = None,
                         delay: float = 1.0, source: str = "forecast") -> pd.DataFrame:
    """Download every configured point (optionally limited to `regions`) as one DataFrame."""
    points = load_weather_points(config_path)
    if regions is not None:
        wanted = set(regions)
        points = [p for p in points if p.region in wanted]
    return _download_points(points, start_date, end_date, delay, source=source)
# endregion
