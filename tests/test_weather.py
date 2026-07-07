"""Offline tests for the weather column mapping and the sampling-point config."""

import pandas as pd

from epf.data.weather import (
    OPEN_METEO_COL_MAP,
    WEATHER_COLUMNS,
    format_weather_df,
    load_weather_points,
)

EXPECTED_REGIONS = {"DK1", "DK2", "DE_LU", "NO2", "NL", "GB", "SE3", "SE4"}


def _raw(rows):
    base = {"region": "DK1", "point": "p1", "latitude": 56.0, "longitude": 8.0}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_format_maps_columns_and_fills_missing_with_nan():
    raw = _raw([
        {"timestamp_utc": "2024-01-01T00:00", "wind_speed_10m": 5.0,
         "shortwave_radiation": 0.0, "precipitation": 0.2},
        {"timestamp_utc": "2024-01-01T01:00", "wind_speed_10m": 6.0,
         "shortwave_radiation": 12.5, "precipitation": 0.0},
    ])
    out = format_weather_df(raw)
    assert list(out.columns) == WEATHER_COLUMNS
    assert out["ssrd_wm2"].tolist() == [0.0, 12.5]          # renamed
    assert out["precipitation_mm"].tolist() == [0.2, 0.0]   # renamed
    assert out["wind_speed_10m"].tolist() == [5.0, 6.0]     # passthrough
    assert out["temperature_2m"].isna().all()               # unrequested -> NaN


def test_format_dedups_on_timestamp_region_point_keep_last():
    raw = _raw([
        {"timestamp_utc": "2024-01-01T00:00", "temperature_2m": 1.0},
        {"timestamp_utc": "2024-01-01T00:00", "temperature_2m": 2.0},
    ])
    out = format_weather_df(raw)
    assert len(out) == 1
    assert out["temperature_2m"].iloc[0] == 2.0


def test_config_points_are_valid():
    points = load_weather_points()  # real configs/weather_config.yaml, offline read
    assert {p.region for p in points} == EXPECTED_REGIONS
    for p in points:
        assert p.variables, f"{p.region}/{p.name} has no variables"
        unknown = set(p.variables) - set(OPEN_METEO_COL_MAP)
        assert not unknown, f"{p.region}/{p.name} uses unmapped variables {unknown}"
        assert -90 <= p.lat <= 90 and -180 <= p.lon <= 180
