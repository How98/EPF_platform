"""Yahoo Finance daily fuel & carbon price downloader (no API key).

Fuel prices are the one standard EPF input the ENTSO-E/Open-Meteo pipeline
lacks (gas sets the marginal price in most EU hours). Daily closes only —
models consume them lagged/forward-filled, so intraday detail adds nothing.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry

__all__ = [
    "FUEL_SERIES",
    "FUEL_COLUMNS",
    "parse_chart",
    "download_series",
    "download_fuel_prices",
]


# region: config
# series key -> Yahoo symbol + human label. ICE TTF/EUA quotes are paywalled;
# TTF=F is the real front-month future in EUR/MWh, the EUA series is a
# fully-backed ETC tracking EUA futures (EUR, proxy — level differs from the
# allowance price but co-moves; fine for a regressor, not for settlement).
FUEL_SERIES = {
    "ttf_gas": {
        "symbol": "TTF=F",
        "label": "Dutch TTF natural gas, front-month future (EUR/MWh)",
    },
    "eua_co2": {
        "symbol": "CO2.L",
        "label": "EUA carbon proxy — WisdomTree Carbon ETC (EUR)",
    },
}

FUEL_COLUMNS = ["timestamp_utc", "series", "price_eur"]

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"

_session = requests.Session()
# Yahoo rejects the default python-requests User-Agent
_session.headers["User-Agent"] = "Mozilla/5.0"
_session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))))
# endregion


# region: parse + download
def parse_chart(data: dict, series: str) -> pd.DataFrame:
    """Yahoo v8 chart JSON -> tidy [timestamp_utc, series, price_eur].
    Daily close per trading day, stamped at UTC midnight; null closes
    (holidays/no-trade bars) dropped."""
    chart = data.get("chart", {})
    if not chart.get("result"):
        err = (chart.get("error") or {}).get("description", "empty result")
        raise ValueError(f"Yahoo chart response for {series!r}: {err}")

    result = chart["result"][0]
    timestamps = result.get("timestamp", [])
    closes = result["indicators"]["quote"][0].get("close", [])

    rows = [
        # bar timestamps are session opens; their UTC date == trading date
        (pd.Timestamp(ts, unit="s", tz="UTC").normalize(), series, float(close))
        for ts, close in zip(timestamps, closes)
        if close is not None
    ]
    return pd.DataFrame(rows, columns=FUEL_COLUMNS)


def download_series(series: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Daily closes for one FUEL_SERIES key. `end_date` is EXCLUSIVE
    (matches the ENTSO-E download convention)."""
    symbol = FUEL_SERIES[series]["symbol"]
    to_unix = lambda d: int(dt.datetime.fromisoformat(d)
                            .replace(tzinfo=dt.timezone.utc).timestamp())
    params = {
        "period1": to_unix(start_date),
        "period2": to_unix(end_date),
        "interval": "1d",
        "includePrePost": "false",
    }

    try:
        response = _session.get(CHART_URL.format(symbol=symbol),
                                params=params, timeout=60)
        response.raise_for_status()
        df = parse_chart(response.json(), series)
    except (requests.exceptions.RequestException, ValueError, KeyError) as e:
        print(f"  [ERROR] fuel {series} ({symbol}): {e}")
        return pd.DataFrame(columns=FUEL_COLUMNS)

    # belt and braces: Yahoo's period boundaries are quirky around sessions
    start = pd.Timestamp(start_date, tz="UTC")
    end = pd.Timestamp(end_date, tz="UTC")
    return df[(df["timestamp_utc"] >= start) & (df["timestamp_utc"] < end)]


def download_fuel_prices(start_date: str, end_date: str,
                         series: list[str] | None = None) -> pd.DataFrame:
    """Download all (or the given) FUEL_SERIES into one tidy DataFrame.
    `end_date` is exclusive."""
    frames = []
    for key in series or list(FUEL_SERIES):
        print(f"  Downloading fuel series {key} ({FUEL_SERIES[key]['symbol']}) ...")
        df = download_series(key, start_date, end_date)
        print(f"    {len(df)} daily closes")
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=FUEL_COLUMNS)
    return (pd.concat(frames, ignore_index=True)
            .sort_values(["series", "timestamp_utc"]).reset_index(drop=True))
# endregion
