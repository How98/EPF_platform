"""Energi Data Service (Energinet) balancing-market downloader (no API key).

Source of the Danish imbalance prices, mFRR energy activation and the reserve
capacity markets — ENTSO-E carries no DK imbalance prices (A85 is empty for DK1).
One dataset -> one DB table keyed (timestamp_utc, region), EUR columns only (the
DKK columns are the same numbers at the peg). Timestamps are the interval start
in UTC; `end_date` is exclusive, like every other downloader here.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import NamedTuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry

LOG = logging.getLogger(__name__)

__all__ = [
    "EDS_DATASETS",
    "EDS_REGIONS",
    "REQUEST_INTERVAL_SEC",
    "parse_records",
    "download_dataset",
    "download_energinet",
]

EDS_URL = "https://api.energidataservice.dk/dataset/{name}"
EDS_REGIONS = ("DK1", "DK2")
# Documented as 1 req/s, but ~8 calls within a minute already earned a 120-300 s
# HTTP 429 ban (measured 2026-09-15), so calls are paced and a 429 sleeps it out.
REQUEST_INTERVAL_SEC = 15


class EdsDataset(NamedTuple):
    table: str
    time_col: str
    columns: dict[str, str]      # API column -> DB column
    region: str | None = None    # fixed region for single-area datasets (no PriceArea)
    chunk_months: int = 6        # months per request (~35k quarter-hour rows, two areas)


# The Nordic capacity-market datasets share one hourly layout (prices per MW).
_CAPACITY = {
    "UpDemandMW": "up_demand_mw", "UpProcuredMW": "up_procured_mw",
    "UpPriceEUR": "up_price_eur_mw",
    "DownDemandMW": "down_demand_mw", "DownProcuredMW": "down_procured_mw",
    "DownPriceEUR": "down_price_eur_mw",
}

EDS_DATASETS = {
    # 15 min, from 2025-03-04. Pricing rule changed 2025-03-19; dominating
    # direction follows satisfied demand from 2026-03-04.
    "ImbalancePrice": EdsDataset("imbalance_prices", "TimeUTC", {
        "ImbalancePriceEUR": "imbalance_price_eur_mwh",
        "SpotPriceEUR": "spot_price_eur_mwh",
        "SatisfiedDemand": "satisfied_demand_mw",
        "DominatingDirection": "dominating_direction",
        "aFRRUpMW": "afrr_up_mwh",            # energy per quarter despite the API name
        "aFRRVWAUpEUR": "afrr_up_vwa_eur_mwh",
        "aFRRDownMW": "afrr_down_mwh",
        "aFRRVWADownEUR": "afrr_down_vwa_eur_mwh",
        "mFRRMarginalPriceUpEUR": "mfrr_marginal_up_eur_mwh",
        "mFRRMarginalPriceDownEUR": "mfrr_marginal_down_eur_mwh",
    }),
    # 15 min, from 2025-03-04. SA = scheduled (Nordic platform), DA = direct (local) activation.
    "MfrrEnergyActivationMarket": EdsDataset("mfrr_energy_activation", "TimeUTC", {
        "mFRRSAUpReqMW": "sa_up_request_mw", "mFRRSAUpEUR": "sa_up_eur_mwh",
        "mFRRSADownReqMW": "sa_down_request_mw", "mFRRSADownEUR": "sa_down_eur_mwh",
        "mFRRDAUpMW": "da_up_mw", "mFRRDAUpEUR": "da_up_eur_mwh",
        "mFRRDADownMW": "da_down_mw", "mFRRDADownEUR": "da_down_eur_mwh",
        "TotalmFRRUpMW": "total_up_mw", "TotalmFRRDownMW": "total_down_mw",
        "mFRROfferedUpMW": "offered_up_mw", "mFRROfferedDownMW": "offered_down_mw",
        "mFRRLocalUpMW": "local_up_mw", "mFRRLocalDownMW": "local_down_mw",
        "mFRRSpecialUpMW": "special_up_mw", "mFRRSpecialDownMW": "special_down_mw",
    }),
    # hourly capacity markets
    "mFRRCapacityMarket": EdsDataset("mfrr_capacity", "TimeUTC", _CAPACITY),       # from 2023-06
    "MfrrCapacityMarketExtra": EdsDataset("mfrr_capacity_extra", "TimeUTC", _CAPACITY),  # from 2025-06; zeros when no extra auction
    "AfrrReservesNordic": EdsDataset("afrr_capacity", "TimeUTC", _CAPACITY),       # from 2022-12
    "FcrDK1": EdsDataset("fcr_capacity", "HourUTC", {                              # from 2021-01
        "FCRdomestic_MW": "domestic_mw", "FCRabroad_MW": "abroad_mw",
        "FCRdk_EUR": "dk_price_eur_mw", "FCRcross_EUR": "cross_price_eur_mw",
    }, region="DK1"),
    # 1 min, from 2018-10 (E2, 2026-10-05): real-time system state ~1-2 min behind
    # real time. No PriceArea: DK1 aFRR and DK1 borders; production/wind/solar are
    # all-Denmark. 1-month chunks: ~44k rows per call.
    "PowerSystemRightNow": EdsDataset("power_system_rt", "Minutes1UTC", {
        "aFRR_ActivatedDK1": "afrr_activated_mw",
        "Exchange_DK1_DE": "exchange_de_mw", "Exchange_DK1_NL": "exchange_nl_mw",
        "Exchange_DK1_GB": "exchange_gb_mw", "Exchange_DK1_NO": "exchange_no_mw",
        "Exchange_DK1_SE": "exchange_se_mw", "Exchange_DK1_DK2": "exchange_dk2_mw",
        "OnshoreWindPower": "dk_wind_onshore_mw", "OffshoreWindPower": "dk_wind_offshore_mw",
        "SolarPower": "dk_solar_mw",
        "ProductionGe100MW": "dk_prod_ge100_mw", "ProductionLt100MW": "dk_prod_lt100_mw",
    }, region="DK1", chunk_months=1),
}

_session = requests.Session()
# 5xx is retried by urllib3; 429 is not — its ban outlasts any backoff (see _get).
_session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=3, backoff_factor=2, status_forcelist=(500, 502, 503, 504))))
_last_call = [0.0]


def _get(name: str, params: dict) -> list[dict]:
    """Paced GET of one dataset query; a 429 sleeps out the ban it announces."""
    for _ in range(3):
        time.sleep(max(0.0, _last_call[0] + REQUEST_INTERVAL_SEC - time.monotonic()))
        _last_call[0] = time.monotonic()
        resp = _session.get(EDS_URL.format(name=name), params=params, timeout=300)
        if resp.status_code != 429:
            resp.raise_for_status()
            return resp.json()["records"]
        m = re.search(r"(\d+) seconds", resp.text)
        wait = int(m.group(1)) + 5 if m else 300
        LOG.warning("Energinet %s rate limited, waiting %d s", name, wait)
        time.sleep(wait)
    raise RuntimeError("still rate limited after 3 attempts")


def parse_records(name: str, records: list[dict]) -> pd.DataFrame:
    """EDS JSON records -> tidy [timestamp_utc, region, <DB columns>].
    The API's UTC time column is naive; DKK and TimeDK columns are dropped."""
    ds = EDS_DATASETS[name]
    raw = pd.DataFrame(records, columns=[ds.time_col, "PriceArea", *ds.columns])
    df = raw[list(ds.columns)].astype("float64").rename(columns=ds.columns)
    df.insert(0, "region", ds.region or raw["PriceArea"])
    df.insert(0, "timestamp_utc", pd.to_datetime(raw[ds.time_col], utc=True))
    return df


def download_dataset(name: str, start_date: str, end_date: str,
                     regions: tuple[str, ...] = EDS_REGIONS) -> pd.DataFrame:
    """One dataset over [start_date, end_date) for the given price areas, in
    `chunk_months` requests. Errors are logged per chunk and skipped."""
    ds = EDS_DATASETS[name]
    empty = pd.DataFrame(columns=["timestamp_utc", "region", *ds.columns.values()])
    if ds.region is not None and ds.region not in regions:
        return empty

    frames = []
    cur, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    while cur < end:
        nxt = min(cur + pd.DateOffset(months=ds.chunk_months), end)
        # start/end default to Danish local time; timezone=UTC keeps the project's UTC windows
        params = {"start": f"{cur:%Y-%m-%dT%H:%M}", "end": f"{nxt:%Y-%m-%dT%H:%M}",
                  "timezone": "UTC", "limit": 0}
        if ds.region is None:
            params["filter"] = json.dumps({"PriceArea": list(regions)})
        LOG.debug("%s  %s..%s", name, f"{cur:%Y-%m-%d}", f"{nxt:%Y-%m-%d}")
        try:
            df = parse_records(name, _get(name, params))
            LOG.debug("  -> %s rows", f"{len(df):,}")
            frames.append(df)
        except (requests.RequestException, RuntimeError, KeyError, ValueError) as e:
            LOG.warning("Energinet %s %s..%s: %s", name, f"{cur:%Y-%m-%d}", f"{nxt:%Y-%m-%d}", e)
        cur = nxt
    return pd.concat(frames, ignore_index=True) if frames else empty


def download_energinet(start_date: str, end_date: str,
                       datasets: list[str] | None = None,
                       regions: tuple[str, ...] = EDS_REGIONS) -> dict[str, pd.DataFrame]:
    """Download all (or the given) EDS_DATASETS -> {dataset name: tidy DataFrame}.
    `end_date` is exclusive."""
    frames = {}
    for name in datasets or list(EDS_DATASETS):
        LOG.debug("Downloading Energinet %s -> %s", name, EDS_DATASETS[name].table)
        frames[name] = download_dataset(name, start_date, end_date, regions)
    return frames
