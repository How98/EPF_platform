

from __future__ import annotations
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final
import requests
from dotenv import load_dotenv
from functions.entsoe_xml_parser import ZONE_LABELS


# region: constants
ENTSOE_API_URL: Final[str] = "https://web-api.tp.entsoe.eu/api"
"""Base URL for the ENTSO-E Transparency Platform RESTful API."""

DK1_EIC: Final[str] = "10YDK-1--------W"
"""DK1 bidding zone EIC code."""

DK1_NEIGHBORS: Final[dict[str, str]] = {
    label: eic
    for eic, label in ZONE_LABELS.items()
    if label in {"DK2", "DE_LU", "NO2", "NL", "SE3"}
}

FOLDER_NAME_OVERRIDES: Final[dict[str, str]] = {
    "DE_LU": "DE",
}
#rewrite of the name to fit previous convention 

def _folder_name(label: str) -> str:
    """Return the disk folder name for a zone label."""
    return FOLDER_NAME_OVERRIDES.get(label, label)

DOC_TYPE_PHYSICAL_FLOW: Final[str] = "A11" #physical flows per ENTSO-E API Guide §4.2.14

REQUEST_TIMEOUT_SEC: Final[int] = 60

MAX_RETRIES: Final[int] = 3

RETRY_BACKOFF_SEC: Final[int] = 5

# Filename matching your existing convention as seen in
# data/data_raw/physical_transsmisions/DE/Physical Flows_201902010000-202002010000_*.xml
FILENAME_TEMPLATE: Final[str] = "Physical Flows_{period}_outbound.xml"
# endregion

# region: config dataclass
@dataclass(frozen=True)
class DownloadConfig:
    api_token: str
    raw_data_dir: Path
    start_year: int = 2019
    end_year: int = 2026
    skip_existing: bool = True
# endregion

# region: env loader
def load_api_token(env_path: Path | None = None) -> str:
    if env_path is not None:
        load_dotenv(env_path)
    else:
        load_dotenv()  # walks up from CWD looking for .env

    token = os.environ.get("ENTSOE_API_TOKEN", "").strip()
    if not token or token == "your-token-here":
        raise RuntimeError(
            "ENTSOE_API_TOKEN is not set."
        )
    return token
# endregion

# region: download
def _format_period(year: int) -> tuple[str, str]:
    """
    Build the (period_start, period_end) strings for a single calendar year.

    the API expects YYYYMMDDhhmm format, and the end time is exclusive, so we go from 
    Jan 1 00:00 of the start year to Jan 1 00:00 of the following year.
    """
    period_start = f"{year}01010000"
    period_end = f"{year + 1}01010000"
    return period_start, period_end


def _request_with_retry(params: dict, api_token: str) -> bytes:
    """
    GET the ENTSO-E API with exponential backoff on transient failures.

    The token goes in the query string per the API guide. We retry on:
    - 5xx server errors (transient platform issues)
    - 429 rate limits (rare on this endpoint, but documented)
    - requests.exceptions.Timeout
    - requests.exceptions.ConnectionError
    Everything else (4xx) raises immediately.
    """
    params_with_token = {**params, "securityToken": api_token}

    backoff = RETRY_BACKOFF_SEC
    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(
                ENTSOE_API_URL,
                params=params_with_token,
                timeout=REQUEST_TIMEOUT_SEC,
            )

            # 4xx: client error, no point retrying. Surface the body for
            # debugging since ENTSO-E often returns a useful Reason text.
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                raise requests.HTTPError(
                    f"ENTSO-E API returned {resp.status_code}: "
                    f"{resp.text[:500]}"
                )

            # 5xx or 429: retry
            if resp.status_code >= 500 or resp.status_code == 429:
                last_error = requests.HTTPError(
                    f"ENTSO-E API returned {resp.status_code}"
                )
                if attempt < MAX_RETRIES:
                    print(
                        f"    Attempt {attempt}/{MAX_RETRIES}: "
                        f"HTTP {resp.status_code}, retrying in {backoff}s..."
                    )
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                raise last_error

            # 2xx: success
            return resp.content

        except (requests.Timeout, requests.ConnectionError) as e:
            last_error = e
            if attempt < MAX_RETRIES:
                print(
                    f"    Attempt {attempt}/{MAX_RETRIES}: {type(e).__name__}, "
                    f"retrying in {backoff}s..."
                )
                time.sleep(backoff)
                backoff *= 2
                continue
            raise

    # Should be unreachable; raise as belt-and-braces
    if last_error is not None:
        raise last_error
    raise RuntimeError("Download failed without a recorded error.")


def download_outbound_year(neighbor_label: str, neighbor_eic: str, year: int, config: DownloadConfig) -> Path | None:
    """
    Download outbound (DK1 -> neighbor) physical flows for a single year.
    """
    period_start, period_end = _format_period(year)
    out_dir = config.raw_data_dir / _folder_name(neighbor_label)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / FILENAME_TEMPLATE.format(
        period=f"{period_start}-{period_end}"
    )

    if config.skip_existing and out_path.exists():
        print(f"  [skip] {neighbor_label} {year} -> already exists")
        return None

    params = {
        "documentType": DOC_TYPE_PHYSICAL_FLOW,
        "out_Domain": DK1_EIC,
        "in_Domain": neighbor_eic,
        "periodStart": period_start,
        "periodEnd": period_end,
    }

    print(f"  [fetch] {neighbor_label} {year} -> DK1 -> {neighbor_label}")
    content = _request_with_retry(params, config.api_token)
    out_path.write_bytes(content)
    size_kb = out_path.stat().st_size / 1024
    print(f"    Saved {out_path.name} ({size_kb:,.1f} KB)")
    return out_path


def download_all_outbound_flows(config: DownloadConfig) -> dict[str, list[Path]]:
    """
    Loop over all neighbors x years, downloading outbound XMLs.

    """
    results: dict[str, list[Path]] = {n: [] for n in DK1_NEIGHBORS}

    total = len(DK1_NEIGHBORS) * (config.end_year - config.start_year + 1)
    done = 0
    print(f"Downloading outbound flows: {total} (region, year) combinations\n")

    for neighbor_label, neighbor_eic in DK1_NEIGHBORS.items():
        print(f"--- {neighbor_label} (EIC: {neighbor_eic}) ---")
        for year in range(config.start_year, config.end_year + 1):
            try:
                path = download_outbound_year(
                    neighbor_label, neighbor_eic, year, config
                )
                if path is not None:
                    results[neighbor_label].append(path)
            except Exception as e:
                print(f"  [error] {neighbor_label} {year}: {e}")
            done += 1
        print()

    print(f"Complete: {done}/{total} processed.")
    return results
# endregion