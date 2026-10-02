"""Measure Energinet publication delays per field (imbalance T2 / decision D1):

    python -m scripts.measure_publication_delay --hours 4 [--out data/publication_first_seen.csv]
    python -m scripts.measure_publication_delay --report [--out ...]

Polls every 5 min and logs, per (dataset, field, quarter), the first poll that
saw it non-null. API only — never touches the DB. Quarters already published at
the first poll are excluded from the report (their delay is unobservable).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

DATASETS = ("ImbalancePrice", "MfrrEnergyActivationMarket")
POLL_SEC = 300


def poll(hours: float, out: str) -> None:
    seen: set = set()
    stop = time.time() + hours * 3600
    with open(out, "a", newline="") as fh:
        w = csv.writer(fh)
        while time.time() < stop:
            for name in DATASETS:
                now = datetime.now(timezone.utc)
                params = {"start": f"{now - timedelta(hours=6):%Y-%m-%dT%H:%M}",
                          "end": f"{now + timedelta(hours=2):%Y-%m-%dT%H:%M}",
                          "timezone": "UTC", "filter": json.dumps({"PriceArea": ["DK1"]}),
                          "limit": 0}
                try:
                    r = requests.get(f"https://api.energidataservice.dk/dataset/{name}",
                                     params=params, timeout=60)
                    r.raise_for_status()
                    recs = r.json()["records"]
                except Exception as e:  # 429 / network: skip this poll, keep going
                    print(now, name, "error", e, flush=True)
                    continue
                for rec in recs:
                    for field, v in rec.items():
                        if v is not None and (key := (name, field, rec["TimeUTC"])) not in seen:
                            seen.add(key)
                            w.writerow([name, field, rec["TimeUTC"], now.isoformat(timespec="seconds")])
                fh.flush()
                print(now.isoformat(timespec="seconds"), name, len(recs), "rows", flush=True)
                time.sleep(20)  # EDS bans ~8 calls/min
            time.sleep(POLL_SEC)


def report(out: str) -> pd.DataFrame:
    """Minutes from quarter END to first sighting, per dataset/field."""
    df = pd.read_csv(out, names=["dataset", "field", "quarter", "seen"])
    df["quarter"] = pd.to_datetime(df["quarter"], utc=True)
    df["seen"] = pd.to_datetime(df["seen"], utc=True)
    df = df[df["seen"] > df.groupby("dataset")["seen"].transform("min")]  # drop the first poll
    delay = (df["seen"] - df["quarter"] - pd.Timedelta(minutes=15)).dt.total_seconds() / 60
    return delay.groupby([df["dataset"], df["field"]]).describe(
        percentiles=[.5, .9, .99])[["count", "min", "50%", "90%", "99%", "max"]].round(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=4)
    p.add_argument("--out", default="data/publication_first_seen.csv")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.report:
        print(report(a.out).to_string())
    else:
        poll(a.hours, a.out)
