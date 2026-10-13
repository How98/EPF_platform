"""Measure Energinet publication delays per field (imbalance T2 / decision D1):

    python -m scripts.measure_publication_delay --hours 4 [--out data/publication_first_seen.csv]
    python -m scripts.measure_publication_delay --report [--out ...]
    python -m scripts.measure_publication_delay --hours 4 --poll-sec 60 \
        --datasets MfrrEnergyActivationMarket --out data/publication_mfrr_1005.csv
    python -m scripts.measure_publication_delay --revisions --out data/publication_mfrr_1005.csv

Polls every 5 min and logs, per (dataset, field, quarter), the first poll that
saw it non-null. API only — never touches the DB. Quarters already published at
the first poll are excluded from the report (their delay is unobservable).
Every value change is also logged to `<out>.values.csv` (E1, 2026-10-05): the
DB stores only the final value, so a field read before delivery is admissible
only if it is not revised afterwards (`--revisions`).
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


def _values_path(out: str) -> str:
    return out.removesuffix(".csv") + ".values.csv"


def poll(hours: float, out: str, datasets=DATASETS, poll_sec: int = POLL_SEC) -> None:
    seen: set = set()
    last: dict = {}
    stop = time.time() + hours * 3600
    with open(out, "a", newline="") as fh, open(_values_path(out), "a", newline="") as fv:
        w, wv = csv.writer(fh), csv.writer(fv)
        while time.time() < stop:
            for name in datasets:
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
                        key = (name, field, rec["TimeUTC"])
                        if field not in ("TimeUTC", "TimeDK", "PriceArea") and last.get(key, "") != v:
                            last[key] = v
                            wv.writerow([*key, now.isoformat(timespec="seconds"), v])
                fh.flush()
                fv.flush()
                print(now.isoformat(timespec="seconds"), name, len(recs), "rows", flush=True)
                if len(datasets) > 1:
                    time.sleep(20)  # EDS bans ~8 calls/min
            time.sleep(poll_sec)


def report(out: str) -> pd.DataFrame:
    """Minutes from quarter END to first sighting, per dataset/field."""
    df = pd.read_csv(out, names=["dataset", "field", "quarter", "seen"])
    df["quarter"] = pd.to_datetime(df["quarter"], utc=True)
    df["seen"] = pd.to_datetime(df["seen"], utc=True)
    df = df[df["seen"] > df.groupby("dataset")["seen"].transform("min")]  # drop the first poll
    delay = (df["seen"] - df["quarter"] - pd.Timedelta(minutes=15)).dt.total_seconds() / 60
    return delay.groupby([df["dataset"], df["field"]]).describe(
        percentiles=[.5, .9, .99])[["count", "min", "50%", "90%", "99%", "max"]].round(1)


def revisions(out: str) -> pd.DataFrame:
    """Per field: the last value seen before the quarter OPENED (what a run at
    T−h sees of quarter T−h when h ≤ 15) against the last value seen at all.
    Quarters first seen at the first poll are dropped (no pre-open snapshot)."""
    df = pd.read_csv(_values_path(out), names=["dataset", "field", "quarter", "seen", "value"])
    df["quarter"] = pd.to_datetime(df["quarter"], utc=True)
    df["seen"] = pd.to_datetime(df["seen"], utc=True)
    df = df[df.groupby(["dataset", "quarter"])["seen"].transform("min") > df["seen"].min()]
    key = ["dataset", "field", "quarter"]
    final = df.groupby(key)["value"].last()
    pre = df[df["seen"] < df["quarter"]].groupby(key)["value"].last()
    both = pd.concat({"pre_open": pre, "final": final}, axis=1).dropna()
    diff = (both["final"] - both["pre_open"]).abs()
    return pd.DataFrame({"quarters": diff.groupby(level=[0, 1]).size(),
                         "revised_share": (diff > 1e-9).groupby(level=[0, 1]).mean(),
                         "mean_abs_revision": diff.groupby(level=[0, 1]).mean(),
                         "max_abs_revision": diff.groupby(level=[0, 1]).max()}).round(3)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=4)
    p.add_argument("--out", default="data/publication_first_seen.csv")
    p.add_argument("--report", action="store_true")
    p.add_argument("--revisions", action="store_true")
    p.add_argument("--poll-sec", type=int, default=POLL_SEC)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    a = p.parse_args()
    if a.report:
        print(report(a.out).to_string())
    elif a.revisions:
        print(revisions(a.out).to_string())
    else:
        poll(a.hours, a.out, tuple(a.datasets), a.poll_sec)
