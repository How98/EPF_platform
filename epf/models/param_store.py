"""Persistent best-hyperparameter store, one entry per (model, region, season).

Tunable models look up the store before running an Optuna search and save the
winning params after one, so a search happens at most once per
model/region/season — delete an entry (Forecasts page, Hyperparameters tab)
to force a fresh search. Seasons are meteorological (Dec–Feb winter, Mar–May
spring, Jun–Aug summer, Sep–Nov autumn), giving the four retunes per year.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from epf import PARAM_STORE_PATH

# Env-overridable (EPF_PARAM_STORE): in a deployment this must sit on the mounted
# volume, or a tuned season is lost on the next redeploy. Tests monkeypatch it.
STORE_PATH = PARAM_STORE_PATH

_SEASON_BY_MONTH = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "autumn", 10: "autumn", 11: "autumn",
}


def season_of(ts: pd.Timestamp) -> str:
    return _SEASON_BY_MONTH[ts.month]


def load_store(path: Path | None = None) -> dict:
    path = path or STORE_PATH
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_best(model: str, region: str, season: str,
              path: Path | None = None) -> dict | None:
    entry = load_store(path).get(model, {}).get(region or "default", {}).get(season)
    return None if entry is None else dict(entry["params"])


def save_best(model: str, region: str, season: str, params: dict,
              path: Path | None = None) -> None:
    path = path or STORE_PATH
    store = load_store(path)
    clean = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
    store.setdefault(model, {}).setdefault(region or "default", {})[season] = {
        "params": clean,
        "tuned_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(store, fh, sort_keys=True)


def delete_entry(model: str, region: str, season: str,
                 path: Path | None = None) -> None:
    path = path or STORE_PATH
    store = load_store(path)
    store.get(model, {}).get(region, {}).pop(season, None)
    if model in store and not store[model].get(region, True):
        store[model].pop(region)
    if not store.get(model, True):
        store.pop(model)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(store, fh, sort_keys=True)
