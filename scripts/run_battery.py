"""Battery dispatch backtest on the imbalance forecasts (T6).

    python -m scripts.run_battery [--config configs/battery.yaml]

Writes to the config's `output`: dispatch.parquet (net MW per quarter and scenario,
base spec), daily_revenue.parquet, summary.yaml (base spec) and sweep.csv.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
from pathlib import Path

import pandas as pd
import yaml
from scipy.stats import ttest_rel

from epf.battery import Battery, backtest


def load_inputs(cfg: dict) -> tuple[pd.DataFrame, dict[str, str]]:
    root = Path(cfg["runs_root"])
    cache: dict[str, pd.DataFrame] = {}
    read = lambda run: cache.setdefault(run, pd.read_parquet(root / run / "forecasts.parquet"))
    run, col = cfg["spot"]
    df = read(run)[["y_true"]].assign(spot=read(run)[col])
    for name, (run, col) in cfg["scenarios"].items():
        df[name] = read(run)[col]
    return df.dropna(), {name: name for name in cfg["scenarios"]}


def summarise(rev: pd.DataFrame, regime_break: str) -> dict:
    post = pd.Index(rev.index) >= pd.Timestamp(regime_break).date()
    out = {"days": len(rev)}
    for name in rev:
        r = rev[name]
        out[name] = {
            "total_eur": round(float(r.sum()), 1),
            "eur_per_day": round(float(r.mean()), 2),
            "eur_per_day_pre": round(float(r[~post].mean()), 2),
            "eur_per_day_post": round(float(r[post].mean()), 2),
            "capture_of_foresight": round(float(r.sum() / rev["foresight"].sum()), 3),
        }
        if name not in ("spot", "foresight"):
            # Value of the imbalance forecaster: paired daily difference vs spot-only.
            diff = r - rev["spot"]
            out[name]["vs_spot_eur_per_day"] = round(float(diff.mean()), 2)
            out[name]["vs_spot_days_better"] = round(float((diff > 0).mean()), 3)
            out[name]["vs_spot_ttest_p"] = float(ttest_rel(r, rev["spot"]).pvalue)
    return out


def main(args: argparse.Namespace) -> int:
    cfg = yaml.safe_load(args.config.read_text())
    df, scenarios = load_inputs(cfg)
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    base = Battery(**cfg["battery"])

    net, rev = backtest(df, scenarios, base)
    net.to_parquet(out / "dispatch.parquet")
    rev.to_parquet(out / "daily_revenue.parquet")
    summary = {"battery": dataclasses.asdict(base), **summarise(rev, cfg["regime_break"])}
    (out / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(yaml.safe_dump(summary, sort_keys=False))

    rows = []
    keys = list(cfg["sweep"])
    for values in itertools.product(*cfg["sweep"].values()):
        b = dataclasses.replace(base, **dict(zip(keys, values)))
        _, r = backtest(df, scenarios, b)
        rows.append({**dict(zip(keys, values)), **r.mean().round(2).add_suffix("_eur_per_day")})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(out / "sweep.csv", index=False)
    print(sweep.to_string(index=False))
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/battery.yaml"))
    raise SystemExit(main(p.parse_args()))
