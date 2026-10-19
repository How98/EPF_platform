"""Seed data/database_synthetic/forecasts.duckdb for eyeballing the app. NOT product data.

    ./venv/bin/python data/database_synthetic/build.py

energy.duckdb here is a plain copy of data/database_dev/energy.duckdb (real market data).
forecasts.duckdb is rebuilt from scratch:
  - imbalance e2 / e1: the backtest forecasts (results/imbalance/...), status 'backtest'
  - imbalance served: e2 from 2026-09-01, with made-up fallbacks (spot some nights, e1 ~3 %)
  - battery dispatch: the served scenario's backtest net power; SoC/budget recomputed
  - drift: one made-up report per day
  - day-ahead: LEAR backtest (results/lear_h2026) as 'lear', and a fake 'ddnn' = LEAR
    with Normal bands of sd 20 EUR/MWh
Useful days: 2026-09-01 .. 2026-09-25 (day-ahead forecasts end 09-25; imbalance 10-07).
"""
import shutil
import sys
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from epf.battery import DT  # noqa: E402
from epf.data.forecasts import QCOLS, ingest_run  # noqa: E402
from epf.live.quarter import BACKTEST_RUNS, LOG_VALUES  # noqa: E402
from epf.live.tables import LIVE_TABLES  # noqa: E402

HERE = Path(__file__).parent
FC = HERE / "forecasts.duckdb"
FROM = pd.Timestamp("2026-09-01", tz="UTC")
FC.unlink(missing_ok=True)
con = duckdb.connect(str(FC))
for ddl in LIVE_TABLES.values():
    con.execute(ddl.replace("fc.", ""))


def insert(table: str, df: pd.DataFrame) -> None:
    cols = [c[0] for c in con.execute(f"DESCRIBE {table}").fetchall()]
    con.register("_df", df.reindex(columns=cols))
    con.execute(f"INSERT INTO {table} SELECT * FROM _df")
    con.unregister("_df")


# imbalance forecasts
frames = []
for model, run in BACKTEST_RUNS.items():
    f = pd.read_parquet(ROOT / run / "forecasts.parquet")
    df = f.reindex(columns=LOG_VALUES).astype("float64")
    df.insert(0, "timestamp_utc", f.index)
    df["region"], df["model"], df["source"], df["status"] = "DK1", model, model, "backtest"
    frames.append(df.reset_index(drop=True))
served = frames[0][frames[0].timestamp_utc >= FROM].copy()
served["model"], served["source"], served["status"] = "served", "e2", "ok"
t = served.timestamp_utc
served.loc[t.dt.hour.between(0, 2) & (t.dt.day % 3 == 0), ["source", "status"]] = ["spot", "no_row"]
served.loc[np.random.default_rng(0).random(len(served)) < 0.03, ["source", "status"]] = ["e1", "no_row"]
insert("imbalance_forecasts", pd.concat([*frames, served]))

# battery dispatch
spec = yaml.safe_load((ROOT / "configs/battery.yaml").read_text())["battery"]
eff = spec["round_trip"] ** 0.5
net = pd.read_parquet(ROOT / "results/imbalance/battery/dispatch.parquet")["ts_e2_tuned_weighted"]
net = net[net.index >= FROM]
fc_by_t = served.set_index("timestamp_utc")["y_pred"]
rows = []
for _, g in net.groupby(net.index.tz_convert("Europe/Copenhagen").date):
    soc, budget = spec["soc0"] * spec["energy_mwh"], spec["cycles_per_day"] * spec["energy_mwh"]
    for ts, n in g.items():
        c, d = max(-n, 0.0), max(n, 0.0)
        row = dict(timestamp_utc=ts, region="DK1", issued_utc=ts - pd.Timedelta("15min"),
                   source="e2", status="ok", forecast=fc_by_t.get(ts, np.nan), charge_mw=c,
                   discharge_mw=d, net_mw=n, soc_before_mwh=soc, budget_before_mwh=budget)
        soc += DT * (c * eff - d / eff)
        budget -= DT * d
        rows.append(row | dict(soc_after_mwh=soc, budget_after_mwh=budget))
insert("battery_dispatch", pd.DataFrame(rows))

# drift, one report per day
days = pd.date_range(FROM, pd.Timestamp("2026-10-08", tz="UTC"), freq="D") + pd.Timedelta("35min")
rng = np.random.default_rng(1)
down = rng.uniform(0.30, 0.55, len(days))
insert("imbalance_drift", pd.DataFrame(dict(
    timestamp_utc=days, region="DK1", n_quarters=672, share_down=down, share_at=(1 - down) / 2,
    share_up=(1 - down) / 2, train_down=0.58, train_at=0.21, train_up=0.21,
    max_share_diff_pp=(0.58 - down) * 100, n_served=600, mae_ratio=rng.uniform(0.9, 1.3, len(days)),
    pit_cov_50=0.5, pit_cov_90=0.88)).assign(
    status=lambda d: np.where(d.max_share_diff_pp > 10, "warn", "ok"), mae=lambda d: 42.85 * d.mae_ratio))
con.close()

# day-ahead runs, through the real ingest path
lear = ROOT / "results/lear_h2026"
with tempfile.TemporaryDirectory() as tmp, duckdb.connect(str(HERE / "energy.duckdb")) as mcon:
    mcon.execute(f"ATTACH '{FC}' AS fc")
    ingest_run(mcon, lear, "DK1")
    fake = Path(tmp) / "ddnn"
    shutil.copytree(lear, fake)
    meta = yaml.safe_load((fake / "metadata.yaml").read_text())
    meta["model_name"] = "ddnn"
    (fake / "metadata.yaml").write_text(yaml.safe_dump(meta))
    f = pd.read_parquet(fake / "forecasts.parquet")
    for c in QCOLS:
        f[c] = f["y_pred"] + 20.0 * norm.ppf(int(c[3:]) / 1000)
    f.to_parquet(fake / "forecasts.parquet")
    ingest_run(mcon, fake, "DK1")
print("Built", FC)
