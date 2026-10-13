"""Drift experiments (2026-10-13): MAE / rMAE / CRPS by period + DM vs base on daily MAE."""
import pandas as pd
from epf.evaluation.statistics import diebold_mariano
R = "results/imbalance/drift_1013/two_stage_"
V = ["base", "retune_m", "hl30", "hl90", "hl180", "w90", "w180", "w270"]
f = {v: pd.read_parquet(R + v + "/forecasts.parquet") for v in V}
idx = sorted(set.intersection(*(set(x.dropna(subset=["y_pred", "y_true"]).index) for x in f.values())))
y = f["base"].loc[idx, "y_true"]
spot = f["base"].loc[idx, "y_naive"]
ae = {v: (f[v].loc[idx, "y_pred"] - y).abs() for v in V}
ae_spot = (spot - y).abs()
periods = {"all": ("2025-12-01", "2026-10-08"), "Dec-Feb": ("2025-12-01", "2026-03-01"),
           "Mar-May": ("2026-03-01", "2026-06-01"), "Jun-Aug": ("2026-06-01", "2026-09-01"),
           "Sep-Oct7": ("2026-09-01", "2026-10-08"), "last28d": ("2026-09-10", "2026-10-08")}
day = lambda s: s.groupby(s.index.date).mean()
print(len(idx), "common quarters")
rows = []
for v in V:
    r = {"variant": v}
    for p, (a, b) in periods.items():
        m = (y.index >= pd.Timestamp(a, tz="UTC")) & (y.index < pd.Timestamp(b, tz="UTC"))
        r[f"MAE {p}"] = round(ae[v][m].mean(), 2)
        if v != "base":
            s, pv = diebold_mariano(day(ae[v][m]).values, day(ae["base"][m]).values, loss="absolute")
            r[f"p {p}"] = round(pv, 3)
    r["rMAE"] = round(ae[v].mean() / ae_spot.mean(), 3)
    r["CRPS"] = round(f[v].loc[idx, "crps"].mean(), 2) if "crps" in f[v] else None
    rows.append(r)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).set_index("variant").T.to_string())
