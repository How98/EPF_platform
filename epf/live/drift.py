"""Daily drift report: the last DRIFT_DAYS' regime shares (realised price below / at /
above the spot) vs the served model's training sample, warn beyond DRIFT_SHARE_PP;
and the served forecast's MAE / PIT coverage over the same days vs the backtest
(two_stage_h15_e2_tuned, weighted rule), warn when the MAE is more than
DRIFT_MAE_RATIO worse. Report only: nothing is switched off."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from epf.evaluation.recalibration import pit_values
from epf.live.paths import ARTIFACT_CONFIGS, LIVE_DIR, REGION
from epf.live.tables import DRIFT_TABLE, LOG_TABLE, QCOLS, memo_row

LOG = logging.getLogger("imbalance_update")

DRIFT_DAYS, DRIFT_SHARE_PP, DRIFT_MAE_RATIO = 7, 10.0, 1.25
# The backtest's served MAE; tests/test_imbalance_update.py pins it to the run's metrics.
DRIFT_REF = {"mae": 42.85, "pit_cov_50": 0.50, "pit_cov_90": 0.90}
DRIFT_TOL = 0.01            # EUR/MWh, as two_stage's `tol`: |price - spot| <= tol is "at"


def regime_drift(spread: np.ndarray, train: dict[str, float]) -> tuple[dict, list[str]]:
    """Regime shares of `spread` (price - spot) vs the training shares -> (fields, warnings)."""
    if not len(spread):
        return {}, []
    shares = {"down": np.mean(spread < -DRIFT_TOL), "at": np.mean(np.abs(spread) <= DRIFT_TOL),
              "up": np.mean(spread > DRIFT_TOL)}
    diff = {k: 100 * (shares[k] - train[k]) for k in shares}
    fields = ({f"share_{k}": v for k, v in shares.items()} | {f"train_{k}": train[k] for k in shares}
              | {"max_share_diff_pp": max(abs(v) for v in diff.values())})
    return fields, [f"{k} {diff[k]:+.1f} pp" for k in diff if abs(diff[k]) > DRIFT_SHARE_PP]


def served_quality(y: np.ndarray, y_pred: np.ndarray, Q: np.ndarray,
                   seed: int) -> tuple[dict, list[str]]:
    """Served MAE vs the backtest and randomised-PIT coverage -> (fields, warnings)."""
    if not len(y):
        return {}, []
    mae = float(np.mean(np.abs(y - y_pred)))
    fields = {"mae": mae, "mae_ratio": mae / DRIFT_REF["mae"]}
    u = pit_values(y, Q, np.random.default_rng(seed))
    fields |= {f"pit_cov_{int(w * 100)}": float(np.mean(np.abs(u - 0.5) <= w / 2)) for w in (0.5, 0.9)}
    warn = [f"MAE {mae:.1f} = {fields['mae_ratio']:.2f}x backtest"] \
        if fields["mae_ratio"] > DRIFT_MAE_RATIO else []
    return fields, warn


def _drift_row(con, day: pd.Timestamp) -> dict | None:
    side = LIVE_DIR / f"{next(iter(ARTIFACT_CONFIGS))}.json"
    if not side.exists():
        return None
    train = json.loads(side.read_text())["shares"]
    lo = day - pd.Timedelta(days=DRIFT_DAYS)
    spread = con.execute("""SELECT imbalance_price_eur_mwh - spot_price_eur_mwh FROM imbalance_prices
        WHERE region = ? AND timestamp_utc >= ? AND timestamp_utc < ?
          AND imbalance_price_eur_mwh IS NOT NULL AND spot_price_eur_mwh IS NOT NULL""",
        [REGION, lo, day]).fetchnumpy()
    spread = next(iter(spread.values())) if spread else np.array([])
    served = con.execute(f"""SELECT p.imbalance_price_eur_mwh AS y, f.y_pred, {", ".join(f"f.{c}" for c in QCOLS)}
        FROM {LOG_TABLE} f JOIN imbalance_prices p ON p.timestamp_utc = f.timestamp_utc AND p.region = f.region
        WHERE f.region = ? AND f.model = 'served' AND f.source <> 'spot' AND f.timestamp_utc >= ? AND f.timestamp_utc < ?
          AND p.imbalance_price_eur_mwh IS NOT NULL ORDER BY f.timestamp_utc""", [REGION, lo, day]).df()
    regime, warn_r = regime_drift(spread, train)
    quality, warn_q = served_quality(served["y"].to_numpy(float), served["y_pred"].to_numpy(float),
                                     served[QCOLS].to_numpy(float), int(day.timestamp()) // 86400)
    warn = warn_r + warn_q
    row = {"timestamp_utc": day, "region": REGION, "n_quarters": len(spread), **regime,
           "n_served": len(served), **quality,
           "status": "warn: " + "; ".join(warn) if warn else "ok"}
    (LOG.warning if warn else LOG.info)("Drift %s: %s (%d quarters, %d served)",
                                        day.date(), row["status"], row["n_quarters"], row["n_served"])
    return row


def check_drift(con, day: pd.Timestamp) -> dict | None:
    """The drift row for `day` (the DRIFT_DAYS before it): stored once, then returned.
    None until the served model has a training-sample record."""
    return memo_row(con, DRIFT_TABLE, {"timestamp_utc": day, "region": REGION},
                    lambda: _drift_row(con, day))
