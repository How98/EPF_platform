"""Battery dispatch on the DK1 imbalance price (T6): MILP + rolling-horizon MPC.

Imbalance only (D3): the battery holds no day-ahead position, so its whole net
injection is an imbalance, settled at the realised imbalance price.

MPC (decided 2026-10-02): at q - h the battery knows the model's forecast for
quarter q and the DA spot for q+1 .. end of day. It plans the rest of the day on
those prices, commits only quarter q, and re-plans a quarter later. The realised
price never enters a decision — `mpc_day` does not receive it; `settle` does.

Every day starts and ends at `soc0` (the terminal constraint), so days are
independent and the backtest parallelises over them. A day is the DA auction's
LOCAL delivery day (92 / 96 / 100 quarters): its whole spot is published the day
before (~12:45 CET), so every planning price is a real published one. With UTC days
(until 2026-10-07) the last 4-8 quarters' spot was not yet published for decisions
before ~11 UTC — a look-ahead in the backtest, and live there was nothing to plan on.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

DT = 0.25  # hours per quarter
LOCAL_TZ = "Europe/Copenhagen"   # the DA auction's delivery day


def delivery_day(ts: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[start, end) in UTC of the local delivery day holding `ts`."""
    start = ts.tz_convert(LOCAL_TZ).normalize()
    return start.tz_convert("UTC"), (start + pd.DateOffset(days=1)).tz_convert("UTC")


@dataclass(frozen=True)
class Battery:
    """D6 defaults: 1 MW / 2 MWh, 90 % round trip, <= 1 cycle a day, half full."""
    power_mw: float = 1.0
    energy_mwh: float = 2.0
    round_trip: float = 0.90
    cycles_per_day: float = 1.0   # cell-side discharge energy / energy_mwh, per day
    soc0: float = 0.5             # fraction of energy_mwh at every day's start and end

    @property
    def eta(self) -> float:
        """One-way efficiency, the round trip split evenly between charge and discharge."""
        return float(np.sqrt(self.round_trip))


def plan(prices: np.ndarray, b: Battery, soc: float, budget: float) -> tuple[np.ndarray, np.ndarray]:
    """Revenue-maximising charge / discharge (MW, grid side) over len(prices) quarters,
    from state of charge `soc` (MWh) with `budget` MWh of cell-side discharge left,
    ending at the day's terminal SoC.

    Variables [c, d, s, u]: charge, discharge, SoC after each quarter, and a binary
    (1 = may charge) that rules out charging and discharging in the same quarter —
    with negative prices (~10 % of DK1 imbalance quarters) the LP would otherwise
    burn energy through the losses."""
    n = len(prices)
    eta, P, E = b.eta, b.power_mw, b.energy_mwh
    I, Z = np.eye(n), np.zeros((n, n))
    soc_rhs = np.zeros(n)
    soc_rhs[0] = soc
    constraints = [
        # s_t - s_{t-1} - DT*eta*c_t + DT/eta*d_t = 0
        LinearConstraint(np.hstack([-DT * eta * I, DT / eta * I, I - np.eye(n, k=-1), Z]), soc_rhs, soc_rhs),
        LinearConstraint(np.hstack([I, Z, Z, -P * I]), -np.inf, 0.0),   # c <= P u
        LinearConstraint(np.hstack([Z, I, Z, P * I]), -np.inf, P),      # d <= P (1 - u)
        LinearConstraint(np.r_[np.zeros(n), np.full(n, DT / eta), np.zeros(2 * n)][None], -np.inf, max(budget, 0.0)),  # cycle budget
    ]
    lb = np.zeros(4 * n)
    ub = np.r_[np.full(2 * n, P), np.full(n, E), np.ones(n)]
    lb[3 * n - 1] = ub[3 * n - 1] = b.soc0 * E                            # terminal SoC
    p = DT * np.asarray(prices, dtype=float)
    res = milp(np.r_[p, -p, np.zeros(2 * n)], constraints=constraints,
               bounds=Bounds(lb, ub), integrality=np.r_[np.zeros(3 * n), np.ones(n)])
    if not res.success:
        raise RuntimeError(f"battery MILP failed: {res.message}")
    return res.x[:n], res.x[n:2 * n]


def _step(b: Battery, soc: float, budget: float, c: float, d: float) -> tuple[float, float]:
    soc = min(max(soc + DT * (b.eta * c - d / b.eta), 0.0), b.energy_mwh)
    return soc, budget - DT * d / b.eta


def mpc_day(forecast: np.ndarray, spot: np.ndarray, b: Battery) -> np.ndarray:
    """Rolling horizon over one day: quarter k is decided on [forecast[k], spot[k+1:]].
    Returns the committed net injection (MW, + = discharge) per quarter."""
    soc, budget = b.soc0 * b.energy_mwh, b.cycles_per_day * b.energy_mwh
    net = np.empty(len(spot))
    for k in range(len(spot)):
        c, d = plan(np.r_[forecast[k], spot[k + 1:]], b, soc, budget)
        net[k] = d[0] - c[0]
        soc, budget = _step(b, soc, budget, c[0], d[0])
    return net


def foresight_day(realised: np.ndarray, b: Battery) -> np.ndarray:
    """Upper bound: one plan on the realised prices."""
    c, d = plan(realised, b, b.soc0 * b.energy_mwh, b.cycles_per_day * b.energy_mwh)
    return d - c


def settle(net: np.ndarray, realised: np.ndarray) -> np.ndarray:
    """Revenue per quarter (EUR) at the realised imbalance price."""
    return DT * net * realised


def _day(day: pd.DataFrame, scenarios: dict[str, str], b: Battery) -> pd.DataFrame:
    out = pd.DataFrame(index=day.index)
    spot = day["spot"].to_numpy()
    for name, col in scenarios.items():
        out[name] = mpc_day(day[col].to_numpy(), spot, b)
    out["foresight"] = foresight_day(day["y_true"].to_numpy(), b)
    return out


def backtest(df: pd.DataFrame, scenarios: dict[str, str], b: Battery,
             workers: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`df`: quarter index (UTC) with `y_true`, `spot` and one column per scenario
    (`scenarios`: name -> column). Only complete local delivery days are run.
    Returns (net injection MW per quarter and scenario, revenue EUR per delivery day
    and scenario)."""
    local = df.index.tz_convert(LOCAL_TZ).date
    days = [g for _, g in df.groupby(local)
            if len(g) == (lambda s, e: (e - s) // pd.Timedelta(minutes=15))(*delivery_day(g.index[0]))]
    with ProcessPoolExecutor(workers) as ex:
        net = pd.concat(ex.map(partial(_day, scenarios=scenarios, b=b), days))
    rev = net.mul(DT * df.loc[net.index, "y_true"], axis=0)
    return net, rev.groupby(rev.index.tz_convert(LOCAL_TZ).date).sum()
