import numpy as np
import pandas as pd

from epf.battery import DT, Battery, foresight_day, mpc_day, plan, settle

B = Battery()
RNG = np.random.default_rng(0)


def _soc_path(net, b=B):
    soc, path = b.soc0 * b.energy_mwh, []
    for x in net:
        soc += DT * (b.eta * max(-x, 0) - max(x, 0) / b.eta)
        path.append(soc)
    return np.array(path)


def test_plan_buys_low_sells_high_within_limits():
    prices = np.r_[np.full(48, 10.0), np.full(48, 200.0)]
    c, d = plan(prices, B, 1.0, 2.0)
    net = d - c
    assert net[:48].sum() < 0 < net[48:].sum()
    soc = _soc_path(net)
    assert soc.min() >= -1e-6 and soc.max() <= B.energy_mwh + 1e-6
    assert abs(soc[-1] - B.soc0 * B.energy_mwh) < 1e-6           # terminal SoC
    assert (DT * d / B.eta).sum() <= B.cycles_per_day * B.energy_mwh + 1e-6
    assert np.all(np.minimum(c, d) < 1e-6)                        # never both at once


def test_negative_prices_do_not_burn_energy():
    c, d = plan(np.full(8, -50.0), B, 1.0, 2.0)
    assert np.all(np.minimum(c, d) < 1e-6)


def test_mpc_is_non_anticipative():
    """The decision for quarter k may not depend on forecasts of later quarters,
    and nothing depends on the realised price (not an argument of mpc_day)."""
    spot = 50 + 30 * np.sin(np.arange(96) / 96 * 2 * np.pi) + RNG.normal(0, 5, 96)
    fc = spot + RNG.normal(0, 40, 96)
    k = 40
    changed = fc.copy()
    changed[k + 1:] = RNG.normal(0, 300, 96 - k - 1)
    assert np.allclose(mpc_day(fc, spot, B)[:k + 1], mpc_day(changed, spot, B)[:k + 1])


def test_foresight_bounds_mpc_and_end_state():
    spot = 50 + 30 * np.sin(np.arange(96) / 96 * 2 * np.pi)
    realised = spot + RNG.standard_t(2, 96) * 40
    fc = realised + RNG.normal(0, 30, 96)
    net = mpc_day(fc, spot, B)
    assert abs(_soc_path(net)[-1] - B.soc0 * B.energy_mwh) < 1e-5
    assert settle(foresight_day(realised, B), realised).sum() >= settle(net, realised).sum() - 1e-6


def test_delivery_day_is_local_and_dst_aware():
    from epf.battery import delivery_day
    q = lambda d: (lambda s, e: (e - s) // pd.Timedelta(minutes=15))(
        *delivery_day(pd.Timestamp(d, tz="UTC")))
    assert delivery_day(pd.Timestamp("2026-10-07 21:59", tz="UTC"))[0] == pd.Timestamp("2026-10-06 22:00", tz="UTC")
    assert delivery_day(pd.Timestamp("2026-10-07 22:00", tz="UTC"))[0] == pd.Timestamp("2026-10-07 22:00", tz="UTC")
    assert (q("2026-10-07 12:00"), q("2026-03-29 12:00"), q("2026-10-25 12:00")) == (96, 92, 100)
