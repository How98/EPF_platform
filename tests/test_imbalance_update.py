"""Quarter-hourly imbalance job and its scheduler. Offline: the downloads are stubbed.
DB tests run on a pytest tmp_path — NEVER the real data/database/ path."""

import threading

import duckdb
import pandas as pd
import pytest

import scripts.imbalance_update as iu
from epf.data.database import WRITE_LOCK, create_database
from epf.data.energinet import parse_records
from epf.data.forecasts import connect, has_table

NOW = pd.Timestamp("2026-10-07 10:07:30", tz="UTC")



def _db(path):
    """A fresh market DB with the forecasts DB attached, as the live job opens it."""
    create_database(path).close()
    return connect(path)

def test_fetch_window_trailing_catchup_and_cap():
    start, end = iu.fetch_window(NOW, NOW - pd.Timedelta(minutes=5))
    assert start == pd.Timestamp("2026-10-07 08:52", tz="UTC")       # floor(now) - 75 min
    assert end == pd.Timestamp("2026-10-07 11:07", tz="UTC")
    two_days = NOW - pd.Timedelta(days=2)
    assert iu.fetch_window(NOW, two_days)[0] == two_days               # catch up after downtime
    assert iu.fetch_window(NOW, NOW - pd.Timedelta(days=30))[0] == \
        NOW.floor("min") - pd.Timedelta(days=iu.MAX_CATCHUP_DAYS)      # capped
    assert iu.fetch_window(NOW, None)[0] == start                      # empty tables


def _frames():
    ts = "2026-10-07T09:45:00"
    return {
        "ImbalancePrice": parse_records("ImbalancePrice", [
            {"TimeUTC": ts, "PriceArea": "DK1", "ImbalancePriceEUR": 80.0}]),
        "MfrrEnergyActivationMarket": parse_records("MfrrEnergyActivationMarket", [
            {"TimeUTC": ts, "PriceArea": "DK1", "TotalmFRRUpMW": 12.0}]),
        "PowerSystemRightNow": parse_records("PowerSystemRightNow", [
            {"Minutes1UTC": ts, "aFRR_ActivatedDK1": 3.0}]),
    }


def test_refresh_writes_and_backs_off_when_lock_is_busy(tmp_path, monkeypatch):
    db = tmp_path / "test.duckdb"
    create_database(db).close()
    monkeypatch.setattr(iu, "download_energinet", lambda *a, **k: _frames())
    monkeypatch.setattr(iu, "LOCK_TIMEOUT_SEC", 0.1)

    held, release = threading.Event(), threading.Event()

    def hold():
        with WRITE_LOCK:
            held.set()
            release.wait()

    t = threading.Thread(target=hold)
    t.start()
    held.wait()
    try:
        assert iu.refresh_balancing(NOW, db) is False                  # another writer holds it
    finally:
        release.set()
        t.join()
    assert iu._last_stored(db) is None                                 # nothing written

    assert iu.refresh_balancing(NOW, db) is True
    assert iu._last_stored(db) == pd.Timestamp("2026-10-07 09:45", tz="UTC")


class _StubModel:
    def predict(self, X):
        return X["a"].to_numpy() * 2.0


def test_predict_splices_tail_and_reports_feed_gap(tmp_path, monkeypatch):
    import scripts.imbalance_live as live
    idx = pd.date_range("2026-10-07 09:00", periods=4, freq="15min", tz="UTC")
    art = {n: tmp_path / f"{n}.parquet" for n in ("e2", "e1")}
    tails = {n: tmp_path / f"tail_{n}.parquet" for n in ("e2", "e1")}
    monkeypatch.setattr(live, "artifact_path", art.get)
    monkeypatch.setattr(live, "tail_path", tails.get)
    monkeypatch.setattr(live, "PREDICTION", tmp_path / "prediction.parquet")
    monkeypatch.setattr(live, "load", lambda n: (_StubModel(), {
        "features": ["a"], "trained_through": idx[0], "day": idx[0].floor("D")}))
    frame = lambda i: pd.DataFrame({"y": 1.0, "a": range(len(i))}, index=i, dtype=float)
    for n in art:
        frame(idx[:3]).to_parquet(art[n])
    tail = frame(idx[2:])                     # rebuilt row 3 + the new target quarter
    tail.loc[idx[2], "a"] = 7.0
    tail.to_parquet(tails["e2"])              # E1's tail missing: its feed gap

    out = live.predict(idx[3]).set_index("model")
    assert out.loc["e2", "status"] == "ok" and out.loc["e2", "y_pred"] == 2.0
    assert out.loc["e1", "status"] == "no_row"
    spliced = pd.read_parquet(art["e2"])
    assert list(spliced.index) == list(idx) and spliced.loc[idx[2], "a"] == 7.0
    assert not tails["e2"].exists()           # consumed


def test_fallback_chain_and_forecast_log(tmp_path):
    T = pd.Timestamp("2026-10-07 10:15", tz="UTC")
    ok = lambda m, y: {"model": m, "status": "ok", "y_pred": y, "y_q500": y + 1}
    pred = lambda *rows: pd.DataFrame([{"target_utc": T, **r} for r in rows])

    s = iu.serve(pred(ok("e2", 50.0), ok("e1", 40.0)), 30.0)
    assert (s["source"], s["status"], s["y_pred"]) == ("e2", "ok", 50.0)
    s = iu.serve(pred({"model": "e2", "status": "no_row"}, ok("e1", 40.0)), 30.0)
    assert (s["source"], s["status"], s["y_q500"]) == ("e1", "fallback: e2 no_row", 41.0)
    s = iu.serve(pred({"model": "e2", "status": "no_row"}, {"model": "e1", "status": "error: x"}), 30.0)
    assert (s["source"], s["y_pred"]) == ("spot", 30.0) and "e1 error: x" in s["status"]

    db = tmp_path / "test.duckdb"
    con = create_database(db)
    con.execute("INSERT INTO day_ahead_prices (timestamp_utc, region, price_eur_mwh) VALUES "
                "('2026-10-07 10:00:00+00', 'DK1', 30.0), ('2026-10-07 10:15:00+00', 'DK1', 31.0)")
    assert iu.spot_price(con, T) == 31.0
    assert iu.spot_price(con, T + pd.Timedelta(minutes=30)) == 31.0   # hourly-era hold
    con.close()

    rows = [ok("e2", 50.0), {"model": "e1", "status": "no_row"}, iu.serve(pred(ok("e2", 50.0)), 30.0)]
    iu.log_forecasts(rows, T, T - pd.Timedelta(minutes=15), db)
    rows[0]["y_pred"] = 99.0                                          # a re-run of the quarter
    iu.log_forecasts(rows, T, T, db)
    with connect(db) as con:
        got = dict(con.execute(f"SELECT model, y_pred FROM {iu.LOG_TABLE} WHERE region = 'DK1'").fetchall())
    assert got == {"e2": 50.0, "e1": None, "served": 50.0}            # first issue kept


def test_live_pit_map_calibrates_from_past_days_only(tmp_path):
    import numpy as np
    from epf.data.database import _insert_df
    con = _db(tmp_path / "test.duckdb")
    con.execute(iu.LOG_DDL)
    day = pd.Timestamp("2026-10-07", tz="UTC")

    def add_days(first, n, y):
        idx = pd.date_range(first, periods=96 * n, freq="15min", tz="UTC")
        log = pd.DataFrame(np.tile(iu.LEVELS * 100, (len(idx), 1)), columns=iu.QCOLS)  # grid 1..99
        log.insert(0, "timestamp_utc", idx)
        log["region"], log["model"], log["status"] = "DK1", "e2", "backtest"
        _insert_df(con, iu.LOG_TABLE, log, ["timestamp_utc", "region", "model"])
        _insert_df(con, "imbalance_prices", pd.DataFrame(
            {"timestamp_utc": idx, "region": "DK1", "imbalance_price_eur_mwh": y(len(idx))}),
            ["timestamp_utc", "region"])

    rng = np.random.default_rng(0)
    add_days(day - pd.Timedelta(days=10), 10, lambda n: rng.uniform(25, 75, n))
    assert iu.pit_map(con, "e2", day) is None                       # 10 < 14 days: raw grid
    add_days(day - pd.Timedelta(days=20), 10, lambda n: rng.uniform(25, 75, n))
    add_days(day, 1, lambda n: np.full(n, 99.0))                     # the day itself: must not count
    tau = iu.pit_map(con, "e2", day)
    # y sits in the grid's central half -> the grid is twice too wide -> 5 % read at ~27.5 %
    assert abs(tau[4] - 0.275) < 0.01 and abs(tau[94] - 0.725) < 0.01 and abs(tau[49] - 0.5) < 0.01

    served = {"source": "e2", "y_pred": 50.0, **dict(zip(iu.QCOLS, iu.LEVELS * 100))}
    out = iu.remap_served(con, served, day + pd.Timedelta(hours=10))
    assert abs(out["y_q050"] - 27.5) < 1.0 and out["y_pred"] == 50.0 and out["pit_day"] == day
    early = iu.remap_served(con, served, day + pd.Timedelta(minutes=10))  # before the rollover
    assert early["pit_day"] == day - pd.Timedelta(days=1)
    assert np.allclose(iu.pit_map(con, "e2", day), tau)              # stored, not recomputed
    assert iu.remap_served(con, {"source": "spot", "y_pred": 30.0}, day)["y_pred"] == 30.0
    con.close()


def test_dispatch_state_carries_resets_and_survives_gaps(tmp_path):
    import numpy as np
    from epf.battery import Battery
    from epf.data.database import _insert_df
    con = _db(tmp_path / "test.duckdb")
    day = pd.Timestamp("2026-10-07", tz="Europe/Copenhagen").tz_convert("UTC")   # 22:00 UTC
    q = pd.date_range(day, periods=192, freq="15min")                 # two local delivery days
    _insert_df(con, "day_ahead_prices", pd.DataFrame(
        {"timestamp_utc": q, "region": "DK1", "price_eur_mwh": np.tile(np.r_[np.full(48, 10.0), np.full(48, 200.0)], 2)}),
        ["timestamp_utc", "region"])
    h = pd.date_range(day - pd.Timedelta(days=1), periods=24, freq="h")             # an hourly-era day
    _insert_df(con, "day_ahead_prices", pd.DataFrame(
        {"timestamp_utc": h, "region": "DK1", "price_eur_mwh": np.arange(24.0)}), ["timestamp_utc", "region"])
    assert iu.day_spot(con, h[0], day).tolist() == list(np.repeat(np.arange(24.0), 4))   # held within its hour

    b = Battery()
    first = iu.dispatch(con, q[0], -50.0, "e2", q[0], b)      # cheap now, dear tonight: charge
    assert first["soc_before_mwh"] == 1.0 and first["budget_before_mwh"] == 2.0 and first["net_mw"] < 0
    assert iu.dispatch(con, q[0], 500.0, "e2", q[0], b) == first                  # decided once
    later = iu.dispatch(con, q[10], 10.0, "e1", q[10], b)                         # q1..q9 missed: idle
    assert later["soc_before_mwh"] == first["soc_after_mwh"]
    idle = iu.dispatch(con, q[11], None, "spot", q[11], b)
    assert idle["status"] == "idle: no forecast" and idle["net_mw"] == 0.0
    assert idle["soc_after_mwh"] == idle["soc_before_mwh"] == later["soc_after_mwh"]
    nxt = iu.dispatch(con, q[96], 10.0, "e2", q[96], b)                           # new local day
    assert nxt["soc_before_mwh"] == 1.0 and nxt["budget_before_mwh"] == 2.0
    con.close()


def test_scheduler_clock():
    from datetime import datetime, timezone
    import run
    t = lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
    assert run._next_quarter(t("2026-10-07 10:07:30")) == t("2026-10-07 10:15")
    assert run._next_quarter(t("2026-10-07 10:15:00")) == t("2026-10-07 10:30")    # strictly after
    assert run._next_quarter(t("2026-10-07 23:59:59")) == t("2026-10-08 00:00")
    assert run._fit_due(t("2026-10-07 00:45")) == t("2026-10-07 00:35")
    assert run._fit_due(t("2026-10-07 00:30")) == t("2026-10-06 00:35")            # 00:30 run: not yet
    assert run._fit_due(t("2026-10-07 00:35")) == t("2026-10-07 00:35")


def test_server_side_never_imports_the_model_stack():
    import subprocess
    import sys
    code = ("import sys, run, scripts.imbalance_update as u; "
            "u.run_predict; print([m for m in ('lightgbm', 'torch') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_drift_warns_on_regime_shift_and_poor_mae(tmp_path, monkeypatch):
    import json
    import numpy as np
    from epf.data.database import _insert_df
    monkeypatch.setattr(iu, "LIVE_DIR", tmp_path)
    (tmp_path / "e2.json").write_text(json.dumps({"shares": {"down": 0.5, "at": 0.2, "up": 0.3}}))
    con = _db(tmp_path / "test.duckdb")
    day = pd.Timestamp("2026-10-07", tz="UTC")
    idx = pd.date_range(day - pd.Timedelta(days=7), day, freq="15min", inclusive="left")
    n = len(idx)                                    # 672: down 30 % / at 20 % / up 50 % -> +20 pp up
    nd, na = int(0.3 * n), int(0.2 * n)
    spread = np.r_[np.full(nd, -10.0), np.zeros(na), np.full(n - nd - na, 10.0)]
    _insert_df(con, "imbalance_prices", pd.DataFrame({"timestamp_utc": idx, "region": "DK1",
               "spot_price_eur_mwh": 50.0, "imbalance_price_eur_mwh": 50.0 + spread}),
               ["timestamp_utc", "region"])
    con.execute(iu.LOG_DDL)
    log = pd.DataFrame({"timestamp_utc": idx, "region": "DK1", "model": "served", "source": "e2", "status": "ok",
                        "y_pred": 50.0 + spread + 60.0})                  # MAE 60 = 1.4x backtest
    log[iu.QCOLS] = np.linspace(-100, 300, 99)
    _insert_df(con, iu.LOG_TABLE, log, ["timestamp_utc", "region", "model"])

    r = iu.check_drift(con, day)
    assert r["n_quarters"] == n and r["n_served"] == n
    assert abs(r["share_up"] - 0.5) < 0.01 and abs(r["max_share_diff_pp"] - 20) < 1
    assert r["status"].startswith("warn: ") and "up +20" in r["status"] and "MAE 60.0" in r["status"]
    assert iu.check_drift(con, day)["status"] == r["status"]          # stored once
    assert iu.check_drift(con, day + pd.Timedelta(days=30))["n_quarters"] == 0   # no data: no warning
    con.close()


def test_refresh_future_known_reports_tomorrow_dk1_coverage(tmp_path, monkeypatch):
    """The afternoon top-up says whether every future-known input covers tomorrow's DK1
    day (run.py retries if not). Prices alone are not enough: the imbalance features
    drop a quarter without the wind/solar forecast, the one published latest."""
    import scripts.daily_update as du
    from epf.battery import delivery_day
    db = tmp_path / "test.duckdb"
    create_database(db).close()
    monkeypatch.setattr(du, "DB_PATH", db)
    monkeypatch.setattr(du, "load_api_token", lambda: "x")
    monkeypatch.setattr(du, "add_entsoe_reports", lambda *a, **k: 0)
    day, end = delivery_day(pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1))
    quarters = pd.date_range(day, end, freq="15min", inclusive="left")
    hours = pd.date_range(day, end, freq="h", inclusive="left")
    with duckdb.connect(str(db)) as con:
        con.executemany("INSERT INTO day_ahead_prices VALUES (?, 'DK1', 50.0)", [[t] for t in quarters])
        con.executemany("INSERT INTO day_ahead_load_forecast VALUES (?, 'DK1', 3000.0)", [[t] for t in hours])
        con.executemany("INSERT INTO day_ahead_solar_wind VALUES (?, 'DK1', 0, 500, 900)",
                        [[t] for t in quarters[:-4]])
    assert not du.refresh_future_known()
    with duckdb.connect(str(db)) as con:
        con.executemany("INSERT INTO day_ahead_solar_wind VALUES (?, 'DK1', 0, 500, 900)",
                        [[t] for t in quarters[-4:]])
    assert du.refresh_future_known()


def test_entsoe_connection_error_masks_token(monkeypatch):
    import requests
    import epf.data.entsoe as e

    def boom(*a, **k):
        raise requests.ConnectionError("Max retries exceeded with url: /api?securityToken=SECRET123")
    monkeypatch.setattr(e._session, "get", boom)
    with pytest.raises(requests.RequestException) as info:
        e._request_with_retry({}, "SECRET123")
    assert "SECRET123" not in str(info.value)


def test_migration_moves_live_tables_with_region_once(tmp_path):
    db = tmp_path / "test.duckdb"
    create_database(db).close()
    with duckdb.connect(str(db)) as con:                 # the layout before the forecasts DB
        con.execute("""CREATE TABLE battery_dispatch (timestamp_utc TIMESTAMPTZ PRIMARY KEY,
            issued_utc TIMESTAMPTZ, source VARCHAR, status VARCHAR, forecast DOUBLE,
            charge_mw DOUBLE, discharge_mw DOUBLE, net_mw DOUBLE, soc_before_mwh DOUBLE,
            soc_after_mwh DOUBLE, budget_before_mwh DOUBLE, budget_after_mwh DOUBLE)""")
        con.execute("INSERT INTO battery_dispatch (timestamp_utc, status, net_mw) VALUES "
                    "('2026-10-07 10:00:00+00', 'ok', 1.0), ('2026-10-07 10:15:00+00', 'ok', -1.0)")
    iu.migrate_live_tables(db)
    with connect(db) as con:
        assert not has_table(con, "battery_dispatch")
        rows = con.execute(f"SELECT region, net_mw FROM {iu.DISPATCH_TABLE} ORDER BY timestamp_utc").fetchall()
    assert rows == [(iu.REGION, 1.0), (iu.REGION, -1.0)]
    iu.migrate_live_tables(db)                            # a second boot: nothing to move
    with connect(db) as con:
        assert con.execute(f"SELECT count(*) FROM {iu.DISPATCH_TABLE}").fetchone()[0] == 2
