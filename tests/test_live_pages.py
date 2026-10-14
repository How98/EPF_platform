"""The Balancing & battery pages render on the live tables, and revenue is DT * net MW * price."""

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import epf.ui
from epf.data.forecasts import connect
from scripts.imbalance_update import DISPATCH_DDL, DRIFT_DDL, LOG_DDL

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))  # `from shell import` in the pages

T0 = pd.Timestamp("2026-10-07 10:00", tz="UTC")


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "live.duckdb"
    q = [T0 + pd.Timedelta(minutes=15 * i) for i in range(3)]
    with connect(path) as con:
        con.execute(LOG_DDL)
        con.execute(DISPATCH_DDL)
        con.execute(DRIFT_DDL)
        con.execute("""CREATE TABLE imbalance_prices (timestamp_utc TIMESTAMPTZ, region VARCHAR,
            imbalance_price_eur_mwh DOUBLE, spot_price_eur_mwh DOUBLE)""")
        # The third quarter is not settled yet: no realised price.
        con.executemany("INSERT INTO imbalance_prices VALUES (?, 'DK1', ?, 50)",
                        [[q[0], 100.0], [q[1], 40.0]])
        con.executemany("""INSERT INTO fc.imbalance_forecasts (timestamp_utc, region, model, source,
            status, y_pred, y_q050, y_q250, y_q750, y_q950)
            VALUES (?, 'DK1', 'served', ?, ?, ?, 0, 30, 90, 200)""",
            [[q[0], "e2", "ok", 80.0], [q[1], "e1", "fallback: e2 no_row", 60.0], [q[2], "e2", "ok", 70.0]])
        con.executemany("""INSERT INTO fc.battery_dispatch (timestamp_utc, region, status, net_mw,
            charge_mw, discharge_mw, soc_after_mwh, budget_after_mwh)
            VALUES (?, 'DK1', ?, ?, ?, ?, 1, 1.5)""",
            [[q[0], "ok", 1.0, 0, 1.0], [q[1], "ok", -1.0, 1.0, 0], [q[2], "idle: no forecast", 0, 0, 0]])
    monkeypatch.setattr(epf.ui, "DB_PATH", path)


def _run(page: str) -> AppTest:
    at = AppTest.from_file(f"../app/views/{page}.py", default_timeout=60)
    at.session_state["ctx_day"] = dt.date(2026, 10, 7)
    return at.run()


def test_battery_revenue_settles_on_realised_price(db):
    at = _run("battery")
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Revenue"] == "15.00 €"          # 0.25 h * (1 MW * 100 - 1 MW * 40)
    assert metrics["Idle quarters"] == "1"


def test_imbalance_page_scores_the_served_forecast(db):
    at = _run("imbalance")
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["MAE"] == "20.00"                 # |100 - 80|, |40 - 60|
    assert metrics["90 % band coverage"] == "100%"
    assert any("1 quarter(s) on a fallback" in w.value for w in at.warning)
