"""The view's spine must carry hours with no published price yet.

Without them the artifact stops at the last settled hour and a day-ahead forecast
has nothing to predict on. tmp_path DB only — NEVER data/database/.
"""

import duckdb
import pytest

from epf.data.database import create_database
from epf.features.feature_view import ViewSpec, build_feature_view, view_name


def _t(hour: int) -> str:
    return f"2024-01-01 {hour:02d}:00:00+00"


SPEC = ViewSpec(
    region="DK1", holiday_country="DK", local_tz="Europe/Copenhagen",
    load_forecast_zones=("DK1",), res_forecast_zones=(), weather_zones=("DK1",),
    generation={}, flow_neighbors=(), sched_neighbors=(), ntc_neighbors=(),
)


@pytest.fixture
def wx_config(tmp_path):
    path = tmp_path / "weather_config.yaml"
    path.write_text(
        "regions:\n"
        "  DK1:\n"
        "    - {name: p1, lat: 55.0, lon: 8.0, variables: [temperature_2m]}\n"
    )
    return path


@pytest.fixture
def db(tmp_path):
    """Prices settle through 01:00; the day-ahead load forecast already covers 03:00."""
    path = tmp_path / "operational.duckdb"
    con = create_database(path)
    con.executemany("INSERT INTO day_ahead_prices VALUES (?, 'DK1', ?)",
                    [(_t(0), 50.0), (_t(1), 60.0)])
    con.executemany("INSERT INTO day_ahead_load_forecast VALUES (?, 'DK1', ?)",
                    [(_t(h), 2400.0 + h) for h in range(4)])
    con.close()
    return path


def test_spine_carries_unpriced_future_hours(db, wx_config):
    assert build_feature_view(SPEC, db_path=db, weather_config=wx_config) == 4

    con = duckdb.connect(str(db), read_only=True)
    df = con.execute(
        f"SELECT * FROM {view_name('DK1')} ORDER BY timestamp_utc").df()
    con.close()

    assert df["price_eur_mwh"].notna().tolist() == [True, True, False, False]
    # The future rows still carry their day-ahead features — otherwise the
    # artifact's no-NaN gate would drop the very rows we want to forecast.
    assert df["load_forecast_mw_dk1"].iloc[-1] == 2403.0


def test_no_future_rows_when_nothing_outruns_the_price(db, wx_config):
    """No load-forecast hours past the last price -> the priced spine, nothing added."""
    con = duckdb.connect(str(db))
    con.execute("DELETE FROM day_ahead_load_forecast WHERE timestamp_utc > ?", [_t(1)])
    con.close()

    assert build_feature_view(SPEC, db_path=db, weather_config=wx_config) == 2


def test_a_neighbour_zone_can_supply_the_future_hours(db, wx_config):
    """Publication times differ per TSO: if the target zone's own load forecast
    lags its published price (observed for DK1), a configured neighbour still
    extends the spine. Completeness stays the no-NaN gate's job."""
    import dataclasses

    con = duckdb.connect(str(db))
    # DK1 itself stops at the last priced hour; DK2 already covers 02:00/03:00.
    con.execute("DELETE FROM day_ahead_load_forecast WHERE timestamp_utc > ?", [_t(1)])
    con.executemany("INSERT INTO day_ahead_load_forecast VALUES (?, 'DK2', ?)",
                    [(_t(h), 1200.0) for h in range(4)])
    con.close()

    spec = dataclasses.replace(SPEC, load_forecast_zones=("DK1", "DK2"))
    assert build_feature_view(spec, db_path=db, weather_config=wx_config) == 4


def test_retry_downloads_only_what_is_short_and_reforecasts_only_on_new_hours(monkeypatch, tmp_path):
    """The second attempt maps each lagging column to its own feed (not a full
    download), and re-runs the models only when the artifact reaches further."""
    import pandas as pd
    from epf.live import daily as du

    reports, weather, fuel = du.sources_for(
        ["load_forecast_mw_de_lu", "load_forecast_mw_dk2", "gen_dk1_fossil_gas_lag_48",
         "net_flow_no2_lag_72", "load_actual_mw_lag_48", "wx_fc_temperature_2m_dk1_aarhus"], "dk1")
    assert reports == {"day_ahead_load_forecast": {"DE_LU", "DK2"},
                       "generation_by_type": {"DK1"},
                       "physical_flows": {"DK1", "NO2"},
                       "total_load": {"DK1"}}
    assert weather and not fuel

    idx = pd.date_range("2026-09-24", periods=72, freq="h", tz="UTC")
    art = tmp_path / "features_dk1_hourly.parquet"
    y = pd.Series(50.0, index=idx, name="price_eur_mwh")
    y.iloc[-30:-24] = float("nan")                       # first run: 6 forward hours
    y.to_frame().to_parquet(art)

    ran, fetched = [], []
    monkeypatch.setattr(du, "FEATURES_DIR", tmp_path)
    monkeypatch.setattr(du, "missing_inputs", lambda _: ["load_forecast_mw_dk1"])
    monkeypatch.setattr(du, "refresh_sources", lambda *a: fetched.append(a))
    monkeypatch.setattr(du, "run_models", lambda m, r: ran.append(m))
    monkeypatch.setattr(du, "report_freshness", lambda *a, **k: [])

    def rebuild(tail_nan):
        def _rebuild(_):
            z = y.copy()
            z.iloc[-tail_nan:] = float("nan")
            z.to_frame().to_parquet(art)
            return art, tail_nan
        return _rebuild

    monkeypatch.setattr(du, "rebuild_artifact", rebuild(24))   # the feed arrived
    assert du.retry_missing(models=["lear"]) and ran == [["lear"]]
    assert fetched == [({"day_ahead_load_forecast": {"DK1"}}, False, False)]

    monkeypatch.setattr(du, "rebuild_artifact", rebuild(24))   # still the same reach
    assert not du.retry_missing(models=["lear"]) and ran == [["lear"]]

    monkeypatch.setattr(du, "missing_inputs", lambda _: [])    # nothing short: no download
    assert not du.retry_missing() and len(fetched) == 2

    # Degraded first run (DE_LU dropped, full reach): the feed arriving re-forecasts
    # at the same reach; still missing does not.
    def rebuild_dropping(dropped):
        def _rebuild(_):
            z = y.copy()
            z.iloc[-24:] = float("nan")
            f = z.to_frame()
            f.attrs["forward_dropped"] = dropped
            f.to_parquet(art)
            return art, 24
        return _rebuild

    monkeypatch.setattr(du, "missing_inputs", lambda _: ["load_forecast_mw_de_lu"])
    rebuild_dropping(["load_forecast_mw_de_lu"])(None)         # the degraded first run
    monkeypatch.setattr(du, "rebuild_artifact", rebuild_dropping(["load_forecast_mw_de_lu"]))
    assert not du.retry_missing(models=["lear"]) and len(ran) == 1
    monkeypatch.setattr(du, "rebuild_artifact", rebuild_dropping([]))
    assert du.retry_missing(models=["lear"]) and len(ran) == 2


def test_a_hung_model_is_aborted_with_its_stack_and_the_chain_continues(monkeypatch, capfd, caplog):
    import subprocess
    import sys
    from epf.live import daily as du

    real_popen = subprocess.Popen
    started, stored = [], []

    def fake_popen(cmd, **kw):
        name = cmd[cmd.index("--model") + 1]
        started.append(name)
        code = "import time; time.sleep(60)" if name == "ddnn" else "pass"
        return real_popen([sys.executable, "-c", code], **kw)

    monkeypatch.setattr(du, "MODEL_TIMEOUT_SEC", 1)
    monkeypatch.setattr(du.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(du, "store_runs", lambda: stored.append(True))

    du.run_models(["ddnn", "lear"], [])

    assert started == ["ddnn", "lear"] and stored == [True]
    assert "Current thread" in capfd.readouterr().err        # faulthandler's dump
    assert "ddnn timed out" in caplog.text


def test_cli_model_choice_wins_in_every_mode(monkeypatch, tmp_path):
    """--models reaches the model runs whether or not the job downloads first, and
    --skip-download never downloads. EPF_DAILY_MODELS is only the default."""
    from epf.live import daily as du

    calls = []
    monkeypatch.setattr(du, "DB_PATH", tmp_path / "energy.duckdb")   # main applies the schema
    monkeypatch.setenv("EPF_DAILY_MODELS", "ddnn")
    monkeypatch.setattr(du, "refresh_database", lambda *a: calls.append("download"))
    monkeypatch.setattr(du, "rebuild_artifact", lambda _: (None, 24))
    monkeypatch.setattr(du, "missing_inputs", lambda _: [])
    monkeypatch.setattr(du.subprocess, "run",
                        lambda cmd, **k: calls.append(cmd[cmd.index("--model") + 1])
                        or type("P", (), {"returncode": 0})())
    monkeypatch.setattr(du, "store_runs", lambda: None)

    assert du.main(["--skip-download", "--models", "lear"]) == 0
    assert calls == ["lear"]
    assert du.main(["--models", "lear"]) == 0 and calls == ["lear", "download", "lear"]
    assert du.main(["--skip-download"]) == 0 and calls[-1] == "ddnn"   # env default
