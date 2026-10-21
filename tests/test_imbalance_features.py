"""15-minute imbalance artifact: quarter spreading, the T−h leakage profile, and
the live tail — synthetic tmp_path DB only."""

import numpy as np
import pandas as pd
import pytest

from epf.data.database import insert_df, create_database
from epf.features.imbalance import ImbalanceConfig, build_imbalance_frame, to_quarters, \
    update_imbalance_artifact
from epf.features.validation import assert_lead_time_admissible

CFG = """\
region: DK1
holiday_country: DK
local_tz: Europe/Copenhagen
start: "2025-03-01T00:00:00Z"
output_path: {out}
target_col: imbalance_price_eur_mwh
lead_time_min: 60
regime_breaks: {{post: "2025-03-10"}}
realized:
  imbalance_prices:
    publication_delay_min: 60
    lags_q: [9, 96]
    columns: [imbalance_price_eur_mwh, satisfied_demand_mw]
future_known:
  day_ahead_prices: {{price_eur_mwh: da_price_eur_mwh}}
"""


def test_to_quarters_holds_hourly_but_never_invents_quarters():
    s = pd.Series([10.0, 20.0, 21.0, 23.0],  # 00:00 hourly; 01:xx quarterly, 01:30 missing
                  index=pd.to_datetime(["2025-01-01 00:00", "2025-01-01 01:00",
                                        "2025-01-01 01:15", "2025-01-01 01:45"], utc=True))
    grid = pd.date_range("2025-01-01", periods=12, freq="15min", tz="UTC")
    q = to_quarters(s, grid)
    assert q.iloc[:4].tolist() == [10.0] * 4                      # hourly held across its hour
    assert q.iloc[4:8].tolist()[:2] == [20.0, 21.0] and np.isnan(q.iloc[6])
    assert q.iloc[7] == 23.0
    assert q.iloc[8:].isna().all()                                 # nothing past the source


def test_lead_time_profile():
    assert_lead_time_admissible({"imb": (60, [9, 96])}, lead_time_min=60)
    with pytest.raises(AssertionError, match="imb"):
        assert_lead_time_admissible({"imb": (60, [8, 96])}, lead_time_min=60)
    # A source published before its quarter closes (mFRR activation, E1): delay < 0.
    assert_lead_time_admissible({"act": (-15, [1])}, lead_time_min=15)
    with pytest.raises(AssertionError, match="act"):
        assert_lead_time_admissible({"act": (-10, [1])}, lead_time_min=15)


@pytest.fixture
def setup(tmp_path):
    db = tmp_path / "t.duckdb"
    con = create_database(db)
    q = pd.date_range("2025-03-01", "2025-03-15 23:45", freq="15min", tz="UTC")
    rng = np.random.default_rng(0)
    insert_df(con, "imbalance_prices", pd.DataFrame({
        "timestamp_utc": q, "region": "DK1",
        "imbalance_price_eur_mwh": rng.normal(80, 30, len(q)),
        "satisfied_demand_mw": rng.normal(0, 50, len(q))}), ["timestamp_utc", "region"])
    h = pd.date_range("2025-03-01", "2025-03-16 23:00", freq="h", tz="UTC")  # one day ahead
    insert_df(con, "day_ahead_prices", pd.DataFrame({
        "timestamp_utc": h, "region": "DK1", "price_eur_mwh": np.arange(len(h), dtype=float)}),
        ["timestamp_utc", "region"])
    con.close()
    path = tmp_path / "cfg.yaml"
    path.write_text(CFG.format(out=tmp_path / "a.parquet"))
    return ImbalanceConfig.from_yaml(path), db, q[-1]


def test_future_quarters_are_exactly_the_published_horizon(setup):
    cfg, db, last = setup
    df = build_imbalance_frame(cfg, db)
    future = df.index[df["imbalance_price_eur_mwh"].isna()]
    # h = 60 + delay 60 + the quarter itself: lag 9 reaches 9 quarters past the last price.
    assert list(future) == list(pd.date_range(last + pd.Timedelta("15min"), periods=9, freq="15min"))
    assert df.attrs["lead_time_min"] == 60
    assert df.loc[df.index < "2025-03-10", "post"].eq(0).all() and df["post"].iloc[-1] == 1


def test_one_table_split_into_delay_groups(setup, tmp_path):
    _, db, last = setup
    two = CFG.replace("""  imbalance_prices:
    publication_delay_min: 60
    lags_q: [9, 96]
    columns: [imbalance_price_eur_mwh, satisfied_demand_mw]""", """  price:
    table: imbalance_prices
    publication_delay_min: 30
    lags_q: [7, 96]
    columns: [imbalance_price_eur_mwh]
  state:
    table: imbalance_prices
    publication_delay_min: 15
    lags_q: [6, 96]
    columns: [satisfied_demand_mw]""")
    path = tmp_path / "two.yaml"
    path.write_text(two.format(out=tmp_path / "b.parquet"))
    df = build_imbalance_frame(ImbalanceConfig.from_yaml(path), db)
    assert {"imbalance_price_eur_mwh_lag_7q", "satisfied_demand_mw_lag_6q"} <= set(df.columns)
    # The horizon is set by the slowest group's first lag reaching past the data: 6.
    assert df.index[-1] == last + 6 * pd.Timedelta("15min")
    assert df.attrs["publication_delay_min"] == {"price": 30, "state": 15}
    with pytest.raises(AssertionError, match="price"):   # 6 < first admissible price lag
        path.write_text(two.replace("lags_q: [7, 96]", "lags_q: [6, 96]").format(out=tmp_path / "b.parquet"))
        build_imbalance_frame(ImbalanceConfig.from_yaml(path), db)


def test_second_region_source_reads_its_own_rows(setup, tmp_path):
    _, db, last = setup
    import duckdb
    with duckdb.connect(str(db)) as con:
        q = pd.date_range(pd.Timestamp("2025-03-01", tz="UTC"), last, freq="15min")
        insert_df(con, "imbalance_prices", pd.DataFrame({
            "timestamp_utc": q, "region": "DK2",
            "imbalance_price_eur_mwh": np.arange(len(q), dtype=float)}), ["timestamp_utc", "region"])
    path = tmp_path / "dk2.yaml"
    path.write_text(CFG.replace("future_known:", """  price_dk2:
    table: imbalance_prices
    region: DK2
    publication_delay_min: 60
    lags_q: [9]
    columns: [imbalance_price_eur_mwh]
future_known:""").format(out=tmp_path / "c.parquet"))
    df = build_imbalance_frame(ImbalanceConfig.from_yaml(path), db)
    lag = df["imbalance_price_eur_mwh_dk2_lag_9q"]
    expected = pd.Series(np.arange(len(q), dtype=float), index=q).shift(9, freq="15min")
    assert (lag == expected.reindex(lag.index)).all()          # DK2's rows, not DK1's
    assert "imbalance_price_eur_mwh_lag_9q" in df.columns       # DK1's own lag untouched


def test_tail_rebuild_matches_full_build(setup):
    cfg, db, _ = setup
    full = build_imbalance_frame(cfg, db)
    cfg.output_path.parent.mkdir(exist_ok=True)
    full.iloc[:-500].to_parquet(cfg.output_path)                 # a stale artifact
    spliced = update_imbalance_artifact(cfg, db, tail_days=1)
    pd.testing.assert_frame_equal(spliced, full, check_freq=False)
    since = full.index[-200]                                     # the live job's since is never on the grid
    pd.testing.assert_frame_equal(build_imbalance_frame(cfg, db, since=since + pd.Timedelta(seconds=20)),
                                  build_imbalance_frame(cfg, db, since=since), check_freq=False)


def test_benchmarks_read_the_admissible_columns():
    from epf.evaluation.benchmarks import DASpotBenchmark, PersistenceBenchmark
    from epf.models.base import ModelConfig
    X = pd.DataFrame({"da_price_eur_mwh": [1.0, 2.0],
                      "imbalance_price_eur_mwh_lag_96q": [5.0, 6.0],
                      "imbalance_price_eur_mwh_lag_9q": [7.0, 8.0]})
    assert DASpotBenchmark().predict(X).y_pred.tolist() == [1.0, 2.0]
    cfg = ModelConfig(name="persistence", target_col="imbalance_price_eur_mwh")
    assert PersistenceBenchmark(cfg).predict(X).y_pred.tolist() == [7.0, 8.0]   # newest lag, not first listed


def test_runner_uses_the_configured_benchmark_and_records_h():
    from epf.evaluation.benchmarks import DASpotBenchmark
    from epf.evaluation.runner import run_evaluation
    from epf.evaluation.splits import WalkForwardConfig
    from epf.models.base import Forecast
    idx = pd.date_range("2025-01-01", periods=96 * 20, freq="15min", tz="UTC")
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"y": rng.normal(80, 20, len(idx)),
                       "da_price_eur_mwh": rng.normal(80, 5, len(idx))}, index=idx)
    df.attrs["lead_time_min"] = 60

    class Mean:
        name = "mean"
        def fit(self, X, y): self.m = y.mean(); return self
        def predict(self, X): return Forecast(np.full(len(X), self.m))

    wf = WalkForwardConfig(train_start=idx[0], test_start=idx[96 * 15], test_end=idx[-1],
                           recalibration_step_hours=24, min_train_hours=10)
    res = run_evaluation(df, Mean(), wf, target_col="y", metadata_cols=(),
                         benchmark=DASpotBenchmark())
    f = res.forecasts
    assert (f["y_naive"] == df.loc[f.index, "da_price_eur_mwh"]).all()
    assert res.info == {"benchmark": "da_spot", "lead_time_min": 60}


def test_per_day_families_refused_on_a_lead_time_artifact(tmp_path):
    from epf.evaluation.orchestrate import run_from_config
    idx = pd.date_range("2025-01-01", periods=96 * 3, freq="15min", tz="UTC")
    df = pd.DataFrame({"y": 1.0, "x": 1.0}, index=idx)
    df.attrs["lead_time_min"] = 60
    df.to_parquet(tmp_path / "a.parquet")
    cfg = {"artifact": {"path": str(tmp_path / "a.parquet"), "target_col": "y"},
           "walk_forward": {"train_start": "2025-01-01", "test_start": "2025-01-02",
                            "test_end": "2025-01-03", "recalibration_step_hours": 24},
           "model": {"name": "ddnn"}, "output": {"root": str(tmp_path)}}
    with pytest.raises(ValueError, match="per-day"):
        run_from_config(cfg)


def test_realtime_window_sees_only_minutes_published_by_t_minus_h():
    from epf.features.imbalance import RealtimeSource, realtime_windows
    m = pd.date_range("2025-03-01 10:00", "2025-03-01 12:00", freq="1min", tz="UTC")
    raw = pd.DataFrame({"x": np.arange(len(m), dtype=float)}, index=m)
    src = RealtimeSource(publication_delay_min=2, windows_min=(5,), columns=("x",))
    grid = pd.DatetimeIndex([pd.Timestamp("2025-03-01 11:00", tz="UTC")])
    out = realtime_windows(raw, src, grid, lead_time_min=15)
    # Issued 10:45; minute m is out at m + 1 + 2 -> last visible 10:42; window 10:38..10:42.
    expected = raw.loc["2025-03-01 10:38":"2025-03-01 10:42", "x"].mean()
    assert out["x_rt5m"].iloc[0] == expected
    raw.loc["2025-03-01 10:43":, "x"] = 1e9                    # later minutes cannot leak
    assert realtime_windows(raw, src, grid, 15)["x_rt5m"].iloc[0] == expected
