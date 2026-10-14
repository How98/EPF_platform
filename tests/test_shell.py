"""The app shell's two breakable bits: the delivery-day window and URL-seeded state.

`app/` is not an installable package (Streamlit puts the entrypoint's directory on
sys.path at runtime), so the path is added here the same way.
"""

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import shell  # noqa: E402
from shell import Context  # noqa: E402


def _ctx(day: dt.date, tz_label: str = "CET") -> shell.Context:
    return shell.Context(zone="DK1", day=day, tz_label=tz_label)


def test_delivery_day_is_local_midnight_to_local_midnight():
    """A delivery day is a market-time day, not 24 h off UTC midnight."""
    start, end = _ctx(dt.date(2026, 1, 15)).window_utc()
    assert start == pd.Timestamp("2026-01-14 23:00", tz="UTC")  # CET = UTC+1
    assert end == pd.Timestamp("2026-01-15 23:00", tz="UTC")
    assert (end - start) == pd.Timedelta(hours=24)


@pytest.mark.parametrize("day, hours", [
    (dt.date(2026, 3, 29), 23),   # CET -> CEST, the short day
    (dt.date(2026, 10, 25), 25),  # CEST -> CET, the long day
    (dt.date(2026, 6, 15), 24),
])
def test_dst_days_are_23_or_25_hours(day, hours):
    """The two days a year a fixed 24 h offset would clip or overrun the window."""
    start, end = _ctx(day).window_utc()
    assert (end - start) == pd.Timedelta(hours=hours)


def test_native_resolution_leaves_the_frame_alone():
    idx = pd.date_range("2026-01-15 00:00", periods=8, freq="15min", tz="UTC")
    df = pd.DataFrame({"price": range(8)}, index=idx)
    assert _ctx(dt.date(2026, 1, 15)).resample(df).equals(df)


def test_hourly_mean_matches_the_artifact_reduction():
    """The feature artifact's target is the hourly *mean* of the MTUs, not the :00
    snapshot. A chart claiming 'hourly' must agree with it."""
    idx = pd.date_range("2026-01-15 00:00", periods=8, freq="15min", tz="UTC")
    df = pd.DataFrame({"price": [10, 20, 30, 40, 1, 2, 3, 4]}, index=idx)
    ctx = Context(zone="DK1", day=dt.date(2026, 1, 15), tz_label="CET",
                  resolution="Hourly mean")

    out = ctx.resample(df)
    assert len(out) == 2
    assert list(out["price"]) == [25.0, 2.5]  # means, not the 10 and 1 of a :00 snapshot


def test_resampling_an_empty_frame_does_not_raise():
    """Every page calls resample before knowing whether the query returned rows."""
    ctx = Context(zone="DK1", day=dt.date(2026, 1, 15), tz_label="CET",
                  resolution="Hourly mean")
    assert ctx.resample(pd.DataFrame()).empty


def test_display_conversion_drops_the_offset():
    """Vega re-reads a tz-aware timestamp in the viewer's browser timezone, which
    would undo the conversion — so the offset must be gone, not just applied."""
    idx = pd.date_range("2026-01-15 00:00", periods=3, freq="h", tz="UTC")
    out = shell.to_display(idx, shell.MARKET_TZ)
    assert out.tz is None
    assert out[0] == pd.Timestamp("2026-01-15 01:00")


def test_junk_in_the_url_falls_back_to_the_default(monkeypatch):
    """A pasted or hand-edited URL must not take the page down."""
    state, params = {}, {"ctx_day": "not-a-date"}
    monkeypatch.setattr(shell.st, "session_state", state)
    monkeypatch.setattr(shell.st, "query_params", params)

    shell._seed("ctx_day", dt.date(2026, 1, 1), dt.date.fromisoformat)
    assert state["ctx_day"] == dt.date(2026, 1, 1)

    params["ctx_zone"] = "DK2"
    shell._seed("ctx_zone", "DK1")
    assert state["ctx_zone"] == "DK2"  # a valid param is still honoured


def _router_pages(monkeypatch, readonly: bool) -> dict[str, list[str]]:
    """Run app/Home.py with st.Page/st.navigation stubbed, and return what it built.

    Stubs rather than AppTest: AppTest renders the *selected* page and gives no
    handle on the navigation itself, which is the thing under test here.
    """
    import runpy
    import types

    import epf
    import streamlit as st

    monkeypatch.setattr(epf, "READONLY", readonly)
    monkeypatch.setattr(st, "set_page_config", lambda **k: None)
    monkeypatch.setattr(st, "Page", lambda page, **k: types.SimpleNamespace(page=page, **k))
    captured: dict = {}
    monkeypatch.setattr(st, "navigation", lambda pages, **k: (
        captured.update(pages), types.SimpleNamespace(run=lambda: None))[1])

    root = Path(__file__).resolve().parents[1]
    runpy.run_path(str(root / "app" / "Home.py"), run_name="__main__")
    return {section: [p.title for p in ps] for section, ps in captured.items()}


def test_router_omits_operations_in_a_readonly_deployment(monkeypatch):
    """A public visitor is not shown a door that is locked: the section is not
    built at all, rather than listed and then refusing."""
    assert "Operations" not in _router_pages(monkeypatch, readonly=True)


def test_router_offers_operations_when_writable(monkeypatch):
    assert _router_pages(monkeypatch, readonly=False)["Operations"] == [
        "Data Manager", "Run a forecast", "Hyperparameters"]


def test_market_data_covers_every_entsoe_domain(monkeypatch):
    """The grouping is what has to survive: the battery views land under Balancing."""
    assert _router_pages(monkeypatch, readonly=True)["Market data"] == [
        "Prices", "Load", "Generation", "Transmission", "Balancing", "Weather"]


def _store_run(tmp_path, model, day, frame, region="DK1"):
    """Write a run folder as operational_forecast does and store it as the daily job does."""
    import yaml
    from epf.data.forecasts import connect, ingest_dir
    run = tmp_path / "op" / f"{model}_{day:%Y%m%d}"
    run.mkdir(parents=True)
    frame.rename_axis("timestamp_utc").to_parquet(run / "forecasts.parquet")
    (run / "metadata.yaml").write_text(yaml.safe_dump(
        {"model_name": model, "run_id": f"{day:%Y%m%d}", "region": region}))
    with connect(tmp_path / "t.duckdb") as con:
        assert ingest_dir(con, tmp_path / "op") == [run.name]
    assert not run.exists()


def test_local_day_keeps_its_first_hours_after_the_next_run(tmp_path):
    """A daily run covers [UTC midnight - 1 day, its delivery day's last hour], so the
    next run lacks a CEST day's 00:00-01:00 (22:00-23:00 UTC the day before). Each
    hour must come from the first run that published it."""
    from epf.data.forecasts import connect, latest_da_forecast

    day = dt.date(2026, 10, 14)
    for run_day, value in ((day, 60.0), (day + dt.timedelta(days=1), 70.0)):
        idx = pd.date_range(pd.Timestamp(run_day, tz="UTC") - pd.Timedelta(days=1),
                            pd.Timestamp(run_day, tz="UTC") + pd.Timedelta(hours=21), freq="h")
        _store_run(tmp_path, "lear", run_day, pd.DataFrame({"y_pred": value}, index=idx))

    start = pd.Timestamp(day, tz=shell.MARKET_TZ).tz_convert("UTC")
    with connect(tmp_path / "t.duckdb") as con:
        fc = latest_da_forecast(con, "DK1", ("lear",), start, start + pd.Timedelta(hours=24))
    assert len(fc) == 24
    assert (fc["y_pred"] == 60.0).all()  # as published before the auction, not re-run


@pytest.mark.parametrize("kind, options, default, expected", [
    # the zones are the series -> the context bar's zone wins
    ("region", ["DK1", "DK2", "DE_LU"], None, ["DK1"]),
    # the zone is absent from this table -> fall back, still exactly one
    ("region", ["DE_LU", "NL"], None, ["DE_LU"]),
    # columns/dimensions -> the domain's named opener
    ("column", ["solar", "wind_onshore", "wind_offshore"], "wind_onshore", ["wind_onshore"]),
    ("dimension", ["ttf_gas", "eua_co2"], "ttf_gas", ["ttf_gas"]),
    # a stale default must not select nothing, nor everything
    ("column", ["a", "b", "c"], "renamed_column", ["a"]),
])
def test_a_page_opens_on_exactly_one_series(kind, options, default, expected):
    """Seven zones switched on at once is an unreadable chart and seven queries."""
    from views.domain import opening_series

    assert opening_series(kind, options, "DK1", default) == expected


def test_columns_that_are_empty_for_the_zone_are_not_offered(monkeypatch):
    """DK1's balancing_energy_prices carries mFRR prices and no aFRR ones at all,
    so offering the aFRR columns opens the page on a permanently blank chart."""
    import views.domain as domain

    monkeypatch.setattr(domain, "run_query", lambda *a, **k: pd.DataFrame(
        [{"afrr_up_eur_mwh": 0, "afrr_down_eur_mwh": 0,
          "mfrr_up_eur_mwh": 1587, "mfrr_down_eur_mwh": 1587}]))

    got = domain._populated_columns.__wrapped__(
        "balancing_energy_prices", "DK1",
        ("afrr_up_eur_mwh", "afrr_down_eur_mwh", "mfrr_up_eur_mwh", "mfrr_down_eur_mwh"))
    assert got == ["mfrr_up_eur_mwh", "mfrr_down_eur_mwh"]


def test_forecast_is_the_landing_page(monkeypatch):
    """The product is the forecast; it must be what the site opens on."""
    assert list(_router_pages(monkeypatch, readonly=True))[0] == "Forecast"


def test_data_manager_refuses_to_render_in_a_readonly_deployment(monkeypatch):
    """Defence in depth: the router omits Operations under EPF_READONLY, but the
    page must refuse on its own too — it can empty the database and spend the
    ENTSO-E token, and a public deployment has no authentication."""
    import epf
    from streamlit.testing.v1 import AppTest

    # epf.READONLY is read from the environment once, at import; by now epf is
    # already imported, so the attribute is what has to move.
    monkeypatch.setattr(epf, "READONLY", True)
    at = AppTest.from_file(str(Path(shell.__file__).parent / "views" / "operations.py"))
    at.run()

    assert not at.exception
    assert any("disabled in this deployment" in i.value for i in at.info)
    assert not at.button  # no download/create/delete control was drawn


@pytest.mark.parametrize("zone, overlaid", [("DK1", True), ("DK2", False)])
def test_forecast_overlays_only_the_zone_it_was_made_for(monkeypatch, tmp_path, zone, overlaid):
    """A forecast is stored with its region: a DK1 forecast drawn over DK2's settled
    prices would be a chart of two different markets."""
    import epf.ui
    from epf.data.database import create_database
    from streamlit.testing.v1 import AppTest

    day = dt.date(2026, 9, 23)
    idx = pd.date_range(f"{day}", periods=24, freq="h", tz="UTC")
    con = create_database(tmp_path / "t.duckdb")
    for region in ("DK1", "DK2"):
        con.executemany("INSERT INTO day_ahead_prices VALUES (?, ?, ?)",
                        [(t.to_pydatetime(), region, 50.0) for t in idx])
    con.close()
    _store_run(tmp_path, "lear", day, pd.DataFrame({"y_pred": 60.0}, index=idx))

    monkeypatch.setattr(epf.ui, "DB_PATH", tmp_path / "t.duckdb")
    at = AppTest.from_file(str(Path(shell.__file__).parent / "views" / "day_ahead.py"))
    at.session_state["ctx_zone"], at.session_state["ctx_day"] = zone, day
    at.run()

    assert not at.exception
    assert bool(at.success) is overlaid  # the forecast-vs-settled MAE line


def test_forecast_switch_ddnn_intervals_and_naive_before_the_auction(monkeypatch, tmp_path):
    """DDNN brings its 50/90 % quantiles into the table; a zone with no model runs,
    or a day whose auction has not cleared, still gets the t-168 h naive."""
    import epf.ui
    from epf.data.database import create_database
    from streamlit.testing.v1 import AppTest

    day = dt.date(2026, 9, 23)
    idx = pd.date_range(f"{day}", periods=24, freq="h", tz="UTC")
    con = create_database(tmp_path / "t.duckdb")
    con.executemany("INSERT INTO day_ahead_prices VALUES (?, ?, ?)",
                    [(t.to_pydatetime(), "DK1", 50.0) for t in idx]
                    + [((t - pd.Timedelta(days=7)).to_pydatetime(), "DK2", 40.0) for t in idx])
    con.close()
    _store_run(tmp_path, "ddnn", day, pd.DataFrame(
        {"y_pred": 60.0, "y_q050": 30.0, "y_q250": 50.0, "y_q750": 70.0, "y_q950": 90.0}, index=idx))
    monkeypatch.setattr(epf.ui, "DB_PATH", tmp_path / "t.duckdb")

    def page(zone):
        at = AppTest.from_file(str(Path(shell.__file__).parent / "views" / "day_ahead.py"))
        at.session_state["ctx_zone"], at.session_state["ctx_day"] = zone, day
        return at.run()

    dk1 = page("DK1")
    assert not dk1.exception
    table = dk1.dataframe[0].value
    assert {"Forecast (DDNN)", "P5", "P25", "P75", "P95"} <= set(table.columns)
    assert (table["P95"] == 90.0).all()

    dk2 = page("DK2")  # no DK2 price on the day itself, only a week earlier
    assert not dk2.exception
    assert any("has not cleared" in i.value for i in dk2.info)
    assert (dk2.dataframe[0].value["Naive (t−168 h)"] == 40.0).all()
