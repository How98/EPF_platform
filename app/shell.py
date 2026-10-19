"""The page shell every view sits in: one context bar, one chart style, one table.

`context_bar()` puts bidding zone and delivery day in one persistent bar every page
inherits, as ENTSO-E Transparency and Nord Pool do. State lives in `st.query_params`,
so a view is a shareable URL.

Timezone: everything below the app layer is UTC (database, artifact, thesis figures).
Only this module converts, and only for display.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import altair as alt
import pandas as pd
import streamlit as st

from epf.data.entsoe import ZONE_LABELS
from epf.ui import db_exists, run_query

# Market display time. Deliberately a literal and not an import of
# epf.evaluation.compare.DK1_TIMEZONE: that module pulls scipy/statsmodels, and the
# market-data pages must not pay for the thesis stack to render a line chart.
MARKET_TZ = "Europe/Copenhagen"
TZ_CHOICES = {"CET": MARKET_TZ, "UTC": "UTC"}

ZONES = list(ZONE_LABELS.values())
DEFAULT_ZONE = "DK1"  # the only zone with a feature config (configs/dk1_features.yaml)

RESOLUTIONS = ["Native MTU", "Hourly mean"]


@dataclass(frozen=True)
class Context:
    """What the whole page is scoped to. Read it, never re-ask for it."""

    zone: str
    day: dt.date
    tz_label: str
    resolution: str = "Native MTU"

    @property
    def tz(self) -> str:
        return TZ_CHOICES[self.tz_label]

    def resample(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the selected resolution to a UTC-indexed frame.

        Not decoration: DK1's day-ahead price went quarter-hourly on 2025-10-01
        (the EU 15-minute MTU go-live), so one page can hold a 96-row price series
        beside a 24-row load series. "Hourly mean" is the same reduction the feature
        view applies (§6/§12) — the artifact's target is the hourly mean, not the
        :00 snapshot — so what the chart shows matches what the model was trained on.

        Resampling in UTC is safe: every European offset is a whole number of hours,
        so UTC hour boundaries and market-time hour boundaries coincide.
        """
        if self.resolution == "Native MTU" or df.empty:
            return df
        return df.resample("1h").mean()

    def window_utc(self, days: int = 1) -> tuple[pd.Timestamp, pd.Timestamp]:
        """The [start, end) UTC half-open window for `day`, in *market* time.

        A delivery day is a local-midnight-to-local-midnight day, so it is 23 or 25
        hours long across a DST switch — taking a fixed 24 h off UTC midnight would
        silently clip or overrun those two days a year.
        """
        # Both ends are built from dates and localised separately. Adding a
        # Timedelta to the localised start instead would add 24 *absolute* hours,
        # which on 2026-10-25 lands at 23:00 the same day and then normalises
        # backwards to that day's own midnight — an empty window.
        start = pd.Timestamp(self.day, tz=MARKET_TZ)
        end = pd.Timestamp(self.day + dt.timedelta(days=days), tz=MARKET_TZ)
        return start.tz_convert("UTC"), end.tz_convert("UTC")


def _seed(key: str, default, parse=str) -> None:
    """Seed a widget's session state from the URL once, tolerating junk in the URL."""
    if key in st.session_state:
        return
    raw = st.query_params.get(key)
    try:
        st.session_state[key] = default if raw is None else parse(raw)
    except (ValueError, TypeError):
        st.session_state[key] = default


def context_bar(*, zones: list[str] | None = None, show_day: bool = True) -> Context:
    """Render the zone / day / timezone bar and return what it selects.

    `zones` narrows the picker for a page whose data is single-zone (the forecast
    only exists for DK1); `show_day=False` is for pages spanning a whole test window
    rather than one delivery day.
    """
    zones = zones or ZONES
    # "Today" is the market's today, not the server's: a Railway container runs UTC,
    # where 00:30 CET is still yesterday, and the delivery day would open one day behind.
    today = pd.Timestamp.now(tz=MARKET_TZ).date()

    _seed("ctx_zone", DEFAULT_ZONE if DEFAULT_ZONE in zones else zones[0])
    _seed("ctx_day", today, dt.date.fromisoformat)
    _seed("ctx_tz", "CET")
    _seed("ctx_res", RESOLUTIONS[0])
    if st.session_state["ctx_zone"] not in zones:
        st.session_state["ctx_zone"] = zones[0]

    c_zone, c_prev, c_day, c_next, c_tz, c_res, c_stamp = st.columns(
        [1.8, 0.5, 2.1, 0.5, 1.5, 2.2, 3.4], vertical_alignment="bottom")

    zone = c_zone.selectbox("Bidding zone", zones, key="ctx_zone")

    if show_day:
        # Everything that moves the day must do so before the date_input below is
        # instantiated — Streamlit refuses a write to a widget's key afterwards.
        # The arrows are created here for that reason, and `goto_day()` (called from
        # anywhere further down a page) parks its request for the next run.
        if (pending := st.session_state.pop("ctx_day_pending", None)) is not None:
            st.session_state["ctx_day"] = pending
        if c_prev.button("◀", key="ctx_prev", help="Previous day", width="stretch"):
            st.session_state["ctx_day"] -= dt.timedelta(days=1)
        if c_next.button("▶", key="ctx_next", help="Next day", width="stretch"):
            st.session_state["ctx_day"] += dt.timedelta(days=1)
        day = c_day.date_input("Delivery day", key="ctx_day", format="YYYY-MM-DD")
    else:
        day = st.session_state["ctx_day"]

    # No `default=`: _seed already put the value in session state, and passing both
    # makes Streamlit warn that the widget is being initialised two ways.
    tz_label = c_tz.segmented_control(
        "Time", list(TZ_CHOICES), key="ctx_tz",
        help="Display only — the database, the artifact and the thesis figures are UTC.",
    ) or "CET"

    resolution = c_res.segmented_control(
        "Resolution", RESOLUTIONS, key="ctx_res",
        help="DK1 day-ahead went quarter-hourly on 2025-10-01, so series on one page "
             "can differ in resolution. 'Hourly mean' is the reduction the feature "
             "artifact uses, so the chart then matches what the model was trained on.",
    ) or RESOLUTIONS[0]

    stamp = _data_as_of()
    if stamp:
        c_stamp.caption(f"Day-ahead prices published through **{stamp}**")

    st.query_params.update(zone=zone, day=day.isoformat(), tz=tz_label, res=resolution)
    st.divider()
    return Context(zone=zone, day=day, tz_label=tz_label, resolution=resolution)


def goto_day(day: dt.date) -> None:
    """Move the context bar to `day` from anywhere on a page, and rerun.

    A page body runs *after* context_bar() has instantiated the date widget, and
    Streamlit rejects a write to a widget's key at that point. So the request is
    parked and context_bar applies it at the top of the next run.
    """
    st.session_state["ctx_day_pending"] = day
    st.rerun()


@st.cache_data(ttl=300, show_spinner=False)
def _data_as_of() -> str | None:
    """Freshness stamp for the bar. Cached: it renders on every page, every rerun."""
    if not db_exists():
        return None
    try:
        hi = run_query("SELECT MAX(timestamp_utc) AS hi FROM day_ahead_prices").iloc[0]["hi"]
    except Exception:  # table not created yet
        return None
    if pd.isna(hi):
        return None
    return pd.Timestamp(hi).tz_convert(MARKET_TZ).strftime("%Y-%m-%d %H:%M %Z")


def to_display(index: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    """UTC -> display tz, then drop the offset: Vega re-interprets a tz-aware
    timestamp in the *viewer's* browser timezone, which would undo the conversion."""
    return index.tz_convert(tz).tz_localize(None)



HIGHLIGHT = "#5B6B7F"   # slate: the clicked MTU, distinct from the series and trade colours


def _long_time(df: pd.DataFrame, tz: str, width: pd.Timedelta | None = None) -> pd.DataFrame:
    """UTC-indexed frame -> rows with a display `time`, its MTU `end` and a UTC `mtu` key.

    The pin selects on `mtu`, not on `time`: the display time repeats in the autumn
    DST hour, and Vega hands a selected temporal value back in the browser's zone.
    """
    disp = to_display(df.index, tz)
    if width is None:
        width = pd.Series(df.index).diff().min() if len(df) > 1 else pd.Timedelta(minutes=15)
    return (df.set_axis(disp).rename_axis("time").reset_index()
              .assign(end=disp + width, mtu=_mtu_key(df.index)))


def _mtu_key(index: pd.DatetimeIndex) -> pd.Index:
    return index.tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ")


def _spans(frame: pd.DataFrame, tz: str, colors: dict[str, str], width: pd.Timedelta,
           x: alt.X, legend: bool) -> alt.Chart:
    """Full-height shading of whole MTUs, coloured by the frame's `kind` column."""
    kinds = list(colors)
    return alt.Chart(_long_time(frame, tz, width)).mark_rect(opacity=0.30).encode(
        x=x, x2="end:T", y=alt.value(0), y2=alt.value("height"),
        color=alt.Color("kind:N", title=None,
                        legend=alt.Legend(orient="top", direction="horizontal") if legend else None)
                 .scale(domain=kinds, range=[colors[k] for k in kinds]),
    )


def chart(
    df: pd.DataFrame,
    *,
    ctx: Context,
    y_label: str,
    step: bool = False,
    colors: dict[str, str] | None = None,
    height: int = 320,
    bands: list[tuple[str, pd.DataFrame, str, float]] | None = None,
    spans: pd.DataFrame | None = None,
    span_colors: dict[str, str] | None = None,
) -> None:
    """Render a wide frame (UTC index, one column per series) as one house-style chart.

    `step=True` for anything settled per market time unit — a price is constant
    across its MTU, and drawing it interpolated invents a ramp that never traded.
    Series colours otherwise come from the theme's chartCategoricalColors, which is
    the same Wong palette the thesis figures use.

    `bands`: (label, frame with `lo`/`hi` columns on the same UTC index, colour,
    opacity), drawn widest first underneath the lines — prediction intervals.
    `spans`: frame with a `kind` column; each MTU listed is shaded full height in
    `span_colors[kind]` (battery trades).

    Clicking an MTU shades it and writes its time and every series' value on the
    chart; clicking it again clears it (several can be pinned to compare; double-click
    clears all). All in the browser: a Streamlit rerun per click made it lag.
    """
    if df.empty or not len(df.columns):
        st.info("No data for this selection.")
        return

    long = (_long_time(df, ctx.tz)
              .melt(["time", "end", "mtu"], var_name="series", value_name="value")
              .dropna(subset=["value"]))
    if long.empty:
        st.info("No data for this selection.")
        return

    x = alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M", labelAngle=0, labelFlush=False))
    color = alt.Color("series:N", title=None,
                      legend=alt.Legend(orient="top", direction="horizontal"))
    if colors:
        present = [c for c in df.columns if c in colors]
        color = color.scale(domain=present, range=[colors[c] for c in present])
    tooltip = [alt.Tooltip("time:T", title="Time", format="%Y-%m-%d %H:%M"),
               alt.Tooltip("series:N", title="Series"),
               alt.Tooltip("value:Q", title=y_label, format=".2f")]

    pin = alt.selection_point(name="pin", fields=["mtu"], on="click", nearest=True,
                              toggle="true", clear="dblclick", empty=False)
    base = alt.Chart(long)
    mtu = pd.Series(df.index).diff().min() if len(df) > 1 else pd.Timedelta(minutes=15)
    layers = []
    if spans is not None and len(spans := spans.dropna(subset=["kind"])):
        layers.append(_spans(spans, ctx.tz, span_colors or {}, mtu, x, legend=True))
    mtus = alt.Chart(_long_time(df[[]], ctx.tz, mtu))
    layers.append(mtus.mark_rect(color=HIGHLIGHT, opacity=0.18).encode(
        x=x, x2="end:T", y=alt.value(0), y2=alt.value("height")).transform_filter(pin))
    for label, band, fill, opacity in bands or []:
        b = _long_time(band, ctx.tz).dropna().assign(band=label)
        layers.append(alt.Chart(b).mark_area(
            interpolate="step-after" if step else "linear", opacity=opacity, color=fill,
        ).encode(
            x=x, y="lo:Q", y2="hi:Q",
            tooltip=[alt.Tooltip("band:N", title="Interval"),
                     alt.Tooltip("lo:Q", title="Lower", format=".2f"),
                     alt.Tooltip("hi:Q", title="Upper", format=".2f")],
        ))
    layers.append(base.mark_line(
        interpolate="step-after" if step else "linear", strokeWidth=1.8,
    ).encode(x=x, y=alt.Y("value:Q", title=y_label).scale(zero=False), color=color))
    on_pin = color.legend(None)
    layers += [
        # Invisible hit targets: the tooltip and the click snap to the nearest MTU.
        base.mark_point(size=200, opacity=0).encode(x=x, y="value:Q", tooltip=tooltip).add_params(pin),
        base.mark_point(filled=True, size=55, opacity=1).encode(x=x, y="value:Q", color=on_pin)
            .transform_filter(pin),
        *(base.mark_text(align="left", dx=7, dy=-9, fontSize=13, fontWeight="bold", **halo)
              .encode(x=x, y="value:Q", text=alt.Text("value:Q", format=".2f"),
                      **({} if halo else {"color": on_pin}))
              .transform_filter(pin)
          for halo in ({"color": "white", "stroke": "white", "strokeWidth": 4}, {})),
        mtus.mark_text(baseline="top", dy=4, fontSize=12, color=HIGHLIGHT, fontWeight="bold")
            .encode(x=x, y=alt.value(0), text=alt.Text("time:T", format="%H:%M")).transform_filter(pin),
    ]
    spec = alt.layer(*layers).resolve_scale(color="independent").properties(height=height)
    st.altair_chart(spec, width="stretch")


def kpi_row(items: list[tuple[str, str, str | None]]) -> None:
    """A full-width strip of big numbers: (label, value, help). The numbers are the
    product, so they get the top of the page and the largest type on it."""
    for col, (label, value, hint) in zip(st.columns(len(items)), items):
        col.metric(label, value, help=hint, border=True)


def hour_table(df: pd.DataFrame, *, ctx: Context, filename: str, fmt: str = "{:.2f}") -> None:
    """The numbers beside the curve — what every market platform shows and this app
    used to hide inside a collapsed raw-dataframe expander."""
    if df.empty:
        return
    out = df.set_axis(to_display(df.index, ctx.tz)).rename_axis(f"Time ({ctx.tz_label})")
    styled = out.style.format(fmt, na_rep="—")
    st.dataframe(styled, width="stretch")
    st.download_button(
        "Download CSV", df.to_csv().encode(), file_name=filename, mime="text/csv",
    )
