"""Entry point and router (run: `streamlit run app/Home.py`, or `python run.py`).

Navigation is grouped by *market domain*, the way the ENTSO-E Transparency Platform
and Nord Pool group theirs — not by page number, and not by which table a page reads.
The grouping is the part that has to survive: the imbalance/battery work
(docs/imbalance-battery-project.md) adds its views under BALANCING as extra
`st.Page(...)` lines, and nothing above them moves.

OPERATIONS is *built* only when the deployment is writable. A public visitor should
not be shown a door that is locked — the old app listed "Data Manager" and then told
them it was disabled.

The battery seam (§11.3b phase 2) is three additions and no edits anywhere else:

    pages["Balancing"] = [
        st.Page("views/imbalance.py", title="Imbalance price", url_path="imbalance"),
        st.Page("views/battery.py",   title="Dispatch & SoC",  url_path="battery"),
        st.Page("views/revenue.py",   title="Revenue stack",   url_path="revenue"),
    ]

plus "15 min" in shell.RESOLUTIONS and its branch in Context.resample. The market-data
Balancing page already exists and already reads the imbalance and reserve tables, so
nothing about the data layer moves. Nothing is stubbed here on purpose: a commented-out
block is not a seam, and the seam is that this dict is data.
"""

import sys
from functools import partial
from pathlib import Path

import streamlit as st

from epf import READONLY

# Streamlit puts the entrypoint's directory on sys.path when it serves the app, but
# not when a test harness imports this file, and `views/` and `shell` are imported
# by name from both. Doing it here makes the entrypoint responsible for its own
# importability instead of relying on who launched it.
sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(
    page_title="EPF Platform — day-ahead price forecasting",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Imported here rather than at the top of each page: st.navigation needs the page
# objects before any page body runs, and `views/` is only importable once Streamlit
# has put the entrypoint's directory on sys.path.
from views.domain import DOMAINS, render  # noqa: E402

pages = {
    "Forecast": [
        st.Page("views/day_ahead.py", title="Day-ahead price", url_path="day-ahead",
                default=True),
        st.Page("views/performance.py", title="Model performance", url_path="performance"),
    ],
    "Market data": [
        st.Page(partial(render, key), title=dom.title, url_path=key)
        for key, dom in DOMAINS.items()
    ],
    "System": [
        st.Page("views/overview.py", title="Platform status", url_path="status"),
    ],
}

if not READONLY:
    pages["Operations"] = [
        st.Page("views/operations.py", title="Data Manager", url_path="data-manager"),
        st.Page("views/run_forecast.py", title="Run a forecast", url_path="run"),
        st.Page("views/hyperparameters.py", title="Hyperparameters", url_path="hyperparameters"),
    ]

st.navigation(pages).run()
