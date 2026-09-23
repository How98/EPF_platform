"""The Optuna best-params store: what is tuned, and deleting an entry to retune."""

import streamlit as st

from epf import READONLY
from epf.models.param_store import STORE_PATH, delete_entry, load_store

st.title("Hyperparameters")

st.caption(
    "Best hyperparameters found by Optuna per model · region · season. A run "
    "reuses its season's stored entry without searching; only seasons missing "
    "here trigger a search (max 4 per year)."
    + ("" if READONLY else
       f" Stored in `{STORE_PATH.name}`. Delete an entry to force a fresh "
       "search on the next run.")
)
store = load_store()
if not store:
    st.info("Nothing stored yet — run a tunable model (lightgbm, dnn) and the "
            "search results will land here.")
for m_name, regions in sorted(store.items()):
    for m_region, seasons in sorted(regions.items()):
        for m_season, entry in sorted(seasons.items()):
            label = f"{m_name} · {m_region} · {m_season}"
            with st.expander(f"{label} — tuned {entry.get('tuned_at', '?')}"):
                st.json(entry.get("params", {}))
                # Read-only: a public delete would force a paid Optuna search.
                if not READONLY and st.button("Delete", key=f"del {label}"):
                    delete_entry(m_name, m_region, m_season)
                    st.rerun()


