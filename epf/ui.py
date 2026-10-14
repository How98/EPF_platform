"""Streamlit app helpers: DB access, table introspection, live log streaming."""

from __future__ import annotations

import contextlib
import io
import logging

import pandas as pd

from epf import DB_PATH, RESULTS_DIR  # re-exported: the app imports both from here
from epf.data.forecasts import connect as forecasts_connect

__all__ = ["DB_PATH", "RESULTS_DIR", "db_exists", "connect", "run_query",
           "table_columns", "value_columns", "dimension_columns", "distinct_values",
           "time_bounds", "series_label", "capture_output", "live_log"]

# Columns that identify a series rather than carry a measured value.
DIMENSION_COLS = ("region", "from_region", "to_region", "point")


def db_exists() -> bool:
    return DB_PATH.exists()


@contextlib.contextmanager
def connect():
    """Short-lived DuckDB connection, the forecasts database attached as `fc`.
    Read-write for every caller: DuckDB refuses mixed read-only/read-write configs
    on one file within a single process."""
    con = forecasts_connect(DB_PATH)
    try:
        yield con
    finally:
        con.close()


def run_query(sql: str, params: list | None = None) -> pd.DataFrame:
    with connect() as con:
        return con.execute(sql, params or []).df()


def table_columns(table: str) -> list[str]:
    with connect() as con:
        return [r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()]


def value_columns(table: str) -> list[str]:
    """Numeric measure columns: everything that isn't the timestamp or a dimension."""
    skip = {"timestamp_utc", "latitude", "longitude", *DIMENSION_COLS}
    return [c for c in table_columns(table) if c not in skip]


def dimension_columns(table: str) -> list[str]:
    return [c for c in table_columns(table) if c in DIMENSION_COLS]


def distinct_values(table: str, col: str) -> list:
    df = run_query(f"SELECT DISTINCT {col} FROM {table} WHERE {col} IS NOT NULL ORDER BY {col}")
    return df[col].tolist()


def time_bounds(table: str) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    df = run_query(f"SELECT MIN(timestamp_utc) lo, MAX(timestamp_utc) hi FROM {table}")
    lo, hi = df.iloc[0]["lo"], df.iloc[0]["hi"]
    if pd.isna(lo):
        return None, None
    return pd.Timestamp(lo), pd.Timestamp(hi)


def series_label(df: pd.DataFrame) -> pd.Series:
    """One human label per series for pivoting a tidy table into chartable columns."""
    if {"from_region", "to_region"}.issubset(df.columns):
        return df["from_region"].astype(str) + " → " + df["to_region"].astype(str)
    if "point" in df.columns:
        return df["region"].astype(str) + " / " + df["point"].astype(str)
    if "region" in df.columns:
        return df["region"].astype(str)
    return pd.Series(["value"] * len(df), index=df.index)


@contextlib.contextmanager
def capture_output():
    """Capture stdout from the download/ingest functions (they print progress) into a buffer."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield buf


class _LiveWriter(io.TextIOBase):
    """Stdout replacement that streams print() output into a Streamlit placeholder,
    keeping only the last `max_lines` so long pulls don't grow the widget unbounded."""

    def __init__(self, placeholder, max_lines: int = 500):
        self._placeholder = placeholder
        self._lines: list[str] = [""]
        self._max = max_lines
        self._last: str | None = None

    def write(self, s: str) -> int:
        if not s:
            return 0
        parts = s.split("\n")
        self._lines[-1] += parts[0]
        self._lines.extend(parts[1:])
        if "\n" in s:
            self._render()
        return len(s)

    def _render(self) -> None:
        self._lines = self._lines[-self._max :]
        text = "\n".join(self._lines).rstrip() or "…"
        if text != self._last:  # skip redundant re-renders (e.g. flush after last line)
            self._last = text
            self._placeholder.code(text)

    def flush(self) -> None:
        self._render()


@contextlib.contextmanager
def live_log(placeholder):
    """Stream print() output and the `epf` loggers into `placeholder` (an st.empty()).
    The service keeps `epf` at WARNING; here the data layer's DEBUG progress is the point."""
    writer = _LiveWriter(placeholder)
    handler = logging.StreamHandler(writer)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    loggers = {logging.getLogger("epf"): logging.INFO, logging.getLogger("epf.data"): logging.DEBUG}
    before = {lg: lg.level for lg in loggers}
    root = logging.getLogger()
    root.addHandler(handler)
    for lg, level in loggers.items():
        lg.setLevel(level)
    try:
        with contextlib.redirect_stdout(writer):
            yield
    finally:
        root.removeHandler(handler)
        for lg, level in before.items():
            lg.setLevel(level)
        writer.flush()
