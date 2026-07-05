"""Shared helpers for the Streamlit app: project path, DB access, table metadata.

Everything here is deliberately thin — the real logic lives in functions/database.py
and the download modules. This module only makes those reachable from Streamlit pages
and wraps DuckDB access in short-lived, read-only-by-default connections so the app
never holds a write lock while browsing.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import duckdb
import pandas as pd

# Make `functions.*` importable regardless of Streamlit's CWD.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DB_PATH = PROJECT_ROOT / "data" / "database" / "energy.duckdb"
RESULTS_DIR = PROJECT_ROOT / "results"

# Columns that identify a series rather than carry a measured value.
DIMENSION_COLS = ("region", "from_region", "to_region", "point")


def db_exists() -> bool:
    return DB_PATH.exists()


@contextlib.contextmanager
def connect():
    """Short-lived DuckDB connection (read-write).

    Every connection in the app must share one configuration: DuckDB refuses to open the
    same file read-only and read-write within a single process, and Streamlit *is* one
    process (browsing + the Data Manager's writes). A plain read-write connection is the
    safe common denominator — there is no other process to lock out.
    """
    con = duckdb.connect(str(DB_PATH))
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
    """A stdout replacement that streams print() output into a Streamlit placeholder live.

    The download functions run synchronously in Streamlit's script thread, so re-rendering
    the placeholder on each new line pushes updates to the browser as they happen. Only the
    last `max_lines` are shown so a long multi-year pull doesn't grow the widget unbounded.
    """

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
    """Redirect stdout into `placeholder` (an st.empty()) and stream it line by line."""
    writer = _LiveWriter(placeholder)
    with contextlib.redirect_stdout(writer):
        yield
    writer.flush()
