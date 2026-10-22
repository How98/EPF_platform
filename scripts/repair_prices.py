"""Re-ingest day-ahead prices so each ENTSO-E sequence sits in its own table.

    EPF_DB_PATH=data/database_dev/energy.duckdb python -m scripts.repair_prices --zones DE_LU

Before 2026-09-24 the parser merged every A44 series into one column, so where a
zone publishes two (DE_LU: day-ahead price = sequence 1, a second 15-minute
auction = sequence 2) `day_ahead_prices` holds a blend of both. The fill-missing
upsert cannot undo that: the sequence-2 quarters sit on timestamps sequence 1
never publishes, so re-downloading leaves them in place.

Per zone this deletes the stored rows that the fresh download does not contain —
only on UTC days the download covers, so a chunk that failed to download deletes
nothing — then upserts the download with overwrite. App closed: DuckDB is
single-writer.
"""

from __future__ import annotations

import argparse

import pandas as pd

from epf import DB_PATH
from epf.data.database import connect as db_connect
from epf.data.database import apply_schema, replace_day_ahead_prices
from epf.data.entsoe import ReportConfig, download_zone_report, load_api_token


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--zones", nargs="+", default=["DE_LU"])
    p.add_argument("--start", default="2019-12-31")
    p.add_argument("--end", default=str((pd.Timestamp.now("UTC") + pd.Timedelta(days=2)).date()))
    args = p.parse_args()

    print(f"DB: {DB_PATH}")
    fresh = download_zone_report("day_ahead_prices", ReportConfig(
        api_token=load_api_token(), zones=tuple(args.zones),
        period_start=args.start, period_end=args.end))
    if fresh.empty:
        raise SystemExit("Nothing downloaded; database untouched.")
    with db_connect(DB_PATH) as con:
        apply_schema(con)
        replace_day_ahead_prices(con, fresh)


if __name__ == "__main__":
    main()
