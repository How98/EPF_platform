"""
scripts/migrate_weather_split.py

One-off migration for the weather-table split (no re-download needed).

The data that used to sit in `weather_actuals` was always downloaded from the
historical-forecast API, i.e. it is forecast data. The reworked schema renames it to
`weather_forecast` and adds a fresh, empty `weather_actuals` for ERA5 reanalysis.

    python -m scripts.migrate_weather_split --db "data/database/energy copy.duckdb"

Idempotent: safe to run twice. Requires an explicit --db path (no default) so it can
never accidentally touch the wrong file. Run it on a copy first if unsure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import duckdb

from functions.database import _weather_table_sql, WEATHER_TABLES


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema='main'").fetchall()}


def migrate(db_path: Path) -> None:
    if not db_path.exists():
        raise SystemExit(f"No such database file: {db_path}")

    con = duckdb.connect(str(db_path))
    tables = _tables(con)

    # 1. The misnamed forecast table -> weather_forecast (data preserved in place).
    if "weather_actuals" in tables and "weather_forecast" not in tables:
        n = con.execute("SELECT COUNT(*) FROM weather_actuals").fetchone()[0]
        con.execute("ALTER TABLE weather_actuals RENAME TO weather_forecast")
        print(f"Renamed weather_actuals ({n:,} forecast rows) -> weather_forecast")
    elif "weather_forecast" in tables:
        print("weather_forecast already present — skipping rename.")
    else:
        raise SystemExit("No weather table found; this DB does not match the expected schema.")

    # 2. Ensure both tables exist (CREATE IF NOT EXISTS -> creates the empty ERA5 target).
    for t in WEATHER_TABLES.values():
        con.execute(_weather_table_sql(t))

    print("\nWeather tables now:")
    for t in WEATHER_TABLES.values():
        n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"  {t:17s} {n:,} rows")
    con.close()
    print("\nDone. weather_actuals is empty until you download the 'Actual' source.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Migrate weather_actuals -> weather_forecast + fresh weather_actuals.")
    ap.add_argument("--db", required=True, help="Path to the DuckDB file to migrate (run on a copy first).")
    args = ap.parse_args()
    migrate(Path(args.db))
