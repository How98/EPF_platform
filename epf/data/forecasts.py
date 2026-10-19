"""The forecasts database: every live forecast, apart from the market data.

`forecasts.duckdb` sits beside the market DB and is attached to its connections as
`fc`, so a repair or swap of the market DB never touches forecast history, and a
query can still join a forecast with its realised price. DuckDB drops an attachment
once no connection to the file is open in the process, so every connection attaches.
One transaction may write to one of the two files only.

Day-ahead runs: the operational forecast subprocess cannot open the database (the
server process holds it), so it writes a run folder and the server loads it here.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from epf import DB_PATH
from epf.data.database import WRITE_LOCK
from epf.data.database import connect as db_connect

LOG = logging.getLogger(__name__)

DA_RUNS = "fc.da_forecast_runs"
DA_FORECASTS = "fc.da_forecasts"
QCOLS = [f"y_q{10 * i:03d}" for i in range(1, 100)]   # as evaluation.runner.quantile_column
DA_VALUES = ["y_pred", "y_pred_base", "y_pred_mean", "y_naive", *QCOLS]
DA_RUNS_DDL = f"""CREATE TABLE IF NOT EXISTS {DA_RUNS} (
    region VARCHAR NOT NULL, model VARCHAR NOT NULL, run_id VARCHAR NOT NULL,
    written_utc TIMESTAMPTZ, test_start TIMESTAMPTZ, test_end TIMESTAMPTZ,
    degraded_without VARCHAR[], metadata JSON, per_block_metrics JSON, ljung_box JSON,
    PRIMARY KEY (region, model, run_id))"""
DA_FORECASTS_DDL = f"""CREATE TABLE IF NOT EXISTS {DA_FORECASTS} (
    region VARCHAR NOT NULL, model VARCHAR NOT NULL, run_id VARCHAR NOT NULL,
    timestamp_utc TIMESTAMPTZ NOT NULL, block_id INTEGER,
    {", ".join(f"{c} DOUBLE" for c in DA_VALUES)},
    PRIMARY KEY (region, model, run_id, timestamp_utc))"""


def forecasts_path(db_path: Path | str) -> Path:
    return Path(db_path).with_name("forecasts.duckdb")


def connect(db_path: Path | str = DB_PATH) -> duckdb.DuckDBPyConnection:
    """The market database with the forecasts database attached as `fc`."""
    con = db_connect(db_path)
    con.execute(f"ATTACH IF NOT EXISTS '{forecasts_path(db_path)}' AS fc")
    return con


def has_table(con: duckdb.DuckDBPyConnection, table: str) -> bool:
    """`table` as `fc.<name>` or `<name>` (the market database)."""
    db, _, name = table.rpartition(".")
    return con.execute("SELECT count(*) FROM duckdb_tables() WHERE database_name = ? "
                       "AND table_name = ?", [db or con.execute("SELECT current_database()")
                                              .fetchone()[0], name]).fetchone()[0] > 0


def _csv_json(path: Path) -> str | None:
    return pd.read_csv(path).to_json(orient="records") if path.exists() else None


def ingest_run(con: duckdb.DuckDBPyConnection, run_dir: Path, region: str) -> int:
    """Load one run folder (<model>_<run_id>/) into the day-ahead tables, replacing a
    stored run with the same key. Returns the forecast rows written."""
    meta = yaml.safe_load((run_dir / "metadata.yaml").read_text()) or {}
    model, run_id = str(meta["model_name"]), str(meta["run_id"])
    fc = pd.read_parquet(run_dir / "forecasts.parquet")
    rows = fc.reindex(columns=["block_id", *DA_VALUES]).reset_index(names="timestamp_utc")
    rows.insert(0, "run_id", run_id)
    rows.insert(0, "model", model)
    rows.insert(0, "region", region)
    window = meta.get("config", {})
    run = pd.DataFrame([{
        "region": region, "model": model, "run_id": run_id,
        "written_utc": pd.to_datetime(meta.get("written_at_utc"), utc=True),
        "test_start": pd.to_datetime(window.get("test_start"), utc=True),
        "test_end": pd.to_datetime(window.get("test_end"), utc=True),
        "degraded_without": list(meta.get("degraded_without") or []),
        "metadata": json.dumps(meta, default=str),
        "per_block_metrics": _csv_json(run_dir / "per_block_metrics.csv"),
        "ljung_box": _csv_json(run_dir / "ljung_box.csv"),
    }])
    key = [region, model, run_id]
    with WRITE_LOCK:
        con.execute(DA_RUNS_DDL)
        con.execute(DA_FORECASTS_DDL)
        con.execute("BEGIN")
        try:
            for table in (DA_FORECASTS, DA_RUNS):
                con.execute(f"DELETE FROM {table} WHERE region = ? AND model = ? AND run_id = ?", key)
            con.register("_run", run)
            con.register("_rows", rows)
            con.execute(f"INSERT INTO {DA_RUNS} BY NAME SELECT * FROM _run")
            con.execute(f"INSERT INTO {DA_FORECASTS} BY NAME SELECT * FROM _rows")
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        finally:
            for view in ("_run", "_rows"):
                con.unregister(view)
    return len(rows)


def ingest_dir(con: duckdb.DuckDBPyConnection, root: Path,
               default_region: str | None = None) -> list[str]:
    """Load every run folder under `root` and delete it once its rows are stored.
    A folder's region comes from its metadata; `default_region` covers folders
    written before the metadata carried one. Returns the folders loaded."""
    done = []
    for run_dir in sorted(p for p in root.glob("*") if (p / "forecasts.parquet").exists()
                          and (p / "metadata.yaml").exists()):
        meta = yaml.safe_load((run_dir / "metadata.yaml").read_text()) or {}
        region = meta.get("region") or default_region
        if not region:
            LOG.warning("Run folder %s has no region; left in place.", run_dir.name)
            continue
        n = ingest_run(con, run_dir, str(region).upper())
        stored = con.execute(f"SELECT count(*) FROM {DA_FORECASTS} WHERE region = ? AND "
                             "model = ? AND run_id = ?", [str(region).upper(), meta["model_name"],
                                                          str(meta["run_id"])]).fetchone()[0]
        if stored != n:
            LOG.warning("Run folder %s: %d rows stored of %d; left in place.", run_dir.name, stored, n)
            continue
        shutil.rmtree(run_dir)
        done.append(run_dir.name)
    return done


def latest_da_forecast(con: duckdb.DuckDBPyConnection, region: str, models: tuple[str, ...],
                       start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame | None:
    """Each hour in [start, end) from the first stored run of these models that
    forecast it, indexed by UTC time; attrs["degraded_without"] lists the inputs
    those runs ran without. A later run's trailing day repeats hours already
    published, and its UTC-day window misses the local day's first hours."""
    if not has_table(con, DA_RUNS):
        return None
    marks = ", ".join("?" * len(models))
    df = con.execute(f"""SELECT f.* EXCLUDE (region, model), r.degraded_without
        FROM {DA_FORECASTS} f JOIN {DA_RUNS} r USING (region, model, run_id)
        WHERE region = ? AND model IN ({marks}) AND timestamp_utc >= ? AND timestamp_utc < ?
          AND y_pred IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY timestamp_utc ORDER BY run_id, written_utc) = 1
        ORDER BY timestamp_utc""", [region, *models, start, end]).df()
    if df.empty:
        return None
    degraded = sorted({c for cols in df.pop("degraded_without") for c in (cols if cols is not None else [])})
    df = df.drop(columns="run_id").set_index(pd.to_datetime(df.pop("timestamp_utc"), utc=True))
    df = df.dropna(axis=1, how="all")
    df.attrs["degraded_without"] = degraded
    return df
