"""
End-to-end XML → merged CSV pipeline for ENTSOE data.

"""

# region: imports
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import pandas as pd

from functions.entsoe_xml_parser import (
    process_directory,
    merge_per_region_csvs,
)
# endregion


# region: configuration
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
"""Repository root, anchored on this file's location (notebook-safe)."""

DATA_RAW: Final[Path]    = PROJECT_ROOT / "data" / "data_raw"
DATA_CSV: Final[Path]    = PROJECT_ROOT / "data" / "data_csv"
DATA_MERGED: Final[Path] = PROJECT_ROOT / "data" / "data_csv_merged"

REPORT_FOLDER_TO_NAME: Final[dict[str, str]] = { #typos in the data_raw folder names, not propagating to the following steps
    "day_ahead_prices":              "day_ahead_prices",
    "day_ahead_forecast":            "day_ahead_forecast",
    "total_load":                    "total_load",
    "day_ahead_solar_wind":          "day_ahead_solar_wind",
    "generation_by_type":            "generation_by_type",
    "physical_transmisions":        "physical_transmissions",
    "schedule_transmision":          "scheduled_transmissions",
    "Forcasted_transfer_capacities": "forecasted_transfer_capacities",
    "water_reservoirs":              "water_reservoirs",
}
# endregion


# region: report-level result
@dataclass
class ReportResult:
    folder_name: str
    canonical_name: str
    status: str                     # "ok", "skipped", "error"
    n_regions: int = 0
    n_rows: int = 0
    n_cols: int = 0
    error: str | None = None
    regions_processed: list[str] = field(default_factory=list)

    def as_row(self) -> dict:
        return {
            "folder":     self.folder_name,
            "merged_csv": f"{self.canonical_name}_merged.csv",
            "status":     self.status,
            "regions":    self.n_regions,
            "rows":       self.n_rows,
            "cols":       self.n_cols,
            "error":      self.error or "",
        }
# endregion


# region: per-report pipeline
def process_report(folder_name: str, canonical_name: str) -> ReportResult:
    """
    Run the parse -> per-region CSV -> merged CSV pipeline for one report.
    """
    raw_dir    = DATA_RAW    / folder_name
    csv_dir    = DATA_CSV    / folder_name      # per-region CSVs (debug artifact)
    merged_csv = DATA_MERGED / f"{canonical_name}_merged.csv"

    result = ReportResult(folder_name=folder_name, canonical_name=canonical_name,
                          status="ok")

    if not raw_dir.is_dir():
        result.status = "skipped"
        result.error  = f"raw directory not found: {raw_dir}"
        return result

    region_dirs = sorted(d for d in raw_dir.iterdir() if d.is_dir())
    if not region_dirs:
        result.status = "skipped"
        result.error  = "no region subdirectories"
        return result

    # Stage 1: parse XMLs into per-region CSVs.
    try:
        for region_dir in region_dirs:
            df = process_directory(region_dir, csv_dir, region=region_dir.name)
            if not df.empty:
                result.regions_processed.append(region_dir.name)
        result.n_regions = len(result.regions_processed)
    except Exception as e:
        result.status = "error"
        result.error  = f"parse stage: {type(e).__name__}: {e}"
        return result

    if result.n_regions == 0:
        result.status = "skipped"
        result.error  = "no regions yielded data"
        return result

    # Stage 2: merge per-region CSVs into a single merged CSV.
    try:
        merged = merge_per_region_csvs(csv_dir, merged_csv)
        result.n_rows = len(merged)
        result.n_cols = len(merged.columns)
    except Exception as e:
        result.status = "error"
        result.error  = f"merge stage: {type(e).__name__}: {e}"
        return result

    return result
# endregion


# region: main entry point
def build_all_merged_csvs(
    report_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    Run the pipeline for every report type and return a summary.

    """
    DATA_CSV.mkdir(parents=True, exist_ok=True)
    DATA_MERGED.mkdir(parents=True, exist_ok=True)

    rmap = report_map if report_map is not None else REPORT_FOLDER_TO_NAME

    results: list[ReportResult] = []
    n = len(rmap)
    for i, (folder, canonical) in enumerate(rmap.items(), 1):
        print(f"\n[{i}/{n}] Processing report: {folder}")
        print(f"        → merged CSV: {canonical}_merged.csv")
        print("─" * 60)

        result = process_report(folder, canonical)
        results.append(result)

        marker = {
            "ok":      "v",
            "skipped": "o",
            "error":   "x",
        }.get(result.status, "?")
        msg = f"{marker} {result.status}"
        if result.status == "ok":
            msg += (f"  ({result.n_regions} region(s), "
                    f"{result.n_rows:,} rows, {result.n_cols} cols)")
        elif result.error:
            msg += f"  — {result.error}"
        print(msg)

    summary = pd.DataFrame(r.as_row() for r in results)
    print("\n" + "═" * 60)
    print("SUMMARY")
    print("═" * 60)
    print(summary.to_string(index=False))

    n_ok      = (summary["status"] == "ok").sum()
    n_skipped = (summary["status"] == "skipped").sum()
    n_error   = (summary["status"] == "error").sum()
    print(f"\n{n_ok} ok, {n_skipped} skipped, {n_error} error(s)")

    return summary
# endregion