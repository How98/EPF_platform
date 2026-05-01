"""
Orchestrator: full physical-flows pipeline rebuild.

Runs the three pipeline stages in order:
    1. data_raw/physical_transsmisions/{REGION}/*.xml
            → process_directory   (per-region parser)
    2. data_csv/physical_transsmisions/{REGION}.csv
            → merge_per_region_csvs
    3. data_csv_merged/physical_transsmisions_merged.csv
            → database_creation.py rebuilds the DB

Use this any time you add new XMLs (new years, new regions, new
directions). It re-runs from scratch on every invocation; rerunning is
safe and idempotent.

After this completes, rebuild the feature view:
    python -m functions.feature_view
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from functions.entsoe_xml_parser import (
    process_directory,
    merge_per_region_csvs,
)

def fix_typo(report_type: str) -> str:
    '''Fixes the typo in the report name before merging csvs (it's also a typo)'''
    if report_type == "physical_transmisions":
        return "physical_transsmisions"
    return report_type

def main(report_type: str) -> int:
    raw_root        = PROJECT_ROOT / "data" / "data_raw"        / report_type
    csv_root        = PROJECT_ROOT / "data" / "data_csv"        / report_type
    merged_csv_path = PROJECT_ROOT / "data" / "data_csv_merged" / f"{fix_typo(report_type)}_merged.csv"

    if not raw_root.exists():
        print(f"Raw directory not found: {raw_root}")
        return 1

    region_dirs = sorted(d for d in raw_root.iterdir() if d.is_dir())
    if not region_dirs:
        print(f"No region subdirectories found under {raw_root}")
        return 1

    print(f"=== Stage 1: parsing XMLs into per-region CSVs ===\n")
    for region_dir in region_dirs:
        process_directory(region_dir, csv_root, region=region_dir.name)

    print(f"\n=== Stage 2: merging per-region CSVs ===\n")
    merge_per_region_csvs(csv_root, merged_csv_path)

    print("Pipeline complete.")
    print()
    print("Next steps:")
    print("  1. python scripts/database_creation.py     # rebuild DuckDB")
    print("  2. python -m functions.feature_view        # rebuild view")
    print("  3. Run null-count diagnostic to confirm null_flow_dk2 dropped")
    return 0


if __name__ == "__main__":
    REPORT_TYPE = "physical_transmisions" 
    sys.exit(main(REPORT_TYPE))