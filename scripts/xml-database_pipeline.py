import sys
from pathlib import Path
 
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
 
from functions.csv_pipeline import build_all_merged_csvs
 
 
if __name__ == "__main__":
    summary = build_all_merged_csvs()
    n_failed = (summary["status"] == "error").sum()
    sys.exit(1 if n_failed > 0 else 0)
