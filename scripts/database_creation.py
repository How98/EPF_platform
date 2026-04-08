import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from functions.database_creator import build_database

CURRENT_DIR = Path(__file__).parent

if __name__ == "__main__":
    csv_dir = CURRENT_DIR / "../data/data_csv_merged/"
    db_path = CURRENT_DIR / "../data/database/ENTSOE.db"
    weather_csv_dir = CURRENT_DIR / "../data/weather/processed/"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    build_database(csv_dir, db_path, extra_dirs=[weather_csv_dir])