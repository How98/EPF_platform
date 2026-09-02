# epf — day-ahead electricity price forecasting

Energy-market app that downloads **ENTSO-E Transparency** market data and **Open-Meteo**
weather straight into a **DuckDB** database, browses/manages it through a **Streamlit**
dashboard, and (next stage) runs day-ahead price forecasting models on top.

Bidding zones: DK1, DK2, DE_LU, NO2, NL, GB, SE3, SE4.

## Layout

```
epf/                  installable package (pip install -e .)
├── data/             entsoe.py · weather.py · database.py  (download → DuckDB)
├── features/         region-generic feature view + artifact builder (per-region configs)
├── models/           lear · lightgbm · xgboost · dnn · dnn_multi · ddnn
│                     (+ residual.py: AR correction; param_store.py: per-season
│                     best-hyperparameter store; _nets.py: shared MLP/trainer)
├── evaluation/       walk-forward harness, metrics, DM tests, cross-run analysis
└── ui.py             Streamlit helpers (DB path, queries, live logs)
app/                  Streamlit entry points (Home + pages/)
configs/              weather_config.yaml (sampling points) + model/eval YAMLs
scripts/              CLI entry points
data/database/        energy.duckdb — managed ONLY via the Data Manager page
results/              forecast run artifacts (visualised by the Forecasts page)
docs/                 project context / handoff notes
```

## Setup

```bash
python -m venv venv
./venv/bin/pip install -e .          # core: data pipeline, feature build, Data pages
./venv/bin/pip install -e ".[ml]"    # + models, evaluation and the Forecasts page
./venv/bin/pip install -e ".[dev]"   # + pytest
```

ENTSO-E needs an API token in `.env` at the project root (Open-Meteo needs no key):

```
ENTSOE_API_TOKEN=your-token
```

## Run the app

```bash
./venv/bin/streamlit run app/Home.py
```

- **Data Manager** — create/empty/delete the database; download ENTSO-E reports and
  weather (Forecast = archived model runs, Actual = ERA5) with Year/Month/Custom periods.
- **Data Explorer** — browse any table with filters and charts (capped 1-year window).
- **Forecasts** — run a walk-forward evaluation from the UI (region config + model +
  optional residual-AR correction, live logs) and visualise runs under `results/*/`.

## CLI commands

```bash
# One-off weather-table split migration (idempotent; app closed — DuckDB is single-writer)
./venv/bin/python -m scripts.migrate_weather_split --db "data/database/energy.duckdb"

# Build a region's feature view + engineered feature artifact (app closed —
# the view is created inside the DB). One config per region; copy
# configs/dk1_features.yaml to model another bidding zone.
./venv/bin/python -m scripts.build_features --config configs/dk1_features.yaml

# Walk-forward model evaluation on a feature artifact (needs [ml] extras)
./venv/bin/python -m scripts.run_evaluation --config configs/evaluation.yaml

# Cross-run comparison artifacts under results/analysis/
./venv/bin/python -m scripts.run_results_analysis
```

## Tests

Offline pytest suite (no network, throwaway DBs on a temp path only):

```bash
./venv/bin/pytest
```

Python usage from anywhere (editable install, no path hacks):

```python
from epf.data.entsoe import ReportConfig, download_all_reports
from epf.data.weather import download_all_weather
from epf.data.database import create_database, add_entsoe_reports, add_weather
```

## Rules of the house

- **Never** create, delete, overwrite, or point tests at `data/database/energy.duckdb`
  (or anything under `data/database/`). The database is operated only by the user through
  the Data Manager page. Tests use throwaway DBs under a temp path.
- ENTSO-E requests are chunked to ≤1 year; all download windows use **exclusive** end dates.
- DuckDB is single-writer: close the app before running CLI tools against the DB.
