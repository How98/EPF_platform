# epf — electricity price forecasting platform

A forecasting platform for European electricity markets, deployed on Railway:

- **Day-ahead price forecasts** for DK1 every morning, before the auction (LEAR with
  residual-AR correction and a distributional DNN with prediction intervals).
- **Live imbalance-price forecasts** for DK1, issued every 15 minutes, 15 minutes before
  each quarter opens, with a calibrated quantile grid.
- **A simulated battery** (1 MW / 2 MWh) dispatched on those forecasts every quarter.
- **A Streamlit dashboard** for the forecasts, the battery, model performance and the
  market data behind them.

Data comes from **ENTSO-E Transparency** (prices, load, generation, flows, capacities),
**Energinet / Energi Data Service** (imbalance prices, mFRR/aFRR, 1-minute system
state), **Open-Meteo** (archived weather forecasts and ERA5 actuals) and **Yahoo Finance**
(TTF gas, EUA carbon proxy), stored in **DuckDB**. Bidding zones seeded: DK1, DK2, DE_LU,
NO2, NL, GB, SE3, SE4; the feature pipeline is region-generic, and DK1 is the configured
zone.

This started as a master's thesis (delivered) and continues as the deployed product.

## Results

Walk-forward backtests with daily refits; significance by Diebold-Mariano.

| Product | Model | Score |
|---|---|---|
| Day-ahead price (hold-out 2026-06-23 → 09-25) | `ddnn` (distributional DNN) | MAE 24.00 €/MWh, CRPS 12.10 |
| | `lear` | MAE 25.01 €/MWh |
| Imbalance price, h = 15 min (2025-12-01 → 2026-10-07) | `two_stage` (served) | MAE 42.85 €/MWh, rMAE 0.825 vs the DA spot |
| Battery on the served imbalance forecast (245 days) | MILP, 90 % round trip, ≤ 1 cycle/day | 297 €/day, +89 €/day vs dispatching on the DA spot (p 3e-12) |

Read the battery figures with the [caveats](#caveats) below.

## How it runs

One Railway service, one process (`run.py`): scheduler threads plus the Streamlit
server. DuckDB allows one process per file and a Railway volume attaches to one
service, so the jobs run as threads inside the web process; anything that loads the
model stack (LightGBM, PyTorch) runs as a subprocess that never opens the database.

| Job | When (UTC) | What |
|---|---|---|
| Daily day-ahead | `EPF_DAILY_UTC_HOUR` (09:00 on Railway) | download → rebuild features → forecast tomorrow → store; one targeted retry if a feed is late |
| Future-known top-up | 13:00, hourly retries to ~21:00 | tomorrow's settled prices, load and wind/solar forecasts (the imbalance features need them from local midnight) |
| Imbalance quarter | every quarter + 5 s | refresh the Energinet feeds → predict → fallback chain (E2 → E1 → spot) → PIT-remapped quantiles → battery dispatch → daily drift report |
| Imbalance fit | 00:35 | refit both imbalance models on every published quarter |

Live forecasts, battery decisions and drift reports go to a separate
`forecasts.duckdb` beside the market database, so repairing market data never touches
forecast history.

## Layout

```
epf/                  installable package (pip install -e .)
├── data/             entsoe · energinet · weather · fuel → database (DuckDB) · forecasts DB
├── features/         region-generic hourly feature view + artifact builder;
│                     15-minute imbalance features
├── models/           lear · lightgbm · xgboost · dnn · dnn_multi · ddnn / ddnn_row ·
│                     two_stage, on one BaseForecaster lifecycle (+ heads, residual AR,
│                     per-season best-params store)
├── evaluation/       walk-forward runner, metrics, Diebold-Mariano, recalibration,
│                     cross-run analysis
├── live/             the deployed jobs: daily · quarter · serve · dispatch · drift ·
│                     models (fit/predict subprocess)
├── battery.py        MILP model-predictive battery (scipy.optimize.milp)
└── ui.py             Streamlit helpers
app/                  Home.py (navigation) · shell.py · views/
configs/              per-region features, per-model YAMLs, evaluation, battery, best params
scripts/              CLI entry points
run.py                container entry point (scheduler threads + Streamlit)
docs/                 project context, imbalance/battery project, config decisions
```

## Setup

Python 3.14.

```bash
python -m venv venv
./venv/bin/pip install -e .          # core: data pipeline, feature build, data pages
./venv/bin/pip install -e ".[ml]"    # + models, evaluation and the performance pages
./venv/bin/pip install -e ".[dev]"   # + pytest
```

ENTSO-E needs an API token in `.env` at the project root (the other sources need no key):

```
ENTSOE_API_TOKEN=your-token
```

## Run the app

```bash
./venv/bin/streamlit run app/Home.py       # the dashboard only
./venv/bin/python run.py                   # dashboard + scheduled jobs, as deployed
```

- **Forecast** — *Day-ahead price* (forecasts with intervals, settled prices, per-MTU
  table) and *Model performance* (backtest comparison).
- **Balancing & battery** — *Imbalance price* (live forecasts vs realised) and *Battery
  dispatch* (decisions, state of charge, revenue).
- **Market data** — one page per domain: prices (incl. fuel and carbon), load,
  generation, transmission, balancing, weather.
- **System** — *Platform status*.
- **Operations** (hidden when `EPF_READONLY=1`) — *Data Manager* (create the database,
  download any source/period), *Run a forecast*, *Hyperparameters*.

## CLI commands

Close the app before commands that write to the database (DuckDB is single-writer).

```bash
# Features
./venv/bin/python -m scripts.build_features --config configs/dk1_features.yaml
./venv/bin/python -m scripts.build_imbalance_features [--config ...] [--tail-days 2]

# Backtests and analysis (needs [ml])
./venv/bin/python -m scripts.run_evaluation --config configs/evaluation.yaml --model lear
./venv/bin/python -m scripts.run_evaluation --config configs/evaluation_imbalance.yaml --model two_stage
./venv/bin/python -m scripts.run_results_analysis --runs LEAR=results/lear_h2026 LightGBM=results/lightgbm_h2026
./venv/bin/python -m scripts.run_battery [--config configs/battery.yaml]
./venv/bin/python -m scripts.recalibrate_quantiles --run <imbalance run>

# The deployed jobs, one run each
./venv/bin/python -m scripts.daily_update [--future-known-only | --retry]
./venv/bin/python -m scripts.imbalance_update [--seed-backtest]
./venv/bin/python -m scripts.imbalance_live fit | predict --target "..." | parity --day 2026-06-15

# Tools
./venv/bin/python -m scripts.measure_publication_delay --hours 4     # Energinet publication delays
./venv/bin/python -m scripts.repair_prices --zones DE_LU             # split ENTSO-E price sequences
```

## Configuration

Environment variables (all optional locally; set on Railway):

| Variable | Purpose |
|---|---|
| `EPF_DB_PATH` | market database (default `data/database/energy.duckdb`; the forecasts DB sits beside it) |
| `EPF_FEATURES_DIR`, `EPF_RESULTS_DIR`, `EPF_OPERATIONAL_DIR`, `EPF_PARAM_STORE` | artifact, backtest, live and best-params locations (on the volume when deployed) |
| `EPF_READONLY` | public read-only app: hides the Operations pages |
| `EPF_DAILY_UTC_HOUR`, `EPF_DAILY_RETRY_MINUTES`, `EPF_DAILY_DAYS_BACK`, `EPF_DAILY_MODELS` | daily day-ahead job (must run before the auction) |
| `EPF_PRICES_UTC_HOUR` | future-known top-up hour (−1 disables) |
| `EPF_ENABLE_IMBALANCE`, `EPF_IMBALANCE_THREADS` | live imbalance job and its LightGBM thread cap |
| `EPF_RUN_ON_BOOT`, `EPF_DISABLE_SCHEDULER`, `EPF_LOG_LEVEL` | boot behaviour and logging |

Why each config value is what it is: `docs/config-decisions.md`.

## Tests

Offline pytest suite (no network, throwaway databases on a temp path only):

```bash
./venv/bin/pytest
```

## Caveats

- **This is a market analysis, not an operating proposal.** Deliberately taking
  imbalance positions is regulated and can be penalised; running this battery strategy
  needs BRP status and prequalification.
- Reserve markets need prequalification and impose availability obligations that a
  price-taker model does not capture.
- Battery revenue is very sensitive to round-trip efficiency and the cycle limit; the
  figures above assume 90 % and one cycle per day (the ordering of the models holds at
  85–95 % and two cycles per day).
- The imbalance backtest window is about ten months (the single pricing rule only
  applies from 2025-03-19), and some publication-delay assumptions rest on a few days of
  observation.

## Rules of the house

- **Never** create, delete, overwrite, or point tests at `data/database/energy.duckdb`
  (or anything under `data/database/`). It is operated only by the user through the Data
  Manager page. Work on a copy selected with `EPF_DB_PATH`; tests use throwaway DBs.
- ENTSO-E requests are chunked to ≤ 1 year; all download windows use **exclusive** end
  dates.
- No input is used before it is published: every feature (and every price the battery
  plans on) must be available at the time the forecast is issued.
