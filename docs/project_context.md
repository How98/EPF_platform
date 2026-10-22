# Project Context — master_thesis

_Last updated: 2026-10-22_

Handoff document: what this project is, how it is structured, what binds, and what to
do next. Sections 1–10 are durable reference. **Section 11 is the open work**, including
the code-quality refactor backlog (§11.2). Section 12 keeps only the decisions that still
bind; superseded detail lives in git history. The imbalance/battery product has its own
doc: `docs/imbalance-battery-project.md`. Per-config key rationale:
`docs/config-decisions.md`.

---

## 1. ⚠️ Critical instructions

**Never touch the user's database.** Do not create, delete, empty, overwrite, move, or
run tests against `data/database/energy.duckdb` or any DuckDB file under
`data/database/`. It is operated **only by the user**, through the Data Manager page.
(`data/database/energy copy.duckdb` is the user's own backup: hands off.)

- Code that needs a database uses a throwaway one under pytest `tmp_path` / the
  scratchpad. A past session destroyed the user's data by pointing tests at the real path.
- DB-reading tests may read `data/database_for_tests/energy.duckdb`.
- Tasks that change data work on the **working copy** `data/database_dev/energy.duckdb`,
  selected with `EPF_DB_PATH` (unset → `data/database/energy.duckdb`). Swapping copy and
  original is the user's call.
- `tests/conftest.py` redirects the best-params store to `tmp_path` for every test (a
  past suite wrote synthetic tuning into the real store).

**Git is manual.** The assistant never commits, stages or pushes; it stops and asks.

**DuckDB is single-writer per process** — close the Streamlit app before any CLI run
that writes to the DB.

**Working style (Guillermo):** address him by name; surface design/judgment calls with
a recommendation before implementing; in a new chat give a written status preview and
wait for approval before acting. Decisions and their why go in `docs/`, not in code or
config comments; logs are one informative line per step.

---

## 2. What this project is

A **day-ahead electricity price forecasting** platform for European bidding zones,
deployed on Railway, plus a **live imbalance-price forecaster driving a simulated
battery** for DK1. The master thesis is **delivered**; the project continues as the
deployed product, so the test for a change is "does it change what the product does",
not "does it change a thesis claim".

Sources: **ENTSO-E Transparency** (prices, load, generation, flows, NTC, A84 balancing),
**Open-Meteo** weather (forecast = archived model runs; actuals = ERA5), **Yahoo
Finance** fuel & carbon (TTF gas, EUA proxy), **Energinet / Energi Data Service**
(imbalance prices, mFRR/aFRR/FCR, `PowerSystemRightNow` 1-min).

Data lands in **DuckDB**, is browsed in a **Streamlit** dashboard, compiled into
per-region **parquet feature artifacts**, and forecast by model families scored through
one walk-forward harness. Bidding zones seeded: DK1, DK2, DE_LU, NO2, NL, GB, SE3, SE4.
Only **DK1** has feature configs.

---

## 3. Repository layout

All importable code is the installable **`epf`** package (`pip install -e ".[ml,dev]"`).
The one `sys.path` insert is in `app/Home.py` (so `shell` and `views.*` resolve).

```
epf/
├── __init__.py      project paths (env-overridable: DB_PATH, RESULTS_DIR, FEATURES_DIR,
│                    OPERATIONAL_DIR, PARAM_STORE_PATH), READONLY
├── ui.py            Streamlit helpers (connect, run_query, introspection, live_log)
├── logs.py          setup_logging for the service processes
├── battery.py       MILP/MPC battery (scipy.optimize.milp), delivery_day
├── data/            entsoe · weather · fuel · energinet · database · forecasts
├── features/        feature_view · build_features · imbalance · lags · calendar · validation
├── models/          base · _nets · param_store · lear · gbdt · lightgbm_model ·
│                    xgboost_model · dnn · dnn_multi · heads · ddnn (ddnn + ddnn_row) · two_stage ·
│                    residual
├── evaluation/      splits · runner · metrics · statistics · benchmarks · reports ·
│                    orchestrate · compare · run_analysis · viz · palette · mtu · recalibration
└── live/            the deployed jobs: daily (day-ahead) · quarter (imbalance) · serve ·
                     dispatch · drift · tables · paths · models (fit/predict subprocess)
app/                 Home.py (st.navigation router) · shell.py · views/
configs/             features, per-model YAMLs, evaluation(_imbalance), operational,
                     battery, weather_config, best_params, experiments/
scripts/             operational_forecast · build_features · build_imbalance_features ·
                     run_evaluation · run_results_analysis · run_battery ·
                     recalibrate_quantiles · measure_publication_delay · repair_prices ·
                     migrate_weather_split; daily_update · imbalance_update · imbalance_live
                     are CLI shims over epf.live
run.py               container entry point (scheduler threads + Streamlit, one process)
tests/               offline pytest suite (no network, tmp_path DBs only) — 170 tests
```

**Layering rule:** `data` → `features` → `models` → `evaluation` → `live` → `app`.
Nothing below the app layer imports `epf.ui`; nothing in `epf` imports `scripts` (the
daily job runs `scripts.operational_forecast` as a subprocess).

---

## 4. Data pipeline (`epf/data/`)

DataFrame-first: downloaders return pandas DataFrames that `database.py` ingests.

- **`entsoe.py`** — zone reports (`day_ahead_prices`, `day_ahead_load_forecast`,
  `total_load`, `generation_by_type`, `day_ahead_solar_wind`, `water_reservoirs`,
  `balancing_energy_prices`) and border reports (`physical_flows`,
  `scheduled_transmissions`, `forecasted_transfer_capacities`). Requests chunked ≤ 1 year;
  `period_end` exclusive; borders are real interconnectors only. Timestamps come from
  `<position>` with curveType **A03** held to the Period end (§12, 2026-09-22). A44
  sequence 1 goes to `day_ahead_prices`, any other sequence to
  `day_ahead_prices_other_sequences`. The ENTSO-E token is masked in logs.
  Known inconsistency: `SE4` is commented out of `ZONE_LABELS` but present in
  `INTERCONNECTORS`/`REAL_BORDERS` and the region seed. DE_LU's A84 needs its
  control-area EIC mapped before use.
- **`weather.py`** — Open-Meteo, config-driven (`configs/weather_config.yaml`), one or more
  sampling points per region, each with its own variables. `source="forecast"` (history
  from ~late 2022) or `"actuals"` (ERA5; its 100 m wind is stored as `wind_speed_120m`).
- **`fuel.py`** — Yahoo Finance daily closes: `ttf_gas` (`TTF=F`) and `eua_co2` (`CO2.L`,
  an EUA proxy; history from Nov 2021). End exclusive.
- **`energinet.py`** — Energi Data Service, no key. `EDS_DATASETS`: `ImbalancePrice` →
  `imbalance_prices`, `MfrrEnergyActivationMarket` → `mfrr_energy_activation` (15 min,
  from 2025-03-04), capacity datasets (hourly), `FcrDK1`, and `PowerSystemRightNow` →
  `power_system_rt` (1 min). Requests pass `timezone=UTC`. **Rate limit:** ~8 calls/min
  already earn a 120–300 s 429 ban, so calls are paced `REQUEST_INTERVAL_SEC` = 15 s.
- **`database.py`** — schema and all DB operations. Ingest is a **fill-missing upsert**
  (existing non-null values kept); `add_entsoe_reports(..., overwrite=True)` exists for
  repairs. `WRITE_LOCK` (RLock) is taken per write inside `_insert_df` and around view
  DDL, so the quarter job can write while the daily job holds a connection.
  The DDL is generated from `ZONE_TABLES` / `BORDER_TABLES` (plus three hand-written
  tables); `apply_schema` (all CREATE IF NOT EXISTS) runs once per process at its entry
  point (run.py boot, the daily/quarter CLIs, the Data Manager), so a new table needs
  no migration.
- **`forecasts.py`** — the **forecasts database** `forecasts.duckdb` beside the market DB,
  attached to every connection as `fc` (`connect`). Holds every live forecast (§11.1).

---

## 5. Database

- Market DB keyed `(timestamp_utc, region)` for zone tables, `(timestamp_utc,
  from_region, to_region)` for borders, `(timestamp_utc, region, point)` for weather
  (`weather_forecast` / `weather_actuals`), `(timestamp_utc, series)` for `fuel_prices`.
- Forecasts DB (`fc.*`): `imbalance_forecasts`, `imbalance_pit_map`, `battery_dispatch`,
  `imbalance_drift`, `da_forecast_runs`, `da_forecasts`. Every table carries `region`.
- **A03 bug status:** DBs built before 2026-09-22 hold shifted ENTSO-E values. The dev
  copy and the Railway volume are repaired; `data/database/` is **not**.
  `scripts/repair_prices.py` (DE_LU, DK2 sequences) likewise only run on the dev copy.
- The dev file is mostly primary-key index (0.23 GB data, ~1.34 GB indexes); a rewrite
  recovers the dead space from the overwrite re-ingest (optional compaction script).

---

## 6. Day-ahead feature pipeline (`epf/features/`) — region-generic

One YAML per zone (`configs/dk1_features.yaml`) holds all region specifics.

- **`feature_view.py`** — `ViewSpec.from_yaml` + `build_feature_view` →
  `vw_<region>_hourly_features`. **Every source is averaged to the UTC hour**; the target
  hour must be complete (4 quarters, or one native-hourly row), else dropped. The spine is
  `priced UNION ALL <future hours>`, keyed off the day-ahead load forecast of **any**
  configured zone, so unpriced hours exist to forecast. `GEN_COLS_COALESCE_ZERO` turns a
  NULL dispatchable/idle plant into 0 (wind and `other_renewable` stay NULL → row dropped).
  `WX_PERIOD_END_COLS` (`ssrd_wm2`, `precipitation_mm`) are re-stamped one hour earlier.
- **Weather columns:** `wx_fc_<var>_<zone>_<point>` (admissible day-ahead) feed the
  features; `wx_act_*` is only a leakage guard and the `wx_fc_fallback_actuals` COALESCE
  for the pre-forecast-archive era (ERA5 publishes ~5 days late).
- **Fuel** joins lagged-only (`lag_{24,48,168}`), with a bounded trailing carry
  (`trailing_hours: 96`) — the only exemption from the no-trailing-fill rule.
- **`build_features.py`** — fills → lags → future-known passthrough → calendar → warm-up
  trim → no-NaN drop → validation gates. Column lists accept fnmatch globs.
  **No trailing fill:** fills bridge interior gaps only, never past a column's last real
  value. `forward_until=` (operational builds only) **drops a feature column** with a gap
  in the hours to forecast instead of dropping those hours; dropped names ride in
  `attrs["forward_dropped"]` → `forward_dropped` in the run's metadata.yaml →
  `degraded_without` in `fc.da_forecast_runs` → a warning on the Day-ahead page.
- **`validation.py`** — unique index, no leakage, no feature NaN (continuity gates
  deliberately not run: genuine publication gaps would fail valid data).
- **`imbalance.py`** — the 15-minute imbalance artifacts (see the imbalance doc):
  realized series lagged in quarters and checked against publication delay + `h`
  (`assert_lead_time_admissible`), `realtime:` 1-min windows, incremental tail rebuild
  (`splice_artifact` / `write_artifact`).

---

## 7. Model families (`epf/models/`)

All families implement `fit(X, y)` / `predict(X)` and are resolved by `@register(name)`.

| Family | Shape | Notes |
|---|---|---|
| `naive_last_week`, `da_spot`, `persistence` | benchmarks | Runner/config choice (`artifact.benchmark`). |
| `lear` | 24 per-hour regressions | LASSO / elastic net, arcsinh-median scaling, unfiltered. |
| `lightgbm`, `xgboost` | per-row, global | Native categoricals, Berhu objective, MI top-k filter. |
| `dnn` | per-row MLP | Seed ensemble. |
| `dnn_multi` | per-day, 24 outputs | Lago-canonical curated input widened ×24. |
| `ddnn` | per-day, 24×k | Distributional (Marcjasz et al. 2023): Normal / JSU head, NLL, linear target scaler, qEns. **Served day-ahead.** |
| `ddnn_row` | per-row, k | `dnn` body + `ddnn` head; `min_tail` floor. Retired from imbalance serving. |
| `two_stage` | per-row | Regime classifier + per-side quantile spread regressors. **Served imbalance model.** |

Cross-cutting:
- **Berhu loss** for every formerly MAE-trained family; δ = median |residual| recomputed
  each batch/round; early stopping and Optuna select on the same loss; trees anchored at
  mean(y). Imbalance overrides to L1 via `model_overrides`.
- **Seasonal best-params store** (`param_store`, `EPF_PARAM_STORE`): one entry per
  (model, region, season); a stored season is never re-searched. `two_stage` can key by
  month (`tuning.period: month`).
- **MI top-k pre-filter** with `always_keep` protecting calendar and `fuel_*` (guarded by
  `tests/test_feature_filter.py`).
- **Residual-AR** wrapper (`<base>_ar`), refused for distributional families
  (`distributional = True`: `ddnn`, `ddnn_row`, `two_stage`).
- `orchestrate.PER_DAY_FAMILIES` refuses `dnn_multi`/`ddnn` on a lead-time artifact.

---

## 8. Evaluation harness (`epf/evaluation/`)

- `splits.py` walk-forward, daily recalibration (`recalibration_step_hours: 24`).
- `runner.py` → `forecasts.parquet` (`y_true`, `y_pred`, benchmark, block, members,
  `y_pred_base`; distributional: `y_q###`, `y_pred_mean`, `crps`; two_stage's
  regime diagnostics), one column per field of the `Forecast` that `predict` returns.
  `y_pred` is the median for distributional models.
- `metrics.py` MAE/RMSE/sMAPE/rMAE + CRPS/pinball/coverage/Kupiec/PIT coverage.
- `statistics.py` Diebold-Mariano with HAC + HLN correction (as `forecast::dm.test`).
- `reports.py`, `orchestrate.py` (single config → run path), `compare.py` /
  `run_analysis.py` / `viz.py` / `palette.py` (cross-run analysis, thesis figures; the
  palette maps any family name onto a colour, no whitelist), `mtu.py`
  (`hourly_to_quarters`: ramp split of hourly forecasts into 15-min MTUs for display).

---

## 9. Frontend (`app/`)

`streamlit run app/Home.py` (venv). Organised by market domain under one context bar.

- `Home.py` — router only: sections *Forecast · Market data · Balancing & battery ·
  System · Operations*; **Operations is not built when `EPF_READONLY`**.
- `shell.py` — `context_bar()` (zone · delivery day ◀ ▶ · CET/UTC · Native MTU / Hourly
  mean), state in `st.query_params`; `chart()` (Altair, `step=True` for per-MTU series,
  `bands=` for intervals), `kpi_row`, `hour_table`, `goto_day`. **The only module that
  leaves UTC.** `window_utc()` builds both ends from dates (23/25-h DST days).
- `views/day_ahead.py` (landing: KPIs, settled steps, LEAR/DDNN/naive forecast with DDNN
  bands, MTU table), `views/domain.py` (all six market-data pages from one renderer; a
  page opens on exactly one populated series), `views/performance.py` (backtests only),
  `views/imbalance.py` + `views/battery.py` (live tables, DK1), `views/overview.py`,
  `views/operations.py` (Data Manager, own READONLY guard), `views/run_forecast.py` and
  `views/hyperparameters.py` (dev only).
- `shell.chart()`: clicking an MTU shades it (slate) and writes its time and every
  series' value on the chart; a second click clears it, double-click clears all. Pure
  Vega, no Streamlit rerun (the rerun-per-click version lagged and could not highlight
  the table row without it). The selection keys on a UTC `mtu` string (the autumn DST
  hour repeats in display time). `spans=` shades whole MTUs by kind (battery trades).
- Imbalance page: no served-by strip (source/status are table columns); a caption
  explains Served / E2 / E1 / DA spot for web visitors; the drift check is a note at
  the bottom: status, what it means, regime shares vs training and the MAE ratio.
- Battery page: imbalance price with the traded quarters shaded (green sold, red
  bought), net power, SoC, and a 7-day revenue waterfall in 4-hour blocks of market time
  (each block starts where the previous one left the running total; per-trade bars
  over 7 days were too thin to read).
- Charts: Altair for the app; matplotlib for thesis figures only. No Plotly, no custom CSS.

---

## 10. Environment

- Python 3.14 venv at `venv/`; CPU-only torch in `requirements.txt`, which pins
  every package (transitive included) so a redeploy installs the tested set (§11.3,
  2026-10-22). Local `venv/` is not pinned: test upgrades there, then re-pin.
- `ENTSOE_API_TOKEN` in `.env` (rotate after the token-masking deploy — §11.3).
- Railway env: `EPF_DB_PATH=/app/data/energy.duckdb`,
  `EPF_{FEATURES,RESULTS,OPERATIONAL}_DIR=/app/data/...`,
  `EPF_PARAM_STORE=/app/data/best_params.yaml`, `EPF_READONLY=1`,
  `EPF_ENABLE_IMBALANCE=1`, `EPF_DAILY_UTC_HOUR` (pre-auction, 9 on Railway — the code
  default 13 is post-auction and produces no forward hours), `EPF_DAILY_RETRY_MINUTES`,
  `EPF_PRICES_UTC_HOUR` (13), `EPF_DAILY_MODELS`, `EPF_IMBALANCE_THREADS` (4),
  `EPF_LOG_LEVEL`, `EPF_DUCKDB_THREADS` (4) / `EPF_DUCKDB_MEMORY_LIMIT` (1GB) — §11.1
  Memory. The volume is mounted at **`/app/data`** (not `/data`).
- See `README.md` for setup and CLI commands.

**Artifacts / store (2026-10):** day-ahead `features_dk1_hourly.parquet` (hourly-mean,
post-A03-repair); imbalance `features_dk1_imbalance_15min.parquet` (E2, 118 cols) and
`_e1.parquet` (fallback). `configs/best_params.yaml` holds all four seasons for
`lightgbm`, `xgboost`, `dnn`, `dnn_multi`, `ddnn` (dk1, tuned 2026-09-26) and
`two_stage/dk1_imbalance`.

---

## 11. Open work

### 11.1 Deployed system (Railway, `prod`) — how it runs

One service, **one process** (`run.py`), forced by three verified constraints: Railway
volumes cannot be shared between services; DuckDB refuses a second process on the file
(even read-only); Streamlit runs a page only when a browser connects. So `run.py` starts
scheduler threads, then hands off to `streamlit.web.bootstrap.run` in the same process.
DB work runs in-process; anything that loads the model stack runs as a **subprocess**
that never opens DuckDB.

- **Daily day-ahead job** (`epf.live.daily.run_once`, `EPF_DAILY_UTC_HOUR`):
  download trailing window → rebuild artifact → `report_freshness` → forecast
  subprocesses (`scripts/operational_forecast.py`, `--trailing-days 1`) → `store_runs`
  loads the run folders into `fc.da_forecast_runs` / `fc.da_forecasts` and deletes them.
  A download failure aborts before the models; no forward hours → models skipped.
  Targeted retry `EPF_DAILY_RETRY_MINUTES` after the scheduled start re-downloads only
  the feeds behind missing columns (`sources_for`) and re-forecasts if the reach moved.
- **Afternoon future-known top-up** (`refresh_future_known`, 13:00 UTC): the tables in
  the imbalance config's `future_known` (settled prices, load forecast, TSO wind/solar
  forecast) for every zone; retried hourly (`TOPUP_ATTEMPTS`, last ~21:00 UTC) until
  every column covers every hour of tomorrow's DK1 local day, then ERROR. The wind/solar
  forecast is published after the morning job, so without it the imbalance job falls
  back from local midnight to 09:00 UTC (fixed 2026-10-17).
- **Imbalance job** (opt-in `EPF_ENABLE_IMBALANCE=1`): every quarter + 5 s, daily fit
  00:35 UTC — see the imbalance doc.
- Day-ahead page shows each hour from the **first** run that forecast it
  (`latest_da_forecast`, as published before its auction).
- **Logging:** stdout, one JSON line per record on Railway (alerts filter on
  `@level:warn` / `@level:error`); `epf` library at WARNING; one line per step.
- Boot migration `run._migrate_forecasts` (idempotent) moves legacy imbalance tables and
  run folders into the forecasts DB.
- **Memory (2026-10-19).** Idle was 1.6–2.5 GB, billed as RAM. A container
  snapshot at 1.56 GB: 464 MB anon (process heap), 680 MB file page cache (558 MB
  inactive: the DuckDB file and parquet reads), ~410 MB kernel. Two levers, no change
  to any output: `run._release_memory` (`malloc_trim(0)`) after every scheduled job,
  since glibc keeps freed heap otherwise (local replay of the daily build: retained
  heap grew 349 → 435 MB over 3 runs; trimmed it stays ~250 MB); and every DuckDB open
  goes through `database.connect` with `EPF_DUCKDB_THREADS` / `EPF_DUCKDB_MEMORY_LIMIT`
  (unset locally = DuckDB defaults, sized from the host). One helper because DuckDB
  rejects a second open of a file with a different config
  (`test_every_open_shares_the_duckdb_limits`). Cost measured: feature build 1.7 → 2.5
  s at 4 threads (24-core dev box; Railway caps at 8 vCPU); a query over the limit
  spills to disk. `MALLOC_ARENA_MAX=2` rejected (worse: 758 MB retained). Page cache:
  Railway bills it (`memory.current` 1.555 GB incl. the cache = the billed metric,
  1.61 GB); `_release_memory` also drops the cached pages of every file under the data
  directory (`posix_fadvise(DONTNEED)`, ~14 ms). Measured on NVMe: the daily build
  caches 325 MB of the DB; cold after a drop it is +50 ms, a page query +17 ms (slower
  on the Railway volume: the first page view after a job pays the disk read).
- Still DK1-specific: battery delivery-day TZ (`epf.battery.LOCAL_TZ`) and the app's
  display TZ (`shell.MARKET_TZ`).

### 11.2 Code-quality refactor backlog (thermo-nuclear review, 2026-10-14)

Review of `prod` vs `main`, focused on `epf/models/*`, `run.py` and the live scripts.
Verdict: no correctness blocker; the model layer re-implements one fit/tune/predict
lifecycle in six classes, and the production imbalance service lives in `scripts/`.
Order of value: **R1+R2 → R4 → R5 → R3 → R6 → R7** — all done 2026-10-17.

**R1 + R2 — done (2026-10-17), outputs bit-identical.** `BaseForecaster` owns one
lifecycle. fit = season → `prepare_inputs` → `_finite_rows` → MI filter (`_mi_target`
reduces a 2-D y) → `tail_split` → `_search` if the season has no stored params →
`_fit_final` → schema; predict = prepare → filter → schema check → `_predict`. Families
implement `prepare_inputs`, `_make_data(prep, split)`, `_train(data, params, seed) ->
(model, val_loss)`, `_fit_final`, `_predict`. Per-family validation floors kept as
`min_val_rows` (168 rows; dnn_multi 7 days; two_stage 1), so no validation size
changed. `epf/models/gbdt.py` holds `GBDTForecaster` + `cast_categorical` (domains in
`base.CALENDAR_CATEGORIES`); `dnn_multi` subclasses `dnn` (shared scaling, training,
ensembling, `_forward`). LEAR keeps its own fit (no search, no split) on the shared
predict. `two_stage` subclasses `BaseForecaster` for the store/season handling
(`_season_key`, `_save_tuned`) and keeps its own fit/predict; its `predict` reads only
attributes the live pickles already have. Verified by a parity harness (every family,
search + stored-params blocks, on real artifact slices): predictions, quantiles,
members, extra columns, tuning history and stored params identical; pre-refactor
`two_stage` pickles predict identically. Models pickled before the refactor of the
other families no longer load (none are persisted in production). 3025 → 2218 lines.

**R3 — done (2026-10-17), outputs bit-identical.** `epf/models/heads.py` holds the
distribution math and two heads: `PointHead` and `DistributionalHead(distribution,
levels, min_tail)`, each owning `n_outputs`, `loss_fn`, `y_scaler` and `decode(member
outputs, seeds, back) -> Decoded`. `DNNForecaster` picks the head from its
`distributional` class flag; `ddnn` / `ddnn_row` (epf/models/ddnn.py) are now two
registered subclasses of `dnn_multi` / `dnn` that set the flag. The qEns/median decode
exists once. `_last_quantiles` / `_last_mean_pred` exist only on distributional models
(orchestrate refuses residual-AR on them by that attribute).

**R4 + R5 — done (2026-10-17), live job bit-identical.** The service lives in
`epf/live/` (see §3); `scripts/{daily_update,imbalance_update,imbalance_live}.py` are
CLI shims, and the subprocesses run `-m epf.live.models`. PIT math moved to
`epf.evaluation.recalibration`. Now public: `battery.step`, `database.insert_df`,
`runner.forecast_columns`, `build_features.expand_column_globs` /
`assemble_lag_spec`. `tables.ensure_tables` creates the four live tables once at boot
(`run._migrate_forecasts`, and the CLI) and absorbs the old `migrate_live_tables`;
`tables.memo_row` is the one "stored, or compute + store" path (`dispatch`,
`check_drift`, `pit_map`); drift is two pure functions (`regime_drift`,
`served_quality`) under a thin I/O wrapper. Loggers keep the job names
(`imbalance_update`, …), so Railway log lines are unchanged.
- `DRIFT_REF` stays a constant: `results/` is gitignored and never reaches the
  container, so reading the backtest metrics at runtime would break the drift check.
  `test_drift_reference_matches_the_backtest_run` pins it to the run's metrics (0.5 %)
  wherever the run exists.
- **Bug fixed on the way:** the PIT-map calibration query and the drift check's served
  query had no `ORDER BY`; DuckDB's parallel join returns rows in arbitrary order, so
  the seeded randomised-PIT draw landed on different rows each run and the served
  quantile grid (and drift PIT coverage) was not reproducible. Both now order by
  timestamp. Changes the served quantiles at noise level from the next PIT map on.
- Verified with an end-to-end harness: 18 quarters (E2 served, local-midnight battery
  reset, spot fallbacks), boot migration, PIT map, dispatch and drift on a sandbox DB
  built from the dev copy, old code vs new: every table identical. `imbalance_live
  parity --day 2026-06-15`: 96 quarters × 109 columns, max |diff| 0.

**R6 — done (2026-10-17).** `run._daily(hour, job, retry_job, retry_every, attempts,
give_up, run_now)` is the one daily loop (day-ahead job: one targeted retry after
`EPF_DAILY_RETRY_MINUTES`; future-known top-up: hourly to 21:00 UTC, then ERROR);
retries are anchored to the scheduled start. `_daily_job(name, failure)` is the one
lazy-import + log-and-return-False wrapper. `_imbalance_scheduler` stays bespoke.
Retry log line is now "Tomorrow not complete — retry k/n in m min.". Pinned by
`test_daily_loop_retries_from_the_start_then_gives_up`.

**R7 — done where it paid (2026-10-17).** `ModelConfig` normalises `params=None` to
`{}` (no more `or {}`), `PreparedInputs.X/y` typed, one `DEFAULT_ONE_HOT` and
`BaseForecaster._one_hot_cols()`; the two_stage lambdas went in R1. **Deliberately not
done:**
- `two_stage._reg` keys `(side, ("q", alpha))`: the live job unpickles models fitted by
  the previous deploy; new keys would make every quarter fall back to spot until the
  00:35 refit (or need a compatibility shim). Revisit only together with a forced
  refit at deploy.
- `param_store.STORE_PATH` alias: it is the seam `tests/conftest.py` patches so no
  test can write the real store (a past suite did). Threading `path=` through every
  model to remove a one-line alias would weaken that guard.
- A frozen params dataclass per family: after R1 each key is read in one place.

**Earlier deferred cleanup — done (2026-10-17).** `scripts/run_results_analysis.py`
takes `--runs LABEL=DIR ... [--out]` (the naive is synthesised from the first run);
`tests/test_statistics.py` (DM at h = 1 equals scipy's one-sample t-test to 1e-10,
one-sided direction, pairwise NaN drop, HAC lag) and `tests/test_metrics.py` (point
metrics and Kupiec on hand-computed values); the runner ↔ model contract is written
once in `runner.ModelProtocol` and read once by `runner.forecast_columns` (the runner
and the live job both use it).

**`predict` returns a `Forecast` — done (2026-10-21).** Every model and benchmark
returns `epf.models.base.Forecast(y_pred, members, quantiles, mean, extra)` instead of
an array plus `_last_*` attributes the runner read with `getattr`. `heads.Decoded` is
gone (the heads build the `Forecast`); `ResidualCorrector` wraps it explicitly
(`y_pred_base` in `extra`) and lost its `__getattr__` forwarding; the distributional
check is the `distributional` class flag, enforced in `ResidualCorrector.__init__`.
`reports._hyperparameters` reads only `_best_params_history` / `_best_params` (the
removed probe looked for attributes no model has). forecasts.parquet columns and order
are unchanged. Pickled `two_stage` models keep loading: the stored state is unchanged,
only the class's `predict` return type is new.

**Code-quality pass — done (2026-10-21).**
- Dead code removed: `database.build_database` / `table_counts`,
  `load_feature_artifact`, `run_analysis.build_palette` / `load_runs` (the
  performance page uses `compare.load_all_runs` and `palette.palette_for`).
- `epf.live.daily`: the model lists are resolved once, in `run_models`; `--skip-download`
  is `run_once(download=False)`. **Fixed:** with `EPF_DAILY_MODELS` set,
  `--skip-download --models X` ran the env list, not X. `freshness()` (pure) and
  `report_freshness()` (logs) replace the `top=None` mode flag.
- `epf.data.database`: the DDL is generated from one table spec (a fresh DB's schema
  is identical, checked column by column). The schema is applied once per process at
  its entry point, not inside every ingest. **Fixed:** a failure inside
  `replace_day_ahead_prices` left the zone's delete applied in an open transaction; it
  now rolls back.
- Operational runs no longer rewrite metadata.yaml: `run_from_config` adds the region,
  and the artifact's `forward_dropped` was already in it (pandas keeps attrs through
  parquet); `ingest_run` reads `forward_dropped`.
- One copy of each shared rule: the regime rule lives in `epf/models/regimes.py`
  (numpy only), used by two_stage, the live fit's training shares and the drift
  check, which now reads `tol` from the fit's JSON instead of its own constant.
  The stored 99-percentile grid is `runner.PERCENTILES` / `PERCENTILE_COLUMNS`, used
  by the forecasts database, the live tables, serve and drift.
  `base.one_hot_inputs` is the per-row layout `dnn` and `lear` both build (prepared
  inputs checked identical). LEAR keeps its own per-hour fit: its hour array rides in
  `extras`, which the shared finite-row drop does not mask.
- Feature config grouped (Guillermo, option B): `lag_pools: {name: {lags_h, columns}}`
  replaces the seven `*_lags_h` / `*_columns_to_lag` pairs (the target is listed in
  `price`), and one `future_known` list replaces the four `future_known_*` lists.
  Pool order is artifact column order. A column in two pools now fails the build.
  Checked on the dev DB: same columns, order, index and `forward_dropped`; identical
  lag spec, warm-up and freshness report; values equal within DuckDB's run-to-run
  float noise (~1e-11, which the old code shows against itself).

### 11.3 Operations — state (2026-10-17)

All checks closed. Verified: forecasts-DB boot migration on Railway (4 tables, 40
day-ahead run folders, 2026-10-14 17:11 UTC), battery reset at local midnight,
`EPF_OPERATIONAL_KEEP_DAYS` removed, volume leftovers cleared, local scratch deleted.
Decided not to do (Guillermo): rotate the ENTSO-E token (logs are private, masking
deployed); alerts and volume backups (not on the Hobby plan); git history purge
(private repo, history kept); repair `data/database/` (unused — the Railway volume is
the live DB; the dev copy is the local working DB).

**Incidents 2026-10-22.**
- **Unpinned dependencies broke every DB write.** The 17:14 UTC redeploy of an
  unchanged commit (new API key) resolved `duckdb` 1.5.6 → **2.0.0** (and pandas
  3.0.6 → 3.1.0). DuckDB 2.0 refuses `con.register` while an earlier result is
  unconsumed, and `insert_df` reads its row count with `.fetchone()`, so every
  quarter failed (`ResourceInUseException`: no served row logged, no dispatch).
  Fix: `requirements.txt` pins every package, transitive included, to the last good
  build's set (10-19). Upgrading DuckDB to 2.x is a deliberate step: `.fetchone()`
  followed by more work on the same connection occurs in ~13 places.
- **ddnn hung silently in the 09:00 daily job.** LEAR finished 09:21; the ddnn
  subprocess then used no CPU and never exited until the container stopped at 17:43.
  `subprocess.run` had no timeout, so the daily thread blocked with no log line and
  no retry. Cause unknown (the child logged nothing; it ran fine 10-20 and 10-21 on
  the same build). Now each model subprocess has a 30-min timeout
  (`daily.MODEL_TIMEOUT_SEC`; ddnn takes ~6 min); on expiry it gets SIGABRT with
  `PYTHONFAULTHANDLER=1`, so its thread stacks reach the log, then the chain carries
  on (`store_runs`, retry). **If it recurs, read that stack dump.**

**To check after the 2026-10-17 deploy (future-known top-up fix):** an afternoon
`Future-known top-up: … complete` log line, and the 22:00 UTC quarter served by `e2`.
Then confirm the DK1 wind/solar day-ahead forecast lands inside the 13–21 UTC retry
window (on 2026-10-17 tomorrow's prices were out by ~11:00 UTC, the wind/solar
forecast not yet at 11:02).

**Local results:** `results/ddnn_h2026/` (the served day-ahead model's headline
backtest, §12 2026-09-26) was deleted by mistake; re-run it with
`scripts.run_evaluation --model ddnn` if the figures are needed. The Railway app does
not read it.

### 11.4 Later candidates (not committed to) — pick from here in later sessions

- **Second region** (e.g. `configs/de_lu_features.yaml`) to prove the region-generic
  pipeline; then make the battery delivery-day TZ (`epf.battery.LOCAL_TZ`) and the
  app's display TZ (`shell.MARKET_TZ`) region-driven. DE_LU needs its control-area EIC
  for A84 and the price-sequence repair first (§4).
- **Re-measure the decisions built on A03-bug symptoms:** `lag_pools.flow.lags_h: [72]`, option A
  (TSO RES forecasts lagged only), the coalesce-to-zero list (§12, 2026-09-22).
- **Outlier gate for ENTSO-E source glitches** (e.g. NL load forecast 2022-03-09 reads
  17–29 GW vs ~10.5 GW).
- **`ddnn` pEns** (mixture of the member distributions) next to qEns; **Ljung-Box with
  and without residual-AR**.
- **Frontend: FastAPI + React** (Lightweight Charts / AG Grid), Guillermo 2026-10-19:
  the planned later update, not Dash. Fits the one-process constraint (FastAPI serves
  the built files and the data from the process holding DuckDB). Streamlit stays until
  the app is for outside users, streaming, or multi-zone screens.
- **15-minute day-ahead option B** (a learned intra-hour shape) once more inputs are
  quarter-hourly.
- Imbalance side (details in `docs/imbalance-battery-project.md` ▶ RESUME HERE): drift
  revisit with October's data, CVaR / risk-aware dispatch.

---

## 12. Decisions that still bind

**2026-10-14 — forecasts database (decision 5, option A).** Live forecasts live in
`forecasts.duckdb` on the volume, ATTACHed as `fc`, so a market-DB repair or swap never
touches forecast history. History kept, no pruning. Backtests (`results/`) stay files.

**2026-09-30 / 10-02 — imbalance lead time.** Publication delays measured (price +
mFRR marginals ≤ 28.4 min → set 30; state ≤ 24.2 → set 30; activation −15). **h = 15
min.** Details in the imbalance doc.

**2026-09-28 — degraded runs.** A feature with a gap in the forward hours is dropped for
that run (not imputed, not the hours); the page shows `degraded_without`.

**2026-09-26 — all families, first tuned headline run** (2025-10-01 → 2026-09-25,
`results/<model>_h2026/`). Hold-out (2026-06-23 → 09-25) MAE: ddnn **24.00**, lear 25.01,
dnn_multi 25.35, dnn 26.31, lightgbm 29.37, xgboost 30.99; period B: ddnn 13.53 best
(DM vs LEAR p < 0.001). ddnn cuts the hold-out top-10 % spike bias −46.5 → −27.6; CRPS
12.10, coverage 0.525 / 0.903. → Daily models: **LEAR + residual-AR** and **ddnn**.

**2026-09-24 — LEAR window/scaling measured, nothing changed.** Shorter windows worse
(DM p < 0.001); production `train_window_hours: 35040` kept; arcsinh kept (linear target
halves spike bias but MAE 20.15 → 24.62). Spike under-forecast is structural to LEAR.

**2026-09-24 — price sequences, neighbour prices, solar stamp.** Store the source
unmodified, select afterwards (sequence 1 → `day_ahead_prices`, others →
`day_ahead_prices_other_sequences`). Neighbour prices: no gain, left out (view support
stays). Period-end weather variables re-stamped one hour earlier (correctness fix).

**2026-09-24 — 15-min display, option A.** Models forecast the hourly mean;
`mtu.hourly_to_quarters` splits along the ramp (quarter MAE 21.21 → 20.10 vs flat). A
native 96-output model rejected (~80 % of history has no intra-hour information).

**2026-09-22 — ENTSO-E A03 parser bug.** Fixed; dev copy re-ingested (artifact 27,947 →
43,057 rows, NaN drop 43.8 % → 14.0 %). **Thesis results were computed on corrupted
data** (4.2 % of the thesis test window wrong/missing). Fill-missing upsert cannot repair
it → `overwrite=True`.

**2026-09-21 — operational admissibility.** A feature is admissible only if published
before the job runs, pre-auction, on day d, for tomorrow's hour. Realized load/gen
lagged `[48, 168]`, flows `[72]`, fuel bounded carry; **TSO wind/solar forecasts removed
from at-hour features** (published after the gate) — measured cost LEAR MAE 19.31 →
20.75; the old figure was never achievable live. Carrying a stale RES forecast forward
rejected (fabricates inputs). Applies equally to planning prices (battery).

**2026-09-16 — deployment.** Railway Hobby, read-only public app + scheduled jobs; the
thesis artifact is no longer preserved (allowed dropping `wx_act_*` features).
Data-quality posture: no trailing fill, freshness guard, strict download → rebuild →
forecast ordering.

**2026-09-15 — 15-minute MTU target.** DK1 day-ahead went PT15M on 2025-10-01. Target =
**hourly mean of the quarters**, every quarter-hourly feature averaged the same way.
Imbalance sample starts 2025-03-19 (single pricing rule); 2026-03-04 dominating-direction
change is a regime flag.

**2026-08-05 — `ddnn`.** Linear `StandardScaler` target (a distribution head must invert
exactly); distribution math verified against scipy to 1e-9; deviations from the paper
(100 trials/season, MI filter instead of feature-group switches, qEns) in
`docs/config-decisions.md`.

**2026-07-24 — Berhu loss** (§7). **2026-07-22 — `dnn_multi`** Lago-canonical narrow
input; days with ≥ 20 of 24 hours kept and interpolated (retention 63.5 % → 99.2 %),
interpolated hours never scored. **2026-07-10** weather forecast→actuals fallback for the
pre-archive era; elastic-net LEAR. **2026-07-07** per-coordinate weather, daily
recalibration, seasonal best-params store. **2026-07-06** single installable `epf`
package, offline test suite. **2026-09-23** frontend reorganised by market domain
(Streamlit, approach A); landing page = day-ahead forecast; display CET with UTC toggle.
