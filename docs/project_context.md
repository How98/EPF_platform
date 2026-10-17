# Project Context — master_thesis

_Last updated: 2026-10-14_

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
├── models/          base · _nets · param_store · lear · lightgbm_model · xgboost_model ·
│                    dnn · dnn_multi · ddnn (ddnn + ddnn_row) · two_stage · residual
└── evaluation/      splits · runner · metrics · statistics · benchmarks · reports ·
                     orchestrate · compare · run_analysis · viz · palette · mtu
app/                 Home.py (st.navigation router) · shell.py · views/
configs/             features, per-model YAMLs, evaluation(_imbalance), operational,
                     battery, weather_config, best_params, experiments/
scripts/             daily_update · operational_forecast · imbalance_update ·
                     imbalance_live · build_features · build_imbalance_features ·
                     run_evaluation · run_results_analysis · run_battery ·
                     recalibrate_quantiles · measure_publication_delay · repair_prices ·
                     migrate_weather_split
run.py               container entry point (scheduler threads + Streamlit, one process)
tests/               offline pytest suite (no network, tmp_path DBs only) — 160 tests
```

**Layering rule:** `data` → `features` → `models` → `evaluation` → `app`. Nothing below
the app layer imports `epf.ui`. (Known violation: `run.py` and some scripts import from
`scripts/` — see §11.2 R4.)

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
  `SCHEMA_SQL` is idempotent and runs before ingest, so new tables need no migration.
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
  `attrs["forward_dropped"]` → `degraded_without` in the run metadata → a warning on the
  Day-ahead page.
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
- **Residual-AR** wrapper (`<base>_ar`), refused for `ddnn`.
- `orchestrate.PER_DAY_FAMILIES` refuses `dnn_multi`/`ddnn` on a lead-time artifact.

---

## 8. Evaluation harness (`epf/evaluation/`)

- `splits.py` walk-forward, daily recalibration (`recalibration_step_hours: 24`).
- `runner.py` → `forecasts.parquet` (`y_true`, `y_pred`, benchmark, block, members,
  `y_pred_base`; distributional: `y_q###`, `y_pred_mean`, `crps`; `_last_extra_cols`).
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
- Charts: Altair for the app; matplotlib for thesis figures only. No Plotly, no custom CSS.

---

## 10. Environment

- Python 3.14 venv at `venv/`; CPU-only torch in `requirements.txt`.
- `ENTSOE_API_TOKEN` in `.env` (rotate after the token-masking deploy — §11.3).
- Railway env: `EPF_DB_PATH=/app/data/energy.duckdb`,
  `EPF_{FEATURES,RESULTS,OPERATIONAL}_DIR=/app/data/...`,
  `EPF_PARAM_STORE=/app/data/best_params.yaml`, `EPF_READONLY=1`,
  `EPF_ENABLE_IMBALANCE=1`, `EPF_DAILY_UTC_HOUR` (pre-auction, 9 on Railway — the code
  default 13 is post-auction and produces no forward hours), `EPF_DAILY_RETRY_MINUTES`,
  `EPF_PRICES_UTC_HOUR` (13), `EPF_DAILY_MODELS`, `EPF_IMBALANCE_THREADS` (4),
  `EPF_LOG_LEVEL`. The volume is mounted at **`/app/data`** (not `/data`).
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

- **Daily day-ahead job** (`scripts/daily_update.run_once`, `EPF_DAILY_UTC_HOUR`):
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
- Still DK1-specific: battery delivery-day TZ (`epf.battery.LOCAL_TZ`) and the app's
  display TZ (`shell.MARKET_TZ`).

### 11.2 Code-quality refactor backlog (thermo-nuclear review, 2026-10-14)

Review of `prod` vs `main`, focused on `epf/models/*`, `run.py` and the live scripts.
Verdict: no correctness blocker; the model layer re-implements one fit/tune/predict
lifecycle in six classes, and the production imbalance service lives in `scripts/`.
No file exceeds 1k lines (largest `epf/data/database.py`, 588). Nothing implemented yet.
Order of value: **R1+R2 → R4 → R5 → R3 → R6 → R7.**

**R1 — One lifecycle in `BaseForecaster` (template method).** Every family hand-writes
`_resolve_season_params → prepare_inputs(_with_target) → _apply_feature_filter →
finite-mask → chronological split → maybe Optuna → _save_tuned → train →
_feature_schema/_fitted` and the mirror predict path.
- `fit`/`predict` identical in `dnn.py:50-61`, `lightgbm_model.py:136-148`,
  `xgboost_model.py:75-87`.
- `force_tune=self._best_params is None` is passed then re-tested
  (`if force_tune or self._best_params is None`) in both GBDTs — dead parameter.
- The tail-validation split exists 4×: `lightgbm_model._chronological_split` (floor 168
  rows), inlined in `dnn._fit_prepared` (168), `dnn_multi` (7 days), `two_stage._split`
  (1 row) — drifted floors.
- Schema-drift `ValueError` in 5 predict paths; `weather_source` guard 5×;
  `if config is None: config = ModelConfig(name=self.name)` 8×.
- `two_stage._tuned` (line 118) re-implements the param store (season, load/save,
  history, its own `_n_fits` counter) and does not subclass `BaseForecaster` — the reason
  `register` only checks for fit/predict.
- Target shape: `BaseForecaster.fit` = resolve season → `_prepare` (inputs + filter +
  finite mask) → `_split` (one policy) → search via `run_search(lambda t:
  self._train(tr, val, sample(t)).val_loss)` if no stored params → `_train` → schema.
  `predict` = `_prepare` → `_check_schema` → `_predict`. Families implement only
  `prepare_inputs`, `_train(tr, val, params)`, `_predict`. Deletes `_fit_prepared`,
  `_run_optuna`, `force_tune`, the split copies and guards (est. 300–400 lines).
  `two_stage` becomes a subclass storing its `{classifier, down, up}` dict through
  `_save_tuned`.
- **Behaviour note (Guillermo's call):** unifying the split floors changes validation
  sizes slightly for some families → re-check against stored results.

**R2 — `GBDTForecaster` for LightGBM/XGBoost.** `xgboost_model.py` calls itself the
"structural twin"; it imports the private `_cast_categorical` / `_chronological_split`
from `lightgbm_model`. Real differences are three hooks: dataset construction,
custom-objective anchoring (LightGBM `init_score` + re-add at predict; XGBoost
`base_score`), and where `best_score` is read. Also: `_cast_categorical`'s domain table
duplicates `base.CALENDAR_CATEGORIES` (merge into one table in `base`);
`_lgb_init_scores(_berhu or None, ...)` passes a bool as a "feval" to reuse a helper —
compute the offset once instead.

**R3 — DNN heads as a strategy, not inheritance.** `DDNNForecaster(DNNMultiForecaster)`
and `DDNNRowForecaster(DNNForecaster)` customise via `_loss_fn` / `_new_y_scaler` /
`_head_outputs`, with mismatched signatures (`_head_outputs(n_hours)` vs
`_head_outputs()`). The distributional predict loop (unpack per member → quantiles,
mean, median → qEns → inverse-scale → `_last_*`) is written twice (`ddnn.py:170`,
`ddnn.py:296`), and `DDNNRowForecaster` calls `DDNNForecaster._median_from_grid` across
the hierarchy. Target: a `Head` value (`PointHead`, `DistributionalHead(distribution,
levels, min_tail)`) owning `n_outputs`, `loss`, `y_scaler`, `decode(member_outputs) ->
(y_pred, extras)`; `ddnn`/`ddnn_row` become `dnn_multi`/`dnn` with a head from config
(aliases can keep the registry names). `dnn_multi._mi_select` (line 336) duplicates
`BaseForecaster._apply_feature_filter` except for `y.mean(axis=1)` — make the 1-D target
reduction a hook and delete the copy.

**R4 — Move the live service out of `scripts/` into `epf/live/`.** Today `run.py`
imports `scripts.daily_update` / `scripts.imbalance_update`; `scripts/imbalance_live.py`
imports constants from `scripts/imbalance_update.py`; that one imports `pit_tau` /
`read_at_levels` from `scripts.recalibrate_quantiles`. Private cross-module imports in
production paths: `epf.battery._step`, `epf.data.database._insert_df`,
`epf.evaluation.runner._distribution_columns`, and
`build_features._assemble_lag_spec` / `_expand_column_globs` (with a comment justifying
it). Target modules: `paths` (LIVE_DIR, artifact/tail/model paths, ARTIFACT_CONFIGS),
`tables` (the four DDLs + `ensure_tables`), `serve` (fallback chain + PIT remap),
`dispatch`, `drift`, `quarter` (`run_quarter`). Scripts become CLI shims; the private
functions become public. Keep the guarantee pinned by
`test_server_side_never_imports_the_model_stack`.

**R5 — `imbalance_update.py`: schema once, one memo pattern, pure drift.**
- `with WRITE_LOCK: con.execute(<DDL>)` sits at the top of `pit_map`, `dispatch`,
  `check_drift`, `log_forecasts`, `seed_log_from_backtest` (and `pit_map` /
  `check_drift` also re-run `LOG_DDL`) on every quarter. Create tables once at startup
  (`ensure_tables`, next to `migrate_live_tables`).
- `dispatch`, `check_drift`, `pit_map` share "DESCRIBE → SELECT by key → return if
  present → compute → `_insert_df`". Extract `memo_row(con, table, key, compute)`.
- `check_drift` merges two independent computations (regime-share drift, served
  MAE/PIT) into one 50-line body built with `row |= …`. Split into two pure functions
  over DataFrames; I/O stays in the caller (testable without DuckDB).
- `DRIFT_REF = {"mae": 42.85, ...}` and `BACKTEST_RUNS` hard-code backtest numbers and
  paths; read them from the backtest run's metrics/metadata so a re-run cannot silently
  invalidate the alarm.

**R6 — `run.py` scheduling.** `_run_once`, `_retry`, `_refresh_future_known`
are one wrapper (lazy import, call, log exception, return default) → `_guarded(name, fn,
default)`. `_scheduler` and `_topup_scheduler` both hand-roll "sleep until hour, run,
retry once later" → one `daily(hour, job, retry_after, retry_job)` loop; only
`_imbalance_scheduler` (per-quarter cadence) stays bespoke. `_models_fitted_at`
re-derives `LIVE_DIR / f"{name}.pkl"` instead of using `imbalance_live.model_path`
(resolved by R4's `paths`).

**R7 — Boundary/typing cleanups.**
- `PreparedInputs.X: Any` / `y: Any` forces runtime `isinstance(prep.X, pd.DataFrame)`
  checks (both GBDTs, `subset_prepared`); after R1 each family owns its prepared type.
- `ModelConfig.params: Mapping[str, Any]` read as `(params or {}).get(...).get(...)`
  everywhere; `one_hot_columns` default `("day_of_week", "month")` repeated 4×. Parse a
  small frozen dataclass per family in `__init__`.
- `two_stage`: multi-line lambdas (`side = lambda s: ...`, the objective closure in a
  loop) and `_reg` keyed by `(side, ("q", alpha))` tuples → named functions and
  `(side, alpha | "mean")` keys.
- `param_store.STORE_PATH = PARAM_STORE_PATH` is an alias kept for test monkeypatching;
  pass `path=` explicitly.

Earlier deferred cleanup (still open): `run_results_analysis.py` takes `--runs` instead
of a source edit; tests for `statistics.py` (DM) and `metrics.py`; an explicit protocol
for the runner ↔ model private attributes (`_last_quantiles`, `_last_mean_pred`,
`_last_member_preds`, `_last_extra_cols`) — fits naturally into R1/R3.

### 11.3 Operations checklist

- Verify the forecasts-DB boot migration on Railway (log lines "Moved imbalance_forecasts
  to the forecasts database: N rows" ×4, "Stored N day-ahead run folder(s)"); delete
  `EPF_OPERATIONAL_KEEP_DAYS` from the Railway variables.
- Check the battery reset at local midnight (first normal night 2026-10-14 22:00 UTC:
  SoC 1.0 MWh, budget 2.0).
- Rotate the ENTSO-E token (it reached the logs before the masking fix was deployed).
- Alerts on `@level:warn` (fallback quarter) and `@level:error`; volume backups.
- Volume space: `energy.duckdb.gz` / `.part` leftovers (ssh `du`).
- Delete the ~10 GB local scratch in `data/database_dev/` (`railway_upload/`,
  `railway_1013*.duckdb`); optional git history purge.
- Repair `data/database/` from the A03 bug if it is ever used again.

### 11.4 Later candidates (not committed to)

- Second region config (e.g. `de_lu_features.yaml`) to prove the generic pipeline; then
  make the battery and display TZ region-driven.
- Re-measure the decisions built on A03-bug symptoms: `flow_lags_h: [72]`, option A
  (TSO RES forecasts lagged only), the coalesce-to-zero list (§12, 2026-09-22).
- Outlier gate for ENTSO-E source glitches (e.g. NL load forecast 2022-03-09 reads
  17–29 GW vs ~10.5 GW).
- `ddnn` pEns (mixture) ensemble combination; Ljung-Box with/without residual-AR.
- 15-minute day-ahead option B (learned intra-hour shape) once more inputs are
  quarter-hourly.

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
