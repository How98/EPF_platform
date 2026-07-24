# Project Context — master_thesis

_Last updated: 2026-07-10_

A handoff document so a fresh chat can understand what this project is, how it is
structured, and what has been built so far. **Start at "Roadmap — next steps"** at the
bottom for what to do next; everything above it is context.

## ⚠️ Critical instruction — never touch the database

**Do not create, delete, empty, overwrite, move, or run tests against the database file
(`data/database/energy.duckdb`) or any DuckDB file under `data/database/` under any
circumstance.** The database is operated **only by the user**, through the Data Manager
page. Downloading, populating, and rebuilding it is a manual, user-driven action.

If code needs to be tested against a database, create a **throwaway DB under a temporary /
scratchpad path** — never the real `data/database/` path. A previous session accidentally
destroyed the user's data by pointing tests at the real DB path; that must not happen again.

For DB-reading tests the user maintains a copy at `data/database_for_tests/energy.duckdb`
— that one may be used. (`data/database/energy copy.duckdb` is the user's own backup
inside the protected directory: hands off.)

## What this project is

An energy-market **day-ahead electricity price** modelling project that is being
reworked from a research codebase into a **functional application**. It covers a set of
European bidding zones and combines:

- **ENTSO-E Transparency** market data (prices, load, generation, cross-border flows, …)
- **Open-Meteo** weather (wind, solar irradiance, temperature, precipitation, …) — two
  sources: **forecast** (archived model runs) and **actuals** (ERA5 reanalysis)

Data is downloaded straight into a **DuckDB** database and browsed / managed through a
**Streamlit** dashboard. Forecasting models exist in the repo but are not yet wired to the
reworked database.

Bidding zones (seeded in `dim_region`): **DK1, DK2, DE_LU, NO2, NL, GB, SE3, SE4**.

## Package layout (epf/)

All importable code lives in the installable **`epf`** package (editable install via
`pyproject.toml`; `pip install -e .`). No `sys.path` hacks anywhere — app pages and
scripts import `epf.*` directly.

```
epf/
├── __init__.py      PROJECT_ROOT constant
├── ui.py            Streamlit helpers (DB_PATH, connect, run_query, live_log, …)
├── data/            entsoe.py · weather.py · database.py
├── features/        region-generic feature view + artifact builder (reworked 2026-07-07)
├── models/          base, lear, lightgbm_model, dnn, residual, param_store
└── evaluation/      walk-forward harness, metrics, DM tests, comparison, viz
```

`epf.models` and `epf.evaluation` are adapted to the reworked artifact (2026-07-07):
region-neutral target `price_eur_mwh`, calendar columns `hour_of_day`/`day_of_week`,
orchestration shared between CLI and UI via `epf/evaluation/orchestrate.py`.

## Feature pipeline (epf/features/) — region-generic since 2026-07-07

One YAML per bidding zone (`configs/<region>_features.yaml`; first: `dk1_features.yaml`)
holds ALL region specifics — nothing region-bound is hardcoded in code. The old
`configs/features.yaml` is kept only as the pre-rework DK1 reference (not wired).

- **`feature_view.py`** — `ViewSpec.from_yaml` parses `region:` + the `view:` section
  (holiday country, local tz, load-forecast/RES/weather zones, per-zone generation
  columns, flow/sched/NTC neighbors; flow neighbors default to the real interconnectors
  in `epf.data.entsoe.REAL_BORDERS`). `build_feature_view(spec, db_path)` creates
  `vw_<region>_hourly_features` (VIEW by default, `materialize=True` for a TABLE);
  empty sections (e.g. no NTC neighbors) are omitted from the SQL entirely.
  Column names are region-neutral: target `price_eur_mwh`, `load_actual_mw`, and
  zone-suffixed features (`load_forecast_mw_<z>`, `gen_<z>_<type>`, `net_flow_<z>`,
  `rf_<res>_mw_<z>`).
- **Weather (per-coordinate, two sources — reworked 2026-07-07)**: one column per
  sampling point and variable, derived from `configs/weather_config.yaml`, from BOTH
  tables side by side: `wx_fc_<var>_<zone>_<point>` (`weather_forecast`, admissible
  day-ahead: at-hour + lags) and `wx_act_<var>_<zone>_<point>` (`weather_actuals`,
  realized: lagged-only, enforced by the leakage gate). No `weather_source` flag.
  Since 2026-07-10 the `wx_fc_fallback_actuals` view flag (on for DK1) COALESCEs
  each `wx_fc_*` column to its `wx_act_*` sibling where the forecast table is
  empty, so the artifact can start 2020 (pre-forecast era uses realized weather
  as a perfect-forecast proxy). 64 fc + 64 act columns for the
  DK1 zone set (DK1 11, DK2 8, DE_LU 15, NO2 10, NL 11, SE3 9 — every zone with
  any feature in the artifact; GB/SE4 have none, so no weather either).
- **`calendar.py`** — hour/day/month/iso-week/holiday/DST from the config's
  country + local tz (no hardcoded Copenhagen).
- **`build_features.py`** — `FeatureConfig` flattened (`gen_columns_to_lag`,
  `exog_columns_to_lag` — no per-zone fields); `build_feature_frame(cfg, spec)`;
  `target_col`/`output_path` default to `price_eur_mwh` /
  `data/features/features_<region>_hourly.parquet`. Column-list entries may be
  fnmatch globs (e.g. `"wx_fc_*"`), expanded against the view's columns at build
  time — adding/removing sampling points needs no config edit.
- **`scripts/build_features.py`** — rebuilds the view then the artifact from one
  `--config` (default `configs/dk1_features.yaml`). Writes the view into the DB:
  app must be closed.

## Data pipeline (epf/data/)

The pipeline is DataFrame-first: downloaders return pandas DataFrames that a database
module ingests. No intermediate CSV/XML files.

- **`epf/data/entsoe.py`** — self-contained ENTSO-E downloader. Returns tidy
  DataFrames for every DB report. Zone reports (`day_ahead_prices`,
  `day_ahead_load_forecast`, `total_load`, `generation_by_type`, `day_ahead_solar_wind`,
  `water_reservoirs`) and border reports (`physical_flows`, `scheduled_transmissions`,
  `forecasted_transfer_capacities`). Key objects: `ReportConfig`, `download_all_reports`,
  `download_zone_report`, `download_border_report`, `ZONE_REPORTS`, `BORDER_REPORTS`,
  `ZONE_LABELS`, `REAL_BORDERS`. Requests are chunked to ≤1 year (ENTSO-E per-request cap);
  `period_start`/`period_end` define an arbitrary window and `period_end` is **exclusive**.
  Borders use real interconnectors only (no full Cartesian product).

- **`epf/data/weather.py`** — Open-Meteo-only downloader, config-driven by
  `configs/weather_config.yaml`. Each region has one or more sampling *points*; each point
  requests only its own list of variables. `download_all_weather(start, end, source=...)` →
  one DataFrame; `download_region(...)` for a single region. Output columns in
  `WEATHER_COLUMNS`. **`source`** selects the endpoint (`SOURCE_URLS`): `"forecast"`
  (historical-forecast API, history from ~late 2022) or `"actuals"` (ERA5 archive API).
  ERA5 has no 120m wind, so `SOURCE_VAR_ALIASES` swaps in its native 100m for the actuals
  source, stored in the same `wind_speed_120m` column.

- **`epf/data/fuel.py`** — Yahoo Finance daily fuel/carbon downloader (no API key;
  added 2026-07-10). `FUEL_SERIES`: `ttf_gas` (TTF=F, Dutch TTF front-month future,
  EUR/MWh, history 2021+) and `eua_co2` (CO2.L, WisdomTree Carbon ETC in EUR — a
  proxy that tracks EUA futures; real ICE quotes are paywalled; history Nov 2021+).
  `download_fuel_prices(start, end, series=...)` → tidy
  `[timestamp_utc, series, price_eur]`, daily closes at UTC midnight, **end
  exclusive** (ENTSO-E convention, no day-subtraction like Open-Meteo).

- **`epf/data/database.py`** — owns the DuckDB schema and all DB operations. Lifecycle:
  `create_database`, `empty_database`, `delete_database`, `seed_regions`. Ingest:
  `add_entsoe_reports`, `add_weather`, `add_fuel_prices`, `build_database`,
  `table_counts`. Ingest uses a fill-missing upsert (existing non-null values kept,
  only NULL gaps backfilled). `DATA_TABLES` lists every data table.

The superseded CSV/XML-era modules (`entsoe_physical_flows_api.py`, `entsoe_xml_parser.py`,
`csv_pipeline.py`, `weather_api_functions.py`, `database_creator.py`) and their scripts
(`database_creation.py`, `xml-database_pipeline.py`, `download_physical_flows_outbound.py`,
`compress_db.py`, ad-hoc `test*.py`, scratch notebooks) were **deleted** in the
production-restructure session (2026-07-06). They live in git history if ever needed.

## Database

- DuckDB file lives at **`data/database/energy.duckdb`** (created/populated/deleted through
  the Data Manager page). Removed and rebuilt whenever the schema/coordinates change.
- Tables: `dim_region` (seed) + the data tables in `DATA_TABLES`. Zone tables keyed
  `(timestamp_utc, region)`, border tables `(timestamp_utc, from_region, to_region)`.
  Weather has **two tables sharing one schema**: `weather_forecast` (archived model runs)
  and `weather_actuals` (ERA5 reanalysis), both keyed `(timestamp_utc, region, point)`.
  `add_weather(con, start, end, source=...)` routes to the matching table.
  `fuel_prices` (added 2026-07-10) is EU-wide, keyed `(timestamp_utc, series)` — no
  region column. **No migration needed** for existing DBs: `add_fuel_prices` runs
  `CREATE TABLE IF NOT EXISTS` before ingesting, so the first fuel download creates it.
- Schema changes that only **rename/add tables** can be applied to an existing DB **without
  re-downloading**, via `python -m scripts.migrate_weather_split --db <path>` (idempotent;
  run with the app closed as DuckDB is single-writer). This was used for the weather split.

## Frontend (app/) — Streamlit multipage dashboard

Run with: `streamlit run app/Home.py` (from the project root, using the venv).

- **`epf/ui.py`** — shared helpers: `DB_PATH`, a short-lived DuckDB `connect()` (single
  read-write configuration for the whole app), `run_query`, table introspection
  (`dimension_columns`, `value_columns`, `distinct_values`, `time_bounds`), `series_label`,
  and log helpers (`capture_output`, `live_log` for streaming download output into the UI).
- **`app/Home.py`** — landing page + live row-count summary of the database.
- **`app/pages/1_Data_Explorer.py`** — browse any data table. Generic (introspects columns),
  with dimension filters and a chart. Uses a **moving time window capped at one year**
  (length selector + start-date slider) so it never loads the whole table at once.
- **`app/pages/2_Data_Manager.py`** — create / empty / delete the database; download ENTSO-E
  reports and Open-Meteo weather into it. Each download has a **period selector: Year /
  Month / Custom** (Custom = start + exclusive end). Progress streams live into the page.
  The weather section shows a **map of all sampling points** (colour-coded by variable group,
  filterable by zone) and a **weather-source multiselect** (Forecast / Actual); each selected
  source is downloaded into its own table.
- **`app/pages/3_Forecasts.py`** — visual analysis of existing forecast runs under
  `results/*/` (metrics + `y_true`/`y_pred`/`y_naive` chart), plus a **Run a forecast**
  tab: pick region config + model family (+ residual-AR toggle) + test window, run the
  walk-forward evaluation in-process with live logs, results land under `results/` and
  show up in the analysis tab. Reads only the parquet artifact — never opens the DB.
  A third **Hyperparameters** tab shows/deletes the best-params store entries
  (`configs/best_params.yaml`, one per model · region · season).

## Weather sampling config (configs/weather_config.yaml)

Points are grouped by four single-purpose variable sets (pick one per coordinate, kept
minimal so many coordinates stay cheap to download):

- `wind_power_vars`   → `[wind_speed_10m, wind_speed_120m]`
- `solar_power_vars`  → `[shortwave_radiation]`
- `precipitation_vars`→ `[precipitation]`
- `load_vars`         → `[temperature_2m]`

All eight zones are configured with 5–10 points each (~59 total), each point tagged with the
generation/load rationale it samples. Wind/solar/precip points sit on the actual generation
clusters (offshore wind farms, hydro catchments, PV belts); load points on the main demand cities.

## Restructure plan (production readiness) — ✅ all phases complete

Agreed 2026-07-06 to take the repo from research layout to production layout in phases;
finished 2026-07-07. Kept as history — see the Roadmap section for what's next.
**Git is handled manually by the user — the assistant never commits/stages/pushes.**

1. ✅ **Delete dead code** — superseded CSV/XML pipeline modules + scripts, scratch
   notebooks, ad-hoc `test*.py`, tracked `.pyc` files (~2,500 lines). Recoverable from git history.
2. ✅ **Single installable package `epf`** — `pyproject.toml`, `pip install -e .`,
   all `sys.path` hacks removed (see layout above).
3. ✅ **Dependency pruning** — `pyproject.toml` declares direct deps (core +
   `[ml]`/`[dev]` extras); `requirements.txt` deleted; junk packages uninstalled from the
   venv (`scypy` typosquat, `dotenv` shim — `python-dotenv` stays; cdsapi/xarray/netCDF4).
4. ✅ **Git hygiene** — `.gitignore` fixed: `docs/` and `test*.py` no longer ignored,
   `*.csv`/`*.json` scoped to `data/`, `epf.egg-info/` added. Renamed
   `docs/project_contex.md` → `docs/project_context.md`.
5. ✅ **Tests** — offline pytest suite in `tests/` (10 tests, ~0.3s, no network):
   ENTSO-E XML parsing + chunking (`test_entsoe.py`), weather column mapping + config
   validation (`test_weather.py`), DB schema round-trip / fill-missing upsert / source
   routing on a **pytest tmp_path only** (`test_database.py`). Run: `./venv/bin/pytest`.

The follow-up stage "rewrite `epf/features/feature_view.py` region-generic" is also
done (2026-07-07, see the feature-pipeline section), including the residual-correction
layer (`epf/models/residual.py`).

## Changes made in the recent session(s)

_Latest session (`dnn_multi` partial-day fill + weather/neighbor inputs + MI trim, 2026-07-22):_

Three user-picked improvements to `dnn_multi` (via AskUserQuestion), all in
`epf/models/dnn_multi.py` + `configs/dnn_multi.yaml`:

- **Partial-day interpolation (was: drop the whole day).** The DK1 artifact
  loses ~1 evening hour (UTC 21:00/22:00) on 36.5% of days — zero NaN cells,
  just missing rows — so `_widen_per_day` was throwing away 460/1259 days
  (~10.4k rows). Now a UTC day with `>= min_hours_per_day` (config, default
  **20**) of its 24 hours is kept, reindexed to the full 0..23 grid, and its
  1-2 gaps **time-interpolated**; below the threshold the day is dropped.
  Retention **63.5% → 99.2%** (verified on the real artifact). On predict the
  interpolated hours are discarded when scattered back to the real per-row
  index, so a fabricated hour is never scored. (ponytail ceiling noted: gaps
  are interior-flanked, so global time-interpolation stays within-day; per-day
  grouping is the upgrade path if boundary hours 0/23 start dropping.)
- **Weather + neighbor-country inputs (config-only widening).** `prepare_inputs`
  already widens any globbed column ×24, so this was a `per_hour_columns` edit:
  added `wx_fc_*` (64 at-hour weather forecasts, 6 zones × 5 vars), `rf_*` (12
  neighbor RES forecasts), `load_forecast_*` (6 neighbor load forecasts), plus
  the existing price/load lags. New `_match_globs` supports **`!` exclusion
  patterns** (`wx_fc_*` + `!wx_fc_*_lag_*` keeps at-hour forecasts, drops their
  lag copies). ~87 base → **2110 widened cols**.
- **MI top-k trim (new `feature_filter` block, adapted for the 24-output head).**
  2110 widened cols on ~hundreds of day-samples is p ≫ n, so `_mi_select`
  reuses `base.mi_select_features`/`subset_prepared`, ranking widened features
  vs the **per-day MEAN price** (the shared 1D-target filter can't take the
  (n_days,24) y directly). `top_k: 300` + `always_keep` (price lags + calendar
  one-hots) → **418 kept** (212 weather, 96 price-lag, 61 RES, 26 neighbor
  load, 22 calendar — weather dominates, so day-mean ranking does NOT
  underweight it). Recomputed on **season change** only (like the per-row dnn),
  ~5s each; reused unchanged on predict for schema consistency.
- **Search space (moderate bump):** `n_layers` high 3 → **4** (wider input →
  slightly deeper, still Lago-canonical). `n_neurons` ceiling unchanged (1000).
- Tests: +3 in `tests/test_dnn_multi.py` (negative-glob exclusion, partial-day
  interpolate-and-keep, MI trim caps the widened schema + predict stays
  consistent). Suite: **45 passing**. Real artifact untouched (read-only).
- Not done (deferred): `feature_filter.top_k` (300) and `min_hours_per_day`
  (20) are first guesses — retune after a full headline run. wx_act (realized
  weather, lagged) and gen_*/net_flow_* lags are NOT in the globs yet (kept the
  input to forecasts + price/load lags); add them if a run wants more history.

_Earlier session (multi-output DNN `dnn_multi` revived, 2026-07-22):_

- **New model family `dnn_multi`** (per-day 24-output DNN) added alongside the
  per-row `dnn` (the per-row one stays). This revives the previously-removed
  `dnn_multi` but with a **Lago-canonical narrow input** (user decision, chosen
  over restoring the old "widen every column" design — "more promising based on
  literature"). Registry + app dropdown wired via `orchestrate.MODEL_REGISTRY`;
  config auto-loaded from `configs/dnn_multi.yaml`.
  - **Preprocessing layer built into `prepare_inputs`** (user OK'd a built-in
    artifact filter): a config-driven fnmatch include-list
    (`feature_handling.per_hour_columns`) curates the per-day driver set from the
    550-col artifact, widens each selected per-hour column across the day's 24
    hours (→ 24 values each), appends per-day calendar (one-hot dow/month +
    iso_week/is_dst/is_holiday), and predicts the 24-vector of prices. Default
    curated set (dk1, all day-ahead admissible): `price_eur_mwh_lag_*` (96),
    `rf_*_mw_dk1` at-hour RES forecasts (72), `load_forecast_mw_dk1_lag_24`,
    `load_actual_mw_lag_24` → ~238-dim input vs 24×550 for the old design.
    New zone = edit the globs (same per-region-YAML convention as everything else).
  - Per-day samples = complete UTC days only (24 contiguous hours; gaps drop the
    day). The 24 outputs are **scattered back onto the per-row runner contract**
    (`predict` returns one value per test hour, NaN for dropped partial days), so
    daily recalibration (`recalibration_step_hours: 24`, already set) gives one
    day = one test block = one 24-vector prediction. `_widen_per_day` made robust
    to a 0-complete-day predict block (returns all-NaN instead of raising).
  - **Modernized** to match current `dnn` (user pick): season-keyed best-params
    store (`load_best`/`save_best`/`season_of`), `tuning_log_callback` streaming
    per-trial val MAE, shared `_InvariantScaler` (arcsinh-median) on the
    continuous widened block only (calendar dummies untouched), global y-scaler.
    **No MI feature filter** (the curated include-list already narrows the input).
  - **Optuna `n_trials` 150 → 100** for both `dnn_multi` and the per-row `dnn`
    (user: "reduce ... to 100 instead of 150"). `dnn_multi` batch-size search
    lowered (32–256) since it trains on ~hundreds of days, not ~30k rows.
  - Test: `tests/test_dnn_multi.py` (reshape widen/scatter round-trip, curated
    glob selection, 0-day predict → NaN).
  - Not done (deferred, YAGNI): `dnn_multi` not added to `viz.MODEL_COLORS` /
    `compare.DEFAULT_MODEL_ORDER` (those feed the not-yet-wired cross-model
    comparison report, not the single-run path).

_Latest session (2020 history extension + LEAR p>n fix, 2026-07-10):_

- **Pre-2022 weather fallback (user decision, supersedes the 2026-07-07
  no-fallback choice)** — the user wants training data from ≥2020; the
  Open-Meteo forecast archive doesn't reach that far back. New
  `wx_fc_fallback_actuals` flag on `ViewSpec` / the `view:` YAML section
  (on for DK1): each `wx_fc_*` column becomes
  `COALESCE(forecast, actuals)` in the view — realized ERA5 weather stands
  in as a "perfect forecast" where the forecast table has no value.
  `dk1_features.yaml` `start` moved 2022-01-01 → **2020-01-01**.
  Verified against the API: for pre-archive dates the historical-forecast
  endpoint silently serves reanalysis anyway (identical values to the
  archive API), so the fallback matches what a "forecast" download would
  contain — but with explicit provenance. **User downloads needed before
  rebuild**: ENTSO-E all reports 2020 (DB currently starts 2021), weather
  Actuals 2020-01 → 2022-01. Fuel note: TTF=F covers 2020, CO2.L only
  starts Nov 2021 — handle at feature-wiring time (6b).
- **LEAR volume guard scoped to the pure-LASSO path** — the
  `n_h > n_features + 10` check exists for LassoLarsIC's AIC noise-variance
  estimate; it wrongly fired on the elastic-net path (user hit it with 538
  rows/hour vs 566 features). ElasticNetCV regularizes p > n by design, so
  both volume checks now apply only when `l1_ratio == 1.0`; error messages
  point to the elastic escape hatch. Robust to list-valued `l1_ratio`.
- **Arrow serialization warning fixed** — Home/Data Manager count tables
  used the string `"—"` for missing tables (e.g. `fuel_prices` before its
  first download), producing a mixed-type column that Streamlit's Arrow
  conversion complained about on every render. Now `None`.
- Tests: +2 (view fallback semantics: fallback fills, forecast wins,
  act columns untouched; LEAR p>n elastic fits / LASSO raises) and the
  dk1-config assertion. Suite: 36 passing.

_Earlier session (gap diagnosis + fuel pipeline, 2026-07-10):_

- **Artifact-gap diagnosis (roadmap step 6) — root cause found.** Read-only queries
  on the test DB copy showed the weather tables are **complete** for 2022→2026
  (identical NULL fractions every month = structural per-variable-group pattern,
  not holes; the user's hypothesis that weather forecast data was the limitation
  is refuted for the artifact era). The real holes are in the **ENTSO-E border
  reports**: `physical_flows` has ~215 rows in Nov 2023, zero in Dec 2023, 76 in
  Dec 2024; `scheduled_transmissions` similar; `generation_by_type` sparse in
  Jan 2025. Missing `net_flow_*` → NaN → the no-NaN gate drops those rows =
  exactly the artifact gaps. **Fix is a re-download, no code change**: user
  re-runs the ENTSO-E download (at minimum `physical_flows` +
  `scheduled_transmissions`, cheapest to just take all reports — upsert makes it
  idempotent) for **2023-10 → 2024-04** and **2024-11 → 2025-02**, then rebuilds
  the artifact. Note: Open-Meteo forecast history also caps the artifact at
  2022+ (ENTSO-E data exists from 2021) — extending 2021 via actuals-as-forecast
  proxy was NOT done (contradicts the earlier no-fallback decision; revisit only
  if the user asks).
- **Fuel & carbon price pipeline** (research doc §2.3 — the one standard EPF
  input the pipeline lacked): new `epf/data/fuel.py` (see Data pipeline section),
  `fuel_prices` table + `add_fuel_prices` in `database.py` (auto-creates the
  table on old DBs), new "Fuel & carbon prices" download section in the Data
  Manager (period selector + live log, same UX as the other sources).
  `build_database` includes fuel. Verified live: Jan 2024 → 21 TTF closes
  (avg €29.9/MWh) + 22 EUA closes (avg €63.8), both matching real market levels.
- Tests: `tests/test_fuel.py` (chart parse + null-close drop, error payload,
  tmp-path DB upsert + table auto-create). Suite: 34 passing. Real DB untouched
  (diagnosis used `data/database_for_tests/` read-only; ingest test used a
  scratch DB).
- **Feature wiring of fuel prices is deliberately deferred** until the user has
  downloaded real data: add a daily→hourly ffill join to the feature view +
  lagged-only entry in `<region>_features.yaml` (day D's close is not known at
  day-ahead gate closure → at-hour would leak; use 24h+ lags).

_Earlier session (elastic-net LEAR + MI pre-filter, 2026-07-10):_

Based on `docs/implementations_research.md` (literature survey of European DAM
forecasting implementations), the user picked two improvements to implement now:

- **Elastic net in LEAR** — `configs/lear.yaml` `alpha_selection.l1_ratio`
  (new, set to 0.75 per Uniejewski et al. 2016; scalar or list). `l1_ratio: 1.0`
  reproduces the old pure-LASSO two-stage path (LassoLarsIC → Lasso) byte-for-byte;
  `< 1.0` selects alpha per hour via `ElasticNetCV` (unshuffled chronological
  folds, `cv:` key, default 5 — lower to 3 if runtime hurts). Rationale: the L2
  component stabilizes the heavily correlated wx/lag column groups where pure
  LASSO picks erratically.
- **MI feature pre-filter for the nonlinear families** — new `feature_filter:`
  block in `configs/lightgbm.yaml` and `configs/dnn.yaml` (`top_k: 100`,
  `always_keep:` fnmatch patterns for calendar columns; `top_k: null` disables).
  Shared implementation in `epf/models/base.py`: `mi_select_features()` (sklearn
  `mutual_info_regression` on the training slice only, NaN-target rows dropped,
  deterministic via seed), `subset_prepared()` (handles DataFrame/ndarray X and
  updates `categorical_cols` extras), and `BaseForecaster._apply_feature_filter()`
  hooked into LightGBM/DNN `fit()` (selection recomputed on **season change**,
  same cadence as the best-params store) and `predict()` (reuses the fitted
  selection; schema checks therefore compare filtered-vs-filtered). LEAR is
  deliberately unfiltered — LASSO/elastic-net self-selects. Selection is NOT
  persisted across runs (recomputed at each run's first block; deterministic
  given the same data + seed).
- Tests: `tests/test_feature_filter.py` (5 tests: MI ranking + protected
  globs, determinism with NaN targets, top_k >= n no-op, subset on both X
  types, LEAR elastic-net fit/predict round-trip). Suite: 31 passing. Also
  verified LightGBM and DNN end-to-end on synthetic data with the filter on
  (driver feature retained, filtered schema consistent through predict).

_Earlier session (per-coordinate weather features, 2026-07-07):_

The user found the DK1 artifact's 161 features too few given the weather coordinates
configured: the old design zone-AVERAGED sampling points, COALESCEd forecast→actuals
into one column, and lagged weather only for DK1/DE_LU/NO2. Reworked to the design
the user wants — per-coordinate forecast AND actuals columns with lags for every
zone that has features:

- **`feature_view.py`** — weather pivot is per (zone, point, variable):
  `wx_fc_*` / `wx_act_*` side by side (see the feature-pipeline section). The
  COALESCE merge, zone AVG and `weather_source` column are gone. `build_feature_view`
  gained a `weather_config` param (tests use a tmp config, not the real one).
- **`build_features.py`** — column lists in the config accept fnmatch globs
  (`_expand_column_globs`, fail-fast on unmatched patterns); `weather_source_col`
  field removed. Models/runner keep their defensive `weather_source` handling
  (harmless, protects against old artifacts).
- **`dk1_features.yaml`** — `future_known_weather: ["wx_fc_*"]`;
  `exog_columns_to_lag` adds `wx_fc_*` AND `wx_act_*` (lags 24/48/168);
  `actuals_lagged_only` adds `wx_act_*` (no at-hour actuals — leakage);
  `start` moved 2019-02-01 → 2022-01-01 (user decision: no pre-forecast-era
  fallback; rely on the Open-Meteo historical-forecast era only, ~2 years of
  data provisional until more sources are added).
- Terminology note: the `weather_actuals` table IS Open-Meteo — its archive
  endpoint serves the ERA5 reanalysis dataset; ERA5 mentions in comments refer
  to that, not to the deleted cdsapi pipeline.
- Expected artifact shape after rebuild: ~550 columns (64 fc at-hour + 192 fc
  lags + 192 act lags + the unchanged ENTSO-E/calendar blocks). **Rebuilding now
  requires `weather_actuals` to be populated** (wx_act lags feed the no-NaN gate) —
  an Actuals download from 2022 onwards for all six weather zones is enough.
- Tests: weather-view assertions rewritten per-point; new `test_build_features.py`
  for glob expansion. Suite: 26 passing.
- **Runner verbosity** — the per-block progress line in `epf/evaluation/runner.py`
  was DEBUG, so app runs (and default CLI runs) showed nothing between start and
  finish. Promoted to INFO with the block's test window in the message; streams
  live into the Forecasts page via the existing root-logger handler.
- **DNN run diagnosis (user's dnn_ar test run was multi-day slow):**
  (a) `configs/dnn.yaml` `num_workers: 8 → 0` — the DataLoader respawned 8
  worker processes every epoch for an in-memory ~11k-row TensorDataset,
  costing far more than the GPU compute (likely the dominant slowdown across
  150-trial searches × up to 4 seasons + 4-seed ensemble × ~366 daily blocks);
  (b) Optuna searches were invisible in the app (Optuna logs to stderr, no
  propagation) — new `tuning_log_callback` in `epf/models/base.py`, wired into
  the DNN and LightGBM tuners, streams "trial k/n: val MAE (best)" at INFO.
  Known quirk left in place: the tuning season is derived from the last train
  timestamp +1h, so the Nov–Dec 2023 artifact gap makes block 0 tune "autumn"
  on a January test day and block 1 immediately tune "winter" (double search
  at run start). Goes away when the gap is re-downloaded (roadmap step 6);
  consider deleting the gap-era `best_params.yaml` entries afterwards.
- **Minimal run logs (user request):** the app now streams only the artifact /
  walk-forward / model summary at start, tuning progress ("DNN tuning at block
  k: season, n trials" + per-trial lines), one `Block k/N done (test <date>)`
  line per block (planned N computed from the config grid in `runner.py`), and
  the final summary. Per-block internals (train/val partition sizes, per-seed
  val MAE, artifact path, iterator recap) demoted to DEBUG — CLI `--log-level
  DEBUG` still shows everything. `evaluation.yaml` `metadata_cols` emptied
  (artifact no longer has `weather_source`), silencing the startup warning.

_Earlier session (production cadence + seasonal hyperparameter store, 2026-07-07):_

- **Daily recalibration** — `evaluation.yaml` `recalibration_step_hours: 168 → 24`
  (production cadence; the user's decision).
- **`dnn_multi` removed** (user disliked its performance and its per-day architecture
  diverges from the per-row contract of the other families): `epf/models/dnn_multi.py`,
  `configs/dnn_multi.yaml` deleted; registry, compare/viz constants, docs cleaned.
  Recoverable from git history.
- **Seasonal best-hyperparameter store** — `epf/models/param_store.py`:
  `configs/best_params.yaml` holds one entry per (model, region, season)
  (meteorological seasons → retune at most 4×/year at season changes, replacing the
  old `retune_at_blocks: [0, 26]` block-index schedule, which is gone from code and
  configs). LightGBM/DNN `fit()` derives the upcoming test block's season from the
  train slice; on a season change it loads the stored entry (no Optuna search) or,
  if the season has no entry, searches once and saves. Repeat tests therefore run
  with zero searching and reproduce exactly (verified: identical MAE across two runs,
  second run 0 searches). `ModelConfig.region` (new field, set from
  `artifact.region` in `evaluation.yaml` / the Forecasts page) keys the store.
  Managed in the app: **Hyperparameters tab** on the Forecasts page (view entries as
  JSON, delete to force a fresh search) — verified in a live browser session.
- Tests: +3 (season boundaries, store round-trip, LightGBM skips search with stored
  params — search monkeypatched to fail). Suite: 24 passing.

_Earlier session (models/evaluation adaptation + Forecasts page, 2026-07-07):_

Roadmap steps 3–5 completed against the artifact the user built in step 2
(`features_dk1_hourly.parquet`: 21,202 rows × 163 cols, 2022-01-08 → 2025-01-08).

- **Models adapted to the new artifact** — calendar renames `hour`→`hour_of_day`,
  `dow`→`day_of_week` in `lear.py`, `lightgbm_model.py`, `dnn.py`, `dnn_multi.py`
  (domain dicts + config-key defaults) and in the four model YAMLs.
  `ModelConfig.target_col` default → `price_eur_mwh`; dropped the unused
  `feature_config_path`/`artifact_dir` fields.
- **Residual correction wired** — `evaluation.yaml` `model.residual_correction: true`
  (+ optional `residual_lags`) wraps any family in `ResidualCorrector`; the wrapper
  delegates attribute access to the base model, names runs `<base>_ar`, and exposes
  `_last_base_pred` so the runner records a `y_pred_base` column.
- **`epf/evaluation/orchestrate.py`** (new) — config loading, model instantiation and
  `run_from_config` moved out of `scripts/run_evaluation.py` (now a thin CLI) so the
  Forecasts page shares the exact same path. Paths anchored on `PROJECT_ROOT`.
- **Ljung-Box in run outputs** — `reports.py` writes `ljung_box.csv` (lags 24/168) on
  test residuals of `y_pred` and, when present, `y_pred_base` — the before/after view
  of the residual layer. Needs >168 scored test hours, silently skipped otherwise.
- **`evaluation.yaml`** — target `price_eur_mwh`; walk-forward dates moved inside the
  artifact range (the old 2025-12-24 test_end now fails validation, correctly).
- **Forecasts page wired** (see Frontend section). Verified in a live browser session:
  naive run from the UI end-to-end, results appear in the analysis tab.
- **Tests** — `tests/test_evaluation_pipeline.py` (3 tests: new-schema prepare_inputs,
  residual wrap via `instantiate_model`, runner+reports round-trip incl. ljung_box.csv).
  Suite: 21 passing. Smoke runs on the real artifact: `lear_ar` Oct–Nov 2024 test →
  MAE 18.35, rMAE 0.418; naive → rMAE exactly 1.000 (sanity).
- **Finding — artifact gaps**: the DK1 artifact covers only 80.6% of its hourly range;
  Nov–Dec 2023 fully empty, Dec 2024 sparse (264/744), Jan 2025 sparse. rMAE goes NaN
  when every naive t−168h lookup lands in a gap (correct masking, not a bug). Worth a
  step-2-style iteration on fill strategy / source data before headline runs.

- **`epf/models/residual.py`** — two-step hybrid layer for the high residual
  autocorrelation found in the initial research: `ResidualAR` (seasonal-lag AR on
  base-model training residuals, default lags 1/2/3/24/48/168 — short lags do the
  ARMA job, daily/weekly lags the Holt–Winters job) fitted by OLS via statsmodels
  `AutoReg` (fast enough to refit per walk-forward block; full ARMA/SARIMA MLE was
  rejected as too slow, Holt–Winters alone misses short-lag structure).
  `ResidualCorrector(base)` wraps any fit/predict model: adds the AR multi-step
  residual forecast to base predictions (decays to ~0 at far horizons).
  `ljung_box()` diagnostic table to verify before/after. Wire into the evaluation
  harness + model configs during the models adaptation. Tests: `tests/test_residual.py`.

- Rewrote `epf/features/feature_view.py` region-generic against the two-table DB
  (see the feature-pipeline section above): `ViewSpec` from per-region YAML,
  weather forecast→actuals COALESCE merge, per-zone weather vars derived from
  `weather_config.yaml`, region-neutral column names.
- New `configs/dk1_features.yaml` (view + artifact config in one file, template
  for other regions); `configs/features.yaml` kept untouched as reference.
- `calendar.py` takes country+tz from config; `FeatureConfig` flattened;
  `scripts/build_features.py` rebuilds view + artifact from one `--config`.
- `tests/test_feature_view.py` (4 tests, tmp-path DB): view values (net flows,
  solar null→0, weather merge/AVG/source flag), calendar join, config parsing,
  default flow-neighbor derivation. Suite: 14 passing.

_Earlier session (phases 3–5, 2026-07-07):_

- **Phase 5**: `tests/` suite added (see plan item 5) + a `## Tests` section in README.
  All 10 pass offline; real DB never touched (pytest `tmp_path` fixtures only).

- **Phase 3**: deleted `requirements.txt`; uninstalled `scypy`, `dotenv` (shim;
  `python-dotenv` kept and verified), `cdsapi`, `xarray`, `netCDF4` from the venv.
  Verified `epf` imports and `load_dotenv` still work.
- **Phase 4**: `.gitignore` — un-ignored `docs/` and `test*.py`, scoped `*.csv`/`*.json`
  to `data/**`, added `epf.egg-info/`. Renamed this file `project_contex.md` →
  `project_context.md`.

_Earlier session (production restructure, 2026-07-06):_

- Phases 1–2 of the plan above (dead-code deletion; `epf` package + editable install).
  Mapping: `functions/` → `epf/data/` (`entsoe.py`, `weather.py`, `database.py`),
  `app/common.py` → `epf/ui.py`, `features|models|evaluation/` → `epf/<same>/`;
  `epf.PROJECT_ROOT` anchors config/DB paths.
- **Hand-rolled logic replaced by library equivalents**: HTTP retry/backoff now uses
  `urllib3.Retry` via a mounted `requests.Session` (both APIs); DuckDB schema applied in
  one multi-statement `execute`; region seed via `executemany`.
  Retries are now silent (no per-attempt prints in the live log).
- **Comment reduction pass**: paragraph docstrings/comments cut to a few lines across
  the package (constraints kept, essays removed).
- **Added `README.md`** (layout, setup, run/CLI commands, house rules) and this plan.
- Verified: full byte-compile, package imports from outside the repo, DB lifecycle +
  fill-missing upsert on a scratch DB, `--help` of all CLI scripts. Real DB untouched.

_Earlier session (weather rework):_

- **Split weather into two sources/tables** — the misnamed `weather_actuals` (which held
  forecast data) is now `weather_forecast`; a new `weather_actuals` holds ERA5 reanalysis.
  `download_all_weather(..., source=)` / `add_weather(..., source=)` pick the endpoint
  (`SOURCE_URLS`); ERA5's native 100m wind is aliased into the `wind_speed_120m` column
  (`SOURCE_VAR_ALIASES`) since ERA5 has no 120m.
- **Expanded `configs/weather_config.yaml`** — all 8 zones now hold 5–10 sampling points
  (~59 total) on the real generation/load centres, each with a one-line rationale comment.
- **Data Manager map** — sampling-point map (colour-coded by variable group, zone-filterable)
  plus the weather-source multiselect in the weather section.
- **`scripts/migrate_weather_split.py`** — in-place, idempotent migration for the weather
  split so an existing DB needs no re-download.

_Earlier sessions:_

- Built the whole Streamlit dashboard (`app/`) — the three pages above.
- Data Explorer: capped, sliding one-year time window.
- Data Manager: lifecycle controls + downloads with Year/Month/Custom period selectors and
  live-streamed logs.
- Added per-report / per-chunk progress prints to the ENTSO-E download path (benefits CLI
  and UI). Weather already prints per point.
- Standardised on **exclusive end dates** across the download UI (avoids a stray 1-day
  extra request at year boundaries).
- Fixed a DuckDB "different configuration" error by using one read-write connection config
  app-wide.
- Restructured `configs/weather_config.yaml` from two mixed variable groups into the four
  single-purpose groups above and remapped every point.
- Added `streamlit` to `requirements.txt`.

## Environment

- Python **3.14** virtualenv at `venv/` (e.g. `./venv/bin/streamlit`, `./venv/bin/python`).
- `epf` is installed editable: `./venv/bin/pip install -e .` (extras: `[ml]`, `[dev]`).
- ENTSO-E needs `ENTSOE_API_TOKEN` in `.env`; Open-Meteo needs no key.
- See `README.md` for setup and all run/CLI commands.

## Roadmap — next steps (in order)

House rules that apply to every step: the real DB is **user-managed only** (see the
critical instruction at the top; tests use tmp paths), **git is manual** (assistant
never commits/stages — it stops and asks the user to commit at each boundary),
DuckDB is single-writer (close the app before CLI runs that touch the DB).

**1. Populate the DB (user, via Data Manager — no code changes).**
   The weather-table split needs no re-download (`scripts/migrate_weather_split.py`
   already applied). Still to fetch: a **Forecast** weather download so the expanded
   coordinates get rows (existing points survive via the fill-missing upsert), and an
   **Actual** download (Open-Meteo archive endpoint, serves ERA5 reanalysis) to fill
   `weather_actuals` — now **required** for the artifact (`wx_act_*` lags hit the
   no-NaN gate); 2022 onwards is enough since the artifact starts at the forecast era.

**2. First real artifact build (user-run, app closed).**
   `./venv/bin/python -m scripts.build_features` (default config
   `configs/dk1_features.yaml`) — builds `vw_dk1_hourly_features` in the DB, then the
   parquet. Inspect the build log: rows dropped by the no-NaN gate, column count
   (~550 expected with per-coordinate weather). Expect iteration here — publication
   gaps may force fill-strategy or column-list tweaks in `dk1_features.yaml` before
   the artifact is usable.

**3. ✅ Adapt `epf/models` to the new artifact** (2026-07-07, see session notes).

**4. ✅ Adapt `epf/evaluation` + configs** (2026-07-07). Not done from the original
   list: folding per-region artifact settings into `<region>_features.yaml` —
   `evaluation.yaml` duplication is minimal and the UI overrides it per region anyway.

**5. ✅ Wire the Forecasts page** (2026-07-07). The page reads the parquet artifact
   only — no DB connection, so single-writer is a non-issue there.

**6. Fill the artifact gaps + extend to 2020 — user download actions, then rebuild.**
   Diagnosed 2026-07-10: gaps are ENTSO-E border-report download holes
   (`physical_flows` / `scheduled_transmissions`; weather is complete — see
   session notes). Via Data Manager:
   - Re-download ENTSO-E reports **2023-10 → 2024-04** and **2024-11 → 2025-02**
     (upsert is idempotent; all reports is simplest).
   - **2020 extension**: ENTSO-E all reports **2020-01 → 2021-01** (DB starts
     2021) and weather **Actuals 2020-01 → 2022-01** (feeds the new
     `wx_fc_fallback_actuals` COALESCE; a Forecast download for that era would
     return reanalysis anyway).
   - First **fuel prices** download (2020-01 → today; creates `fuel_prices`
     automatically; EUA series only exists from Nov 2021).
   Then rebuild the artifact (app closed) and check coverage in the build log.
   Headline evaluation runs only make sense after this.

**6b. Wire fuel prices into the feature pipeline (assistant, after 6).**
   Daily→hourly ffill join of `fuel_prices` into the feature view, one column
   per series (`fuel_ttf_gas_eur`, `fuel_eua_co2_eur`), consumed **lagged-only**
   (D's close unknown at day-ahead gate closure; lags 24/48/168 like wx_act) via
   `exog_columns_to_lag` in `dk1_features.yaml`. Then rebuild + rerun.

**7. Later candidates (not committed to).**
   - Second region config (e.g. `de_lu_features.yaml`) to prove the generic pipeline —
     copy `dk1_features.yaml`, adjust zones/neighbors/generation.
   - Cross-model comparison report via `epf/evaluation/compare.py` on the new runs.
   - Recalibration is daily now, which the residual-AR layer benefits from; compare
     ljung_box.csv with/without the correction on a full run.
