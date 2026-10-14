# Project Context — master_thesis

_Last updated: 2026-10-08_

Handoff document: what this project is, how it is structured, and what to do next.
Sections 1–10 are durable reference. **Section 11 (Roadmap) is what to work on**;
section 12 is a condensed history kept only for decisions that still bind.

---

## 1. ⚠️ Critical instruction — never touch the database

**Do not create, delete, empty, overwrite, move, or run tests against
`data/database/energy.duckdb` or any DuckDB file under `data/database/` under any
circumstance.** The database is operated **only by the user**, through the Data Manager
page. Downloading, populating and rebuilding it is a manual, user-driven action.

If code needs a database, create a throwaway one under a **pytest `tmp_path` /
scratchpad path**. A previous session destroyed the user's data by pointing tests at the
real path; that must not happen again.

For DB-reading tests there is a copy at `data/database_for_tests/energy.duckdb` — that one
may be read. (`data/database/energy copy.duckdb` is the user's own backup inside the
protected directory: hands off.)

**Working copy (2026-09-15).** When a task needs to change data, it operates on a copy,
never the original: `data/database_dev/energy.duckdb` (copied from the live DB on
2026-09-15). Point the app and scripts at it with the `EPF_DB_PATH` env var
(`EPF_DB_PATH=data/database_dev/energy.duckdb ./venv/bin/streamlit run app/Home.py`);
unset, `epf.DB_PATH` is still `data/database/energy.duckdb`. Swapping copy and original
is the user's call.

**Git is manual.** The assistant never commits, stages or pushes; it stops and asks at
each boundary.

**DuckDB is single-writer** — close the Streamlit app before any CLI run that writes to
the DB (`scripts.build_features` creates the feature view inside it).

---

## 2. What this project is

A day-ahead **electricity price forecasting** platform for European bidding zones,
reworked from a research codebase into a functional application. It combines:

- **ENTSO-E Transparency** market data (prices, load, generation, cross-border flows, NTC)
- **Open-Meteo** weather — two sources: **forecast** (archived model runs) and
  **actuals** (ERA5 reanalysis)
- **Yahoo Finance** daily fuel & carbon prices (TTF gas, EUA carbon proxy)

Data lands in **DuckDB**, is browsed and managed through a **Streamlit** dashboard, is
compiled into a per-region **parquet feature artifact**, and is forecast by six model
families scored through a shared walk-forward harness.

Bidding zones seeded in `dim_region`: **DK1, DK2, DE_LU, NO2, NL, GB, SE3, SE4**.
Only **DK1** has a feature config so far.

---

## 3. Repository layout

All importable code lives in the installable **`epf`** package (`pip install -e .`).
App pages and scripts import `epf.*` directly. The one `sys.path` insert is in
`app/Home.py`, which adds its own directory so `shell` and `views.*` resolve for
Streamlit *and* for the test harness; nothing in `epf/` depends on it.

```
epf/
├── __init__.py      PROJECT_ROOT, DB_PATH, RESULTS_DIR (project paths)
├── ui.py            Streamlit helpers (connect, run_query, introspection, live_log)
├── data/            entsoe.py · weather.py · fuel.py · energinet.py · database.py
├── features/        feature_view.py · build_features.py · lags.py · calendar.py · validation.py
├── models/          base.py · lear.py · lightgbm_model.py · xgboost_model.py ·
│                    dnn.py · dnn_multi.py · ddnn.py · residual.py · param_store.py
└── evaluation/      splits · runner · metrics · statistics · benchmarks ·
                     reports · orchestrate · compare · run_analysis · viz
app/                 Home.py (st.navigation router) · shell.py (context bar, charts) ·
                     views/ (day_ahead, domain ×6, performance, overview, operations,
                     run_forecast, hyperparameters)
configs/             per-region features, per-model YAMLs, weather_config, evaluation, best_params
scripts/             build_features · run_evaluation · run_results_analysis · migrate_weather_split
data/database/       energy.duckdb — user-managed only
data/features/       built parquet artifacts
results/             per-run forecast outputs
tests/               offline pytest suite (no network, tmp_path DBs only)
```

**Layering rule:** `data` → `features` → `models` → `evaluation` → `app`. Nothing below
the app layer may import `epf.ui`; shared project paths live in `epf/__init__.py`.

---

## 4. Data pipeline (`epf/data/`)

DataFrame-first: downloaders return pandas DataFrames that `database.py` ingests. No
intermediate CSV/XML files.

- **`entsoe.py`** — self-contained ENTSO-E downloader returning tidy DataFrames.
  Zone reports (`day_ahead_prices`, `day_ahead_load_forecast`, `total_load`,
  `generation_by_type`, `day_ahead_solar_wind`, `water_reservoirs`) and border reports
  (`physical_flows`, `scheduled_transmissions`, `forecasted_transfer_capacities`).
  Key objects: `ReportConfig`, `download_all_reports`, `download_zone_report`,
  `download_border_report`, `ZONE_REPORTS`, `BORDER_REPORTS`, `ZONE_LABELS`,
  `REAL_BORDERS`. Requests chunked to ≤1 year (ENTSO-E cap); `period_end` is **exclusive**.
  Borders are real interconnectors only, not a Cartesian product.
  **Known inconsistency:** `SE4` is commented out of `ZONE_LABELS` but still present in
  `INTERCONNECTORS`/`REAL_BORDERS` and in the DB region seed — so a future SE4-adjacent
  region config could request a `net_flow_se4` column that can never be populated.

- **`weather.py`** — Open-Meteo downloader, config-driven by `configs/weather_config.yaml`.
  Each region has one or more sampling *points*; each point requests only its own
  variables. `download_all_weather(start, end, source=...)`; `source` selects the endpoint
  (`SOURCE_URLS`): `"forecast"` (historical-forecast API, history from ~late 2022) or
  `"actuals"` (ERA5 archive API). ERA5 has no 120 m wind, so `SOURCE_VAR_ALIASES` swaps in
  its native 100 m, stored in the same `wind_speed_120m` column.

- **`fuel.py`** — Yahoo Finance daily fuel/carbon downloader (no API key).
  `FUEL_SERIES`: `ttf_gas` (`TTF=F`, Dutch TTF front-month future, EUR/MWh, 2021+) and
  `eua_co2` (`CO2.L`, WisdomTree Carbon ETC in EUR — a proxy tracking EUA futures; real
  ICE quotes are paywalled; history from Nov 2021). Daily closes at UTC midnight,
  **end exclusive**.

- **`energinet.py`** — Energi Data Service (Energinet) balancing-market downloader, no
  key. `EDS_DATASETS` maps each dataset to its own table and an API→DB column map (EUR
  only): `ImbalancePrice` → `imbalance_prices` and `MfrrEnergyActivationMarket` →
  `mfrr_energy_activation` (15 min, from 2025-03-04); `mFRRCapacityMarket`,
  `MfrrCapacityMarketExtra`, `AfrrReservesNordic` → `mfrr_capacity`,
  `mfrr_capacity_extra`, `afrr_capacity` (hourly); `FcrDK1` → `fcr_capacity` (hourly,
  fixed region DK1). Requests filter `PriceArea` to the chosen regions (default DK1/DK2 —
  `AfrrReservesNordic` also carries FI/NO1/… which `dim_region` does not seed). **Rate
  limit:** documented 1 req/s, but ~8 calls/minute already earn a 120–300 s HTTP 429 ban,
  so calls are paced `REQUEST_INTERVAL_SEC` = 15 s and a 429 sleeps out the announced ban.
  **Windows:** the API reads `start`/`end` in Danish local time by default (a "UTC day"
  came back shifted to 22:00→21:45 UTC in the live smoke test); requests pass
  `timezone=UTC` so windows are UTC, end exclusive, like every other downloader.
  ENTSO-E also gained `balancing_energy_prices` (A84/A16 activated balancing energy prices,
  15 min, aFRR/mFRR × up/down) — for DK1 it duplicates the mFRR marginal prices in
  `imbalance_prices`, but it is the region-generic source for other zones (DE_LU needs its
  control-area EIC mapped first; see the `ponytail:` note in `entsoe.py`).

- **`database.py`** — owns the DuckDB schema and all DB operations. Lifecycle:
  `create_database`, `empty_database`, `delete_database`, `seed_regions`. Ingest:
  `add_entsoe_reports`, `add_weather`, `add_fuel_prices`, `build_database`, `table_counts`.
  Ingest is a **fill-missing upsert** (existing non-null values kept, only NULL gaps
  backfilled), so re-downloading a window is idempotent. `DATA_TABLES` lists every data table.

---

## 5. Database

- File at **`data/database/energy.duckdb`**, created/populated/deleted through the Data
  Manager page.
- Tables: `dim_region` (seed) + the data tables in `DATA_TABLES`. Zone tables keyed
  `(timestamp_utc, region)`, border tables `(timestamp_utc, from_region, to_region)`.
- Weather is **two tables sharing one schema**: `weather_forecast` (archived model runs)
  and `weather_actuals` (ERA5), both keyed `(timestamp_utc, region, point)`.
  `add_weather(con, start, end, source=...)` routes to the matching table.
- `fuel_prices` is EU-wide, keyed `(timestamp_utc, series)` — no region column.
  `add_fuel_prices` runs `CREATE TABLE IF NOT EXISTS` first, so old DBs need no migration.
- New tables need no migration: `add_entsoe_reports`, `add_energinet`, `empty_database`
  and `table_counts` all run the idempotent `SCHEMA_SQL` first, so an older DB gains any
  missing table the first time it is used.
- Schema changes that only rename/add tables can be applied without re-downloading via
  `python -m scripts.migrate_weather_split --db <path>` (idempotent, app closed).

---

## 6. Feature pipeline (`epf/features/`) — region-generic

One YAML per bidding zone (`configs/<region>_features.yaml`; only `dk1_features.yaml`
exists) holds ALL region specifics — nothing region-bound is hardcoded in code.

- **`feature_view.py`** — `ViewSpec.from_yaml` parses `region:` + the `view:` section
  (holiday country, local tz, load-forecast/RES/weather zones, per-zone generation columns,
  flow/sched/NTC neighbours; flow neighbours default to the real interconnectors in
  `entsoe.REAL_BORDERS`). `build_feature_view(spec, db_path)` creates
  `vw_<region>_hourly_features` (VIEW by default, `materialize=True` for a TABLE); empty
  sections are omitted from the SQL entirely. **Every source is averaged to the UTC
  hour** (decision 2026-09-15, §12): the day-ahead price went quarter-hourly on
  2025-10-01, and many exogenous series were quarter-hourly before that. The target hour
  must be complete — 4 quarters, or a single native-hourly `:00` row — else it is dropped
  (drop, don't impute); features average whatever quarters exist. Column names are region-neutral: target
  `price_eur_mwh`, `load_actual_mw`, and zone-suffixed features
  (`load_forecast_mw_<z>`, `gen_<z>_<type>`, `net_flow_<z>`, `rf_<res>_mw_<z>`).

- **Weather** (per-coordinate, two sources): one column per sampling point and variable,
  derived from `configs/weather_config.yaml`, from both tables side by side —
  `wx_fc_<var>_<zone>_<point>` (forecast, admissible day-ahead: at-hour + lags) and
  `wx_act_<var>_<zone>_<point>` (actuals, realized: lagged-only, enforced by the leakage
  gate). The `wx_fc_fallback_actuals` view flag (on for DK1) COALESCEs each `wx_fc_*`
  column to its `wx_act_*` sibling where the forecast table is empty, so the artifact can
  start before the Open-Meteo forecast era (realized weather as a perfect-forecast proxy —
  standard EPF backtest practice, mild look-ahead vs a live run). 64 fc + 64 act columns
  for the DK1 zone set (DK1 11, DK2 8, DE_LU 15, NO2 10, NL 11, SE3 9; GB/SE4 have no
  features so no weather).
  **Changed 2026-09-16 (§11.5):** `wx_act_*` is no longer lagged into the artifact —
  ERA5 publishes ~5 days behind (the DB copy was 15 days stale), so its lags were NULL
  for exactly the newest rows and the no-NaN gate deleted the hours an operational
  forecast needs. It stays in `actuals_lagged_only` as a leakage guard and still feeds
  the `wx_fc_fallback_actuals` COALESCE for the pre-2022 era. A DK1 rebuild is now
  **364 columns** (was 556); only `wx_fc_*` (64) enters the feature set.

- **Fuel prices** join as a daily→hourly forward-fill, consumed **lagged-only** (day D's
  close settles after the day-ahead gate, so at-hour would leak): the artifact carries
  `fuel_ttf_gas_eur_lag_{24,48,168}` and `fuel_eua_co2_eur_lag_{24,48,168}`.

- **`calendar.py`** — hour/day/month/iso-week/holiday/DST from the config's country +
  local tz. Raw ints/bools; per-model encoding belongs in each model's `prepare_inputs`.

- **`build_features.py`** — `FeatureConfig` (flattened column lists);
  `build_feature_frame(cfg, spec)`; defaults `price_eur_mwh` /
  `data/features/features_<region>_hourly.parquet`. Column-list entries may be fnmatch
  globs (e.g. `"wx_fc_*"`), expanded against the view's columns at build time — adding or
  removing sampling points needs no config edit. Order: fills → lags → future-known
  passthrough → calendar → warm-up trim → no-NaN drop → validation gates.

- **`validation.py`** — gates run before the artifact is written; a failure aborts the
  build. `run_all_gates` runs unique-index, no-leakage and no-feature-NaN.
  Continuity/row-count gates are deliberately **not** run: genuine ENTSO-E publication
  gaps would fail them on valid data (drop, don't impute).

- **`scripts/build_features.py`** — rebuilds the view then the artifact from one
  `--config` (default `configs/dk1_features.yaml`). Writes the view into the DB: app closed.

---

## 7. Model families (`epf/models/`)

All six consume the **same artifact** (single feature space, Lago et al. 2021 §3) and
implement the same `fit(X, y)` / `predict(X)` contract, so Diebold-Mariano comparison is
valid. `BaseForecaster` provides seeding, the fit/predict preambles, the MI pre-filter and
the shared numerical helpers; `@register("<name>")` puts a family in the registry that
both the CLI and the app read.

| Family | Shape | Notes |
|---|---|---|
| `naive_last_week` | per-row | Benchmark: price at t−168 h. The rMAE denominator. |
| `lear` | 24 per-hour regressions | LASSO or elastic net (`alpha_selection.l1_ratio`, 0.75 = Uniejewski et al. 2016). Arcsinh-median "Invariant" scaling. Deliberately **unfiltered** — LASSO self-selects. |
| `lightgbm` | per-row, global | Native categoricals, Berhu objective, MI top-k filter. |
| `xgboost` | per-row, global | Structural twin of LightGBM for a head-to-head marginal-gain study. |
| `dnn` | per-row, single output | Catalão et al. 2007; deliberately single-output (vs Lago §4.5 multi-output) so it shares the per-row contract. Seed ensemble. |
| `dnn_multi` | per-day, 24 outputs | Lago-canonical curated narrow input widened ×24; MI trim on the widened matrix. |
| `ddnn` | per-day, 24×k outputs | **Distributional** (Marcjasz et al. 2023): probability layer emitting Normal (k=2) or Johnson's SU (k=4) parameters, trained on the NLL. Subclasses `dnn_multi`, swapping head width, loss and target scaler. |

**Cross-cutting mechanisms:**

- **Berhu (reverse-Huber) loss** — all previously MAE-trained families. L1 for residuals
  ≤ δ, quadratic above, with **δ = median(|residual|)** recomputed every batch/boosting
  round (self-calibrating, no magic number). Fixes spike-magnitude undershoot: MAE
  optimizes the conditional median and is insensitive to error size. Two non-obvious
  requirements, both implemented: (a) early stopping and the Optuna objective select on
  the Berhu loss too, else pure-MAE selection re-picks the shrinking fit; (b) trees are
  anchored at `mean(y)` (`base_score` for XGBoost, `init_score` + re-add at predict for
  LightGBM), because a custom objective boosts from 0 and cannot climb to the price level
  before early stopping. LEAR is excluded — it already fits squared error.
- **Seasonal best-params store** (`param_store.py` → `configs/best_params.yaml`) — one
  entry per (model, region, meteorological season). A season with a stored entry reuses it
  with **zero** Optuna searching; only an unseen season triggers one search, which is then
  saved. At most 4 searches per model/region/year. Managed in the app's Hyperparameters tab.
- **MI top-k pre-filter** (`base.mi_select_features`) — mutual information against the
  target on the training slice only, recomputed on season change, reused unchanged at
  predict so schemas match. `always_keep` fnmatch patterns protect calendar columns and
  `fuel_*`. **`fuel_*` must stay protected in every filtered family**: the ranking is
  recomputed per season, so unprotected it could be kept in one season and dropped in the
  next, silently breaking cross-model parity. `tests/test_feature_filter.py` guards this.
- **Residual-AR correction** (`residual.py`) — optional two-step hybrid: a seasonal-lag AR
  (default lags 1/2/3/24/48/168) fitted by OLS on the base model's training residuals,
  added to its predictions. Wrapping any family names the run `<base>_ar`. **Refused for
  `ddnn`**: the AR layer would correct the point forecast but not the predictive
  distribution, so CRPS/coverage would describe something other than the served forecast.

---

## 8. Evaluation harness (`epf/evaluation/`)

- **`splits.py`** — `WalkForwardConfig` + `iterate_walk_forward`: test is one contiguous
  step-sized block, train is everything strictly before it, both intersected with the
  artifact index so publication gaps propagate naturally. Asserts no leakage per block.
- **`runner.py`** — drives fit → predict per block, assembles `forecasts.parquet`
  (`y_true`, `y_pred`, `y_naive`, `block_id`, `train_size`, plus per-seed member
  predictions and `y_pred_base` when present). Distributional models additionally
  contribute a `y_q###` percentile grid (level in per-mille), `y_pred_mean` and a per-hour
  `crps`. `y_pred` stays the **median** (the paper scores MAE on the median, RMSE on the
  mean), so MAE/rMAE/DM against the point families keep working unchanged.
- **`metrics.py`** — MAE, RMSE, sMAPE, rMAE (denominator = the 168 h seasonal naive), plus
  the probabilistic block when a quantile grid is passed: `crps`, `pinball`,
  `coverage_50/90`, `kupiec_p_50/90`. Point models get exactly the same dict as before.
- **`statistics.py`** — Diebold-Mariano (1995) with truncated rectangular HAC variance,
  Harvey-Leybourne-Newbold small-sample correction and a Student-t reference — the same
  configuration as R's `forecast::dm.test` and epftoolbox.
- **`reports.py`** — persists a run to `results/{model}_{run_id}/`: `forecasts.parquet`,
  `per_block_metrics.csv`, `metrics.yaml`, `metadata.yaml`, and `ljung_box.csv`
  (before/after the residual layer; needs >168 scored hours, silently skipped otherwise).
- **`orchestrate.py`** — the single config→run path shared by the CLI and the Forecasts
  page: load config, load artifact, instantiate the model (optionally residual-wrapped),
  run, persist.
- **`compare.py` / `run_analysis.py` / `viz.py`** — cross-run analysis: pairwise DM
  matrices, per-segment metrics, residual diagnostics, and the thesis figures. `viz`
  carries the shared model palette and thesis matplotlib style.

Recalibration is **daily** (`recalibration_step_hours: 24`) — the production cadence.
Anything in the code or figures still saying "week" for a recalibration block is a
leftover from the old 168 h cadence.

---

## 9. Frontend (`app/`) — Streamlit multipage dashboard

Run: `streamlit run app/Home.py` from the project root, using the venv.

> **Reworked 2026-09-23 — see §11.6 for the plan and its phase log.** All seven phases
> are done.

- **`epf/ui.py`** — shared helpers: a short-lived DuckDB `connect()` (one read-write
  configuration app-wide; DuckDB refuses mixed configs in one process), `run_query`, table
  introspection, `series_label`, and log streaming (`capture_output`, `live_log`).
- **`.streamlit/config.toml`** — the theme. Light base, `#0072B2` primary, and
  `chartCategoricalColors` set to the Wong palette from `epf/evaluation/palette.py`, so
  Altair charts and the thesis figures agree without per-call `color=` arguments.
- **`app/Home.py`** — **entry point and router only.** `st.set_page_config` (once, for the
  whole app) plus `st.navigation` with sections *Forecast · Market data · System ·
  Operations*. **Operations is not built at all when `EPF_READONLY`** — a public visitor is
  never shown a door that is locked. The old `app/pages/` number-prefix convention is gone.
- **`app/shell.py`** — the page shell. `context_bar()` renders one zone / delivery-day
  (with ◀ ▶) / timezone bar and returns a `Context`; state round-trips through
  `st.query_params`, so a view is a shareable URL. Also `chart()` (Altair, house style,
  `step=True` for per-MTU series), `hour_table()` (+ CSV) and `to_display()`. **This module
  is the only place that leaves UTC** — database, artifact and thesis figures stay UTC;
  display defaults to CET with a UTC toggle. `Context.window_utc()` builds both ends from
  dates and localises each, so a delivery day is 23 or 25 hours across a DST switch, and
  `Context.resample()` applies the bar's **Native MTU / Hourly mean** resolution (the
  same reduction the feature view uses, so a chart labelled hourly agrees with the
  artifact). `goto_day()` moves the day from a page body, which runs after the date
  widget exists. Pinned by `tests/test_shell.py`.
- **`app/views/day_ahead.py`** — **the landing page.** For the selected zone and delivery
  day: baseload / peak (08–20 market time) / off-peak / min / max / spread as a KPI strip,
  the settled price curve drawn as **steps** (a price holds across its MTU; interpolating
  draws a ramp that never traded) with the published forecast overlaid when
  the forecasts database holds one for the zone (`fc.da_forecasts`), and the MTU table
  beside it with CSV export.
  **2026-09-26:** a *Forecast* switch picks one of LEAR · DDNN · Naive (t−168 h). DDNN
  draws its 50 % / 90 % intervals as shaded bands (`shell.chart(bands=…)`; P5/P25/P75/P95
  also in the table), held flat across an hour's quarters since they are intervals for
  the hourly mean. The naive (same MTUs a week earlier, from the DB) is offered for every
  zone, so zones without a model still show a forecast; a day whose auction has not
  cleared no longer stops the page — it shows the forecast alone.
- **`app/views/domain.py`** — **all six MARKET DATA pages from one renderer** plus a
  `DOMAINS` dict (Prices · Load · Generation · Transmission · Balancing · Weather).
  `st.Page(partial(render, key), …)` in the router; `epf.ui`'s introspection is reused
  unchanged. What counts as "a series" is derived from each table's own shape — a
  dimension beyond `region` (weather `point`, a border pair, a fuel `series`), else
  several value columns (generation by fuel), else the zones themselves. **A page always
  opens on exactly one series**, never all of them, and only ever on one that actually
  holds data (see §11.6's phase log). Replaced the old `explorer.py`.
- **`app/views/performance.py`** — the evaluation-run analysis lifted out of the old
  `3_Forecasts.py`: single-run deep dive, or cross-model mode (metrics, DM heatmaps,
  error profiles, per-block timeline). Reads only `results/*/`, never the DB. These are
  **backtests** and must not be read as today's prediction — that is the Day-ahead page.
- **`app/views/run_forecast.py`** / **`app/views/hyperparameters.py`** — the other two
  tabs of the old Forecasts page, now Operations pages (dev-only; `run_forecast` pulls
  torch/LightGBM/XGBoost into the web process, which the deployment's subprocess model
  exists to avoid).
- **`app/views/imbalance.py`** / **`app/views/battery.py`** — the *Balancing & battery*
  section (2026-10-14): the live job's served imbalance forecast vs the realised price,
  and the simulated battery's dispatch and revenue. Read the live tables
  (`imbalance_forecasts`, `battery_dispatch`, `imbalance_drift`) joined with
  `imbalance_prices`; DK1 only. Details in `docs/imbalance-battery-project.md` (T8).
- **`app/views/overview.py`** — per-table row counts. Was the landing page; demoted to
  *System → Platform status* now that the forecast is the front door.
- **`app/views/operations.py`** — create/empty/delete the DB; download ENTSO-E, weather and
  fuel into it. Each section has a Year/Month/Custom period selector (Custom = start +
  exclusive end) and streams progress live. Shows a **coverage table** (per table and per
  zone/border/series, flagging series missing ≥1 whole day inside their range) and a **map
  of all weather sampling points**, colour-coded by variable group. Keeps its own
  `READONLY` guard even though the router already hides it — it can empty the database and
  spend the ENTSO-E token, and the deployment has no authentication.

---

## 10. Environment

- Python **3.14** virtualenv at `venv/` (`./venv/bin/python`, `./venv/bin/streamlit`).
- `epf` installed editable: `./venv/bin/pip install -e ".[ml,dev]"`.
- ENTSO-E needs `ENTSOE_API_TOKEN` in `.env`; Open-Meteo and Yahoo Finance need no key.
- See `README.md` for setup and all run/CLI commands.

**Current state (2026-09-02):**
- Artifact: `data/features/features_dk1_hourly.parquet` — **26,680 rows × 557 cols,
  2021-10-25 → 2026-07-01**. The start is capped by the EUA carbon series (begins ~2021-10).
- `configs/best_params.yaml` holds: `ddnn`/dk1 (spring, summer, winter), `lightgbm`/default
  (winter), `xgboost`/default (winter).
- **Retune caveat:** the `lightgbm` and `xgboost` entries were tuned under the old MAE
  objective and on an input set without protected `fuel_*`. They are *reused until
  deleted*. Delete them in the Hyperparameters tab before a headline run so the search
  reflects the current loss and inputs.
- **Correction (2026-09-15):** the `lightgbm/default/winter` and `xgboost/default/winter`
  entries (`learning_rate: 0.1817…`) were never real tuning — `tests/test_xgboost.py` and
  `tests/test_berhu.py` wrote them into the real store on every suite run (seeded 3-trial
  search on synthetic January data). `tests/conftest.py` now redirects the store to
  `tmp_path` for every test, and the two entries were removed.
- No headline (tuned, full-window) run has been done for any family yet.
- **Superseded 2026-09-26:** first tuned all-family run done (§12, 2026-09-26);
  `configs/best_params.yaml` now holds all four seasons for `lightgbm`, `xgboost`, `dnn`,
  `dnn_multi` and `ddnn` under `dk1`, all tuned 2026-09-26 on the dev artifact. The old
  `ddnn` entries (2026-09-15, pre-A03-fix data) were discarded and re-searched.

**Hourly-mean artifact (2026-09-15):** `data/features/features_dk1_hourly_hmean.parquet`
— **26,646 rows × 556 cols**, same window, built from the DB copy with the hourly-mean
view. The old `features_dk1_hourly.parquet` (`:00` snapshots) is left untouched. Verified
against it: the target is identical before 2025-10-01 (max |diff| 0.0); on the 3,818
common hours after, the `:00` snapshot differed from the hourly mean by **9.94 €/MWh MAE**
(max 227.65). Feature changes before the switch come from quarter-hourly neighbours
(DE_LU/NL) — typically small (NL load forecast p50 161 MW on ~11 GW), larger for solar
(the `:00` instant sits on a ramp). The biggest jumps (up to 7.2 GW) are **source
glitches** in ENTSO-E (e.g. NL load forecast 2022-03-09 12:30–13:00 reads 17–29 GW vs
~10.5 GW); the mean dampens them but does not remove them — a candidate for an outlier
gate later. Use the new artifact for headline runs once the swap is confirmed.

---

## 11. Roadmap — next steps

### 11.1 Codebase cleanup — ✅ Tiers 1–3 done (2026-09-02)

A full structural audit found ~270 lines of dead code, ~500 lines of duplicated model
scaffolding, 286 editor-fold marker comments, and several stale comments that contradicted
the code. Tiers 1–3 are complete: **11,348 → 10,468 lines of project Python** with the
model layer down 3,298 → 2,741 (including a new shared `_nets.py`), suite green
throughout (72 → 78 tests), and the harness re-verified end-to-end on the real DK1
artifact (naive rMAE exactly 1.000; LEAR 0.480 on a 3-day window).

**Tier 1 — mechanical, zero behaviour change** ✅
1. Strip all `# region:` / `# endregion` fold markers.
2. Delete dead code: `WalkForwardConfig.from_yaml` (no callers), `BaseForecaster.save`/
   `load` (never overridden), `recalibrate` on all families (never called), unused
   `ModelConfig` fields, `_dummy_idx`, two unused validation gates, unused viz constants,
   commented-out `RUN_DIRS` blocks, `configs/features.yaml`.
3. Cut `epf/evaluation/__init__.py`'s re-export block (no consumers; it forced an eager
   matplotlib import).

**Tier 2 — structural repair** ✅
4. Extract the duplicated model scaffolding into `base.py`: `resolve_device`,
   `seed_everything`, `suggest_param`, `run_search`, calendar one-hot helpers,
   `InvariantScaler` (moved out of `lear.py`, where it was a private name imported by two
   other modules), and the shared `fit`/`predict` preambles.
5. Collapse the two model registries into one — `@register` the naive benchmark and delete
   `orchestrate.MODEL_REGISTRY` plus its reconciliation branch.
6. Move `DB_PATH`/`RESULTS_DIR` to `epf/__init__.py`, breaking the features → `epf.ui`
   (Streamlit) dependency inversion.
7. Unify the four separate colour palettes into one, **and add XGBoost / dnn_multi / ddnn**
   — `viz.MODEL_COLORS` acted as a model whitelist, so runs from those three families were
   being silently dropped from every figure.

**Tier 3 — correctness-adjacent** ✅
8. Relabel "week"/168-hour recalibration blocks now that the cadence is daily (reaches
   thesis figures and the LaTeX caption).
9. Fix `pyproject.toml` extras: `holidays`, `numpy`, `matplotlib` are required by core
   modules, not optional ML ones.
10. Sweep stale comments (LSTM references in `base.py`, the rMAE "no-change" claim, LEAR's
    docstring omitting the elastic-net branch, "val MAE" where it is now Berhu loss,
    Phase-N archaeology) and strip `#!debugg` lines from three configs.

Two decisions taken while executing, worth knowing:
- `week_regime` (the calm/spike segment column) was **renamed `block_regime`**, since
  recalibration is daily. It is recomputed in-process from `forecasts.parquet` every
  time, so no stored run needed migrating — but any hand-written analysis referring to
  `week_regime` needs the new name.
- The palette is no longer a whitelist. `viz.MODEL_COLORS` silently dropped any family
  it did not list (XGBoost, dnn_multi, ddnn were all invisible in figures). Colours now
  resolve through `epf/evaluation/palette.py`, which maps registry names, `_ar`-wrapped
  names and run-directory labels onto one family colour and falls back to a cycle for
  anything unknown, so a new family can never vanish again.

**Deferred (Tier 4, not committed to):** `print()` → `logging` in `epf/data/*` (which
would let the ~45-line stdout-redirect bridge in `epf/ui.py` go); an explicit protocol to
replace the runner↔model private-attribute contracts; `run_results_analysis.py` taking
`--runs` instead of a source edit; tests for `statistics.py` and `metrics.py` — the DM
test is the significance claim in the thesis and currently has no test at all.

### 11.2 Fill the remaining artifact gaps (user download actions)

Diagnosed 2026-07-10: gaps are ENTSO-E border-report download holes (`physical_flows` /
`scheduled_transmissions`); weather is complete for the artifact era. Missing
`net_flow_*` → NaN → the no-NaN gate drops those rows. Via the Data Manager (upsert is
idempotent; "Download all" over the window is simplest), then rebuild the artifact with
the app closed and check coverage in the build log:

- Re-download **2023-10 → 2024-04** and **2024-11 → 2025-02**.
- The Data Manager's coverage table now flags exactly which series/zones are short, so
  drive this from there rather than from the dates above if they disagree.

### 11.3 Headline runs

Only meaningful after 11.2. Delete the stale `lightgbm`/`xgboost` best-params entries
first (see §10). Then run each family over the same test window and compare via the
Forecasts page's cross-model mode / `scripts.run_results_analysis`.

### 11.3b Imbalance-market battery project (`docs/imbalance-battery-project.md`)

- **Phase 0 ✅ (2026-09-15)** — target = hourly mean, all series (§6, §12).
- **▶ To continue: open `docs/imbalance-battery-project.md` → "RESUME HERE"**
  (handoff 2026-10-01). **First give Guillermo a written status preview and proposed
  experiments; run nothing until he approves** (his instruction). State: T1–T5 done;
  T2 delays measured (price 30, state 15 → proposed 30, mFRR activation 0 min); the
  h sweep found LightGBM at **h = 15 beats the DA spot** (rMAE 0.962, DM p 0.0015),
  h30/h60 do not; **D1 open**. New since 2026-09-29: per-group delays (`table:` key
  in `realized`), `configs/dk1_imbalance_features_h{15,30}.yaml`,
  `run_evaluation --artifact`. Suite 131.
  **2026-10-02:** D1 = h15 / state delay 30 (default config now h15). `ddnn_row`
  retuned at h15 is the best model (MAE 49.72, rMAE 0.957, DM vs spot p 3e-4, CRPS
  38.87). T6 done: `epf/battery.py` MPC — ddnn mean +35.8 €/day over spot-only
  (247 vs 211, p 0.003). Next: T7 live job. Suite 135.
  **2026-10-05:** literature recommendation evaluated (imbalance doc §0.5): the DK1
  imbalance price is a formula of direction + spot + mFRR/aFRR components (98.6 %
  exact) → two-stage model (E3) and the 1-min `PowerSystemRightNow` feed (E2) proposed.
  E1 (activation lag 1, delay −15; 0/16 revisions) **adopted as default**: LightGBM
  rMAE 0.890, battery 289.7 €/day (spot-only 210.1). E4 (DK2 lags) no gain. E2
  (`PowerSystemRightNow` 1-min → table `power_system_rt`, `realtime:` window features):
  rMAE 0.880, battery 296.4 (vs E1 n.s.), not default yet. E3 `two_stage` model: below
  E1 as first built; after the A/B diagnosis (the three-atom median was the problem)
  its spread models became per-regime quantile regressors: **two-stage on E2 inputs is
  the best model — MAE 42.96 (rMAE 0.827), battery 308.0 €/day (+18.3 vs LightGBM E1,
  p 0.012)**; on E1 with the quantile grid: exact median MAE 42.67, CRPS 33.68. The
  mixture mean is a worse dispatch input than the medians (up-side L2 overshoots).
  `ddnn_row` crashed (JSU delta → 0) → `min_tail: 0.1` added, not rerun. T7 paused.
  `realized` entries take `region:`; runner writes `_last_extra_cols`. Suite 140.
  **2026-10-06:** E2 live cost measured (cheap: +1 call/quarter, 59 MB/yr, +56 MB RSS;
  the risk is feed gaps → E1 fallback). Two-stage gained per-stage Optuna (3b) and
  `scripts/recalibrate_quantiles.py` (3c, rolling PIT remap / CQR). Tuned two-stage E2:
  battery **309.4 €/day** (+19.7 vs LightGBM E1, p 0.001; 80 % of days beat spot), tuned
  mixture median MAE 42.15; PIT remap → CRPS 32.92, PIT coverage 0.498 / 0.895. Closed-
  interval coverage overstates here (22.6 % of prices sit on the spot). Suite 142.
  **Decided 2026-10-06:** served model = tuned two-stage on E2 (weighted rule for
  dispatch, PIT-remapped quantiles); E2 is the default feature config, E1 kept as the
  fallback (`dk1_imbalance_features_e1.yaml`). **Next (to present, not run):** step 5
  (longer E1 revision poll) → T7 live job — the checklist is in the imbalance doc's
  RESUME HERE block.
  **2026-10-07:** `ddnn_row` retired (not served, not in T7). Step 5 (12 h E1 revision
  poll) and the E1 two-stage fallback tuning started — see the imbalance doc.
  Same day: E1 fallback = untuned (tuning gave nothing); **T7 steps 1–7 built**
  (`scripts/imbalance_update.py` server side: feeds, tails, fallback chain E2 → E1 →
  spot, DuckDB tables `imbalance_forecasts` / `imbalance_pit_map` / `battery_dispatch`,
  live PIT remap, simulated MPC; `scripts/imbalance_live.py` subprocess: daily fit at
  00:35 UTC, per-quarter predict) — live = backtest exactly (parity checks). **Battery
  day is now the local delivery day** (the UTC day's last hours had no published spot
  in the morning — a backtest look-ahead); battery € restated: served model 297.2 €/day
  (+23.0 vs LightGBM E1, p 0.001). Next: step 8 (`run.py` thread), 9 (drift), 10–11.
  Suite 149.
  **End of 2026-10-07 (handoff):** T7 steps 1–10 done — drift monitoring (step 9) and a
  5-h local trial run on the dev DB (20/20 quarters served by E2, 32 s each, no memory
  growth, live = rebuilt afterwards in 20/20); step 5 closed (0/48 activation revisions).
  Drift warns, and it is real: at-spot regime 36 % last week vs 21 % in training. **Open
  for the next session** (listed in the imbalance doc's RESUME HERE): Railway rollout +
  decision 5 (A03 data on the volume), an optional run past midnight, the drift response,
  commit/housekeeping. Suite 152.
  **2026-10-13:** Railway volume verified already free of the A03 bug (ENTSO-E tables
  equal the repaired dev copy); rollout package built and handed to Guillermo (balancing
  history, seeded log, artifacts, merged store); LightGBM thread cap for the live fit
  (`EPF_IMBALANCE_THREADS`, default 4); live paths simulated incl. both DST days — the
  autumn repeated hour has no `PowerSystemRightNow`, E1 covers it; drift experiments: no
  variant helps on the drift weeks. Railway deploys `prod` (no imbalance job yet) —
  merge plan and details in the imbalance doc's RESUME HERE. Suite 152.
  **2026-10-14:** live on Railway since 10-13 18:45 UTC (`prod` 865b85d). First night:
  00:35 refit and the daily job alongside the quarters OK (peak 3.85 GB of 8); 49
  quarters lost overnight to a missing DK1 day-ahead (the volume swap put back a
  pre-auction snapshot). Fixes: price top-up retries if tomorrow's DK1 is incomplete,
  WARNING on fallback quarters, ENTSO-E token masked in logs. Suite 156.
- **Restarted 2026-09-28** after the day-ahead product was finished. The reconciled
  status, stale assumptions, open decisions (D1–D7) and ordered TODO (T1–T9) live in
  `docs/imbalance-battery-project.md` §0 — that list is authoritative.
- **Phase 1 ✅ code (2026-09-15)** — `energinet.py` + A84 `balancing_energy_prices`, Data
  Manager section, offline tests. Smoke-tested live on one day into the DB copy. The full
  history download (2025-03-04 → now) is a user Data Manager action on the copy —
  **done in the dev copy** (verified 2026-09-28, T1: ~55k 15-min rows per zone).
- **Phase 2 next** — 15-minute feature view + artifact + T−h leakage profile. **Open
  decision:** operating lead time `h`. Measure the publication delay of `imbalance_prices`
  first (on 2026-09-15 18:16 UTC the 17:30 quarter's price was published and the 17:45
  quarter had `SatisfiedDemand` but no price yet), then pick `h`.
- **Sample (decided):** 15-minute `ImbalancePrice` from **2025-03-19** (single pricing
  rule; ~18 months), with the **2026-03-04** dominating-direction change as a regime flag.
  The discontinued hourly `RegulatingBalancePowerdata` (1999 →) was considered and not
  ingested: different settlement design, not poolable with the 15-minute target.

### 11.4 Later candidates (not committed to)

- Second region config (e.g. `de_lu_features.yaml`) to prove the generic pipeline — copy
  `dk1_features.yaml`, adjust zones/neighbours/generation.
- Compare `ljung_box.csv` with and without the residual-AR correction on a full run.
- `ddnn` ensemble combination: quantile averaging (qEns) is implemented; the paper's
  mixture variant (pEns) is the noted upgrade path in `_combine`.

---

### 11.5 Railway deployment (in progress, 2026-09-16)

Public **read-only** dashboard + a **scheduled daily job** (download → rebuild artifact
→ forecast) on Railway Hobby. User's decision; the battery/imbalance work stays out.

**Shape is forced by three verified constraints**, none visible in the code:
1. Railway volumes **cannot be shared between services** (one volume per service).
2. DuckDB **refuses a second process** on the DB file — tested: a second open is blocked
   *even read-only*. A second connection inside the same process is fine.
3. Streamlit runs a page script **only when a browser connects**, so a page-started
   scheduler thread never runs on a visitor-less container.

So: `run.py` starts the scheduler thread, then hands off to Streamlit via
`streamlit.web.bootstrap.run` **in the same process**. Downloads + artifact rebuild run
in-process (they need the DB); each model runs as a **subprocess**
(`scripts/operational_forecast.py`, parquet-only), keeping torch's ~800 MB out of the
web process — ~290 MB baseline, ≈$3/mo of RAM instead of ≈$8 at Railway's $10/GB/month.

**Added:** `run.py`, `scripts/daily_update.py`, `scripts/operational_forecast.py`,
`configs/operational.yaml`, `requirements.txt` (CPU-only torch — the default wheel drags
in ~4.7 GB of unusable CUDA), `.python-version` (3.14), `railway.json`,
`tests/test_operational_spine.py`.
**Changed:** every writable path is now env-overridable onto one volume (`EPF_DB_PATH`,
`EPF_RESULTS_DIR`, `EPF_FEATURES_DIR`, `EPF_OPERATIONAL_DIR`, `EPF_PARAM_STORE`);
`EPF_READONLY=1` hides the Data Manager and the in-app forecast runner.

**Forecasts database (2026-10-14, decision 5 option A).** Every live forecast lives in
`forecasts.duckdb` beside the market DB (`epf.data.forecasts`), attached to every
connection as `fc` (`epf.data.forecasts.connect`, used by the jobs and `epf.ui.connect`),
so a repair or swap of the market DB never touches forecast history and queries still
join forecasts with prices. Every table carries `region`; no zone is hardcoded.
- Imbalance: `fc.imbalance_forecasts`, `fc.imbalance_pit_map`, `fc.battery_dispatch`,
  `fc.imbalance_drift` (moved from the market DB; the job's region comes from its config).
- Day-ahead: `fc.da_forecast_runs` (one row per region/model/run: window, degraded
  inputs, metadata incl. metrics and hyperparameters, per-block metrics, Ljung-Box as
  JSON) and `fc.da_forecasts` (point, base, mean, naive, block, the 99 quantiles; the
  seed members and the realised price are not stored). The forecast subprocess cannot
  open the DB, so it still writes `<model>_<run_id>/` under `EPF_OPERATIONAL_DIR` (now
  with `region` in its metadata); `daily_update.store_runs` loads each folder in one
  transaction and deletes it. History is kept; `EPF_OPERATIONAL_KEEP_DAYS` is gone.
  The Day-ahead page takes each hour from the first run that forecast it
  (`latest_da_forecast`), i.e. as published before its auction. Taking the newest run
  dropped a CEST day's 00:00–01:00 once the next day's run was out: a run's trailing
  day starts at UTC midnight (fixed 2026-10-14).
- Boot migration (`run._migrate_forecasts`, idempotent): the four imbalance tables are
  copied with the region, counts checked, then dropped from the market DB (DuckDB lets a
  transaction write to one file only, so copy and drop are two steps); leftover run
  folders are loaded (region from `configs/operational.yaml` when their metadata lacks one).
- Backtests (`results/`) stay files: they are research comparisons, not live forecasts.
- Still DK1-specific: the battery's delivery day (`epf.battery.LOCAL_TZ`) and the app's
  display time zone (`app/shell.py: MARKET_TZ`) are Europe/Copenhagen.

**Logging (2026-10-14).** The service processes (`run.py` and the subprocesses it
starts) call `epf.logs.setup_logging`: records go to **stdout** (Railway marks every
stderr line as an error), as one JSON line `{"level", "message"}` when
`RAILWAY_ENVIRONMENT_ID` is set, so Railway shows the real level and an alert can filter
on `@level:warn` / `@level:error`. The scripts write one line per step (one per quarter,
one per fitted model, ~8 for the daily job); the `epf` library logs at WARNING only, so
download progress and `+N rows` lines are DEBUG. `EPF_LOG_LEVEL=DEBUG` brings all of it
back. The Data Manager's live view (`epf.ui.live_log`) turns `epf.data` up to DEBUG for
its own duration, so its progress stream is unchanged.

**The spine now carries unpriced hours.** `feature_view.py` was price-keyed, so an hour
with no published price produced no row at all and a day-ahead forecast had nothing to
predict on. It is now `priced UNION ALL <future hours>`, keyed off the day-ahead load
forecast of **any configured zone** — DK1's own publication was observed *trailing* its
own settled price while DK2/DE_LU were current, so keying on one series loses the day.
Historical rows are byte-identical. `end:` in `dk1_features.yaml` is now open-ended; a
pinned end silently truncated the new rows.

**Verified:** suite 89 passed; on the DB copy the view went 58,412 → 58,431 rows reaching
2026-09-17 18:00 with 19 unpriced hours (17 reached the artifact before the fill fix
below, 0 after — see the data-quality block); an end-to-end `lear_ar` run produced
predictions for every forward hour (rMAE 0.640 over the 44 settled hours);
`run.py` serves `/_stcore/health` → 200. No walk-forward change was needed —
`runner.py` already fits/predicts through an all-NaN test block (it only raises if *no*
block is scorable, hence the operational window is "trailing settled days + unpriced tail").

**Data-quality guarantee (resolved 2026-09-16 — user asked for all three strategies).**
ffill was fabricating the future: tomorrow's rows passed the no-NaN gate holding a flat
`load_forecast_mw_dk1 = 2296.0`, i.e. the load *shape* replaced by a constant.

- **(b) the fix.** `_apply_fill_strategies` bridges interior gaps but now **masks any
  fill past a column's last real observation**. Historical rows are byte-identical (their
  last observation lies far ahead of them); a stale feed drops its rows instead of
  inventing them — drop, don't impute. See [[no-trailing-ffill-invariant]] in memory.
- **(a) the guard.** `daily_update.report_freshness()` names the columns that cap the
  artifact: `min over used columns of (last real observation + offset)`, offset 0 for an
  at-hour future-known column and `min(lags)` for a lagged one. Verified to predict the
  observed tail exactly. When the artifact carries no forward hours the daily job
  **skips the model runs**, so a backtest is never published under today's `run_id`.
  (Its first version scanned only the day-ahead tables and was misleading — it listed ten
  "behind" feeds while the real constraint was a generation column.)
- **(c) the posture.** Strict ordering in `run_once`: download → rebuild → forecast, and a
  download failure aborts before any model runs.

Measured on the DB copy after the change: forward hours 17 → **0**, artifact tail
2026-09-17 14:00 → **2026-09-10 12:00 UTC**, guard fired and named the true constraint.

**Idle plants read as missing data (resolved 2026-09-16, user decision).** ENTSO-E
reports NULL for a plant that is merely **offline**, which after the fill fix truncated
the artifact: `gen_dk1_fossil_hard_coal`, dark since 2026-09-09, capped the build at
09-10. `feature_view.GEN_COLS_COALESCE_ZERO` already coalesced that case to zero for
solar / fossil_oil / nuclear / hydro_pumped / hydro_river / waste; it now also covers the
dispatchable fleet — `fossil_gas`, `fossil_hard_coal`, `fossil_brown_coal`, `biomass`,
`geothermal`, `hydro_reservoir`. Wind and `other_renewable` stay out on purpose: not
dispatchable, so a NULL there is likelier a reporting gap than a true zero and should
still drop the row. Pinned by
`test_idle_dispatchable_coalesces_to_zero_but_wind_stays_unknown`.
Measured: artifact 27,473 → **27,699 rows**, tail 2026-09-10 12:00 → **2026-09-14 14:00
UTC**, NaN-drop 44.6% → 44.1%. (`gen_dk1_other_renewable` has been NULL since
2026-02-22 but is harmless — not in `gen_columns_to_lag`.)

**The binding constraint is now `net_flow_*` (+24 h).** `physical_flows` in the DB copy
stops at 2026-09-13 16:00, so the artifact cannot reach tomorrow and the guard correctly
withholds the forecast. That is *download* staleness, not a publication limit: a real
`scripts.daily_update` run refreshes flows and the tail should follow to ~now + 24 h.
**Unverified** — confirming it needs one live download (ENTSO-E token, a few minutes).
The forecast path itself is already proven end-to-end: a `lear_ar` run produced
predictions for all 17 forward hours (rMAE 0.640 over the 44 settled hours) before the
fill fix removed the fabricated inputs those rows had been standing on.

**Deployed state (2026-09-21):** service `EPF_platform`, deploying from branch `prod`.
The volume is mounted at **`/app/data`** (not `/data` — an upload to `/data` lands on
container disk and is wiped on the next deploy; `echo $RAILWAY_VOLUME_MOUNT_PATH` inside
`railway ssh` is the definitive check). Paths: `EPF_DB_PATH=/app/data/energy.duckdb`,
`EPF_{FEATURES,RESULTS,OPERATIONAL}_DIR=/app/data/{features,results,operational}`,
`EPF_PARAM_STORE=/app/data/best_params.yaml`. DB uploaded with
`railway volume files upload` to a `.part` name, sha256-verified, then `mv`'d into place.
**Afternoon settled-price top-up (2026-09-26, user):** the morning job runs before the auction clears, so tomorrow's forecast had no settled price beside it until the next morning. `run.py` now also runs `daily_update.refresh_prices()` at `EPF_PRICES_UTC_HOUR` (default 13, after the ~10:42/11:42 UTC publication year-round; -1 = off): `day_ahead_prices` for every zone, today → tomorrow, nothing else — no rebuild, no models (the page reads the DB). ~3 s. Manual: `python -m scripts.daily_update --prices-only`. **Targeted retry (2026-09-26, user):** when the scheduled run leaves tomorrow short (`daily_update.missing_inputs` — any consumed column whose freshness reach stops before the end of the next market-time delivery day), `run.py` calls `retry_missing` `EPF_DAILY_RETRY_MINUTES` (default 40, 0 = off) after the *scheduled start*. It re-downloads only the feeds behind those columns (`sources_for`: column → ENTSO-E report + zones, or weather forecast / fuel; 3 days back covers every lag ≤ 72 h), rebuilds, and reruns the models only if the last unpriced hour moved later. Motivated by 2026-09-24 (four zones' load forecasts absent at 09:05 UTC, 0 forward hours). Verified on a scratch DB copy with DK2's load forecast and DK1's prices removed: 0 → 24 forward hours, one 2 s download, LEAR re-forecast. Manual: `python -m scripts.daily_update --retry`. `scripts.operational_forecast --trailing-days` now defaults to **1** (today + the unpriced tail = 2 refits; was 2 → 3), to cut server time (user, 2026-09-26). `EPF_DAILY_MODELS=lear` until ddnn has an **autumn** entry in the param store (Sep–Nov
is autumn; a missing season starts a 100-trial Optuna search on Railway).

**Degraded runs (2026-09-28, user: option 1).** Every consumed column used to be
mandatory: one missing neighbour feed deleted all 24 forward hours (2 of the 6 runs
since the A03 fix: 09-24 four zones' load forecasts, 09-28 DE_LU's — still absent at
09:36 UTC, so no retry could help). `build_feature_frame(..., forward_until=)` —
passed only by `daily_update.rebuild_artifact`, up to `next_day_end` — now **drops a
feature column with any gap in the hours to forecast** instead of those hours;
nothing is imputed, the daily refit simply runs without it. Backtest builds are
unchanged. The dropped names ride in the parquet's `attrs["forward_dropped"]` →
`degraded_without` in the run's `metadata.yaml` → a warning on the Day-ahead page.
The retry still fires on a short feed and re-forecasts when the dropped set shrinks
at the same reach (the feed arrived). Verified live on a dev-DB copy, 2026-09-28:
0 → 24 forward hours without `load_forecast_mw_de_lu`; on today's 22 settled hours
LEAR+AR degraded 57.63 vs full 59.41 €/MWh MAE (naive 113.69), forecasts 3.6 €/MWh
apart — one volatile day, not a measurement of the degradation cost.

**Remaining:** a working `ENTSOE_API_TOKEN` (the old key's account was terminated);
push the option-A feature change (§12, 2026-09-21); `EPF_DAILY_UTC_HOUR` must be a
**pre-auction** hour — the old 13:00 UTC default falls after price publication, so it
can never produce forward hours; confirm the first live forecast. The DB is **1.3 GB
against Hobby's 5 GB volume ceiling** and grows daily.

---

### 11.6 Frontend rework — market-platform interface (in progress, 2026-09-23)

The deployed dashboard reads as a research notebook, not as a market platform. The
problem is the **organising principle**, not the styling: the app is arranged by
*storage* (pick one of 19 tables from a dropdown) where every European market platform
is arranged by *market domain* (Load / Generation / Transmission / Balancing) under one
persistent zone + day context. Diagnosed against the ENTSO-E Transparency Platform,
Nord Pool market data and the commercial forecast providers (Volue / Montel / EnAppSys).

**What is wrong, concretely.**
1. `1_Data_Explorer.py` is a DBA tool — generic table introspection is the right
   engineering and the wrong front door.
2. No global context. Each page re-asks its filters in a different shape: a moving-window
   slider here, a Year/Month/Custom radio there, a `date_input` elsewhere.
3. The product is buried. Publicly the landing page is a table of row counts and the
   forecast is tab 1 of 4 on page 3 of 4.
4. Locked doors are drawn: under `EPF_READONLY` the nav still shows **Data Manager**,
   which then says "disabled", plus two inert tabs.
5. No `.streamlit/config.toml` — default theme, emoji page titles, and matplotlib and
   Vega charts side by side with different typography.
6. The hourly numbers exist only as a raw dataframe inside a collapsed expander.
7. Timezone is implicit: UTC in the DB, CET inside some charts, stated nowhere.

**Buried lede.** `imbalance_prices`, `mfrr_energy_activation`, `mfrr_capacity`,
`mfrr_capacity_extra`, `afrr_capacity` and `fcr_capacity` are **already populated
tables** (§11.3b Phase 1). The balancing domain — where the battery project lands —
exists in the data today and is reachable only through that 19-item dropdown.

**Decisions taken (user, 2026-09-23).**
- **Approach A — rework inside Streamlit.** Not a custom-CSS skin (breaks on every
  Streamlit release for 80 % of the same result) and not a FastAPI + static frontend
  (~2–3 weeks; correct only if the dashboard is itself a graded deliverable). Everything
  approach A produces that matters — the domain→table map, the `epf/ui.py` query layer,
  the context-bar semantics — is framework-free, so a later migration is a frontend swap,
  not a rewrite.
- **Landing page = the day-ahead forecast.** Today's curve, hourly table, accuracy KPIs.
  "Database status" becomes a small footer strip.
- **Display timezone = CET/CEST by default, with a UTC toggle.** Market convention;
  ENTSO-E and Nord Pool both default to CET. Storage, the artifact and the thesis figures
  stay UTC — only the display layer converts, in one place in `shell.py`.

**Target structure.** One context bar on every page — bidding zone · delivery day with
◀ ▶ arrows · timezone · "data as of" stamp — backed by `st.query_params`, so a view is a
shareable URL. Navigation by `st.navigation` / `st.Page`, grouped as ENTSO-E groups it:

```
FORECAST     Day-ahead price · Model performance
MARKET DATA  Prices · Load · Generation · Transmission · Balancing · Weather
OPERATIONS   Data Manager · Run a forecast · Hyperparameters
             (section not built at all when EPF_READONLY — not greyed out)
```

The six MARKET DATA pages are **one** generic renderer plus a `DOMAINS` dict (domain →
tables, default metric, unit); `epf/ui.py`'s `dimension_columns` / `value_columns` /
`time_bounds` are reused untouched, so no data-layer code changes.

**Why this survives the battery project.** Balancing is already a first-class domain in
the menu, so §11.3b Phase 2+ adds *Imbalance price forecast*, *Battery dispatch & SoC*
and *Revenue stack* as three `st.Page(...)` lines under it. Nothing above them is
touched. The one genuinely new control the battery work needs — **resolution (15 min)** —
belongs in the context bar, which is why the bar carries a `resolution` field from day
one with hourly as its only option.

**File plan** (`epf/` is not touched):

```
.streamlit/config.toml   NEW ~12    theme: one font, viz palette primary, no emoji
app/shell.py             NEW ~90    context_bar() · chart() · hour_table() · tz conversion
app/Home.py              REWRITE    st.navigation router; OPERATIONS built only if not READONLY
app/views/day_ahead.py   NEW        LANDING: today's curve + hourly table + KPI strip
app/views/domain.py      NEW ~80    one renderer + DOMAINS dict -> 6 market-data pages
app/views/performance.py MOVE       render_single / render_compare, unchanged inside
app/views/operations.py  MOVE       Data Manager · Run a forecast · Hyperparameters
app/pages/               DELETE     numbering replaced by st.navigation
tests/test_shell.py      NEW        query-param round-trip + OPERATIONS absent under READONLY
```

Phases: **1** theme → **2** shell → **3** router → **4** landing → **5** domains →
**6** performance → **7** battery seam. Phases 1–3 are the visible win and are reversible
in one `git checkout`; screenshot after phase 3 before committing to 4–6.

**Phase log.**

- **1–3 ✅ (2026-09-23).** `.streamlit/config.toml` (light base, `#0072B2` primary,
  Wong `chartCategoricalColors`, `toolbarMode = "minimal"`); `app/shell.py`;
  `app/Home.py` reduced to an `st.navigation` router; `app/pages/` → `app/views/`
  (`Home.py`→`overview.py`, `1_Data_Explorer`→`explorer.py`,
  `2_Data_Manager`→`operations.py`, `3_Forecasts`→`forecasts.py`), the four duplicate
  `st.set_page_config` calls and the emoji titles removed. **View contents are
  untouched** — phases 4–6 replace those. Suite 100 → **103 passed**.
  - `tests/test_shell.py` stubs `st.Page`/`st.navigation` and runs `Home.py` to assert
    the built page dict directly: `Operations` absent under `EPF_READONLY`, present
    otherwise, `Forecast` first. `AppTest` renders only the *selected* page, so it
    cannot see the navigation — and its `switch_page` silently no-ops back to the
    default page, which is why it is not used for this.
  - **Bug the tests caught, not review:** `window_utc` first did
    `(pd.Timestamp(day, tz=…) + pd.Timedelta(days=1)).normalize()`. A `Timedelta` is
    *absolute*, so on 2026-10-25 (the 25-hour day) it landed at 23:00 the same day and
    normalised backwards to that day's own midnight — an empty window, twice a year,
    silently. Both ends are now built from dates and localised separately.

- **4–6 ✅ (2026-09-23).** `views/day_ahead.py` (landing), `views/domain.py` (all six
  market pages from one renderer), and the old `3_Forecasts.py` split three ways into
  `performance.py` / `run_forecast.py` / `hyperparameters.py`. `explorer.py` and
  `forecasts.py` deleted. Suite 103 → **110 passed**.
  - **Density pass (user, 2026-09-23):** the pages read as empty at Streamlit's
    defaults. `baseFontSize = 17`, `metricValueFontSize = "2.6rem"`, tightened
    `headingFontSizes`, and every page now leads with a KPI strip and puts the chart
    and its numbers side by side instead of stacking them.
  - **One series, never all (user, 2026-09-23):** the old explorer defaulted its
    dimension multiselect to *every* value when there were ≤8 — so all seven zones were
    selected at once, an unreadable chart and seven queries to draw it. `opening_series`
    now returns exactly one, and the picker still adds/removes freely.
  - Three bugs the end-to-end render caught, all the same root cause — **offering a
    series that holds nothing**: (a) weather crashed outright (`No objects to
    concatenate`), because each Open-Meteo point requests only its own variables, so the
    default point had no `wind_speed_120m`; fixed by choosing the *metric first* and
    restricting the series list to those carrying it. (b) DK1's
    `balancing_energy_prices` has mFRR prices and **no aFRR ones at all**, so the page
    opened blank; `_populated_columns` filters those out. (c) an all-NaN column still
    survived the pivot, so it is dropped once, centrally, rather than guarded in each of
    the three consumers.
  - **`goto_day()` in `shell.py`:** a page body runs *after* `context_bar()` has
    instantiated the date widget, and Streamlit rejects a write to a widget's key then —
    the "Jump to <last covered day>" button hit exactly that. The request is now parked
    in `ctx_day_pending` and applied at the top of the next run, which is also why the
    ◀ ▶ arrows are created before the date input.

- **7 ✅ (2026-09-23) — the battery seam.** Deliberately *not* what the plan said. A
  `resolution` picker with one option is dead UI, so instead the control ships with two
  real values, **Native MTU / Hourly mean**, because the need is already here: DK1
  day-ahead went quarter-hourly on 2025-10-01, so the landing page holds a 96-row price
  series beside a 24-row load series. "Hourly mean" is the *same* reduction the feature
  view applies, so the chart matches what the model was trained on rather than a :00
  snapshot — pinned by `test_hourly_mean_matches_the_artifact_reduction`. §11.3b phase 2
  adds `"15 min"` to `shell.RESOLUTIONS` plus its branch in `Context.resample`.
  - **No commented-out router stub.** The seam is that `pages` is data: the three
    battery views are one `pages["Balancing"] = [...]` assignment, spelled out in
    `app/Home.py`'s docstring. Dead scaffolding is not a seam.
  - **Bug fixed in passing:** the context bar's default day came from the *server's*
    local timezone. On a Railway container (UTC) every visitor between 23:00 and 24:00
    UTC would have opened on yesterday's delivery day. It is now
    `pd.Timestamp.now(tz=MARKET_TZ).date()`.
  - Suite 110 → **113 passed**; every page re-rendered under both resolutions.

**Still to verify by eye:** no screenshot was taken (no browser tooling in the session
that did the work). Phases 1–7 are confirmed by the suite, by a headless render of every
page against `data/database_dev/energy.duckdb` (all six market pages open on exactly one
populated series; the landing page shows DK1 baseload 187.76 / peak 166.20 / off-peak
209.32 €/MWh for 2026-09-23), and by a clean boot with no config warnings.

**Not a UI defect:** Generation, Transmission and Balancing open on the "nothing for this
selection" notice against the dev DB copy, whose ENTSO-E tables stop at 2026-09-22 (§11.2
download staleness). The notice names the table's real coverage and offers a one-click
jump to it.

**Charts: Altair, not Plotly.** Altair ships with Streamlit and is its native renderer;
the Railway image already carries torch and does not need another ~60 MB. Matplotlib
stays for the **thesis figures only** (DM heatmap, residual histogram, calibration
scatter) — they are styled for the thesis and must not drift from it.

**Deliberately not done**, so they read as choices and not oversights:
- No 15-minute resolution *option* — the control exists, hourly is its only value until
  §11.3b Phase 2 needs the second one.
- No Plotly, no custom CSS, no component library.

---

## 12. History — decisions that still bind

Condensed; superseded detail lives in git history.

**2026-09-30 — imbalance publication delays (T2) and lead time.** Energinet,
two polls (2026-09-29 14–18 UTC, 16 quarters; 2026-09-30 10:53–22:15 UTC, ~45
quarters; 5-min poll, minutes after quarter close, upper bounds): imbalance price
and mFRR marginal/SA prices median 24.6, max 28.4; satisfied demand, dominating
direction, aFRR volumes median 9.7, max 24.2 (one late quarter; otherwise ≤ 13);
mFRR total activation published ~20 min *before* the quarter opens. The DB keeps
the last value, first sighting is what the delay measures — revisions are
unmeasured. LightGBM L1 backtest (2025-12-01 → 2026-09-27) with these delays: rMAE vs
the DA spot 1.075 at h = 60, 1.025 at h = 30, **0.962 at h = 15** (DM p 0.0015);
the legacy 60-min-delay setup was 1.092. Details: `docs/imbalance-battery-project.md`.

**2026-09-26 — all families, same 2026 periods (first tuned headline run).** Same
artifact and periods as the 2026-09-24 LEAR test (`data/features_dev/features_dk1_hourly.parquet`;
B = 2025-10-01 → 2026-06-22, hold-out 2026-06-23 → 2026-09-25), one walk-forward
2025-10-01 → 2026-09-25 21:00 per family scored on each period over identical hours, LEAR in
its production setup (`train_window_hours: 35040`, arcsinh) and every other family on
that window with its current YAML. Seasonal Optuna searches for every tuned family (the
stale `ddnn` entries deleted first, user's call), saved to `configs/best_params.yaml`.
Run in parallel: LEAR/LightGBM/XGBoost on CPU (2/8/8 threads), the three nets on GPU,
each process on its own param-store copy, merged afterwards; ~6 h wall-clock. Outputs in
`results/<model>_h2026/`. LEAR's hold-out MAE reproduced 25.01 exactly.
DM two-sided on daily MAE vs LEAR; bias = mean error on the top-10 % price hours.

| B (6,360 h) | MAE | RMSE | rMAE | top-10 % bias | DM p |
|---|---|---|---|---|---|
| ddnn | **13.53** | 22.02 | **0.371** | −25.1 | < 0.001 |
| dnn_multi | 14.29 | **21.89** | 0.392 | −24.3 | 0.001 |
| dnn | 15.43 | 22.06 | 0.423 | −15.4 | 0.27 |
| lear | 15.84 | 23.99 | 0.434 | −19.5 | — |
| xgboost | 15.93 | 22.34 | 0.437 | −17.6 | 0.85 |
| lightgbm | 16.44 | 23.09 | 0.451 | −17.5 | 0.21 |

| Hold-out (2,278 h) | MAE | RMSE | rMAE | top-10 % bias | DM p |
|---|---|---|---|---|---|
| ddnn | **24.00** | 40.61 | **0.528** | **−27.6** | 0.42 |
| lear | 25.01 | **39.08** | 0.550 | −46.5 | — |
| dnn_multi | 25.35 | 39.51 | 0.558 | −47.9 | 0.76 |
| dnn | 26.31 | 40.74 | 0.579 | −49.2 | 0.10 |
| lightgbm | 29.37 | 42.80 | 0.646 | −57.9 | < 0.001 |
| xgboost | 30.99 | 44.73 | 0.682 | −64.1 | < 0.001 |

`ddnn` (retuned) is best on MAE in both periods — significant on B, not on the
hold-out — and cuts the hold-out spike under-forecast LEAR could not (−46.5 → −27.6).
Whole-run probabilistic: CRPS 12.10, coverage 50 % 0.525 / 90 % 0.903 (old-params run
2026-09-15: 0.433 / 0.855). `dnn_multi` beats LEAR on B, ties on the hold-out; the GBDTs
tie on B and lose clearly on the summer hold-out. The Railway volume's param store does
**not** have these entries yet (still no `ddnn` autumn there).

**2026-09-24 — LEAR training window and target scaling (measured, nothing changed).**
Artifact `data/features_dev/features_dk1_hourly.parquet`; periods A = 2024-07-01 →
2025-01-08, B = 2025-10-01 → 2026-06-22, hold-out 2026-06-23 → 2026-09-25 used once.
Window grid (expanding excluded by the user), MAE A / B: 8 weeks 22.76 / 17.67,
12 weeks 22.50 / 17.46, 1 year 21.81 / 16.12, **2 years 20.15 / 15.25** (every shorter
window worse, DM p < 0.001); forecast averages across windows within 1 % of 2 years,
never significant. Hold-out, 2 years vs production (`train_window_hours: 35040`):
25.83 vs **25.01**, DM p = 0.024 for production. **More history is better; the
regime-drift concern is not supported. Production window kept.** Scaling (2-year
window): linear target halves the spike bias (A top-10 % −42.7 → −19.6) but raises MAE
20.15 → 24.62; linear target and features 34.80 (A) / 30.22 (B). **arcsinh stays**;
the experimental switch was reverted. The spike under-forecast (−46 €/MWh on the
hold-out's top 10 %) is structural to LEAR in every configuration tried.

**2026-09-24 — ENTSO-E price sequences + neighbour prices (user's calls).** A44
can return several TimeSeries per zone (`classificationSequence` position). DE_LU
publishes the day-ahead price as sequence 1 (PT60M until 2025-10, then PT15M) and a
second 15-minute auction as sequence 2; DK2 has had an identical duplicate since
2026-01. The parser merged them under one column (last parsed wins), so DE_LU's
`day_ahead_prices` held the hourly price at `:00` and the other auction at
`:15/:30/:45`. User's rule: **store the source unmodified, select afterwards.**
Sequence 1 stays in `day_ahead_prices`; any other sequence goes, as published, to
`day_ahead_prices_other_sequences` (created by `SCHEMA_SQL`, so no migration). Readers
are unchanged. Existing DBs need `scripts/repair_prices.py` (DE_LU, DK2) — it deletes
only rows the fresh download doesn't contain, on days it covers, one transaction per
zone. Done on the dev copy (DE_LU: 1 row/hour pre-switch, 4 after, values = the XML);
**not** on `data/database/` or the Railway volume.
Neighbour prices (`view.price_zones`: DK2, DE_LU, NO2, NL, SE3) enter lagged-only at
`price_lags_h` (same auction as DK1, so at-hour would leak). Measured, LEAR, standard
window, identical rows (baseline = same artifact with the 20 columns excluded): MAE
20.30 → 20.26 (−0.2 %), DM on daily MAE p = 0.83; spike hours (top-10 % prices) 44.33 →
46.24 (+4.3 %). No measurable gain — DK1's own lags already carry the coupled signal,
so **left out of `dk1_features.yaml`** (user's call); the view/pool support stays.
Weather: Open-Meteo's `minutely_15` is interpolated from hourly (≥97 % explained by
neighbouring hourly values), ERA5 has none — weather stays hourly. Hourly
`shortwave_radiation` (forecast and ERA5) is the mean over the **preceding** hour
(hourly(T) = mean of quarters T−45…T), while the view treats a stamp as the start of
its hour: solar features sat one hour early relative to the price hour. **Fixed**
(user's call): `feature_view.WX_PERIOD_END_COLS` (`ssrd_wm2`, `precipitation_mm`) are
re-stamped one hour earlier before the hourly grouping; instantaneous variables stay.
The daily download reaches tomorrow 23:00 UTC, which only costs the next delivery
day's first hour, so the forward day stays complete. Measured, LEAR, same window and
rows: MAE 20.30 → 20.26, morning 06–09 −0.7 %, evening 17–20 −0.6 %, Jul–Aug −0.9 %;
DM p = 0.39 — small, consistent, not significant on a mostly autumn/winter window. Kept
as a correctness fix.

**2026-09-24 — 15-minute forecasts, option A (user's call).** The models keep
forecasting the hourly mean; `epf/evaluation/mtu.py::hourly_to_quarters` splits each
hour along the ramp (`mean + 2.0 · centred slope · (−1.5,−0.5,0.5,1.5)/4`, hourly mean
preserved exactly), applied on the Day-ahead page when the settled price is
quarter-hourly — which also makes its accuracy line compare all 96 MTUs instead of the
24 `:00` quarters. Measured (DK1 2025-10 → 2026-09): 0.3 % of hours have four equal
quarters; a flat split costs 7.05 €/MWh vs the true hourly mean, the slope split 3.74;
on the LEAR backtest's forecast curve quarter MAE 21.21 → 20.10 out of sample
(coefficient flat over 1.8–2.1). Option B (learned intra-hour shape) waits on the
granularity survey: DK1/DK2 load forecasts and all weather/fuel are hourly; most
ENTSO-E series went 15-min 2025-03/04 (NO2, DK generation/RES/flows) or 2025-10/12.
Rejected: a native 96-output model (≈80 % of history has no intra-hour information).

**2026-09-22 — ENTSO-E A03 parser bug (data correctness).** ENTSO-E serves every
report with curveType A03: a point that repeats the previous value is omitted and each
value holds until the next listed position. `parse_xml_bytes` assigned timestamps by
list order, so after any omission every later value in the Period landed early and the
Period's tail vanished (DK1 2022-06-07: prices from 11:00 UTC one hour early, 21:00
missing). Fixed: timestamps from `<position>`, A03 held to the Period end — which
ENTSO-E clips to what is published, so nothing is extended past real data. Measured on
the dev copy before repair: DK1 prices 10,096 wrong + 9,561 missing rows; 8.7% of
artifact-era target hours wrong/missing (13 €/MWh off), 4.2% in the thesis test window.
**Thesis results were computed on the corrupted data.** The fill-missing upsert cannot
repair it, so `add_entsoe_reports(..., overwrite=True)` (Data Manager: "Overwrite
existing values (repair)") was added and the dev copy re-ingested 2019-12-31 → now
(~3 h, 0 failed chunks; verified 0 wrong / 0 missing DK1 prices). Artifact 27,947 →
**43,057 rows**, NaN drop 43.8% → **14.0%**; the live run reaches the full delivery day
(24 forward hours, was 2–3). The original `data/database/` is **not** repaired yet; the Railway volume was found
already repaired (verified 2026-10-13, 0 wrong / 0 missing vs the dev copy). Several 2026-09-16/21 observations were symptoms of this bug, not
publication facts — flows "~36–48h late" (they are near real time), the offshore RES
forecast "stopping at 19:30 UTC", idle plants "reading as NULL" — so the decisions
built on them (`flow_lags_h: [72]`, option A, the coalesce-to-zero list) deserve a
re-measure.

**2026-09-21 — operational admissibility.** The first live runs produced **0 forward
hours at every hour of the day**: several inputs existed only in backtests, where
history is complete. The test that decided each fix: *is the value published before
the job runs, pre-auction, on day d, for tomorrow's hour?* Changes (user's calls):
realized series lagged ≥ 48h — `load_lags_h`/`gen_lags_h` `[48, 168]` (t−24h for
tomorrow lands on today, still publishing), `flow_lags_h` `[72]` (ENTSO-E physical
flows run ~36–48h late); `fuel_*` given a bounded trailing carry (`trailing_hours: 96`)
— a settlement price is step-constant, the only exemption from the no-trailing-fill
rule. **Option A: TSO wind/solar forecasts removed from the at-hour features.** TSOs
may publish d+1 until 18:00 CET on d−1, after the gate; measured 09:30 UTC, ENTSO-E held
no DK1 wind/solar forecast for tomorrow at all. They stay lagged in their own
`res_columns_to_lag` pool at `[48, 168]`, and `rf_*` sits in `actuals_lagged_only`, so
the leakage guard fails the build if they return at-hour. **Measured cost** (LEAR,
standard window 2024-07-01 → 2025-01-08, identical rows): MAE 19.31 → **20.75 €/MWh**
(+7.4%), rMAE 0.444 → 0.475, worse in every month, DM on daily losses p = 2.5e-10. The
old figure was never achievable live. Rejected: option C (keep the features, run the
site as a dashboard only) and carrying the last published RES forecast forward (wind is
not step-constant — that would fabricate inputs). Also fixed: the ERA5 archive endpoint
400s on an `end_date` past today, which aborted the whole daily refresh.

**2026-09-16 — deployment decisions.** Railway Hobby, read-only public app + scheduled
daily job (option A). The **thesis is delivered and the thesis artifact is no longer
preserved** (user's call), which is what allowed dropping `wx_act_*` from the features
outright instead of maintaining a separate operational config. Daily models: **LEAR +
residual-AR** (cheap, no torch) and **ddnn** (the AR layer stays refused for it, §7).
Spine union over configured zones, open-ended artifact end, and daily forecasts written
to `operational/` with the forecast date as `run_id` (idempotent per day, pruned after
`EPF_OPERATIONAL_KEEP_DAYS`) rather than into `results/`, which would bury the
evaluation runs under a folder a day. *(Superseded 2026-10-14: the runs are stored in
the forecasts database and kept, no pruning — see §11.5 "Forecasts database".)*

**2026-09-15 — 15-minute MTU target decision + imbalance-project ingest.** DK1 day-ahead
moved PT60M → PT15M on 2025-10-01 (confirmed in the DB: ~2,200 non-`:00` DK1 price rows a
month from then on); the view had kept only the `:00` quarter. User's decision, option
(a) of the plan: **the thesis target stays hourly, redefined as the mean of the quarters,
and every quarter-hourly feature is averaged the same way** — keeps the thesis comparable
to the hourly EPF literature, and target and inputs mean the same thing. Rejected: native
15-minute (24 → 96 outputs, every run invalidated) and a split sample. Also decided: the
imbalance sample starts 2025-03-19 (above); Phase 1 ingests all four dataset groups
(imbalance, mFRR activation, reserve capacity, ENTSO-E A84); ingest stays region-keyed and
config-driven because further regions will be analysed later.

**2026-08-05 — distributional DNN (`ddnn`).** Marcjasz, Narajewski, Weron & Ziel (2023),
*Distributional neural networks for electricity price forecasting*, Energy Economics 126,
106843. Built on `dnn_multi` per the user's decision, following the paper's implementation.
Load-bearing choices: the target scaler is **linear (`StandardScaler`), not the shared
arcsinh `InvariantScaler`** — a distribution head must invert exactly, and under a linear
map both quantiles and the mean transform through with Normal/JSU staying in their own
family (under arcsinh the mean is not recoverable, and JSU, itself a sinh-transformed
normal, would be composed with its own inverse). Distribution math is hand-rolled and
verified against `scipy.stats` to 1e-9. Deliberate deviations from the paper, all
commented in `configs/ddnn.yaml`: 100 Optuna trials per season (paper: 2048 per
recalibration batch — infeasible here); feature selection uses this platform's MI top-k
filter rather than the paper's 14 binary feature-group switches; ensembling is qEns.
Also: fuel parity was audited across all families and fixed — `fuel_*` is now protected in
every filtered family and present in every curated input list.

**2026-07-24 — Berhu loss.** See §7. Replaced L1/MAE training in every family that used
it, because MAE optimizes the conditional median and left spike magnitudes undershot.

**2026-07-22 — `dnn_multi` revived and improved.** Restored with a **Lago-canonical narrow
input** (the user's choice over the old "widen every column" design). Partial-day
interpolation: a UTC day with ≥ `min_hours_per_day` (default 20) of its 24 hours is kept,
reindexed to the full grid and its 1–2 gaps time-interpolated — the DK1 artifact loses ~1
evening hour on 36.5% of days, so the old drop-the-whole-day rule was discarding ~10k rows
(retention 63.5% → 99.2%). Interpolated hours are discarded when scattering back to the
real index, so a fabricated hour is never scored.

**2026-07-10 — 2020 history extension + elastic-net LEAR.** `wx_fc_fallback_actuals` added
so the artifact can predate the Open-Meteo forecast archive (supersedes the earlier
no-fallback decision). LEAR's volume guard scoped to the pure-LASSO path only —
ElasticNetCV regularizes p > n by design. Fuel & carbon pipeline added.

**2026-07-07 — per-coordinate weather + production cadence.** Weather reworked to one
column per (zone, point, variable) from both tables side by side, replacing zone averaging
and the forecast→actuals COALESCE merge. Recalibration moved to **daily**. Seasonal
best-params store introduced, replacing a fixed `retune_at_blocks` schedule.

**2026-07-06/07 — production restructure.** Dead CSV/XML-era modules deleted (~2,500
lines); single installable `epf` package with no `sys.path` hacks; dependencies pruned into
`pyproject.toml` extras; `.gitignore` fixed; offline pytest suite added. Hand-rolled HTTP
retry/backoff replaced by `urllib3.Retry` via a mounted `requests.Session`.
