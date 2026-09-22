# Project Context — master_thesis

_Last updated: 2026-09-22_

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
No `sys.path` hacks — app pages and scripts import `epf.*` directly.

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
app/                 Home.py + pages/ (Data Explorer, Data Manager, Forecasts)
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

- **`epf/ui.py`** — shared helpers: a short-lived DuckDB `connect()` (one read-write
  configuration app-wide; DuckDB refuses mixed configs in one process), `run_query`, table
  introspection, `series_label`, and log streaming (`capture_output`, `live_log`).
- **`Home.py`** — landing page + live row-count summary.
- **`1_Data_Explorer.py`** — browse any data table; introspects columns, dimension filters
  and a chart, over a **moving time window capped at one year** so it never loads a whole
  table.
- **`2_Data_Manager.py`** — create/empty/delete the DB; download ENTSO-E, weather and fuel
  into it. Each section has a Year/Month/Custom period selector (Custom = start + exclusive
  end) and streams progress live. Shows a **coverage table** (per table and per
  zone/border/series, flagging series missing ≥1 whole day inside their range) and a **map
  of all weather sampling points**, colour-coded by variable group.
- **`3_Forecasts.py`** — three tabs:
  - *Analyse a run*: single-run deep dive (overview/calibration, errors over time, error
    profile, residuals & bias, price context, metadata) or, once other runs are added
    under "Compare with", cross-model mode (metrics table, DM heatmaps, error profiles,
    per-block timeline). Reads only `results/*/` — never opens the DB.
  - *Run a forecast*: region config + model family + optional residual-AR + test window,
    run in-process with live logs.
  - *Hyperparameters*: view/delete best-params store entries.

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
- **Phase 1 ✅ code (2026-09-15)** — `energinet.py` + A84 `balancing_energy_prices`, Data
  Manager section, offline tests. Smoke-tested live on one day into the DB copy. The full
  history download (2025-03-04 → now) is a user Data Manager action on the copy.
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
`EPF_DAILY_MODELS=lear` until ddnn has an **autumn** entry in the param store (Sep–Nov
is autumn; a missing season starts a 100-trial Optuna search on Railway).

**Remaining:** a working `ENTSOE_API_TOKEN` (the old key's account was terminated);
push the option-A feature change (§12, 2026-09-21); `EPF_DAILY_UTC_HOUR` must be a
**pre-auction** hour — the old 13:00 UTC default falls after price publication, so it
can never produce forward hours; confirm the first live forecast. The DB is **1.3 GB
against Hobby's 5 GB volume ceiling** and grows daily.

---

## 12. History — decisions that still bind

Condensed; superseded detail lives in git history.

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
(24 forward hours, was 2–3). The original `data/database/` and the Railway volume are
**not** repaired yet. Several 2026-09-16/21 observations were symptoms of this bug, not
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
evaluation runs under a folder a day.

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
