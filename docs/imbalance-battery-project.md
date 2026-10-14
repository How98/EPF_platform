# Imbalance-Market Battery Project — plan against the current codebase

_Written 2026-09-10. Companion to `docs/project_context.md` (durable reference).
(`docs/portfolio-projects.md`, cited below, no longer exists — its "live service" is now
the Railway deployment, `project_context.md` §11.5.) Every claim about the current code
points at a real file; every claim about data availability was probed live._

---

## ▶ RESUME HERE — handoff 2026-10-14 (rollout done, live on Railway)

> **First action next session (his standing instruction):** read `docs/`, give Guillermo a
> written status preview, then present the open items below — run nothing before he
> approves. Git is manual.

**Where T7 stands:** steps 1–11 done. `Battery_implementation` merged into `prod`
(`865b85d`); Railway deployed 2026-10-13 18:45 UTC with the swapped volume and
`EPF_ENABLE_IMBALANCE=1`. First live quarter 19:15 UTC served E2, battery dispatched.
The 2026-10-14 fixes below (token masking, price retry, WARNING on fallback) are
committed on `battery-front-implementation` (`0424398`) but **not yet in `prod`** →
merge into `prod` and push (avoid deploying 12:55–13:10 and 00:30–00:40 UTC).

**Next session — Guillermo's priorities (2026-10-14), in this order unless he says otherwise:**
1. **App pages for the imbalance forecasts and the battery** (T8). New Streamlit
   views on the live tables: served forecast vs realised imbalance price (with the
   source E2/E1/spot and fallback status, quantile band), and the battery's dispatch
   (net MW, SoC, budget, status per quarter, daily P&L). Propose layout and contents
   for approval before building; read-only, same patterns as the existing pages.
2. **Log cleanup.** Too much text, too little information. Today a quarter writes ~15
   lines (per-dataset download chatter, `+N rows`, repeated LightGBM "Overriding the
   parameters from Reference Dataset" warnings at every fit) for one line that matters.
   Goal: one line per quarter and per job step, details only at DEBUG or on error;
   the daily job's ENTSO-E/weather `print` noise likewise. Inventory first, then propose.
3. **Comment cleanup.** Too many comments in the wrong places — e.g. decisions and
   their dates/rationale inside config files and code. Rule: the decision and its why
   live in `docs/`; code keeps only what a reader cannot infer from the code itself
   (a non-obvious constraint), configs keep at most a short unit/meaning. Sweep
   `configs/`, `scripts/`, `epf/`, `run.py`; move anything worth keeping to the docs.

**Decisions 2026-10-14 (Guillermo):**
- **Autumn DST:** accepted — E1 serves the 7 quarters with no `PowerSystemRightNow` row
  (2026-10-25 00:30–02:00 UTC). No bridge.
- **Decision 5:** option A (`forecasts.duckdb` on the volume, ATTACHed) approved — on its
  own branch, after the frontend work is merged. Not mixed with T8.

**T8 done (on `battery-front-implementation`, uncommitted):** nav section *Balancing &
battery* with `app/views/imbalance.py` (served / E2 / E1 forecast vs realised with the
P5–P95 and P25–P75 bands and DA spot; KPIs MAE, MAE of spot, band coverage, quarters
per source; source strip coloured E2/E1/spot with the fallback reason on hover; the
latest drift row) and `app/views/battery.py` (revenue = 0.25 h × net MW × realised
imbalance price on settled quarters; energy in/out, budget left, idle and missing
quarters; net MW and SoC/budget charts; quarter table; daily revenue over 30 days).
Read-only, DK1 only. Test: `tests/test_live_pages.py` (suite 158). Smoke-rendered on
the dev DB and both DST simulation DBs. Not yet viewed in a browser by Guillermo.

**Log cleanup done (priority 2, uncommitted, same branch).** Inventory: ~2,000 lines a
day, ~110 useful; every `logging` line on stderr, so Railway filed INFO as `error`.
Decisions (Guillermo): JSON lines on stdout; one summary line per step is enough.
Now: one line per quarter (WARNING on fallback/idle as before), one per fitted model
with its duration, ~8 for the daily job (`ENTSO-E: +N rows in X min`, `Weather
forecast/actuals: +N rows`, `Fuel & carbon: +N rows`, `Artifact …`, one per model,
`Daily update complete`). Download failures stay WARNING, one per failed chunk.
`epf.logs.setup_logging` (stdout, JSON on Railway, `epf` at WARNING,
`EPF_LOG_LEVEL=DEBUG` for detail); the data layer's `print`s are `logging` calls;
`add_*` return their row counts; the LightGBM "Overriding the parameters from
Reference Dataset" warning fixed at the source (`two_stage._split`: the validation
Dataset gets the training Dataset's params); the operational subprocess silences the
harness's expected "test target entirely NaN" warning. Also fixed: the settled-prices
line named tomorrow by its UTC start date (a day early). Test: `tests/test_logs.py`.

**Comment cleanup, group 1 of 3 (configs) done (uncommitted).** Every config's comments
cut to a unit/meaning; the reasons moved to the new `docs/config-decisions.md` (one
section per config, a row per key). Parsed values verified identical for all 31 configs.
Group 2 (code) done: decision tags, step/phase numbers (T7, D1, "step 6", "3b") and
history narration removed from 21 files (`epf/`, `scripts/`, `app/`, `run.py`); dates
that describe the data (feed start dates, the 2025-10-01 MTU switch, the A03 fix that
marks which DBs need repair) kept. Verified: the code's AST, docstrings aside, is
identical to HEAD. Group 3 (tests) done: incident dates, roadmap and section
references, and "the old …" phrasings out of 7 test files; fixture provenance dates kept.
**Comment cleanup complete** (priority 3).

**Railway logs read 2026-10-14 ~10:45 UTC:**
- Drift rows exist: 10-13 `warn: down -24.5 pp; at +14.9 pp` (0 served), 10-14
  `warn: down -26.1 pp; at +12.2 pp; up +13.9 pp` (11 served). The regime mix of the
  last 7 days is far from the training sample — fits the drift study; revisit with
  October's data.
- The ENTSO-E token was still printed at 09:06 and 09:31 UTC (urllib3 retry warnings):
  `prod` runs without `0424398`. Rotate the token **after** that deploy.
- Railway tags every stderr line `severity: error`, INFO quarter lines included — fixed
  by the log cleanup below.
- Midnight-reset check: still pending (first normal night is 2026-10-14 22:00 UTC).

**Open:**
- Merge `battery-front-implementation` into `prod` and push (fixes + T8).
- Checks: battery reset at local midnight 2026-10-14 22:00 UTC (SoC 1.0 MWh, budget 2.0);
  volume space (`energy.duckdb.gz` / `.part` leftovers — Guillermo, ssh `du`).
- Rotate the ENTSO-E token after the deploy.
- **Decision 5 option A implemented** (branch `forecasts-storage-implementation`, uncommitted):
  `forecasts.duckdb` beside the market DB, attached as `fc`; the four imbalance tables moved
  there with a `region` column; the day-ahead runs stored in `fc.da_forecast_runs` /
  `fc.da_forecasts` instead of `operational/` folders (no pruning). Details:
  `project_context.md` §11.5 "Forecasts database". Verified on a dev-DB copy: 56,873 /
  1 / 20 / 1 rows moved, both run folders stored and deleted, pages unchanged, a real
  quarter and a real LEAR run written to `fc`; suite 160.
- **Rollout:** merge and deploy as usual; the first boot migrates the volume. Check the
  deploy log for "Moved imbalance_forecasts to the forecasts database: N rows" (and the
  other three) and "Stored N day-ahead run folder(s)". `EPF_OPERATIONAL_KEEP_DAYS` can be
  deleted from the Railway variables.
- Not region-generic yet: the battery's delivery-day time zone and the app's display time
  zone (both Europe/Copenhagen).
- After the deploy: set an alert on `@level:warn` (quarter fallback) and `@level:error`.
- Hardening not done: volume backups; an external alert keyed on the WARNING quarter line.
- T9 (README caveats); drift reassessment with October's data; optional git history
  purge; delete the ~10 GB local scratch in `data/database_dev/` (`railway_upload/`,
  `railway_1013*.duckdb`).

## 2026-10-14 session log (first live night)

- **19:15–21:45 UTC (10-13):** 11/11 quarters served E2, battery dispatched.
  Boot fit on Railway: e2 51 s, e1 43 s (4 threads; slower than the 19 s local measure).
- **00:35 refit:** e2 31 s, e1 27 s, both trained through 10-13 21:45 UTC. ✅
- **Incident, 22:00 → 10:00 UTC (49 quarters lost):** every quarter `e2 no_row; e1
  no_row`, from 22:45 also `no spot`, battery idle. Cause: no DK1 day-ahead for the 14th
  in the DB. The 13:00 UTC top-up of the 13th wrote it into the *old* volume DB; the swap
  at 17:54 put back the 12:26 snapshot, taken before the auction published. A rollout
  artifact (a restart keeps the DB), but it exposed that a failed top-up silently costs
  the whole night. Healed by the 09:00 run (ENTSO-E part took 56 min — API read timeouts,
  a 599 on SE3→DK1, a 400 on NL generation — so recovery came at the 10:15 quarter).
  Exclude these quarters from the live evaluation.
- **Concurrency (daily job + quarters):** passed — the 09:15–10:00 quarters ran on time
  during the 65-min daily run; peak memory 3.85 GB of 8, CPU max 2.3 of 8.
- **Fixes (approved):**
  - `run.py::_prices_scheduler` — `refresh_prices` now returns whether tomorrow's DK1
    delivery day is fully priced; if not, one retry `PRICES_RETRY` (2 h) later, then an
    ERROR line.
  - `imbalance_update.run_quarter` — the quarter line is WARNING on any fallback or idle
    battery (an alert can key on the level).
  - `epf/data/entsoe.py` — the ENTSO-E token reached the Railway logs through urllib3's
    retry warnings (full URL). urllib3's pool logger set to ERROR; a connection error's
    message has the token masked. Tests: +2 (suite 156).

## 2026-10-13 session log

**Railway volume (snapshot `snap_1013.duckdb`, 12:26 UTC, sha256-verified download):**
- **No A03 repair needed:** all 10 ENTSO-E tables before 2026-09-20 equal the repaired dev
  copy — 0 wrong, 0 missing rows (DE_LU sequences split too). The volume had already been
  repaired. Decision 1a's 3-h re-ingest skipped.
- Since 09-24 the volume's `day_ahead_load_forecast` and DE_LU `total_load` differ from a
  fresh download (DK1 forecast 3/312 hours equal vs dev 252/312; not shifted — levels
  ~450 MW lower at night): the volume keeps the first published version (fill-missing
  upsert), a fresh download gets revisions. First-published is what the live model sees
  at decision time, so it was left as is.
- Package built on a work copy (`data/database_dev/railway_1013_work.duckdb`, frozen):
  Energinet 6 datasets + `power_system_rt` + A84 `balancing_energy_prices` copied from dev
  (insert-or-ignore, the volume's rows kept) and downloaded to now — quarter series
  complete 2025-03 → 10-13 (`power_system_rt` 8k source-missing minutes); log seeded
  (e2 28,308 / e1 28,505 backtest rows); artifacts E2 52,959 rows, E1 53,564; store =
  volume store + `two_stage/dk1_imbalance` (the rest was already identical to
  `configs/best_params.yaml`). DB 1.94 GB → 450 MB gzip. Smoke test on a copy: fit 16 s,
  1.33 GB peak RSS; one quarter served E2 with the PIT remap and dispatched.
- Transfer speed ~105–140 KB/s each way (download 2 h 50 min).

**Thread cap (approved):** `scripts/imbalance_live.py::model_config` caps LightGBM at
`min(config, EPF_IMBALANCE_THREADS (default 4), os.cpu_count())` — in a container
`os.cpu_count()` is the host's cores. Found when a loaded CPU stretched the fit from 15 s
to > 30 min (every quarter then fell back to spot; the fit blocks the quarter thread).
Fit (E2 + E1) on the package: 2 threads 27.8 s, 3 22.0 s, **4 18.8 s**, 6 15.9 s; RSS
1.3 GB at every count. Railway plan: 8 vCPU, ~2 in use.

**Live paths simulated** (`run._imbalance_scheduler` under a simulated clock, real
Energinet downloads, DB copies):
- Spring DST 2026-03-28 21:00 → 03-29 03:00 UTC: boot fit and 00:35 refit (~45 s each),
  model day/PIT day roll at the refit; PIT map rows for 03-29 (e2 + e1); battery reset at
  local midnight (23:00 UTC: budget 2.0, SoC 1.0; the 22:45 quarter lands SoC on the
  target); UTC targets continuous over the lost hour; a 15-min `PowerSystemRightNow` gap
  → 4 quarters served by E1, battery uninterrupted, E2 back after.
- Autumn DST 2025-10-25 21:00 → 10-26 02:00 UTC: cold PIT map → raw grid with a warning
  (as designed); battery reset at 22:00 UTC. **Energinet publishes no `PowerSystemRightNow`
  for the repeated hour** (`Minutes1UTC` jumps 23:59 → 01:00; the backfill has the same
  hole) → E2 has no row for 7 quarters (00:30–02:00 UTC), E1 serves them. Next: 2026-10-25.
  Bridging the hole for E2 is a design call, not taken.
- Not run: the daily job concurrently with the quarters (real-time run on a copy).

**Drift response (step 9; recommended: keep the served setup — Guillermo's call).** Eight walk-forward runs,
2025-12-01 → 2026-10-07, configs and results table in
`configs/experiments/drift_1013/README.md`, output `results/imbalance/drift_1013/`.
Switches added to `two_stage` (off unless set): `recency_half_life_days` (exponential
training weights; validation tail unweighted) and `tuning.period: month` (store keyed by
month). Whole-window MAE improves ~1 % (base 43.14 → w180 42.59, retune_m 42.76, both
DM p ≤ 0.001), mostly in winter; on the drift weeks (Sep–Oct 7, last 28 d) nothing beats
base significantly, and no battery difference is significant (w180 +2.2, retune_m +2.4
€/day). Revisit with October's data.

**Decision 5 (forecasts DB) — options given, none approved:** (A) `forecasts.duckdb` on
the volume, ATTACHed in-process (recommended: a market-DB repair or swap no longer touches
forecast history); (B) Railway Postgres; (C) bucket parquet; (D) status quo. The repo's
weight is tracked artifacts, not forecasts — untracked in this commit.

## 2026-10-07 session log (then the 10-06 block below)

**Decided 2026-10-07 (Guillermo):**
- **`ddnn_row` retired** — not served, not in T7 (no torch subprocess in the live job).
  Code, config and tests stay (the `min_tail` fix is never rerun); best was MAE 49.7 vs
  the served two-stage 42.2.
- **Step 5 started** — 12 h (the machine is off at midnight), 1-min, 11:16 → ~23:16 CEST:
  `python -m scripts.measure_publication_delay --hours 12 --poll-sec 60 --datasets
  MfrrEnergyActivationMarket --out data/publication_mfrr_1007.csv` (log `.log`). Report:
  `--report --revisions --out data/publication_mfrr_1007.csv`.
- **E1 fallback tuned** — two-stage, per-stage Optuna, on the E1 artifact (as of 10-05):
  store `results/imbalance/best_params_h15_e1_ts.yaml`, run `two_stage_h15_e1_tuned`.
  Then recalibrate and compare against the E1 grid run.
  **Result (11:15 → 11:42, 27 min):** 28,280 common quarters, DM on daily MAE
  (scratch script, same as `compare_two_stage_1006.py`):
  | run | MAE | rMAE | DM vs E1 grid weighted | DM vs E1 grid mixmed |
  |---|---|---|---|---|
  | LightGBM E1 | 46.25 | 0.890 | | |
  | E1 grid weighted (fixed params) | 43.45 | 0.836 | — | |
  | E1 grid mixmed | 42.69 | 0.822 | | — |
  | E1 tuned weighted | 43.68 | 0.841 | **+2.62, p 0.009 (worse)** | |
  | E1 tuned mixmed | 42.80 | 0.824 | | +1.37, p 0.17 |
  | E2 tuned weighted (served) | 42.85 | 0.825 | −4.90, p 2e-6 | |
  Probabilistic, tuned E1 (raw → PIT): CRPS 33.89 → 33.62, PIT coverage 0.559 / 0.924 →
  0.502 / 0.898 (fixed-param E1 grid: 33.68 → **33.44**, 0.499 / 0.898).
  Battery (`results/imbalance/battery_20261007_e1fb/`, 244 days, base spec; config in
  the scratchpad, scenarios as listed): spot 210.1, LGBM E1 289.7, E1 grid weighted
  292.4, E1 grid mixmed 292.1, **E1 tuned weighted 293.3**, E1 tuned mixmed 288.4, E2
  tuned weighted 309.4. Paired: E1 tuned − grid weighted **+0.9 €/day, p 0.88**; E2 tuned
  − E1 tuned +16.2, p 0.001 (the fallback costs ~16 €/day while it is active). 2 cycles:
  E1 grid weighted 432.6 vs tuned 422.6.
  **Reading:** tuning does nothing for E1 (MAE slightly worse, CRPS slightly worse, €
  equal) → fixed-param E1 grid is the natural fallback (no store to ship). Guillermo's call.
  **Decided:** E1 fallback = untuned (fixed-param) two-stage grid.

**T7 roadmap approved 2026-10-07** (steps 1 refresh · 2 lock · 3 incremental build ·
4 daily fit / per-quarter predict subprocess · 5 fallback + forecast log · 6 live PIT
remap · 7 simulated MPC dispatch · 8 `run.py` thread · 9 drift · 10 local trial run · 11 Railway;
~4–5 days). Decisions: (1) fit once a day, predict per quarter from saved models;
(2) quarter job waits ≤ 3 min for the DB lock, else uses stored data; (3) forecast log =
**DuckDB table** (written by the parent; the predict subprocess cannot open the DB);
(4) seed the log with the backtest forecasts so the PIT remap works from day 1;
(5) Railway A03 data — open, needed at step 11.

**Steps 1–3 done (2026-10-07), suite 144:**
- `epf/data/database.py: WRITE_LOCK` (RLock), taken **inside `_insert_df`** and around the
  view DDL in `build_feature_view` — per write, not per refresh: Railway logs show the
  daily refresh holds its connection 09:00 → 09:10 UTC (7.5 min of it the ENTSO-E
  download), so a function-level lock would cost the quarter job ≥ 1 quarter a day.
- `scripts/imbalance_update.py`: `refresh_balancing()` (3 feeds, DK1, trailing 75 min +
  60 min ahead, catches up to the last stored row after downtime, ≤ 7 days; download
  outside the lock, upsert under it with the 3-min timeout) and `update_artifacts()`
  (incremental rebuild of E2 + E1, 2-day tail, `FEATURES_DIR`-relative, one failing
  build does not stop the other). Test `tests/test_imbalance_update.py`.
- Live run on the dev DB (artifacts copied to the scratchpad): 32 s wall (30 s is the
  15-s API pacing × 2), +671 / +673 / +2,908 rows. Artifacts did **not** advance past
  2026-09-27 21:45: the dev DB's ENTSO-E day-ahead tables stop there (the daily job
  never ran on it) → the step-10 trial needs a daily refresh of the dev DB first.
- **Memory problem:** refresh peaks at 243 MB, but the incremental build leaves
  **~500 MB resident** (reading and rewriting the full 22 MB parquets; the build itself
  is 0.1 s / 193 rows). pyarrow `release_unused` + `malloc_trim` do not fix it. Open
  for Guillermo: move the splice + write into the step-4 subprocess (parent builds
  only the tail). → **Approved**, done in step 4.

**Step 4 done (2026-10-07), suite 145.** Decisions: fit daily at **00:35 UTC** (the 23:45
price is out by ~00:30 → same training set as the backtest block); LightGBM threads
`min(config, cpu_count)`; models pickled to `OPERATIONAL_DIR/imbalance/{e2,e1}.pkl`.
- `epf/features/imbalance.py`: `splice_artifact` / `write_artifact` (temp + rename) split
  out of `update_imbalance_artifact` (behaviour unchanged).
- `scripts/imbalance_update.py`: `update_artifacts` → `build_tails(now)` (rows from
  now − 2 d, built in the server from the DB, written to `LIVE_DIR/tail_<name>.parquet`).
- `scripts/imbalance_live.py` (subprocess): `fit` (E2 tuned store, E1 `tuning` removed;
  rows before `day` 00:00 with a target; atomic save; one failing fit leaves the old
  model), `predict --target` (splices the tails, predicts **both** models →
  `LIVE_DIR/prediction.parquet`, status `ok` / `no_row` / `error: …`), `parity --day`.
  Test `test_predict_splices_tail_and_reports_feed_gap`.
- **Parity exact:** E2 vs `two_stage_h15_e2_tuned` on 2026-06-15 and E1 vs
  `two_stage_h15_e1_grid` on 2026-01-20 — max |diff| **0** over all 109 forecast columns.
  End to end (dev-DB tail → splice → predict 2026-09-27 12:15): E2 −3.30 / mixmed −4.14 =
  the backtest.
- Cost (22 threads locally): fit both 15.8 s, peak 1.37 GB; predict child 1.8 s, peak
  1.32 GB (full artifact reads; transient, freed on exit); models e2 5.4 MB, e1 14.8 MB.

**Step 5 done (2026-10-07), suite 146.** `scripts/imbalance_update.py`:
- Table **`imbalance_forecasts`** (created on first write, PK `(timestamp_utc, model)`;
  `timestamp_utc` = the target quarter, as every table): rows `e2`, `e1` (subprocess
  output: status, model_day, trained_through, y_pred, mixmed, mean, p_*, spreads, 99
  raw quantiles `y_q010…y_q990`) and `served` (`source` = e2 / e1 / spot, `status` = ok or
  `fallback: <why>`). Fill-missing upsert → a re-run keeps the forecast as first issued.
  No realised price stored (joined from `imbalance_prices` later).
- `serve()`: E2 → E1 → DA spot (`spot_price`: the quarter's DA price, hourly hold before
  2025-10). `run_predict()`: a crashed/timed-out child or a stale prediction file
  becomes `error: subprocess` rows → spot. `run_quarter(now)`: refresh → tails →
  predict → serve → log; target = floor(now, 15 min) + 15 min.
- **Bug found and fixed:** `build_imbalance_frame(since=…)` with a `since` off the
  quarter grid (the live `now − 2 d`) shifted the grid and returned **0 rows**; `since`
  is now floored to the quarter (regression check in `test_tail_rebuild_matches_full_build`).
- Dev DB end to end, backdated (log table dropped afterwards): 2026-09-27 12:15 → served
  e2 −3.30 (= backtest), 33 s (30 s API pacing); 2025-12-01 20:15 (a real E2 feed gap) →
  `e2 no_row`, served **e1** 69.18, status `fallback: e2 no_row`.

**Step 6 done (2026-10-07), suite 147.** Decisions: one map per model; maps in a table;
seed the log from the backtests; statistical (not exact) check.
- `scripts/recalibrate_quantiles.py: pit_tau()` — τ′ of one window (shared helper).
- `scripts/imbalance_update.py`: table **`imbalance_pit_map`** (day, model, n_days, n_rows,
  99 `tau_y_q…`); `pit_map()` returns the stored map or computes it from the model's
  `ok`/`backtest` log rows in [day − 60 d, day) joined to `imbalance_prices` (< 14 UTC
  days → raw grid, warning); `remap_served()` applies it to the served row only
  (`pit_day` column in the log; `y_pred` untouched; spot has no grid); a day's map is
  used from **00:35 UTC** (same rollover as the fit). `--seed-backtest` loads
  `two_stage_h15_e2_tuned` (28,308 rows) and `two_stage_h15_e1_grid` (28,505) as status
  `backtest`. Test `test_live_pit_map_calibrates_from_past_days_only`.
- **Check through the DB path** (dev DB seeded, a map per backtest day, tables dropped
  afterwards): E2 CRPS 33.29 → **32.92**, PIT coverage 0.497 / 0.895; E1 33.68 → **33.44**,
  0.500 / 0.897 — the 10-06 offline remap gave 32.92 / 0.498 / 0.895 and 33.44 / 0.499 / 0.898.
  Bug caught: DuckDB's `.df()` returns TIMESTAMPTZ in local time → window days were
  counted on CET boundaries (max 61); now UTC.

**Step 7 done (2026-10-07), suite 148.** `scripts/imbalance_update.py`: table
**`battery_dispatch`** (one row per quarter: source, status, forecast, charge/discharge/net
MW, SoC and cycle budget before/after); `dispatch()` = `mpc_day` one quarter at a time
(plan on [served y_pred, DA spot of the rest of the UTC day] from the day's last committed
state, soc0 + full budget at 00:00 UTC; a decided quarter is never recomputed; no row =
idle; no forecast / missing spot / infeasible MILP → idle with a status); `day_spot()`
(hourly price held within its hour); battery from `configs/battery.yaml`; revenue not
stored. `run_quarter` now ends with the dispatch. Test
`test_dispatch_state_carries_resets_and_survives_gaps`.
- **Parity exact** vs `mpc_day` (two-stage E2 tuned forecasts, DB spot = the backtest's
  spot): 2026-06-15, 2026-01-20, 2026-03-10 — max |net diff| 0; € 345.32 / 321.74 equal.
- **⚠ Finding — the spot of the UTC day's last hours is not published in the morning.**
  The DA auction is per *local* day: local day D ends 21:45 UTC (CEST) / 22:45 UTC (CET);
  the UTC day's last 8 / 4 quarters belong to local D+1, published ~10:45–11:45 UTC on D.
  Live, every quarter decided 00:00 → ~11:00 UTC lacks those planning prices (`dispatch`
  goes idle: "spot missing"). The backtest (`mpc_day`, all T6/E-step battery € numbers)
  planned with them → a small look-ahead (planning prices only; settlement is on
  realised imbalance prices). Fix and backtest restatement: Guillermo's call.
- **Decided (Guillermo): option B** — no proxy prices (option A would have planned on
  yesterday's spot for unpublished quarters: an invented input). **The battery day is
  the local delivery day** (Europe/Copenhagen; 92 / 96 / 100 quarters): soc0 + full
  budget at local midnight, terminal SoC at the next; its whole spot is published the
  day before. `epf/battery.py: delivery_day()`; `backtest` groups by local date;
  `dispatch`/`day_spot` use it. Tests `test_delivery_day_is_local_and_dst_aware` + the
  dispatch test on local days. Suite 149.
- **Backtest restated** (`results/imbalance/battery/`, 245 complete local days; the
  UTC-day results kept in `battery_20261006_utcday/`; run 25 min). €/day UTC → local:
  | scenario | UTC day | local day | vs spot | days better | p |
  |---|---|---|---|---|---|
  | spot only | 210.1 | 208.3 | — | — | — |
  | ddnn mean (s30) | 246.5 | 235.6 | +27.3 | 0.56 | 0.03 |
  | LightGBM E1 | 289.7 | 274.2 | +65.9 | 0.72 | 1e-6 |
  | LightGBM E2 | 296.4 | 285.6 | +77.3 | 0.72 | 8e-9 |
  | ts E1 grid weighted (fallback) | 292.4 | 278.4 | +70.0 | 0.80 | 1e-8 |
  | ts E2 grid weighted | 309.3 | 294.5 | +86.2 | 0.74 | 2e-11 |
  | **ts E2 tuned weighted (served)** | 309.4 | **297.2** | **+88.9** | 0.78 | 3e-12 |
  | ts E2 tuned mixmed | 308.0 | 290.9 | +82.5 | 0.75 | 3e-12 |
  | perfect foresight | 617.6 | 608.5 | | | |
  Paired: served − LightGBM E1 **+23.0 €/day, p 0.001** (was +19.7); LightGBM E2 − E1
  +11.4, p 0.011 (was +6.6, n.s.); E1 fallback tuned − untuned +4.1, p 0.48
  (`battery_20261007_e1fb_localday/`; the untuned choice stands); served − E1 fallback
  +18.8, p 0.002. **Reading:** forecast scenarios lose 9–19 €/day, spot only 1.8; the
  change mixes the look-ahead removal with the moved day boundary (foresight, which has
  no look-ahead, lost 9.1), so the look-ahead share cannot be isolated without an
  invented proxy. Ranking and every decision unchanged.

**Step 8 done (2026-10-07), suite 150.** `run.py`: third thread `_imbalance_scheduler`,
**opt-in `EPF_ENABLE_IMBALANCE=1`** (off by default — Railway has no balancing history
yet; also off under `EPF_DISABLE_SCHEDULER`). Wakes at every quarter boundary + 5 s →
`run_quarter()`; an overrunning run makes it skip to the next boundary (logged; the
skipped quarter has no forecast and the battery idles); never dies on an error. Daily
fit `_fit_if_due`: subprocess `imbalance_live fit` at **00:35 UTC** (after the 00:30
quarter), at boot when the models are missing/stale, and after every quarter while a
fit keeps failing (yesterday's models serve). Model age is read from the files' mtime,
not by unpickling (LightGBM stays out of the web process). Test `test_scheduler_clock`.
Drift monitoring stays step 9. Not yet run as a live thread (step 10 — the dev DB's
ENTSO-E day-ahead data stops 2026-09-27, so it needs a daily refresh first).

**Step 9 done (2026-10-07), suite 152.** Decided (Guillermo): reference = the served
model's **training sample**, warn beyond **10 pp**; plus performance drift (7-day MAE vs
backtest, warn > 1.25×). `scripts/imbalance_live.py fit` writes `LIVE_DIR/<model>.json`
(training-sample regime shares; the server never reads the artifact or unpickles).
`scripts/imbalance_update.py: check_drift()` → table **`imbalance_drift`** (one row per
day, from the 00:35 rollover, over the 7 days before): realised regime shares from
`imbalance_prices` (price − Energinet spot, tol 0.01) vs training, served (non-spot)
forecasts' MAE / ratio to 42.85 / randomised-PIT coverage; `status` ok or `warn: …`;
report only. Called after each quarter's dispatch, computed once a day. Test
`test_drift_warns_on_regime_shift_and_poor_mae`.
- **Bug found and fixed (since step 5):** `run_predict` imported its output path from
  `scripts.imbalance_live`, which imports the model registry → the first quarter would
  have loaded **LightGBM and torch into the web process** (the cost the subprocess design
  avoids). The path now lives in `imbalance_update`; test
  `test_server_side_never_imports_the_model_stack`.

**Step 10 — local trial run (2026-10-07 18:09 → 23:00 CEST), all in `data/live_trial/`.**
Prep: dev DB refreshed (Energinet 3 live feeds 09-28 → 10-01 gap; `refresh_database(12)`:
ENTSO-E/weather/fuel, no errors; DA prices now through local 10-08); both artifacts fully
rebuilt from it into `data/live_trial/features/` (columns + attrs = the backtest
artifacts); log seeded. `run.py` with `EPF_ENABLE_IMBALANCE=1`, `EPF_READONLY=1`, port 8599,
dev DB, `EPF_OPERATIONAL_DIR=data/live_trial/operational`, the E2 tuned store.
- **20 / 20 quarters** (targets 16:30 → 21:15 UTC), all served by **E2**, no fallback, error
  or skip; every quarter **32 s** wake → log (30 s = API pacing). Boot fit 15 s (both).
- **Memory:** parent 403–420 MB between quarters, transient peaks ≤ 631 MB during a
  quarter, back to 412 MB at the end — **no growth** (2,970 samples, 18:52 → 23:00; the
  first sampler tracked the launcher shell, not Python: no data 18:09–18:52). Predict
  child peak 1.18 GB, freed on exit.
- **Live = rebuilt afterwards:** both artifacts rebuilt at 23:00 with all late values,
  same saved models → **identical forecasts in 20/20 quarters** (E2 and E1, max |diff| 0)
  — no input the live job used was later revised.
- **Realised (16 quarters published by 23:05):** served MAE **137.0** vs spot 150.3 — an
  evening spike (realised 507 → 736 → 535 → **1,071 €/MWh** at 17:45–18:30 UTC vs
  spot ~200–225); the forecast rose with it (245 → 314) but far below. Battery: charged
  16:30, discharged 17:00–17:45 (254–507 €/MWh), was **empty for the 736 / 1,071 peak**,
  recharged 19:45–20:30; **+249.7 €** over the 16 quarters (one evening, not evidence).
- **PIT map** e2 for 10-07: 51 days / 4,880 rows (seeded backtest ends 09-27); all 20
  served rows remapped. **Drift row 10-07: warn — at-spot share 35.9 % vs 20.7 % in
  training (+15.2 pp), down −14.4 pp; verified real** (Energinet spot over the training
  window gives 20.6 %; the artifact's DA spot gives the same 7-day shares). Monthly
  at-spot share: Aug 27 %, Sep 32 %, last 7 days 36 %.
- **Not tested:** the midnight rollover (00:35 fit, new PIT map, new battery day at local
  midnight = 22:00 UTC — the trial stopped at 21:15 UTC), the E1 fallback live, the
  daily-job thread running alongside.

## 2026-10-06 update (then the 10-05 block below, and §0.5)

Approved 2026-10-06 (Guillermo): steps 2, 3a, 3b, 3c. Nothing committed; suite 142.

**Step 2 — live cost of E2 (`PowerSystemRightNow`)** (`results/imbalance/e2_cost_probe.py {api,e1,e2,storage}`, dev DB):
per-quarter fetch of the last 75 min = 75 rows, 44 KiB, 0.35 s (ImbalancePrice 7 KiB,
mFRR 8 KiB — one paced call more per quarter, well inside 1 req/s); incremental build
(10-day tail) 0.20 s vs 0.17 s on E1, peak RSS 264 vs 208 MB (+56 MB); storage **59 MB
per year** (519k rows incl. PK index). Backtest refit 117 vs 82 features: ~12 vs ~10 s
per daily block at 22 threads. **The feed is cheap; the real cost is availability** —
~4 days of feed gaps dropped 603 quarters in the history, and live such a gap means no
E2 forecast → T7 needs the E1 model as fallback (fallback chain two-stage E2 → E1 → spot).

**3a — two-stage E2 with the quantile grid** (`two_stage_h15_e2_grid`, 22 threads, 46 min):
weighted MAE 42.92, exact mixture median 42.33, CRPS **33.24** (E1 grid 33.68).

**3b — per-stage Optuna** (`two_stage._tuned`; `configs/two_stage.yaml` `tuning` +
`search_space` = LightGBM's; 50 trials, 10 % tail; store
`results/imbalance/best_params_h15_e2_ts.yaml`; test
`test_two_stage_tunes_each_stage_once_per_season`). 4 seasons × 3 searches took ~2 min
each; blocks fell to ~5 s (run `two_stage_h15_e2_tuned`, 30 min). Up-side winter params
are aggressive (lr 0.22, tuned on ~490 validation rows) — watch.

**3c — rolling recalibration** (`scripts/recalibrate_quantiles.py`, test
`tests/test_recalibrate_quantiles.py`; 60-day window, ≥ 14 days, day d from earlier
days only; writes `<run>_recal/`). PIT remap (Kuleshov) and per-level CQR. **Coverage
finding:** y = spot exactly in 22.6 % of quarters and 46 % of 50 % intervals have an edge
on the spot, so closed-interval coverage overstates (50 %: off-spot 0.548, on-spot 0.761);
`pit_coverage_*` (randomised PIT) is the fair measure and is now reported.

Forecasts (28,280 common quarters; DM on daily MAE; `results/imbalance/compare_two_stage_1006.py`):
| run | MAE | rMAE | DM vs LGBM E1 | DM vs grid weighted |
|---|---|---|---|---|
| LightGBM E1 | 46.25 | 0.890 | — | |
| ts E2 grid weighted | 42.94 | 0.827 | −11.8 | — |
| ts E2 grid mixmed | 42.33 | 0.815 | −14.5 | −5.0 |
| ts E2 tuned weighted | 42.85 | 0.825 | −12.1 | −0.75, p 0.45 |
| **ts E2 tuned mixmed** | **42.15** | **0.811** | −15.5 | −5.7 (vs untuned mixmed −2.0, p 0.047) |
| ts E2 tuned median, PIT / CQR | 42.15 / 42.11 | 0.811 | −13.8 / −15.4 | |

Probabilistic, tuned run (raw → PIT → CQR): CRPS 33.29 → **32.92** → 33.23; PIT coverage
50 % 0.556 → **0.498** → 0.511, 90 % 0.926 → **0.895** → 0.901 (closed-interval 90 %:
0.929 → 0.899, Kupiec p 0.78 on the grid run). Same picture on E1 and the untuned E2 grid.

Battery (244 days, base spec; earlier results kept in `results/imbalance/battery_20261005/`):
| scenario | €/day | pre / post | days > spot | vs LGBM E1 | vs ts E2 weighted (10-05) |
|---|---|---|---|---|---|
| LightGBM E1 | 289.7 | 138.4 / 356.9 | 0.72 | — | |
| ts E2 weighted (10-05) | 308.0 | 149.3 / 378.5 | 0.76 | +18.3, p 0.012 | — |
| ts E2 grid weighted | 309.3 | 153.1 / 378.7 | 0.76 | +19.6, p 0.008 | +1.3, p 0.11 |
| ts E2 grid mixmed | 292.5 | 132.2 / 363.7 | 0.79 | +2.8, p 0.69 | −15.5, p 0.03 |
| **ts E2 tuned weighted** | **309.4** | 154.9 / 378.0 | **0.80** | **+19.7, p 0.001** | +1.4, p 0.68 |
| ts E2 tuned mixmed | 308.0 | 171.4 / 368.6 | 0.78 | +18.3, p 0.07 | 0.0 |
| ts E2 tuned median PIT / CQR | 304.6 / 307.3 | | 0.79 / 0.78 | +14.8 / +17.6, n.s. | |
**Reading:** tuning helps the forecast a little (mixmed −0.18 €/MWh, p 0.047) but not €
(+1.4/day, n.s.); it makes the served weighted rule *steadier* (80 % of days beat spot,
p vs LGBM 0.001 from 0.012). The exact mixture median wins on MAE but is unstable in €
(untuned 292.5 vs tuned 308.0) — **the weighted rule stays the dispatch input.**
Recalibration fixes the intervals (PIT remap best on CRPS and coverage) but does not move
€ — it matters for the probabilistic output (T8, CVaR later), not for dispatch.

**DECIDED 2026-10-06 (Guillermo):**
1. **Served model = two-stage E2, tuned** — `configs/evaluation_imbalance.yaml` `model.name:
   two_stage`; `y_pred` (weighted medians) is the dispatch input; the quantile grid is
   served after the rolling PIT remap. Params: `EPF_PARAM_STORE=results/imbalance/best_params_h15_e2_ts.yaml`.
2. **E2 is the default input set** — `configs/dk1_imbalance_features.yaml` →
   `features_dk1_imbalance_15min.parquet` (51,443 × 118); `_e2.yaml` removed (it is the
   default now). The E1 set is kept as the **fallback** for feed gaps:
   `configs/dk1_imbalance_features_e1.yaml` → `_e1.parquet` (52,046 × 82). Both verified:
   a tail rebuild matches the stored artifact's columns and attrs.

**▶ NEXT (decision 3, noted for the next session — present first, run nothing before approval):**
- **Step 5 — longer E1 revision poll** (1 day, 1-min, `MfrrEnergyActivationMarket`;
  `scripts/measure_publication_delay.py --revisions`), background, ~no CPU. The E1
  "0/16 revised" rests on 16 quarters; re-check before going live.
- **T7 — live job** (2–3 days): third scheduler thread in `run.py` + shared DB-write lock;
  each quarter: Energinet refresh (incl. `PowerSystemRightNow`) → incremental build of
  **both** artifacts (E2 + E1 fallback) → predict → MPC dispatch. Must carry:
  - fallback chain **two-stage E2 → two-stage E1 → DA spot** (E1 needs its own tuned
    store — not tuned yet; the fixed-param E1 grid run is the reference);
  - the PIT remap as a live step (60-day window of the model's own past forecasts +
    realised prices — needs a forecast log);
  - the tuned param store on the Railway volume (or each season's first refit searches);
  - drift monitoring on regime frequencies; the `ddnn` subprocess cost is moot if
    `ddnn_row` is retired (open — Guillermo's call, step 4 of 2026-10-06).
- Then T8 (app pages: forecast + direction probability, dispatch & SoC, revenue), T9.

## 2026-10-05 update

Guillermo's literature recommendation (`docs/imbalance-forecasting-recommendation.md`)
was evaluated against the project → **§0.5** (findings, item-by-item verdicts, E1–E4).
**T7 paused** until the input set settles. Done 2026-10-05:
- **E1** (previous quarter's mFRR activation, delay −15): revision poll 0/16 revised →
  **adopted as the default config**. LightGBM MAE 46.26, rMAE 0.890; battery **289.7 €/day**
  (+79.6 vs spot-only; previous best ddnn mean 246.5).
- E4 (DK2 lags): no gain, dropped.
- **E2** (`PowerSystemRightNow` 1-min, new table `power_system_rt`, delay 2): MAE **45.72**
  (rMAE 0.880, better than E1 p 0.003); battery **296.4 €/day**, but +6.6 vs E1 not
  significant (p 0.13). Not yet in the default config — Guillermo's call.
- **E3** (`two_stage` model, untuned, on E1): MAE 47.67 (worse), best spike error and
  best-calibrated mean; battery 274.5 €/day — below E1.
- **Running:** `ddnn_row` retune on E1 (`ddnn_row_h15_e1`, started 12:20 CEST; block 110/301 at 16:02).
**Decided 2026-10-05 17:30 (Guillermo):**
1. `ddnn_row` crash (block 111, delta → 0 overflow): floor JSU's tail, `min_tail: 0.1`
   in `configs/ddnn_row.yaml` (`_unpack`/`nll` take `min_tail`; day-ahead `ddnn`
   unchanged; test `test_ddnn_row_tail_floor_keeps_quantiles_finite`; suite 140).
   **Not rerun yet** (his call). Rerun: `EPF_PARAM_STORE=results/imbalance/best_params_h15_e1.yaml
   ... --model ddnn_row --artifact data/features/features_dk1_imbalance_15min.parquet
   --run-id h15_e1` (winter + spring params stored, tuned without the floor).
2. E2 into the default: **deferred** — depends on the server cost of a 1-min feed.
3. Two-stage: **investigate it next; evaluate it before T7.** → A/B/E/C done the same
   evening (below): two-stage on E2 inputs = **best model: MAE 42.96, battery 308.0 €/day
   (+18.3 vs LightGBM E1, p 0.012)**; exact-median variant on E1: MAE 42.67, CRPS 33.68.
4. D1: **h stays 15** (wants margin; h = 5 not pursued for now).

**Two-stage investigation A + B (approved 2026-10-05).** Runner hook `_last_extra_cols`
(model diagnostics → forecasts.parquet); `two_stage` writes `p_down/p_at/p_up` and the
per-side spread medians/means. Rerun `two_stage_h15_e1_diag` (22 threads, ~20 min):
MAE 47.605 — identical to the 14-thread run.
- **Classifier:** accuracy 0.656 (climatology 0.499), log loss 0.78 (climatology 1.04),
  **well calibrated** (p_up 0.5–0.7 → 0.63 observed, 0.7–0.9 → 0.81). But only just
  above the one-feature rule "direction of the previous quarter's activation" (0.651):
  at h = 15 the regime is ~65 % predictable and lag 1 carries nearly all of it. The
  at-spot regime is never predicted confidently (p_at > 0.5 in 129 quarters).
- **Error decomposition:** 57 % of the MAE comes from the 36 % of quarters where the
  wrong regime is picked; with a perfect regime the same spreads give MAE **30.9**
  (served 47.6). Up-spreads: true median 48.8 / mean 93.3; the L2 up-mean overshoots
  (139 on true-up rows) — the source of the mixture mean's +5 bias.
- **B — the "pre-03-04 weakness" is not the rule change:** spot feature = Energinet
  spot in 100 % of quarters every month; regime shares stable; the classifier is
  *better* pre (0.678) than post (0.645). The loss is in the **combination**: the
  three-atom median picks one regime all-or-nothing, and when the top probability is
  0.5–0.7 it costs ~10 €/MWh vs LightGBM (61 vs 48.5).
- **Post-hoc combination rules on the same forecasts** (no refit):
  | rule | MAE | pre / post | 
  |---|---|---|
  | served: three-atom median | 47.61 | 42.88 / 49.76 |
  | argmax regime | 53.02 | 47.64 / 55.47 |
  | mixture mean | 50.24 | 46.18 / 52.09 |
  | **probability-weighted medians** spot + p_down·med_down + p_up·med_up | **43.41** | **36.04 / 46.76** |
  | LightGBM E1 | 46.21 | 37.92 / 49.99 |
  The weighted rule: **rMAE 0.836**, DM vs LightGBM E1 −9.93 (p 3e-20, better on 74 %
  of days), vs spot −15.4 (p 1e-39); spike 185.4 / rest **27.6** (LightGBM 185.8 / 30.7).
  **Caveat:** chosen after seeing test results (3 rules compared) — nothing is fitted
  on the test set, but it is a selection; and it is a hedge, not the true mixture
  median (that needs a per-regime quantile grid, option E).

**Steps 1–3 (approved 2026-10-05 evening): weighted rule served, E (quantile grid), C (E2 inputs).**
Code: `two_stage` spread models are now LightGBM *quantile* regressors at `side_levels`
(0.5 required = the median; the L1 models are gone) + one L2 per side; `y_pred` =
probability-weighted medians; with > 1 level the mixture quantile grid
(`mixture_quantiles`: down side holds the lowest P(down) of the mass, the at-spot atom
the next P(at), the up side the rest; linear within a side, flat beyond the outer
levels) → `_last_quantiles` (99 levels, CRPS/coverage) + `y_pred_mixmed`. Default
`side_levels: [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]` (~40 min per run vs ~20 at [0.5]).
Runs: `two_stage_h15_e1_grid` (E), `two_stage_h15_e2` (C, `side_levels: [0.5]` via a
scratch override). Suite 140.

Forecasts, 28,308 common quarters (DM on daily MAE vs LightGBM E1):
| run | MAE | rMAE | pre / post | DM vs LGBM E1 |
|---|---|---|---|---|
| LightGBM E1 | 46.23 | 0.890 | 0.913 / 0.883 | — |
| LightGBM E2 | 45.69 | 0.880 | 0.852 / 0.889 | −2.96, p 0.003 |
| two-stage E1, weighted (served) | 43.42 | 0.836 | 0.866 / 0.826 | −10.1, p 1e-20 |
| **two-stage E1, exact mixture median** | **42.67** | **0.822** | 0.847 / 0.813 | −12.9, p 1e-30 |
| two-stage E2, weighted | 42.96 | 0.827 | 0.851 / 0.819 | −11.7, p 4e-26 |
| two-stage E1, mixture mean | 50.30 | 0.969 | 1.114 / 0.921 | +7.4 (worse) |
- **The selection worry is resolved:** the exact mixture median (not chosen post hoc)
  beats the weighted rule (DM −5.9, p 9e-9).
- E2 inputs help the two-stage too (weighted E2 vs E1: DM −4.4, p 1.5e-5).
- Probabilistic (E, E1): **CRPS 33.68** (best so far; `ddnn_row` s30 38.87, spot 51.97);
  coverage 50 % **0.598**, 90 % **0.926** — still too wide, Kupiec rejects both.

Battery, 244 days, 1 MW / 2 MWh / 90 % / 1 cycle:
| scenario | €/day | pre / post | vs spot | days better | vs LGBM E1 |
|---|---|---|---|---|---|
| spot only | 210.1 | 89.3 / 263.8 | — | — | — |
| LightGBM E1 | 289.7 | 138.4 / 356.9 | +79.6 | 0.72 | — |
| LightGBM E2 | 296.4 | 144.5 / 363.8 | +86.2 | 0.73 | +6.6, p 0.13 |
| two-stage E1 weighted | 292.4 | 125.3 / 366.6 | +82.3 | **0.79** | +2.7, p 0.73 |
| two-stage E1 mixture median | 292.1 | 141.2 / 359.1 | +82.0 | **0.79** | +2.4, p 0.78 |
| two-stage E1 mean | 274.5 | 125.9 / 340.4 | +64.3 | 0.66 | −15.2, p 0.10 |
| **two-stage E2 weighted** | **308.0** | 149.3 / 378.5 | **+97.9** (p 2e-13) | 0.76 | **+18.3, p 0.012** |
| two-stage E2 mean | 280.0 | 110.6 / 355.2 | +69.9 | 0.68 | −9.7, p 0.36 |
| perfect foresight | 617.6 | | | | |
Two-stage E2 weighted vs two-stage E1 weighted: +15.6 €/day, p 0.011. Sweep: the
two-stage medians lead at 2 cycles/day (E1 weighted 433 / E2 434 vs LGBM E1 405 at RT 0.90).
**Reading:**
- On E1 inputs the two-stage's large MAE gain (−3 €/MWh) does **not** reach € (+2.7,
  n.s.), but it is better on more days (79 % vs 72 % beat spot-only).
- **With E2 inputs it is the first significant € gain over LightGBM E1 (+18.3/day)** —
  and it makes E2 matter in € (LightGBM alone could not show it).
- **The "mean for a linear payoff" argument fails here:** the mixture mean is the worst
  two-stage dispatch input. Its up-side L2 regressor overshoots (avg 138.8 vs median 60.9
  on E2; 139 vs a true conditional mean of 93 on E1), so it buys/sells on inflated
  up-spikes. The mean is only as good as its calibration; a median is robust to the tail.

## Handoff 2026-10-01 00:15 CEST (all processes stopped)

> **FIRST ACTION OF THE NEXT SESSION (Guillermo's instruction, 2026-09-30):** read
> `docs/`, then give Guillermo a **written status preview** of the project — where
> the implementation is, what was measured and what it means, what is open — and
> **propose the next experiments. Do not run, build, edit or start anything until
> he has read it and approved them.** (Same as the 2026-09-30 status explanation:
> project goal → pipeline status T1–T9 → the h / publication-delay rule → results
> so far → caveats → proposed next steps with cost.)

Nothing is committed — git is manual. No process is running. T1, T3, T4, T5 done;
T2 measured (below); **D1 (`h`) is the open decision.**

**Done on 2026-09-30:**
1. `ddnn_row` full backtest, h = 60, legacy delays (60 everywhere) → T5 closed
   (numbers in §0.4 T5): MAE 57.33 (rMAE 1.104) ties LightGBM L1, loses to
   `da_spot`; CRPS **43.59 vs 51.94** for the spot (only metric it wins); intervals
   too wide (cov 50 % 0.576 / 90 % 0.935, Kupiec rejects both).
2. **Per-group publication delays** (code + config): a `realized` entry may name
   its `table:`, so `imbalance_prices` splits into delay groups
   (`epf/features/imbalance.py`, test `test_one_table_split_into_delay_groups`,
   suite 131). Groups in `configs/dk1_imbalance_features.yaml`: `imbalance_price`
   (price + mFRR marginals) 30 min; `imbalance_state` (satisfied demand, direction,
   aFRR volumes) 15 min; `mfrr_energy_activation` 0 min (seen ~20 min *before* the
   quarter; held at 0 since a pre-delivery value may be revised).
3. **h sweep, LightGBM L1** (artifacts rebuilt from the dev DB; h15/h30 from
   `configs/dk1_imbalance_features_h{15,30}.yaml`; h60 at the default path; the
   legacy delay-60 artifact kept as `features_dk1_imbalance_15min_legacy_d60.parquet`;
   `run_evaluation --artifact` added; LightGBM reuses its h60 seasonal params for
   every h, restored into `results/imbalance/best_params_h60.yaml` — only the
   information set varies). 28,462 common quarters, DM on daily MAE, two-sided:
   | run | MAE | rMAE | DM vs spot | days beat spot | DM vs legacy |
   |---|---|---|---|---|---|
   | `da_spot` | 51.98 | 1.000 | — | — | — |
   | h60 legacy (delay 60) | 56.78 | 1.092 | +7.10, p 9e-12 | 0.29 | — |
   | h60 measured delays | 55.88 | 1.075 | +6.05, p 4e-9 | 0.34 | −5.73, p 2e-8 |
   | h30 measured | 53.30 | 1.025 | +2.18, p 0.03 | 0.41 | −14.3 |
   | **h15 measured** | **50.00** | **0.962** | **−3.21, p 0.0015** | 0.55 | −20.1 |
   Same order in both regimes (h15 rMAE pre-2026-03-04 0.952 p 0.043, post 0.965
   p 0.013). h15's gain is in the spike quarters (top-10 % |imb − spot|: 208.8 vs
   spot 230.9; other 90 %: 32.4 vs 32.1). **First model to beat the spot
   significantly.** Runs: `results/imbalance/lightgbm_h{15,30,60}_meas/`.
4. **T2 re-poll** 2026-09-30 10:53 → 22:15 UTC (stopped early by Guillermo; enough
   data), `data/publication_first_seen_0930.csv` (report:
   `python -m scripts.measure_publication_delay --report --out data/publication_first_seen_0930.csv`).
   Minutes after quarter close, 45–46 quarters, 5-min poll (upper bounds):
   | group | set | median | 90 % | 99 % | max |
   |---|---|---|---|---|---|
   | price + mFRR marginals | 30 | 24.6 | 26.8 | 28.0 | 28.4 |
   | state (SD, direction, aFRR) | **15** | 9.7 | 11.9 | 19.4 | **24.2** |
   | mFRR activation | 0 | −20.7 | −18.4 | −18.0 | −18.0 |
   Consistent with 09-29 (16 quarters, 14:08–18:07 UTC). **One state quarter
   (10:30 UTC) came 18–24 min late**, over the 15 set → at h = 15 the state lag 3
   would be unpublished live for such a quarter; the backtest is mildly optimistic.

**2026-10-02 (approved by Guillermo: experiments (i) and (ii) in parallel, CPU + GPU):**
- (i) ✅ `imbalance_state` delay 15 → 30 in `configs/dk1_imbalance_features_h15.yaml`
  (lags `[4, 5, 6, 7, 16, 24, 96, 672]`); artifact rebuilt (52,046 rows, unchanged);
  the d15 one kept as `features_dk1_imbalance_15min_h15_state_d15.parquet`.
  `lightgbm_h15_s30` (h60 params): **MAE 50.35, rMAE 0.969, DM vs spot −2.70,
  p 0.0074**, beats spot on 53 % of days; pre 0.955 / post 0.973; spike 211.2 vs spot
  230.9, rest 32.5 vs 32.1. Worse than the d15 run (50.00; DM +3.61, p 4e-4) — the
  cost of the lag-3 state — but **still beats the spot significantly → h = 15 holds**
  under the conservative delay. **D1 decided 2026-10-02 (Guillermo): h = 15, state delay 30.**
- (ii) ✅ `ddnn_row` **retuned** at h15 / state d30 (store
  `results/imbalance/best_params_h15.yaml`, run `results/imbalance/ddnn_row_h15_s30/`,
  12:36 → 17:56, 300 blocks). **Best model so far:** MAE **49.72** (rMAE 0.957; on the
  28,462 common quarters 49.76, DM vs spot −3.66, p 3e-4, beats spot on 56 % of days;
  pre 0.955 / post 0.958; spike 210.0 / rest 31.9 vs spot 230.9 / 32.1), **beats
  LightGBM h15** (DM −3.14, p 0.0019). CRPS **38.87** (h60: 43.59; spot 51.98).
  Intervals still too wide: coverage 50 % 0.586, 90 % 0.934, Kupiec rejects both.
  Its mean forecast `y_pred_mean` has MAE 53.51 (the median is what minimises MAE;
  the mean is what a linear-payoff battery needs — T6).
- Default config is now h15 / state d30: `configs/dk1_imbalance_features.yaml` →
  `features_dk1_imbalance_15min.parquet`; the h60 one moved to `_h60.yaml` / `_h60.parquet`.
- (iii) ✅ LightGBM **retuned** at h15 (150 trials/season, store
  `results/imbalance/best_params_h15_lgbm.yaml`, run `lightgbm_h15_retuned`, ~5 min):
  **MAE 50.84, rMAE 0.978, DM vs spot −1.70, p 0.09** — *worse* than the h60 params
  (50.35; DM +4.30, p 2e-5). The "h60 params are a floor" guess was wrong: the
  tail-10 % validation picks shallow trees (winter depth 4) that generalise worse.
  Keep the h60 params for LightGBM at h15.
- Comparison: DM on daily MAE over the common quarters of all runs —
  `./venv/bin/python results/imbalance/compare_runs.py [label=run_dir ...]` (rewrite of the 09-30 script, which was in the wiped `/tmp`).

**Proposed next experiments (to present, NOT run, until approved):**
- (i) Raise `imbalance_state` delay 15 → **30** (conservative, covers the 24.2 max):
  h15 state lags start at 4 instead of 3 (same as price). Rebuild h15 artifact and
  rerun `lightgbm_h15` (~35 min) — does h15 still beat the spot? Then decide **D1**
  (recommendation: h = 15 if it holds).
- (ii) `ddnn_row` at the chosen h — **reuse** its h60-legacy tuning (~4 h GPU) or
  **retune** on the new features (4 seasons × 50 trials + refits, several hours
  more; recommended, the inputs changed a lot). Report MAE/CRPS/coverage vs spot.
- (iii) Optionally retune LightGBM at the chosen h (the sweep deliberately reused
  h60 params, so its h15 figure is likely a floor).
- Then T6 (MILP battery, D4/D6 decided) → T7 (live job) → T8 (app) → T9 (README).

Commands: run from the project root, app closed; artifacts read the dev DB via
`EPF_DB_PATH=data/database_dev/energy.duckdb`; runs use
`EPF_PARAM_STORE=results/imbalance/best_params_h60.yaml ./venv/bin/python -m
scripts.run_evaluation --config configs/evaluation_imbalance.yaml --model <m>
--artifact <parquet> --run-id <id>`. LightGBM uses 22/24 threads — run those
sequentially. Stopping a run: `pgrep -f scripts.run_evaluation` + `kill <pid>`
(`pkill -f` matches its own shell).

Caution: `/tmp` (the session scratchpad) is wiped between days — keep anything
that must survive in the repo (`data/`, `results/`).

---

## 0. Status review and TODO — 2026-09-28 (read this first)

The day-ahead product is done and deployed, so this project restarts. §§1–10 below are
the original plan; this section says what still holds, what the platform changed
underneath it, and what is left, in order.

### 0.1 Where the code actually is

| Phase | Plan said | Actual state (2026-09-28) |
|---|---|---|
| 0 — MTU target | decide | ✅ Hourly mean (2026-09-15). Plus option A (2026-09-24): `epf/evaluation/mtu.py` splits hourly forecasts into quarters for display. |
| 1 — ingest | `energinet.py`, A84, Data Manager, tests | ✅ **Code** only. `EDS_DATASETS` (6 datasets), A84 `balancing_energy_prices`, the Data Manager section (now `app/views/operations.py`, not `app/pages/2_Data_Manager.py`), `tests/test_energinet.py`. |
| 1 — **data** | full history 2025-03-04 → now | ✅ In the dev copy (T1, 2026-09-28). An earlier probe reporting one day per table was wrong. |
| 2 — 15-min view, config, leakage profile, artifact | build | ❌ Nothing. `feature_view.py` is hourly by design now (every source averaged to the hour); no imbalance config, no T−h profile. |
| 3 — retarget models | new naive, 96 outputs | ❌ Nothing. |
| 4 — battery optimizer | MILP | ❌ Nothing; no solver in the environment. |
| 5 — live service | fold in | ❌ `scripts/daily_update.py` deliberately skips Energinet. |
| App | 3 Balancing pages | Market-data Balancing page ✅ (reads all 7 tables). The three product pages are only a docstring in `app/Home.py`. |

### 0.2 What the platform changed under the plan (stale assumptions)

1. **"15 min" in the context bar is already done.** `shell.RESOLUTIONS` ships
   *Native MTU / Hourly mean*; Native MTU already shows 15-minute series. The
   "add `15 min`" notes in `app/shell.py` and `app/Home.py`'s docstring are stale.
2. **Registering a new naive is not enough (Phase 3.2).** `epf/evaluation/runner.py`
   hard-imports `naive_last_week` to fill `y_naive`, and `metrics.rmae` documents the
   168 h denominator. The benchmark must become a runner/config choice, not only a
   new `@register`.
3. **"Separate repo, no solver in the thesis package" (Phase 4.1) no longer fits.** The
   thesis is delivered; the target is the deployed product, and `app/Home.py` plans
   `views/battery.py` / `views/revenue.py` in this app. Where the optimizer lives is
   an open decision (D4).
4. **Operational admissibility is now a hard-learned rule** (2026-09-21, four live
   failures): a feature is admissible only if published before the run. For
   imbalance this is the T−h profile of Phase 2.5 — and the publication delays must be
   **measured**, as the plan already said. None were measured beyond one observation
   (2026-09-15: price of the 17:30 quarter out by 18:16 UTC).
5. **The live service runs once a day, pre-auction.** A T−h imbalance forecast is an
   *intraday, rolling* product. Settled 2026-09-28 (user): it becomes a **third
   scheduler thread** in `run.py` (DuckDB stays; one process), independent in schedule,
   sharing only the DB — so it needs one shared DB-write lock with the daily jobs.
   Storage is not a constraint (measured 2026-09-28): balancing data is ~20–30 MB/year;
   the 1.94 GB dev file is 0.23 GB of data, ~1.34 GB of primary-key indexes and
   ~0.37 GB of dead space from the 09-22 overwrite re-ingest (a rewrite recovers it).
   No retention window. Postgres was considered and rejected for now (slower analytical
   view, larger on disk; revisit only if jobs must become separate services).
6. **The day-ahead leg is quarter-hourly now.** DK1 settles in 96 MTUs; the forecaster
   emits hourly means split along the ramp (`mtu.hourly_to_quarters`, quarter MAE
   ~20 €/MWh on LEAR). The two-leg revenue stack (Phase 4.2) gets its day-ahead
   quarter prices from that split, and its error enters the revenue numbers. The
   `ddnn` served in production (added 2026-09-26) also provides the DA quantiles.
7. **Per-day 96-output families (Phase 3.3) are questionable.** For day-ahead a native
   96-output model was rejected. An imbalance forecast issued at T−h is naturally a
   **per-row** model (features lagged ≥ h + publication delay); the walk-forward
   harness already handles that with daily recalibration. `lear`, `dnn_multi` may just
   be dropped.
8. **ENTSO-E A03 bug (fixed 2026-09-22)** does not touch Energinet (JSON), and the dev
   copy's A84 rows post-date the overwrite re-ingest. The live `data/database/` and the
   Railway volume are still unrepaired — irrelevant here unless they are used.
9. `balancing_energy_prices` for DE_LU still needs its control-area EIC mapped
   (`ponytail:` note in `entsoe.py`); only relevant for a second region.

### 0.3 Decisions needed from Guillermo (block the marked steps)

- **D1 — operating lead time `h`** ✅ 2026-10-02: **15 min**, state delay 30 (was 15 / 30 / 60 min). Sets admissibility *and* the
  live job's schedule (each quarter − h). Decide after T2.
- **D2 — rollout:** backtest first then live, or live from the start. (Live intraday
  is the assumed target since 2026-09-28.)
- **D3 — revenue streams.** Imbalance only (clean) vs + FCR/aFRR/mFRR capacity.
- **D4 — where the optimizer lives.** `epf/battery/` with the solver as an optional
  extra (in the app, like the Home.py seam assumes) vs a separate repo.
- **D5 — benchmark(s)** for rMAE: persistence (last published imbalance price) vs
  the day-ahead spot of the same MTU, or both (one as the denominator).
- **D6 — battery spec:** MW / MWh, round-trip efficiency, cycle limit.
- D7 (optional) — 30 min on `newtransparency.entsoe.eu` for intraday prices (§9.5).

### 0.4 TODO — in order (approved 2026-09-28)

- [x] **T1 — download the balancing history** into the dev copy: Energinet (6
      datasets, DK1+DK2) and A84, 2025-03-04 → 2026-09-29. ✅ 2026-09-28: the
      history was in fact already there (the upsert added only the newest tail: +56
      rows imbalance/mFRR activation, +0 capacity, +50 A84), so the 104-row probe in
      §0.1 was wrong. Per region: `imbalance_prices` 55,028 rows (2025-03-04 11:15 →
      2026-09-28 16:00 UTC), `mfrr_energy_activation` 55,075, `mfrr_capacity` /
      `afrr_capacity` 13,776, `mfrr_capacity_extra` 11,088 (from 2025-06-24),
      `fcr_capacity` 13,775 (DK1 only), A84 ~54k per zone (also NL/NO2/SE3 present).
- [x] **T2 — measure publication delays** ✅ 2026-09-30 (RESUME HERE §4) per field of `ImbalancePrice` and
      `MfrrEnergyActivationMarket` (poll a few hours); numbers into
      `project_context.md` §12.
- [x] **T3 — decide D1–D6.** ✅ 2026-09-28 (user: "go with your recommendations"):
      D1 `h` from the T2 measurement — **provisionally 60 min** (config);
      D2 backtest first, then live; D3 imbalance only; D4 `epf/battery/` with
      `scipy.optimize.milp` (HiGHS, already installed via sklearn — no new dependency);
      D5 rMAE denominator = **DA spot of the same MTU** (admissible at every `h`, so rMAE
      stays comparable across `h`), persistence reported as a second benchmark;
      D6 1 MW / 2 MWh, 90 % round-trip, ≤ 1 cycle/day, all config + a sensitivity sweep.
- [x] **T4 — Phase 2** ✅ 2026-09-28 (pending the T2 numbers): `epf/features/imbalance.py`,
      `configs/dk1_imbalance_features.yaml`, `scripts/build_imbalance_features.py`,
      `tests/test_imbalance_features.py`. Reads the DB with plain SELECTs (no view, no
      write). Realized series lagged in quarters (`build_lag_features(step=, suffix="q")`),
      each lag checked against publication delay + `h`
      (`validation.assert_lead_time_admissible`); DA spot / load / TSO RES forecasts
      future-known (hourly held across its quarters — verified equal to Energinet's
      per-quarter spot pre-2025-10); `regime_dd_satisfied_demand`; `h` and delays in
      the parquet attrs; `--tail-days` splices a rebuilt tail (test: equals full build).
      Dev copy: **52,051 rows × 79 features**, 2025-03-26 → 2026-09-27 21:45; 837
      quarters dropped (1.6 %, mostly ENTSO-E RES-forecast gaps). Future quarters survive
      exactly as far as the lags are published (test). Not included (add if the model
      plateaus): weather, generation actuals, capacity markets, a volume two-stage.
      Original spec: sibling 15-min feature builder (not a bend of the hourly
      view); `configs/dk1_imbalance_features.yaml` with `h` and lags in quarter steps;
      hourly exogenous spread onto quarters under the no-trailing-ffill invariant; DA
      spot future-known; 2026-03-04 regime flag; T−h leakage profile + test;
      **incremental mode** (rebuild only a recent tail) for the live job.
- [x] **T5 — Phase 3:** runner's naive becomes a config choice; register the D5
      benchmark(s); per-row families + `ddnn` (CRPS/pinball/coverage); best-params
      namespaced by target.
      **Done 2026-09-29:** `run_evaluation(..., benchmark=)` (None = the old 168 h
      naive, unchanged); `artifact.benchmark` in the evaluation YAML; `da_spot` and
      `persistence` registered in `benchmarks.py`; benchmark + artifact attrs (`h`,
      delays) land in `metadata.yaml`; `configs/evaluation_imbalance.yaml` (region
      key `dk1_imbalance` namespaces the param store, output `results/imbalance/`);
      `run_evaluation --model`; `orchestrate.PER_DAY_FAMILIES` refuses `dnn_multi` /
      `ddnn` on a lead-time artifact — their day-wide input vector would let the day's
      first quarter see lags published hours later.
      **Backtest h = 60, 2025-12-01 → 2026-09-27:** `da_spot` MAE 51.94 (rMAE 1.000),
      `persistence` 80.47 (1.549) — at h = 60 + 60 min delay the newest price is
      ≥ 2 h stale and worse than the spot. One-week smoke: LightGBM with the
      project's Berhu loss 94.9 vs L1 63.4 vs spot 62.0.
      Full backtest (same window): LightGBM **Berhu 81.22 vs L1 56.74** — neither
      beats `da_spot` at h = 60.
      **Decided 2026-09-29 (Guillermo):** (1) **L1** for this target, set per target
      via `model_overrides` in `configs/evaluation_imbalance.yaml` (deep-merged over
      the family YAML by `load_full_config`; the day-ahead YAMLs keep Berhu).
      (2) **`ddnn_row`** (`epf/models/ddnn.py`, `configs/ddnn_row.yaml`): `dnn`'s
      per-row body with `ddnn`'s JSU head, NLL, linear scaler and qEns — the default
      model of the imbalance config. `dnn` gained `_loss_fn` / `_new_y_scaler` /
      `_head_outputs` hooks (as `dnn_multi` has). Deviations commented in its YAML:
      50 trials (not 100), batch size searched 256–2048 (paper: 32 days).
      **`ddnn_row` full backtest ✅ 2026-09-30** (same window, h = 60, delays 60,
      `results/imbalance/ddnn_row_h60_l1/`, 300 blocks, 28,510 quarters): MAE **57.33**
      (rMAE 1.104), RMSE 127.58 — ties LightGBM L1 (56.74), loses to `da_spot`
      (DM on daily MAE p ≈ 2e-12; beats it on 30 % of days). Probabilistic: CRPS
      **43.59 vs 51.94** for `da_spot` (a point forecast's CRPS = its MAE) — the one
      metric where a model wins. Intervals too wide: coverage 50 % 0.576, 90 % 0.935,
      Kupiec rejects both (worst pre-regime: 0.665 / 0.976; post 0.535 / 0.916).
      By regime, rMAE pre 2026-03-04 1.131, post 1.095. **T5 closed; every model
      loses to the spot under the 60-min delays — next is the fresher-lag rebuild.**
- [x] **T6 — Phase 4** ✅ 2026-10-02 (MPC approved by Guillermo; horizon = rest of the
      UTC day, SoC back to 50 % at midnight; scenarios spot / LightGBM / ddnn median /
      ddnn mean / perfect foresight; D6 spec). `epf/battery.py` (`scipy.optimize.milp`,
      binary rules out simultaneous charge/discharge — ~10 % of imbalance quarters are
      negative), `configs/battery.yaml`, `python -m scripts.run_battery` (~7 min incl.
      sweep), `tests/test_battery.py` (non-anticipation: the quarter-k decision is
      unchanged when later forecasts change; foresight ≥ MPC; SoC/cycle limits). Results
      `results/imbalance/battery/` — 273 complete UTC days (27 with missing quarters
      dropped), 1 MW / 2 MWh, 90 % RT, 1 cycle/day, settled on realised prices:
      | scenario | €/day | pre / post 03-04 | vs spot €/day | days better | t-test p | % of foresight |
      |---|---|---|---|---|---|---|
      | spot only | 211.2 | 100.6 / 264.7 | — | — | — | 33.8 |
      | LightGBM | 234.6 | 130.6 / 285.0 | +23.4 | 0.54 | 0.012 | 37.6 |
      | ddnn median | 231.3 | 107.2 / 291.3 | +20.1 | 0.55 | 0.087 | 37.0 |
      | **ddnn mean** | **247.0** | 129.0 / 304.1 | **+35.8** | 0.57 | **0.003** | **39.6** |
      | perfect foresight | 624.3 | 468.1 / 699.9 | — | — | — | 100 |
      The mean beats the median for dispatch (linear payoff), as argued — the
      distribution pays off through its mean. Sweep (`sweep.csv`): ordering holds at
      RT 0.85/0.90/0.95 × 1/2 cycles; at 2 cycles ddnn mean +85 €/day vs spot.
      Not done: CVaR / risk aversion; spike-regime split; spot leg's own forecast error
      (the spot is known at decision time, so none). Original spec: MILP over 96 quarters (D4, D6); optimise on forecast, settle
      on realised (asserted in a test); deterministic-median vs quantile-scenario;
      revenue by regime.
- [ ] **T7 — live job:** third scheduler thread in `run.py` + shared DB-write lock;
      every quarter: Energinet refresh → incremental build → predict. Measure the
      `ddnn` torch-subprocess cost.
- [ ] **T8 — app:** `pages["Balancing"]` (Imbalance price · Dispatch & SoC ·
      Revenue stack); drop the stale "add 15 min" notes in `shell.py`, `Home.py`, §11.6.
- [ ] **T9 — README caveats** (§7: BRP regulation, prequalification,
      efficiency/cycle assumptions next to every number).
- [ ] *Optional* — DB compaction script (rewrite the file; recovers dead space).

### 0.5 Literature recommendation vs this project — evaluated 2026-10-05

Source: `docs/imbalance-forecasting-recommendation.md` (Guillermo's research of existing
imbalance-forecasting implementations: Elia, Nordic TSOs, the academic literature). Each
item checked against the code and, where it mattered, the dev DB (read-only) and the
live Energinet API.

**Three measurements that decide what transfers (dev DB, 53,636 DK1 quarters from 2025-03-19):**

1. **The DK1 imbalance price is a formula of stored columns.** Neutral → spot;
   up → max(spot, mFRR up marginal, aFRR up VWA); down → min(spot, mFRR down marginal,
   aFRR down VWA) reproduces the price **exactly in 98.6 %** of quarters (up 99.8 %,
   down 97.8 %, neutral 100 %), identical pre/post 2026-03-04. Directions: down 58 %,
   up 30 %, neutral 12 %. The price setter: up — mFRR 68 % / aFRR 32 %; down — aFRR
   56 % / mFRR 44 %. ⇒ the recommendation's **two-stage design (direction → component
   prices → formula)** fits DK1 unusually well.
2. **Direction persistence decays fast:** P(dir_q = dir_{q−k}) = 0.72 (k=1), 0.63 (k=2),
   0.54 (k=4); the majority class alone is 0.58. The state features start at lag 4
   (30-min delay at h = 15) — about the majority-class base rate. Freshness is the lever.
3. **Energinet `PowerSystemRightNow`** (free, 1-minute, history from 2018-10-31) is
   ~1–2 min behind real time (09:04 UTC record seen 09:05:39 on 10-05) and carries DK1
   aFRR activation per minute, real-time wind/solar (→ errors of the TSO forecasts we use)
   and every DK1 interconnector flow. Not ingested.
   Also: `mfrr_energy_activation` totals agree with the quarter's direction in **99.8 %**
   of quarters and its `sa_*_eur_mwh` *are* the mFRR marginals (100 % equal) — but the
   totals are first seen ~4–9 min before the quarter **opens** (too late for h = 15) and
   the SA prices ~36–41 min after it opens. The previous quarter's totals *are* out at
   T−15; the config held that delay at 0 (lags from 2). → E1.

| Recommendation | Here | Verdict |
|---|---|---|
| Probabilistic output; CRPS / pinball / coverage | `ddnn_row`; metrics + Kupiec | ✅ done |
| Evaluate on value (replay through the asset) | T6 MPC, settled on realised | ✅ done |
| Benchmarks: persistence + DA/intraday price | `persistence`, `da_spot` | ✅ done (intraday: no free DK1 data) |
| Publication-timestamp discipline | measured delays + `assert_lead_time_admissible` | ✅ done |
| Rolling-origin, daily recalibration | walk-forward, daily refit | ✅ done |
| ~2 h lookback | lags 4–7 + 16, 24, 96, 672 | ✅ consistent |
| Two-stage: regime/direction → price | one-stage | 🟢 E3 (finding 1) |
| Per-minute system data (Tier 3) | — | 🟢 E2 (`PowerSystemRightNow`) |
| RES forecast *errors* as features | TSO forecasts only | 🟢 E2 (real-time − forecast) |
| Cross-zone flows / state (Nordic evidence) | — | 🟢 E4 (DK2 lags); flows with E2 |
| Risk-aware (CVaR) dispatch / trade only above the band | expected value | 🟡 later; intervals still too wide |
| Fallback chain, drift monitoring | — | 🟡 into T7 |
| Output bundle (direction prob., price-setter label) | median/quantiles/mean | 🟡 free with E3; for T8 |
| LSTM / Transformer < 4 h | per-row MLP + JSU | 🔴 not now: cost; the h15 gain is in the inputs; per-row is the leakage-safe design (§0.2 #7) |
| One model per minute within the QH (Elia) | h = 15 | 🔴 n/a: within-quarter nowcasting |
| Intraday trades/order book; LOLP; de-rated margin | — | 🔴 not available for DK1 / GB-only |
| ≥ 1 y calibration **and** ≥ 1 y test | ~10-month test | 🔴 clash with the data: single pricing rule only from 2025-03-19 — state as a limitation |
| "Nordics: gate closure 60 min" | — | ⚪ irrelevant to passive imbalance; h is an operating choice |
| Settlement logic in config | regime flag in config | 🟡 keep the formula in one place, with the 2026-03-04 break |

**Plan (approved 2026-10-05: E1 + E4 now):** T7 paused — E2/E3 change what the live job
fetches. Order E1, E4 → E2 (new source + table, needs approval) → E3 (new model family,
needs approval). **D1 note:** at h = 5 the target quarter's activation totals (99.8 %
direction) would be admissible — an operating question for Guillermo once E1 says
whether pre-delivery values are revised.

- **E1** — `scripts/measure_publication_delay.py` now also logs every value change to
  `<out>.values.csv`, `--revisions` reports pre-open vs final value per field;
  `--poll-sec` / `--datasets`. Poll 2026-10-05 from 09:20 UTC, 4 h, 1-min,
  `MfrrEnergyActivationMarket`: `data/publication_mfrr_1005.csv`. Config
  `configs/dk1_imbalance_features_e1.yaml`: activation delay −15, lags `[1, 2, 3, 4, 5, 96]`.
- **E4** — a `realized` entry may name its `region:` (columns get the `_dk2` suffix;
  test `test_second_region_source_reads_its_own_rows`; suite 136). Config
  `configs/dk1_imbalance_features_e4.yaml`: DK2 price + (satisfied demand, direction),
  delay 30 (DK1's, same Energinet records), lags `[4, 5, 6, 7, 96]`. `_e14.yaml` = both.
- Runs: LightGBM, h60 params (as `lightgbm_h15_s30`), `results/imbalance/lightgbm_h15_{e1,e4,e14}/`
  (~10 min each; `run_evaluation --run-id X` writes `lightgbm_X/` — renamed). 28,457
  common quarters, DM on daily MAE (`compare_runs.py E1=lightgbm_h15_e1 ...`):
  | run | MAE | rMAE | DM vs spot | days beat spot | pre / post 03-04 | spike / rest |
  |---|---|---|---|---|---|---|
  | `da_spot` | 51.99 | 1.000 | — | — | — | 231.0 / 32.1 |
  | LightGBM h15 s30 (baseline) | 50.33 | 0.968 | −2.75, p 0.006 | 0.54 | 0.955 / 0.972 | 211.2 / 32.5 |
  | `ddnn_row` h15 (previous best) | 49.73 | 0.957 | −3.71, p 2e-4 | 0.56 | 0.955 / 0.957 | 210.0 / 31.9 |
  | **E1** (+ activation lag 1) | **46.23** | **0.889** | **−9.18, p 7e-18** | **0.72** | 0.914 / 0.881 | 185.9 / 30.7 |
  | E4 (+ DK2 lags) | 50.56 | 0.973 | −2.24, p 0.026 | 0.55 | 0.954 / 0.979 | 211.8 / 32.6 |
  | E1 + E4 | 46.19 | 0.889 | −9.44, p 1e-18 | 0.72 | 0.906 / 0.883 | 187.6 / 30.5 |
  E1 vs baseline DM −15.5 (p 4e-40); E1 vs `ddnn_row` −10.7 (p 8e-23). **E4 adds nothing**
  (alone +2.05 vs baseline, p 0.041 — slightly worse; E1+E4 vs E1 p 0.81) → drop E4;
  the `region:` key stays (needed for E2's cross-zone work anyway). The gain is mostly in
  the spike quarters (185.9 vs 211.2) — direction persistence at lag 1 (0.72) vs lag 4
  (0.54), finding 2.
  **E1 revision poll ✅** (09:20–13:20 UTC, 1-min, 16 observable quarters):
  `TotalmFRRUp/DownMW` seen before the quarter opened = final value in **16/16** (0
  revisions); first seen 21.4–23.6 min before the quarter closes (6.4 min margin over
  −15). The 75 multi-value entries are all null → value (late first publication of
  offered volumes / SA prices), never a changed value. Consistent with 09-29/09-30.
  Small sample — re-check with a longer poll before going live (T7).

**Approved 2026-10-05 (Guillermo): steps 1–3 — adopt E1, E2, E3.**

- **Step 1 — E1 is the default** (`configs/dk1_imbalance_features.yaml`; the pre-E1
  default kept as `_h15_s30.yaml` / `.parquet`). `ddnn_row` retune on it started 12:20
  (store `results/imbalance/best_params_h15_e1.yaml`, run `ddnn_row_h15_e1`) — **running**.
- **Step 2 — E2, Energinet `PowerSystemRightNow`** (1 min): `EDS_DATASETS` entry →
  table `power_system_rt` (DK1 aFRR, the 6 DK1 borders, DK-wide wind/solar/production;
  `EdsDataset.chunk_months` = 1). Dev DB: **831,870 minutes**, 2025-03-01 → 2026-10-05
  (~4 days missing: Sep-25 ~1, Nov-25 ~3). Delay: first seen **0.22–0.44 min** after the
  minute ends (20-s poll, 19 minutes) → set **2 min**. Features: `realtime:` section
  (`epf/features/imbalance.py: realtime_windows`) — 5/15/60-min means ending at the last
  minute visible at T−h (test: later minutes cannot leak). `configs/dk1_imbalance_features_e2.yaml`
  → 51,443 rows × 117 features (603 quarters dropped for feed gaps). No explicit
  forecast-error feature yet (real-time wind is DK-wide, the TSO forecast DK1-only).
- **Step 3 — E3, `two_stage`** (`epf/models/two_stage.py`, `configs/two_stage.yaml`,
  `tests/test_two_stage.py`): LightGBM regime classifier (price below / at / above the DA
  spot, labelled from the target; at-spot = 20.4 % of quarters) + L1 and L2 spread
  regressors per side; `y_pred_mean` = mixture mean, `y_pred` = weighted median of the
  three atoms. Fixed params, no tuning (first pass). On the E1 artifact.

Forecasts (28,308 common quarters, DM on daily MAE vs `da_spot`):
| run | MAE | rMAE | DM vs spot | beat days | pre / post | spike / rest |
|---|---|---|---|---|---|---|
| LightGBM E1 | 46.26 | 0.890 | −9.02, p 2e-17 | 0.72 | 0.913 / 0.882 | 186.3 / 30.7 |
| **LightGBM E2** | **45.72** | **0.880** | −9.97, p 2e-20 | 0.72 | 0.852 / 0.889 | 186.8 / **30.0** |
| two_stage (median) | 47.67 | 0.917 | −5.45, p 1e-7 | 0.66 | **1.033** / 0.879 | **173.7** / 33.7 |
E2 vs E1: DM −2.96, p 0.003 (MAE 45.58 vs 46.11 on their common quarters). Two-stage:
median loses to E1 on MAE (DM +3.62, p 3e-4) but has the **best spike error** and its
**mean has the lowest RMSE of any model** (112.4 vs E1 114.2) and bias +5.1 (E1 −23.8:
L1 targets the median of a right-skewed price); squared-error DM vs E1 −2.26, p 0.025.
Its weak spot is pre-2026-03-04 (rMAE 1.033): the regime boundary moved with the rule.

Battery (`results/imbalance/battery/`, **244 complete days** — fewer than 273 because
the E2 gaps drop days for every scenario; 1 MW / 2 MWh / 90 % / 1 cycle):
| scenario | €/day | pre / post | vs spot | days better | p |
|---|---|---|---|---|---|
| spot only | 210.1 | 89.3 / 263.8 | — | — | — |
| ddnn mean (s30, previous best) | 246.5 | 116.9 / 304.1 | +36.4 | 0.57 | 0.005 |
| LightGBM E1 | 289.7 | 138.4 / 356.9 | +79.6 | 0.72 | 3e-9 |
| **LightGBM E2** | **296.4** | 144.5 / 363.8 | **+86.2** | **0.73** | **3e-10** |
| two_stage mean | 274.5 | 125.9 / 340.4 | +64.4 | 0.66 | 2e-6 |
| two_stage median | 273.6 | 113.5 / 344.7 | +63.5 | 0.66 | 5e-6 |
| perfect foresight | 617.6 | 447.6 / 693.0 | — | — | — |
Paired: E2 vs E1 +6.6 €/day (p 0.13, not significant); two_stage mean vs E1 −15.2
(p 0.095); E1 vs ddnn mean (s30) +43.2 (p 3e-5). Sweep: at 2 cycles/day E1 edges E2
(405 vs 396 at RT 0.90) — **E2's forecast gain does not reliably reach €.**
**Reading:** E1 (fresher activation) is the big step in both MAE and €; E2 is a small
MAE gain, € not significant; the two-stage structure, untuned, does not beat a
direct LightGBM on E1 — though its spike accuracy and calibrated mean are the right
properties, so a tuned version / E2 inputs / a per-regime quantile grid remain open.

Housekeeping: `run_evaluation --run-id X` writes `<model>_X/` (pass `h15_e2`, not
`lightgbm_h15_e2`). **LightGBM at 22 threads must not share the CPU** — with the `ddnn`
refit (~7 cores) the two-stage run fell from ~25 s to ~9 min per block; it was
restarted at 14 threads (`configs/two_stage.yaml`), E2 ran at 14 via a scratch copy
of the evaluation config (`deterministic: true`; thread count may shift results at
rounding level).


---

## 1. The question: is a load forecaster needed?

**No.** One new forecast target (the imbalance price), zero new auxiliary forecasters.

The reasoning matters more than the answer, because it also tells you what *is* needed.

**The imbalance price is not driven by load. It is driven by system imbalance, and system
imbalance is driven by forecast *error*.** The Danish system is short or long in a given
MTU because realised load and realised wind departed from what was scheduled day-ahead. So
the quantity with predictive power is `forecast − realised`, not `load`.

That distinction kills the load-forecaster idea three times over:

1. **You already inherit the TSO's forecast for free.** `load_forecast_mw_dk1` is in the
   artifact as a *future-known* column, alongside `rf_solar_mw_dk1`,
   `rf_wind_offshore_mw_dk1` and `rf_wind_onshore_mw_dk1`. Building your own load
   forecaster only adds value where it **beats** Energinet's — and the usable signal is
   exactly the difference between the two forecasts. That is a separate research project
   with its own literature, not a prerequisite for this one.
2. **If you ever build one auxiliary forecaster, it should be wind, not load.** DK1 is
   wind-dominated; wind forecast error is the larger driver of its system imbalance, and
   load is comparatively well predicted. Spending the effort on load would be optimising
   the smaller term.
3. **At the horizon this strategy operates on, the imbalance state predicts itself.**
   `ImbalancePrice` on Energi Data Service publishes `SatisfiedDemand` and
   `DominatingDirection` per 15 minutes, free and keyless. System imbalance is strongly
   autocorrelated over 15–60 minutes, so lagged imbalance state is the strongest single
   feature available and it costs one API call.

**What you do still need is the day-ahead price forecaster you already have.** The
`ImbalancePrice` dataset carries `SpotPriceEUR` alongside the imbalance price as its
anchor, and the battery's baseline position is a day-ahead schedule that the imbalance
trade deviates from. The existing model is not replaced — it becomes the day-ahead leg of a
two-leg revenue stack.

> **Optional, not required:** modelling system-imbalance *volume* as an explicit
> intermediate variable and chaining it into the price (a two-stage model). Reduced-form
> direct modelling of the imbalance price is the correct place to start; add the second
> stage only if the direct model plateaus.

---

## 2. Honest scope: what recycles and what does not

The model and evaluation layers recycle almost entirely. The feature layer does not, and
that is where the work is.

| Layer | Reuse | Why |
|---|---|---|
| `epf/data/entsoe.py` | **High** | A report is one params builder + one `ZONE_REPORTS` entry. `contract_MarketAgreement.Type` is already used. |
| `epf/data/database.py` | **High** | Fill-missing upsert, `DATA_TABLES`, schema DDL — a new table is additive, and `CREATE TABLE IF NOT EXISTS` means no migration. |
| `epf/data/fuel.py` | **Pattern only** | The closest analogue for a keyless JSON source; copy its shape for Energinet. |
| `epf/features/feature_view.py` | **Low — needs a sibling** | The spine is `day_ahead_prices WHERE region=… AND EXTRACT(MINUTE…)=0`. Hourly is hardcoded in `_MINUTE0`. |
| `epf/features/build_features.py` | **Medium** | Fills → lags → future-known → calendar → warm-up → no-NaN is resolution-agnostic; the lag *spec* is stated in hours. |
| `epf/features/validation.py` | **Low — needs a new profile** | `assert_no_leakage` encodes the day-ahead gate. A T−h information set is a different rule. |
| `epf/models/*` | **Very high** | `BaseForecaster`, the registry, Berhu, the MI filter and the seasonal param store are all target-agnostic. |
| `epf/evaluation/*` | **Very high** | Walk-forward, metrics, CRPS/pinball/coverage, DM with HLN — all target-agnostic. |
| `app/` | **High** | The Data Manager gains a section; the Forecasts page needs no change. After the §11.6 frontend rework (done 2026-09-23): Balancing is already a market-data page reading `imbalance_prices`/`mfrr_*`/`afrr_*`/`fcr_*`, so the new views are one `pages["Balancing"] = [...]` assignment in `app/Home.py` (spelled out in its docstring), and 15-minute resolution is `"15 min"` in `shell.RESOLUTIONS` plus a branch in `Context.resample`. |

So "recycle most of it" is true — with one honest exception: **the 15-minute feature view
and its leakage profile are new code, not a parameter change.** Budget for that.

---

## 3. Phase 0 — settle the 15-minute question (BLOCKING, ~1 hour)

This is upstream of the whole project *and* of the thesis, so it comes first.

**What was found.** DK1 day-ahead prices moved from `PT60M` to `PT15M` on **2025-10-01**
(EU 15-minute MTU go-live), confirmed two ways:

- ENTSO-E A44 for `10YDK-1--------W`: `PT60M` in 2024-01 / 2025-01 / 2025-09, `PT15M` in
  2025-10 / 2025-12 / 2026-03 / 2026-06. Day-ahead NTC (A61/A01) is `PT15M` now too.
- Energinet froze `Elspotprices` — *"no longer updated … for data after 2025-09-30 see
  DayAheadPrices"* — and the replacement `DayAheadPrices` returns quarter-hourly records.

**Why it is not already visible.** `epf/data/entsoe.py::_resolve_timestamps` maps
`PT15M`/`PT30M`/`PT60M`, so quarter-hourly rows are ingested silently. Then
`feature_view.py` filters them out: `_MINUTE0 = "EXTRACT(MINUTE FROM timestamp_utc) = 0"`
is applied to the spine and to `total_load`, `generation_by_type` and `day_ahead_prices`.
The artifact is consequently clean — all 26,680 timestamps have `minute = 0`, including the
3,934 rows on or after 2025-10-01.

**The consequence.** For every row from 2025-10-01 onward, the surviving `:00` value is the
**first quarter-hour's price, not the hourly average**. Roughly 15 % of the artifact may no
longer mean "the hourly day-ahead price".

**Steps**

1. One read-only query on `day_ahead_prices` for a post-2025-10 window: are there rows with
   `minute != 0`? (Read-only connection — the database stays user-managed.)
2. Decide the target definition, and write the decision into `docs/project_context.md`:
   - **(a) Aggregate to hourly means** — keep the thesis hourly, redefine the target as the
     mean of the four quarters, rebuild. Smallest change; the thesis stays comparable to
     the EPF literature, which is hourly.
   - **(b) Go native 15-minute** — the honest modern target, but it turns every per-day
     model from 24 outputs to 96 and invalidates every scored run.
   - **(c) Split the sample** at 2025-10-01 and state the regime change as a limitation.
3. Whichever you pick, this project wants 15-minute data anyway — imbalance settlement is
   natively 15-minute — so (a) for the thesis and native 15-minute for this project is a
   coherent pair.

> **Decision for Guillermo.** This changes the thesis target, not just the portfolio.
> Nothing below should start before it is settled.

---

## 4. Phase 1 — Energinet ingest (`epf/data/energinet.py`, ~1 day)

A new sibling to `epf/data/fuel.py`, which is the right template: no API key, JSON, tidy
DataFrame out, `database.py` does the ingest.

**API.** `https://api.energidataservice.dk/dataset/<Name>` — no auth, `filter` (JSON),
`sort`, `limit`, `offset`, `start`, `end`. Rate limit **1 request/second**; exceeding it
returns HTTP 429 with a multi-minute cooldown, so throttle deliberately rather than relying
on `urllib3.Retry`. Catalogue metadata: `https://api.energidataservice.dk/meta/dataset`.

**Datasets to ingest** (all verified live, last update 2026-09-10):

| Dataset | Resolution | Why |
|---|---|---|
| **`ImbalancePrice`** | 15 min | The target and its drivers in one row: `ImbalancePriceEUR`, `SpotPriceEUR`, `SatisfiedDemand`, `DominatingDirection`, `aFRRUpMW`, `aFRRVWAUpEUR`, `aFRRDownMW`, `aFRRVWADownEUR`, `mFRRMarginalPriceUp/DownEUR`. |
| `MfrrEnergyActivationMarket` | 15 min | Activation prices/volumes by type; the balancing-energy leg. |
| `mFRRCapacityMarket` (+ `…Extra`) | hourly/daily | Reserve capacity revenue — the second revenue stream. |
| `FcrDK1` | — | FCR capacity prices for DK1. |
| `AfrrEnergyActivation`, `AfrrReservesNordic` | 15 min | aFRR volumes and Nordic capacity clearing. |
| `DayAheadPrices` | 15 min | The post-2025-10 spot series; also an independent cross-check on ENTSO-E A44. |

**Not available anywhere free — do not plan around it.** DK1 *intraday* prices are on
neither platform: ENTSO-E A44 + `contract_MarketAgreement.type=A07` returns an empty
document (HTTP 200, zero points) for DK1, DE_LU, NL and SE3 alike, and the full 700-dataset
Energi Data Service catalogue contains no intraday price series. Nord Pool sells it
(`dataportal-api.nordpoolgroup.com` now returns 401 even for day-ahead). This is precisely
why the project targets imbalance rather than intraday.

**Steps**

1. `epf/data/energinet.py`: `EDS_DATASETS` mapping name → (columns, region column, value
   columns), `download_dataset(name, start, end)`, `download_all(start, end)`. Mirror
   `fuel.py`'s module shape and its `requests.Session` + `Retry` setup, plus a
   `time.sleep` to honour 1 req/s.
2. `database.py`: add DDL for the new tables and extend `DATA_TABLES`. Keep 15-minute
   tables **separate** from the hourly ones — do not mix resolutions in one table. Key them
   `(timestamp_utc, region)` like the existing zone tables.
3. Also add the ENTSO-E balancing report while you are here: A84 + `processType=A16` +
   `controlArea_Domain=<DK1 EIC>` returns ~1,344 points/week at `PT15M`. That is one
   params builder plus one `ZONE_REPORTS` entry. (Note A85 imbalance prices and A83 return
   nothing for DK1 — Energinet is the source for those, not ENTSO-E.)
4. `app/pages/2_Data_Manager.py`: a new download section following the existing
   period-selector + `live_log` + coverage-table pattern.
5. Tests: an offline test per new parser against a captured JSON fixture, in the style of
   `tests/test_fuel.py`.

---

## 5. Phase 2 — 15-minute feature view and artifact (~2–3 days, the real work)

**Steps**

1. **Parameterise the resolution out of `feature_view.py`.** `_MINUTE0` and
   `view_name()`'s `_hourly_` suffix are the two hardcoded spots. Either add a
   `resolution` field to `ViewSpec` or write a sibling builder — a sibling is probably
   cleaner than bending a working day-ahead view.
2. **New spine.** The current spine is hourly day-ahead prices. The imbalance spine is
   `ImbalancePrice` at 15 minutes for the target region.
3. **New config** `configs/dk1_imbalance_features.yaml`, parallel to `dk1_features.yaml`,
   carrying the new target, the new lag sets (in *steps* or minutes, not hours) and the new
   admissibility lists.
4. **Resample the hourly exogenous up to 15 minutes.** Load forecast, RES forecast,
   generation, flows and weather are hourly; forward-fill them onto the quarter-hour grid.
   Fuel stays a daily→15-min forward fill, still lagged-only.
5. **Write a new leakage profile — the piece that cannot be recycled.**
   `assert_no_leakage` encodes one rule: *actuals may only appear lagged*, because the
   day-ahead gate closes at 12:00 on D−1. An imbalance model runs minutes before delivery,
   so its information set is "everything published as of T − h" for a chosen operating lead
   time `h`. Concretely:
   - `h` becomes an explicit config parameter and belongs in the run metadata.
   - The day-ahead spot price is **future-known** here (it is settled long before delivery)
     — the opposite of its status in the day-ahead model.
   - Realised imbalance state, aFRR/mFRR volumes and prices are lagged-only, by at least
     the publication delay, which must be measured rather than assumed.
   - `assert_no_feature_nans` and `assert_index_is_unique` carry over unchanged.
6. **Artifact** `data/features/features_dk1_imbalance_15min.parquet`, built by a
   `--config`-driven script in the style of `scripts/build_features.py`.

---

## 6. Phase 3 — retarget the model layer (~1–2 days, mostly free)

**Steps**

1. Point the existing families at the new artifact. `BaseForecaster`, `@register`, the
   Berhu loss, the MI top-k filter and the seasonal best-params store are all
   target-agnostic and need no change.
2. **Replace the naive benchmark — this is a correctness issue, not cosmetics.**
   `naive_last_week` (t − 168 h) is the right denominator for day-ahead prices and the
   wrong one for imbalance prices, which are near-white at that lag. Register a new
   benchmark — last observed imbalance price (persistence), or the day-ahead spot for the
   same MTU — and say which. **rMAE against the wrong naive is a meaningless number**, and
   it propagates into every figure and the DM comparison.
3. Per-day families go from 24 outputs to 96: `dnn_multi` and `ddnn` widen, `lear`'s
   24-per-hour structure becomes 96-per-quarter or is dropped (LEAR is a day-ahead idiom
   and there is no obligation to carry it here).
4. **`ddnn` is the headline model for this project, not an extra.** Imbalance prices are
   far more volatile and fat-tailed than day-ahead prices, so a point forecast is close to
   useless for dispatch — and for a battery the **quantiles are the decision input**, not a
   diagnostic. CRPS, pinball, 50/90 % coverage and Kupiec are already implemented.
5. Retune: existing `best_params.yaml` entries are for a different target and must not be
   reused. Delete or namespace them by target.

---

## 7. Phase 4 — the battery optimizer (~2 weekends)

**Steps**

1. **MILP over 96 quarter-hours** — state of charge limits, round-trip efficiency, power
   limits, cycle constraints. PuLP or Pyomo with HiGHS, in a **separate repo** importing
   `epf`; no solver dependency in the thesis package.
2. **Two-leg revenue stack**: a day-ahead position from the existing price forecaster, plus
   an imbalance deviation from the new one. This is where the day-ahead work is reused
   rather than discarded.
3. **Three scenarios, optimised on the forecast and settled on realised prices** — the
   split that naive implementations get wrong. `forecasts.parquet` already carries
   `y_true` / `y_pred` / `y_naive` on one index, so the scenarios are three columns.
4. **Stochastic variant from `ddnn`'s `y_q###` grid.** Deterministic MILP on the median
   versus scenario MILP on the quantiles is a genuine research question, and it is the
   payoff for having built a distributional model.
5. **Segment revenue by regime.** `block_regime` (calm vs spike) already exists and is
   recomputed from `forecasts.parquet`.
6. **Map DM significance onto euros** using `epf/evaluation/statistics.py`.

**Write these caveats into the README, prominently:**

- Passive imbalance trading is not a neutral strategy. A BRP deliberately taking imbalance
  positions is regulated and, in some markets, actively discouraged or penalised. State
  that the study is a **market analysis, not an operating proposal**, and do not imply the
  strategy is executable without BRP status and prequalification.
- Reserve markets require prequalification and impose availability obligations that a pure
  price-taker model does not capture.
- Revenue is extremely sensitive to round-trip efficiency and cycle limits. Report both
  assumptions next to every number.

---

## 8. Phase 5 — fold into the live service

Once phases 1–3 exist, the live service from `docs/portfolio-projects.md` §1 gains a second
target for free: the same `predict_day()` plumbing, the same `results/` store, the same
Streamlit analysis page. The publish step is identical. Imbalance data has the advantage of
being **published continuously** rather than once a day, so the monitoring story is richer.

---

## 9. Open decisions

1. **Target definition after the MTU switch** — Phase 0, option (a), (b) or (c). Blocks
   everything, and changes the thesis.
2. **Operating lead time `h`.** The whole admissibility profile hangs on it. 15, 30 or 60
   minutes before delivery are all defensible; pick one, justify it, make it config.
3. **Scope boundary.** Is this a thesis chapter or a portfolio project? A 15-minute target,
   a new market and a new admissibility rule is a chapter's worth of work, not an appendix.
4. **How many revenue streams.** Imbalance only is the clean study. Adding mFRR/FCR
   capacity is more realistic and considerably more modelling.
5. **Whether to check `newtransparency.entsoe.eu` first.** Intraday is absent from the
   legacy ENTSO-E endpoint for *every* zone tested, which suggests it may exist on the new
   platform. Thirty minutes of checking could reopen the intraday option — though the
   imbalance project stands on its own regardless.

---

## 10. Acceptance criteria

- [ ] Phase 0 resolved and the target definition documented in `docs/project_context.md`.
- [ ] Energinet ingest is idempotent (fill-missing upsert) and rate-limit compliant.
- [ ] 15-minute and hourly data live in separate tables; no mixed-resolution table exists.
- [ ] The new leakage profile is tested, with `h` recorded in every run's metadata.
- [ ] A new naive benchmark is registered and rMAE is reported against **it**, not against
      the 168-hour seasonal naive.
- [ ] `ddnn` is scored with CRPS, pinball and 50/90 % coverage on the imbalance target.
- [ ] Battery dispatch is optimised on forecasts and settled on realised prices, asserted
      in a test.
- [ ] Revenue reported for all three scenarios, with efficiency and cycle assumptions
      stated next to the numbers.
- [ ] README carries the regulatory caveats from Phase 4.
