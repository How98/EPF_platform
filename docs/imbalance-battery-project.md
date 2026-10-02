# Imbalance-Market Battery Project — plan against the current codebase

_Written 2026-09-10. Companion to `docs/project_context.md` (durable reference).
(`docs/portfolio-projects.md`, cited below, no longer exists — its "live service" is now
the Railway deployment, `project_context.md` §11.5.) Every claim about the current code
points at a real file; every claim about data availability was probed live._

---

## ▶ RESUME HERE — handoff 2026-10-01 00:15 CEST (all processes stopped)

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
