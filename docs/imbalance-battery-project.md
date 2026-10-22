# Imbalance-Price Forecast + Battery — DK1

_Last updated: 2026-10-22. Companion to `docs/project_context.md` (platform reference,
refactor backlog §11.2, operations checklist §11.3). Literature source:
`docs/imbalance-forecasting-recommendation.md`. Per-key config rationale:
`docs/config-decisions.md`. Superseded session logs live in git history._

---

## ▶ RESUME HERE

> **First action next session (Guillermo's standing instruction):** read `docs/`, give
> him a written status preview, then present the open items — run nothing before he
> approves. Git is manual.

**State (2026-10-14):** live on Railway since 2026-10-13 18:45 UTC (`prod`,
`EPF_ENABLE_IMBALANCE=1`). T1–T8 done: the quarter job serves the tuned two-stage E2
model with fallback E1 → DA spot, logs to the forecasts DB, remaps the quantiles (PIT),
dispatches a simulated battery, and reports drift daily. App pages *Balancing &
battery* (`app/views/imbalance.py`, `app/views/battery.py`) are on `prod`, as are the log
cleanup, the comment cleanup and the forecasts database (decision 5).

**Open:**
1. After the 2026-10-17 deploy: confirm the 22:00 UTC quarter is served by `e2` (no
   nightly fallback) — `project_context.md` §11.3. Other operations checks are closed.
2. **Drift:** the last weeks' regime mix is far from the training sample (at-spot ~36 %
   vs 21 %; 10-14 row `warn: down −26.1 pp; at +12.2 pp; up +13.9 pp`). Drift experiments
   (below) found no variant that helps on the drift weeks → revisit with October's data.
   Exclude from any live evaluation (and read the drift rows' served MAE with care) the
   nightly fallback quarters, local midnight → ~09:30 UTC, every night from 2026-10-13
   until the future-known top-up fix is deployed (see Incidents).
3. Code-quality refactor R1–R7 and the deferred cleanups done (2026-10-17) —
   `project_context.md` §11.2.
4. T9 — README caveats: done (2026-10-17, README § Caveats). Not region-generic yet
   (battery and display TZ are Europe/Copenhagen).
5. Two markets (DA schedule + imbalance, 2026-10-22, §4): backtested, no variant beats
   imbalance-only → closed, battery stays imbalance-only, code reverted (§3 D7).
6. Later: CVaR / risk-aware dispatch (intervals now calibrated after the PIT remap);
   revenue by regime; capacity-market revenue streams (D3 kept imbalance-only).

---

## 1. What is served

**Target:** DK1 imbalance price, 15-min quarters, forecast **h = 15 min** before the
quarter opens. Sample from 2025-03-19 (single pricing rule); 2026-03-04
dominating-direction change is a regime flag.

**Model:** `two_stage` (`epf/models/two_stage.py`, `configs/two_stage.yaml`) on the
**E2** feature set (`configs/dk1_imbalance_features.yaml` →
`features_dk1_imbalance_15min.parquet`), per-stage Optuna-tuned per season (store entry
`two_stage/dk1_imbalance`).
- Stage 1: LightGBM classifier of the regime — price below / at / above the DA spot,
  labelled from the target (|y − spot| ≤ 0.01 is "at").
- Stage 2: per side, LightGBM quantile regressors of the spread at `side_levels`
  (0.5 required) + one L2 regressor.
- **`y_pred` = spot + P(down)·med_down + P(up)·med_up** (probability-weighted medians) —
  the **dispatch input**. Also served: mixture quantile grid (99 levels, PIT-remapped),
  exact mixture median `y_pred_mixmed`, mixture mean, regime probabilities and spreads.
- **Fallback chain:** two-stage E2 → two-stage **E1, untuned** (fixed params;
  `configs/dk1_imbalance_features_e1.yaml`, covers `PowerSystemRightNow` gaps) → DA spot.

**Feature sets:**
- **E1:** realized `imbalance_prices` groups lagged from the measured delays (price +
  mFRR marginals 30 min, state 30 min) + **previous quarter's mFRR activation totals**
  (delay −15; 0 revisions in 48 observed quarters).
- **E2 = E1 +** Energinet `PowerSystemRightNow` (1 min, table `power_system_rt`, delay
  2 min): 5/15/60-min means ending at the last minute visible at T−h (aFRR, the six DK1
  borders, DK wind/solar/production). ~4 days of feed gaps in history → E1 fallback.
- DA spot, load and TSO RES forecasts are future-known (hourly held across quarters).
- Rejected: E4 (DK2 lags, no gain). The `region:` / `table:` keys in `realized` entries
  stay (per-group delays, cross-zone sources).

**Benchmark:** rMAE denominator = **DA spot of the same MTU** (admissible at every h);
persistence reported as a second benchmark.

---

## 2. The live job (T7)

Server side `epf/live/quarter.py` with `serve`, `dispatch`, `drift`, `tables` (in the web
process, holds the DB); model side `epf/live/models.py` (subprocess, never opens DuckDB,
never resident). `scripts/imbalance_update.py` / `imbalance_live.py` are CLI shims.

- **Every quarter + 5 s** (`run._imbalance_scheduler`, `run_quarter`): download the three
  live feeds (trailing 75 min + 60 min ahead; catches up ≤ 7 days after downtime;
  download outside the lock, upsert under `WRITE_LOCK` with a 3-min timeout, else forecast
  from stored data) → build the artifact **tails** (2 days) → predict subprocess (splices
  tails, predicts E2 and E1 → `prediction.parquet`, status `ok` / `no_row` / `error`) →
  fallback chain → log → PIT remap of the served row → battery dispatch → drift check
  (computed once a day). An overrunning quarter skips to the next boundary.
  One quarter ≈ 32 s (30 s is API pacing). WARNING log line on any fallback or idle
  battery.
- **Daily fit 00:35 UTC** (the 23:45 price is out by ~00:30): subprocess `epf.live.models
  fit`, both models on every row before the day with a published target (= the
  backtest's daily block → live reproduces the backtest exactly; `parity` command);
  atomic pickle replace, a failed fit leaves yesterday's model serving; also at boot when
  models are missing/stale and after each quarter while a fit keeps failing. LightGBM
  threads capped by `EPF_IMBALANCE_THREADS` (default 4; container `cpu_count` is the
  host's). Writes `<model>.json` with training-sample regime shares and the `tol` that
  defines them, for the drift check (which applies the same rule, `epf.models.regimes`;
  a record without `tol` counts as no record).
- **Tables (forecasts DB):** `fc.imbalance_forecasts` (rows `e2`, `e1`, `served`;
  fill-missing upsert → first issue kept; realised price joined, never stored;
  seeded with the backtests as status `backtest` via `--seed-backtest`),
  `fc.imbalance_pit_map` (one τ′ map per model per day from the model's own 60 previous
  days, ≥ 14 days else raw grid; used from 00:35 UTC; served row only, `y_pred` never
  remapped), `fc.battery_dispatch` (one row per quarter; a decided quarter is never
  recomputed; no row = idle), `fc.imbalance_drift` (one row per day over the previous 7:
  regime shares vs training, warn > 10 pp; served MAE vs backtest 42.85, warn > 1.25×;
  PIT coverage; report only).
- **Battery (`epf/battery.py`, `configs/battery.yaml`):** MILP MPC (`scipy.optimize.milp`,
  binary prevents simultaneous charge/discharge), 1 MW / 2 MWh, 90 % RT, ≤ 1 cycle/day.
  Each quarter plans on [served y_pred, DA spot for the rest of the **local delivery
  day**] from the day's last committed state; soc0 + full budget at **local midnight**.
  Settled on realised imbalance prices; revenue = 0.25 h × net MW × price, computed when
  read.
- **Memory/CPU (Railway, 8 vCPU / 8 GB):** web process ~400 MB between quarters; fit
  ~1.3 GB transient; daily job + quarters concurrently peak 3.85 GB, CPU ≤ 2.3.

---

## 3. Decisions (Guillermo) that bind

- **D1** h = 15 min, state delay 30 (2026-10-02). h = 5 not pursued (wants margin).
- **D2** backtest first, then live. **D3** imbalance revenue only. **D4** optimizer in
  `epf/battery.py` with `scipy.optimize.milp` (no new dependency). **D5** rMAE vs DA spot,
  persistence second. **D6** 1 MW / 2 MWh / 90 % / 1 cycle, all config + sweep.
- **L1** (not Berhu) for this target, via `model_overrides` in
  `configs/evaluation_imbalance.yaml`.
- **Served = tuned two-stage E2, weighted rule for dispatch, PIT-remapped quantiles**
  (2026-10-06). E2 default input set; E1 fallback **untuned** (tuning gave nothing,
  2026-10-07). `ddnn_row` **retired** (2026-10-07; code/config/tests kept).
- **Battery day = local delivery day** (2026-10-07, option B): the UTC day's last
  quarters have no published spot in the morning; using yesterday's spot as a proxy
  (option A) rejected as an invented input. All battery € figures restated.
- Live design (2026-10-07): fit daily, predict per quarter from saved models; ≤ 3 min DB
  lock wait; forecast log in DuckDB written by the parent; log seeded from backtests;
  the server builds only tails, the subprocess splices (the full rewrite left ~500 MB
  resident in the web process).
- **Autumn DST** (2026-10-14): Energinet publishes no `PowerSystemRightNow` for the
  repeated hour → E1 serves those 7 quarters (2026-10-25 00:30–02:00 UTC). No bridge.
- **D7 battery stays imbalance-only** (2026-10-22): the two-market variant (§4) was
  measured and reverted; results kept in `results/imbalance/battery_20261022_two_market/`.
- Drift response (2026-10-13): keep the served setup; the `recency_half_life_days` and
  `tuning.period: month` switches exist in `two_stage` (off) for a revisit.

---

## 4. Key results

All backtests 2025-12-01 → 2026-10-07 walk-forward, daily refit; DM on daily MAE.

**Forecasts (~28,300 common quarters):**

| run | MAE | rMAE | notes |
|---|---|---|---|
| DA spot | 51.98 | 1.000 | benchmark |
| LightGBM h15 (pre-E1) | 50.35 | 0.969 | first model to beat spot (p 0.007) |
| `ddnn_row` h15 | 49.72 | 0.957 | CRPS 38.87; retired |
| LightGBM E1 | 46.25 | 0.890 | |
| LightGBM E2 | 45.72 | 0.880 | |
| two-stage E1 grid weighted (fallback) | 43.45 | 0.836 | CRPS 33.68 → PIT 33.44 |
| **two-stage E2 tuned weighted (served)** | **42.85** | **0.825** | vs LGBM E1 DM −12.1 |
| two-stage E2 tuned mixmed | 42.15 | 0.811 | best MAE, unstable in € |

Probabilistic, served (raw → PIT remap): CRPS 33.29 → **32.92**; PIT coverage 50 % 0.556
→ **0.498**, 90 % 0.926 → **0.895**. Closed-interval coverage overstates: y = spot
exactly in 22.6 % of quarters — use the randomised-PIT coverage.

**Battery, local delivery days (245 days, `results/imbalance/battery/`):**

| scenario | €/day | vs spot | days > spot |
|---|---|---|---|
| spot only | 208.3 | — | — |
| ddnn mean (s30) | 235.6 | +27.3 | 0.56 |
| LightGBM E1 | 274.2 | +65.9 | 0.72 |
| LightGBM E2 | 285.6 | +77.3 | 0.72 |
| two-stage E1 grid weighted (fallback) | 278.4 | +70.0 | 0.80 |
| **two-stage E2 tuned weighted (served)** | **297.2** | **+88.9** (p 3e-12) | 0.78 |
| two-stage E2 tuned mixmed | 290.9 | +82.5 | 0.75 |
| perfect foresight | 608.5 | | |

Paired: served − LightGBM E1 **+23.0 €/day (p 0.001)**; served − E1 fallback +18.8
(p 0.002) — the fallback costs ~19 €/day while active. Sweep: ordering holds at RT
0.85–0.95 and 2 cycles/day.

**Drift experiments (2026-10-13, `configs/experiments/drift_1013/README.md`):**
whole-window MAE ~1 % better with 180-day recency weighting (43.14 → 42.59) or monthly
retuning (42.76), mostly in winter; nothing significant on the drift weeks, no
significant € difference.

**Two markets, DA schedule + imbalance deviations (2026-10-22,
`results/imbalance/battery_20261022_two_market/`, 243 days — the LEAR backtest ends
2026-09-25):** stage 1 plans a DA schedule x on the DA forecast (LEAR `lear_h2026`,
ramp-split to quarters) or on the realised spot (perfect DA), settled at the spot;
stage 2 is the served MPC kept within `cap` MW of x, p − x settled at the imbalance
price. Revenue = p·imb + x·(spot − imb): without a cap the dispatch is the
imbalance-only one and x a pure spread bet (E1: +6.5 ± 181 €/day on LEAR).
Implementation (reverted, not in git): `plan()` took per-quarter bounds lo ≤ d − c ≤ hi,
`mpc_day` passed x[k:] ± cap; stage 1 was `plan` over the whole day on the DA forecast.

| scenario (served E2 imbalance forecast) | €/day | vs imbalance-only | CVaR 5 % €/day | worst day |
|---|---|---|---|---|
| imbalance only (served) | 296.9 | — | −19.0 | −402 |
| DA LEAR, cap 0 (DA only) | 196.2 | −100.6 (p 1e-14) | +8.9 | −18 |
| DA LEAR, cap 0.25 | 223.4 | −73.5 | −9.9 | −262 |
| DA LEAR, cap 0.5 | 250.1 | −46.8 | −50.1 | −604 |
| DA LEAR, cap 1 | 296.7 | −0.2 (p 0.99) | −190.2 | −1301 |
| DA LEAR, no cap | 303.4 | +6.5 (p 0.58) | −130.5 | −1301 |
| perfect DA, cap 0 / no cap | 223.2 / 312.4 | −73.7 / +15.5 (p 0.22) | | 20 / −1539 |

Reading: no DA variant beats imbalance-only significantly; each 0.25 MW of cap
buys ~+27 €/day of imbalance overlay on top of DA-only. Only DA-only has a better
tail than imbalance-only, at −100 €/day; the capped mixes are worse on both mean
and tail. The DA forecast itself costs ~27 €/day against perfect DA. Sweep (η 0.85–0.95 × 1–2
cycles): the ordering holds; at 2 cycles DA-only falls further behind (230 vs 414 at
η 0.90) and LEAR no-cap stays within +11–18 €/day of imbalance-only.

**Live trial (local, 2026-10-07) and first live night:** live = backtest exactly
(parity 0 over all forecast columns on several days); a rebuilt-afterwards artifact
gives identical forecasts (no input revised); spring DST, autumn DST, feed gaps and the
midnight rollover simulated.

---

## 5. Findings worth keeping

- **The DK1 imbalance price is a formula of stored columns:** neutral → spot; up →
  max(spot, mFRR up marginal, aFRR up VWA); down → min(spot, mFRR down marginal, aFRR
  down VWA) — exact in **98.6 %** of quarters. Directions: down 58 %, up 30 %, neutral
  12 %. → the two-stage design.
- **Direction persistence decays fast:** P(dir_q = dir_{q−k}) 0.72 (k=1), 0.63 (k=2),
  0.54 (k=4); majority class 0.58. Freshness is the lever (E1's gain is in the spike
  quarters).
- Classifier accuracy ~0.66, well calibrated, barely above "previous quarter's
  activation direction" (0.65); the at-spot regime is never predicted confidently.
  57 % of the MAE comes from the 36 % of quarters with the wrong regime; with a perfect
  regime the same spreads give MAE ~31.
- **The mixture mean is the worst dispatch input:** the up-side L2 regressor overshoots
  (avg 139 vs true conditional mean 93). A median is robust to the tail; the "mean for a
  linear payoff" argument fails when the mean is miscalibrated.
- **Publication delays (Energinet, minutes after quarter close, upper bounds):** price +
  mFRR marginals median 24.6, max 28.4; state (satisfied demand, direction, aFRR)
  median 9.7, max 24.2; mFRR activation totals ~20 min **before** the quarter opens
  (SA prices ~36–41 min after it opens); `PowerSystemRightNow` 1–2 min behind real time.
  Tool: `scripts/measure_publication_delay.py` (`--revisions`, `--poll-sec`,
  `--datasets`).
- No free DK1 intraday prices anywhere (ENTSO-E A44/A07 empty, Energi Data Service has
  none, Nord Pool paid) — the reason the project targets imbalance.
- The imbalance price is driven by system imbalance (forecast **error**), not load: no
  auxiliary load forecaster is needed; if one is ever built, wind first.
- Up-side winter two-stage params are aggressive (lr 0.22 on ~490 validation rows) — watch.

---

## 6. Incidents

- **Every night since launch (2026-10-13 → fix), local midnight → 09:30 UTC:** e2 and
  e1 both `no_row`, served = DA spot (~46 quarters/night). Cause: the TSO wind/solar
  forecast (`day_ahead_solar_wind`, future-known in both feature sets) for tomorrow is
  published after the 09:00 UTC daily job, and the afternoon top-up fetched only prices;
  the quarter's row was dropped for a NaN `rf_*` until the next morning's download.
  The 2026-10-13/14 loss (49 quarters), first put down to the volume swap's missing DK1
  prices, is this same mechanism. Fix: `refresh_future_known` tops up every
  `future_known` table and retries hourly until tomorrow is covered. Backtests and the
  local parity run could not see it (artifacts built from complete data).
- **Non-reproducible PIT map (found 2026-10-17):** the calibration query had no
  `ORDER BY`, so the seeded randomised PIT drew on rows in DuckDB's arbitrary join order;
  the same day's map (and the drift PIT coverage) differed run to run at noise level.
  Fixed by ordering on the timestamp.
- ENTSO-E token reached the Railway logs via urllib3 retry warnings → pool logger at
  ERROR, token masked (rotate the token).
- A CPU-starved fit stretched 15 s → 30 min and every quarter fell back to spot → thread
  cap.
- `run_predict` once imported the model registry into the web process → pinned by
  `test_server_side_never_imports_the_model_stack`.
- DuckDB `.df()` returns TIMESTAMPTZ in the session time zone → count UTC days explicitly.
- `build_imbalance_frame(since=…)` off the quarter grid returned 0 rows → `since` floored.

---

## 7. Commands

Run from the project root, app closed; dev data via `EPF_DB_PATH=data/database_dev/energy.duckdb`.

```
# backtest
EPF_PARAM_STORE=<store.yaml> ./venv/bin/python -m scripts.run_evaluation \
    --config configs/evaluation_imbalance.yaml --model <m> --artifact <parquet> --run-id <id>
# writes results/imbalance/<model>_<id>/ (pass h15_e2, not lightgbm_h15_e2)
./venv/bin/python -m scripts.build_imbalance_features --config <yaml> [--tail-days N]
./venv/bin/python -m scripts.run_battery
./venv/bin/python -m scripts.recalibrate_quantiles <run>
./venv/bin/python results/imbalance/compare_runs.py label=run_dir ...
# live pieces
python -m scripts.imbalance_update [--seed-backtest]
python -m scripts.imbalance_live fit|predict --target ...|parity --day ...
```

LightGBM at 22 threads must not share the CPU with another run (blocks fall from ~25 s
to ~9 min). Stop a run: `pgrep -f scripts.run_evaluation` + `kill <pid>`. The session
scratchpad is wiped between days — keep anything durable in `data/` or `results/`.

---

## 8. README caveats (T9, in the README since 2026-10-17)

- Passive imbalance trading is not a neutral strategy: a BRP deliberately taking
  imbalance positions is regulated and may be penalised. This is a **market analysis,
  not an operating proposal**; not executable without BRP status and prequalification.
- Reserve markets need prequalification and impose availability obligations a
  price-taker model does not capture.
- Revenue is very sensitive to round-trip efficiency and cycle limits — state both next
  to every number.
- Backtest caveats: ~10-month test window (single pricing rule only from 2025-03-19);
  E1 revision evidence rests on 48 observed quarters; one state quarter was published
  later than the 30-min delay assumes.
