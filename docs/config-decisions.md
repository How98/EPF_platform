# Config decisions — why each value is what it is

The configs under `configs/` carry values and, at most, a unit or meaning. The reasons
behind the values live here, one section per config, so they can be looked up without
reading the session logs. Dated detail and the experiments behind each decision are in
`docs/imbalance-battery-project.md` (imbalance/battery) and `docs/project_context.md`
(day-ahead models); "Source" points there.

Moved out of the configs on 2026-10-14. When a value changes, update its row here.

---

## dk1_imbalance_features

`configs/dk1_imbalance_features.yaml` is the served input set (E2). Variants share its
keys and differ only as their header says.

| Key | Value | Why | Source |
|---|---|---|---|
| `start` | 2025-03-19 | Single imbalance pricing rule from this date; ~18 months of history. | decided 2026-09-15 |
| `lead_time_min` (h) | 15 | Lead-time sweep 15 / 30 / 60 (`_h30`, `_h60`): only h = 15 beats the DA spot (LightGBM rMAE 0.969, DM p 0.0074). | Guillermo, 2026-10-02 |
| `regime_breaks.regime_dd_satisfied_demand` | 2026-03-04 | From this date the dominating direction follows satisfied demand. | battery doc §0 |
| `realized.*.publication_delay_min` (method) | — | T2 measurement 2026-09-29 14:08–18:07 UTC, 16 quarters, 5-min poll: minutes after the quarter **closes** to the first non-null sighting. The max (an upper bound) rounded up to the next 5 min. | battery doc, T2 |
| `realized.*.lags_q` (pattern) | first 4 admissible, 16, 24, 96, 672 | The first four admissible quarters, then 4 h and 6 h back, the same quarter yesterday (96) and last week (672). | T4 |
| `realized.imbalance_price.publication_delay_min` | 30 | Price and mFRR marginal prices: max 28.2 min. | T2 |
| `realized.imbalance_state.publication_delay_min` | 30 | First measured max 13.2 min (set 15); the 09-30 re-poll saw one quarter 18–24 min late, so 30. Lags now start at 4, like the price. The d15 artifact is kept as `features_dk1_imbalance_15min_h15_state_d15.parquet`. | Guillermo, 2026-10-02 |
| `realized.mfrr_energy_activation.publication_delay_min` | −15 (E1) | First seen 16.5–23 min before the quarter **closes** in both polls (09-29 max −16.5, 09-30 max −18.0), so at h = 15 the previous quarter (lag 1) is out. Provisional on the value-revision poll (`data/publication_mfrr_1005.csv`, `--revisions`): the DB holds the final value. Before E1 it was held at 0 (= final at close) rather than negative, since a pre-delivery value may be revised. E1: LightGBM rMAE 0.889. | Guillermo, 2026-10-05 |
| `future_known` | DA price, load forecast, TSO RES forecast | Published day-ahead, so admissible at the quarter for any h below ~12 h. The DA spot is future-known here, the opposite of its role in the DA model. The TSO RES forecasts (dropped from the DA model, option A 2026-09-21) are out by 18:00 CET on d−1. | battery doc §0 |
| `realtime.power_system_rt` (E2) | 5/15/60-min windows, delay 2 | Energinet PowerSystemRightNow, 1-minute state. Delay: first seen 0.22–0.44 min after the minute ends (20-s poll, 19 minutes, 2026-10-05 10:26–10:45 UTC), rounded up with margin for the label convention (minute start vs end). Adopted as the default. | Guillermo, 2026-10-06 |
| `realtime` scope | levels only | Real-time level only, no explicit forecast error: the TSO RES forecast is DK1-only, the real-time wind DK-wide. Add a DK2 forecast if an error feature is wanted. | 2026-10-05 |

Variants:
- `_e1`: the default before E2 (2026-10-05 → 10-06); the live fallback (E1 model) when `power_system_rt` has a gap.
- `_h15_s30`: the default before E1 (activation delay 0, lags from 2), kept for comparison.
- `_e4`: `_h15_s30` + DK2 price/state lags. DK2 is in the Nordic synchronous area with the same mFRR market; same Energinet records as DK1, so DK1's delays are assumed (battery doc §0.5).
- `_e14`: E1 + E4.
- `_h30`, `_h60`: the lead-time sweep (state delay 15 at the time; lags shifted to stay admissible). Superseded by h = 15.

## evaluation_imbalance

| Key | Value | Why | Source |
|---|---|---|---|
| `walk_forward.train_start` | 2025-03-26 | The artifact starts here: single pricing rule from 03-19 + one week of lags. | T5 |
| `walk_forward.test_start` | 2025-12-01 | ≥ 8 months of training at the first block, and the window spans both sides of the 2026-03-04 dominating-direction change. | T5 |
| `artifact.region` | `dk1_imbalance` | Keys the best-params store: imbalance tunings never mix with the day-ahead `dk1` entries. | T5 |
| `artifact.benchmark` | `da_spot` | rMAE denominator: the DA spot of the same quarter. Persistence and da_spot are also reported as their own runs. | D5 |
| `model_overrides` (loss) | L1 | The price sits exactly at spot in ~22 % of quarters with fat-tailed deviations; Berhu's quadratic branch pulled forecasts to the mean. Backtest h = 60, 2025-12-01 → 2026-09-27, LightGBM MAE: Berhu 81.22, L1 56.74 (da_spot 51.94). | decided 2026-09-29 |
| `model.name` | `two_stage` | The served model: two_stage tuned per stage on the E2 artifact. `y_pred` (probability-weighted medians) is the dispatch input; the quantile grid is served after the rolling PIT remap (`scripts/recalibrate_quantiles.py`). | Guillermo, 2026-10-06 |
| per-row only | — | `dnn_multi` / `ddnn` are per-day: their one-vector-per-day input lets the day's first quarter see lags published later (`orchestrate.PER_DAY_FAMILIES`). | 2026-09-29 |

## two_stage

| Key | Value | Why | Source |
|---|---|---|---|
| model | E3 | Regime classifier (below / at / above spot) + spread regressors per side, recombined around the DA spot. | 2026-10-05 |
| `y_pred` rule | probability-weighted medians | MAE 43.4 vs 47.6 for the three-atom median it replaced: the atom pick was all-or-nothing between regimes. | 2026-10-05 |
| `recency_half_life_days`, `tuning.period: month` | off | Drift-response switches (exponential recency weights; a search per month). Measured 2026-10-13: ~1 % whole-window MAE gain, none significant on the drift weeks; kept off (`configs/experiments/drift_1013/README.md`). | 2026-10-13 |
| `spot_col` / `tol` | `da_price_eur_mwh` / 0.01 | The regime boundary: the price equals the spot in ~20 % of quarters. | E3 |
| `side_levels` | 7 levels | Option E: more than the median gives the mixture's quantile grid (CRPS / coverage) and its exact median `y_pred_mixmed`. 7 levels cost ~3.4× `[0.5]`. | 2026-10-05 |
| `tuning` | per stage, 50 trials, 10 % tail | Step 3b: tuned per stage (classifier on multi_logloss, spread models on median pinball), search space = `lightgbm.yaml`'s. Without `tuning` the model is the fixed-param version of 2026-10-05. | Guillermo, 2026-10-06 |
| `num_threads` | 22 | Drop to 14 if a ddnn refit shares the CPU (~7 cores): LightGBM collapses when oversubscribed. On Railway `EPF_IMBALANCE_THREADS` caps it (default 4). | 2026-10-06 / 10-13 |

## ddnn_row

Built because the per-day `ddnn` is inadmissible on a target issued h minutes before
each quarter (see evaluation_imbalance). Guillermo, 2026-09-29.

| Key | Value | Deviation from Marcjasz et al. 2023 and why | Source |
|---|---|---|---|
| `min_tail` | 0.1 | Paper: softplus + 1e-6. The 10-05 retune on E1 crashed at block 111 (2026-03-21): delta → 0 made the median sinh(−γ/δ) overflow. Likely cause: the price equals the spot in ~20 % of quarters, and a continuous density fitted to that point mass turns ever more peaked with heavier tails. 0.1 still allows very heavy tails with every quantile finite. Day-ahead ddnn unchanged. | Guillermo, 2026-10-05 |
| `tuning.n_trials` | 50 | Paper/ddnn: 100. A per-row trial trains on ~50k rows instead of ~1k days; halved to keep a season's search ~1 h. | 2026-09-29 |
| `search_space.batch_size` | 256–2048 | Paper fixes 32 *days* (32 × 24 targets per step); per row a comparable step is ~1k quarters, searched like dnn's per-row range. | 2026-09-29 |
| `feature_filter.top_k` | null | ~90 inputs on the imbalance artifact: no MI filter needed. | |

## battery

| Key | Value | Why | Source |
|---|---|---|---|
| `battery.*` | 1 MW / 2 MWh, η 0.90, 1 cycle/day, SoC0 0.5 | The D6 spec. | D6 |
| MPC horizon | rest of the local delivery day | Plans on the forecast for the next quarter and the DA spot after it, commits one quarter; SoC back to `soc0` at the day's end. Decided 2026-10-02 on the UTC day; moved to the local delivery day 2026-10-07, because the UTC day's last 4–8 quarters had no published spot before ~11 UTC (a look-ahead in the backtest). Live: option B, state carried in `battery_dispatch`. | Guillermo, 2026-10-02 / 10-07 |
| `scenarios` | — | Runs at h = 15, state delay 30. E1: + mFRR activation lag 1; E2: + 1-minute real-time windows; E3 two-stage: quantile-grid run on E1, median-only on E2 (2026-10-05). 3a quantile grid on E2, 3b tuned per stage, 3c rolling recalibration (60 d) (2026-10-06). | battery doc |
| `sweep` | η {0.85, 0.90, 0.95} × cycles {1, 2} | The D6 sensitivity. | D6 |
| no DA position | imbalance only (D3) | A DA schedule + capped imbalance deviations was backtested 2026-10-22 and beat imbalance-only in no variant; the code was reverted. | Guillermo, 2026-10-22 |

## operational

| Key | Value | Why | Source |
|---|---|---|---|
| `model` | `lear` + residual | The default daily model: cheapest to refit, and needs no torch. DDNN runs beside it (`EPF_DAILY_MODELS`). | project_context §11.5 |
| trailing settled days | 1 | Load-bearing: `run_evaluation` raises with no scorable block. They also give the dashboard live accuracy. Each extra day is one more refit on the server. | §11.5 |

## lear

| Key | Value | Why | Source |
|---|---|---|---|
| `alpha_selection.l1_ratio` | 0.75 | Heavier-L1 elastic net that beat pure LASSO and Ridge across markets in Uniejewski et al. 2016; the L2 part stabilises the correlated `wx_fc_*`/`wx_act_*` and lag-family groups. 1.0 = the reference two-stage LASSO (LARS + IC, then a coordinate-descent refit). | thesis |
| `feature_handling.one_hot_columns` | day_of_week, month | Lago §4.2 uses 7 day-of-week dummies; month added for seasonality. `iso_week` stays an integer to bound dimensionality. | thesis |
| `scaler.scope` | per_hour | 24 scalers, each fit only on its hour's rows. | thesis |

## day-ahead model families

`lightgbm`, `xgboost`, `dnn`, `dnn_multi` share these choices.

| Key | Value | Why | Source |
|---|---|---|---|
| tuning cadence | once per season | No fixed block schedule: a season with no best-params entry is searched once and reused. Delete the entry to force a retune. | thesis |
| search spaces | Marcjasz et al. 2023 §4.2 | LightGBM's grid; XGBoost uses the analogues (eta, min_child_weight, colsample_bytree, subsample, reg_alpha/lambda). XGBoost is LightGBM's twin for the marginal-gain study. | thesis |
| loss | Berhu | Self-calibrating reverse Huber: captures spike magnitude where MAE did not. `best_params` entries tuned under MAE are reused until deleted. | project_context §7 |
| `feature_filter` | MI top-k, 250 (300 per-day) | Kapoor & Wichitaksorn 2023: at ~550 columns regularisation alone is not enough for nonlinear families (LEAR keeps all, LASSO self-selects). Ranked on the training slice only, recomputed at season changes. Fewer inputs also cut the search cost. | thesis |
| `always_keep: fuel_*` | protected | TTF gas + EUA carbon, canonical EPF drivers. The MI ranking is recomputed per season; unprotected they could be kept in one season and dropped in the next, breaking cross-model parity on the shared artifact. | thesis |
| dnn `dropout_rate` | ≤ 0.5 | Lago allows 1.0; > 0.5 dropout in EPF collapses gradient flow and wastes trials (Marcjasz et al. 2023). | thesis |
| dnn `batch_size` | 256–2048 | Was ≤ 768; per-row training has ~50k rows vs ~2k days. | thesis |
| dnn `activation` | relu, elu, selu, tanh | Lago also has sigmoid (vanishing gradients, rarely picked) and prelu (extra params, ~10 % slower per epoch, no shown EPF benefit). | thesis |
| dnn_multi input | curated Lago set | `per_hour_columns` = every day-ahead-admissible driver (price lags D−1..D−7, lagged load, RES and load forecasts at the hour, weather forecasts at the hour): ~87 base → ~2,088 widened columns, so p ≫ n on a few hundred days; the MI filter (vs the daily mean price) trims it. New zone → edit the globs. | thesis |
| dnn_multi `n_layers` | 2–4 | The widened weather/neighbour input: a bit deeper (Lago DNN). | thesis |
| `fuel_*` per day | not widened | Daily closes forward-filled across the day: widening ×24 adds ~140 near-identical columns; once per day matches how the paper feeds them. They are lagged-only (lag 24/48/168): day-ahead admissible. The EUA series starts ~2021-10, which caps the artifact's start. Globs in `per_day_columns` work since 2026-08-05. | thesis |
| threads | 22 | Of 24 on the dev machine (9900X), headroom for the OS. | |

## ddnn

Marcjasz, Narajewski, Weron & Ziel (2023), https://doi.org/10.1016/j.eneco.2023.106843.

| Key | Value | Deviation from the paper and why | Source |
|---|---|---|---|
| `distribution` | jsu | The paper's best model; `normal` is its simpler variant, a sanity baseline that cannot skew. | thesis |
| `n_percentiles` | 99 | Reproduces the paper's CRPS approximation and carries its 50 % and 90 % intervals. | thesis |
| `tuning.n_trials` | 100 | Paper: 2,048 trials per recalibration batch (13 batches), infeasible here; the platform searches once per season. | thesis |
| `feature_filter` | MI top-k 300 | Paper: 14 binary feature-group switches inside the search. The shared MI filter is used instead. | thesis |
| `ensemble` | qEns of 4 | The paper combines 4 models; quantile averaging implemented, pEns (mixture) is the upgrade path in `DDNNForecaster._combine`. | thesis |
| inputs | 14 groups | Covers all of the paper's input groups this artifact carries: price lags, load and RES forecasts, weather, neighbours, calendar, fuel + EUA. | thesis |

## dk1_features

The day-ahead artifact. The rule behind most rows: a value enters tomorrow's row only
if it is published when the daily job runs; anything else is NaN at the trailing edge
and the no-NaN gate deletes exactly the rows the forecast needs (it "works" only in
backtests, where history is complete).

| Key | Value | Why | Source |
|---|---|---|---|
| `view.load_forecast_zones` | 6 zones | GB and SE4 excluded: weak coupling to DK1. | thesis |
| `view.res_forecast_zones` | no NO2 | NO2 publishes no RES forecast. | thesis |
| `view.flow_neighbors` | no GB | Viking Link is only live from Dec 2023. | thesis |
| `view.sched_neighbors` | DK2, DE_LU | NL/NO2 dropped: > 50 % null publication gaps. | thesis |
| `view.ntc_neighbors` | none | DK1 NTC coverage ~24 %. | thesis |
| `view.price_zones` | off | Lagged neighbour prices measured 2026-09-24: no gain for LEAR (MAE −0.2 %, DM p 0.83); left out (Guillermo's call). Enabling also needs the columns in `lag_pools.price` + `actuals_lagged_only: "price_eur_mwh_*"`. | 2026-09-24 |
| `view.wx_fc_fallback_actuals` | true | Before ~2022 there is no archived weather forecast; `wx_fc_*` takes the ERA5 value as a "perfect forecast" proxy so training can start 2020. Supersedes the earlier no-fallback choice. | user decision 2026-07-10 |
| `start` | 2021-01-01 | Needs ENTSO-E + weather actuals from 2020 in the DB; rows before real coverage die at the no-NaN gate. In practice the EUA series (~2021-10) caps the start. | thesis |
| `end` | unset | The daily rebuild must reach the unpriced future hours of the spine; a pinned date truncates them and the operational forecast has nothing to predict. | §11.5 |
| `lag_pools.price.lags_h` | 24, 48, 72, 168 | The standard LEAR lag set. Tomorrow's T−24h is today's price, cleared at yesterday's auction, so 24 is admissible. | thesis |
| `lag_pools.load.lags_h`, `lag_pools.gen.lags_h` | 48, 168 | Realised actuals: tomorrow's T−24h is today, still publishing when the job fires; 48 is the first fully settled lag. | thesis |
| `lag_pools.flow.lags_h` | 72 | ENTSO-E publishes physical flows ~36–48 h late (measured 2026-09-20: dense only through 09-18 23:00). 72 survives the delay plus a weekend. Keep a single lag: adding 48 back reintroduces a NaN column at the trailing edge. | 2026-09-20 |
| `lag_pools.exog.lags_h` | 24, 48, 168 | Lago §4.2 D−1/D−7, extended with D−2. | thesis |
| `lag_pools.res.lags_h` | 48, 168 | TSOs may publish wind/solar forecasts until 18:00 CET on d−1 (EU 543/2013), six hours after the gate, and Energinet uses the slack: on 2026-09-21 09:30 UTC there was no DK1 forecast for 09-22 at all. lag 24 is still incomplete at run time. | 2026-09-21 |
| `lag_pools.exog.columns` | DK1, DE_LU, NO2 load forecasts | The strongest neighbours only; lagging the weaker ones adds noise. | thesis |
| `wx_act_*` not lagged | — | ERA5 (Open-Meteo archive) runs ~5 days behind real time: its lags are NaN for the newest days. It stays in `actuals_lagged_only` as a leakage guard and feeds the pre-2022 fallback. | thesis |
| `fuel_*` lags | 24, 48, 168 | Lagged-only: a trading day's close settles after the gate. lag 24 is a ~half-day-optimistic proxy for "yesterday's settle"; drop to [48, 168] if strict admissibility matters. Kept for wx_act parity. | ponytail note |
| `future_known`: no `rf_*` | — | TSO RES forecasts publish after the gate, so every tomorrow row lacked them and the no-NaN gate dropped the whole day. Tomorrow's wind and solar enter through `wx_fc_*`. `rf_*` in `actuals_lagged_only` fails the build if they are put back at-hour. | Guillermo, option A, 2026-09-21 |
| `lag_pools.res.columns` | DK1 + DE_LU | The six columns lagged before; the DK2/NL/SE3 ones were only ever at-hour, so they left with option A. | 2026-09-21 |
| `future_known`: no cross-border | — | Scheduled flows / NTC: publication gaps wipe out training rows at the no-NaN gate. | thesis |
| `lag_pools.gen.columns` | per zone | DK1: the volume sources that move price. DE_LU: volume + marginal-cost types (gas/coal, nuclear pre-2023). NO2: hydro reservoir drives export pressure into DK1. Structural near-zeros and sparse columns pruned (Lago §4.2). | thesis |
| `fill_strategies` | ffill ≤ 168 h | Multi-week publication gaps are never fabricated (Lago §3.4). Fills bridge interior gaps only. | thesis |
| `fuel_*` `trailing_hours` | 96 | The only series allowed past its last real value: a settlement price is a step function (Friday's close prevails all weekend). 96 h covers a Monday run before Monday's close reaching Tuesday off Friday's settle (95 h). A holiday Monday needs 120: raise it if the freshness report names `fuel_*` over a long closure. | 2026-09-15 |
