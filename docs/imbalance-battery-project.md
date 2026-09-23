# Imbalance-Market Battery Project — plan against the current codebase

_Written 2026-09-10. Companion to `docs/project_context.md` (durable reference) and
`docs/portfolio-projects.md` (portfolio evaluation). Every claim about the current code
points at a real file; every claim about data availability was probed live._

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
