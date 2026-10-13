# Drift experiments (2026-10-13)

Response to the regime drift seen in the live trial (at-spot quarters 36 % in the week
to 2026-10-07 vs 21 % in training). Every run is the served two-stage E2 model,
walk-forward 2025-12-01 -> 2026-10-07 20:15, daily refit; only one setting changes.

| config | change |
|---|---|
| base | none (reproduces the served backtest: MAE 42.83 through 09-27) |
| retune_m | `tuning.period: month` — a fresh per-stage search every month |
| hl30 / hl90 / hl180 | `recency_half_life_days` — exponential training weights |
| w90 / w180 / w270 | `train_window_hours` 2160 / 4320 / 6480 — rolling window |

Run (one store per variant, so a variant never reads another's tuning):

    cp results/imbalance/best_params_h15_e2_ts.yaml /tmp/store_<v>.yaml   # retune_m: start from an empty file
    EPF_PARAM_STORE=/tmp/store_<v>.yaml python -m scripts.run_evaluation \
        --config configs/experiments/drift_1013/<v>.yaml --model two_stage
    python configs/experiments/drift_1013/compare.py
    python -m scripts.run_battery --config configs/experiments/drift_1013/battery.yaml

The original runs read a copy of the E2 artifact with target through 2026-10-07 20:15
(built from `data/database_dev/energy.duckdb`); `test_end` bounds the window, so any
later rebuild of `data/features/features_dk1_imbalance_15min.parquet` covers it.
Threads were 3 per run (4 for retune_m) with all eight in parallel.

Results (MAE all / Sep–Oct 7 / last 28 d; battery €/day vs base 299.2):

| variant | MAE | Sep–Oct 7 | last 28 d | CRPS | battery |
|---|---|---|---|---|---|
| base | 43.14 | 53.17 | 51.87 | 33.43 | — |
| retune_m | 42.76 | 53.08 | 51.75 | 33.21 | +2.4 |
| hl30 | 43.28 | 53.89 | 52.56 | 33.46 | −6.3 |
| hl90 | 42.83 | 53.02 | 51.74 | 33.08 | −5.0 |
| hl180 | 42.85 | 53.10 | 51.90 | 33.12 | −1.3 |
| w90 | 42.74 | 52.81 | 51.80 | 32.69 | −11.7 |
| w180 | 42.59 | 52.55 | 51.26 | 32.65 | +2.2 |
| w270 | 42.73 | 52.22 | 51.16 | 32.99 | −0.7 |

Whole-window MAE gains (~1 %, DM p < 0.05 for all but hl30) come mostly from winter;
on the drift weeks nothing beats base significantly and no battery difference is
significant. Served setup kept.
