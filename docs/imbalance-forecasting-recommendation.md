# Recommended Architecture for Imbalance-Market Forecasting in European Energy Markets

Full implementation recommendation, grounded in the peer-reviewed literature on European imbalance price forecasting and the best-documented production deployments (Elia/Belgium, Nordic TSO platforms, a Norwegian producer's trading platform).

## 0. Design principles

Three findings drive the whole design:

1. **Two-stage beats one-stage.** Predict the system imbalance / balancing regime first, then map regime to price. This is the pattern in the most successful academic work (Dumas et al.'s Markov transition matrix for Belgium [4]; the Romanian sign-then-price pipeline with Random Forest sign classification at ROC-AUC > 0.82 [10]; Plakas et al. in Greece) and exactly how Elia industrialized its production System Imbalance Forecast feeding the Imbalance Price Forecast [1][14][15].
2. **Model class depends on horizon.** Probabilistic deep learning (encoder-decoder LSTM, Transformer) wins under ~4 hours; gradient-boosted trees on tabular features, with a LASSO/LEAR baseline you must beat, wins at day-ahead horizons [2][5][6].
3. **Output probabilistic, evaluate on profit.** Most modern work outputs full distributions (evaluated with CRPS, pinball loss, Winkler score), and the 2026 review explicitly argues forecasts should be judged by downstream trading value, not accuracy alone [1].

## 1. Reference architecture (four layers)

### Layer 0: Data platform

| Stream | Source | Granularity | Use |
| --- | --- | --- | --- |
| System imbalance (SI), 1-min imbalance price | TSO open data | 1 min | Core state signal for very-short horizon |
| Settlement imbalance prices | TSO | 15 min (30 min in GB) | Target variable |
| aFRR / mFRR activations, capacity and energy prices | TSO / PICASSO / MARI platforms | 1-15 min | Price-component reconstruction, scarcity signal |
| Day-ahead prices (SDAC) | Nord Pool / EPEX | Hourly | Anchor and benchmark feature |
| Intraday continuous (SIDC) trades and order book | Exchange (paid feed) | Tick | Most underused high-value signal [9] |
| Intraday auctions IDA1/IDA2/IDA3 | Exchange | QH/H | Position signals |
| Wind/solar/load forecasts + past forecast errors | TSO, met providers | 15 min - H | Exogenous drivers |
| Cross-border flows, interconnector schedules | ENTSO-E | 15-60 min | Zonal coupling |
| Scarcity indicators (LOLP, de-rated margin where published) | TSO (GB) | Daily/H | Regime features |
| Weather reforecasts | Met providers | 15 min | Feature and error engineering |

Storage: time-series or columnar store (Parquet + DuckDB/ClickHouse is sufficient). Event-driven ingestion for 1-min TSO pushes, batch for day-ahead. Every stream versioned with its publication timestamp to prevent look-ahead leakage.

### Layer 1: System imbalance / regime forecaster

- **Target:** SI in MW for the ongoing and next quarter hours, plus a classification head for regime (short / long / deadband).
- **Architecture:** one model per minute of the quarter hour (Elia trains 15 separate models, one per minute, instead of a single model, and reports this materially improves accuracy), each producing a point forecast and an interval-probability head [15][16].
- **Model class:** gradient-boosted trees as production baseline; LSTM/Transformer as challenger for the 2-4 h regime trajectory [2].
- **Update cadence:** inference every minute; monthly retraining with daily incremental refresh.

### Layer 2: Imbalance price forecaster

Two modes, selected per market design:

- **Hybrid formula-based mode** (preferred where the TSO publishes price components, e.g. Belgium, Nordics): reconstruct the imbalance price from its formula with forecasted inputs: aFRR component, mFRR component, cap, floor, deadband, alpha. This is Elia's production IPF design: forecast each component, then apply IP = alpha + max(floor, aFRR, mFRR) if forecast short, min(cap, aFRR, mFRR) if forecast long, with a deadband when |SI forecast| < 25 MW [17]. Replace purely formulaic component estimates with ML predictors one component at a time (Elia is doing exactly this with the aFRR component, reporting better accuracy and less overfitting) [14].
- **Data-driven mode** (dual-price markets or unpublished components): probabilistic deep learning, encoder-decoder LSTM or attention-based Transformer, outputting full predictive distributions conditioned on the regime forecast [2][3].

**Output artifacts:** point forecast, quantiles (p10/p25/p50/p75/p90), direction probability, dominant price-driver label (aFRR/mFRR/cap/floor/deadband), confidence indicator. Elia publishes exactly this bundle; it is the right contract for downstream consumers [14].

### Layer 3: Evaluation and backtesting

- Accuracy: CRPS, pinball loss, Winkler score, PICP/PINAW for probabilistic outputs; MAE/RMSE for point forecasts.
- Mandatory naive benchmarks: persistence (last observed imbalance price) and the day-ahead/intraday price as the imbalance forecast. Narajewski's German result is the caution: sophisticated models barely beat the intraday price index on accuracy in liquid markets, so the edge must show up in coverage, tails and value [7].
- Value: replay forecasts through the actual asset strategy (battery dispatch, wind portfolio repositioning) and report operating profit. Browell & Gilbert showed trading strategies on probabilistic imbalance forecasts raised revenue up to 2% risk-neutral and 5% risk-constrained in GB [9].

### Layer 4: Decision layer

- Flexible assets: the probabilistic forecast feeds a risk-aware optimization (robust or stochastic MPC), the Bottieau pattern: expected-utility dispatch under VaR/CVaR constraints on imbalance exposure [2].
- Pure trading: a decision rule on (forecast direction probability, forecast price spread vs intraday, quantile width). Trade out only when the spread exceeds the uncertainty band; otherwise hold.

## 2. Feature set (priority tiers)

**Tier 1 (day one):** lagged imbalance prices; lagged SI / net regulation volume; day-ahead price; intraday auction results and continuous trades near gate closure.

**Tier 2 (proven differentiators):** aFRR/mFRR activation state and prices (min/avg/max capacity and energy prices, as used in the German study [7]); wind and solar forecasts plus the past errors of those forecasts; load and residual load; interconnector flows and schedules; LOLP and de-rated margins where published. In the GB XGBoost model, net imbalance volume carried 28.6% of feature importance, LOLP 27.5%, month 14.0%, de-rated margin 8.9%: scarcity and imbalance-volume features dominate, not price lags [5].

**Tier 3 (the edge):** per-minute system data (SI and 1-min prices), flagged by the 2026 review as the biggest untapped source for within-quarter-hour forecasting, decisive for battery trading; cross-border balancing-platform flows (PICASSO/MARI); intraday order-book depth [1].

Lookback: ~2 h of history is the documented optimum (Bottieau found 2 h; Ganesh & Bunn 2.5 h); longer lookbacks mostly add noise [1].

## 3. Model selection by horizon

| Horizon | Recommended model | Output | Evidence |
| --- | --- | --- | --- |
| 0-15 min (within-QH) | Per-minute models on 1-min SI data; hybrid formula + ML | Point + interval | Elia production [14]; Pavirani et al. MCTS improved published-price accuracy 12.8-20.4% [13] |
| 15 min-4 h | Encoder-decoder LSTM or Transformer, probabilistic | Distribution | Bottieau et al. 2020/2022, both beat state of the art in Belgium [2][3] |
| 4-12 h | GBT ensemble + regime classifier two-step | Point + quantiles | Romanian sign+price pipeline [10]; Greece GB+Markov |
| Day-ahead | LEAR/LASSO baseline, then GBT challenger | Point + quantiles | LEAR beat deep learning in Ireland [6]; XGBoost won in GB [5] |
| Volume (any horizon) | GBT with cross-zone features | Point + intervals | Nordic evidence: market data alone fails; lagged volumes plus cross-zone total imbalance are needed [8][11] |

## 4. Training and validation protocol

- Calibration window: minimum 1 year of data; longer helps but trade off against training time [1].
- Test set: at least a full year, to eliminate seasonal bias; avoid the 2-month test windows common in the literature.
- Recalibration: daily incremental for DL models if compute allows, else weekly; monthly full retraining (Elia cadence) [15].
- Rolling-origin cross-validation only; strict publication-timestamp discipline to prevent leakage.
- Gate every model against persistence and the intraday-price benchmark; if it does not beat them on value, ship the naive model.

## 5. Deployment and MLOps

- Inference every minute aligned to TSO publication cycles; latency budget of a few seconds per model call.
- Fallback chain: ML forecast -> formula-based forecast -> previous quarter-hour realized price. Never publish or act on a stale model.
- Monitoring: per-driver error decomposition (Elia tracks the error standard deviation per price component; production figures: aFRR 48, cap 33, deadband 54, floor 24, mFRR 42 EUR/MWh), drift detection on regime frequencies and price-tail behavior, automatic retrain triggers [17].
- Human-in-the-loop for traders: the Norwegian production case (Antire's digital twin for a major Norwegian producer) deliberately keeps ML as decision support with interpretable outputs, not autonomous execution [18].

## 6. Per-market adaptation

| Market | Settlement | Price system | Gate closure | Adaptation |
| --- | --- | --- | --- | --- |
| Belgium | 15 min | Single | 0 min | Hybrid formula mode; per-minute TSO publications exist to consume [14] |
| Germany | 15 min | Single | 5 min | Data-driven mode; strong intraday auction features |
| Netherlands | 15 min | Dual | 0 min | Two price models (MIP/MDP); direction forecast is the key output |
| Nordics | 15 min | Single | 60 min | Cross-zone flows and mFRR EAM state mandatory; market-data-only models fail [8] |
| Great Britain | 30 min | Single | 15 min | LOLP/de-rated-margin features; GBT |
| France / Italy / Iberia | 15 min | Dual | 0-60 min | Dual-price handling; Italy's 60 min gate closure makes longer-horizon models matter more |

The configurable part of the architecture is the regime-to-price mapping layer; the SI forecaster and feature platform are shared across markets.

## 7. Known pitfalls

- Do not transfer day-ahead model assumptions to balancing markets; the Irish study shows these markets are fundamentally different constructs [6].
- Do not rely on TSO renewables forecasts as-is; their accuracy is poor, so always add realized forecast errors as features [1].
- Beware self-influence: if your asset is large, your own reaction affects the price (Pavirani et al. model participant response explicitly) [13].
- Regulatory change breaks models: Finland's June 2024 aFRR-market introduction and the Nordic 15-min ISP both forced settlement-model rewrites; keep settlement logic in configuration, not code [19].

## References

[1] Verstraeten, A., Mascarenhas, M.M., Kazmi, H. (2026). "A review of imbalance price forecasting algorithms in Europe: algorithms, metrics and the way forward." arXiv:2605.17054.
[2] Bottieau, J., Hubert, L., De Grève, Z., Vallée, F., Toubeau, J.-F. (2020). "Very-Short-Term Probabilistic Forecasting for a Risk-Aware Participation in the Single Price Imbalance Settlement." IEEE Transactions on Power Systems 35(2). DOI: 10.1109/TPWRS.2019.2940756.
[3] Bottieau, J., Wang, Y., De Grève, Z., Vallée, F., Toubeau, J.-F. (2022). "Interpretable Transformer Model for Capturing Regime Switching Effects of Real-Time Electricity Prices." IEEE Transactions on Power Systems. DOI: 10.1109/TPWRS.2022.3195970.
[4] Dumas, J., Boukas, I., de Villena, M.M., Mathieu, S., Cornélusse, B. (2019). "Probabilistic Forecasting of Imbalance Prices in the Belgian Context." 16th International Conference on the European Energy Market (EEM). DOI: 10.1109/EEM.2019.8916375.
[5] Lucas, A., Pegios, K., Kotsakis, E., Clarke, D. (2020). "Price Forecasting for the Balancing Energy Market Using Machine-Learning Regression." Energies 13(20):5420. DOI: 10.3390/en13205420.
[6] O'Connor, C., Collins, J., Prestwich, S., Visentin, A. (2024). "Electricity Price Forecasting in the Irish Balancing Market." Energy Strategy Reviews. DOI: 10.1016/j.esr.2024.101436.
[7] Narajewski, M. (2022). "Probabilistic Forecasting of German Electricity Imbalance Prices." Energies 15(14):4976. DOI: 10.3390/en15144976.
[8] Backe, S., Riemer-Sørensen, S., Bordvik, D.A., Tiwari, S., Andresen, C. (2023). "Predictions of prices and volumes in the Nordic balancing markets for electricity." EEM 2023. DOI: 10.1109/EEM58374.2023.10161961.
[9] Browell, J., Gilbert, C. (2022). "Predicting Electricity Imbalance Prices and Volumes: Capabilities and Opportunities." Energies 15(10):3645. DOI: 10.3390/en15103645.
[10] Bâra, A., Oprea, S., Ciurea, C. (2023). "Improving the Strategies of the Market Players Using an AI-Powered Price Forecast for Electricity Market." Technological and Economic Development of Economy. DOI: 10.3846/tede.2023.20251.
[11] Austnes, P.F., Riemer-Sørensen, S., Bordvik, D.A., Andresen, C. (2024). "Balancing the Norwegian regulated power market anno 2016 to 2022." Energy Strategy Reviews. DOI: 10.1016/j.esr.2024.101331.
[12] Makri, E., Koskinas, I., Tsolakis, A., Ioannidis, D., Tzovaras, D. (2021). "Short Term Net Imbalance Volume Forecasting Through Machine and Deep Learning: A UK Case Study." AIAI 2021. DOI: 10.1007/978-3-030-79157-5_31.
[13] Pavirani, F., Van Gompel, J., Karimi Madahi, S.S., Claessens, B., Develder, C. (2024). "Predicting and Publishing Accurate Imbalance Prices Using Monte Carlo Tree Search." Applied Energy / arXiv:2411.04011.
[14] Elia. "Imbalance prices forecasts" (production publication on TraXes). https://www.elia.be/en/grid-data/balancing/imbalance-prices-forecasts
[15] Elia. "Documentation of the methodology used for the system imbalance forecast publications" (2022). https://www.elia.be/-/media/project/elia/elia-site/grid-data/balancing/20220929_documentation-of-the-methodology-used-for-the-system-imbalance-forecasts.pdf
[16] Elia. "System Imbalance forecast and its publication to stakeholders" (2021 study report). https://www.elia.be/-/media/project/elia/elia-site/public-consultations/2021/20211221_final-report_system-imbalance-forecast-and-evaluation-of-its-publication_20210831.pdf
[17] Elia. "Imbalance price forecast" webinar deck (2026). https://www.elia.be/-/media/project/elia/elia-site/grid-data/balancing/imbalance-prices-forecasts/20260224_ip-forecast-webinar_vshare.pdf
[18] Antire. "Predicting power market imbalances with AI" (Norwegian producer digital-twin case study). https://antire.com/en/customer-stories/predicting-power-market-imbalances-with-ai
[19] Fingrid. "Shadow operation of the new Nordic mFRR energy activation market" (2024). https://www.fingrid.fi/globalassets/dokumentit/fi/tiedotteet/sahkomarkkinat/2024/mfrr-energiamarkkinawebinaari-20241007---shadow-operation.pdf
