# European Day-Ahead Market Forecasting: Models, Pipelines, and Feature Selection

A consolidated reference on the most successful model implementations for forecasting day-ahead electricity prices in European markets, including their architectures, data pipelines, and strategies for handling high-dimensional feature spaces.

***

## 1. Successful Model Implementations

### 1.1 Two-Step Time-Varying Regression + ARMA/Holt-Winters

A two-step methodology for forecasting electricity spot prices, with focus on the impact of predicted system load and wind power generation. <source id="-9sqqGCjVqqzMatRE2myq" title="10.1109/TSTE.2012.2212731" sourceType="external" order="6" />​

**Architecture:**

* **Step 1:** Nonparametric, time-varying regression model (conditional parametric) that jointly maps predicted hourly load and wind power production to the corresponding spot price. The function is approximated using polynomials fitted at a number of distinct fitting points (24 equidistant per dimension, yielding 576 total fitting points). Parameters are estimated using recursive and robust weighted least squares with a tri-cube kernel for local weighting. <source id="2x9sv-GXa-" passageId="cbf1a1b" title="Forecasting Electricity Spot Prices Accounting for Wind Power Predictions" sourceType="library" sourceId="knff21sevznal3coejnrja71" order="14" />
* **Step 2:** Time-series models applied to residuals to account for autocorrelation and seasonal dynamics. Two superior candidates: a seasonal AR model (RLS-AR) with robust adaptively estimated parameters, and a double seasonal additive Holt-Winters model with both daily (24h) and weekly (168h) seasonal cycles. <source id="35aac01" passageId="35aac01" title="Forecasting Electricity Spot Prices Accounting for Wind Power Predictions" sourceType="library" sourceId="knff21sevznal3coejnrja71" order="14" />

**Data Pipeline:**

* **Data sources:** Hourly observed area prices from Energinet.dk (Danish TSO), load forecasts from Nord Pool, wind power production forecasts from statistically based wind power prediction software. <source id="3d78787" passageId="3d78787" title="Forecasting Electricity Spot Prices Accounting for Wind Power Predictions" sourceType="library" sourceId="knff21sevznal3coejnrja71" order="14" />
* **Market:** Western Danish price area (DK-1) of Nord Pool's Elspot market, covering 2010-2011. <source id="51a9381" passageId="51a9381" title="Forecasting Electricity Spot Prices Accounting for Wind Power Predictions" sourceType="library" sourceId="knff21sevznal3coejnrja71" order="14" />
* **Explanatory variables:** Forecasted wind power production and forecasted system load, entered individually (not as a ratio). No past demand included since actual load forecasts were available. <source id="492e1de" passageId="492e1de" title="Forecasting Electricity Spot Prices Accounting for Wind Power Predictions" sourceType="library" sourceId="knff21sevznal3coejnrja71" order="14" />
* **Adaptive estimation:** Forgetting factor of 0.9877 translates to about 3.5 days of effective memory. Huber influence function for robustness against price spikes. <source id="df83877" passageId="df83877" sourceType="library" />
* **Tuning parameters:** Optimized via quasi-Newton BFGS method to minimize day-ahead RMSE. Training period: November 2008 through December 2009 (14 months). <source id="31f4b8e" passageId="31f4b8e" sourceType="library" />
* **Key results:** Out-of-sample RMSE of 35.05 DKK/MWh with wind power and load forecasts (recursive and robust), compared to 86.17 DKK/MWh for time-invariant models without recursive estimation. <source id="d2b195c" passageId="d2b195c" title="Forecasting Electricity Spot Prices Accounting for Wind Power Predictions" sourceType="library" sourceId="knff21sevznal3coejnrja71" order="14" />

### 1.2 LEAR (Lasso Estimated AutoRegressive) with Greedy Market Integration

The LEAR model has become the de facto benchmark for European DAM forecasting. It uses Lasso regularization to handle high-dimensional feature sets simultaneously with parameter estimation.

**Architecture:**

* Linear regression model estimated with LASSO (L1 penalty) for automated variable selection and shrinkage. The LASSO adds a penalty term proportional to the sum of absolute coefficient values, encouraging sparsity. <source id="jvJwI9W6ZpLHtfudn0uMV" title="10.1016/j.apenergy.2023.121446" sourceType="external" order="1" />
* Extended with a **Greedy Algorithm** for selecting European market features: starting from domestic-only features, iteratively adds the country whose features most improve out-of-sample performance. <source id="6ACgACw0Ufw8J2adCA3WL" title="10.1109/access.2021.3108629" sourceType="external" order="5" />

**Data Pipeline:**

* **Data sources:** Open-source data from the ENTSO-E Transparency Platform exclusively. Cross-border flow data, DAM prices, and load forecasts from multiple European bidding zones. <source id="PB2LZ-Zd_AvIgaefwQjPA" title="10.1109/access.2021.3108629" sourceType="external" order="5" />
* **Feature design:** fARX-type variables including lagged prices, lagged loads, hourly dummies, and features from candidate European countries (prices and loads from neighboring zones). <source id="S0d-QIDNojN2k_tMRiglv" title="10.1109/access.2021.3108629" sourceType="external" order="5" />
* **Market:** Dutch DAM as case study. Candidate countries selected through cross-border flow analysis, LASSO-estimated ARX importance, and Random Forest importance. <source id="L8Jh7S0nAeJ_fkmhbSn3P" title="10.1109/access.2021.3108629" sourceType="external" order="5" />
* **Regularization:** Penalty factors (lambda, rho) optimized on validation set. LASSO's strong regularization enforces sparsity even when all features are included. <source id="5HN2GK0lZ6Wn2F4wHCxij" title="10.1109/access.2021.3108629" sourceType="external" order="5" />
* **Key results:** Best LEAR model with features from 5 countries (GB, DK, NO, FR, DE) improved MAE by 3.1% and rMAE by 3.85% over domestic-only features. <source id="DUtKNiRp2cUDLhb1l3otC" title="10.1109/access.2021.3108629" sourceType="external" order="5" />

### 1.3 Elastic Nets with Automated Variable Selection

Elastic nets combine L1 (LASSO) and L2 (Ridge) penalties, handling both feature selection and correlated predictor groups.

**Architecture:**

* Nine variants of three parsimonious autoregressive model structures with exogenous variables (ARX), combined with five classes of selection and shrinkage procedures: single-step elimination, stepwise regression, ridge regression, LASSO, and three elastic nets (alpha = 0.25, 0.50, 0.75). <source id="E9uFd1EU2CZBj-Oj40Pl9" title="10.3390/en9080621" sourceType="external" order="12" />
* The elastic net with alpha = 0.75 (heavier L1 weighting) consistently outperformed pure LASSO and Ridge across all markets. <source id="BHESWG2-Q-c-eMKnKPrhB" title="10.3390/en9080621" sourceType="external" order="12" />

**Data Pipeline:**

* **Markets:** Three distinct power markets: GEFCom2014 (hourly LMP with system and zonal load forecasts), Nord Pool (hourly system prices with consumption and wind prognosis for Nordic countries), and UK/N2EX (hourly system prices only, pure price models). <source id="gDuNiv9XDMSyVgZIxHgsb" title="10.3390/en9080621" sourceType="external" order="12" />
* **Data preprocessing:** Logarithmic transformation of prices to stabilize variance. Handling of daylight saving time changes (averaging doubled hours, interpolating missing values). Missing consumption figures substituted by arithmetic average of neighboring values. <source id="LEqwdl54Qmiy8UotORooK" title="10.3390/en9080621" sourceType="external" order="12" />
* **Training scheme:** Estimation period (365 days), validation period (91 days / 13 full weeks for lambda selection), and out-of-sample test period (623-728 days). Lambda selected per model using grid of 34 exponentially decreasing values, minimizing weekly-weighted MAE. <source id="G9U4OVFV13ocU5uvDE2Ug" title="10.3390/en9080621" sourceType="external" order="12" />
* **Key results:** Elastic nets brought significant accuracy gains over commonly-used EPF models. The LASSO feature selection generally obtained the best performance, followed by MI. <source id="c8l1zSRgNPCChRYG9-scd" title="10.3390/en9080621" sourceType="external" order="12" />

### 1.4 Bayesian VAR with Exogenous Variables

**Architecture:**

* Comparison of univariate vs. multivariate models, frequentist vs. Bayesian autoregressive and vector autoregressive specifications, for hourly day-ahead electricity prices with and without renewable energy sources. <source id="d9gNLzvQ9rytRg-cv23k1" title="10.48550/arxiv.1801.01093" sourceType="external" order="13" />
* Bayesian VAR specifications with exogenous variables dominate other multivariate and univariate specifications in terms of both point and density forecasting. <source id="vYx3xAc5WUjxJUA-KW8_p" title="10.48550/arxiv.1801.01093" sourceType="external" order="13" />

**Data Pipeline:**

* **Markets:** Four main European markets: Germany, Denmark, Italy, and Spain, characterized by different levels of renewable energy power generation. <source id="T7ghm-ijx84wQhKCfSw1K" title="10.48550/arxiv.1801.01093" sourceType="external" order="13" />
* **Key insight:** The Bayesian framework naturally regularizes through prior specification, avoiding overfitting in high-dimensional multivariate settings where parameters grow quadratically with lags and variables. <source id="QpGmmk5Ap6faTBRGrR4F5" title="10.48550/arxiv.1801.01093" sourceType="external" order="13" />

### 1.5 Multi-layer Gated Recurrent Units (GRU)

**Architecture:**

* Three-layered GRU recurrent neural network with reset gates and update gates. The update gate defines how much of the previous memory to keep; the reset gate determines how to combine new input with previous memory. <source id="HZ4FYy2QDs10mvQWyjCM3" title="10.3390/en11051255" sourceType="external" order="9" />
* GRUs outperformed all other neural network structures (ANN, CNN, LSTM) and state-of-the-art statistical techniques in a statistically significant manner. <source id="GqJY_VcQO7s3Wps5qEc0a" title="10.3390/en11051255" sourceType="external" order="9" />

**Data Pipeline:**

* **Data sources:** Turkish Day-Ahead Market (EPIAS) hourly day-ahead prices, forecast Demand/Supply (D/S) from market maker, temperature from Turkish State Meteorological Service (81 city-based hourly temperatures, consumption-weighted), realized D/S, and balancing market prices. <source id="EZsVYhxyDmnTpBUl8zwsB" title="10.3390/en11051255" sourceType="external" order="9" />
* **Feature engineering:** Lagged price values selected via auto-correlation and partial auto-correlation functions (lags 1, 23, 24, 48, 72, 168, 336 hours). Exogenous variables: forecast D/S, temperature, 24th lags of realized D/S and balancing market price. <source id="zAJlJkN4ckv53JPXARc_7" title="10.3390/en11051255" sourceType="external" order="9" />
* **Training:** Three-year rolling window (January 2013 - December 2015 for training, 2016 for testing). Batch size of three years, learning rate 0.001, momentum 0.90. ReLU activation for feedforward layers, Tanh for recurrent layers. <source id="N8ndk0DQyMhq0kL2fsn18" title="10.3390/en11051255" sourceType="external" order="9" />
* **Key finding:** Endogenous variables (lagged prices) are the most important. Addition of 1st and 48th lagged values to 24th and 168th lags significantly reduces MAE. Exogenous variables show smaller marginal effects unless lagged versions are included. <source id="7oolUBY5bC8i2H3u-mgBb" title="10.3390/en11051255" sourceType="external" order="9" />

### 1.6 Deep Recurrent Neural Network (DRNN)

**Architecture:**

* Deep RNN with multiple hidden layers, where each layer learns features hierarchically. Input, output, and hidden states process sequential data through cyclic connections that preserve temporal information. The unfolding graph shows vertical direction for layers (lower to higher) and horizontal for time steps. <source id="3IGd-5IumPIdi93UTiPFi" title="10.1049/iet-stg.2019.0258" sourceType="external" order="4" />

**Data Pipeline:**

* **Data sources:** ISO New England (LMP prices, load profile), weather data (dry bulb and dew point temperature, weighted from 8 weather stations), Henry Hub natural gas spot prices from EIA (daily converted to hourly). <source id="xIWZl-6Vu_CQhahIkIRYi" title="10.1049/iet-stg.2019.0258" sourceType="external" order="4" />
* **Preprocessing:** All datasets normalized to hourly intervals. Split into training, validation, and testing subsets. <source id="jFNKI8X9nwllrJm3nxK3c" title="10.1049/iet-stg.2019.0258" sourceType="external" order="4" />
* **Hyperparameters:** Input sequence size = 24 (one day), output sequence size = 24, training and validation batch size = one week. Optimal number of hidden layers and units determined by grid search with same-size constraint across layers. RMSProp optimizer. <source id="KQadAJ5wRLqDepuG-fIcC" title="10.1049/iet-stg.2019.0258" sourceType="external" order="4" />
* **Key results:** DRNN outperformed single SVM by 29.71% and hybrid SVM network by 21.04% in MAPE. <source id="dqRN-tBqC5ePfWSkv6BHa" title="10.1049/iet-stg.2019.0258" sourceType="external" order="4" />

### 1.7 PCA Forecast Averaging

**Architecture:**

* Principal Component Analysis applied to a panel of 673 point forecasts (same model, different calibration windows ranging from 56 to 728 days). PCA extracts common factors that represent weighted combinations of forecasts. <source id="2D3RZcu13rSFAWpm-arhb" title="10.3390/en13143530" sourceType="external" order="10" />

**Data Pipeline:**

* **Market:** German day-ahead and intraday (ID3) electricity prices. <source id="r8DBSaASLYLsYUlqInKIY" title="10.3390/en13143530" sourceType="external" order="10" />
* **Calibration:** Panel of 673 forecasts normalized across the window size dimension. First 728 days for initial model calibration, 182 days for averaging method calibration, 778 days for out-of-sample evaluation. <source id="jA6bJxDUPTPirGQJoAagR" title="10.3390/en13143530" sourceType="external" order="10" />
* **Factor selection:** Either fixed (PCA(1) to PCA(4)) or dynamically selected via BIC information criterion. PCA(1) using only one factor was the best among specifications. <source id="ZS2eh96CtVNN4jHwEpiiG" title="10.3390/en13143530" sourceType="external" order="10" />
* **Key results:** PCA averaging reduced MAE by nearly 4% relative to the best single calibration window for day-ahead prices. The standardization step is critical: it balances the influence of short vs. long calibration windows. <source id="sLaqhH4ITGbfRSN1vKsvL" title="10.3390/en13143530" sourceType="external" order="10" />

### 1.8 STL + Prophet Hybrid

**Architecture:**

* Seasonal-Trend Decomposition using LOESS (STL) decomposes the time series into trend, seasonality, and residual components. Facebook Prophet models the trend component while incorporating calendar effects. <source id="Egla9Ol_E_nKiIthMx5Ou" title="10.3390/en16031371" sourceType="external" order="11" />

**Data Pipeline:**

* **Market:** Italian electricity spot prices. <source id="Z-9TmvoyselM-gN8yRfJw" title="10.3390/en16031371" sourceType="external" order="11" />
* **STL parameters:** Length of trend smoother (LTS) = 21, length of seasonal smoother (LSS) = 21 or 41. Lower LTS values attenuated peaks too aggressively. <source id="KCdPifI9a-YIStEkNwzNW" title="10.3390/en16031371" sourceType="external" order="11" />
* **Key results:** 18% reduction in MAPE compared to baseline models. MSE of 4705.48 and RMSE of 68.60 with optimal STL parameters. <source id="57STDVl1YulznePGNJ--X" title="10.3390/en16031371" sourceType="external" order="11" />

***

## 2. Data Pipelines Summary

### 2.1 Data Ingestion

Primary sources across implementations:

* **ENTSO-E Transparency Platform** for cross-border flows, system load, and generation data across European markets. <source id="rbQRWFxrs0e2YNnb1Y4yH" title="10.1109/access.2021.3108629" sourceType="external" order="5" />
* **Nord Pool** for Nordic electricity prices, consumption prognosis, and wind prognosis. <source id="LNfIcCGDhqawu2xKQBmS6" title="10.3390/en9080621" sourceType="external" order="12" />
* **TSOs** like Energinet.dk (Denmark) for observed area prices. <source id="e84214f" passageId="e84214f" title="Forecasting Electricity Spot Prices Accounting for Wind Power Predictions" sourceType="library" sourceId="knff21sevznal3coejnrja71" order="14" />
* **Market operators** like EPIAS (Turkey), ISO New England, EIA for fuel prices. <source id="p72RL0QMwN75FiLN5pft5" title="10.3390/en11051255" sourceType="external" order="9" /> <source id="oN04nSZxj5gg3TYPTwi-u" title="10.1049/iet-stg.2019.0258" sourceType="external" order="4" />

### 2.2 Preprocessing

| Step | Implementation |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Daylight Saving Time** | Averaging doubled hours, interpolating missing values. Missing consumption figures substituted by arithmetic average of neighboring values. <source id="la8omqfuDmfuiQ9HdMvic" title="10.3390/en9080621" sourceType="external" order="12" />​ |
| **Log Transformation** | Applied to price series to stabilize variance and make distributions more symmetric. <source id="cWQO9wJ_LWZbiGZ-KZG96" title="10.3390/en9080621" sourceType="external" order="12" />​ |
| **Normalization** | Scaling explanatory variables to unit range using training set min/max. Deep learning models use standard normalization to hourly intervals. <source id="47e78d6" passageId="47e78d6" sourceType="library" /> <source id="2zMJLNPjFdE-oZlj2K8qb" title="10.1049/iet-stg.2019.0258" sourceType="external" order="4" />​ |
| **Robustness** | Huber influence function with cutoff value to limit maximum influence of price spikes on parameter estimates. <source id="f0efd3a" passageId="f0efd3a" title="Forecasting Electricity Spot Prices Accounting for Wind Power Predictions" sourceType="library" sourceId="knff21sevznal3coejnrja71" order="14" />​ |
| **Missing values** | Arithmetic averaging of neighbors; NaN validation in automated pipelines. <source id="0_6N7DYgnno98dRu8uR0r" title="10.3390/en9080621" sourceType="external" order="12" /> <source id="kwzGYLxMNxI5m0ZKMMKG3" title="10.3390/app12199851" sourceType="external" order="8" />​ |

### 2.3 Feature Design

Common feature categories across implementations:

* **Lagged prices:** 1, 24, 48, 72, 168, 336 hours (selected via ACF/PACF analysis). <source id="vAlX5Ik67ow_4Np5YJtOf" title="10.3390/en11051255" sourceType="external" order="9" />
* **Load forecasts:** Day-ahead system load and zonal load predictions. <source id="ua3u1oXgf_TWwJJtTcpcF" title="10.3390/en9080621" sourceType="external" order="12" />
* **Renewable forecasts:** Wind power production forecasts (critical in markets with high wind penetration like DK-1). <source id="cbf1a1b" passageId="cbf1a1b" title="Forecasting Electricity Spot Prices Accounting for Wind Power Predictions" sourceType="library" sourceId="knff21sevznal3coejnrja71" order="14" />
* **Cross-border features:** Prices and loads from neighboring bidding zones, cross-border flow data. <source id="GY9OzaVXHwCfL_eNo9Yes" title="10.1109/access.2021.3108629" sourceType="external" order="5" />
* **Weather:** Temperature (often consumption-weighted across regions), humidity, wind speed, solar irradiance. <source id="j0jpE-8zMZGFwOvIsjkwc" title="10.3390/en11051255" sourceType="external" order="9" /> <source id="Ts4TZdwnExmLrn0wIa70B" title="10.1049/iet-stg.2019.0258" sourceType="external" order="4" />
* **Fuel prices:** Natural gas spot prices, coal prices, CO2 allowances. <source id="m8u3XqOLyg40yceRHIfqK" title="10.1049/iet-stg.2019.0258" sourceType="external" order="4" />
* **Calendar effects:** Hour-of-day, day-of-week, month, holiday dummies. <source id="MyjArxdzHQwB9ZexlDRch" title="10.3390/en16031371" sourceType="external" order="11" />
* **Technical indicators:** SMA, EMA, Bollinger Bands, Momentum, ROC (financial-market indicators applied to electricity prices). <source id="5HGoTs3rxXGkM3GFvgXdd" title="10.3390/app10010255" sourceType="external" order="7" />

### 2.4 Training Strategy

| Approach | Description |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Rolling window** | Model recalibrated daily (or at fixed intervals) using expanding or fixed-length training windows. 3-year windows common for deep learning; 1-2 years for statistical models. <source id="DA6Qo2hA2QSR_j8A9s99D" title="10.3390/en11051255" sourceType="external" order="9" /> <source id="uzHb0Tx4BQKhZWr1OtHVb" title="10.3390/en9080621" sourceType="external" order="12" />​ |
| **24-step-ahead scheme** | Each hour of the next day predicted in a single batch. Forecasts issued at noon for delivery from midnight to midnight. <source id="053a9ee" passageId="053a9ee" title="Forecasting Electricity Spot Prices Accounting for Wind Power Predictions" sourceType="library" sourceId="knff21sevznal3coejnrja71" order="14" />​ |
| **Validation-based tuning** | Separate validation period for hyperparameter optimization (lambda for LASSO, window lengths for PCA, layer counts for neural networks). <source id="GSkuiIBN5duKKtFMGTyMq" title="10.3390/en9080621" sourceType="external" order="12" /> <source id="GIMxBAg6ZZ3dm2MLiwg1t" title="10.3390/en13143530" sourceType="external" order="10" />​ |
| **Early stopping** | Used in deep learning to prevent overfitting; training terminated at lowest validation error. <source id="cjsRJr5JpM77Mf_rKZ7Di" title="10.1049/iet-stg.2019.0258" sourceType="external" order="4" />​ |

***

## 3. Feature Selection and Dimensionality Reduction

When dealing with 500+ features (lagged prices, cross-zonal loads, renewable forecasts, weather variables, fuel prices, technical indicators), the literature converges on several distinct families of strategies.

### 3.1 Embedded Regularization (L1/L2 Penalties)

**LASSO (L1):** Automatically shrinks irrelevant feature coefficients to exactly zero, performing implicit variable selection during model estimation. The LEAR model (LASSO Estimated AutoRegressive) has become the de facto benchmark. Uniejewski et al. (2016) demonstrated that LASSO-based shrinkage consistently outperformed expert-selected parsimonious models across Nord Pool, UK/N2EX, and GEFCom2014 markets. From 77+ candidate features, LASSO retains a sparse subset without requiring manual lag specification. <source id="niZu6YkT5fwY1WqtB_KjL" title="10.3390/en9080621" sourceType="external" order="12" />​

**Elastic Net (L1+L2):** Mixes L1 (LASSO) and L2 (Ridge) penalties. Uniejewski et al. found that elastic nets with alpha = 0.75 (heavier L1 weighting) outperformed pure LASSO and Ridge across all three markets. The L2 component handles groups of correlated features (e.g., lagged prices at 24h and 48h), while L1 enforces sparsity. <source id="PrF4aw00iMhsqYgTIpYQz" title="10.3390/en9080621" sourceType="external" order="12" />​

**Bayesian Shrinkage:** Gianfreda et al. (2018) showed that Bayesian VAR specifications dominate frequentist alternatives across Germany, Denmark, Italy, and Spain. The Bayesian framework naturally regularizes through prior specification. <source id="BNcvWatsGY3Bma0cX0AyX" title="10.48550/arxiv.1801.01093" sourceType="external" order="13" />​

### 3.2 Filter-Based Feature Selection

**Mutual Information (MI):** Measures nonlinear statistical dependency between each candidate feature and the target price, selecting top-k features by information content. Kapoor & Wichitaksorn (2023) found MI improved GARCH-t model performance by up to 40% compared to using all features. Pourdaryaei et al. (2023) combined MI with neural network-based feature importance for multi-head self-attention CNNs. <source id="PYPbWEEy8mRolDmMA0TDf" title="10.1016/j.apenergy.2023.121446" sourceType="external" order="1" /> <source id="SPrISl2u9Wyx9Tg15nIH2" title="10.1016/j.eswa.2023.121207" sourceType="external" order="3" />​

**Correlation-based pre-filtering:** Before any selection method, highly correlated feature groups must be identified. Kapoor & Wichitaksorn noted that handling these correlations is essential for both LASSO (which behaves erratically with correlated predictors) and MI (which may redundantly rank similar features). <source id="4RDb24rMH8F4K7_p2vB9O" title="10.1016/j.apenergy.2023.121446" sourceType="external" order="1" />​

### 3.3 Wrapper-Based Selection

**Recursive Feature Elimination (RFE):** Iteratively removes the least important feature according to coefficient magnitudes, then retrains. Kapoor & Wichitaksorn found RFE generally underperformed LASSO and MI for EPF, likely because the linear estimator used for importance ranking does not capture nonlinear price dynamics. <source id="4LBQC08QkvBcfIS_zndIP" title="10.1016/j.apenergy.2023.121446" sourceType="external" order="1" />​

**Greedy Forward Selection:** Van der Heijden et al. (2021) proposed a greedy algorithm for selecting features from many candidate European markets. Starting from domestic-only features, the algorithm iteratively adds the country whose features most improve out-of-sample performance on a validation set. For the Dutch market, performance peaked after adding 5 countries (GB, DK, NO, FR, DE). Critically, using all available countries degraded performance for the DNN, while LASSO's built-in sparsity protected the LEAR model. <source id="B9kl5uMrJbwwIYKp2cSba" title="10.1109/access.2021.3108629" sourceType="external" order="5" />​

### 3.4 Projection and Factor-Based Reduction

**PCA Forecast Averaging:** Maciejowska et al. (2020) applied PCA to 673 point forecasts for German day-ahead and intraday prices. The first principal component captures the consensus forecast, while subsequent components capture disagreement between short and long calibration windows. Using just 1 factor (PCA(1)) reduced MAE by nearly 4% relative to the best single window. BIC-driven factor selection automated the choice of components. <source id="9zMKaNr-YjtYIiKLLzGu0" title="10.3390/en13143530" sourceType="external" order="10" />​

**Autoencoders:** Demir et al. (2021) used variational autoencoders (VAEs) and Wasserstein GANs to learn compressed representations of Belgian and Dutch day-ahead price time series. The autoencoders learn a lower-dimensional latent space preserving essential dynamics while filtering noise. Combined with WGAN-GP augmentation, this reduced benchmark MAEs by 2.97%. <source id="PIh1brjJwqFU5hs6kTLZp" title="10.1016/j.apenergy.2021.117695" sourceType="external" order="0" />​

### 3.5 Domain-Specific Feature Engineering

**Technical Indicators as Compact Representations:** Demir et al. (2019) introduced financial-market technical indicators (Bollinger Bands, EMA, ROC, Momentum) to Belgian DAM forecasting. Instead of raw lagged prices, a single EMA or %B indicator compresses information from many lags into one engineered feature. The ROC indicator reduced CNN RMSE by 2.22%, and EMA reduced linear model RMSE by 4.13%. <source id="9BXxU6nS6oIduHiRMbLRk" title="10.3390/app10010255" sourceType="external" order="7" />​

**XAI-Guided Feature Pruning:** Van Zyl et al. (2023) used SHAP and Grad-CAM to identify which features in a multi-headed CNN actually contribute to forecasting accuracy. Grad-CAM proved computationally efficient for high-dimensional screening, while SHAP better identified features that actively degrade performance. <source id="ofa08LN4wEmQJzLpBL1JN" title="10.1016/j.apenergy.2023.122079" sourceType="external" order="2" />​

### 3.6 Summary Comparison

| Strategy | Best For | Key Finding |
| ------------------------ | ------------------------------- | -------------------------------------------------------------------------- |
| LASSO / Elastic Net | Linear models, ARX | Consistent top performer; retains sparse interpretable features |
| Bayesian shrinkage | Multivariate / VAR | Naturally handles correlated exogenous variables |
| Mutual Information | Pre-filter for nonlinear models | Outperforms RFE; pairs well with GARCH/DNN |
| Greedy forward selection | Cross-market feature sets | Prevents overfitting; LEAR benefits more than DNN from additional features |
| PCA | Forecast panels, redundant lags | 1-4 factors capture most information from 600+ correlated predictions |
| Autoencoders | Deep learning pipelines | Learns compressed latent representations; reduces noise |
| Technical indicators | Feature engineering layer | Compresses many lags into one interpretable signal |
| XAI (SHAP/Grad-CAM) | Neural network feature pruning | Identifies features that degrade accuracy |

The consistent finding across European implementations: at high feature counts, regularization alone is insufficient for nonlinear models (DNNs degrade with too many features), while linear models with LASSO remain robust because their built-in sparsity acts as automatic feature selection. The most effective pipelines combine a filter or wrapper method for coarse dimensionality reduction with embedded regularization for final model estimation.

***

## 4. References

* Jonsson, T., Pinson, P., Nielsen, H.A., Madsen, H., Nielsen, T.S. (2013). Forecasting Electricity Spot Prices Accounting for Wind Power Predictions. IEEE Transactions on Sustainable Energy, 4(1). <source id="j8k9mL23CfO0d8vguQIxe" title="10.1109/TSTE.2012.2212731" sourceType="external" order="6" />
* Uniejewski, B., Nowotarski, J., Weron, R. (2016). Automated Variable Selection and Shrinkage for Day-Ahead Electricity Price Forecasting. Energies, 9(8), 621. <source id="4QprZVTVHZHIV-ovpdOIz" title="10.3390/en9080621" sourceType="external" order="12" />
* Gianfreda, A., Ravazzolo, F., Rossini, L. (2018). Comparing the Forecasting Performances of Linear Models for Electricity Prices with High RES Penetration. <source id="1-Ei93QWgkXZiIgUHnyPg" title="10.48550/arxiv.1801.01093" sourceType="external" order="13" />
* Ugurlu, U., Oksuz, I., Tas, O. (2018). Electricity Price Forecasting Using Recurrent Neural Networks. Energies, 11(5), 1255. <source id="mwTtdlfsCQPncg61kI5Sg" title="10.3390/en11051255" sourceType="external" order="9" />
* Zhang, C., Li, R., Shi, H., Li, F. (2020). Deep learning for day-ahead electricity price forecasting. IET Smart Grid. <source id="-deoewUMFoF2vPMcNqI1_" title="10.1049/iet-stg.2019.0258" sourceType="external" order="4" />
* Maciejowska, K., Uniejewski, B., Serafin, T. (2020). PCA Forecast Averaging: Predicting Day-Ahead and Intraday Electricity Prices. Energies, 13(14), 3530. <source id="C5j87iEUL6e11iiP-NLei" title="10.3390/en13143530" sourceType="external" order="10" />
* Van der Heijden, T., Lago, J., Palensky, P., Abraham, E. (2021). Electricity Price Forecasting in European Day Ahead Markets: A Greedy Consideration of Market Integration. IEEE Access. <source id="StgLZqvI40zgvy4GnbWGV" title="10.1109/access.2021.3108629" sourceType="external" order="5" />
* Demir, S., Mincev, K., Kok, K., Paterakis, N.G. (2021). Data augmentation for time series regression: Applying transformations, autoencoders and adversarial networks to electricity price forecasting. Applied Energy. <source id="hDJseZrGvNtePgiXjaIqW" title="10.1016/j.apenergy.2021.117695" sourceType="external" order="0" />
* Demir, S., Mincev, K., Kok, K., Paterakis, N.G. (2019). Introducing Technical Indicators to Electricity Price Forecasting. Applied Sciences, 10(1), 255. <source id="5sl6Enma2eCc9F9Z9XZOj" title="10.3390/app10010255" sourceType="external" order="7" />
* Stefenon, S.F., Seman, L.O., Mariani, V.C., Coelho, L.S. (2023). Aggregating Prophet and Seasonal Trend Decomposition for Time Series Forecasting of Italian Electricity Spot Prices. Energies, 16(3), 1371. <source id="oI3q-wdi_vi2YSHmUiFBg" title="10.3390/en16031371" sourceType="external" order="11" />
* Kapoor, G., Wichitaksorn, N. (2023). Electricity price forecasting in New Zealand: A comparative analysis of statistical and machine learning models with feature selection. Applied Energy. <source id="wqDy5aLlJYlM-ozptokZa" title="10.1016/j.apenergy.2023.121446" sourceType="external" order="1" />
* Pourdaryaei, A., et al. (2023). A new framework for electricity price forecasting via multi-head self-attention and CNN-based techniques. Expert Systems with Applications. <source id="MlvWO5dqNit11zCGmTLKx" title="10.1016/j.eswa.2023.121207" sourceType="external" order="3" />
* Van Zyl, C., Ye, X., Naidoo, R. (2023). Harnessing eXplainable artificial intelligence for feature selection in time series energy forecasting. Applied Energy. <source id="OPy-Bn5nA6jtNJI_ei-oU" title="10.1016/j.apenergy.2023.122079" sourceType="external" order="2" />
* Subramanya, R., Sierla, S., Vyatkin, V. (2022). From DevOps to MLOps: Overview and Application to Electricity Market Forecasting. Applied Sciences, 12(19), 9851. <source id="wFI4CARcrce9efAPpcxV6" title="10.3390/app12199851" sourceType="external" order="8" />

​

<references />