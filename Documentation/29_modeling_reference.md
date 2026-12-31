<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.svg">
  <img src="assets/header-light.svg" alt="Standard Quant Tools documentation" width="100%">
</picture>

<sub>[Standard Quant Tools](../README.md) · [Documentation](README.md)</sub>

# <img src="assets/chip-29.svg" height="28" alt=""> Modeling reference

Every feature, estimator, target and spec option the modeling runtime
knows, read from its registries. **Generated** by
`scripts/generate_modeling_reference.py` -- a test renders it and
fails if this file has drifted, so an entry added without regenerating
breaks the suite in the commit that added it. The prose that explains
these lives in [15_modeling.md](15_modeling.md); this is the catalog.

The estimators marked *optional* register only when their library is
installed. They are listed from a static declaration so this document is
the same on every machine; `list_modeling_capabilities` reports which of
them the running install actually has.

## Features (65)

| id | scope | temporal | lookback | requires | default params | description |
|---|---|---|---|---|---|---|
| `breadth.advance_fraction` | universe | pit_safe | 1 | Close | `min_peers=1` | Fraction of observed returns strictly above zero, including the focal name. |
| `breadth.return_dispersion` | universe | pit_safe | 1 | Close | `min_peers=1` | Sample standard deviation of observed one-bar returns across eligible names. |
| `factors.pca_factor_return` | universe | pit_safe | 252 | Close | `refit_every=21`, `window=252` | That date's realized universe return projected onto the currently-held PC1 loadings — a shared macro factor (same value for every entity that date). |
| `factors.pca_loading` | universe | pit_safe | 252 | Close | `refit_every=21`, `window=252` | Entity's loading on PC1 of the universe return panel, refit every `refit_every` bars on a grid fixed by the bar's date (so a value does not depend on where the frame starts) and forward-filled between refits. |
| `fundamental.accruals` | point_in_time | pit_safe | 0 | fundamentals: income_statement.net_income_loss, cash_flow_statement.net_cash_flow_from_operating_activities, balance_sheet.assets | `max_staleness_days=120` | (TTM net income - TTM operating cash flow) / latest total assets: the earnings not backed by operating cash. Live field coverage on Polygon is unmeasured: the names are its documented Financials vX keys, and a filing that omits one yields NaN. |
| `fundamental.asset_growth_yoy` | point_in_time | pit_safe | 0 | fundamentals: balance_sheet.assets | `max_staleness_days=120` | Total-asset growth against the same fiscal period a year earlier, both balance sheets as known at the row's date. Live field coverage on Polygon is unmeasured: the names are its documented Financials vX keys, and a filing that omits one yields NaN. |
| `fundamental.diluted_eps` | point_in_time | pit_safe | 0 | fundamentals: income_statement.diluted_earnings_per_share | `max_staleness_days=120` | Diluted earnings per share as filed, joined by filing date; a restatement is a new version from the date it was filed. |
| `fundamental.eps_estimate_revision` | point_in_time | pit_safe | 0 | fundamentals: income_statement.diluted_earnings_per_share | `max_estimate_age_days=90`, `max_staleness_days=120` | Most recent pre-disclosure change in dated EPS consensus within one fiscal period. Missing on its first estimate. |
| `fundamental.eps_revision` | point_in_time | pit_safe | 0 | fundamentals: income_statement.diluted_earnings_per_share | `max_staleness_days=120` | Reported diluted EPS minus the preceding version for that fiscal period. Missing at a first filing. |
| `fundamental.eps_surprise` | point_in_time | pit_safe | 0 | fundamentals: income_statement.diluted_earnings_per_share | `max_estimate_age_days=90`, `max_staleness_days=120` | First-reported diluted EPS less the latest strictly pre-disclosure consensus for the same period. Restatements leave the surprise unchanged. |
| `fundamental.fcf_to_assets_ttm` | point_in_time | pit_safe | 0 | fundamentals: cash_flow_statement.net_cash_flow_from_operating_activities, cash_flow_statement.net_cash_flow_from_investing_activities, balance_sheet.assets | `max_staleness_days=120` | (TTM operating + TTM investing cash flow) / latest total assets; a free cash flow proxy, since Financials vX carries no capex line. Live field coverage on Polygon is unmeasured: the names are its documented Financials vX keys, and a filing that omits one yields NaN. |
| `fundamental.gross_margin_ttm` | point_in_time | pit_safe | 0 | fundamentals: income_statement.gross_profit, income_statement.revenues | `max_staleness_days=120` | Trailing-twelve-month gross profit over trailing-twelve-month revenues; NaN where TTM revenue is not positive. Live field coverage on Polygon is unmeasured: the names are its documented Financials vX keys, and a filing that omits one yields NaN. |
| `fundamental.leverage` | point_in_time | pit_safe | 0 | fundamentals: balance_sheet.liabilities, balance_sheet.assets | `max_staleness_days=120` | Total liabilities over total assets from the latest balance sheet known. Live field coverage on Polygon is unmeasured: the names are its documented Financials vX keys, and a filing that omits one yields NaN. |
| `fundamental.net_issuance_yoy` | point_in_time | pit_safe | 0 | fundamentals: income_statement.basic_average_shares | `max_staleness_days=120` | Change in basic weighted-average shares against the same fiscal period a year earlier: issuance positive, buybacks negative. Live field coverage on Polygon is unmeasured: the names are its documented Financials vX keys, and a filing that omits one yields NaN. |
| `fundamental.net_margin` | point_in_time | pit_safe | 0 | fundamentals: income_statement.net_income_loss, income_statement.revenues | `max_staleness_days=120` | Net income over revenues within one filing, joined by filing date; NaN where revenues are not positive. |
| `fundamental.release_age_days` | point_in_time | pit_safe | 0 | fundamentals: income_statement.diluted_earnings_per_share | `max_staleness_days=120` | Elapsed fractional days since the latest actionable diluted EPS filing or restatement. |
| `fundamental.revenue_growth_yoy` | point_in_time | pit_safe | 0 | fundamentals: income_statement.revenues | `max_staleness_days=120` | Revenue growth against the same fiscal period a year earlier, with a version at every time either filing changed, so a restated prior year is read from the day it was restated. |
| `fundamental.roa_ttm` | point_in_time | pit_safe | 0 | fundamentals: income_statement.net_income_loss, balance_sheet.assets | `max_staleness_days=120` | Trailing-twelve-month net income over the latest total assets; the fourth quarter is the annual figure less the first three, and a missing quarter gives NaN, never a three-quarter sum. Live field coverage on Polygon is unmeasured: the names are its documented Financials vX keys, and a filing that omits one yields NaN. |
| `liquidity.corwin_schultz_spread` | entity | pit_safe | 20 | High, Low | `window=20` | Trailing mean nonnegative Corwin-Schultz high-low spread estimate in fractional units. |
| `liquidity.dollar_volume` | entity | pit_safe | 19 | Close, Volume | `window=20` | Trailing mean close times volume, in traded quote-currency units for shares. |
| `liquidity.roll_spread` | entity | pit_safe | 21 | Close | `window=20` | Roll spread over consecutive close-change pairs divided by the latest close. Missing for positive autocovariance. |
| `market.distance_to_high` | entity | pit_safe | 252 | High, Close | `window=252` | Close divided by the highest High of the preceding window minus one. A positive fraction measures a breakout. |
| `market.intraday_return` | entity | pit_safe | 0 | Open, Close |  | Open-to-close return of the current completed bar, in decimal units. |
| `market.momentum` | entity | pit_safe | 20 | Close | `lookback=20` | Trailing close-to-close return over `lookback` bars. |
| `market.new_high_breakout` | entity | pit_safe | 20 | High, Close | `period=20` | 1.0 if Close breaks above the prior `period`-bar High (today's own bar excluded), else 0.0. NaN until `period` bars of history exist — the warm-up is unknown, not a confirmed non-breakout. |
| `market.overnight_gap` | entity | pit_safe | 1 | Open, Close |  | Open divided by the preceding bar's close minus one. An overnight gap on daily data. |
| `market.psar_trend` | entity | pit_safe | 1 | High, Low | `af_max=0.2`, `af_start=0.02`, `af_step=0.02` | Parabolic SAR trend direction: 1.0 (uptrend) or -1.0 (downtrend). |
| `market.range_shock` | entity | pit_safe | 20 | High, Low | `window=20` | Current log high/low range in sample standard deviations above the mean of the preceding window. Missing for a flat reference range. |
| `network.avg_correlation` | universe | pit_safe | 126 | Close | `refit_every=21`, `window=126` | Entity's mean correlation to the rest of the universe over a trailing window, refit every `refit_every` bars on a grid fixed by the bar's date. Scale-free, unlike a PC1 loading: it says how much company a name keeps rather than how much variance it contributes. |
| `network.mst_degree` | universe | pit_safe | 126 | Close | `refit_every=21`, `window=126` | Entity's degree in the minimum spanning tree of the universe's correlation-distance matrix (Mantegna). Local topology, not a global factor: a hub is a name others route through, which a PC1 loading cannot express. |
| `network.neighbor_return` | universe | pit_safe | 61 | Close | `neighbors=5`, `refit_every=5`, `window=60` | Return of the strongest absolute-correlation neighbors weighted by signed correlation, normalized by absolute weight. Edges use past bars only. |
| `network.weighted_degree` | universe | pit_safe | 61 | Close | `refit_every=5`, `window=60` | Mean absolute correlation to observable neighbors over a trailing window ending on the previous bar. |
| `peers.excess_return` | universe | pit_safe | 1 | Close | `min_peers=1` | One-bar return minus the equal-weight return of all other observed names. |
| `peers.momentum` | universe | pit_safe | 20 | Close | `lookback=20`, `min_peers=1` | Compounded return of a rebalanced equal-weight basket excluding the focal name. |
| `risk.atr_pct` | entity | pit_safe | 14 | High, Low, Close | `period=14` | Wilder's Average True Range as a fraction of Close (normalized, comparable across differently-priced stocks). |
| `risk.bipower_variation` | entity | pit_safe | 22 | Close | `period=20` | Jump-robust annualized volatility from consecutive absolute log returns over `period` bars; realized_volatility above it is jump variance. |
| `risk.bollinger_pct_b` | entity | pit_safe | 20 | Close | `num_std=2.0`, `period=20` | Position of Close within its Bollinger Bands: 0=lower band, 1=upper band, 0.5 when a flat window collapses the bands onto the mean. |
| `risk.downside_beta` | entity | pit_safe | 60 | Close | `min_observations=10`, `window=60` | OLS slope with an intercept of one-bar log returns on benchmark returns, conditional on negative benchmark bars within a complete trailing window. |
| `risk.downside_correlation` | entity | pit_safe | 60 | Close | `min_observations=10`, `window=60` | Pearson correlation of one-bar log returns with the benchmark on negative benchmark bars within a complete trailing window. |
| `risk.downside_variance_share` | entity | pit_safe | 20 | Close | `window=20` | Fraction of trailing squared log returns contributed by negative bars, from zero to one. Missing if total variation is zero. |
| `risk.ewma_variance` | entity | pit_safe | 20 | Close | `span=20` | Exponentially weighted squared one-bar log close returns in decimal units squared. Alpha is 2/(span+1). Restarts after gaps. |
| `risk.garch_volatility` | entity | pit_safe | 505 | Close | `horizon=1`, `refit_every=21`, `window=504` | GARCH(1,1) annualized volatility forecast for the next `horizon` bars, from parameters refit every `refit_every` bars on the trailing `window` log returns (a date-fixed grid) and the shocks since. |
| `risk.garman_klass_volatility` | entity | pit_safe | 20 | Open, High, Low, Close | `period=20` | Garman-Klass OHLC realized volatility (annualized). |
| `risk.hmm_stress_probability` | entity | pit_safe | 505 | Close | `refit_every=21`, `window=504` | Filtered probability (returns through t only, never smoothed) that t is in the higher-variance state of a two-state Gaussian HMM refit every `refit_every` bars on the trailing `window` log returns (a date-fixed grid). |
| `risk.kalman_beta` | entity | pit_safe | 253 | Close | `delta=0.0001`, `refit_every=21`, `window=252` | Kalman-filtered beta of the entity's log returns on DatasetSpec.benchmark's (a random-walk slope, `delta` its drift rate), restarted every `refit_every` bars on the trailing `window` (a date-fixed grid); the value at t reads returns through t only. |
| `risk.parkinson_volatility` | entity | pit_safe | 20 | High, Low | `period=20` | Parkinson high-low range realized volatility (annualized). |
| `risk.realized_semivariance` | entity | pit_safe | 21 | Close | `period=20` | Annualized downside volatility: root mean squared negative log return over `period` bars. |
| `risk.realized_variance` | entity | pit_safe | 20 | Close | `window=20` | Trailing mean squared one-bar log close return in decimal units squared. Use aliases with windows 1, 5 and 22 for multiple scales. |
| `risk.realized_volatility` | entity | pit_safe | 20 | Open, High, Low, Close | `period=20` | Yang-Zhang realized volatility (annualized). |
| `risk.residual_momentum` | entity | pit_safe | 80 | Close | `lookback=20`, `window=60` | Trailing sum of log returns unexplained by a rolling benchmark regression fitted through the preceding bar. |
| `risk.rolling_beta` | entity | pit_safe | 60 | Close | `window=60` | Rolling OLS beta of the entity's returns against DatasetSpec.benchmark. |
| `risk.rolling_drawdown` | entity | pit_safe | 252 | Close | `window=252` | Drawdown of Close from its trailing `window`-bar peak (0 at a new high, negative otherwise). |
| `risk.volatility_of_volatility` | entity | pit_safe | 39 | Close | `vol_window=20`, `window=20` | Sample standard deviation over window bars of trailing vol_window-bar RMS log returns, in decimal one-bar return units. |
| `statistical.hurst` | entity | pit_safe | 200 | Close | `method='dfa'`, `window=200` | Rolling Hurst exponent — >0.55 trending, <0.45 mean-reverting. |
| `technical.adx` | entity | pit_safe | 14 | High, Low, Close | `period=14` | Average Directional Index — trend strength, unsigned. |
| `technical.macd_histogram` | entity | pit_safe | 26 | Close | `fast=12`, `signal=9`, `slow=26` | MACD histogram (MACD line minus its signal line) — trend-momentum divergence. In price units, so its scale follows each name's price level and changes at a split; technical.macd_histogram_pct is the same quantity divided by Close. |
| `technical.macd_histogram_pct` | entity | pit_safe | 26 | Close | `fast=12`, `signal=9`, `slow=26` | MACD histogram divided by Close — the histogram as a fraction of price, comparable across names. A split disturbs it only until the smoothers forget the bars before it (188 bars at the defaults), where the raw histogram's scale changes for good. NaN where Close is not positive. |
| `technical.rsi` | entity | pit_safe | 14 | Close | `period=14` | Relative Strength Index — momentum oscillator, 0-100. |
| `technical.stochastic_k` | entity | pit_safe | 14 | High, Low, Close | `d_period=3`, `k_period=14` | Stochastic oscillator %K — momentum vs. recent high-low range, 0-100. |
| `technical.williams_r` | entity | pit_safe | 14 | High, Low, Close | `period=14` | Williams %R momentum oscillator, -100 (oversold) to 0 (overbought). |
| `volume.amihud_illiquidity` | entity | pit_safe | 21 | Close, Volume | `period=20` | Amihud illiquidity: mean \|return\| per dollar traded over `period` bars, per million. |
| `volume.mfi` | entity | pit_safe | 14 | High, Low, Close, Volume | `period=14` | Money Flow Index — volume-weighted RSI, 0-100. |
| `volume.obv_roc` | entity | pit_safe | 20 | Close, Volume | `lookback=20` | Rate of change of On-Balance Volume over `lookback` bars. |
| `volume.volume_surprise` | entity | pit_safe | 21 | Volume | `period=20` | log of this bar's volume over the trailing `period`-bar mean volume before it. |
| `volume.vwap_deviation` | entity | pit_safe | 20 | High, Low, Close, Volume | `period=20` | (Close - VWAP) / VWAP over a trailing `period`-bar window. |

## Estimators (28 always available, 8 optional)

Parameter values are bounded as well as named; see [15_modeling.md](15_modeling.md#parameter-values-are-bounded-not-just-named).

| task | name | class | allowed params | capabilities |
|---|---|---|---|---|
| classification | `gradient_boosting` | `sklearn.ensemble._gb.GradientBoostingClassifier` | `learning_rate`, `max_depth`, `n_estimators` | sample weights, probabilities, importances |
| classification | `hist_gradient_boosting` | `sklearn.ensemble._hist_gradient_boosting.gradient_boosting.HistGradientBoostingClassifier` | `early_stopping`, `learning_rate`, `max_depth`, `max_iter`, `n_iter_no_change`, `validation_fraction` | sample weights, probabilities |
| classification | `logistic` | `sklearn.linear_model._logistic.LogisticRegression` | `C`, `fit_intercept`, `l1_ratio`, `max_iter`, `penalty`, `solver` | sample weights, probabilities, coefficients |
| classification | `mlp` | `standard_quant_tools.modeling.estimators.neural.PanelMLPClassifier` | `alpha`, `early_stopping`, `learning_rate_init`, `max_iter`, `n_hidden_layers`, `n_hidden_units`, `random_state` | probabilities |
| classification | `random_forest` | `sklearn.ensemble._forest.RandomForestClassifier` | `max_depth`, `max_features`, `max_samples`, `min_samples_leaf`, `n_estimators` | sample weights, probabilities, importances |
| classification | `sgd` | `standard_quant_tools.modeling.estimators.online.ProbabilisticSGDClassifier` | `alpha`, `eta0`, `fit_intercept`, `l1_ratio`, `learning_rate`, `loss`, `max_iter`, `penalty`, `random_state`, `tol` | sample weights, probabilities, coefficients |
| classification | `spline` | `standard_quant_tools.modeling.estimators.splines.SplineClassifier` | `alpha`, `degree`, `n_knots` | sample weights, probabilities |
| ranking | `listnet_linear` | `standard_quant_tools.modeling.estimators.objectives.ListNetLinear` | `alpha`, `max_iter`, `temperature` | sample weights, query groups, coefficients |
| regression | `causal_conv` | `standard_quant_tools.modeling.estimators.temporal.CausalConvRegressor` | `alpha`, `epochs`, `filters`, `kernel_size`, `learning_rate` | sample weights |
| regression | `elastic_net` | `sklearn.linear_model._coordinate_descent.ElasticNet` | `alpha`, `fit_intercept`, `l1_ratio`, `max_iter` | sample weights, coefficients |
| regression | `gradient_boosting` | `sklearn.ensemble._gb.GradientBoostingRegressor` | `learning_rate`, `max_depth`, `n_estimators` | sample weights, importances |
| regression | `hist_gradient_boosting` | `sklearn.ensemble._hist_gradient_boosting.gradient_boosting.HistGradientBoostingRegressor` | `early_stopping`, `learning_rate`, `max_depth`, `max_iter`, `n_iter_no_change`, `validation_fraction` | sample weights |
| regression | `huber` | `sklearn.linear_model._huber.HuberRegressor` | `alpha`, `epsilon`, `fit_intercept`, `max_iter` | sample weights, coefficients |
| regression | `lasso` | `sklearn.linear_model._coordinate_descent.Lasso` | `alpha`, `fit_intercept`, `max_iter` | sample weights, coefficients |
| regression | `linear` | `sklearn.linear_model._base.LinearRegression` | `fit_intercept` | sample weights, coefficients |
| regression | `mlp` | `standard_quant_tools.modeling.estimators.neural.PanelMLPRegressor` | `alpha`, `early_stopping`, `learning_rate_init`, `max_iter`, `n_hidden_layers`, `n_hidden_units`, `random_state` |  |
| regression | `quantile` | `sklearn.linear_model._quantile.QuantileRegressor` | `alpha`, `fit_intercept`, `quantile`, `solver` | sample weights, coefficients, quantiles (`quantile`) |
| regression | `quantile_gradient_boosting` | `standard_quant_tools.modeling.estimators.boosting.QuantileGradientBoostingRegressor` | `alpha`, `learning_rate`, `max_depth`, `n_estimators` | sample weights, importances, quantiles (`alpha`) |
| regression | `random_forest` | `sklearn.ensemble._forest.RandomForestRegressor` | `max_depth`, `max_features`, `max_samples`, `min_samples_leaf`, `n_estimators` | sample weights, importances |
| regression | `reduced_rank` | `standard_quant_tools.modeling.advanced_models.ReducedRankRegressor` | `alpha`, `balance_targets`, `rank` | sample weights |
| regression | `regime_mixture` | `standard_quant_tools.modeling.advanced_models.RegimeMixtureRegressor` | `alpha`, `gate_feature`, `shared_mass`, `temperature` | sample weights |
| regression | `ridge` | `sklearn.linear_model._ridge.Ridge` | `alpha`, `fit_intercept`, `max_iter` | sample weights, coefficients |
| regression | `sgd` | `sklearn.linear_model._stochastic_gradient.SGDRegressor` | `alpha`, `eta0`, `fit_intercept`, `l1_ratio`, `learning_rate`, `loss`, `max_iter`, `penalty`, `random_state`, `tol` | sample weights, coefficients |
| regression | `spline` | `standard_quant_tools.modeling.estimators.splines.SplineRegressor` | `alpha`, `degree`, `n_knots` | sample weights |
| regression | `stacked` | `standard_quant_tools.modeling.estimators.stacking.StackedRegressor` | `base`, `gate`, `inner_folds` | sample weights |
| regression | `variance_log_link` | `standard_quant_tools.modeling.estimators.objectives.VarianceLogLink` | `alpha`, `ceiling`, `floor`, `max_iter` | sample weights, coefficients |
| survival | `cox_ph` | `standard_quant_tools.modeling.estimators.survival.CoxPHRegressor` | `alpha`, `max_iter`, `tol` | sample weights, coefficients |
| survival | `discrete_hazard` | `standard_quant_tools.modeling.estimators.hazard.DiscreteHazard` | `alpha`, `max_iter`, `n_bins`, `risk_horizon`, `time_varying` | sample weights |

### Optional

| task | name | requires | allowed params |
|---|---|---|---|
| classification | `lightgbm` | *optional: `lightgbm`* | `colsample_bytree`, `learning_rate`, `max_depth`, `min_child_samples`, `n_estimators`, `num_leaves`, `reg_alpha`, `reg_lambda`, `subsample` |
| classification | `xgboost` | *optional: `xgboost`* | `colsample_bytree`, `learning_rate`, `max_depth`, `min_child_weight`, `n_estimators`, `reg_alpha`, `reg_lambda`, `subsample` |
| ranking | `lightgbm_ranker` | *optional: `lightgbm`* | `colsample_bytree`, `learning_rate`, `max_depth`, `min_child_samples`, `n_estimators`, `num_leaves`, `reg_alpha`, `reg_lambda`, `subsample` |
| ranking | `xgboost_ranker` | *optional: `xgboost`* | `colsample_bytree`, `learning_rate`, `max_depth`, `min_child_weight`, `n_estimators`, `reg_alpha`, `reg_lambda`, `subsample` |
| regression | `lightgbm` | *optional: `lightgbm`* | `colsample_bytree`, `learning_rate`, `max_depth`, `min_child_samples`, `n_estimators`, `num_leaves`, `reg_alpha`, `reg_lambda`, `subsample` |
| regression | `xgboost` | *optional: `xgboost`* | `colsample_bytree`, `learning_rate`, `max_depth`, `min_child_weight`, `n_estimators`, `reg_alpha`, `reg_lambda`, `subsample` |
| survival | `xgboost_aft` | *optional: `xgboost`* | `aft_loss_distribution`, `aft_loss_distribution_scale`, `colsample_bytree`, `learning_rate`, `max_depth`, `min_child_weight`, `n_estimators`, `reg_alpha`, `reg_lambda`, `subsample` |
| survival | `xgboost_cox` | *optional: `xgboost`* | `colsample_bytree`, `learning_rate`, `max_depth`, `min_child_weight`, `n_estimators`, `reg_alpha`, `reg_lambda`, `subsample` |

## Preprocessing steps (12)

Composed in order by `PreprocessingSpec.steps`; each is fitted on the fold's training rows and its state applied to the test rows, then persisted with the model as `preprocessing_state.json`. `normalization='pooled'` resolves to `winsorize` then `zscore`; `'cross_sectional'` to `cross_sectional_standardize`.

| id | params | defaults | state | column-wise | description |
|---|---|---|---|---|---|
| `cross_sectional_rank` |  |  | stateless | yes | Replace each value with its rank inside that date's cross-section, mapped to [-0.5, 0.5] — the same mapping the forward_return_rank TARGET uses, so feature and label share a scale. Immune to the fat tails that move a mean and a standard deviation, so pair it with a rank target for a model judged on cross-sectional IC. Stateless: nothing crosses the fold boundary. A one-entity date has no cross-section and becomes NaN. |
| `cross_sectional_standardize` | `clip_sigma` | `clip_sigma=3.0` | stateless | yes | Standardize within each date's cross-section and clip at clip_sigma, so what reaches the model is each entity's position relative to its peers that day. Stateless: nothing crosses the fold boundary. |
| `graph_aggregate` | `neighbors`, `on`, `output`, `signals`, `temperature` | `neighbors=5`, `on=[]`, `output='mean'`, `signals=[]`, `temperature=1.0` | stateless | no | Rebuild a nearest-neighbor graph by decision date, excluding self. Append weighted peer means or own-minus-peer differences. All columns by default. Singletons get a zero contribution. |
| `group_demean` | `groups` | `groups={}` | stateless | yes | Subtract each date's GROUP mean, so the model sees an entity's position within its sector rather than its sector's move. `groups` is an entity -> label map and is a PARAMETER, not a lookup: a sector read at fit time would neutralise differently next month, so a registered model would not reproduce, and it would apply today's classification to history. Stateless. A group of one, and an entity with no group, are NaN rather than a fabricated zero: follow it with an `impute` step unless the estimator accepts missing values. |
| `impute` | `fill_value`, `strategy` | `fill_value=0.0`, `strategy='median'` | fitted on train | yes | Fill NaN with the training fold's median or mean, or a constant. A missing test value receives the TRAINING statistic, never the test fold's own. |
| `missing_indicator` |  |  | stateless | yes | Add a <column>__missing indicator (1.0 where NaN) for every input column, keeping the originals. Meaningful once the dataset's missing-data policy lets NaN reach the engine; pair with impute. |
| `pca_whiten` | `n_components`, `whiten` | `n_components=8`, `whiten=True` | fitted on train | no | Replace the columns with their leading n_components principal components, fitted on the training fold and scaled to unit variance when whiten is set. Not column-wise: every output depends on every input. Refuses NaN; put impute before it. |
| `quantile_transform` | `n_quantiles`, `output` | `n_quantiles=1000`, `output='normal'` | fitted on train | yes | Map each column through its training-fold empirical distribution: rank-gauss for output='normal', a uniform [0, 1] for 'uniform'. Removes the shape of the distribution entirely, tails included. |
| `residualize` | `min_names`, `on` | `min_names=5`, `on=[]` | stateless | no | On each date, regress every other column on the `on` columns across that date's entities (OLS with an intercept) and keep the residual -- the equity runtime's residualize. E.g. on=['risk.rolling_beta'] takes the beta-explained part out of momentum. Stateless; the `on` columns pass through; a date with fewer than len(on) + min_names usable names is NaN. |
| `robust_scale` | `scale_to_normal` | `scale_to_normal=True` | fitted on train | yes | Centre by the training median and scale by the median absolute deviation, which a single extreme print cannot move; scale_to_normal makes the MAD a consistent estimate of the standard deviation on Gaussian data. |
| `winsorize` | `lower`, `upper` | `lower=0.01`, `upper=0.99` | fitted on train | yes | Clip each column to its training-fold quantiles, so a single extreme print cannot set the scale for everything that follows. |
| `zscore` |  |  | fitted on train | yes | Centre and scale each column by its training-fold mean and standard deviation. Leaves the market factor inside every feature; pair with cross_sectional_standardize for a model judged on cross-sectional IC. |

## Targets (9 buildable from prices, 12 external only)

| id | tasks | buildable | kind | description |
|---|---|---|---|---|
| `adverse_selection` | regression, ranking | external only | continuous | How much the mid moves against a fill after it happens. The cost of being the one who was willing to trade. |
| `fill_probability` | classification | external only | discrete | Whether a passive order resting at a stated level fills within the horizon. Needs queue position and cancellations, so no bar-derived series can produce it. |
| `forward_direction` | classification | yes | discrete | That forward return binarized against `threshold`. |
| `forward_return` | regression, ranking | yes | continuous | The return from t to t+horizon. |
| `forward_return_market_neutral` | regression, ranking | yes | continuous | Forward return minus that date's equal-weighted mean. |
| `forward_return_rank` | regression, ranking | yes | continuous | Its rank within the date's cross-section, in [-0.5, 0.5]. |
| `forward_return_vol_scaled` | regression, ranking | yes | continuous | Forward return over the entity's own trailing volatility. |
| `future_depth` | regression, ranking | external only | continuous | Resting size at t+horizon. What will be THERE to trade against, which a spread forecast does not answer -- a tight quote for a hundred shares and a tight quote for fifty thousand cost the same to cross and are not the same liquidity. |
| `future_markout` | regression, ranking | external only | continuous | Mid move measured FROM a fill, signed by the side taken. The standard read on whether a trade was well-placed. |
| `future_microprice_return` | regression, ranking | external only | continuous | Return of the size-weighted touch price. Leads the mid when the book is lopsided, which is exactly when the mid is least informative. |
| `future_mid_return` | regression, ranking | external only | continuous | Return of the MIDPOINT over the horizon. Not the same as a trade-price return: the mid moves without a trade and is where a passive order is measured from. |
| `future_ofi` | regression, ranking | external only | continuous | Signed order-flow imbalance over the horizon, from book updates. Predicting FLOW rather than price: the quantity that moves the price, one step earlier. |
| `future_realized_variance` | regression, ranking | yes | continuous | Mean squared one-bar log close returns over t+1 through t+h in decimal return units squared, without annualization. |
| `future_spread` | regression, ranking | external only | continuous | The quoted spread at t+horizon. A liquidity forecast rather than a price one -- what it will COST to cross, not where the price goes. |
| `future_trade_intensity` | regression, ranking | external only | continuous | Trades per unit time over the horizon. Distinct from volume: one block and two hundred odd lots are the same volume and completely different information. |
| `future_volume` | regression, ranking | external only | continuous | Traded volume over the horizon. Bar volume can approximate this at daily frequency, but not at the horizons this exists for, where the question is how much prints in the next thirty seconds. |
| `next_mid_direction` | classification | external only | discrete | Whether the midpoint's next move is up or down. |
| `next_open_return` | regression, ranking | yes | continuous | Decide after bar t. Enter at Open[t+1] and exit at Open[t+h+1] after h open-to-open periods. |
| `next_open_to_close_return` | regression, ranking | yes | continuous | Decide after bar t. Enter at Open[t+1] and exit at Close[t+h], including exactly h trading bars. |
| `time_to_fill` | survival | external only | continuous | How long that order waits before filling, fitted as a SURVIVAL task: the panel carries an `event` column beside it saying whether the fill was observed, and an order that never filled is censored at the horizon rather than recorded as filling then. A regression on the duration alone is refused, because it reads every censored row as a fill at the horizon and biases every estimate toward patience. |
| `triple_barrier` | classification | yes | discrete | Which barrier is touched first: up, down, or neither. |

## Spec options

| field | choices |
|---|---|
| `DatasetSpec.missing.policy` | `drop`, `forward_fill_bounded`, `keep` |
| `ValidationSpec.method` | `walk_forward`, `purged_kfold`, `cpcv` |
| `ValidationSpec.scheme` | `rolling`, `expanding` |
| `PreprocessingSpec.normalization` | `pooled`, `cross_sectional` |
| `WeightingSpec.method` | `none`, `label_uniqueness`, `time_decay`, `uniqueness_and_time_decay` |
| `SearchSpec.method` | `grid`, `random`, `tpe` |
| `SearchSpec.scoring` | `cs_rank_ic`, `cs_rank_ic_net_of_turnover`, `ndcg`, `neg_qlike`, `cs_ic`, `r2`, `neg_mae`, `accuracy`, `auc`, `concordance` |
| `EstimatorSpec.calibration` | `none`, `isotonic`, `sigmoid` |
| `PredictionTransformSpec.method` | `sign`, `cross_sectional_rank`, `cross_sectional_zscore`, `top_bottom_quantile`, `uncertainty_scaled`, `mean_variance` |
| `PredictionTransformSpec.rebalance_frequency` | `bar`, `daily`, `weekly`, `monthly` |

## Limits

| name | value | meaning |
|---|---|---|
| `MAX_LAG` | 60 | deepest single lag, in bars |
| `MAX_LAGS_PER_FEATURE` | 20 | lags one feature may request |
| `MAX_EXPANDED_COLUMNS` | 400 | ceiling on the expanded panel |
| `DEFAULT_MAX_FITS` | 500 | estimator fits one experiment may cost unless `budget.max_fits` says otherwise; refused, never truncated |
| `MAX_FITS_CEILING` | 100000 | the most `budget.max_fits` may be raised to |

---

<sub>[Standard Quant Tools](../README.md) · [Documentation](README.md) · by Karan Vora · Apache 2.0</sub>
