<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.svg">
  <img src="assets/header-light.svg" alt="Standard Quant Tools documentation" width="100%">
</picture>

<sub>[Standard Quant Tools](../README.md) · [Documentation](README.md)</sub>

# <img src="assets/chip-33.svg" height="28" alt=""> Equity Selection

Twenty tools connect daily bars and corporate actions to returns, stock
selection, market participation, sector leadership and event studies.
The seven company fundamentals tools describe current provider data.
Historical research requires a dated universe and the information available
at each decision.

The equity runtime accepts price, return and score panels. A score panel
maps ticker to date to value. In sector rotation, each column represents
a sector. Check the units and the universe before passing scores to
`construct_weights_from_scores`, `optimize_portfolio` or a signal backtest.

---

## 1. The tools

| Tool | What it answers |
|---|---|
| `build_equity_total_returns` | How a shareholder fared after ex-date cash and changes in share count |
| `compute_equity_liquidity` | Which stocks met the activity, price and coverage constraints on each date |
| `analyze_market_breadth` | How many eligible stocks participated in a move or made new highs and lows |
| `measure_sector_rotation` | Which sectors led the benchmark and when leadership changed |
| `analyze_earnings_drift` | How earnings reactions and subsequent abnormal returns differ across surprise groups |
| `map_ticker_sectors` | Which sector or industry the data provider puts each ticker in, as the ticker -> group map the group-aware tools here take, with the size of each group and the names it could not classify |
| `compute_price_factors` | Each name's 12-1 momentum, one-month reversal, low volatility, low beta, residual momentum and 52-week-high proximity on every date, each published as its own score panel, with the leaders and laggards on the last date |
| `rank_relative_strength` | How each name's return over several windows compares with a benchmark and with its sector's median, ranked across the universe on the last date, and optionally the per-date relative-strength score panel |
| `normalize_score_panel` | A score panel winsorized, z-scored, ranked, demeaned within sectors or residualized on exposures such as beta, per date and in the order given, with how correlated the result still is with each exposure and with the groups |
| `combine_factor_scores` | A weighted composite of several score panels, each standardized per date first, with every top name's contribution from each factor -- which add up exactly to its composite -- and a warning when two factors are close enough to count twice |
| `evaluate_factor_panel` | Whether a score panel predicted forward returns across names: mean IC, ICIR, its Newey-West t and `beats_null`, the hit rate, quantile returns, the long-short spread and its t, monotonicity, top-quantile turnover and IC within each group |
| `run_fama_macbeth` | The return premium per unit of each of several characteristics: one cross-sectional regression per date, then each premium's average with its Newey-West t and the mean cross-sectional R^2 |
| `run_event_study` | The abnormal returns of names around dates you supply: average abnormal return per day with its t, the cumulative average, the CAR with cross-sectional, Boehmer-Musumeci-Poulsen and sign tests, each event's CAR and why any event was skipped |
| `get_financial_statements` | A company's income statement, balance sheet and cash flow by period in one canonical vocabulary of 34 line items, whichever provider served them, with the provider labels that had no canonical name |
| `analyze_fundamentals` | 25 valuation, profitability, leverage, growth and cash-flow ratios from the latest fiscal year or the trailing four quarters, each with its definition, and why any one is null |
| `score_accounting_quality` | Piotroski F with how many of its nine signals could be computed, Altman Z with its zone in any of three variants, Beneish M with its eight indices and flag, and Sloan accruals |
| `compare_peer_fundamentals` | A company's ratios against peers you name: the peer median, the target's percentile and robust z, its gap to the median and whether that side is the favorable one, with any peer that could not be scored named |
| `get_corporate_actions` | Dividends per share on their ex-dates and splits as new shares per old, over a window |
| `get_earnings_dates` | Recent and upcoming earnings dates with the EPS estimate, the reported EPS and the surprise -- the events `run_event_study` takes |
| `build_stock_tearsheet` | One stock on one page: a year's return, volatility, drawdown, beta and momentum, then valuation, quality, growth, balance sheet, accounting scores and the next earnings date |

The library functions are in `standard_quant_tools.equity`
(`price_factors`, `relative_strength`, `normalize`, `composite`,
`factor_evaluation`, `event_study`) and take wide date-by-ticker
DataFrames; `fundamentals`, `accounting_quality` and `peers` take a
`data.statements.FinancialStatements`. All are usable without the agent
surface.

---

## 2. A workflow

```text
data:      fetch_returns_panel(tickers=[...200 names..., "SPY"])  -> returns_ref
equity:    map_ticker_sectors(tickers=[...])                      -> groups
equity:    compute_price_factors(returns_ref, benchmark="SPY")    -> one score panel per factor
equity:    normalize_score_panel(momentum, steps=["winsorize", "group_demean", "zscore"], groups)
equity:    evaluate_factor_panel(scores_ref, returns_ref, horizon=21)   -> is there anything here?
equity:    combine_factor_scores({momentum, low_volatility, ...}, weights) -> composite + why
portfolio: construct_weights_from_scores(scores_ref=composite)    -> weights you can inspect
backtest:  convert_reference -> run_signal_panel_backtest         -> only then a P&L
```

Each arrow is a reference, so nothing bulk crosses the conversation, and
each stop is a place to look before going on.

---

### From daily bars to a research universe

Use daily bars with comparable currencies and consistent price and volume
units. Split-adjusted closes avoid treating splits as price moves in
breadth and return-based liquidity statistics. Verify the price basis of
each source. A daily session label cannot reconstruct a regular-hours
close from a bar that includes other hours.

```python
from standard_quant_tools.agent.runtimes import resolve


def study_universe(prices, actions, history, run_id):
    call = resolve("equity").dispatch
    bars = {"price_panel_ref": prices, "run_id": run_id}
    ret = call("build_equity_total_returns", {
        **bars, "name": "holder", "calendar": "XNYS", "actions": actions,
        "price_basis": "split_adjusted", "dividend_basis": "split_adjusted",
    })
    screen = call("compute_equity_liquidity", {
        **bars, "name": "activity", "calendar": "XNYS",
        "window": 20, "min_coverage": 0.90, "min_adv": 5_000_000.0,
    })
    mask = screen["eligibility_ref"]
    breadth = call("analyze_market_breadth", {
        **bars, "name": "breadth", "eligibility_ref": mask,
    })
    rotation = call("measure_sector_rotation", {
        "returns_ref": ret["returns_ref"], "run_id": run_id,
        "sector_history": history, "eligibility_ref": mask,
        "window": 20, "min_members": 2, "name": "sectors",
    })
    return ret, screen, breadth, rotation
```

**Cash and share counts.** Supply one `get_corporate_actions`-shaped
schedule per symbol, including empty schedules for names without events.
A split ratio is new shares per old share. On raw closes the daily gross
return equals `ratio × (close + cash) / previous_close`. Use
`dividend_basis="ex_date"` for cash per share after any same-day split.
With split-adjusted closes the ratio is already reflected and cash must
use the same split adjustment horizon. Yahoo's per-share history reflects
later splits, even beyond a requested end date. For example, an original
$2 distribution followed by a two-for-one split can appear as $1. Applying
$1 directly to the original $100 close understates that day's return by
one percentage point. Dividend-adjusted prices would double count cash
and are refused. Missing adjacent closes leave missing returns.

**Eligibility.** `metrics_ref` holds average daily traded value, absolute
return per million traded (Amihud), zero-return and zero-volume fractions,
coverage, observation counts and exclusion reasons. `scores_ref` ranks
qualified names by traded value when any qualify. `eligibility_ref` is the
binary mask. The calculation includes the completed session. Use
[point-in-time joins](15_modeling.md#using-market-measurements) for
predictors. Liquidity measured at today's close cannot justify trading
at the start of today.

The Amihud calculation is shared with modeling, backtesting and
microstructure. A no-volume session has no impact measurement. A missing
close breaks adjacent returns. The equity screen reports the number of
usable observations within each session window. The microstructure
summary rolls over valid observations, while the backtest requires a
complete window. Compare the denominators before comparing levels.

**Participation and rotation.** Breadth uses the current close and its
eligible names. Read the denominators alongside advances, declines,
trend participation, breakout counts and the smoothed breadth signal.
Rotation applies eligibility to the next return. Dated membership needs
`entity`, `sector`, `effective_date` and `available_date`. A classification
must be effective at the open and available by the previous calendar day. A null sector
removes the name. A fixed `groups` map applies to the entire sample.
The default benchmark is the equal-weighted mapped and eligible universe.
Sector scores give compounded return less compounded benchmark return.

**Earnings.** Pass `returns_ref` and events with `ticker`, `date`, signed
`surprise` and `timing` to `analyze_earnings_drift`. A before-open release
can affect that day's close. After-close and unknown times move to the
first later session. The event study separates the reaction from later
cumulative abnormal returns for positive, inline and negative surprises.
Use point-in-time estimates to construct surprises. The post-event outcomes
are evaluation data and would leak future information as predictors.

## 3. Price factors

Every factor is computed on date t from returns at or before t only, and a
test perturbs every row after t and checks nothing at or before t moves.
Higher is more attractive in the direction the literature finds:

| Factor | Definition (trading days) | Reference |
|---|---|---|
| `momentum_12_1` | compounded return over t-251 .. t-21, skipping the last month | Jegadeesh & Titman (1993) |
| `reversal_1m` | minus the compounded return over the last 21 days | Jegadeesh (1990) |
| `low_volatility` | minus the annualized standard deviation of the last 63 returns | Ang, Hodrick, Xing & Zhang (2006) |
| `low_beta` | minus the OLS beta against the benchmark over the last 252 days | Frazzini & Pedersen (2014) |
| `residual_momentum` | the stock's drift net of its market exposure over t-251 .. t-21, divided by its residual volatility | Blitz, Huij & Martens (2011) |
| `high_52w_proximity` | price over its 252-day high, in (0, 1] | George & Hwang (2004) |

**Residual momentum is a one-factor simplification** of Blitz, Huij and
Martens, who used three Fama-French factors; the warning says so. It keeps
the fitted intercept in the residual on purpose: fitting an intercept on
the same 252 days makes the residuals sum to zero over the window, and
their sum over t-251 .. t-21 would then be minus the last month's -- a
one-month reversal in disguise. A test plants a leveraged name with no
alpha in a rising market: it wins raw momentum and does not win residual
momentum.

**The benchmark** is a column of the returns panel (`benchmark="SPY"`),
excluded from the names scored. Without one, the market is the
equal-weighted mean of every column, which includes the names being
scored, and the warning says that too. A window counts only when at least
80% of its returns are present; otherwise the score is null, never zero.

---

## 4. Cleaning and combining scores

`normalize_score_panel` applies its steps within each date, in the order
given, so a date's result depends only on that date's row:

- `winsorize` clips to the date's quantiles (1% and 99% by default);
- `zscore` subtracts the date's mean and divides by its standard deviation;
- `rank` maps to percentile ranks centred on zero, in [-0.5, 0.5];
- `group_demean` subtracts each sector's mean. A name with no sector, or
  alone in its sector, becomes null: it has no sector-relative position,
  and pooling unclassified names into one "Unknown" group would invent a
  factor out of ignorance;
- `residualize` keeps the residual of a per-date regression on the
  exposure panels you name (for instance the `low_beta` panel), so the
  score carries none of them.

The result reports the mean per-date correlation with each exposure and
the mean R^2 on the sector dummies, both of which should be about zero
after the step meant to remove them. The tests plant a sector effect
(R^2 above 0.8 before, under 1e-12 after) and an exposure (correlation
under 1e-12 after, with an orthogonal signal's ranks kept exactly).

`combine_factor_scores` standardizes each panel per date, weights it, and
sums. The weights are yours and are normalized to sum |w| = 1; a negative
weight uses a factor inverted. Each top name's contributions add up to
its composite bit for bit, because the composite is built as their running
sum. With `missing="renormalize"` a name missing a factor is scored on the
ones it has, scaled so its weights still sum to one; with the default
`require_all` it gets no score. Two factors whose rank correlation,
signed by their weights, averages above 0.7 are flagged: they are one bet
counted twice.

**The weights are not searched for.** Choosing the weighting with the
best backtest is selection on the test set; the library measures a
composite you chose and leaves choosing to you.

---

## 5. Did the score predict anything?

`evaluate_factor_panel` scores date t against the compounded return over
t+1 .. t+horizon, never including t. A test plants a score equal to the
same day's return (IC about zero) and one equal to the next day's (IC of
one to 1e-12). On every evaluated date it takes the cross-sectional rank
(or Pearson) correlation, and reports:

- **mean IC, its standard deviation and ICIR** (per period, and annualized
  by sqrt(252 / horizon));
- **a Newey-West t and p-value** with lag horizon - 1, because forward
  windows that overlap are not independent: at horizon 5 a persistent
  score's naive t is larger than its Newey-West t, and the test checks so;
- **`beats_null`** -- true only when the IC is positive and significant at
  `alpha`; false when it is not significant, or significant the wrong way
  (the score predicts in reverse, and a warning says so); null below 20
  evaluated dates. Quote this, not the mean IC: a positive IC that is not
  significant is not an edge. On pure noise it is true in at most 20% of
  20 seeds at alpha 0.05 in the tests;
- **quantile returns** per horizon window, the long-short spread and its
  Newey-West t, monotonicity across quantiles, and how much of the top
  quantile turns over between non-overlapping dates;
- **IC within each group**, given a sector map: a signal planted in one
  sector only is found there and not in the other.

Dates with fewer than `min_names` names are skipped and counted.

`run_fama_macbeth` regresses forward returns on several characteristics
at once, one cross-section per date, and averages the slopes. With
`standardize` (the default) each characteristic is z-scored within each
date, so a premium is per cross-sectional standard deviation. The tests
recover a planted premium of 0.002 within 0.0003 and find an irrelevant
characteristic insignificant. Characteristics correlated above 0.9 on
average are flagged, because their premia are not separately identified.

---

## 6. Event studies

`run_event_study` takes `(ticker, date)` pairs; day 0 is the first session
on or after the date. Normal returns come from a market model fitted on
the estimation window (-250 to -30 by default), the estimation mean, or
the benchmark itself. Abnormal returns over the event window are averaged
per day and summed into the CAR, which is tested three ways:

- a cross-sectional t on the events' CARs;
- the Boehmer, Musumeci & Poulsen (1991) standardized test, which scales
  each CAR by its own estimation residual volatility with the
  forecast-error adjustment, and so survives an event that raised
  volatility;
- a two-sided sign test on the share of positive CARs.

A planted +5% day-0 jump on 40 events gives a CAR of about 0.05 with t
above 4; placebo dates are significant in at most 3 of 10 seeds; and a
day-0 move that is only the market moving the stock through its beta is
not abnormal under the market model. Events are skipped, each with its
reason, when the ticker is unknown or is the benchmark, the date is
outside the panel, the estimation window is short, the event window runs
off the panel or holds a missing return, or the event repeats.

**Events on the same date are not independent.** Their abnormal returns
share that day's market news, which inflates every t above; the result
counts how many events share a day 0 and names the most crowded date.

Supply events and release timing for historical studies. `get_earnings_dates`
can return a single tentative date from Yahoo's current calendar if the
history service fails. A warning identifies this case. The calendar supplies
neither historical surprises nor release times.

---

## 7. One company's fundamentals

These seven tools take a ticker and ask the data provider. **Every figure
is today's:** Yahoo serves the latest restated statements with no filing
date, the market value is today's and so is the sector. Each result says
so, and none publishes a panel a backtest could read, because a history
built from restated figures knows things nobody knew at the time. The
point-in-time route is the modeling runtime's Polygon features, which
carry each filing's date ([15_modeling.md](15_modeling.md)).

- **Statements** use one vocabulary of 34 line items (`revenue`,
  `operating_income`, `total_debt`, `free_cash_flow`, ...). A line the
  provider does not serve is absent, never zero; outflows such as capex
  and dividends are positive.
- **Ratios** come from the latest fiscal year, or with
  `frequency="quarterly"` from the sum of the last four quarters, which
  must be consecutive (a gap is refused rather than summed). Averages such
  as ROA's assets use the balances at both ends of the same twelve months.
  A ratio that is not meaningful is null with its reason: P/E on negative
  earnings, enterprise value with no debt or cash reported.
- **Accounting scores** report their parts. Piotroski F reports
  `max_possible` -- 6 of 7 computable signals is not 6 of 9. Altman Z's
  original model is for public manufacturers; `private` (Z') and
  `non_manufacturer` (Z'') use their own weights and cutoffs. Beneish M
  flags above -1.78 and lists any index it could not compute. One score
  that cannot be computed becomes a warning; the others still report.
- **Peers** are the ones you name. The comparison is against their median
  with a robust z (median absolute deviation, scaled by 1.4826), and
  `favorable` reads the same way for every ratio: a lower P/E, a higher
  margin, less leverage. `same_sector_only` keeps peers in the target's
  provider sector.

---

## 8. What every result admits

- **The universe is today's names.** Any panel you fetch is the list of
  tickers you chose today, so names that were delisted or acquired are not
  in it. Every factor and evaluation result carries this warning; a
  backtest over it is optimistic by the return of the names that died.
- **The sector map is today's classification**, applied to every date, and
  providers disagree on taxonomy (Yahoo's sectors, GICS from Bloomberg,
  SIC from Polygon). Results that use a map say so.
- **A rank over a handful of names is noise.** Below ten names the factor
  tools warn.
- **How many scores were tried.** Evaluating twenty factors and quoting the
  best is a multiple-testing problem; `get_deflated_sharpe_ratio` and
  `compare_signals` in other runtimes account for it.

---

## 9. What is not here

- **A fundamentals factor history.** The fundamentals tools describe one
  company today; a value or quality panel over past dates needs filing
  dates, which only the modeling runtime's point-in-time route has.
- **Weights.** `construct_weights_from_scores` and `optimize_portfolio` in
  `portfolio` turn a score panel into a book.
- **A P&L.** `run_signal_panel_backtest` in `backtest`, after
  `convert_reference` turns scores into signals.
- **Choosing for you.** No tool here searches weights, factors or windows
  for the best result.

---

## Related

- [19_runtimes.md](19_runtimes.md) — runtimes, references and how results cross between them
- [20_tool_index.md](20_tool_index.md) — every tool's exact description and arguments
- [05_portfolio.md](05_portfolio.md) — from scores to weights
- [24_overfitting.md](24_overfitting.md) — counting the trials behind a chosen score
- [15_modeling.md](15_modeling.md) — the dataset route, with point-in-time fundamentals
