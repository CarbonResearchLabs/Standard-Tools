<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.svg">
  <img src="assets/header-light.svg" alt="Standard Quant Tools documentation" width="100%">
</picture>

<sub>[Standard Quant Tools](../README.md) · [Documentation](README.md)</sub>

# <img src="assets/chip-21.svg" height="28" alt=""> Derivatives

Twenty-seven tools cover option pricing, chains, hedging, book risk and
fixed versus floating interest rate swaps.

For European Black-Scholes-Merton prices, Greeks and implied volatility,
see [Options](12_options.md). For Black-76, Bachelier or a binomial
lattice use `get_option_pricing`. The examples below use the same
typed dispatcher as the other derivatives tools.

## Option chains and surfaces

Start with a local CSV or Parquet file under `SQT_RUNS_DIR` or a configured
`SQT_EXTERNAL_DIRS` directory. Use string `contract_id` values. Each quote
needs `quote_time`, `available_time`, `bid` and `ask`. Prices are per unit.
Supply `underlying`, `expiry_time`, `strike`, `option_type`, `exercise_style`
and `multiplier` on each row or in `definitions_path` keyed by contract
and availability time. Every timestamp needs a timezone.

When both clocks tie for the same contract, supply `quote_sequence` as a
nonnegative integer on every row. Capture the sequence in the original
feed order before filtering or sorting. The highest sequence wins only
within a tie. Without a reliable ordering, the snapshot rejects the tie.

For [OPRA definitions](https://databento.com/docs/datasets/opra-pillar),
interpret the expiration as a date and determine the settlement time and
time zone from the contract. Verify the deliverable, especially for
adjusted contracts. The DBN value `2147483647` for an unspecified
multiplier is invalid for valuation.

`build_option_chain` takes a single underlying and an explicit decision
time. Supply spot and continuously compounded annual rates known at that
instant. The snapshot respects publication times as well as quote times.
A change in contract terms requires a fresh quote. Review the status
counts for crossed, stale and unsupported rows before using the results.
The chain carries bid, midpoint and ask IV, midpoint Greeks, forward and
log-moneyness. Expiries use ACT/365F.

The batch valuation uses European exercise. For example, [standard US
equity options](https://www.theocc.com/clearance-and-settlement/clearing/equity-options-product-specifications)
allow early exercise. American contracts require `approximate_american=True`
and the resulting IV and Greeks omit that right. Use the actual multiplier
for each position and check adjusted deliverables separately.

The following function takes a path to prepared European quotes and a
fresh run ID. The numbers illustrate the input units.

```python
from standard_quant_tools.agent.runtimes import resolve


def inspect_chain(path, run_id):
    call = resolve("derivatives").dispatch
    chain = call("build_option_chain", {
        "quotes_path": str(path), "underlying": "XYZ",
        "as_of": "2025-06-02T14:30:00Z", "max_quote_age": "30s",
        "spot": 100.0, "risk_free_rate": 0.04, "dividend_yield": 0.01,
        "run_id": run_id, "name": "quotes",
    })
    ref = chain["ref"]
    candidates = call("screen_option_contracts", {
        "chain_ref": ref, "option_type": "put", "target_abs_delta": 0.25,
        "min_days": 20.0, "max_days": 60.0, "max_relative_spread": 0.10,
    })
    surface = call("analyze_option_surface", {
        "chain_ref": ref, "tenors_days": [30, 60, 90],
        "run_id": run_id, "name": "surface",
    })
    return candidates, surface
```

The screen ranks the contracts that meet the constraints. Its display
limit leaves the full chain intact. The surface uses the full chain,
preferring out-of-the-money quotes. It interpolates total variance at
fixed log strike over forward and then across adjacent expiries. It
leaves unsupported values missing. With wing distance `h`, skew is
`(right_iv - left_iv) / (2h)` and curvature is
`(right_iv + left_iv - 2 × atm_iv) / h²`. Check calendar, vertical
spread and butterfly diagnostics before using a row. Pass `surface_ref`
to [point-in-time modeling](15_modeling.md#using-market-measurements).

Two additional studies use the observed strike grid directly.

- `analyze_implied_distribution` estimates risk-neutral tail probability
  bounds from adjacent call spreads. It uses the earliest expiry by
  default. Check the unresolved left and right tails before interpreting
  interior mass. The bounds describe model prices, not historical odds.
- `estimate_implied_variance` integrates out-of-the-money premiums over
  common strike-to-forward coverage. It interpolates total variance to
  the requested maturity and reports each slice and its weight.
  Unquoted tails contribute nothing. Short strike ranges can materially
  understate full-strip variance.

`fetch_ohlcv` can retrieve one option contract by symbol. A parent
identifies multiple contracts, so the OHLCV route refuses to merge
them into one price history. The local chain workflow requires quotes
and terms supplied by the caller.

## Exercise and implied volatility

Use the observed premium to infer American volatility. To study early
exercise at a specified volatility, use the same terms and supply that
volatility directly.

```python
from standard_quant_tools.agent.runtimes import resolve

derivatives = resolve("derivatives")
terms = dict(spot=100.0, strike=105.0, option_type="put",
             time_to_expiry=0.5, risk_free_rate=0.05, dividend_yield=0.0)
iv = derivatives.dispatch("american_implied_volatility",
                          dict(terms, option_price=8.0, steps=400))
exercise = derivatives.dispatch("analyze_american_exercise",
                                dict(terms, volatility=0.20, steps=400))
```

Both calls reuse the binomial pricer. The early exercise premium compares
American and European prices at the same resolution. Compare
`continuation_value` with `intrinsic_value` to see the choice at inception.
The rate, volatility and continuous dividend yield are annual decimals.
A known cash dividend requires a different model.

Check `at_bound` before using an implied volatility. A bound can leave
the answer unidentified. `converged` on the inversion describes the
numerical solve. Check `grid_converged` separately. It tests the price
change at twice the steps and the European lattice error against
`grid_tolerance`, an absolute price tolerance. Choose 10 to 2,000 steps.
An off-grid American quote can fail the fit even if it passes the price
bounds. The search stops at 500% annual volatility.

## Discrete path pricing

```python
asian = derivatives.dispatch("price_path_dependent_option", dict(
    terms, payoff="asian_arithmetic", volatility=0.20,
    observations=[0.05, 0.25, 0.5], pairs=16384, seed=20))
knockout = derivatives.dispatch("price_path_dependent_option", dict(
    terms, payoff="down_out", barrier=85.0, volatility=0.20,
    observations=90, pairs=16384, seed=20))
```

The risk-neutral lognormal model takes a count of equally spaced future
observations or strictly increasing positive year fractions ending at
expiry. Arithmetic and geometric Asians average future fixings only.
The fixed-strike `lookback` uses the monitored maximum for a call and
minimum for a put. Lookbacks and `up_in`, `up_out`, `down_in` and
`down_out` barriers include inception. Touching counts. Crossings
between observations do not count. There is no rebate.

Each independent draw produces two antithetic paths. Standard errors
use the pair averages. `asian_arithmetic` uses a geometric Asian control
and returns the raw estimate and error for comparison. `asian_geometric`
also reports its analytical reference. Delta uses the same draws at
spot bumps of ±0.1%. Check warnings about rare payoffs and bumps that
cross the barrier. A sampling interval cannot account for a different
monitoring convention or a misspecified model.

## Synthetic forwards and box financing

Pass the reference from `build_option_chain` to the same runtime.

```python
def financing(chain_ref):
    return derivatives.dispatch("analyze_option_financing", dict(
        chain_ref=chain_ref, expiry_days=30, strike_steps=2,
        fee_per_contract=0.50, max_quote_age_seconds=15.0,
        max_leg_skew_seconds=2.0, limit=10))
```

At the nearest expiry the tool pairs each call with its put. It uses
opposite sides of the quotes and includes opening fees. The intersection
of the resulting forward intervals runs from `forward_lower` to
`forward_upper` when `common_forward` is true. `model_outside_pairs`
counts individual intervals that exclude the supplied carry forward.
Check clock skew, carry assumptions, contract terms and the underlying
spread before interpreting a discrepancy.

To compare both sides of an observed forward, supply `forward_quote` with
`underlying`, `expiry`, `as_of`, `bid` and `ask`. Match the chain underlying
and exact option expiry. Both timestamps need time zones. Use the time the
quoted market was known and apply the same age limit as for the options.
When using [Databento BBO on interval](https://databento.com/docs/schemas/bbo),
`ts_recv` marks the interval end. `ts_event` belongs to the last trade.
Allow for actual publication latency when choosing the cutoff.

`forward_comparison` counts synthetic asks below the forward bid,
synthetic bids above the forward ask and intervals overlapping the
forward range. Touching counts as overlap. `joint_overlap` requires one
price consistent with all compared intervals and the observed forward.
It is null when no pair passes the skew limit against the observed quote.
These exclusions leave the four-leg box sample unchanged.

A box joins strikes separated by `strike_steps` intervals on the
matched grid. At each eligible pair the tool uses four opening fees and
ranks boxes by the gap between borrowing and lending rates. For time
`T` in years and width times multiplier `W`, the continuously compounded
rates are `log(W / credit) / T` and `log(W / debit) / T` respectively.
Nonpositive cash amounts are excluded. A fixed payoff assumes European
exercise, identical deliverables and matching settlement. Early assignment,
depth, margin and execution latency can change the economics.

## Integer hedge orders

```python
plan = derivatives.dispatch("plan_option_hedge", dict(
    spots={"ABC": 100.0}, rates={"ABC": 0.05},
    options=[dict(underlying="ABC", option_type="put", strike=105.0,
                  volatility=0.20, time_to_expiry=0.5,
                  multiplier=100.0, quantity=2.0)],
    hedges=[dict(name="stock", underlying="ABC", lot_size=5,
                 max_buy_lots=30, max_sell_lots=30, cost_per_unit=0.01)],
    weights={"delta_units": 1.0}, max_cost=2.0,
    max_gross_notional=15000.0))
```

Stock candidates omit option terms. Option candidates include the terms
and multiplier of a contract. The planner uses European model marks,
keeps each underlying separate and minimizes weighted absolute deviations
from targets plus `cost_weight` times estimated costs. The default weights
cover delta and gamma for a 1% spot shock and vega for one volatility
point. A supplied weight map replaces them. Unspecified targets are zero.

Fees apply per share or contract. Basis-point costs use trade value.
The gross limit counts spot times absolute controlled units, including
option multipliers. No trade is a feasible choice. Review the residuals
and limits. Large searches can return `exhaustive=False`, so the plan
may admit improvements. Use `stress_option_book` for full repricing.

## Fixed versus floating swaps

```python
period = dict(start_date="2027-01-01", end_date="2028-01-01")
swap = derivatives.dispatch("price_interest_rate_swap", dict(
    valuation_date="2026-12-31", notional=1_000_000.0, direction="pay_fixed",
    fixed_rate=0.04, fixed_day_count="30/360", floating_day_count="ACT/360",
    fixed_periods=[period], floating_periods=[period],
    discount_curve={"2028-01-01": 0.045}))
```

Supply adjusted dates and contiguous accruals with matching leg endpoints.
The floating leg uses simple term resets. Compounded overnight coupons are
outside this model. Payments on or before valuation have settled. For each
unpaid past reset supply the observed `fixing` excluding any `spread_bps`.
An omitted same-day fixing uses a projection with a warning.

Curves map dates to continuously compounded ACT/365F zero rates. The
pricer interpolates log discount factors and refuses extrapolation. Pass
`projection_curve` for separate forward rates. Dirty PV is the signed PV
of unpaid coupons, clean PV removes signed accrued interest, and `par_rate`
sets dirty PV to zero when there are remaining fixed payments.
`fixed_coupon_pv01` uses a one basis point increase in the coupon. `dv01`
uses a one basis point decrease across zero curves. The buckets split
first-order risk by curve and node.

## The three misreadings these tools exist to prevent

Each of these is a number that looks self-explanatory and is not. They are
called out in the tool descriptions themselves, because the description is
what a model reads before choosing.

### Volatility means different things to different models

The lognormal models — Black-Scholes and Black-76 — take a **relative**
volatility, a fraction of the underlying per year. Bachelier takes an
**absolute** one, in the underlying's own units.

Passing `0.30` to Bachelier on an $80 future means thirty cents of annual
volatility, not 30%, and the resulting price is wrong by two orders of
magnitude. No type system catches this: both are positive floats in the same
range. `get_option_pricing` says so in its description, and it remains the
easiest way to get a badly wrong number out of this library.

Only the **binomial** lattice prices early exercise. `american=true` on any
other model is refused by name rather than pricing a European option and
letting the early-exercise premium go missing — which is largest exactly where
it matters, deep in the money on a dividend payer.

The lattice's backward induction runs in the native extension when it is
built, with the same price, delta and gamma as the numpy loop on x86: an
American option at the default 200 steps prices in 0.04 ms rather than
1.1 ms, and at 2,000 steps in 2.5 ms rather than 18 ms. At 5,000 steps the
far out-of-the-money nodes reach subnormal values (below 2.2e-308) and both
paths slow to 45–67 ms.

Bachelier also has **no dividend term** — it prices a forward-like normal
underlying — so `price_option(model="bachelier", dividend_yield=...)` is
refused by name rather than pricing as if the dividend were zero. It used
to discard the dividend silently, with `notes` empty; pass
`dividend_yield=0` and a forward that already carries the dividend, or
use a lognormal model. **Black-76 refuses it for the same reason**: it
prices an option on a forward, which already carries the dividend, and a
yield passed to it was replaced by zero — `q=0` and `q=0.08` returned the
same price with `notes` empty. Pass the forward with `dividend_yield=0`, or
use `black_scholes` with the spot and the yield.

**The rate is bounded like the yield.** `risk_free_rate` is refused unless
finite and within ±10 (1,000%), on magnitude and never on sign, on every
tool here and in the library underneath; a NaN rate used to price to a null
with no warning, and `-1e300` escaped as a bare `OverflowError`. Each
`rate × time_to_expiry` is refused above 700 too, because both factors can
be inside their bounds while `exp()` of the product overflows (`r=-9` at
`T=100`).

### The expected move is not a bound

`get_expected_move` returns a **one standard deviation** move. It gets
quoted as "the expected move" and then read as a ceiling — and under the
model's own assumptions it is exceeded about 32% of the time, roughly one
earnings print in three.

Both conventions are returned, because two circulate and they differ by 20%:

| Convention | Formula | What it is |
|---|---|---|
| One standard deviation | `S · σ · √T` | The distributional statement |
| Straddle approximation | `0.8 · S · σ · √T` | What the at-the-money straddle costs |

A strategy that sells the straddle because "the move is priced at 5%" is
short exactly the third of the distribution that exceeds it. Pass
`realized_moves` — past absolute moves over the same horizon — to get the
**historical** exceedance rate rather than the lognormal one, which is the
number that would actually have decided the trade.

### A calendar spread prices the forward vol, not the difference

30-day implied at 25 and 60-day at 28 does not offer you 28 for the second
month. Total variance adds across time, so the second month is offered at
whatever makes the arithmetic work:

```
√((0.28² × 60 − 0.25² × 30) / 30) = 0.307
```

`analyze_vol_term_structure` returns that number. Trading off the quoted
levels rather than the forward can reverse the sign of the position. When
the forward *variance* comes out negative the quotes admit a calendar
arbitrage — which in practice means one of them is stale, and the near
expiry is usually the illiquid one.

## Greeks beyond the first order

`get_option_pricing` returns delta, gamma, vega, theta and rho — today's
risk — from every closed-form model (theta per calendar day; it used to be
null for all but the default Black-Scholes path). The binomial lattice
returns delta and gamma only, and its `notes` say why. `get_option_greeks`
returns how that risk **changes**, which is what actually gets a hedged
position into trouble.

| Greek | What it measures | Why it matters |
|---|---|---|
| **vanna** | ∂delta/∂vol | A short-vol book that is delta-flat today is not delta-flat after a vol spike |
| **volga** | ∂vega/∂vol | Vega peaks at the money, so a wing's vega *grows* as vol rises — why short wings lose more than the vega number suggested |
| **charm** | ∂delta/∂time | Why a Friday delta-flat book opens Monday short with no move in the underlying |
| **speed** | ∂gamma/∂spot | The size of the rehedge on a large gap |

**Units are stated per greek in the result**, because there is no convention
and the mismatch is a real source of error. Vega and volga are per one
volatility *point* (0.01); theta and charm are per calendar day.

Every one of these is validated against a central finite difference of the
first-order greek it differentiates — the analytic form and the numerical
derivative share no code, so agreement to 1e-9 means the algebra is right
rather than merely self-consistent. See
`tests/analysis/test_derivatives.py`.

**The honest limit:** every greek here is the derivative of one model at one
volatility. A real book has a smile, and the market does not shift every
strike's vol by the same amount — so summing vega across strikes and
multiplying by an expected vol move overstates the P&L.

## Surface consistency

### `check_put_call_parity`

`C − P = S·e^(−qT) − K·e^(−rT)` is a **model-free** identity. It follows
from the payoffs alone and holds under any distribution, whatever the
volatility and whatever the model — which is what makes it the right first
check on a quoted chain. A violation is a data problem or an opportunity,
never a modelling disagreement.

**The usual cause is not arbitrage.** In order of likelihood: the two quotes
carry different timestamps, one leg is a last-traded price standing in for a
mid, the dividend assumption is wrong, or the underlying is hard to borrow —
in which case the apparent violation is exactly the borrow cost. The result
returns the **implied dividend yield** and the **implied forward** so the
cause is identifiable rather than merely flagged.

### `fit_volatility_smile`

Fits the smile as a quadratic in **log-moneyness**, not in strike. The smile
is approximately symmetric in `log(K/F)` and emphatically not in `K`: a
parabola in strike puts its vertex at a fixed price, so the same shape refit
after a 10% rally reports a different skew.

The three coefficients are the three things a trader quotes — `atm_vol` is
the level, `skew` is the slope at the money (per unit of log-moneyness, so
comparable across expiries and underlyings), and `curvature` is what a
butterfly prices.

**Arbitrage is checked, and it is concavity that breaks the density.** This
is the opposite of the intuition that a "violent" smile is the dangerous
one. Durrleman's condition carries a `+w''/2` term, so a strongly *convex*
smile pushes it further above zero; a butterfly arbitrage is literally a
concave price in strike. Measured: a smile with a curvature of +25 passes
the check and one with −4 fails it.

The fit **does not extrapolate**. A quadratic continued into the wings
reaches negative variance at an ordinary distance from the money. The
fitted range is returned as `strike_range`, and no tool evaluates the
quadratic for you — a caller evaluating the coefficients must stay inside
that range.

**Five distinct strikes, not five quotes.** Six quotes at two strikes used
to pass the minimum and come back with `r_squared` 1.0 and a curvature from
the minimum-norm solution of an underdetermined fit. `n_strikes` now counts
distinct strikes and `n_quotes` the rows; repeated quotes at one strike are
still fitted. **A flat smile is a perfect fit**: its total sum of squares is
float residue, which reported `r_squared = -8.00` on `[0.45]*7` and warned
that a quadratic did not describe it; a constant smile fitted to float
precision now reports 1.0 and no warning.

**Quote maps refuse keys that are the same number.** `implied_by_expiry` and
`current_implied` are keyed by numbers written as strings, and `'0.25'` and
`'0.250'` used to collapse into one key, the later quote silently replacing
the earlier. They are refused naming both keys. `current_implied` horizons
must be whole trading days: `'21.7'` was truncated to 21 and replaced the
real 21-day quote.

**A violation is reported where a trader can act on it.** Each entry in
`arbitrage_violations` carries `moneyness` (`K/F`) and `strike` in the
underlying's own units, nearest the money first. The moneyness used to be
reported under a field named `strike`, so a trader was told the arbitrage
sat at "k=1.00" while `strike_range` in the same payload said `[300, 370]`.

## What the hedge costs

### `simulate_delta_hedge`

A continuously hedged option earns `(σ_realized² − σ_implied²)` times the
dollar gamma, integrated over its life. That expectation is known in closed
form. What the closed form does not give you is the **dispersion**, and the
dispersion is what decides whether the trade is sized correctly.

**Discrete hedging error scales as 1/√n, not 1/n.** Going from daily to
twice-daily rehedging cuts the standard deviation of the P&L by 29%, not by
half — while doubling the transaction cost. That tradeoff is the reason to
simulate rather than compute, and the test suite measures the exponent
rather than asserting it.

Path dependence is the other half. The same realized volatility earns
different amounts depending on *where* the underlying spent its time: gamma
is concentrated at the money, so a path that oscillates around the strike
collects far more than one that trends away and realizes the same vol.

The sign convention is stated in every result — **short the option,
delta-hedged long** — because "the hedged P&L" is ambiguous and the sign
flips with it.

### `get_option_risk_scenarios`

A full **revaluation** grid over spot and volatility, not a delta-gamma
approximation of one. Measured error of the Taylor estimate on a long call:

| Spot move | Delta-gamma error |
|---:|---:|
| 10% | 1.2% |
| 20% | 5.0% |
| 30% | 11.1% |

The error grows with the cube of the move, which is why a stress test built
on greeks understates a real gap — exactly the scenario a stress test exists
for.

**The two axes are shocked independently and the market does not move that
way.** Equity vol rises when spot falls, reliably enough that "spot −20%,
vol unchanged" is a cell in the table and not a state of the world. Read the
down-spot/up-vol diagonal rather than a row.

### `aggregate_option_book`

The greeks of a whole book rather than of one contract: options and shares
on several underlyings, each option line priced by the batched
Black-Scholes-Merton kernel and turned into a position by its contract
multiplier and quantity. Per line, per underlying and for the book it
reports the dollar delta (Δ · S · multiplier · quantity), the dollar gamma
per 1% move (Γ · S² / 100 · multiplier · quantity, the change in dollar
delta when the underlying moves 1%), the dollar vega per volatility
point, the dollar theta per calendar day (the annual theta / 365) and the
dollar rho per 1% of rate. Given each underlying's beta to an index, the
beta-weighted delta Σ β_i · Δ$_i is the book's exposure in index-equivalent
dollars. A line can give its expiry as a date with a `valuation_date`,
converted ACT/365F — the basis the per-day theta uses.

**The multiplier is required.** 100 shares a contract is the convention
of US equity options, not a fact: index, mini, futures and adjusted
contracts differ, and every dollar greek scales with it, so a line without
one is refused rather than priced at 100. Spots, rates, dividend yields
and betas are the caller's; an underlying given no yield is priced as a
non-payer and the warnings name it.

The book is also revalued in full at each spot shock (default ±1, 2, 5 and
10%, every underlying moving by the same percentage at once, with
volatility, rates and time held) beside the delta-gamma estimate
Δ·dS + Γ·dS²/2, and the error between them is reported per shock, per
underlying and for the book. It is the Taylor remainder, speed · dS³ / 6
to leading order, so it shrinks like the cube of the shock: noise at 1%,
and at 10% on short-dated options the number to read is `full_pnl`.
Summing across underlyings adds dollars to dollars, and two totals carry
an assumption: the book's dollar gamma is for every underlying moving 1%
together, its vega for every volatility rising one point together.

Planted: one option's dollar greeks are the closed forms times multiplier
and quantity to 1e-12; a conversion (long a call, short the put at the
same strike, short the shares the contracts control) has a book delta of
zero, gamma and vega of exactly zero, is worth −K e^{−rT} per unit and
does not move under full revaluation at ±50%; the delta-gamma error falls
by 8 when the shock halves.

## Chains, grids and the gamma flip

A chain may contain hundreds of
contracts and a gamma profile is a chain on a grid of spots, so
`analysis.options_batch` prices them in one call —
`implied_volatility_batch`, `black_scholes_greeks_batch` (per contract, or
every contract at every spot with `grid=True`) and `zero_gamma_spot`. They
are library functions, not tools; [12_options.md](12_options.md#whole-chains-in-one-call)
is their reference. Their contract, in brief:

- **The same numbers.** Each contract gets exactly what
  `implied_volatility`, `option_greeks` and `price_option` return for it —
  the same volatility, iteration count, converged flag, greek set and units —
  from a compiled kernel or, without the extension, a numpy fallback held to
  the same results.
- **A bad quote is a reason, a bad input is a refusal.** A price of zero, a
  missing (NaN) price, one outside the no-arbitrage bounds or one only a
  volatility past 500% reproduces comes back as that contract's `reason`
  with a NaN volatility; the rest of the chain is solved. A spot, strike,
  time or rate outside the pricing domain refuses the batch with the scalar
  function's own `ValidationError`, naming the contract.
- **The gamma flip is found or declared absent.** `zero_gamma_spot` scans
  the book's net signed gamma (`Σ quantity × gamma`, signs the caller's
  convention) across a bracket, refines each sign change by Brent's method,
  and returns `zero_gamma_spot=None` with the reason when the book is long
  or short gamma everywhere in the bracket — it does not invent a crossing.

`simulate_delta_hedge` and `get_option_risk_scenarios` now price through
the batch, with identical results. The hedge values every path's delta at a
rebalance in one call — 21 calls for the default run where it made 10,500,
79 ms to 3.5 ms — and the scenario grid is revalued in one. The normals are
still drawn path-major and each path's arithmetic is the old loop's, so a
seed reproduces the P&L it always did. `analyze_option_strategy` keeps one
call per leg: a structure has too few legs for a batch to pay. Numbers:
[16_performance.md](16_performance.md#option-chains).

### Stress, attribution and gamma

All three tools use signed option quantities and a positive multiplier
per contract. Supply one spot per underlying. Use decimal volatility
and annual rates, and give each leg a time to expiry in years or an
expiry date with a common valuation date.

- `stress_option_book` fully reprices each combination of proportional
  spot shock, additive volatility shift and elapsed days. A shift of
  `0.05` adds five volatility points. Separate rows report stock P&L,
  option P&L, exit costs and net P&L. The horizon stops at the first
  expiry, where expiring options cash-settle at intrinsic value.
- `attribute_option_pnl` takes end spots and one end volatility per
  option in input order. Opening delta, gamma, vega and theta plus the
  residual reconcile to model P&L. Supplying both opening and closing
  marks adds the change in mark versus model. Transaction costs come
  off the total once. Positions are held fixed between observations.
- `find_gamma_crossings` takes one underlying. It returns the same
  signed gamma profile used to bracket roots, including the reason when
  the scan finds none. Finer grids help distinguish nearby crossings.
  The bracket and resolution limit what the scan can detect.

## The tools

| Tool | Answers |
|---|---|
| `build_option_chain` | Which contracts and quotes were usable at the cutoff |
| `screen_option_contracts` | Which contracts meet the delta, expiry, price, spread and age criteria |
| `analyze_option_surface` | Which constant maturities have supported ATM, skew and curvature observations |
| `analyze_implied_distribution` | How tightly the quoted strikes bound the risk-neutral probability above a threshold |
| `estimate_implied_variance` | How much variance the observed option strip supports |
| `stress_option_book` | Which joint shock costs the most after liquidation |
| `attribute_option_pnl` | How much of the move came from Greeks, residual repricing and changes in mark basis |
| `find_gamma_crossings` | Where net signed gamma changes sign inside a bracket |
| `american_implied_volatility` | Infer volatility from an American premium and check whether it is identifiable |
| `analyze_american_exercise` | Compare immediate exercise, continuation and European value on the same grid |
| `price_path_dependent_option` | Price discrete Asian, lookback and barrier contracts with sampling error |
| `analyze_option_financing` | Compare synthetic forward intervals and four-leg box borrowing and lending rates |
| `plan_option_hedge` | Size stock and option trades in whole lots with cost and notional limits |
| `price_interest_rate_swap` | Value explicit fixed and floating coupons and measure risk by curve node |
| `get_option_pricing` | What is this option worth, under four models — and only the binomial lattice takes `american=true`. A dividend yield or borrow rate may be negative within plus or minus ten, on every tool here, because a foreign rate or a convenience yield is one |
| `get_implied_volatility` | What volatility reproduces this price. A price at the no-arbitrage bound has no identifiable volatility: every value at or below the true one reproduces it, so the result carries `at_bound`, `price_error` and a warning that the number is a ceiling |
| `get_option_greeks` | How does the risk change — vanna, volga, charm, speed |
| `analyze_option_strategy` | Payoff, breakevens and aggregate greeks of an arbitrary multi-leg position |
| `fit_volatility_smile` | Level, skew and curvature — and whether the quotes admit a butterfly arbitrage |
| `get_volatility_cone` | Where today's implied sits in this name's own realized history |
| `analyze_vol_term_structure` | Contango or backwardation, and the forward vols a calendar spread prices |
| `check_put_call_parity` | Are these two quotes mutually consistent, and if not, why |
| `get_implied_forward` | The carry forward, with financing, dividend and borrow broken out *(the three sum exactly to `forward − spot`: each is applied to the running forward in the order `components_order` states — financing, then dividend, then borrow. Compounded alone from spot, as they used to be, the cross terms went missing and the three were up to 45% short of the basis they decomposed; `analyze_cash_futures_basis` inherits the same decomposition)* |
| `get_expected_move` | What move is priced — as one standard deviation, not a bound |
| `simulate_delta_hedge` | What the hedge earns, and how widely that varies |
| `get_option_risk_scenarios` | Full revaluation over spot × vol, not a Taylor estimate; takes `dividend_yield` (every cell used to price a non-payer), and the grid is served as a resource link at the default inline limit |
| `aggregate_option_book` | Dollar greeks of a book across underlyings — delta, gamma per 1%, vega, theta per day, rho — with a beta-weighted delta and delta-gamma against full revaluation per spot shock; every option line needs its contract multiplier |

Full argument lists: [20_tool_index.md](20_tool_index.md#derivatives--derivatives).

## Reading payoff bounds

`analyze_option_strategy` reports the highest and lowest signed P&L
observed on the scan. The two unbounded flags use the slope as the spot
price tends to infinity. Add the signed stock and expiring call sizes.
For later calls, multiply each signed size by `exp(-dividend_yield * remaining_years)`
before adding it. Puts contribute zero to this slope.

A positive slope means unbounded profit. A negative slope means unbounded
loss. A short call therefore has unbounded loss even when the custom scan
stays below its strike. A long put has bounded profit even if it reaches
its maximum at the first point of the grid.

The default scan covers zero through twice the larger of spot and the
highest strike, using 801 points. A custom `spot_range` requires at least
three distinct finite, nonnegative prices. The returned curve includes up
to 41 evenly spaced grid indices and always includes both endpoints.

**The strikes are scan points.** An expiry payoff is piecewise linear with
its kinks at the strikes, so its extrema sit at a strike or an edge, and a
grid that stepped over a strike missed the kink: a 99/100.1/101.2 butterfly
reported its peak 8.6% low, at the wrong spot. With the strikes added, max
profit and max loss are exact and a breakeven interpolated between two scan
points is exact too, since no segment straddles a kink. **A stretch of exactly zero P&L is
one breakeven**, at its start, with a warning naming the stretch: a deep
out-of-the-money put whose premium underflowed to 0.0 used to report 760.

**Legs that expire at different times are valued at the first expiry.**
The payoff took every leg's intrinsic value as though all expired together,
so a same-strike calendar's two `max(S−K, 0)` terms cancelled and it read as
a certain loss of its debit at every spot, with no breakeven. When the
option legs carry more than one `time_to_expiry`, the P&L is evaluated at
the earliest: legs expiring then contribute intrinsic value, and each later
leg is marked with Black-Scholes at its remaining time, its own volatility
and the call's rate and yield — the standard calendar and diagonal diagram.
Long a 9-month 100 call against a short 1-month one (spot 100, vol 0.2):
peak **+1.91** at 100, breakevens 96.05 and 104.63, worst case the 4.60
debit. Breakevens on that smooth curve are bisected on the curve itself.
`payoff_basis` (`expiry` or `first_expiry_marked`) and `evaluated_at_years`
say which was done, and a warning names the expiries and the assumption the
mark makes: that volatility is unchanged at the first expiry, which is the
risk a calendar carries.

## Related

- [12_options.md](12_options.md) — the pricing models themselves
- [22_microstructure.md](22_microstructure.md) — what it costs to trade the hedge
- [19_runtimes.md](19_runtimes.md) — why derivatives is its own execution boundary

---

<sub>[Standard Quant Tools](../README.md) · [Documentation](README.md) · by Karan Vora · Apache 2.0</sub>

## Implied and realized variance

`standard_quant_tools.modeling.implied_realized_variance_panel` compares
an option quote to the price path ending at **that contract's expiry**.
Pass a table of quotes, underlying observations and an explicit
`observation_grid` of timezone-aware instants, shared or per entity.

- Each quote supplies `entity`, `quote_time`, `available_time`,
  `expiry_time` and annual decimal `implied_volatility`. Optional
  `bid_iv` and `ask_iv` bound the quoted volatility. Supply a distinct
  `contract_id` to distinguish overlapping contracts.
- For a European option quoted in prices supply `bid`, `ask`, `strike`,
  `option_type`, `risk_free_rate` and `dividend_yield` instead. The
  solver uses continuously compounded decimal rates. Prices outside
  model bounds and failed inversions are rejected.
- The underlying requires `entity`, `observation_time`, `available_time`
  and positive `price`. Entry and expiry must be on the grid, including
  the required observations between them. Late entry information cannot
  establish a trade at the earlier quote.

Total realized variance sums squared log returns on the grid. Annual
variance uses actual elapsed time and a 365-day year by default. Use
`as_of` to enforce the information cutoff. The label becomes available
when the final required underlying observation has been published. Read
the returned `diagnostics` for excluded observations before comparing
the spreads. The result is an ex-post measurement. Contract exercise,
hedging and execution costs require separate modeling.
