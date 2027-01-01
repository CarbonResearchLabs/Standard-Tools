<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.svg">
  <img src="assets/header-light.svg" alt="Standard Quant Tools documentation" width="100%">
</picture>

<sub>[Standard Quant Tools](../README.md) · [Documentation](README.md)</sub>

# <img src="assets/chip-16.svg" height="28" alt=""> Performance

The C++ extension is optional. The workflow tables compare successive
revisions. The [kernel comparison](#compiled-kernels-and-their-fallbacks)
measures compiled code against its Python fallback.
The [benchmark guide](../tests/bench/README.md)
lists the runnable harnesses and the [changelog](../CHANGELOG.md) records
the implementation changes.

## Individual tool, binding and function timings

The [January 2027 results](benchmarks/README.md) include six CSV tables,
the input sizes and the measurement boundaries. Start with
[tool timings](benchmarks/tools.csv) to find slow requests. The
[Python profile](benchmarks/python.csv) and [C++ profile](benchmarks/cpp.csv)
show where the test workloads spent time.

The 179 [native cases](benchmarks/native.csv) took a median **134.06 ms**
per round with one thread and **89.72 ms** with four. Only 26 of the
[56 bindings](benchmarks/bindings.csv) had a lower median with four
threads. Thread counts should reflect the kernel and input size.
All 18 [JIT kernels](benchmarks/jit.csv) matched their Python fallbacks.

The portfolio evaluator now shares each instrument's volatility
history across all score dates. Dates with equal numbers of available
instruments share sizing work. Against revision `0cb5306`, the rank and
z-score variants were 4.33× and 4.38× faster on 42,437 cached Databento
daily bars. Both the weights and diagnostics agreed exactly. The
[comparison table](benchmarks/README.md#prediction-sizing-before-and-after)
also covers dense and sparse seeded panels.

## Thread budgets, output buffers and Python workloads

This pass uses `da1c250` as its starting point. The measurements below
are elapsed milliseconds per call on Windows, Python 3.12 and a Core
i7-13620H. The native comparisons use Clang 23.1.2, OpenMP 5.1, Release
and AVX2. All ratios divide the earlier median by the new median.

### Native calls

OpenMP now limits each team to the number of independent iterations.
A four-lane kernel can have far fewer iterations than input rows.
Small panels avoid idle workers and their scratch buffers. Backtests,
Kalman filters and indicators write directly to 13 NumPy-owned buffers
across the bindings. Earlier versions built temporary vectors and copied
their contents into Python results.

| Workload | Before | After | Speedup |
|---|---:|---:|---:|
| Low volatility, 4,096 rows × 2 columns, 63 bars | 0.878 | 0.396 | 2.22× |
| Residual momentum, 4,096 × 2, 252 and 231 bars | 4.576 | 2.266 | 2.02× |
| Rolling low-beta factor, 1,000 × 2, 252 bars | 0.442 | 0.357 | 1.24× |
| Bootstrap simulation, 4 paths × 26,000 steps, block 20 | 0.390 | 0.222 | 1.76× |
| Backtest with equity curve, 200,000 bars | 2.173 | 1.788 | 1.22× |
| One-state Kalman, 200,000 bars | 4.706 | 3.000 | 1.57× |
| Two-state Kalman, 200,000 bars | 5.704 | 3.811 | 1.50× |
| Five indicators together, 200,000 bars | 14.212 | 9.733 | 1.46× |

The first four rows used separate kernel builds with a 16-thread budget,
passive waiting and nine alternating process pairs. The last four used
17 alternating Python calls per build and include changes to the compiler
flags as well as output handling.

The broader comparison used the 35 workloads in
[`bench_build.py`](../tests/bench/bench_build.py). Three processes
ran the starting extension and the updated code compiled with ThinLTO
and full LTO on identical CPU affinity masks. Each workload ran in all
six process orders, with four timed calls after a warm-up in each order.
All 35 outputs matched byte for byte at one and four threads.
With ThinLTO, the geometric mean speedups across the 35 workloads were
1.014× and 1.019× respectively. Full LTO gave 1.025× and 1.014×.
The extension now uses the same Release LTO selection as the C++ tests.
This selects ThinLTO for the tested Clang toolchain.

A longer repeat of ten workloads used 108 samples per build and thread
count. The five-indicator call fell from 13.74 to 9.31 ms at one thread
and from 14.09 to 9.57 ms at four. Rolling Hurst improved 1.15× and
1.18×. Other cases were mixed. At one thread Donchian went from 0.389
to 0.412 ms, while at four it went from 0.411 to 0.385 ms. At four
threads the bootstrap simulation took 6.04 ms against 5.89 ms earlier.
Small differences varied across runs. An experimental AVX2 transpose
for barrier shocks slowed short paths and was discarded.

A replay of 323,838 cached Databento bars from 338 symbols matched the
earlier build across 13 output groups on the normal and profile-guided
Clang builds and portable MSVC. Signal and indicator checks ran
on all symbols. Hurst, regression, simulations, lattice and path checks
used the first 80 symbols, with option inputs derived from the observed
returns. This checks reproducibility of derived prices and simulations.
It does not validate option quotes against a live feed.

### Python calls

The first six rows use seven alternating timed pairs after a warm-up.
Most panels have 1,250 dates and 240 names. PCA uses 21 names, a
126-row window and a 21-row step. The comparison checked exact outputs
on the measured inputs. Shared row grouping keeps tied observations
in input order and eliminates repeated scans for each date.

| Workload | Before | After | Speedup |
|---|---:|---:|---:|
| Strategy capacity curve | 106.185 | 17.031 | 6.23× |
| Relevance grades | 107.791 | 23.866 | 4.52× |
| NDCG at 5 and 10 | 84.117 | 33.425 | 2.52× |
| Pooled residual autocorrelation | 87.832 | 35.348 | 2.48× |
| PCA factor returns | 303.937 | 186.552 | 1.63× |
| Label uniqueness, Python fallback | 139.881 | 77.600 | 1.80× |
| Warm catalog, 304 tools | 338.813 | 45.237 | 7.49× |
| Warm analysis registry | 250.976 | 7.308 | 34.34× |
| Warm lookup of `build_model_dataset` | 62.063 | 0.710 | 87.41× |

Catalog and registry times are medians of five warm calls, and the
single-tool lookup uses seven. They measure schema construction with
the native path inactive. A scoped meta server built its tool list in
14.8 ms on first construction after imports, down from 520.7 ms.
An independent repeat with native imports disabled measured 232.9 to
29.4 ms for the warm catalog. First construction of the full catalog,
which populates the cache, rose from 221.2 to 252.8 ms in that run.
All 304 entries, including input and output schemas, and the tool
lists for all 13 runtimes serialized identically. Schema snapshots
are cached internally. Callers receive independent mutable trees.

## Instruction-level changes

Both builds used the same Clang 23.1.2 compiler, LLVM OpenMP 5.1, AVX2,
Release settings and Python 3.12 on a Core i7-13620H. The earlier build
already included the compiler change in the next section. These numbers
isolate the subsequent kernel changes. Each column gives median elapsed
milliseconds per Python call, including output allocation.

| Workload | Before, 1 thread | After, 1 thread | Speedup | Before, 4 threads | After, 4 threads | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Barrier paths, 16,384 pairs × 90 steps | 2.642 | 1.199 | 2.20× | 0.668 | 0.305 | 2.19× |
| VWAP reversion, 200,000 bars | 0.596 | 0.392 | 1.52× | 0.600 | 0.356 | 1.69× |
| American put, 2,000 steps | 0.721 | 0.487 | 1.48× | 0.687 | 0.413 | 1.67× |
| Donchian, 200,000 bars | 0.582 | 0.415 | 1.40× | 0.592 | 0.358 | 1.65× |
| Rolling Hurst DFA, 5,000 bars, window 252 | 10.652 | 7.864 | 1.35× | 3.329 | 2.503 | 1.33× |
| Moving-block bootstrap, 20,000 paths × 252 days, block 20 | 15.777 | 13.112 | 1.20× | 6.929 | 6.354 | 1.09× |

For each of the 35 [build workloads](../tests/bench/bench_build.py),
two worker processes used the same CPU affinity and alternated order
over six rounds. Each round included a warm-up and four timed calls per
build. The thread count is a limit. Signal transitions and the American
lattice are serial even in the four-thread column. All 35 serialized
outputs were byte-identical between builds at both thread counts.

The six rows highlight the targeted changes. Across all 35 workloads,
22 had lower medians at each thread limit and the median speedup was
1.01× at both limits. Rolling factor loadings and order lifetimes showed
the two largest slowdowns, 5.6% and 10.3% respectively. Neither repeated
over a further 72 calls per build, where both were within 2% of the
previous implementation. The combined indicators call took 1–2% longer
on that repeat. Small differences vary with scheduling and system load.

- **Signals.** Four ordered entry and exit masks encode transitions as
  carry bits. The scalar loop handles tails and machines without usable
  AVX2. At 2,500 bars, native Donchian and VWAP took 2.93 and 2.43 µs
  against 4.39 and 4.22 µs for warm Numba. At 256 bars Numba won both.
  The Python caller prefers warm Numba below 1,024 bars and on scalar
  CPUs, and avoids compilation on cold calls when native code is available.
- **Options.** Four independent barrier pairs advance through time in
  lockstep for eight or more steps, with scalar tails. The lattice uses
  a packed maximum only when both inputs are ordered. The general maximum
  preserves NaNs and exercise ties for the other cases.
- **Hurst.** A 256-bit register holds four windows on AVX builds. Baseline
  x64 builds retain two SSE2 registers. A negative sum of squared errors
  still invokes the scalar cancellation check.
- **Bootstrap.** Four seed chains use scalar integer multiplies where
  AVX2 would need multiple operations per product. Contiguous portions
  of the generator state can then be updated in parallel. Full paths
  and terminal equity share the same seeded implementation.

Disassembly of the linked Windows extension showed 1,805 sites using
256-bit packed double arithmetic, up from 1,680. This count covers add,
subtract, multiply, divide, square root, minimum and maximum. It measures
static code, so use the timings above to judge throughput.

## Windows compiler and OpenMP comparison

This first comparison predates the instruction changes described above.
The [Windows development preset](30_build_guide.md#windows-development-with-openmp-51)
selects clang-cl and LLVM's libomp. The previous checkout used MSVC
19.44 and vcomp. With CPython 3.12, both Release builds used AVX2,
precise floating-point settings and passive OpenMP waiting. Clang 23.1.2
reported OpenMP 5.1. The import tables confirmed the runtime in each case.

We used one process per build to keep the runtimes separate. For each
of the 35 deterministic [benchmark workloads](../tests/bench/bench_build.py),
the processes alternated in four rounds, reversing the order each round.
Each turn used one warm-up and four measurements. The table shows median
milliseconds over 16 calls per build. All 35 serialized outputs matched
exactly at one and four threads.

| Workload | MSVC, 1 thread | Clang, 1 thread | MSVC, 4 threads | Clang, 4 threads |
|---|---:|---:|---:|---:|
| Rolling beta, 200,000 observations and a 60-bar window | 2.227 | 1.336 | 2.267 | 1.377 |
| Strategy grid, 2,000 bars and 2,000 signals | 68.420 | 60.768 | 17.941 | 15.384 |
| Ordered ranks, 300,000 by 3 | 13.013 | 8.078 | 4.114 | 2.746 |
| Portfolio simulation, 1,000 by 2,000 | 2.387 | 2.147 | 2.461 | 2.072 |
| Equity liquidity, 1,000 by 500 | 15.361 | 16.186 | 4.433 | 4.497 |
| Forward simulation, 20,000 paths of 252 steps | 11.830 | 13.723 | 6.447 | 8.173 |
| American put, 2,000 steps | 0.573 | 0.694 | 0.593 | 0.732 |

Clang had the lower median in 25 of 35 workloads at each thread count.
The median of the 35 MSVC-to-Clang time ratios was 1.10 at one thread
and 1.08 at four. Forward simulation and lattice pricing both slowed down.
This comparison changes the compiler and runtime together. The ratios
include code generation and scheduling effects. Several kernels remain
serial even with a four-thread limit.

## Native kernels and Python callers

These measurements compare the Release extension with `6fa43a1` on
Windows, CPython 3.12, MSVC 19.44, AVX2 and OpenMP. The
[build harness](../tests/bench/bench_build.py) supplies 35 workloads.
Each pair of calls used the same input arrays. We alternated build order,
discarded two warm-up pairs and took the median of 21 runs with one
thread or 15 runs with four. The table reports milliseconds at the
binding boundary, including output allocation.

| Workload | Before, 1 thread | After, 1 thread | Before, 4 threads | After, 4 threads |
|---|---:|---:|---:|---:|
| Pearson, shared gap plus one missing observation, 2,106 × 235 | 48.625 | 8.479 | 17.046 | 5.945 |
| Pearson, dense, 2,106 × 235 | 7.772 | 7.540 | 4.511 | 4.357 |
| Pearson IC, grouped dates, 300,000 rows | 2.919 | 0.967 | 2.163 | 0.589 |
| Standardization, grouped dates, 300,000 × 3 | 6.533 | 4.498 | 3.486 | 1.754 |
| Standardization, interleaved dates, 300,000 × 3 | 9.255 | 8.225 | 4.835 | 3.998 |
| Rank and count, 300,000 × 3 | 34.498 | 30.255 | 11.357 | 9.705 |
| Rank ordered features, 300,000 × 3 | 25.218 | 11.518 | 9.573 | 3.962 |
| Equity liquidity, 1,000 sessions × 500 symbols | 18.483 | 9.200 | 19.657 | 3.576 |
| American put, 2,000 steps | 0.846 | 0.644 | 1.021 | 0.714 |
| Portfolio simulation, 1,000 × 2,000 | 2.846 | 1.622 | 2.730 | 1.742 |
| Single strategy, 5,000 bars | 0.081 | 0.058 | 0.078 | 0.055 |
| Strategy grid, 2,000 bars and 2,000 signals | 61.014 | 61.197 | 22.779 | 24.407 |

All 35 workloads produced byte-identical outputs between builds at both
settings. Thread settings are process controls. Some kernels, including
the lattice and the portfolio time loop, remain serial. Small timing
differences vary with load. The dense correlation case shows how much
the missing-data pattern matters.

The 2,000-signal grid was 7% slower at four threads in this run. Two
additional four-thread runs of 31 pairs each moved in opposite directions
(20.02 to 19.16 ms and 16.94 to 17.33 ms). The single-strategy gain
did not translate into a consistent improvement for this grid.

### Where the time went

- Pearson keeps a shared sequence for columns that are complete after
  removing wholly absent rows. Only pairs involving the remaining
  columns need the slower pairwise recurrence.
- Date-major panels can skip allocating and filling an identity permutation.
  Each worker reuses its buffers across dates. Ranking recognizes ordered
  values in either direction and still assigns ties their average rank.
  Large interleaved panels use at most 1 MiB of date moments to let the
  final write follow memory order. This avoids repeated scattered writes.
- The liquidity kernel distributes independent symbols and preserves
  the addition order within each one. Floating-point classification uses
  the existing inlined helpers. MSVC assembly listings for this translation
  unit went from 20 static calls to `_dclass` to zero. This count describes
  compiled call sites. Timings measure the entire operation.
- Rolling beta and Bollinger bands share the complete-window scan.
  The stochastic oscillator uses bounded window work even when an
  extreme is repeated. Cointegration reuses the first differences of the
  spread for half-life estimation.
- The strategy engine shares the full and summary account logic.
  Portfolio marks and short financing reuse previously computed values.
  Option surfaces advance cursors through sorted strikes. Binomial trees
  skip regions that cannot contribute a positive exercise or terminal
  payoff, with the original traversal available for nonmonotone inputs.

Separate one-thread microbenchmarks timed compiled functions directly
with MSVC optimizations and precise floating-point arithmetic. On 600,000
observations with 1% gaps, the 63-bar beta median fell from 6.22 to
4.35 ms and the 20-bar Bollinger median from 7.07 to 6.28 ms over nine
runs. In a seven-run test of 1,128 pairs of 252-day random walks, the
cointegration scan fell from 2.91 to 2.23 ms at lag zero and from 19.05
to 17.47 ms with automatic lag selection.

### Python workflow measurements

We compared the two Python wrappers on the same native build. The
medians cover nine alternating warm runs. All returned fields matched,
including trade logs and account curves.

| Call | Before | After |
|---|---:|---:|
| Pair backtest, 5,000 bars and 203 round trips, close fills | 35.65 ms | 10.13 ms |
| Same pair with next-open fills | 48.77 ms | 10.68 ms |
| Portfolio, 1,000 tickers × 2,000 bars, rebalance every 20 bars | 122.47 ms | 56.14 ms |
| Same portfolio with daily rebalancing | 205.36 ms | 93.65 ms |

Pair sizing now looks up transition prices in arrays. The portfolio
screen checks batches for possible split ratios and runs the full
diagnostic on candidates. The public chain tool validates distinct
contract IDs in bulk and uses the snapshot index to select definitions.
A strictly increasing feed sequence proves uniqueness of the composite
quote key. Other sequences still get the full ambiguity check.

### Option-chain replay

A Databento SPY sample from December 31, 2026 contained 249,299 quote
updates and 13,356 definitions. We assigned a sequence in arrival order,
used a 70-second freshness limit and enabled the American approximation.
Both revisions returned identical panels of 10,537 contracts, including
8,479 usable quotes across 36 expiries, 1,507 unavailable implied
volatilities and 551 invalid quotes. This checks compatibility on a
recorded sample. It does not establish the accuracy of the approximation.

Each row reports the median of seven timed calls after warm-up in a
separate process for each revision, with one native thread. The rows
overlap. Dispatch includes Parquet reads and publication of the result.

| Entry point | Before | After |
|---|---:|---:|
| Snapshot and definition lookup | 202.26 ms | 79.86 ms |
| `build_option_chain` with in-memory inputs | 282.57 ms | 128.37 ms |
| Derivatives runtime dispatch | 365.34 ms | 217.86 ms |

## Derivatives pricing and book stress

Measured on Windows with CPython 3.12 and the Release extension.
The path tests alternated Python and C++ with the same NumPy draws.
The table reports median wall time after one warm-up and seven timed
runs per backend. Both paths include random draws, price, delta and
sampling error.

| Workload | NumPy | Native | Speedup |
|---|---:|---:|---:|
| Arithmetic Asian with geometric control | 42.12 ms | 20.92 ms | 2.01× |
| Upper knock-out | 29.75 ms | 14.66 ms | 2.03× |

Both calls used 16,384 antithetic pairs, 90 equally spaced observations,
a call at spot 49,457.5 and strike 49,500, maturity 30/365, volatility
0.55, rate and yield 0.04, and seed 20. The upper barrier was 55,000.
The two paths agreed at relative and absolute tolerances of `1e-10`.
For this Asian example the control reduced the estimated standard error
from 12.06 to 0.42 price units.

In a separate book stress comparison, 2,000 positions across 256 scenarios
took 71.34 ms at the warm median, down from 126.04 ms at `c9d82e9`.
The stress calculation now reuses expiration counts and closing fees
for each horizon and converts arrays in bulk for accurate summation.
Wall time fell 43% with identical scenario results on this workload.

## December 31 market data replay

Median elapsed time in milliseconds for five warm runs on Windows with
Python 3.12, measured against `e43b2f4`. The inputs were already local.
These timings exclude vendor latency.

| Workload | Previous | Updated | Time saved |
|---|---:|---:|---:|
| Snapshot from an AAPL quote tape | 212.78 | 114.59 | 46.1% |
| Full chain including the snapshot | 219.18 | 123.20 | 43.8% |
| Screen 338 equities | 205.60 | 183.35 | 10.8% |

Both chain versions used the same tape with timestamp ties resolved in
feed order before timing. The new path selects the most recent quote
time per contract before sorting the remaining revisions. On the original
287,023 updates, including ties and an explicit `quote_sequence`, the
new builder took 160.76 ms and produced the same contract values. The
screen returned the same 75 matches. These are workload measurements,
and the benefit depends on how often contracts repeat and how many
symbols survive each filter.

## Equity liquidity and option surfaces

Median milliseconds over seven calls per path after one warm-up, alternating
which path ran first on Windows and Python 3.12. The timings include panel
validation, calculations and construction of the result frames. They exclude
file reads, reference publishing and, for surfaces, the initial IV solve.

| Calculation | Python and NumPy | Native enabled | Speedup |
|---|---:|---:|---:|
| 20-session liquidity and $5 million ADV floor | 78.12 | 58.40 | 1.34× |
| 30, 60 and 90 day surface and consistency checks | 24.98 | 9.64 | 2.59× |

The first input used 316,743 cached Databento daily bars for 338 names
from 2023-01-03 through 2026-09-30. Selecting XNYS session dates left
939 labels out of 1,001. This filters dates only. The source bars retain
their original hours. Both paths produced the same eligibility decisions
and ADV values, including 332 eligible names on the final date. The
universe and floor describe this timing exercise.

The surface used 20,100 synthetic observations with flat 25% IV, 100 weekly
expiries and 201 log strikes per expiry from −0.2 to 0.2 relative to forward.
The features agreed within numerical tolerance and the diagnostics matched.
The native path also uses compiled batch pricing for the consistency checks.
These measurements describe this machine and these inputs.

## December 2026 workflow timings

A shared gap can change the cost of an entire correlation matrix. Taking
daily returns leaves the first row empty for every asset. Previously, that
one row sent every pair through a separate missing-value loop. The new
kernel walks the jointly finite rows in their original order and shares
each column's running statistics. When the gaps differ, each affected pair
still uses its own observations.

The replay used unadjusted Databento XNAS.ITCH daily bars from January 2023
through September 2026. From 338 symbols, we kept UTC weekdays with at
least 300 closes, then the 331 symbols present on all 939 remaining dates.
The mixed-gap control used the full weekday panel. No prices were filled.
Coverage filtering makes this a computation benchmark, unsuitable for
estimating historical investment returns.

| Workload | `f5d308a` (ms) | Updated (ms) | Speedup |
|---|---:|---:|---:|
| Pearson correlation, shared missing first row | 145.85 | 5.74 | 25.4× |
| Pearson correlation, dense | 5.25 | 5.38 | 0.98× |
| Pearson correlation, mixed gaps | 158.49 | 151.53 | 1.05× |
| One-day factor report | 69.06 | 54.16 | 1.28× |
| 21-day factor report | 112.33 | 58.58 | 1.92× |
| One-day forward returns alone | 4.49 | 2.32 | 1.94× |
| 21-day forward returns alone | 48.49 | 4.84 | 10.0× |
| Single-linkage ordering alone | 10.69 | 2.68 | 3.99× |
| Hierarchical risk parity, full call | 55.36 | 49.47 | 1.12× |
| Ledoit–Wolf covariance for screening | 31.71 | 17.99 | 1.76× |
| Mean-variance weights, 100 symbols and four dates | 49.77 | 45.18 | 1.10× |
| Granger test, SPY to AAPL, ten lags | 32.53 | 2.72 | 12.0× |
| Bollinger bands, 331 symbols | 81.89 | 35.68 | 2.30× |
| SPY MACD backtest, 250 combinations | 169.15 | 25.35 | 6.67× |

**Method.** Windows x64, MSVC 19.44 Release, CPython 3.12.1, NumPy 2.5.5
and pandas 3.1.2. OpenMP and BLAS were each set to one thread. Five pairs
of fresh processes alternated launch order. Each cell is the median of the
five process medians, with five warm calls per process or three for the
weights case. Timers exclude imports and data loading. All 14 comparisons
matched on the recorded outputs, excluding solver elapsed time. The nine
workflows repeated with the extension disabled also matched. Concurrent
tests added timing noise. Neither correlation control showed a clear change.

**Where the gains apply.** The correlation shortcut needs at least eight
columns sharing a finite-row mask. It packs two temporary panels and falls
back to the pairwise loop if allocation fails. Single linkage caches the
nearest neighbor of each row for finite, exactly symmetric inputs of at
least 192 assets. Ties still follow row-major order. The full portfolio
and factor report timings include other work, so their gains are smaller
than those of the isolated operations.

**Ranking and counting.** Using all 338 symbols on the 939 retained dates
gave 317,382 rows of one-, five- and 20-bar price changes. Ten paired warm
calls compared ranking and counting separately with computing both together.
At four threads the median fell from 32.35 to 13.37 ms in C order and from
29.32 to 14.40 ms in Fortran order. With one thread the corresponding
times were 54.22 to 36.16 ms and 47.64 to 35.78 ms. Both output arrays
matched byte for byte, including missing values.

**Grid memory and cost sweeps.** On a separate sample of 1,196 SPY daily
bars, building the signal matrix for 2,000 RSI combinations used 19.26 MB
of peak traced allocations, down from 39.09 MB. The full grid took 31.84 ms
versus 44.18 ms over eight alternating warm calls. A three-scenario fee
sweep with break-even search at the close took 51.11 ms versus 90.97 ms
over ten alternating warm calls. It still counts every trade while avoiding
the unused lot ledger on each search step.

**Walk-forward stacking.** An earlier change in `f5d308a` computed the
reported evidence once, using the last successful training mask. Against
`2bd13af`, the median of six alternating warm runs fell from 1,867 to
194 ms with one native thread and from 1,898 to 202 ms with the extension
disabled. This separate replay used 50 symbols, 300 score dates, a five-bar
target and 13 fits. Predictions and fit counts matched.

## Shared work across the tool surface, against `82411a6`

The pass above timed a few workflows end to end. This one profiled every
runtime the same way and removed work that one call repeated: a covariance
re-estimated for each candidate rule on the same window, a quoted spread
computed three times in one summary, a column list rebuilt once per asset,
output schemas built for the entire catalog to describe one. Most of the changes
are in Python. One is native: Engle–Granger lag selection now runs four
pairs at a time, one per AVX2 lane, each lane in the scalar order.

**Method.** The same replay and coverage rules as above: 331 symbols on 939
dates, with the full weekday panel as the mixed-gap control and 1,196 SPY
bars for single-symbol cases. The baseline was a `git archive` of `82411a6`
with its own extension. Old and new alternated in at least five pairs of
fresh processes, with OpenMP, BLAS and the library each on one thread. Each
cell is the median of the process medians after warm-up, excluding imports
and data loading. Every workload was compared old against new with exact
equality on its full output (frames by bytes, dictionaries by `==`, errors
by type and message), with the extension on and with it disabled. The
machine was shared with other benchmark processes, so differences under
about 15% are reported as noise.

| Workload | `82411a6` (ms) | Updated (ms) | Speedup |
|---|---:|---:|---:|
| `run_strategy`, SPY | 4.93 | 1.76 | 2.8× |
| Cost-model comparison, three scenarios with break-even | 110.4 | 42.1 | 2.6× |
| Strategy matrix, 20 tickers × 8 strategies | 847 | 433 | 2.0× |
| RSI walk-forward, 11 folds | 144 | 79 | 1.8× |
| Regime-adaptive walk-forward | 877 | 540 | 1.6× |
| Random-entry comparison, 2,000 simulations | 113 | 41 | 2.8× |
| All 14 indicator panels, 331 symbols | 2,168 | 332 | 6.5× |
| All 14 indicator panels, extension disabled | 2,655 | 380 | 7.0× |
| Trade signing, 200,000 zone-aware trades | 233 | 61 | 3.8× |
| Microstructure summary, 400,000 quotes | 387 | 116 | 3.3× |
| Option book, 1,904 lines on four names | 24.0 | 17.1 | 1.4× |
| `scan_pairs`, 120 tickers | 3,722 | 2,309 | 1.6× |
| `scan_pairs`, 40 tickers with mixed gaps | 1,901 | 1,069 | 1.8× |
| `run_pca_analysis`, 331 symbols | 483 | 271 | 1.8× |
| Winsorized z-score normalization, 331 symbols | 59.7 | 26.8 | 2.2× |
| Allocation rule selection, 20 sleeves, five candidates | 521 | 253 | 2.1× |
| Allocation rule evaluation, HRP, 50 sleeves | 547 | 227 | 2.4× |
| Hierarchical risk parity, 331 symbols | 48.0 | 26.1 | 1.8× |
| EVT-GARCH VaR forecast, SPY, 250-day window | 139 | 51 | 2.7× |
| Mean-variance weights, 100 symbols, monthly, volatility cap | 623 | 520 | 1.2× |
| Dataset build, 120 entities, forward-return rank target | 1,276 | 976 | 1.3× |
| Feature-set comparison, 100 entities, four against four | 1,077 | 420 | 2.6× |
| `describe_tool` | 956 | 29 | 33× |
| MCP server build, all runtimes | 1,050 | 341 | 3.1× |
| Frame hash, 939 bars × 5 columns | 0.64 | 0.18 | 3.6× |

**What changed, by area.**

- *Backtests.* `run_strategy` reads price columns directly when the price
  and signal indices are equal, and runs its positivity, total-loss and
  turnover checks on arrays for numeric columns. Every other column takes
  the old path, so refusals keep their messages. Native grid results are
  rounded as arrays and built into one frame. Trade resampling still draws
  each path in order, so the random stream is unchanged, and scores the
  paths in blocks of about a million values.
- *Indicators.* The panel computes the first ticker through the wrapper, so
  parameter errors arrive in the same order, then every other ticker in one
  frame through the wrapper's own pandas steps. Rolling, `ewm`, `cumsum` and
  `diff` work column by column, so each column equals its single-ticker
  result. A panel that would raise keeps the per-ticker loop.
- *Microstructure and options.* A zone-aware tape is ordered with a stable
  `argsort` of the index instead of building a `Timestamp` per trade. The
  quoted spread is computed once per call. Option-book lines are built
  column-wise, and scenario P&L is summed with `math.fsum`, which is exactly
  rounded and so independent of grouping.
- *Research.* Engle–Granger batches run four pairs per AVX2 lane group and
  fall back to the scalar code for the whole group if any lane would take a
  different branch. A Gram-matrix lower bound skips the least-squares fit
  for pairs that are provably far from affine. PCA builds its duplicate check
  and design matrices once. Rows of winsorization with no missing value go
  through one vectorized quantile.
- *Portfolio and allocation.* One walk of candidate rules shares the
  covariance of each complete window. The rebalance solver writes its KKT
  system in place. HRP takes cluster blocks with `take`. The EVT-GARCH forecast calls
  the tail fit with the threshold it has already computed.
- *Modeling.* Long frames are stacked column by column from concatenated
  arrays. Panel features are transformed once per wide frame. Feature-set
  comparisons reuse the statistics they have already measured. The
  walk-forward builds the panel's row index once and gives each fold a mask.
- *Every call.* Output schemas are built when first read, and
  `describe_tool` builds only the entry it is asked for. Frame hashes take a
  float64 block and a nanosecond index straight from their bytes. Result
  models answer a plain `float` with one subtraction before the general
  finiteness checks. Audit records from old and new code, with timestamps
  fixed, were byte-identical, hash chain included.

**Controls.** Pair trades, portfolio simulation, regime detection,
stationarity tests, single covariance estimates, Ledoit–Wolf at 331 symbols, filtered historical VaR,
RSI, ATR and ADX panels with the extension, quoted spreads and trivial tool
calls showed no change outside noise. Package and MCP server imports were
also unchanged; most of their time is spent importing statsmodels, scikit-learn
and yfinance.

## December 31 results against `3f74afd`

The largest change in the correlation benchmark was on panels with
**different gaps for different assets**. On AVX2 machines the native loop
updates four pairs at a time, with separate valid observations, counts and
running means for each pair. It keeps the order of each pair's observations.
Small panels, leftover pairs and machines without AVX2 use the scalar loop.
Dense and shared-gap panels keep their existing paths.

| Workload | Baseline (ms) | Updated (ms) | Speedup |
|---|---:|---:|---:|
| Pearson, mixed gaps, column-major, one thread | 179.84 | 49.08 | 3.66× |
| Pearson, mixed gaps, row-major, one thread | 182.86 | 59.36 | 3.08× |
| Pearson, mixed gaps, column-major, four threads | 64.65 | 23.61 | 2.74× |
| Pearson, mixed gaps, row-major, four threads | 70.30 | 21.49 | 3.27× |
| SPY, close fill, no trade log | 0.687 | 0.534 | 1.29× |
| SPY, next open, with trade log | 2.894 | 1.933 | 1.50× |
| Feature distributions, four predictors | 626.48 | 313.90 | 2.00× |
| Full feature report with lead and lag checks | 1,861.73 | 1,429.67 | 1.30× |
| Relative strength | 187.97 | 104.97 | 1.79× |
| Momentum and one-month reversal together | 71.26 | 31.97 | 2.23× |
| Composite of five z-scored factors | 321.64 | 216.76 | 1.48× |
| Composite of five ranked factors | 339.71 | 241.10 | 1.41× |
| Weight cap alone, 82 dates above 4% | 230.46 | 8.83 | 26.11× |
| Weight cap alone, 894 dates above 1.2% | 2,259.68 | 85.82 | 26.33× |

**Inputs.** The Databento XNAS.ITCH daily replay above supplied 945 UTC
weekdays and 338 symbols for the mixed-gap Pearson benchmark. Returns
used no forward filling and each pair required 20 observations. Keeping
dates with at least 300 closes left 939 dates and 317,382 date-symbol
rows. The report used 1-, 5-, 21- and 63-bar features and shifts from
−2 through +2 bars. The composite used 938 return dates, 331 complete
symbols and rolling means over 1, 5, 10, 21 and 63 bars. The cap test
scaled each day's returns to unit gross exposure across 338 symbols and
timed only the redistribution step. The separate SPY replay used 1,196
daily bars and a precomputed 5/20 moving-average signal.

**Method.** Windows x64, CPython 3.12, pandas 3.1.2 and a Release build
with the extension enabled. Times are medians of alternating baseline
and updated runs after warm-up, excluding data loading. We used nine
pairs for correlation, ten groups for the SPY calls, six pairs for
distributions, four for reports and composites, and five for the other
equity and weight calculations. These native measurements ran sequentially
after the test workers finished, with one thread unless noted. Correlation
used the two compiled extensions. Python comparisons loaded the baseline
and updated modules in one process. Compare the two columns within a row.
Earlier tables use other baselines and different process schedules.

**Python fallback.** In separate runs that overlapped other tests, the
full report went from 7,060 to 6,139 ms and relative strength from 322 to
187 ms with the extension disabled. The report
shares entity and date ordering across features. Where pandas exposes
its correlation reduction, the float64 path uses it on adjacent pairs.
Other cases use `Series.autocorr`. Rolling returns share growth factors
and counts while multiplying in time order, including after a total loss.

**Correctness checks.** Timed comparisons used matching outputs. Separate
regressions cover deliberate behavior changes, including signals on flat
bars, integer midpoint prices, label alignment, missing scores, extreme
factor weights and undefined correlations. The cap test compared both
the weights and the clipping summaries. The resulting column layout also
matters when a subsequent leverage check is within one rounding step
of its limit.

## Compiled kernels and their fallbacks

The table below gives the comparison for each operation at the size shown.
Measurements used Windows 11, MSVC 19.44 and Python 3.12 on a machine with
16 logical cores. Where available, the module's `HAS_CPP` flag selected
each backend in turn.

| Operation | vs. numba (warm)¹ | vs. numba JIT cold-start² | Notes |
|---|---|---|---|
| `hurst_exponent` DFA (n = 500) | **83×** (4.57ms → 0.05ms) | — | No numba path exists for Hurst — this is C++ vs. the pure-Python fallback directly. |
| `hurst_exponent` DFA (n = 2 000) | **131×** (12.3ms → 0.09ms) | — | Same. |
| `rolling_hurst` (n = 2 000, window = 200, step = 1) | **274×** (4.64s → 17ms) | — | Same — the standout number in this table, and it holds up under real measurement. |
| `rsi` (n = 2 115, raw kernel) | **0.97–1.05×** (tied) | 1109ms → 1.2ms first call | Re-measured at the raw kernel, without the wrapper. 0.78–0.99× before the per-bar loop was rewritten; see the fourth finding below. |
| `adx` (n = 2 115, raw kernel) | **0.94–0.99×** (tied) | 1110ms → 1.2ms first call | Was **0.25–0.33×** — a quarter to a third of numba's speed at every size from 2k to 2M bars — until the per-bar loop was rewritten; see the fourth finding below. |
| `parabolic_sar` (raw kernel, 200k–2M bars) | **1.19–1.45×** | ~similar order to ADX | Was 0.82–0.92× from 20k to 2M bars: MSVC compiled the new-extreme update to a branch that went either way from bar to bar. See the fifth finding below. |
| `wilder_atr` (n = 2 115, raw kernel) | **0.92–1.00×** (tied) | | Was **0.24–0.29×** before the same rewrite. |
| `bollinger_bands` (n = 2 000) | **1.6×** | | |
| `stochastic_oscillator` (n = 2 000) | **2.6×** | | |
| `cointegration_test` (n = 500, vs. statsmodels) | **25–30×** (6.4–6.9 ms → 0.23–0.26 ms) | — | Compares against statsmodels, not numba — statsmodels has no JIT path at all. The library's call with the extension and without it (the statsmodels 0.14.3 path), on the same pairs, measured on 2026-10-04 on a shared 16-thread machine; first measured at 23× (8.3 ms → 0.37 ms), before the Python layer around both paths shrank. |
| `cointegration_test` (n = 2 000, vs. statsmodels) | **37–41×** (30.7–31.4 ms → 0.76–0.83 ms) | — | Measured as the n = 500 row; first measured at 86× (86.9 ms → 1.01 ms) against a statsmodels path that took nearly three times as long as it does now. The ratio grows with n because the kernel is no longer quadratic: the ADF lag sweep used to run one column-pivoted QR per candidate lag, `O(T·L³)` in total, and now reads every candidate's residual off one nested factorization, `O(T·L²)`. |
| `scan_cointegrated_pairs` (2 000 tickers, 2 000 bars) | **111×** (9.81 h → 5.31 min) | — | One native call over the whole pair set instead of ~2 M Python round trips, parallel across pairs. Measured with one order per pair, against a loop of `cointegration_test` as it ran then. Both orders of all 1,999,000 pairs, measured on 2026-10-04 on a 16-thread laptop: 1.68 min at 500 bars (50 µs a pair) and 19.4 min at 2 000 (581 µs a pair, where a 400-ticker scan of the same bars runs at 255–258 µs a pair, and the code before 2026-10-04 at 274–280 µs). Since the screen tests both orders and that call's Python layer shrank to a seventh (2026-10-04), on 200 tickers it takes 49–51 µs a pair at 500 bars and 231–249 µs at 2 000, against 0.23–0.25 ms and 0.82–0.84 ms for one `cointegration_test` call per pair: 3.3–5.1×. |
| `calculate_beta` (n = 500, vs. `lstsq`) | **1.4×** | — | |
| `half_life` (n = 500, vs. `lstsq`) | **1.1×** | — | |
| `run_strategy` (n = 2 000, `include_trade_log=False`) | **~58×** (26.8ms → 0.46ms) | — | A wrapper-redundancy bug, not a kernel problem — see note below. Was ~1.0× before the fix. |
| `batch_run_strategy` (n = 2 000, num_tests = 2 000) | **~11×** (51.6ms → 4.6ms) | — | Allocation-free summary kernel + OpenMP across parameter combinations (16 cores); ranges ~6–11× depending on grid size. |
| `rolling_beta` (n = 2 000, window = 60) | **4.7×**, plus a further ~1.1–1.5× from optional AVX2+FMA dispatch | — | |
| `rolling_factor_loadings` (n = 500, window = 60, k = 3) | **5.5×** (8.9ms → 1.6ms) | — | Was 26× when this used an incremental Cholesky update. That path was removed because it was wrong on small-magnitude factors (all-NaN where NumPy answered correctly); the replacement is a per-window rank-revealing QR. 10.0× at n=2 000/window=60, 2.3× at window=252 — the gap narrows as the window grows, since cost is `O(n·window·p²)`. |
| `technical_indicators_panel` (500 tickers × 1 000 bars, 5 indicators) | **11.9×** (1 727.6ms → 144.7ms) | — | vs. looping the per-ticker Python wrappers. The pybind11 boundary was never the cost (2.7 µs/call, 14%) — the per-ticker pandas round trip was, at 318 µs against 19 µs of kernel. |
| `run_portfolio_simulation` (1 000 tickers × 2 000 bars) | **5.3×** (188.7ms → 35.8ms) | — | Most of it was *not* the bar loop: profiling put 92% in building the dense price matrices, one pandas `.loc` per (ticker, column). The native bar-loop kernel adds a further 1.7–3.3× on top. |
| `fit_preprocess_stats` (per-column winsorize + moments) | **5.5–23.5×** | — | Replaces two `Series.quantile` calls, a `clip` and two moments per column. Must reproduce pandas' *conventions*, not just its arithmetic: linearly interpolated quantiles, ddof=1, NaN skipped. An infinite training value is refused on both backends (it has no quantile to winsorize to). |
| `apply_preprocess_stats` (clip + standardize) | **14.5–53.6×** | — | One fused pass; the Python form allocated two full-panel temporaries per column. |
| `standardize_by_date` (cross-sectional z-score) | **8.6–11.6×** | — | Per-date centre, scale and clip over a counting-sorted panel. |
| `cross_sectional_correlation` (per-date IC) | **3.0–6.2×** | — | spearman 4.9–6.2×, pearson 3.0–4.2×. Counting-sorts rows by date in O(n), replacing an argsort and two gathers. |
| `cross_sectional_correlation` (pooled rank IC) | **1.6–3.0×** | — | Same kernel, one segment. The pooled case has no per-date parallelism to draw on, so the ranking sort splits into per-thread runs and merges above 50 000 rows. |
| `label_uniqueness` (label-overlap weights) | **8–23×** | — | Concurrency by difference array, O(n) where sweeping each label's span is O(n·horizon). Not gated: since the argument conversion stopped going through pandas it wins at every size. Each entity's rows are sorted as (date, row) pairs, so rows of one entity on one date keep their row order, as the fallback's stable sort keeps them, and an entity already in date order is not sorted (0.89–0.94× the previous kernel's time on one thread at 31,680 and 500,000 rows). |
| `rank_by_date` (per-date average rank) | **4.4–22×** | — | The one modelling operation where VECTORISING LOST: a numpy rewrite measured 395 ms against pandas' `groupby.rank` at 407 ms, and slower at five columns. 4.4× at 50 entities, 16.6–22× at 500. Ranks every column in one call, and an extraction rather than new arithmetic — `average_ranks` already implemented the tie semantics. |
| `permutation_null_ic` (whole permutation loop) | **68–88×** | — | The loop crosses the boundary entire, not the correlation alone: a third of the cost was constructing per-draw pandas Series nobody reads. Ranks once, since shuffling values inside a date permutes their ranks. Two numpy attempts at the same idea measured 0.14× and 0.6×. Seeded reproducibly WITHIN a backend only, the contract `simulate_forward_paths` states. |
| `hierarchical_risk_parity` (2 106 days × 235 assets) | **4.5×** (341ms → 77ms; `frame.corr()` 260ms → 8–11ms) | — | Against pandas' `frame.corr()`, not numba: the correlation matrix was 78–86% of the call. The `pearson_correlation` kernel is pandas' `nancorr` arithmetic per pair, bit for bit, with each complete column's Welford recursion computed once and reused in every pair it is in. Panels with shared gaps can also reuse those recursions. Other gapped pairs follow pandas' pairwise loop. Weights, cluster order and risk contributions are identical to the `frame.corr()` path on pandas 2.3.3 (4.46×) and 3.0.5 (4.68×, 295ms → 63ms). |
| `rolling_hurst` (n = 2 000, window = 200) | **274×** vs. Python, plus a further ~10.5× from OpenMP + a one-pass DFA reformulation on top of the *original* C++ implementation (measured independently, at the same n/window) | — | Combining the two independently-measured ratios gives roughly ~2 900× vs. the pure-Python fallback at this size — not itself a single direct measurement, but both factors are real. |
| `simulate_forward_paths` (n_simulations = 5 000, horizon = 60) | **2.0×** (74.8ms → 37.7ms) | — | No numba path ever existed for this one — was pure uncompiled Python. See OpenMP note below for the parallel path's own measured speedup. Since 2026-12-15 each path's Mersenne Twister seeds only the words its draws read, four paths' seeding at a time, with the standard engine's stream: on one thread 2.9–3.1× at 1,000–1,000,000 terminal paths × 252 days (1.55 s → 0.54 s at a million), 1.9–2.3× for the full paths, and 4.7–9.6× at 21 days. Same draws, bit for bit. |
| `cusum_peaks` (200 AR(1) null paths × 2 105 steps) | **20×** (14.4ms → 0.71ms) | — | Against the numpy loop it replaces; there is no numba path. `cusum` gains 2.5× and `detect_basis_dislocation` 1.7× end to end. Bit-identical. The recursion clips at zero, so it has no filter or scan form, and every vectorized closed form measured slower than the loop. Serial on purpose: on 16 threads the kernel ran in a sixth of the time and its callers got 1.7× slower, because OpenMP's idle workers keep spinning beside the Python that runs next. |
| `order_queue_ahead` + `order_lifetimes` (`order_event_metrics`, 2,000,000 events) | **17×** (8,516ms → 498ms) | — | Against the Python loops they replace: the queue pass 18.6× (4,327 → 232 ms), the lifetime pass 22.4× (3,936 → 176 ms); 15.5× (770 → 50 ms) at 200,000 events. Same state machines over `pd.factorize` codes, every number the loops' to the bit. Serial: a state machine. The two passes called on their own run the loops below 64 events. |
| `binomial_lattice` (American put) | **28×** at 200 steps (1.13ms → 0.04ms), **7.2×** at 2,000 (17.8ms → 2.5ms) | — | Against the numpy loop of one expression per level; 26.5× (726 → 27 ms) on 476 contracts at 256 steps priced one call each. Bit for bit on x86. At 5,000 steps 1.5× only: 2.6% of the nodes are subnormal (below 2.2e-308, far out of the money) and both paths spend most of their time on them. Since 2026-12-15 an American level reads one buffer and writes another, front to back, so the loop vectorizes: a further 2.8–3.8× at 200–5,000 steps (31 → 11 µs at 200), the same doubles. The European loop stays in place; two buffers measured slower there. |
| `regime_em` (`detect_regimes`, 100 EM iterations) | **3.6–4.6×** (2,000–5,000 returns, 2–4 regimes: 21.5–57.6ms → 4.8–16.1ms) | — | numpy's `exp` stays numpy's (its own SIMD routine on some x86 machines, the C library's elsewhere) and is now the larger part of a step; the kernel does the rest of the step and the convergence test in numpy's summation order, bit for bit. The regime tool with prices from the disk cache: 2.7–3.7×. |
| `garch11_variance_recursion` (n = 2 000, warm steady-state) | **0.8×** (10.8ms → 12.9ms, i.e. slightly *slower*) | 219ms → 4.8ms first call | The whole point of this port is the cold-start column, not this one — see below. |
| `kalman_filter_*` | not separately re-measured | same cold-start pattern as GARCH/ADX above | |
| `donchian_state_machine`, `vwap_reversion_state_machine` (raw kernel) | **0.5×** at 2,500 bars; tied to **1.8×** at 200,000 | same cold-start pattern | Branch-free since 2026-12-14; see the sixth finding below. |

¹ **This is C++ vs. numba, not C++ vs. interpreted Python** — numba is fully functional on this dev machine (NumPy 2.0.2), so the "Python fallback" path for RSI/ADX/PSAR/GARCH/Kalman/signal-state-machines actually means *numba-JIT-compiled*, already close to C speed once warm. On a machine where numba is broken or unavailable (e.g. NumPy 2.4+, which is what originally motivated porting RSI/ADX/PSAR to C++ in the first place), the true comparison is C++ vs. an *interpreted* Python loop, which would show much larger gains than this table — those older, unmeasured "10–30×"-style estimates are directionally right for that scenario, just not what this table reports. Hurst and cointegration have no numba path at all, so their numbers above are already the "real" comparison either way.

² Measured via a genuinely fresh subprocess per number (`time.perf_counter` around the very first call, nothing warmed up beforehand) — this is the number that actually matters for a single one-off agent-tool call in a new process, which is the primary reason GARCH/Kalman/Donchian/VWAP-reversion were ported at all.

**Two honest findings from actually measuring this**, worth calling out rather than hiding:
- **`run_strategy` originally showed only ~1.0× end-to-end**, not the then-documented 3–8×, even though the raw C++ kernel genuinely was faster in isolation (confirmed by `tests/cpp/bench_backtest.cpp`'s native-only numbers below). The gap was never the kernel — it was the Python wrapper: `pct_change`/`shift` computed unconditionally before the C++ dispatch check even though the C++ path never used them, and an unconditional Python trade-log rebuild that overwrote already-correct native stats every call. **Since fixed** (removing both, and only building the Python trade log when a caller actually asks for it via `include_trade_log=True`) — the real, current number is **~58×** (26.8ms → 0.46ms), reflected in the table above. `batch_run_strategy` never had this specific bug (its consumer already read native stats directly), but has since gained its own further ~6–11× from an allocation-free summary kernel plus OpenMP across the parameter grid.
- **OpenMP's measured speedup for `simulate_forward_paths` is ~2.0–2.4×** on this 16-core machine (min-of-7-runs across separate process invocations, `n_simulations=200 000`) — not the near-linear-with-cores scaling the per-path independence would suggest in theory. MSVC's OpenMP support here is version 2.0 (an older spec) — some of that gap was expected going in, though the spec was not the cause: linking LLVM's newer runtime instead left this kernel where it was on 16 threads (0.99×, [Build variants](#build-variants-openmp-runtime-profile-guided-optimization-and-clang-cl) below). A later pass eliminating each path's small per-path RNG/buffer allocations moved this scaling ratio only within noise (~2.4×→~2.1×, both real measurements) — the allocation being eliminated turned out not to be the dominant cost at this problem size, a legitimate change worth keeping regardless (fewer allocations is never worse) but not the win that framing initially suggested.

**Four loops measured for porting (2026-10-04).** Each was measured at the
size it is called with, through its public function and its agent tool,
and ported only where the loop was most of the call and a kernel would be
more than marginally faster:

| Loop | Python time | Share of the call | Decision |
|---|---|---|---|
| `order_events`' queue and lifetime passes | 8.0–8.5 s at 2,000,000 events | 94% of `order_event_metrics`; the Parquet read is 0.15 s | Ported: 17× on the report |
| `pricing._binomial`'s backward induction | 0.95 ms (200 steps) to 63 ms (5,000) | 95–98% of `get_option_pricing` | Ported: 7–28× below 5,000 steps |
| `detect_regimes`' EM loop | 23–60 ms (2,000–5,000 returns, 2–4 regimes) | 87–95% of the regime tool from the disk cache | Ported, after numpy's `exp`: 3.6–4.6× |
| `run_futures_simulation`'s bar loop | 2.0–2.2 µs a bar | 20–49% of the engine, 10–21% of `run_futures_backtest` (4.6–50.6 ms at 252–5,040 bars), measured before the conversions below | Not ported: removing the loop entirely bounded the tool at 1.11–1.27×. The conversions around it, which cost as much, now read arrays (below) |

None of the three new kernels is parallel: the order passes are state
machines, a lattice level is a few microseconds, and one EM step on 5,000
returns with 4 regimes is about 55 µs, under the 150 µs floor.

**The conversions around the futures loop (2026-10-04).** Before its bar
loop, `run_futures_simulation` spent 8.7 ms at 5,040 daily bars (9.9 ms
with ISO-string keys) converting its maps, as long as the loop itself
(9.7–11.2 ms). The price and target index is now built by one
`DatetimeIndex(keys)` call when the keys are Timestamps in one zone, the
call pandas' own inference ends in; an index that is already a
DatetimeIndex without repeated stamps skips `pd.to_datetime`, which boxed
every stamp to hand back the same index; and a contract map of 128 or more
keys spelled 'YYYY-MM-DD' is parsed by numpy in one call and matched to the
bars by integer instant instead of a Timestamp per key and a hash per bar.
`parse_date_keys`, which every tool taking a date-keyed map calls, reads
its missing-date and repeated-date refusals from the parsed index
(11.0 → 5.4 ms at 5,040 keys), and `run_futures_backtest` returns its
equity curve by the index's `.date` rather than a Timestamp per bar. The
work before the loop is now 3.9 ms (6.2 ms with ISO strings), and
`run_futures_backtest` takes 5.0, 11.2 and 31.3 ms at 252, 1,260 and 5,040
daily bars, against 6.6, 15.7 and 53.0 ms (pandas 2.3; 4.9, 10.1 and
32.3 ms under pandas 3.0). Every output is the previous code's to the bit,
refusals and warnings included.

**`event_rates` (2026-10-04).** The rate block of `order_event_metrics`
counted actions with `value_counts`, which hashes every row as a string.
A column of one-letter codes holds five or six Python objects, so it is
now counted by object identity and only those objects are compared; the
clock is read from the stamps' integers. 138 → 65 ms at 2,000,000 events
and 13.2 → 6.3 ms at 200,000 under pandas 2.3; under pandas 3.0,
80 → 53 ms and 9.8 → 7.3 ms on its string column, which `value_counts`
still counts, and 122 → 61 ms at 2,000,000 on an object column.
`counts_by_action` keeps `value_counts`' key order: by count, largest
first, with equal counts in whatever order `value_counts`' own sort gives
them, which under pandas 2 is a quicksort and not always the order of
first appearance.

**A third honest finding, from the modeling kernels.** That work opened by
stating a *ceiling* rather than a target: feature preprocessing was 47–56%
of a walk-forward run and everything else is pandas plumbing no kernel
reaches, so ~2× end-to-end was the arithmetic limit however fast the kernel
got. Measured afterwards: **1.59–2.55×** end-to-end, while the kernels
themselves are 3–53×. The prediction held, and once the first kernels
landed the attribution shifted exactly as it implied — preprocessing fell to
13% of a run and "everything else" rose to **70%**. That is why the work
stopped at three kernels instead of chasing the remaining 70% with tools
that cannot reach it. Two smaller things went wrong on the way: the first
survey missed the pooled rank IC entirely (41–51% of `regression_metrics`,
larger than the per-date IC it did name, and visible only on re-measuring
after the first kernel landed), and two kernels were initially *slower* than
the Python they replaced at small sizes — fixed with a cheaper argument
conversion and an explicit size gate, because a fast path that is slower is
a bug rather than a trade-off.

**A fourth honest finding: three kernels were slower than the numba code
they replace.** Timed at the raw kernel, `adx` ran at 0.25–0.33× of numba
and `wilder_atr` at 0.24–0.29×, linear in n from 2k to 2M bars, so the cost
was per element. The arithmetic was not the cause: MSVC compiled three ways
of writing the per-bar loop into calls or unpredictable branches.
`std::max({a, b, c})` for the true range became an out-of-line call into the
standard library's `max_element`, whose loop branches on which candidate is
largest; `c ? x : 0.0` on doubles became a conditional jump mispredicted on
about every other bar; and `std::isfinite` became a call into the C runtime
DLL, three per bar. Rewritten without any of them, the kernels are level
with numba and every output is bit-identical to the previous build. The
build guide's section on adding a C++ feature lists the three patterns,
with the fourth from the finding below.

**A fifth honest finding: the same call into the C runtime was still in
seven kernels, and the Parabolic SAR had the branch.** `std::isfinite` and
`std::isnan` are a call to `_dclass` in the CRT DLL under MSVC, once per
value. Replaced with `numerics::is_finite` / `is_nan` in the per-bar and
per-row loops, and in the two numerics helpers Bollinger and
`rolling_beta` call per bar, with every output bit-identical (min of 7
interleaved runs, one thread): `bollinger_bands` 1.35–1.65×,
`stochastic_oscillator` 1.14–1.78×, `rolling_beta` 1.68–2.51×,
`run_portfolio_simulation` with daily rebalancing 1.07–1.42×,
`cross_sectional_correlation` 1.41–1.51× (Pearson) and 1.05–1.09×
(Spearman), `standardize_by_date` 1.03–1.07×, `implied_volatility_batch`
1.01–1.16×. `fit_preprocess_stats`, `rank_by_date`, `permutation_null_ic`
and `rolling_factor_loadings`, where a sort or a QR dominates, measured
within noise and keep the library call. The Parabolic SAR's gap was a
branch: `if (high > ep) { ep = high; af = min(af + step, af_max); }`
compiled to a jump that goes either way unpredictably, where numba's LLVM
emits selects. Written as a max and an add of a masked step, the kernel
runs at 1.19–1.45× of numba from 200k to 2M bars where it ran at
0.82–0.92×, with the previous build's bits. The numba fallback pays for
its new gap test: 0.83× its previous speed at 2k bars, 0.93× at 200k and
0.99× at 2M.

**A scan for what native code could still do (2026-12-14).** Every hot
path was profiled at the size an agent calls it with. Each proposal was
then re-measured by a second pass that tried to refute it, and only
proposals that survived were built. Three needed new C++. Many more needed
only an existing kernel wired in, or a numpy or algorithmic rewrite. Each
figure is the public call before and after, on the same machine. Several
were run while other work loaded it, so the ratios, from interleaved runs,
are the figures to rely on.

| Call | Size | Before → after | Change |
|---|---|---|---|
| `reality_check`, Hansen SPA (`reality_check_draws`) | 500 candidates × 2,500 days, 2,000 draws | 2,839 → 191 ms (384 ms on one thread) | **15×** (7.4× serial). Same draws, every p-value to the bit |
| `compute_price_factors`, all six (four rolling kernels) | 500 names × 1,500 bars | 10,606 → 494 ms (1,826 ms on one thread) | **21×** (5.8× serial). Bit-identical. Since then the windows run side by side, four to an AVX2 instruction and sixteen for the 52-week high: 1,450 → 520–610 ms on one thread, 490 → 265 ms on all, still bit-identical |
| `garch11_fit`: GARCH(1,1) fit | 500 returns | 8.63 → 0.45 ms | **19×**. At 2,520 returns, 5.1×. From 264 returns the three starts run on separate threads: a further 1.5–2.4× (2.1–2.4× at 2,520), the same fit at any thread count; the rolling GARCH feature and the filtered-historical VaR series gain about 1.1× |
| `risk.garch_volatility` feature | 2,520 bars | 1,228 → 247 ms with the native fit; 164–173 → 91–93 ms more with the residual tests skipped | **about 13×** combined, same output |
| `forecast_var_series`, filtered historical | 5,000 returns, window 500, refit every 20 | 4,195 → 1,483 ms | **2.8×** |
| Survival experiment (concordance by merge tree) | 146,800 rows | 20.8 → 3.9 s | **5.3×**. `score_predictions` on 20,000 survival rows: 4,815 → 106 ms |
| `run_prequential` (information-form RLS) | 146,800 rows | 2,757 → 145 ms | **19×**. Round-off only (6e-12), so its state hash changes |
| `pairwise_correlation_summary` (the HRP Pearson kernel) | 500 assets × 2,520 days | 4,133 → 41 ms | **100×**. Its pair sums have since moved to 4 × 8 register tiles: the kernel alone 60–104 → 36–39 ms on one thread (2,520 × 1,000: 261–323 → 126–132 ms), the same bits |
| `risk_parity` (Newton on Spinu's convex form) | 500 assets, factor-model covariance | 4.5 s, not converged after 5,000 iterations → 18 ms in 8 steps | **250×**. On positive correlations it is 14 → 12.7 ms at 500 assets and 1.5–1.9 → 0.43 ms at 100 |
| Point-in-time fundamental features | 32,951 filings, 500 entities | `revenue_growth_yoy` 21.8 → 0.31 s; `roa_ttm` 9.4 → 0.94 s | **7–70×**, bit-identical |
| `network.avg_correlation` / `network.mst_degree` | 1,000 names × 2,520 bars | 12.8 → 2.2 s / 16.7 → 3.3 s | **5–6×**. pandas' `nancorr` to the bit, and a compiled Prim |
| `risk.hmm_stress_probability` | 2,520 bars | 648 → 186 ms | **3.5×**, bit-identical |
| `permutation_test_ic`, circular shift, 200 draws | 200,000 rows | 3,867 → 1,440 ms | **2.7×**, same draws |
| `relative_strength` | 2,500 dates × 1,000 names | 8.8 → 1.9 s | **4.6×** |
| `combine_scores`, rank | 2,500 dates × 1,000 names × 3 scores | 5.2 → 1.06 s | **4.9×** |
| `estimate_covariance` through its audited tool | 200 assets | 363 → 152 ms | **2.4×**. Hashes byte-identical |

Smaller wins, all bit-identical unless noted:
- rolling Kyle lambda and Roll spread by closed-form windows, about 100× at 20,000 bars;
- the historical VaR series, about 75×;
- VPIN's volume buckets, 6×;
- the parameter-grid backtest's shared indicator cache, 3–6×;
- the block-bootstrap Sharpe draws, 3–11×;
- the futures hedge backtest, about 3×.

**Signal dispatch before the AVX2 pass.** The earlier scalar Donchian
loop took 6.9 µs on 2,500 bars against 3.6 µs for warm Numba. The
dispatcher therefore preferred any compiled Numba signature. The
[updated measurements](#instruction-level-changes) explain
the new choice by input size and CPU.

**The delta-hedge simulation's `exp`.** Each path compounds one
`math.exp` factor per hedge, and that used to be a Python call per value.
`np.exp` would have been 1.9–2.1× faster, but it was not an option: on
x86 machines with AVX-512, numpy runs its own SIMD `exp`, which differs
from the C library's in the last bit, so seeded results would differ by
machine. The `libm_exp` kernel calls the C library's `exp`, the function
`math.exp` calls, one value at a time, and is kept scalar so MSVC cannot
substitute its vector math library. `simulate_delta_hedge` is 2.5× faster
at 5,000 paths × 252 hedges (319 → 129 ms), 2.2× at the tool's maximum of
5,000 × 2,000 (2.6 → 1.2 s) and 1.5× at its default of 500 × 21
(2.9 → 1.9 ms). Every output is the previous code's to the bit.

**The panel kernels' inner loops.** Three of the panel kernels spent most
of their time on work that did not change the answer, and each now gives
the previous build's bits on every input tried, NaN, ties and both zeros
included. Minimum of four interleaved runs on a loaded machine, one thread
/ all threads:

| Call | Size | Before → after, one thread | All threads |
|---|---|---|---|
| `label_uniqueness` | 2,520 dates × 500 names, 21-day labels | 161 → 37 ms (**4.4×**) | 40 → 25 ms |
| `label_uniqueness`, first-touch ends | same | 167 → 82 ms (2.0×) | 44 → 31 ms |
| `permutation_null_ic`, Pearson / Spearman | 252 × 500, 200 draws | 233 → 115 / 228 → 116 ms (**2.0×**) | 48 → 25 / 66 → 39 ms |
| `rank_by_date`, 3 columns | 2,520 × 500 / 2,500 × 1,000 / 504 × 5,000 | 190 → 101 / 536 → 205 / 681 → 290 ms (**1.9–2.6×**) | 45 → 30 / 95 → 64 / 117 → 76 ms |
| `cross_sectional_correlation`, Spearman | same three shapes | 136 → 67 / 380 → 140 / 421 → 179 ms (**2.0–2.7×**) | 32 → 26 / 71 → 49 / 81 → 60 ms |
| Pooled rank IC | 2,000,000 rows | 981 → 298 ms (**3.3×**) | 422 → 434 ms, unchanged |

- `label_uniqueness` searched the whole of an entity's date axis twice for
  every label's last bar, a binary search whose branches mispredict about
  half the time. Label ends rise with the dates, so it now steps forward
  from the previous label's answer, falls back to a binary search of the
  rest after 16 steps, and keeps each position for the weights. Copying
  each entity's rows into a contiguous run first, so they are not read
  4 KB apart, was tried and dropped: no faster on one thread at 500 names
  and up to 2.6× slower on small panels, where the copies' fresh pages cost
  more than the strided reads.
- `permutation_null_ic` made two 64-bit divisions per shuffled index. The
  rejection threshold is below the bound, so a draw at or above the bound
  is accepted without computing it: the same draws, one division fewer.
  The target's deviations from its mean, its sum of squares and whether
  each side varies are computed once per date instead of once per draw. A
  multiply-based remainder in place of the second division was measured
  and not kept: no faster inside the kernel.
- The rankings sort a segment of 256 values or more by an LSD radix sort,
  one byte a pass, on the values' bits mapped to an order-preserving
  integer. A tie's rank is the mean of its ordinals in any order, and -0.0
  and +0.0 land next to each other, so the ranks are the same. Below 256 the
  comparison sort is faster (2.2× at 128) and stays. The pooled rank IC's
  threaded sort radix-sorts its runs, but its time is in the merges, so
  only its one-thread figure moves.

**Rolling Hurst and the Engle-Granger lag search.** `rolling_hurst` used
to rebuild, for every window, what depends only on the window length: the
box sizes (`log_sizes`, an unordered set, 20 `pow` calls and a sort, about
half of a 200-bar DFA window), their logs, and a result struct holding two
strings. They are now decided once per call. With step 1 it also computes
four adjacent windows together, one per lane, in SSE2 on x86 and in four
plain doubles elsewhere; each lane repeats a lone window's operations in
the same order, so every output is the previous build's to the bit, NaN and
infinite bars included. On one thread, DFA at 2,520 bars with the
`statistical.hurst` feature's window of 200 went from 14.1 to 5.1 ms
(2.8×), and 2.8–4.6× across windows of 100–500 bars; R/S 3.5–4.6×. The
Engle-Granger lag search's unpivoted QR sums four columns per pass over the
rows (and the report refit's pivot search four candidates), each sum in its
own unchanged order, and a pair scan reuses its design matrix instead of
mapping fresh pages for every pair. `engle_granger` is 1.6–1.8× faster at
1,000–2,000 bars and 1.5–2× at 5,000–10,000, with the same bits.

**The panel transforms keep a DataFrame's own layout.** `to_numpy()` hands
a frame of one dtype over in Fortran order, and the four panel kernels
(`fit_preprocess_stats`, `apply_preprocess_stats`, `standardize_by_date`,
`rank_by_date`) used to require C order: a transposing copy before each
call, and under pandas 3 a second one building the frame from the C-ordered
result. They now read any layout in place through its strides, answer in
the layout they were given, and the frame wraps a Fortran result with
`copy=False`. The fit's column gather becomes a contiguous read, and it
flags an infinite column as it reads, which replaced a serial scan of the
whole panel before the fit. `fit_and_apply_preprocessing` is 2.4–2.8×
faster (146,800 × 30: 65–74 → 27 ms; 20,000 × 30: 8.4–9.2 → 2.9–3.5 ms),
`apply_preprocessing` at 630,000 × 10 7× (59 → 8.3 ms),
`standardize_cross_sectional` 1.8× (89 → 50 ms) and `rank_within_date`
2.3× (153 → 65 ms). Every output is the previous code's to the bit, in
every layout. `detect_regimes`' EM loop is also one native call now
(`regime_em`), which calls numpy's `exp` itself between its steps; that
removed about 5 µs of argument handling per iteration, 2.2× at 250 returns
and 1.1–1.3× at 2,000 (3.9–4.5 → 3.5–3.6 ms), within noise at 5,000 × 4.

Raw C++-only (no Python involved) numbers from `tests/cpp/bench_hurst.cpp` and `tests/cpp/bench_backtest.cpp`, run via `ctest`:

| Operation | Time |
|---|---|
| `hurst_dfa` (n = 2 000) | 0.107 ms |
| `rolling_hurst` DFA (n = 2 000, window = 200, step = 1) | 16.9 ms |
| `rolling_hurst` DFA (n = 5 000, window = 252, step = 1) | 60.8 ms |
| `run_strategy` long-only, all costs (n = 2 000) | 0.017 ms |
| `run_strategy` mixed L/F/S signals, all costs (n = 5 000) | 0.089 ms |

The rolling Hurst gain is the most significant and the most robust to how you measure it: rather than re-entering Python for every bar, the entire sliding-window pass runs in one C++ function, with no numba equivalent to compare against either way.

`rolling_factor_loadings` is the one entry in this table that got **slower on purpose**. It used incremental rank-1 XtX updates — O(k²) per bar instead of a full O(n·k²) `lstsq` — and that was 26×. It was also wrong: the pivot test compared every column against the single largest diagonal of XtX, which belongs to the intercept column and equals the window length, so factors around 1e-6 made every window read as singular and the kernel returned all-NaN where the NumPy fallback returned correct coefficients. It now runs a column-pivoted QR per window, which ranks each column by its own norm and gives a scale-invariant answer, at 2.3–10×. Recovering the speed via a QR update/downdate is not attempted: the analogous Cholesky attempt was implemented, gated against the existing path on real data, found to break down numerically on near-singular inputs, and reverted rather than shipped.

Since 2026-12-15 each window's QR is `qr::lstsq_small`, the same arithmetic at a compile-time column count with its independent sums run side by side (every sum keeps its terms and their order, so the loadings are unchanged to the bit), for up to seven factors, and the windows run in parallel. At 2,520 bars that took 3–5 factors over windows of 60–252 bars from 4.2–33 ms to 0.36–2.6 ms on the default threads (10–13×) and 1.6–2.3× on one thread. The stochastic oscillator in the same pass finds each window's extremes from blocks of `k_period` bars (van Herk / Gil-Werman) instead of two monotonic deques, again bit for bit: 2.4–3.9× at 2,520 and 200,000 bars, and the five-indicator panel at 500 × 1,000 went from 12.9 to 8.4 ms (1.8× on one thread).

**Deeper native optimization pass** (on top of the module-level wins above): `run_strategy`/`batch_run_strategy` and `rolling_hurst` now parallelize across independent work (parameter combinations, rolling windows) via OpenMP; several kernels' Python/C++ boundary crossings were converted to direct-write into a pre-allocated NumPy buffer instead of allocate-then-copy; `rolling_beta` gained an optional runtime-dispatched AVX2+FMA reduction path (falls back safely to the portable scalar kernel on older CPUs); the build enables LTO/IPO automatically and supports an opt-in, local-only PGO workflow. One optimization (a rank-1 Cholesky *factor* update/downdate, intended to replace `rolling_factor_loadings`'s O(p³) per-step refactor with O(p²)) was implemented, gated against the existing path on real before/after data, found to break down numerically on near-singular inputs, and reverted rather than shipped — documented in `CHANGELOG.md` alongside the items that did ship.

See the CHANGELOG for the full methodology, every number above with its exact benchmark script, and a running log of real edge-case bugs found and fixed while actually building, running, and benchmarking this codebase — not assumed from reading the code (a degenerate-input NaN in the cointegration ADF test, a half-life NaN-vs-inf gap, an input-validation gap in the Monte Carlo binding, incorrect hand-written C++ test expectations that had never been compiled before, and a Linux-CI-only flake in an audit-trail test caused by an unfiltered directory glob, among others).

---
## Option chains

`analysis.options_batch` prices a chain in one call (see
[12_options.md](12_options.md#whole-chains-in-one-call)). One solve or one
greek is cheap — 30–55 µs for an implied volatility and 3.5 µs for
`black_scholes_greeks` on this machine — so the cost of a chain was never
the formula; it was one Python call, one validation and one dict per
contract, hundreds or tens of thousands of times. Measured with
[`tests/bench/bench_options.py`](../tests/bench/bench_options.py), min of 7
warm runs, three runs on 2026-09-28 (the ranges are run-to-run spread on a
shared workstation, not error bars):

| Workload | Scalar loop | Batch, C++ (16 threads) | Batch, C++ (`SQT_NUM_THREADS=1`) | Batch, numpy fallback |
|---|---|---|---|---|
| Implied vol, 476-contract chain (17 expiries × 14 strikes × call/put, 36 quotes refused) | 14–27 ms (`implied_volatility` per contract) | **0.21–0.28 ms** (60–95×) | 0.39 ms | 3.8–10 ms |
| Greeks, 61 spots × 476 contracts = 29,036 valuations | 100–109 ms (`black_scholes_greeks`); 196–208 ms (`option_greeks`, the full set the batch returns) | **0.32–0.37 ms** (~300×) | 1.7 ms | 10–11 ms |
| `zero_gamma_spot`, 476 legs, 61-spot scan + 5 Brent steps | — | 0.7–1.0 ms | 2.0 ms | 11–14 ms |
| `simulate_delta_hedge`, default 500 paths × 21 rebalances | 79–85 ms | **3.5–4.1 ms** (21×) | — | 9–11.5 ms |
| `option_risk_scenarios`, 61 spot × 21 vol shocks | 3.6–3.8 ms | 0.66–0.90 ms (4–5.5×) | — | 2.0–2.3 ms |
| `option_risk_scenarios`, default 7 × 5 grid | 0.11–0.13 ms | 0.09 ms (1.3–1.5×) | — | 0.23–0.26 ms |

Every batched number is the same result as the loop beside it, not an
approximation of it: the tests hold the kernel, the fallback and the scalar
functions to each other on randomized chains, and the hedge simulation and
the scenario grid to their old per-contract loops double for double.

**Three honest findings.**

- **Threads buy little on one chain's implied volatility.** 476 solves are
  0.39 ms serial and 0.21–0.28 ms on 16 threads: a solve is ~0.8 µs of work,
  so thread start-up and guided scheduling eat most of the split. The greek
  grid, 29,036 valuations, is where OpenMP pays — 1.7 ms to 0.3 ms. Both go
  through the same work gate as every other kernel (`omp_policy.hpp`).
- **The numpy fallback is 1.5–10×, not 50×.** It takes `exp`, `log` and
  `erf` from `math`, one Python-level call per element, because numpy's
  own vectorised transcendentals may round the last bit differently on some
  CPUs and the batch is held to the scalar's doubles. Exactness was chosen
  over speed on the path that only runs without the extension.
- **A small grid does not pay, and one caller was left alone because of
  it.** The default 7 × 5 scenario grid is 35 valuations; the batch's
  validation and array set-up cost about as much as the loop, so it is
  1.3× on the kernel and 2× *slower* on the fallback. `analyze_strategy`
  prices one leg per contract of a structure — two to four, typically — and
  batching them measured 270 µs → 305 µs on a four-leg condor, so it keeps
  its per-leg loop.

**Selected greeks (2026-10-02).** `black_scholes_greeks_batch(...,
greeks=...)` computes only the greeks it names (see
[12_options.md](12_options.md#whole-chains-in-one-call)). On one thread, the
previous full set against the new selection: a 476 × 61 grid is 4.1–4.6×
faster for gamma and 4.0–4.2× for delta, and the full set itself is 1.6×,
because each contract's terms are now formed once per contract rather than
once per cell. A 2,000 × 201 grid is 4.6–5.0× faster for gamma, and the full
set itself 1.5×. Without a grid (20,000 contracts) gamma is 2.4× and delta
1.8×. At 16 threads gamma and delta are 3–5.7×, but the full set on a grid
is only 1.0–1.25×: writing twelve freshly allocated arrays is then the
bottleneck, not the arithmetic. `zero_gamma_spot` (1,000 legs) is 3.4–4×
faster. The implied-volatility kernel is 1.5–1.7× faster from squaring the
volatility by multiplication rather than `pow`, and the public
`implied_volatility_batch` 1.7–2.9× faster, with its discounting check about
40× cheaper: only a contract whose exponent could overflow a double is
checked with `math.exp`, and a real chain has none. These are ratios
measured old against new in one process on a shared workstation, so read
them as indicative.

---
## Build variants: OpenMP runtime, profile-guided optimization and clang-cl

Three build variants measured against the default build: linking LLVM's
OpenMP runtime in place of MSVC's (`SQT_OPENMP_LLVM`), a profile-guided
build (`SQT_PGO_GENERATE` / `SQT_PGO_USE`), and LLVM's clang-cl in place of
cl. None is the default, and this is the evidence. How to build each is in
[30_build_guide.md](30_build_guide.md#9-notes).

**Method** (the OpenMP-runtime and PGO comparisons; clang-cl's is in its own
subsection). Three builds of one commit — the same source digest — identical
except for the option under test: Release, `SQT_NATIVE_ARCH=ON`, LTO, Ninja,
MSVC 19.44.35228, Python 3.12.1, NumPy 2.0.2. The machine is an Intel Core
i7-13620H laptop (6 performance and 4 efficiency cores, 16 threads) on AC
power under its "Silent" power profile, Windows 11 build 26200, with nothing
else heavy running; measured 2026-09-28. The harness is
[`tests/bench/bench_build.py`](../tests/bench/bench_build.py), on the raw
bindings: in each process every kernel is called back to back for 0.25 s and
then timed 15 times, and that process's median is one sample. Each build and
thread setting got ten processes, interleaved across builds (vcomp, libomp,
PGO, then libomp, PGO, vcomp, ...). Every cell is the **median of the ten
per-process medians, in ms, with their range**; a ratio is default ÷
variant, so above 1 means the variant is faster. A *cold* call is a single
call after 0.3 s without work — a kernel called between stretches of Python,
once the runtime's workers have gone to sleep — six per process. Which build
a result came from is in the file: the harness prints `__build_info__`.

### OpenMP runtime: vcomp (default) against LLVM's libomp

16 threads (the OpenMP default here):

| Kernel | vcomp, warm | libomp, warm | ratio | vcomp, cold | libomp, cold | ratio |
|---|---|---|---|---|---|---|
| `batch_run_strategy`, 2,000 bars × 2,000 | 9.90 [9.35–11.09] | 9.65 [9.14–10.74] | 1.03× | 10.46 [7.55–11.19] | 11.65 [9.56–12.87] | 0.90× |
| `batch_run_strategy`, 500 bars × 5,000 | 6.13 [5.67–7.12] | 5.68 [5.51–7.64] | 1.08× | 8.64 [6.36–9.46] | 9.28 [7.87–9.94] | 0.93× |
| `batch_backtest_crossover`, 2,000 × 2,450 pairs | 4.34 [4.02–5.10] | 4.20 [4.05–4.69] | 1.03× | 7.43 [4.76–8.06] | 9.53 [6.86–11.92] | 0.78× |
| `technical_indicators_panel`, 500 × 1,000 | 14.61 [13.96–15.44] | 14.01 [12.50–16.17] | 1.04× | 14.03 [12.17–15.09] | 16.31 [15.07–17.83] | 0.86× |
| `implied_volatility_batch`, 476 contracts | 0.063 [0.057–0.082] | 0.083 [0.077–0.099] | 0.76× | 0.61 [0.32–0.77] | 1.06 [0.50–1.46] | 0.58× |
| `black_scholes_greeks_batch`, 61 × 476 | 0.93 [0.76–1.15] | 0.74 [0.55–0.82] | 1.25× | 2.64 [0.95–3.02] | 3.26 [2.47–4.02] | 0.81× |
| `rolling_hurst`, n = 5,000, window 252 | 6.60 [6.24–10.87] | 6.35 [6.00–6.98] | 1.04× | 9.32 [5.58–9.65] | 13.25 [10.33–16.39] | 0.70× |
| `simulate_forward_paths`, 20,000 × 252 | 7.08 [6.74–7.41] | 7.13 [6.31–7.81] | 0.99× | 10.05 [8.13–10.76] | 11.83 [7.72–13.23] | 0.85× |

8 threads (`SQT_NUM_THREADS=8`, six processes per build):

| Kernel | vcomp, warm | libomp, warm | ratio | vcomp, cold | libomp, cold | ratio |
|---|---|---|---|---|---|---|
| `batch_run_strategy`, 2,000 bars × 2,000 | 15.22 [14.00–16.38] | 13.15 [12.83–13.91] | 1.16× | 13.56 [12.87–14.33] | 14.00 [13.46–15.09] | 0.97× |
| `batch_run_strategy`, 500 bars × 5,000 | 8.50 [7.71–9.13] | 8.17 [7.60–8.76] | 1.04× | 10.40 [10.08–11.07] | 10.74 [10.32–11.61] | 0.97× |
| `batch_backtest_crossover`, 2,000 × 2,450 pairs | 5.98 [5.69–6.67] | 4.81 [4.61–5.30] | 1.24× | 8.83 [8.25–9.34] | 10.79 [9.42–11.94] | 0.82× |
| `technical_indicators_panel`, 500 × 1,000 | 17.89 [16.60–19.42] | 17.18 [16.21–18.94] | 1.04× | 17.78 [17.08–18.20] | 18.58 [18.01–19.22] | 0.96× |
| `implied_volatility_batch`, 476 contracts | 0.072 [0.058–0.076] | 0.067 [0.064–0.072] | 1.07× | 0.56 [0.50–0.67] | 0.83 [0.38–0.90] | 0.67× |
| `black_scholes_greeks_batch`, 61 × 476 | 0.90 [0.75–1.05] | 0.70 [0.61–0.92] | 1.28× | 2.38 [2.00–2.75] | 3.43 [3.33–3.70] | 0.69× |
| `rolling_hurst`, n = 5,000, window 252 | 8.92 [8.34–9.58] | 6.90 [6.34–8.15] | 1.29× | 10.55 [10.12–10.86] | 12.19 [11.08–13.11] | 0.87× |
| `simulate_forward_paths`, 20,000 × 252 | 7.58 [7.13–8.92] | 6.88 [6.63–7.47] | 1.10× | 10.98 [9.83–11.42] | 11.25 [10.27–11.88] | 0.98× |

With `SQT_NUM_THREADS=1` no region goes parallel and the runtime is never
asked to do anything: all seventeen kernels agree within 0.96–1.04×,
including `rolling_beta` and `rolling_factor_loadings` (1.00–1.01×), which
`/openmp:llvm` was expected to help through the `omp simd` hint. It cannot:
the directive is still a compile error under `/openmp:llvm`, and the loop it
annotates only runs on CPUs without AVX2 and FMA.

**Findings.**

- **Warm, it depends on the thread count.** On all 16 threads six of eight
  parallel kernels land within 0.99–1.08× of each other, inside their own
  ranges; the greek grid is 1.25× faster on libomp and the 476-contract
  implied-volatility solve — 60 µs of work — 0.76×, a costlier fork and
  join. Capped at 8 threads, the way a process pool would run it, libomp is
  faster on every parallel kernel, 1.04–1.29×.
- **Cold, libomp is slower on every parallel kernel at both counts**
  (0.58–0.93× on 16 threads, 0.67–0.98× on 8): its sleeping workers take
  longer to wake. For a library whose kernels are called between stretches
  of Python, that is the common case.
- **vcomp's idle workers cost the caller**: they keep spinning for about
  100 ms after a parallel region, and serial work on the calling thread runs
  about a third slower inside that window. Measured with
  `donchian_state_machine` right after a 2,000 × 2,000 grid: 1.16–1.31 ms in
  the first 100 ms against 0.91 ms steady on vcomp, 0.81–0.86 ms in the same
  window on libomp. It is a cost of a serial kernel following a parallel
  one, not of either kernel, and it is why the harness warms each kernel for
  0.25 s: with a single warm-up call the serial kernels measured up to 1.6×
  slower on vcomp purely because of where they sat in the list. These
  measurements predate the package's own `OMP_WAIT_POLICY=PASSIVE` default,
  which puts the workers to sleep after a region instead (see
  [Runtime defaults](#runtime-defaults-openmp-wait-policy-and-blas-threads)).
- **The decision does not rest on the speed.** `libomp140.x86_64.dll` is not
  in the Visual C++ Redistributable, so a build that needs it does not load
  on a machine without Visual Studio. With a gain in one regime and a loss
  in another to weigh against that, `SQT_OPENMP_LLVM` stays an
  off-by-default option for local builds.

### Profile-guided optimization against the plain build

Both builds link vcomp; the PGO build was trained with
[`tests/bench/pgo_training.py`](../tests/bench/pgo_training.py), five rounds
single-threaded, about 5 s. The training calls the same kernels the table
measures but with its own seeds, sizes and parameters, so this is the
favourable case of a profile trained on the workload it is judged on — a
workload the profile never saw gains less.

| Kernel | plain, 1 thread | PGO, 1 thread | ratio | plain, 16 threads | PGO, 16 threads | ratio |
|---|---|---|---|---|---|---|
| `run_strategy`, 5,000 bars | 0.079 [0.072–0.129] | 0.041 [0.033–0.043] | **1.92×** | 0.076 [0.071–0.091] | 0.041 [0.033–0.047] | **1.87×** |
| `donchian_state_machine`, 200,000 bars | 0.94 [0.87–1.11] | 0.62 [0.56–0.73] | **1.52×** | 0.94 [0.82–1.00] | 0.62 [0.57–0.80] | **1.53×** |
| `vwap_reversion_state_machine`, 200,000 bars | 1.03 [0.93–1.09] | 0.84 [0.76–0.91] | **1.23×** | 1.02 [0.90–1.12] | 0.84 [0.74–1.00] | **1.22×** |
| `batch_run_strategy`, 2,000 bars × 2,000 | 64.4 [61.1–68.0] | 53.8 [51.5–55.6] | **1.20×** | 9.90 [9.35–11.09] | 7.82 [7.62–9.07] | **1.27×** |
| `batch_run_strategy`, 500 bars × 5,000 | 40.1 [38.2–44.4] | 33.4 [30.9–34.3] | **1.20×** | 6.13 [5.67–7.12] | 5.00 [4.68–6.31] | **1.23×** |
| `rolling_beta`, 200,000, window 60 | 4.30 [3.78–5.05] | 4.05 [3.77–4.91] | 1.06× | 4.37 [4.15–4.88] | 4.00 [3.74–4.23] | 1.09× |
| `rolling_beta`, 200,000, window 252 | 4.07 [3.76–4.45] | 3.80 [3.64–3.96] | 1.07× | 4.07 [3.66–4.48] | 3.80 [3.48–3.96] | 1.07× |
| `parabolic_sar`, 200,000 | 1.98 [1.79–2.40] | 1.87 [1.69–1.94] | 1.06× | 1.88 [1.76–2.01] | 1.86 [1.77–2.59] | 1.01× |
| `technical_indicators`, 200,000, all five | 31.7 [30.2–32.5] | 30.8 [30.3–32.2] | 1.03× | 31.5 [30.4–33.6] | 30.7 [29.4–32.3] | 1.03× |
| `technical_indicators_panel`, 500 × 1,000 | 68.0 [67.0–112.7] | 66.6 [64.0–68.3] | 1.02× | 14.61 [13.96–15.44] | 14.00 [13.56–16.84] | 1.04× |
| `rolling_factor_loadings`, 5,000, window 252, k = 3 | 28.4 [27.9–29.2] | 28.3 [27.9–29.5] | 1.00× | 28.4 [27.3–29.2] | 28.0 [27.5–29.6] | 1.01× |
| `implied_volatility_batch`, 476 contracts | 0.190 [0.175–0.208] | 0.189 [0.175–0.203] | 1.01× | 0.063 [0.057–0.082] | 0.065 [0.060–0.082] | 0.97× |
| `black_scholes_greeks_batch`, 61 × 476 | 2.57 [2.26–2.77] | 2.60 [2.53–2.85] | 0.99× | 0.93 [0.76–1.15] | 0.90 [0.76–1.36] | 1.03× |
| `run_portfolio_simulation` kernel, 1,000 × 2,000 | 2.43 [2.36–2.63] | 2.52 [2.38–2.85] | 0.96× | 2.49 [2.30–2.79] | 2.57 [2.35–2.77] | 0.97× |
| `rolling_hurst`, n = 5,000, window 252 | 31.2 [30.2–34.9] | 32.5 [31.9–33.7] | 0.96× | 6.60 [6.24–10.87] | 6.75 [6.55–7.86] | 0.98× |
| `batch_backtest_crossover`, 2,000 × 2,450 pairs | 21.5 [20.3–38.9] | 23.4 [23.0–23.7] | **0.92×** | 4.34 [4.02–5.10] | 4.69 [4.46–5.79] | **0.92×** |
| `simulate_forward_paths`, 20,000 × 252 | 24.9 [24.3–30.3] | 27.1 [26.4–27.5] | **0.92×** | 7.08 [6.74–7.41] | 7.20 [6.96–7.54] | 0.98× |

**Findings.**

- **The gain is where branches are, and it is larger than the usual
  5–15% there.** A single backtest 1.9×, the Donchian state machine 1.5×,
  VWAP reversion 1.2×, and the batch grid — the same per-combination
  summary loop, run 2,000 or 5,000 times — 1.2–1.27× at either thread count.
- **Arithmetic kernels gain nothing that clears their spread**: rolling
  regression, the indicators and the option formulas are 0.97–1.09×, most of
  them inside the range of the plain build; the portfolio bar loop and
  rolling Hurst are 0.96–0.98×.
- **Two kernels got slower**, and consistently so — in all ten processes,
  with ranges that do not overlap at one thread: `batch_backtest_crossover`
  and `simulate_forward_paths`, 8% each, serially. Both were in the
  training; the profile moved inlining and layout decisions against them. A
  profile is a trade, not a free speed-up.
- **It stays off by default.** A profile is a statement about one workload
  on one machine, the build it makes cannot be reproduced from the sources
  alone, and it goes stale with every C++ change (the digest then refuses
  the old extension anyway). For a fixed local workload dominated by single
  backtests and signal state machines it is worth the 30 s it costs; the
  workflow is in [30_build_guide.md](30_build_guide.md#9-notes).

### clang-cl against cl

Measured 2026-10-02 on the same machine with the same harness, seven
interleaved processes per build and the median of per-process medians:
clang-cl 23.1.2 with `/clang:-ffp-contract=off` on every unit, ThinLTO and
LLVM's OpenMP runtime, against cl, both with `SQT_NATIVE_ARCH=ON`.

**Findings.**

- **The same bits.** 44 of 44 sampled kernel outputs are bit-identical to
  cl's at default threads, at `SQT_OMP_MIN_WORK=0` and on one thread, and
  the full suite passes.
- **Faster on many kernels:** `rolling_beta` 2.0–2.2×, Bollinger bands
  1.7–2.0×, `run_strategy` 1.7×, the Donchian and VWAP state machines
  1.2–1.7×, Pearson `cross_sectional_correlation` 1.5–1.9×,
  `apply_preprocess_stats` 1.2–1.5×, the indicators 1.2×, `cusum_peaks`
  1.5×.
- **Slower on a few:** `rolling_factor_loadings` 0.88–0.90×,
  `kalman_filter_2state` 0.89–0.93×, and `implied_volatility_batch` 0.73× at
  default threads (the runtime's fork and join on a 0.06 ms call).
- **It stays an opt-in local build.** `libomp.dll` is not redistributed by
  Microsoft. And the contraction rule is what makes it correct: without
  `/clang:-ffp-contract=off`, clang-cl fused multiply-adds even under
  `/fp:precise`, and 27 of the 44 outputs moved.

---
## Runtime defaults: OpenMP wait policy and BLAS threads

**OpenMP workers sleep after a region.** `import standard_quant_tools` sets
`OMP_WAIT_POLICY=PASSIVE` unless you set it, before the extension loads the
OpenMP runtime, which reads the variable only then; a blank value counts as
unset. vcomp's default kept its workers spinning for about 100 ms after
every region, and the Python that followed ran 1.4–2.2× slower beside them
(see the vcomp findings above). With `PASSIVE`, 16 threads land within 5% of
the best thread count on 28 of 35 public calls, against 7 of 35 before, and
the geometric-mean speed-up over one thread is 2.13× instead of 1.79×. The
price is paid by kernels called back to back with no Python between them,
which run 6–24% slower, and by a small region, which costs 0.1–0.6 ms to
wake the workers. No result changes. To keep the old spinning behaviour,
set `OMP_WAIT_POLICY=ACTIVE` before starting Python. If another package
loads the runtime first — scikit-learn imported before this one loads
vcomp — the default cannot take effect in that process, and a debug-level
log line says so rather than a warning; import this package first to avoid
it. The variable is process-wide, so scikit-learn's OpenMP and child
processes inherit it.

**scikit-learn's OpenMP pays for PASSIVE where nothing holds it back.**
hist_gradient_boosting starts a team on every logical CPU for each fit and
prediction, and its work per region is small on a modeling fold: on a
14,880-row, 8-feature fold of the live panel (14 iterations under its early
stopping) 16 sleeping-then-waking threads took 0.21–0.24 s against
0.039–0.045 s on one thread (ACTIVE: 0.05–0.10 s on sixteen, 0.04–0.05 s
on one). The
modeling engine therefore holds OpenMP estimators to their share of the
budget, one thread under `"auto"` below 2,000,000 training cells, through
`_blas.openmp_thread_limit`, reference-counted across threads where the
runtime's count is process-wide (vcomp) and set per thread where it is kept
per thread (libgomp, libomp) (see
[15_modeling.md](15_modeling.md#max_parallelism-what-the-budget-controls)).
The manifest's environment records `OMP_WAIT_POLICY` beside the other
thread variables.

**The library's own matrix factorizations run on one BLAS thread.** OpenBLAS
defaults to one thread per logical CPU, which is slower for
covariance-sized matrices: `eigh` at 235 assets takes 2.6× as long on 16
threads as on one, and an SVD of 1,260 × 235 takes 2.7× as long (5.4× under
OpenBLAS 0.3.31). The answers also differ in their last bits with the thread
count. The PSD repair (`_repair_psd`), `max_diversification`'s
pseudo-inverse and condition number, `pca_returns`' SVD,
`estimate_covariance`'s eigenvalues, the portfolio optimizers' condition
numbers, the exact mean-variance solve, the closed-form frontier's and
Black-Litterman's inverses and every fit on a modeling pool run on one
thread, through a reference-counted, process-wide limit so concurrent
callers cannot undo each other. The result is the same bits on any core
count, at 1.3–10× the speed. At 235 assets, before and after (medians of
15–30 repetitions on a shared workstation):

| Call | Python 3.12, NumPy 2.0 | Python 3.11, NumPy 2.4 (OpenBLAS 0.3.31) |
|---|---|---|
| `_repair_psd`, already PSD | 18.2 → 0.39 ms | 24.9 → 0.42 ms |
| `_repair_psd`, repairs | 18.8 → 6.6 ms | 22.1 → 7.8 ms |
| `risk_parity` | 20.4 → 6.2 ms | 28.0 → 7.6 ms |
| `max_diversification` | 49 → 16 ms | 53 → 18 ms |
| `marginal_risk_contribution` | 22 → 2.1 ms | 24 → 6.6 ms |
| `portfolio_scenarios` | 22 → 2.8 ms | 37 → 7.5 ms |
| `estimate_covariance`, Ledoit-Wolf | 75 → 22 ms | 56 → 15 ms |
| `pca_returns` (SVD) | 202 → 70 ms | 1,387 → 169 ms |

The already-PSD row is mostly a second change: a Cholesky factorization now
decides that no repair is needed (see
[05_portfolio.md](05_portfolio.md#an-indefinite-covariance-is-repaired-and-the-repair-is-named)).
The Ledoit-Wolf row includes no longer computing a precision matrix nothing
read.

**The products that build a covariance run on one thread too.** The
sample, Ledoit-Wolf and EWMA covariances, the `DataFrame.cov()` the
optimizers read (np.cov when nothing is missing; with gaps it is pandas'
own pairwise loop, which uses no BLAS), PCA's factor returns, and the
network features' and lead-lag correlations are matrix products whose last
bits followed the thread count: np.cov's on CI's Linux and Windows runners,
the others under OpenBLAS 0.3.27 and 0.3.31 at 16 threads. So did every
output built from them. Under the same limit, `estimate_covariance`, the
optimizers, `pca_returns`, `lead_lag_matrix` and the network features
return the same bits on any machine with the same BLAS. Matrix-vector
products outside these blocks (a portfolio's variance, an optimizer's
gradient) keep the caller's setting: they reduce over the assets, and gave
the same bits at 1, 2, 4 and 16 threads on every build measured. Longer
reductions do not: OpenBLAS splits a dot product of more than 10,000 terms
across threads, and under 0.3.27 a matrix-vector product reducing 100,000
rows at four threads and more. The cost, run before and after call by
call in lockstep on a shared 16-thread machine, as the range of the minimum
and median ratios after/before on both interpreters:

| Call | 1,260 × 235 | 2,106 × 500 |
|---|---|---|
| `estimate_covariance`, sample | 0.15–0.59× | 0.46–0.91× |
| `estimate_covariance`, Ledoit-Wolf | 0.13–0.46× | 0.34–0.95× |
| `estimate_covariance`, EWMA | 0.36–0.69× | 0.84–1.19× |
| `mean_variance_optimize`, long-only minimum volatility | 0.23–0.64× | 0.52–0.91× |
| `mean_variance_optimize`, closed form (shorting, no cap) | 0.11–0.21× | — |
| `hierarchical_risk_parity` | 0.79–0.92× | — |
| `pca_returns` | 0.97–1.03× | 1.05–1.22× |
| `lead_lag_matrix` (235 / 500 names over 1,260 days) | 0.26–0.59× | 0.79–1.30× |
| network correlation, 126 days × 1,000 names | — | 1.17–1.50× |

At 30 assets the median ratios are 0.87–1.04×, inside the noise of an
unchanged control call. The product that loses most is PCA's factor-return
product at 2,106 × 500, 3.0–7.2× as long on one thread; the network
features' four products over 1,000 names take 1.8–3.4× as long.
`SQT_BLAS_THREADS=0` gives the products, with the factorizations, the
caller's threads back. While any caller is inside the limit, BLAS work on
other threads of the process also runs on one thread. `SQT_BLAS_THREADS`
sets another count; 0 disables the limit. `threadpoolctl`, a declared
dependency, applies it; where it finds no BLAS it can control, the limit
does nothing. threadpoolctl 3.8 made OpenBLAS's `set_num_threads` obey only
the first Python thread that ever set it and ignore every other thread
silently, so a limit entered on a worker thread (a pool's fold, a
concurrent caller) left BLAS on its full count and the bits varied again.
The library counts its users across threads itself, so it calls the setter
beneath that policy, `_real_set_num_threads`, which is what
`set_num_threads` was in threadpoolctl 3.7 and earlier.

**The rest of the library's own linear algebra runs on one thread too.**
Until 2026-10-04 these kept the caller's threads, and under OpenBLAS 0.3.27
and 0.3.31 at 16 threads their last bits followed the count: `pca_whiten`'s
SVD from 20,000 rows of 30 features and its projection, which the full-panel
refit runs off the pools; `redundancy_report`'s eigenvalues, pseudo-inverse
and `collinear` regressions at 50 features and more, behind the VIFs
`get_feature_redundancy` and `select_features` report; the sums of squares
behind the half-life t-statistic of `half_life_statistics` and
`cointegration_test` above 10,000 bars; and `book_metrics`' depth slope. The
least squares and Gram products of `multi_factor_regression`, the ADF
statistic and the Engle-Granger guard run under the limit as well; they gave
the same bits at every count measured here. Each whole output is now the
same bits at caller limits of 1, 2, 4 and 16. What moved, once, at 16
threads: `pca_whiten`'s output at 50,000 × 30 by at most 2.5e-14 relative
(4.6e-14 under 0.3.31; 97 of 500,000 values, the fitted state unchanged),
the VIFs by 6.4e-16 and the `collinear` partial correlations by 4.2e-15, the
half-life t-statistic above 10,000 bars by at most 5.2e-16 and the depth
slope by 8.8e-16. The cost, run with and without the limit call by call in
lockstep on a shared 16-thread machine, as the ratio of the minimums and the
median ratio after/before on Python 3.12 and 3.11:

| Call | Size | After/before |
|---|---|---|
| `pca_whiten` fit and projection | 5,000 × 8 | 0.77–0.85× |
| `pca_whiten` fit and projection | 50,000 × 30 | 1.23–1.43× |
| `pca_whiten` fit and projection | 200,000 × 20 | 1.12–1.16× |
| `redundancy_report` | 8, 50 and 150 features | 0.91–1.01× |
| `multi_factor_regression` | 1,260 × 5, 5,000 × 10 | 0.85–1.02× |
| `run_stationarity_tests` | 1,000 to 20,000 bars | 0.90–1.06× |
| `half_life_statistics` | 12,000 bars | 0.78–0.81× |
| `book_metrics` | 2,000 and 20,000 snapshots of 10 levels | 0.90–1.05× |

The one that loses is the tall SVD: 50,000 × 30 takes 58–62 ms on one thread
against 41–45 ms on sixteen. Estimator fits are unchanged: a budget of 1, a
search that does not pool and the full-panel refit keep the process's BLAS
setting for the estimator itself, except `cox_ph`, whose Newton steps are
the library's own linear algebra and run under the limit wherever it is
fitted.

**And the tests of a mean, and the Cox fit.** `newey_west_variance`,
`cosine_variance` and `mean_vs_null_test` take dot products with as many
terms as there are dates, so above 10,000 dates their last bits followed
the thread count under OpenBLAS 0.3.27 and 0.3.31, and with them a run's
headline, `score_predictions`' headline, the Diebold-Mariano test and
`compare_signals`. `cox_ph` solved its Hessian on the caller's threads in
the refit and at a budget of 1, and under 0.3.31 from 100 features that
solve's last bits followed the count. Both run under the limit since
2026-10-04, and each whole output is the same bits at caller limits of
1, 2, 4 and 16. What moved, once, at 16 threads: at 12,000 to 50,000
dates the statistics, variances and lag-1 autocorrelations by at most
7.3e-16 relative and the p-values by at most 8.7e-14 (nothing at 9,000
dates); under 0.3.31 the Cox coefficients at 100 to 128 features by at
most 6.5e-14 and the baseline hazard by 1.0e-15 (nothing under 0.3.27,
nor at 8 or 60 features). The cost, run with and without the limit call
by call, as the ratio of the minimums and the median ratio after/before
on Python 3.12 and 3.11:

| Call | Size | After/before |
|---|---|---|
| `mean_vs_null_test` (a run's headline) | 504 dates | 1.02–1.03× (174 → 179 µs) |
| `newey_west_variance`, lag 10 | 504 dates | 1.16–1.19× (20 → 23 µs) |
| `diebold_mariano` | 504 dates | 0.99–1.03× |
| `compare_signals`, IC series, 2,000 resamples | 504 dates | 0.98–1.00× |
| `mean_vs_null_test` | 12,000 dates | 0.35–0.37× |
| `diebold_mariano` | 12,000 dates | 0.38–0.39× |
| `compare_signals`, IC series | 12,000 dates | 0.84–0.86× |
| `cox_ph` fit | 15,030 × 8 | 0.99–1.01× |
| `cox_ph` fit | 400 × 100 | 1.00–1.01× (0.3.27), 0.66–0.69× (0.3.31) |

Entering and leaving the outermost limit costs 6.5–7.6 µs, a nested one
1.4 µs. A Cox model's `predict` runs under the limit too: its product
reduces over the features, the same bits at 1, 2, 4 and 16 threads at 100
features, but at 300 other last bits at 4 and 16 threads than at 1, on 6
to 7 of 5,000 scores.

**And the correlations, because pandas 3.1 forms them from dot
products.** Up to pandas 3.0 a Pearson `Series.corr` called `np.corrcoef`;
from 3.1 it centres and scales the two series and takes three `np.dot`
products, their cross-product and each one's sum of squares, and
`Series.autocorr` is that correlation of a series with its own lag. A
correlation over a long history is therefore a reduction with a term per
observation, and OpenBLAS splits a dot product of more than about 10,000
terms across threads: the pooled IC of `score_predictions` over 36,000 rows
took other last bits at two threads than at one. So the library's
correlations over long histories run under the same one-thread limit as
its covariances: the pooled IC of `score_predictions`, the IC
autocorrelation of `permutation_test_ic`, the per-entity autocorrelation of
`feature_distribution_stats`, the correlation and persistence of
`order_flow_imbalance`, and the correlations of `hedge_effectiveness` and
`optimize_replication_basket`, each of which followed the thread count on
12,000 dates under pandas 3.1 before. The replication basket's solve runs
under the limit as well, with the products built on its weights (the
predicted variance, the replicated series, its tracking error and its
beta): on 12,000 observations its weights, then solved by SLSQP, took
other last bits at two threads than at one on CI's Linux OpenBLAS,
although the covariance it
solves already ran on one. The limit makes each of these the same bits at
any thread count under one pandas. It cannot make two versions of pandas
agree, because their formulas differ: the hedge correlation of those
12,000 days is 0.8451298330216213 under pandas 2.3 and 3.0 and
0.8451298330216211 under 3.1.

---
## When a kernel goes parallel

A parallel region costs the same to start whatever the kernel, so the
question is how long its work would take on one thread. Each parallel call
site states its work as tasks × units per task, together with the measured
serial cost of one unit for that kernel (`cost` in
[`omp_policy.hpp`](../src/standard_quant_tools/_cpp/include/sqt/omp_policy.hpp)).
A region goes parallel when there is more than one task, more than one
thread, and

    tasks × (ns per task + units per task × ns per unit) ≥ 150 µs

The rule used to be a count: tasks × units against `SQT_OMP_MIN_WORK`,
50,000 by default. A unit is about 1 ns of an implied-volatility solve and
90 ns of an Engle-Granger test, so one count suited the option kernels and
held the rest back until they had milliseconds of serial work.

The costs were measured on the raw bindings with `SQT_NUM_THREADS=1`, as the
slope of time against units at 30 µs to 3 ms of serial work (i7-13620H, MSVC
`/arch:AVX2`), so a call's fixed overhead is not counted as work a region
would split. Where the cost grows with the shape, the figure is the low end,
so a mis-estimate delays the parallel path rather than taking it early. The
size at which each goes parallel is 150,000 ns over the cost of one task:

| Kernel | Unit | ns per unit | Goes parallel from | Before |
|---|---|---|---|---|
| `batch_engle_granger` | one bar of one pair | 90 | about 1,670 units: 7 pairs of 252 bars | 50,000 units |
| `rolling_hurst`, DFA / R/S | one bar of one window | 6.5 / 9.5 | about 23,100 / 15,800 units: 231 / 158 windows of 100 bars | 50,000 units |
| `simulate_forward_paths` | one day of one path, plus 70 ns a path | 1.5 | 1,478 paths at 21 days, 335 at 252 | 50,000 units |
| `simulate_forward_paths_terminal` | one day of one path, plus 85 ns a path | 1.1 | 1,388 paths at 21 days, 415 at 252 | 50,000 units |
| `garch11_fit` | one residual of one start's fit | 190 | 264 residuals for the three starts | never parallel |
| `technical_indicators_panel` | one bar of one ticker for one indicator | the requested indicators' mean: RSI and ATR 6.5, ADX 10, Bollinger 20, stochastic 7 (45 before its block extremes, 2026-12-15) | 15,000 units for all five (10 ns): 12 tickers of 252 bars | 50,000 units |
| `rolling_factor_loadings` | one value of one window's design (window × columns) | 3.5 | about 42,900 units: 179 windows of 60 bars at three factors | never (serial) |
| `batch_run_strategy` | one bar of one test | 2.7 | about 55,600 units: 28 tests of 2,000 bars | 50,000 units |
| `batch_backtest_crossover` | one bar of one pair | 3.7 | about 40,500 units: 161 pairs of 252 bars | 50,000 units |
| `implied_volatility_batch` | 500 a contract | 0.95 | 316 contracts | 100 contracts |
| `black_scholes_greeks_batch` | 50 a valuation | 1.2 | 2,500 valuations, for a selection of greeks too | 1,000 valuations |
| `fit_preprocess_stats` | one value (rows × columns) | 13 | about 11,500 values | 50,000 values |
| `apply_preprocess_stats` | one value (rows × columns) | 2.2 | about 68,200 values | 50,000 values |
| `cross_sectional_correlation`, Spearman | one row of a date | 40 | 3,750 rows | 50,000 rows |
| `cross_sectional_correlation`, Pearson | one row of a date | 3.0 | 50,000 rows | 50,000 rows |
| `pearson_correlation`, complete columns or shared finite rows: each column's recursion | one value | 3.0 | 50,000 values: 252 rows × 199 columns | 50,000 values |
| `pearson_correlation`, complete columns or shared finite rows: the pair sums | one row of one pair | 0.15 (0.2 before the register tiles) | 1,000,000 row-pairs: 252 rows × 89 columns | 50,000 row-pairs |
| `pearson_correlation`, remaining gapped pairs | one row of one pair | 3.0 | 50,000 row-pairs: 252 rows × 20 columns | 50,000 row-pairs |
| `standardize_by_date` | one value (rows × columns) | 4.5 | about 33,300 values | 50,000 values |
| `rank_by_date` | one value (rows × columns) | 15 | 10,000 values | 50,000 values |
| `permutation_null_ic` | one row of one permutation | 3.0 | 50,000 units | 50,000 units |
| `label_uniqueness` | one row of one entity | 3.0 | 50,000 rows | 50,000 rows |

Three costs are set rather than measured. Pearson's per-date loop barely
scales: it measured 8 ns a row, but at the 18,750 rows that would put at the
threshold its parallel path was 0.74–0.81× on a call made after the workers
went idle, and only 1.07–1.19× warm at 37,500 rows, so its cost is set to
switch where the unit rule did, at 50,000 rows. `label_uniqueness` is set
the same way since its search stopped being the cost (it was 28 ns a row):
what is left is reading each entity's rows n_entities apart, next to rows
the other threads write, and on panels of 2 to 8 entities the parallel
path was 1.35–2.6× slower than one thread from 20,000 to 50,000 rows,
while 64 and 500 entities gained 1.15–1.5×. `permutation_null_ic` was
re-measured after its draws got cheaper, at 0.4–0.6× its previous slope.
And a selection of greeks
costs 13–30 ns a valuation, but the region still paid at the full set's
threshold (a gamma-only grid of 4,000 valuations took 32 µs on the threads
against 53 µs on one), so a selection keeps the full set's cost.

From 150 µs the parallel path measured 1.4–7× faster than the serial one on
back-to-back calls, and about even (0.75–1.2×) on a call made after the
runtime's workers had gone idle, under either wait policy. Against the
previous build, ratios above 1 faster, warm / cold:

| Call | vcomp's own default (workers spin) | `PASSIVE` (the library's default from 2026-10-02) |
|---|---|---|
| Engle-Granger, 8–64 pairs of 252 bars | 2.9–6.7× / 1.5–6.3× | 1.5–3.2× / 1.4–2.4× |
| `rolling_hurst`, n = 300–400, window 100 | 5.3–5.4× / 2.5–3.5× | 2.3–2.9× / 2.3–2.5× |
| `simulate_forward_paths`, 1,000 paths × 21 days (and terminal) | 7.6–7.8× / 3.0–3.2× | 2.7–3.2× / 2.5–2.6× |
| Five-indicator panel, 16 tickers × 252 | 4.5× / 1.9× | 2.2× / 1.7× |
| Spearman IC, 256 dates × 50 | 3.7× / 2.7× | 3.4× / 1.9× |
| `label_uniqueness`, 64 entities | 2.5× / 1.5× | 1.9× / 1.6× |
| `fit_preprocess_stats`, 252 × 128 | 6.3× / 2.9× | 3.6× / 2.2× |

Implied volatility, greeks and preprocessing keep the parallel path they had
at these sizes: a 476-contract chain, a 4,096-valuation greek grid and a
10,000 × 10 `apply_preprocess_stats` take the same path as before. At a
250 µs threshold those three would have run on one thread, 1.3–2.8×
slower. Just above the threshold a cold call can still lose a little: a
252-day Monte Carlo of 132–165 paths measured 0.84–0.92× cold (about
0.1 ms) and 1.4–4.6× warm, and a 127-pair `batch_backtest_crossover`
0.81–0.83× cold under `PASSIVE` and 1.4–5.6× warm.

**`SQT_OMP_MIN_WORK`, when set, is the old unit rule exactly**: a region
goes parallel at tasks × units per task ≥ that many units, and the costs
are ignored. `50000` was the old default. Unset, unparsable or negative
means the time rule. `SQT_NUM_THREADS=1` keeps every region serial, as
before.

**Pooled rank correlations run at once share the cores.** The one region
that divides its threads among concurrent calls is the parallel sort behind
a pooled Spearman correlation (above 50,000 rows): each call inside a
parallel region is counted while it runs, and the sort takes an equal share
of `SQT_NUM_THREADS` (or OpenMP's default) among them. From 8 Python threads
it is 1.2–1.6× faster and uses 1.3–1.7× less CPU. Every other region takes
the configured thread count, as before: shared the same way, the per-date
and per-pair loops measured up to 17% slower, because a share fixed when a
region starts leaves cores idle as the calls around it finish. A call alone
gets exactly what it always did.

Two smaller changes ride along. `permutation_null_ic` hands out its draws
guided rather than in equal static blocks: 1.1–1.8× faster at 12–16
threads, whose cores are not all the same speed. And
`apply_preprocess_stats` tests for NaN inline: MSVC compiled `std::isnan`
to a call into the C runtime DLL for every value, and the inline test is
1.3–1.5× faster on one thread.

None of this changes a result. Every parallel kernel's output is
bit-identical to the previous build at one to sixteen threads, under each
threshold setting and wait policy, and from concurrent callers
(`tests/cpp_bindings/test_thread_count_determinism.py`).

---
## Python-Level Optimisations

Confirmed benchmarks on a 2 000-bar series (Python 3.12, NumPy 2.4):

| Optimisation | Before | After | Speedup | Notes |
|---|---|---|---|---|
| ATR true range | 2.8 ms (`pd.concat` + `.max`) | 0.49 ms (`np.maximum`) | **5.6×** | Single-pass; eliminates 3 Series + concat |
| Trade log serialization | 31 ms (`iterrows`, 500 trades) | 3.6 ms (`to_dict`) | **~9×** | Vectorized dict conversion |
| CVaR computation | 0.83 ms (two-pass) | 0.44 ms (one-pass) | **1.9×** | Single `np.percentile` + boolean mask |
| SPY beta screen | N HTTP requests | 1 request per worker | **~N/workers×** | SPY pre-fetched once per batch — 1 total for single-process runs, once per worker for `n_workers > 1` |
| Backtesting equity curve | — | NumPy cumprod | vectorized | `(1 + returns).cumprod` |
| Portfolio covariance | — | BLAS `pandas.cov` | BLAS-backed | O(n·k²) via LAPACK |
| Screener (50+ tickers) | — | ProcessPoolExecutor | multi-core | Auto async→multiprocess threshold |
| Portfolio simulation (100 tickers × 2 000 bars, monthly) | 1 503 ms (per-ticker `.loc`) | 32 ms (dense matrices) | **47×** | 200 000 pandas label lookups replaced by positional indexing; 500 tickers → **78×** |
| Cross-sectional IC (252 dates × 50 entities) | 91.5 ms (`groupby` + `Series.corr` per date) | 1.26 ms (array passes) | **72.6×** | Was **72%** of a ridge walk-forward run. Balanced panels reshape to `(n_dates, n_entities)`; ragged ones use `np.add.reduceat` over segment bounds. Agreement with the per-date version is 2.2e-16 (spearman) / 5.0e-16 (pearson), including ties and NaN. The multiple shrinks to 1.8× at 2 000 entities as the per-date overhead amortizes. |
| Walk-forward fold masks | `panel["date"].isin(...)` per fold | one `searchsorted` + a per-date gather | — | Also keeps working for splitters whose folds are not contiguous, which purged K-fold needs. |
| Monte Carlo equity bands (`simulate_forward_paths`, 200 000 paths × 60 days) | 796 ms (three `np.percentile` calls along the strided axis) | 272 ms (one call on a transposed copy) | **2.9–3.2×** | 1.9–2.4× at 20 000 × 252, 1.7–1.9× at the default 1 000 paths; the terminal-only variant 1.1–1.4×. The terminal-return 5th percentile is computed once for both VaR and the CVaR threshold. Bit-identical: a band that comes out zero or NaN is recomputed as its own call (note below). |
| Lead-lag p-values (126 names, `max_lag=10`, `min_correlation=0.02`; 99 818 pairs) | 1.3 s (`f_sf` per pair) | 0.10–0.13 s (`f_sf_array`) | **10–13×** | The whole `lead_lag_matrix` call 4.4–5.8×, 1.3–1.6× at the default 0.1 floor. `f_sf`'s double for every input on NumPy 2.0 and 2.4: `math.log`/`math.exp` per element rather than numpy's SIMD versions, and batches under 128 stay on the scalar. |
| Winsorize step fit (2 000 × 200) | 99 ms (two `Series.quantile` per column) | 6.6 ms (one `DataFrame.quantile`) | **15–19×** | 3.3× at 20 000 × 50, 41–56× at 500 × 500. Bit-identical on pandas 2.3 and 3.0. Frames with repeated labels or a non-float64 column keep the per-column calls; the default winsorize + zscore pair runs the fused native path and is unaffected. |
| `cointegration_test`, per pair (500 / 1,000 / 2,000 bars) | 1.09–1.45 / 1.27–1.73 / 1.92–2.62 ms | 0.23–0.30 / 0.38–0.72 / 0.97–1.27 ms | **4.4–5.2× / 2.4–3.8× / 1.7–2.2×** | The native test alone is 0.08–0.13 / 0.23–0.32 / 0.73–1.03 ms; the Python around it went from 1.0–1.3 ms to 0.14–0.19 ms at 500 bars. Two series on one unique index are read without the intersection and label lookups, the half-life gate reads the spread's values rather than a Series aligned with its own lag, the 5% critical value is cached by sample size, and the gate's flatness test skips the standard deviation where it cannot change the answer. Every output is the same bits, on pandas 2.3 and 3.0. Python 3.11 / pandas 3.0: 1.46–1.81 / 1.83–2.06 / 2.42–2.78 → 0.30–0.37 / 0.49–0.54 / 1.15–1.37 ms. |
| `scan_pairs`, 50 names × 500 bars (1,225 pairs, both orders) | 128–146 µs a pair (one index, batch); 2.95–3.43 ms (per-pair loop) | 82–93 µs; 0.73–0.81 ms | **1.5–1.8×; 4.0–4.3×** | The batch path's degenerate-pair guard works out each series' half once, and the tool reads the batch by column instead of `iterrows`. The loop path is the per-pair `cointegration_test` above. Python 3.11 / pandas 3.0: 219–263 → 93–95 µs; 3.78–3.79 → 0.79–0.86 ms. |

> **Portfolio simulator note:** `run_portfolio_simulation` holds prices, target weights and liquidity baselines as dense `(n_bars × n_tickers)` matrices and executes the default cost configuration as array arithmetic. The vectorized rebalance is deliberately narrow — `per_share` commission, the impact model and the ADV constraint each need a per-element decision (a per-order minimum, a per-ticker volatility lookup, an error naming one ticker) and keep the explicit loop, selected automatically by cost model. Both routes are held to the same numbers by tests: agreement with the pre-vectorization implementation is within 1.7e-15 relative across every configuration, with `rebalance_log` identical, the residual being pairwise-vs-sequential summation rather than a different formula. The speedup grows with universe size because the removed cost scaled with tickers × bars. See [Documentation/04_backtesting.md](04_backtesting.md).

> **Cross-sectional IC note:** the centered two-pass correlation form is not
> a refinement. The textbook `n·Σxy − ΣxΣy` shortcut differences two nearly
> equal large numbers on return-scale data and loses most of its significant
> digits; switching to the centered form moved pearson agreement from 2.2e-14
> to 5.0e-16, and a test pins the tighter tolerance so it cannot drift back.
> The same trap caught the native preprocessing kernel from the other
> direction: pandas sums *pairwise* via numpy, and a sequential accumulator
> disagreed in the 12th significant digit until the kernel was changed to
> match. Both are recorded in the CHANGELOG.

> **One call, several percentiles, and the sign of zero:** `np.percentile`
> with several percentiles partitions once at every position any of them
> needs, which puts the same value at each position as one call per
> percentile. But −0.0 and +0.0, or two NaNs, can land in a different
> order, and the interpolated result then differs in its bits — only ever
> where it is zero or NaN. The Monte Carlo bands and the winsorize bounds
> therefore recompute exactly those results as their own call. Without
> that, the single call disagreed in the sign of a zero on hundreds of
> planted inputs (304 band values across 109 of 120 cases), on NumPy 2.0
> and 2.4 and on pandas 2.3 and 3.0. The kernel reaches −0.0 honestly: a −1
> return zeroes a path, and a later return below −1 flips its sign. A thread
> pool over the band columns measured 5–6× at 200 000 paths but 0.98× at the
> default, and `simulate_forward_paths` has no parallelism budget for it to
> respect, so it is not used.

> **Numba fallback** — Indicators, GARCH, Kalman, HMM, network features and signal functions share a JIT decorator. If Numba is unavailable or JIT is disabled, the Python functions remain callable. When the source has no Numba cache locator, the decorator retries without disk caching. The tables distinguish warm JIT times from the one-time compilation cost.

---

<sub>[Standard Quant Tools](../README.md) · [Documentation](README.md) · by Karan Vora · Apache 2.0</sub>

## Modeling and portfolio replay

Reproduce the 36-name comparisons with
`python tests/bench/bench_model_replay.py --bars daily.csv`.
The CSV needs `ts_event`, `symbol`, `open`, `high`, `low`, `close` and
`volume` with UTC session labels. Install `exchange_calendars` for the
XNYS grid and `skops` for the second reload check. The script uses
temporary model packages and prints one JSON record per result. Pass
`--section risk` or `--section models` to run just one comparison.

The following are engineering checks on a cached daily Databento
XNAS.ITCH panel. The bars were unadjusted, and the selected symbols
favor continuous histories. The results can include corporate actions,
survivorship bias and concentration. They establish that the paths run
on observed data. They do not establish investable performance.

The broad pass used 338 names over 939 XNYS sessions. The twelve
bar, liquidity and peer features produced 316,067 decision rows with a
one-bar next-open target and 182,975 rows complete across those features.
A separate variance build used 16 columns including multiscale lags,
a five-bar variance label and the same shared session grid. It retained
315,053 labeled rows, 229,877 complete, with zero infinite feature values.

### Forecasts and saved-model checks

The smaller replay selected 36 names with full daily coverage. Three
walk-forward folds each used 240 training and 70 test dates with a
six-date embargo. The one-bar open-to-open experiments produced 7,560
out-of-sample rows per configuration. A separate score on September 30,
2026 used models trained on data ending earlier in September. Joblib
and skops reloads agreed on the same 36 entities for each configuration.

| Model | Mean daily rank IC | Mean absolute error in decimal returns |
|---|---:|---:|
| Ridge | 0.01035 | 0.01552 |
| Ridge with peer messages | 0.02308 | 0.01559 |
| Joint reduced rank, one and five bars | 0.00822 | 0.01551 |
| Two-regime ridge mixture | 0.01189 | 0.01551 |
| ListNet | 0.02067 | Rank score only |
| Additive spline | ?0.00410 | 0.01589 |
| Causal convolution, four epochs | ?0.00267 | 0.01557 |

The ranker reported NDCG@5 of 0.33384 and NDCG@10 of 0.39169. Use a
matched cutoff and grading rule when comparing rankers. The direction
and magnitude metrics above answer different questions. The joint fit
also requires a closed auxiliary label.

The paired comparisons used the same 210 decision dates, a circular
bootstrap with 10-date blocks and 2,000 draws at seed 101. The mean rank
IC difference versus ridge was +0.01273 for the graph and +0.01032 for
ListNet. Their 95% intervals were [−0.00800, +0.03269] and
[−0.00918, +0.03263]. Both include zero. These comparisons do not
establish a reliable improvement.

| Nominal 90% interval | Coverage | Low volatility | High volatility | Mean width | Interval score |
|---|---:|---:|---:|---:|---:|
| Scale-adjusted ridge | 89.84% | 87.92% | 91.55% | 0.06896 | 0.10095 |
| Quantile boosting with CQR | 90.24% | 95.24% | 84.17% | 0.06409 | 0.09830 |
| Same CQR with five calibration bins | 90.85% | 94.11% | 87.80% | 0.06573 | 0.09768 |

The scale uses trailing realized volatility. Quantile boosting used
16 trees of depth two and two forward calibration blocks. The five-bin
variant was evaluated after inspecting the ungrouped results. Its
high-volatility coverage still fell short of nominal. This comparison
is exploratory and needs a separate period before model selection.

### Matched risk and sizing check

A second replay used 300 training dates, 80 test dates, a six-date
embargo and five folds. The same 36 symbols contributed 14,400 rows
from December 5, 2024 through July 14, 2026. The target was mean squared
log return over the next five bars. QLIKE uses
`mean(log(forecast) + realized / forecast)`. Lower values are better.

| Variance forecast | QLIKE |
|---|---:|
| Training mean | ?5.81977 |
| Trailing five-bar mean | ?5.66700 |
| Trailing 22-bar mean | ?6.40805 |
| EWMA, span 20 | ?6.48040 |
| Log-link model | ?6.62149 |

The ratio of realized to predicted mean variance was **1.76**. Three
names accounted for 52.66% of realized variance. The log-link model
reduced loss yet underestimated overall risk. An identically dated
five-bar open-to-open ridge experiment produced mean rank IC of
0.01217 with six inputs and 0.00251 with fifteen. The paired interval
for the difference was [−0.03661, +0.01628] across 400 dates.

Weekly mean-variance sizing used a fixed IC of 0.025, risk aversion 20,
32 historical bars and a 7% per-name cap. A 50% variance blend used
3,060 exact entity and timestamp matches over 85 rebalances, with zero
fallbacks. Full-window annualized simulated volatility changed from
3.65% to 3.39%, while maximum drawdown changed from ?6.29% to ?6.45%.
Both simulations lost money. Full-window results include initial cash.

### Measuring fit cost

Run `python tests/bench/bench_model_fits.py` for the seeded fixture or
pass `--bars` with a user-supplied daily CSV. The benchmark isolates
estimator fits on a 15,030 ? 8 design with one thread and a warm-up.
Example three-fit median times on the cached sample were 1.99 ms for
reduced rank, 2.55 ms for the regime mixture, 7.19 ms for ListNet,
8.83 ms for the variance model, 19.67 and 56.75 ms for regression and
classification splines, 287.88 ms for discrete hazard and 467.78 ms for
causal convolution. These are local timings. The benchmark's event
labels are derived workload fixtures. Validate execution models on
recorded orders and fills.
