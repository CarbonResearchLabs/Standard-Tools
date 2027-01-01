# Individual performance results

Measured January 1, 2027 on Windows x64, Intel Core i7-13620H, CPython 3.12.1,
NumPy 2.5.5 and Numba 0.68.1. The Release extension used Clang 23.1.2,
LLVM OpenMP 5.1 and AVX2 + FMA. [Reproduction guide](../../tests/bench/README.md#individual-measurements).

## Which table to use

| Question | Table | Unit and scope |
| --- | --- | --- |
| How long does a request take? | [304 tools](tools.csv) | Milliseconds per dispatch across 13 runtimes |
| How does a native entry scale? | [56 bindings](bindings.csv) | Microseconds for all cases of each binding per round |
| Which input size benefits? | [179 native cases](native.csv) | Microseconds per binding call at one and four threads |
| How much does compilation help? | [18 JIT kernels](jit.csv) | Microseconds per warmed call and its Python fallback |
| Where did the Python tests spend time? | [4,347 Python definitions](python.csv) | Total milliseconds and active segment percentiles in microseconds |
| Where did the C++ tests and replays spend time? | [410 C++ definitions](cpp.csv) | Total milliseconds and mean nanoseconds per invocation |

The first four tables time ordinary code. The last two use separate
instrumented runs. Use them to locate expensive paths, then time the
affected workload with instrumentation off. Blank measurements indicate
no sample. MAD is the median absolute deviation from the median.

## Dispatch

Each tool ran once to warm up and seven times for measurement. A temporary
store restores the same published inputs and initial audit state before
each pass. The clock includes validation, dispatch, serialization performed
by the runtime and durable audit writes. Fixture preparation and subsequent
audit verification run outside the clock. The tool inputs are deterministic
offline fixtures. These times exclude network and vendor response latency.

Of 304 tools, 294 returned results. The median of their individual medians
was **18.60 ms**. The slowest three were `run_feature_ablation` (413.12 ms),
`build_model_sleeves` (277.21 ms) and `run_model_experiment` (201.15 ms).
Ten tools exercised documented refusals because the fixtures lack tick,
quote, depth, order and vendor services or a remote model store. Filter
`status=ok` to study successful requests. A refusal timing only measures
validation and error handling.

## Native calls and JIT

Each native run used the same seeded inputs, two warm-up rounds and
15 measured rounds. The median sum of 179 calls per round was **134.06 ms**
with one thread and **89.72 ms** with four (1.49×). Every input and output
digest matched across runs. Array descriptions give NumPy dtype and shape
in argument order. The case ID preserves the fixture order within a binding.
A binding's median comes from its per-round sums, so adding case medians
can give a different answer.

Four threads reduced the median for 26 of 56 bindings. The largest
ratios were 3.12× for `rank_by_date`, 3.09× for `batch_run_strategy` and
2.85× for `rolling_hurst`. Small cases often saw little benefit and some
slowed down. Use the case timings and dispersion when choosing thread
budgets. All ratios divide the one-thread time by the four-thread time.

The JIT comparison used fresh processes, a warm-up and seven samples per
mode at one thread. All 18 checks passed for the final return values and
modified array arguments. Shapes and dtypes must match, with relative
tolerance 1e-11, absolute tolerance 1e-13 and matching NaNs for floating
point values. The speedup column divides Python time by compiled time.
The length column gives the first array's leading dimension.

## Prediction sizing before and after

The reference was `0cb5306`. Each pair ran in alternating order on the
same data with one worker. Every run compared weights exactly, including
their labels, and compared the diagnostics. The new path estimates
trailing volatility once per panel and batches dates by available name
count while preserving each date's instrument order.

| Input and transform | Earlier median (ms) | Updated median (ms) | Speedup |
| --- | ---: | ---: | ---: |
| Databento, volatility-scaled rank | 101.608 | 23.448 | 4.33× |
| Databento, volatility-scaled z-score | 92.698 | 21.184 | 4.38× |
| Sparse, volatility-scaled rank | 1,433.763 | 25.961 | 55.23× |
| Sparse, volatility-scaled z-score | 1,440.224 | 18.073 | 79.69× |
| Sparse, rank | 326.083 | 23.119 | 14.10× |
| Sparse, top and bottom quantiles | 256.106 | 19.613 | 13.06× |
| Sparse, sign | 37.466 | 6.890 | 5.44× |
| Sparse, z-score | 95.609 | 11.093 | 8.62× |
| Dense, rank | 9.586 | 7.330 | 1.31× |

The Databento replay used 42,437 cached daily bars for 40 symbols from
January 3, 2023 through December 31, 2026. Scores were 20-bar returns
lagged one bar, sampled every fifth timestamp for 212 score dates.
Seven measured pairs followed one warm-up pair. Only aggregate results
are published. The synthetic comparison used five measured pairs on
260 dates and 80 names, 610 historical return rows and a 10% independent
gap probability in the sparse panel. Changing constituents on nearly
every date exposes more repeated work than the market sample.

## Reading the function profiles

* Python captured 4,303 definitions during pytest runs. The JIT table
  covers 14 more whose Python bodies did not run under the profiler.
  Four JIT kernels also had Python observations. The remaining rows
  are 23 interface stubs and seven Bloomberg paths without the optional
  terminal SDK. File locations are relative to `src/standard_quant_tools`.
* A Python start counts entry into a named function. Yield and resume
  split a call into active segments. Unwinds count exceptional exits,
  including tested refusals. Median and p95 use the lower edge of the
  nearest-rank histogram bucket, within 1/64 of the recorded duration.
  Local time subtracts monitored children on the same thread. It includes
  external libraries, native work, I/O, scheduling and instrumentation.
* Python totals combine four test groups with focused reruns of changed
  functions and less common public entry points. A function's syntax
  digest excludes superseded implementations. The groups run concurrently
  and can exercise the same call sites. Counts reflect this workload.
* The C++ inventory covers named function definitions under
  `src/standard_quant_tools/_cpp`. Of 403 instrumented bodies, 391 ran.
  Eleven alternate architecture stubs and one compiler-specific CPU
  probe were outside this build. The seven other entries are four deleted
  members, one defaulted member and two constexpr functions.
* The instrumented extension and 21 test executables use thread-local
  call stacks. The run includes seeded binding replays, an SSE2 Hurst
  build and a sparse-shock GARCH fit. Instrumentation changes inlining
  and vectorization. Very small functions can spend more time on the
  clock than on arithmetic. Overlapping threads and nested calls make
  the sum of inclusive times unsuitable as elapsed time.
* Neither source inventory enumerates lambdas, generated wrappers or
  individual template instantiations. Python child processes need their
  own profiles. Host load, filesystem behavior and CPU affinity affect
  all measurements.
