# Performance harnesses

Not pytest tests -- they take minutes and measure wall-clock time, so they are
run by hand (or by a dedicated CI job), not as part of the suite.

    # per-kernel scaling, serial and parallel
    SQT_NUM_THREADS=1 python tests/bench/bench_kernels.py
    python tests/bench/bench_kernels.py

    # universe-scale: pair scan, portfolio simulation, panel transform, Monte Carlo
    python tests/bench/bench_universe.py

    # option chains: implied vol over 476 contracts, greeks on a 61-spot grid,
    # the zero-gamma search -- one call per contract against one per chain
    python tests/bench/bench_options.py

    # the modeling pipeline: IC, dataset build, walk-forward, estimators
    python tests/bench/bench_modeling.py
    python tests/bench/bench_modeling.py ic build      # or one section at a time

    # one build of the extension against another (OpenMP runtime, PGO,
    # clang-cl): the same kernels on the raw bindings, median and spread per
    # process
    python tests/bench/bench_build.py --json vcomp_1.json
    SQT_NUM_THREADS=1 python tests/bench/bench_build.py --json vcomp_serial_1.json

    # the training workload for a profile-guided build (run it against the
    # SQT_PGO_GENERATE=ON extension; see Documentation/30_build_guide.md)
    python tests/bench/pgo_training.py

The [performance guide](../../Documentation/16_performance.md) separates
backend comparisons, build comparisons and daily market-data replays.
The harnesses here generate their own inputs. They exercise the same code
paths without requiring a data subscription. The guide gives the dates,
coverage rules and timing method for the separate market-data results.

`bench_options.py` backs the option-chain table in the same document.

`bench_build.py` backs its build-variant section. A difference between two
builds is smaller than the difference between two processes of one build, so
that section runs it ten times per build and thread setting, interleaving the
builds, and reports the median of the per-process medians with their range.
Two builds can be measured side by side without rebuilding in between by
copying `src/standard_quant_tools/` (extension included) to two directories
and pointing `PYTHONPATH` at each: the copied C++ sources travel with the
copy, so the import-time source check still matches.

To compare two revisions built with the same Python ABI and OpenMP runtime
in one process, point `--against` at the trusted baseline package directory
containing the older extension. The current build supplies the inputs.
The harness compares complete outputs, including array dtype, shape and
bytes, before each case. It stops on a difference. It then alternates call
order, discards two warm-up pairs and times `BENCH_REPS` pairs on the same
arrays. The JSON includes both build records and both sets of timings.
For different runtimes, use separate processes as above.

    SQT_NUM_THREADS=1 BENCH_REPS=21 python tests/bench/bench_build.py --against ../old/src/standard_quant_tools --json serial.json
    SQT_NUM_THREADS=4 BENCH_REPS=15 python tests/bench/bench_build.py --against ../old/src/standard_quant_tools --json parallel.json

The current build has 35 cases. Grouped and interleaved date codes
measure standardization and cross-sectional Pearson correlation on the
same observations. The ranking cases include previously ordered values.
The equity liquidity case uses 500 symbols over 1,000 sessions, with
gaps in volume. Two option path cases time the reductions on a shared
array of 16,384 antithetic draws over 90 observations. They exclude
random number generation and payoff evaluation.

For Pearson correlation the same
2,106 × 235 Fortran-ordered panel runs dense, with its first row missing,
and with one extra missing value in a single column. The last case checks
the pairwise path for one affected column. Two more cases use 300,000 rows of three forecasts
with ties and different missing values. One returns ranks alone and the
other also returns counts. The combined case runs only on builds that
provide it. The workflow comparison in the guide includes the cost of
obtaining counts separately on the baseline.

`bench_universe.py` measures per-unit costs on a small universe and multiplies
out to 500/2,000 tickers. The multiplication is printed alongside the measured
unit cost so the extrapolation is visible and checkable, not baked in.

`bench_modeling.py` backs the CHANGELOG's synthetic-panel modelling figures:
the IC kernel, dataset builds, engine runs and per-estimator runs. It patches `DataFactory` with a synthetic in-memory universe, so no measurement
includes network time. Its `build` section attributes time to feature
computation directly rather than A/B-ing whole builds: repeated on an ordinary
workstation, a whole-build A/B of the same change returned ratios from 0.62x to
1.39x — a spread wider than the effect being measured. When an end-to-end
comparison is that noisy, the honest move is to measure the part that changed,
and to say so.
