"""Build-variant benchmark: the same kernels, whichever extension is built.

Compares builds of `_sqt_core` rather than kernels against their fallbacks --
the OpenMP runtime (vcomp against LLVM's libomp under SQT_OPENMP_LLVM), a
profile-guided build against a plain one, clang-cl against cl. Each kernel
is timed on the raw binding, warm, REPS times in this process, and the
median is reported with the fastest and slowest run beside it. A build
comparison needs more than one process as well: run this several times per
build and compare the medians of the per-process medians, which is what
`--json` is for.

    python tests/bench/bench_build.py                      # OpenMP default
    SQT_NUM_THREADS=1 python tests/bench/bench_build.py    # serial kernels
    python tests/bench/bench_build.py --json out.json      # machine-readable
    python tests/bench/bench_build.py --against ../old/src/standard_quant_tools

The optional paired comparison alternates calls with a trusted older build
using the same extension filename and runtime. It checks exact output before
timing, discards two warm-up pairs, then reports both medians.

The header prints the build facts (`_sqt_core.__build_info__`), so a result
file says which build produced it.

TWO REGIMES, because the runtimes differ in both and a library meets both:

- WARM: each kernel is called back to back for BENCH_WARMUP seconds
  (default 0.25) before its REPS timed calls. A single warm-up call was not
  enough in either direction: a serial kernel timed right after a parallel
  one ran up to 1.6x slower on vcomp, whose idle workers keep spinning for
  about 100 ms after a region, and a short kernel timed right after a pause
  ran up to 3x slower while the core left its idle clock.
- COLD (`--cold N`, parallel kernels only): N single calls, each after
  BENCH_IDLE seconds (default 0.3) without work -- a kernel called between
  stretches of Python, after the runtime's workers have gone to sleep.
"""

import argparse
import gc
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

import standard_quant_tools
from standard_quant_tools import _sqt_core as c

REPS = int(os.environ.get("BENCH_REPS", "15"))
WARMUP = float(os.environ.get("BENCH_WARMUP", "0.25"))
IDLE = float(os.environ.get("BENCH_IDLE", "0.3"))


def cold(fn, calls):
    runs = []
    for _ in range(calls):
        time.sleep(IDLE)
        t0 = time.perf_counter()
        fn()
        runs.append((time.perf_counter() - t0) * 1e3)
    return runs


def timed(fn, reps=REPS):
    fn()
    until = time.perf_counter() + WARMUP
    while time.perf_counter() < until:
        fn()
    runs = []
    gc.disable()
    try:
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            runs.append((time.perf_counter() - t0) * 1e3)
    finally:
        gc.enable()
    return runs


def prices(n, seed):
    r = np.random.default_rng(seed)
    return 100.0 * np.exp(np.cumsum(r.normal(0, 0.01, n)))


def ohlc(n, seed):
    cl = prices(n, seed)
    return cl * 1.005, cl * 0.995, cl


def cases():
    rng = np.random.default_rng(7)
    out = []

    def case(name, parallel, fn):
        out.append((name, parallel, fn))

    # rolling regression: serial, the AVX2+FMA reduction on a capable CPU
    y, x = prices(200_000, 2), prices(200_000, 3)
    case("rolling_beta n=200k w=60", False, lambda core=c: core.rolling_beta(y, x, 60))
    case(
        "rolling_beta n=200k w=252", False, lambda core=c: core.rolling_beta(y, x, 252)
    )
    yf, f = rng.normal(0, 1, 5_000), rng.normal(0, 1, (5_000, 3))
    case(
        "rolling_factor_loadings n=5k w=252 k=3",
        False,
        lambda core=c: core.rolling_factor_loadings(yf, f, 252),
    )

    # backtest grids: parallel across combinations
    p2k = prices(2_000, 1)
    s2k = rng.choice([-1.0, 0.0, 1.0], (2_000, 2_000))
    case(
        "batch_run_strategy 2000 bars x 2000",
        True,
        lambda core=c: core.batch_run_strategy(p2k, s2k),
    )
    p500 = prices(500, 4)
    s500 = rng.choice([-1.0, 0.0, 1.0], (5_000, 500))
    case(
        "batch_run_strategy 500 bars x 5000",
        True,
        lambda core=c: core.batch_run_strategy(p500, s500),
    )
    ind = np.cumsum(rng.normal(0, 1, (50, 2_000)), axis=1)
    pairs = np.array([[a, b] for a in range(50) for b in range(50) if a != b], np.int32)
    case(
        "batch_backtest_crossover 2000 x 2450",
        True,
        lambda core=c: core.batch_backtest_crossover(p2k, ind, pairs),
    )

    # the indicator panel: parallel across tickers
    close = np.vstack([prices(1_000, 100 + i) for i in range(500)])
    high, low = close * 1.01, close * 0.99
    case(
        "technical_indicators_panel 500 x 1000",
        True,
        lambda core=c: core.technical_indicators_panel(
            high,
            low,
            close,
            compute_rsi=True,
            compute_adx=True,
            compute_atr=True,
            compute_bollinger=True,
            compute_stochastic=True,
        ),
    )

    # portfolio simulation: the serial bar loop on dense matrices
    n_bars, n_tickers = 2_000, 1_000
    pc = np.ascontiguousarray(
        100.0 * np.exp(np.cumsum(rng.normal(0, 0.015, (n_bars, n_tickers)), axis=0))
    )
    rebal = np.arange(0, n_bars - 1, 21, dtype=np.int64)
    w = rng.normal(0, 1, (rebal.size, n_tickers))
    w = np.ascontiguousarray(w / np.abs(w).sum(axis=1, keepdims=True))
    gaps = np.ones(n_bars)

    def portfolio(core=c):
        res = core.run_portfolio_simulation(
            pc, pc, w, rebal, gaps, 1e6, 0.001, 0.001, 0.0005, 1.0, 1.0,
            0.0, 0.0, 0, None, None, 0, 0.0, 0.0, False, 0.0, 0.0,
        )  # fmt: skip
        assert int(res["status"]) == 0, res["status"]
        return res

    case("run_portfolio_simulation 1000 x 2000", False, portfolio)

    # option chains: parallel across contracts / grid points
    n = 476
    strike = 230.0 * np.tile(np.linspace(0.7, 1.35, 14), 34)
    expiry = np.repeat(np.linspace(7, 730, 34), 14) / 365.0
    vol = 0.24 - 0.35 * np.log(strike / 230.0)
    is_call = (np.arange(n) % 2).astype(np.uint8)
    spot, rate, q = np.full(n, 230.0), np.full(n, 0.043), np.full(n, 0.005)
    fair = c.black_scholes_greeks_batch(spot, strike, expiry, vol, rate, q, is_call)
    quote = fair["price"] * np.exp(rng.normal(0.0, 0.02, n))
    case(
        "implied_volatility_batch 476",
        True,
        lambda core=c: core.implied_volatility_batch(
            quote, spot, strike, expiry, rate, q, is_call
        ),
    )
    spots = 230.0 * np.linspace(0.7, 1.3, 61)
    case(
        "black_scholes_greeks_batch 61 x 476",
        True,
        lambda core=c: core.black_scholes_greeks_batch(
            spots, strike, expiry, vol, rate, q, is_call, grid=True
        ),
    )

    # other parallel kernels
    a = rng.normal(0, 0.01, 5_000)
    case(
        "rolling_hurst n=5000 w=252",
        True,
        lambda core=c: core.rolling_hurst(a, 252, 1, "dfa", 10),
    )
    r = rng.normal(0, 0.01, 2_000)
    case(
        "simulate_forward_paths 20k x 252",
        True,
        lambda core=c: core.simulate_forward_paths(r, 252, 20_000, 20, 1e4, 42),
    )

    # branch-heavy serial code: single backtests, state machines, indicators
    p5k = prices(5_000, 5)
    sig5k = rng.choice([-1.0, 0.0, 1.0], 5_000)
    case("run_strategy n=5000", False, lambda core=c: core.run_strategy(p5k, sig5k))
    big = prices(200_000, 6)
    # a 20-bar entry channel and a 10-bar exit channel, known at the prior bar
    windows = np.lib.stride_tricks.sliding_window_view
    entry = np.full(big.size, np.nan)
    exit_ = np.full(big.size, np.nan)
    entry[20:] = windows(big, 20).max(axis=1)[:-1]
    exit_[10:] = windows(big, 10).min(axis=1)[:-1]
    case(
        "donchian_state_machine n=200k",
        False,
        lambda core=c: core.donchian_state_machine(big, entry, exit_),
    )
    vwap = big * (1.0 + rng.normal(0, 0.01, big.size))
    case(
        "vwap_reversion_state_machine n=200k",
        False,
        lambda core=c: core.vwap_reversion_state_machine(big, vwap, 0.01),
    )
    h, lo_, cl = ohlc(200_000, 8)
    case(
        "technical_indicators n=200k (all 5)",
        False,
        lambda core=c: core.technical_indicators(
            h,
            lo_,
            cl,
            compute_rsi=True,
            compute_adx=True,
            compute_atr=True,
            compute_bollinger=True,
            compute_stochastic=True,
        ),
    )
    case(
        "parabolic_sar n=200k",
        False,
        lambda core=c: core.parabolic_sar(h, lo_, 0.02, 0.02, 0.2),
    )
    # the CUSUM scan of an AR(1) null: serial, 200 paths of 2,105 steps.
    # Drawn last so the inputs of every case above are unchanged.
    zc = rng.normal(0, 1, (200, 2_105))
    case("cusum_peaks 200 x 2105", False, lambda core=c: core.cusum_peaks(zc, 631, 0.5))
    # pandas' correlation matrix, as hierarchical_risk_parity asks for it: a
    # Fortran-ordered panel of 235 complete columns, parallel over column
    # blocks. Drawn last, like the case above, so no other input moves.
    returns = np.asfortranarray(rng.normal(0, 0.012, (2_106, 235)))
    case(
        "pearson_correlation 2106 x 235",
        True,
        lambda core=c: core.pearson_correlation(returns, 1),
    )
    # The serial kernels of the CHANGELOG entry of 2026-10-04, drawn last so
    # no other input moves: a 2,000-step American put, one regime EM step
    # on 5,000 returns with 4 regimes, and the two order-event passes over a
    # 200,000-event coded stream.
    steps = 2_000
    dt = 1.0 / steps
    up = np.exp(0.3 * np.sqrt(dt))
    powers = np.arange(steps + 1, dtype=float)
    lattice_up, lattice_down = np.power(up, powers), np.power(1.0 / up, powers)
    probability = (np.exp(0.01 * dt) - 1.0 / up) / (up - 1.0 / up)
    case(
        "binomial_lattice 2000 steps, American",
        False,
        lambda core=c: core.binomial_lattice(
            lattice_up,
            lattice_down,
            100.0,
            110.0,
            -1.0,
            probability,
            np.exp(-0.04 * dt),
            True,
        ),
    )
    regime_returns = rng.normal(0.0003, 0.012, 5_000)
    means = np.quantile(regime_returns, np.linspace(0.1, 0.9, 4))
    variances = np.full(4, regime_returns.var(ddof=1))
    case(
        "regime_em 5000 x 4, 10 iterations",
        False,
        lambda core=c: core.regime_em(
            regime_returns, means, variances, np.full(4, 0.25), 10
        ),
    )
    n = 200_000
    actions = rng.choice([0, 0, 0, 1, 1, 2, 4], size=n).astype(np.int64)
    orders = np.minimum(np.cumsum(actions == 0), n - 1).astype(np.int64)
    sides = rng.integers(0, 2, n).astype(np.int64)
    price = 100.0 + rng.integers(-8, 9, n) * 0.01
    size = rng.integers(1, 9, n) * 100.0
    snapshot = np.zeros(n, dtype=bool)
    stamps = np.cumsum(rng.integers(1, 10_000_000, n)).astype(np.int64)
    case(
        "order_queue_ahead 200k events",
        False,
        lambda core=c: core.order_queue_ahead(
            orders, n, actions, sides, price, size, snapshot
        ),
    )
    case(
        "order_lifetimes 200k events",
        False,
        lambda core=c: core.order_lifetimes(orders, n, actions, snapshot, stamps),
    )
    # A first difference removes the first observation for every name.
    # One extra gap requires pairwise handling for the affected column.
    shared = returns.copy(order="F")
    shared[0] = np.nan
    mixed = shared.copy(order="F")
    mixed[1, 0] = np.nan
    case(
        "pearson_correlation shared gap 2106 x 235",
        True,
        lambda core=c: core.pearson_correlation(shared, 1),
    )
    case(
        "pearson_correlation mixed gaps 2106 x 235",
        True,
        lambda core=c: core.pearson_correlation(mixed, 1),
    )
    # Three forecast columns with ties and different coverage by date.
    codes = np.repeat(np.arange(1000, dtype=np.int64), 300)
    forecasts = np.asfortranarray(rng.normal(size=(codes.size, 3)).round(2))
    forecasts[::17, 1] = np.nan
    forecasts[::11, 2] = np.nan
    case(
        "rank_by_date 300k x 3",
        True,
        lambda core=c: core.rank_by_date(forecasts, codes, 1000),
    )
    if hasattr(c, "_rank_and_counts"):
        case(
            "rank and counts 300k x 3",
            True,
            lambda core=c: core._rank_and_counts(forecasts, codes, 1000),
        )

    # Ordered dates, interleaved dates and ties exercise distinct grouping
    # and ranking costs. Keep the original cases and random draws unchanged.
    dense_scores = forecasts[:, 0].copy()
    other_scores = forecasts[:, 1].copy()
    other_scores[::17] = 0.0
    interleaved = np.tile(np.arange(1000, dtype=np.int64), 300)
    for label, groups in (("grouped", codes), ("interleaved", interleaved)):
        case(
            f"standardize_by_date {label} 300k x 3",
            True,
            lambda core=c, g=groups: core.standardize_by_date(forecasts, g, 1000, 3.0),
        )
        case(
            f"Pearson IC {label} 300k",
            True,
            lambda core=c, g=groups: core.cross_sectional_correlation(
                dense_scores, other_scores, g, 1000, False
            ),
        )
    ordered = np.asfortranarray(
        np.sort(forecasts.reshape(1000, 300, 3), axis=1).reshape(-1, 3)
    )
    case(
        "rank_by_date ordered 300k x 3",
        True,
        lambda core=c: core.rank_by_date(ordered, codes, 1000),
    )
    if hasattr(c, "rolling_equity_liquidity"):
        closes = close.T.copy(order="F")
        volumes = np.asfortranarray(rng.integers(0, 100000, closes.shape).astype(float))
        volumes[::29, ::7] = np.nan
        case(
            "equity liquidity 1000 x 500",
            True,
            lambda core=c: core.rolling_equity_liquidity(closes, volumes, 21),
        )
    if hasattr(c, "option_path_pairs"):
        shocks = rng.standard_normal((16384, 90))
        scale = np.full(90, 0.2 / np.sqrt(90.0))
        drift = np.arange(1, 91) * (-0.02 / 90.0)
        for kind, averages in (("Asian", True), ("barrier", False)):
            case(
                f"option_path_pairs {kind} 16384 x 90",
                True,
                lambda core=c, a=averages: core.option_path_pairs(
                    shocks, drift, scale, a
                ),
            )
    return out


def _baseline(directory):
    """Load the same ABI from a trusted, separately built package directory."""
    current = Path(c.__file__).resolve()
    path = (directory / current.name).resolve(strict=True)
    if current.samefile(path):
        raise SystemExit("the baseline is the current binary")
    spec = importlib.util.spec_from_file_location("_baseline._sqt_core", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _same_output(a, b):
    # Preserve signed zero, NaN payloads and dtype as well as shape.
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_output(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_same_output(x, y) for x, y in zip(a, b))
    if isinstance(a, (np.ndarray, np.generic)):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, float):
        return np.float64(a).tobytes() == np.float64(b).tobytes()
    return a == b


def _paired(name, fn, baseline):
    """Check complete outputs, then time paired calls on the same arrays."""
    expected = fn(baseline)
    if expected is None or not _same_output(expected, fn(c)):
        raise SystemExit(f"{name}: missing or unequal output")
    del expected
    builds = (baseline, c)
    runs = ([], [])
    enabled = gc.isenabled()
    gc.disable()
    try:
        for i in range(REPS + 2):
            for j in (i % 2, 1 - i % 2):
                start = time.perf_counter_ns()
                result = fn(builds[j])
                elapsed = time.perf_counter_ns() - start
                del result
                if i >= 2:
                    runs[j].append(elapsed / 1e6)
    finally:
        if enabled:
            gc.enable()
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", help="write the per-kernel runs here")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--against",
        type=Path,
        metavar="PACKAGE_DIR",
        help="alternate with a trusted, ABI-compatible baseline and require exact outputs",
    )
    mode.add_argument(
        "--cold",
        type=int,
        default=0,
        metavar="N",
        help="also time N calls of each parallel kernel, each after an idle pause",
    )
    args = parser.parse_args()

    status = standard_quant_tools.native_build_status()
    if not status.used:
        raise SystemExit(
            f"the extension is not in use ({status.verdict}); nothing to measure"
        )
    facts = dict(c.__build_info__)
    threads = os.environ.get("SQT_NUM_THREADS", "(unset)")
    print(
        f"# build: compiler={facts.get('compiler')} openmp={facts.get('openmp')} "
        f"runtime={facts.get('openmp_runtime')} pgo={facts.get('pgo')} "
        f"native_arch={facts.get('native_arch')} digest={facts['source_digest'][:12]}"
    )
    print(f"# SQT_NUM_THREADS={threads}  reps={REPS}")
    if REPS < 1:
        parser.error("BENCH_REPS must be positive")
    baseline = _baseline(args.against) if args.against is not None else None
    results = {}
    report = {"facts": facts, "threads": threads, "reps": REPS, "results": results}
    if baseline is not None:
        info = dict(baseline.__build_info__)
        report.update(baseline=info, warmup_pairs=2)
        print(
            f"# baseline: digest={info['source_digest'][:12]}  exact outputs required"
        )
    for name, parallel, fn in cases():
        if baseline is None:
            runs = timed(fn)
        else:
            before, runs = _paired(name, fn, baseline)
        results[name] = {"parallel": parallel, "runs_ms": runs}
        line = (
            f"{name:<42} {statistics.median(runs):10.3f} ms"
            f"   [{min(runs):.3f} .. {max(runs):.3f}]"
        )
        if baseline is not None:
            results[name]["baseline_ms"] = before
            old = statistics.median(before)
            line += f"   baseline {old:.3f} ms   {old / statistics.median(runs):.2f}x"
        if args.cold and parallel:
            cold_runs = cold(fn, args.cold)
            results[name]["cold_ms"] = cold_runs
            line += f"   cold {statistics.median(cold_runs):.3f} ms"
        print(line)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
