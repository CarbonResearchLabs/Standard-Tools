"""Compare prediction sizing with a trusted reference checkout.

    python tests/bench/bench_prediction_weights.py --reference ../baseline

Both versions of portfolio_eval.py use the active checkout's dependencies.
One warm-up per case, alternating order and exact output checks every run.
"""

import argparse
import importlib.util
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from standard_quant_tools.modeling import portfolio_eval
from standard_quant_tools.modeling.specs import PredictionTransformSpec


def load_reference(path):
    if path.is_dir():
        path = path / "src/standard_quant_tools/modeling/portfolio_eval.py"
    name = portfolio_eval.__name__ + "_reference"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None or not path.is_file():
        raise ValueError("Expected a checkout or its portfolio_eval.py source file")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.transform_predictions_to_weights


def cases():
    rng = np.random.default_rng(631)
    n, d = 260, 80
    columns = list(map(str, range(d)))
    index = pd.bdate_range("2020-01-01", periods=2 * n + 90)
    returns = pd.DataFrame(rng.normal(0, 0.02, (len(index), d)), index, columns)
    scores = pd.DataFrame(rng.normal(0, 1, (n, d)), index[-2 * n :: 2], columns)
    ragged = scores.mask(rng.random((n, d)) < 0.1)
    for method, vol in [
        ("cross_sectional_rank", True),
        ("cross_sectional_zscore", True),
        ("cross_sectional_rank", False),
        ("top_bottom_quantile", False),
        ("sign", False),
        ("cross_sectional_zscore", False),
    ]:
        spec = PredictionTransformSpec(method=method, volatility_scale=vol)
        args = ragged, spec, returns if vol else None
        yield method + ("_vol" if vol else ""), lambda fn, args=args: fn(*args)
    yield "dense_rank", lambda fn: fn(scores, PredictionTransformSpec())


def market_cases(path):
    """Use a local long-format Databento OHLCV file with no vendor calls."""
    bars = pd.read_parquet(path)
    if "ts_event" not in bars.columns:
        bars = bars.reset_index()
    closes = bars.pivot(index="ts_event", columns="symbol", values="close").sort_index()
    returns = closes.pct_change(fill_method=None)
    scores = closes.pct_change(20, fill_method=None).shift(1).iloc[21::5]
    if scores.empty or scores.count(axis=1).max() < 2:
        raise ValueError("Expected at least one date with two lagged 20-bar returns")
    print(
        f"# {len(bars)} bars, {len(closes)} timestamps, {closes.shape[1]} symbols, "
        f"{len(scores)} score dates"
    )
    for method in ("cross_sectional_rank", "cross_sectional_zscore"):
        spec = PredictionTransformSpec(method=method, volatility_scale=True)
        yield method + "_vol", lambda fn, spec=spec: fn(scores, spec, returns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--bars", type=Path, help="Local OHLCV parquet with ts_event, symbol and close"
    )
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    functions = (
        load_reference(args.reference),
        portfolio_eval.transform_predictions_to_weights,
    )
    print("case reference_ms current_ms speedup")
    with threadpool_limits(limits=1):
        workloads = market_cases(args.bars) if args.bars else cases()
        for name, run in workloads:
            samples = ([], [])
            for iteration in range(args.rounds + 1):
                results = [None, None]
                for i in (iteration % 2, 1 - iteration % 2):
                    start = perf_counter_ns()
                    results[i] = run(functions[i])
                    if iteration:
                        samples[i].append((perf_counter_ns() - start) * 1e-6)
                (expected, diagnostics), (actual, current) = results
                pd.testing.assert_frame_equal(expected, actual, check_exact=True)
                if diagnostics != current:
                    raise AssertionError(f"{name} diagnostics differ")
            before, after = map(median, samples)
            print(f"{name} {before:.3f} {after:.3f} {before/after:.2f}", flush=True)


if __name__ == "__main__":
    main()
