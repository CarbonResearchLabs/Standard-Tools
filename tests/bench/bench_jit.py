"""Time every @njit kernel in two fresh, single-threaded processes.

    python -B tests/bench/bench_jit.py --out build/jit.json

One warmup precedes each series. Inputs are rebuilt outside the timer, including
all HMM workspaces and the initial state for each Baum-Welch fit. The Python
worker disables JIT before import so nested calls also run in Python.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "standard_quant_tools"
SEED = 631
RTOL, ATOL = 1e-11, 1e-13


def inventory():
    """Require a fixture when a new kernel is added."""
    for path in sorted(PACKAGE.rglob("*.py")):
        source = path.read_text(encoding="utf-8-sig")
        if "njit" not in source:
            continue
        file = path.relative_to(PACKAGE)
        for fn in ast.walk(ast.parse(source)):
            if not isinstance(fn, ast.FunctionDef):
                continue
            for dec in fn.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if ast.unparse(target).split(".")[-1] == "njit":
                    key = ".".join((PACKAGE.name, *file.with_suffix("").parts, fn.name))
                    yield key, {
                        "file": file.as_posix(),
                        "name": fn.name,
                        "line": dec.lineno,
                    }


def cases():
    from standard_quant_tools.analysis import cointegration, garch, hmm
    from standard_quant_tools.backtest import strategies
    from standard_quant_tools.indicators import momentum, trend, volatility
    from standard_quant_tools.modeling.features import network

    rng = np.random.default_rng(SEED)
    n = 4096
    returns = rng.normal(0, 0.01, n)
    price = 100 * np.exp(np.cumsum(returns))
    y = 1.05 * price + rng.normal(0, 0.4, n)
    for fn in (
        cointegration._kalman_filter_1state,
        cointegration._kalman_filter_2state,
    ):
        yield fn, (y, price, 1e-5, 0.16)
    yield garch._garch11_variance_recursion_numba, (returns**2, 2e-6, 0.08, 0.9)

    x = returns[:512].copy()
    x[128:256] *= 3
    means, start = np.zeros(2), np.full(2, 0.5)
    variances = np.array([0.5, 2.0]) * x.var()
    trans = np.array([[0.95, 0.05], [0.05, 0.95]])
    # Compute once in NumPy so both forward/backward runs see identical data.
    emit = np.exp(-0.5 * (x[:, None] - means) ** 2 / variances) / np.sqrt(
        2 * np.pi * variances
    )
    workspace = np.full_like(emit, np.nan)
    yield hmm._emissions_into, (x, means, variances, workspace)
    yield hmm._emissions, (x, means, variances)
    yield hmm._forward_into, (emit, start, trans, workspace, np.full(2, np.nan))
    yield hmm._forward, (emit, start, trans)
    yield hmm._backward_into, (emit, trans, workspace)
    yield hmm._baum_welch, (
        x,
        means,
        variances,
        trans,
        start,
        5,
        1e-6,
        x.var().item() * 1e-3,
    )

    close = price.copy()
    close[::131] = np.nan
    high, low = close * 1.005, close * 0.995
    yield momentum._rsi_numba, (close, 14)
    yield trend._adx_numba, (high, low, close, 14)
    yield trend._psar_numba, (high, low, 0.02, 0.02, 0.2)
    yield volatility._wilder_atr_kernel, (high, low, close, 14)

    oscillator = np.clip(rng.normal(50, 16, n), 0, 100)
    oscillator[:14] = np.nan
    windows = np.lib.stride_tricks.sliding_window_view(price[:-1], 20)
    warmup = np.full(20, np.nan)
    middle = np.r_[warmup, windows.mean(axis=1)]
    lower = np.r_[warmup, windows.mean(axis=1) - 2 * windows.std(axis=1)]
    upper = np.r_[warmup, windows.max(axis=1)]
    bottom = np.r_[warmup, windows.min(axis=1)]
    yield strategies._rsi_state_machine, (oscillator, 30.0, 70.0)
    yield strategies._bollinger_state_machine, (price, lower, middle)
    yield strategies._donchian_state_machine, (price, upper, bottom)
    yield strategies._vwap_reversion_state_machine, (price, middle, 0.01)

    corr = np.corrcoef(rng.normal(size=(160, 90)))
    yield network._prim_degrees_kernel, (np.sqrt(2 * (1 - corr)),)


def worker(out, rounds):
    # Benchmark the checkout used for the inventory even with an installed wheel.
    sys.path.insert(0, str(PACKAGE.parent))
    from standard_quant_tools._jit import HAS_NUMBA

    compiled = os.environ["NUMBA_DISABLE_JIT"] == "0"
    if compiled != HAS_NUMBA:
        raise RuntimeError("Benchmark requires a working Numba installation")
    archive = {}
    for fn, inputs in cases():
        key = f"{fn.__module__}.{fn.__name__}."
        if key + "samples" in archive:
            raise ValueError(f"Duplicate fixture for {key}")
        samples = []
        for trial in range(rounds + 1):
            args = tuple(a.copy() if isinstance(a, np.ndarray) else a for a in inputs)
            result = None  # Release the previous return outside the timed region.
            start = perf_counter_ns()
            result = fn(*args)
            elapsed = perf_counter_ns() - start
            if trial:
                samples.append(elapsed)
        if bool(getattr(fn, "nopython_signatures", ())) != compiled:
            raise RuntimeError(f"Unexpected execution mode for {key}")
        archive[key + "samples"] = samples
        archive[key + "size"] = len(inputs[0])
        if result is not None:
            outputs = result if isinstance(result, tuple) else (result,)
            for i, value in enumerate(outputs):
                archive[key + f"return_{i}"] = value
        for i, (original, after) in enumerate(zip(inputs, args)):
            if isinstance(original, np.ndarray) and not np.array_equal(
                original, after, equal_nan=True
            ):
                archive[key + f"arg_{i}"] = after
    np.savez(out, **archive)


def compare(compiled, python):
    kernels = dict(inventory())
    for run in (compiled, python):
        measured = {k.removesuffix(".samples") for k in run if k.endswith(".samples")}
        if measured != kernels.keys():
            raise ValueError(f"JIT fixture mismatch: {measured ^ kernels.keys()}")
    for key, row in kernels.items():
        fields = set()
        for mode, run in (("compiled", compiled), ("python", python)):
            samples = run[key + ".samples"].tolist()
            row[mode + "_samples_ns"] = samples
            row[mode + "_ns"] = median(samples)
            fields.update(k for k in run if k.startswith(key + "."))
        row["size"] = int(compiled[key + ".size"])
        checked, mismatches = [], []
        for field in sorted(fields - {key + ".samples"}):
            label = field.removeprefix(key + ".")
            if label != "size":
                checked.append(label)
            if field not in compiled or field not in python:
                mismatches.append(label)
                continue
            a, b = compiled[field], python[field]
            if (
                a.shape != b.shape
                or a.dtype != b.dtype
                or not np.allclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True)
            ):
                mismatches.append(label)
        if not checked:
            raise ValueError(f"No output or modified buffer to compare for {key}")
        row["checked"] = checked
        row["mismatches"] = mismatches
        row["parity"] = not mismatches
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.worker:
        return worker(args.out, args.rounds)

    with TemporaryDirectory() as scratch:
        env = dict(os.environ, NUMBA_CACHE_DIR=scratch, SQT_AUDIT_ENABLED="0")
        for lib in ("SQT", "NUMBA", "OMP", "MKL", "OPENBLAS", "NUMEXPR"):
            env[lib + "_NUM_THREADS"] = "1"
        command = [
            sys.executable,
            "-B",
            __file__,
            "--worker",
            "--rounds",
            str(args.rounds),
        ]
        a, b = Path(scratch) / "compiled.npz", Path(scratch) / "python.npz"
        for disabled, path in (("0", a), ("1", b)):
            env["NUMBA_DISABLE_JIT"] = disabled
            subprocess.run([*command, "--out", str(path)], env=env, check=True)
        with np.load(a) as compiled, np.load(b) as python:
            rows = list(compare(compiled, python))
    report = {
        "format": 1,
        "seed": SEED,
        "rounds": args.rounds,
        "rtol": RTOL,
        "atol": ATOL,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    failed = [row["name"] for row in rows if not row["parity"]]
    print(f"{len(rows)} kernels timed. Parity failures: {failed}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
