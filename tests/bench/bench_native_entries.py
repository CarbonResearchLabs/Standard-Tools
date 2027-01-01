"""Measure every public native binding on the seeded PGO fixtures.

    python tests/bench/bench_native_entries.py --rounds 15 --json native.json
    python tests/bench/bench_native_entries.py --check native.json --json next.json

An untimed pass builds the fixtures and supplies reference outputs, including
values consumed by later calls. Replay the same cases in their original order
for every warm-up and measured round. The clock surrounds only the raw binding
call, including its Python dispatch and result construction. It excludes RNG,
fixture generation, digest checks and result destruction.

Each case has one sample per measured round. An entry's median_call_ns is the
median of its case medians, giving each workload fixture equal weight. Inspect
the cases for size-specific latency. The entry and workload round_ns sum call
times in each round. These sums exclude setup and are not elapsed wall time.

--check requires identical fixtures and bitwise-identical reference outputs.
This detects changes between runs, including floating-point and ISA differences.
It does not independently establish the mathematical correctness of a kernel.
"""

import argparse
import gc
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from statistics import median

import numpy as np

if __package__:
    from .pgo_training import run_round
else:  # Direct script invocation.
    from pgo_training import run_round


def _digest(value):
    """Hash nested binding values, preserving shape, dtype and float bits."""
    digest = hashlib.sha256()

    def add(v):
        if isinstance(v, dict):
            digest.update(b"{")
            for key in sorted(v):
                add(key)
                add(v[key])
            digest.update(b"}")
        elif isinstance(v, (list, tuple)):
            digest.update(b"[" if isinstance(v, list) else b"(")
            for item in v:
                add(item)
            digest.update(b"]" if isinstance(v, list) else b")")
        elif isinstance(v, (np.ndarray, np.generic, float)):
            a = np.asarray(v)
            if a.dtype.hasobject:
                raise TypeError("object arrays are not reproducible benchmark values")
            digest.update(
                f"{type(v).__name__}{a.dtype.str}{a.shape}:{a.nbytes}:".encode()
            )
            digest.update(a.data if a.flags.c_contiguous else a.tobytes())
        elif v is None or isinstance(v, (bool, int, str)):
            data = repr(v).encode()
            digest.update(f"{len(data)}:".encode())
            digest.update(data)
        else:
            raise TypeError(f"unsupported benchmark value {type(v).__name__}")

    add(value)
    return digest.hexdigest()


def _argument(v):
    if isinstance(v, np.ndarray):
        return {
            "dtype": v.dtype.str,
            "shape": list(v.shape),
            "strides": list(v.strides),
        }
    return v.item() if isinstance(v, np.generic) else v


def _check_reference(name, result):
    # A failure result can repeat exactly while timing an early exit. None
    # inside a tuple (e.g. the optional reality-check output) is legitimate.
    if result is None or (isinstance(result, (dict, tuple, list, str)) and not result):
        raise ValueError(f"{name} returned no result")
    if isinstance(result, np.ndarray) and not result.size:
        raise ValueError(f"{name} returned an empty array")
    if name == "run_portfolio_simulation" and result["status"] != 0:
        raise ValueError(f"{name} failed at bar {result['bar']}")
    if name == "garch11_fit" and not result["success"]:
        raise ValueError(f"{name} failed: {result['message']}")


class _Fixtures:
    """Record the arguments and preserve dependencies of the PGO workload."""

    def __init__(self, core):
        self._core = core
        self._calls = []
        self._entries = {}

    def __getattr__(self, name):
        function = getattr(self._core, name)

        def record(*args, **kwargs):
            cases = self._entries.setdefault(name, [])
            case = {
                "id": f"{name}[{len(cases)}]",
                "args": [_argument(a) for a in args],
                "kwargs": {k: _argument(v) for k, v in kwargs.items()},
                "input_sha256": _digest((args, kwargs)),
                "runs_ns": [],
            }
            result = function(*args, **kwargs)
            _check_reference(name, result)
            case["output_sha256"] = _digest(result)
            cases.append(case)
            self._calls.append((function, args, kwargs, case))
            return result

        return record

    def _check_coverage(self):
        public = {
            name
            for name in dir(self._core)
            if not name.startswith("_") and callable(getattr(self._core, name))
        }
        difference = public.symmetric_difference(self._entries)
        if difference or not public:
            raise ValueError(f"native workload coverage mismatch: {sorted(difference)}")

    def _replay(self, measured, clock):
        for fn, args, kwargs, case in self._calls:
            if measured:
                start = clock()
                result = fn(*args, **kwargs)
                elapsed = clock() - start
                case["runs_ns"].append(elapsed)
            else:
                result = fn(*args, **kwargs)
            if _digest(result) != case["output_sha256"]:
                raise ValueError(f"{case['id']} output changed during replay")
            del result

    def _check_inputs(self):
        # Every binding in this workload promises read-only inputs. Even an
        # unchanged result can mask in-place changes to a later case's data.
        for _, args, kwargs, case in self._calls:
            if _digest((args, kwargs)) != case["input_sha256"]:
                raise ValueError(f"{case['id']} modified input fixture")


def _summary(cases):
    totals = [
        sum(row) for row in zip(*(case["runs_ns"] for case in cases), strict=True)
    ]
    return {
        "calls_per_round": len(cases),
        "median_round_ns": median(totals),
        "round_ns": totals,
    }


def benchmark(
    core,
    *,
    rounds=15,
    warmup=2,
    seed=1000,
    workload=run_round,
    clock=time.perf_counter_ns,
):
    if rounds < 1 or warmup < 1 or seed < 0:
        raise ValueError("rounds and warmup must be positive and seed nonnegative")
    fixtures = _Fixtures(core)
    workload(fixtures, np.random.default_rng(seed))
    fixtures._check_coverage()

    enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(warmup):
            fixtures._replay(False, clock)
        for _ in range(rounds):
            fixtures._replay(True, clock)
    finally:
        if enabled:
            gc.enable()
    fixtures._check_inputs()

    entries = {}
    for name, cases in sorted(fixtures._entries.items()):
        for case in cases:
            case["median_ns"] = median(case["runs_ns"])
        entries[name] = {
            **_summary(cases),
            "median_call_ns": median(case["median_ns"] for case in cases),
            "cases": cases,
        }
    return {
        "seed": seed,
        "rounds": rounds,
        "warmup": warmup,
        "entries": entries,
        "workload": _summary(
            [case for cases in fixtures._entries.values() for case in cases]
        ),
    }


def check_parity(report, baseline):
    """Compare fixtures and outputs, permitting different repetition counts."""
    if report["seed"] != baseline["seed"]:
        raise ValueError("benchmark seeds differ")
    if report["entries"].keys() != baseline["entries"].keys():
        raise ValueError("native entry sets differ")
    for name, entry in report["entries"].items():
        reference = baseline["entries"][name]["cases"]
        if len(reference) != len(entry["cases"]):
            raise ValueError(f"{name} case counts differ")
        for case, previous in zip(entry["cases"], reference):
            for key in ("id", "args", "kwargs", "input_sha256", "output_sha256"):
                if case[key] != previous[key]:
                    raise ValueError(f"{case['id']} differs from baseline in {key}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument(
        "--json", type=Path, help="write full per-case timings and digests"
    )
    parser.add_argument(
        "--check", type=Path, help="require exact parity with a previous JSON report"
    )
    args = parser.parse_args()

    import standard_quant_tools

    status = standard_quant_tools.native_build_status()
    if not status.used:
        parser.error(f"native extension unavailable ({status.verdict})")
    from standard_quant_tools import _sqt_core as core

    try:
        report = benchmark(core, rounds=args.rounds, warmup=args.warmup, seed=args.seed)
        if args.check:
            check_parity(report, json.loads(args.check.read_text(encoding="utf-8")))
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    report.update(
        facts=dict(core.__build_info__),
        python=platform.python_version(),
        numpy=np.__version__,
        platform=platform.platform(),
        isa=core.isa_path(),
        timer_resolution_ns=time.get_clock_info("perf_counter").resolution * 1e9,
        environment={
            k: os.getenv(k)
            for k in (
                "SQT_NUM_THREADS",
                "SQT_OMP_MIN_WORK",
                "OMP_NUM_THREADS",
                "OMP_WAIT_POLICY",
                "OMP_DYNAMIC",
                "OMP_THREAD_LIMIT",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    )
    print(
        f"# {len(report['entries'])} native entries, {args.warmup} warm-up and "
        f"{args.rounds} measured rounds, seed {args.seed}, ISA {report['isa']}"
    )
    print(
        f"{'entry':<36} {'calls/round':>11} {'median case (us)':>17} {'median sum (ms)':>16}"
    )
    for name, entry in report["entries"].items():
        print(
            f"{name:<36} {entry['calls_per_round']:>11} "
            f"{entry['median_call_ns']/1e3:17.3f} {entry['median_round_ns']/1e6:16.6f}"
        )
    total = report["workload"]
    print(
        f"{'all entries':<36} {total['calls_per_round']:>11} "
        f"{'':17} {total['median_round_ns']/1e6:16.6f}"
    )
    if args.check:
        print("# Exact input and output parity confirmed")
    if args.json:
        args.json.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
