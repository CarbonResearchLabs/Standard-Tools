"""Measure every registered tool through its own runtime's public dispatch.

    python tests/bench/bench_tools.py --json tools.json
    python tests/bench/bench_tools.py --runtime equity --trials 7
    python tests/bench/bench_tools.py --tool describe_tool --smoke

Run as a standalone process. The surface fixtures supply a deterministic
market, models and published references. Each pass starts with a fresh
copy of the stores. Timing includes real input validation, computation,
audit writes and result conversion. Fixture setup and benchmark checks are
outside the clock. A documented offline refusal has its own status and
is never counted as a successful computation.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import shutil
import socket
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    # Prefer the checkout and make the offline fixtures importable from
    # a direct script invocation without depending on pytest's path setup.
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo), str(_repo / "src")]


@dataclass
class Case:
    runtime: Any
    tool: str
    model: type
    baseline: dict
    expected: str | None
    samples: list[float] = field(default_factory=list)
    error: str | None = None
    refusal_type: str | None = None

    def row(self) -> dict:
        status = "expected_refusal" if self.expected else "ok"
        # Partial timings are not valid estimates if any trial failed.
        values = self.samples if not self.error else []
        median = statistics.median(values) if values else None
        return {
            "runtime": self.runtime.name,
            "tool": self.tool,
            "status": "error" if self.error else status,
            "reason": self.error or self.expected,
            "refusal_type": self.refusal_type,
            "samples_ms": values,
            "median_ms": median,
            "mad_ms": (
                statistics.median(abs(t - median) for t in values) if values else None
            ),
            "min_ms": min(values, default=None),
            "max_ms": max(values, default=None),
        }


@contextmanager
def offline(root: Path):
    """Isolate provider credentials, stores, output paths and the session cache."""
    import pytest

    external = root / "external"
    external.mkdir()
    with pytest.MonkeyPatch.context() as patch:
        for key in list(os.environ):
            if key.startswith("SQT_") and key not in (
                "SQT_NUM_THREADS",
                "SQT_OMP_MIN_WORK",
                "SQT_DISABLE_NATIVE",
                "SQT_BLAS_THREADS",
            ):
                patch.delenv(key)
        patch.delenv("DATABENTO_API_KEY", raising=False)
        patch.setenv("SQT_EXTERNAL_DIRS", str(external))
        patch.setenv("SQT_RUNS_DIR", str(root / "runs"))
        patch.setenv("SQT_AUDIT_DIR", str(root / "audit"))
        patch.setenv("SQT_CACHE_DIR", str(root / "cache"))
        patch.setenv("SQT_AUDIT_ENABLED", "1")
        patch.setenv("SQT_AUDIT_FAIL_CLOSED", "1")
        patch.chdir(root)

        def blocked(*args, **kwargs):
            raise RuntimeError("unexpected network operation in offline benchmark")

        # Windows asyncio implements its private wakeup pipe with a
        # loopback socketpair. Allow that constructor only, on its thread.
        local = threading.local()
        real_connect, real_pair = socket.socket.connect, socket.socketpair

        def socketpair(*args, **kwargs):
            local.pairing = True
            try:
                return real_pair(*args, **kwargs)
            finally:
                local.pairing = False

        def connect(sock, address):
            if getattr(local, "pairing", False) and address[0] in ("127.0.0.1", "::1"):
                return real_connect(sock, address)
            blocked()

        patch.setattr(socket, "getaddrinfo", blocked)
        patch.setattr(socket, "socketpair", socketpair)
        patch.setattr(socket.socket, "connect", connect)
        patch.setattr(socket.socket, "connect_ex", blocked)

        import numpy as np

        from standard_quant_tools import config
        from tests.surface import hermetic, synth

        patch.setattr(config, "_loaded", True)
        patch.setattr(synth, "_SCRATCH", external)
        patch.setattr(synth, "_RNG", np.random.default_rng(20260826))
        hermetic.install(patch)
        try:
            yield external
        finally:
            hermetic.uninstall()


@contextmanager
def fresh_stores(root: Path):
    """Reset promotions, publications and the audit trail before each pass."""
    import pytest

    # Models and result arguments can contain absolute file URIs. Keep
    # the working location fixed and rotate only our private snapshots.
    with tempfile.TemporaryDirectory(dir=root) as directory:
        snapshot = Path(directory)
        with pytest.MonkeyPatch.context() as patch, ExitStack() as restore:
            for name in ("runs", "audit"):
                active = root / name
                if active.resolve() != active or not active.is_dir():
                    raise ValueError("expected a private benchmark store")
                pristine = snapshot / name
                active.rename(pristine)
                restore.callback(pristine.rename, active)
                shutil.copytree(pristine, active)
                restore.callback(active.rename, snapshot / f"used-{name}")
                patch.setenv(f"SQT_{name.upper()}_DIR", str(active))
            yield root / "audit"


def prepare(options, external: Path) -> list[Case]:
    from standard_quant_tools.agent.runtimes import all_runtimes
    from tests.surface import hermetic, synth

    runtimes = all_runtimes()
    definitions = [
        (name, tool)
        for name, runtime in runtimes.items()
        for tool in runtime.dispatch_table
    ]
    # Generate the *entire* surface before filtering. This keeps the seeded
    # stream identical for a tool run alone and as part of a larger group.
    inputs, skipped = synth.synthesize_surface()
    if skipped or Counter(definitions) != Counter((r, t) for r, t, _ in inputs):
        raise RuntimeError(
            f"uncovered dispatch entries or missing baselines: {skipped}"
        )
    names = {tool for _, tool in definitions}
    if len(names) != len(definitions):
        raise RuntimeError("duplicate tool names across runtimes")
    stale = set(hermetic.EXPECTED_BASELINE_REFUSAL) - names
    if stale:
        raise RuntimeError(f"obsolete expected refusals: {sorted(stale)}")
    missing = set(options.tool) - names
    unknown = set(options.runtime) - runtimes.keys()
    if missing or unknown:
        raise ValueError(f"unknown tools {sorted(missing)}, runtimes {sorted(unknown)}")
    selected = [
        (r, t, args)
        for r, t, args in inputs
        if (not options.runtime or r in options.runtime)
        and (not options.tool or t in options.tool)
    ]
    if not selected or set(options.tool) - {t for _, t, _ in selected}:
        raise ValueError("tool selection falls outside the selected runtimes")

    published = hermetic.publish_fixtures(str(external))
    if published["errors"]:
        raise RuntimeError(f"fixture publication failed: {published['errors']}")
    cases = []
    for runtime, name, args in selected:
        owner = runtimes[runtime]
        _, model = owner.dispatch_table[name]
        baseline = hermetic.published_baseline(name, model, args, published)
        if "seed" in model.model_fields and baseline.get("seed") is None:
            baseline["seed"] = 20260902
        model.model_validate(copy.deepcopy(baseline))
        cases.append(
            Case(
                owner,
                name,
                model,
                baseline,
                hermetic.EXPECTED_BASELINE_REFUSAL.get(name),
            )
        )
    return cases


def measure(case: Case, index: int) -> float:
    from standard_quant_tools.error import QuantError
    from tests.surface.hermetic import unique_outputs

    args = unique_outputs(
        case.model, copy.deepcopy(case.baseline), f"{case.tool}:{index}"
    )
    dispatch = case.runtime.dispatch
    start = time.perf_counter_ns()
    try:
        result = dispatch(case.tool, args)
    except QuantError as exc:
        elapsed = time.perf_counter_ns() - start
        if not case.expected or not str(exc).strip():
            raise
        kind = type(exc).__name__
        if case.refusal_type is not None and kind != case.refusal_type:
            raise RuntimeError(f"refusal changed from {case.refusal_type} to {kind}")
        case.refusal_type = kind
    else:
        elapsed = time.perf_counter_ns() - start
        if case.expected:
            raise RuntimeError("expected refusal returned a result")
        if not isinstance(result, dict):
            raise TypeError("expected a dictionary from dispatch")
        json.dumps(result, allow_nan=False)
    return elapsed / 1e6


def benchmark(options) -> dict:
    with tempfile.TemporaryDirectory(prefix="sqt-tools-") as directory:
        root = Path(directory).resolve()
        with offline(root) as external:
            from standard_quant_tools import native_build_status
            from standard_quant_tools.audit.verify import verify_audit_trail_integrity

            cases = prepare(options, external)
            status = native_build_status()
            metadata = {
                "python": platform.python_version(),
                "native": status.used,
                "native_verdict": status.verdict,
                "trials": options.trials,
                "warmups": options.warmups,
                "smoke": options.smoke,
                "market": "surface fixtures",
                "unit": "ms",
            }
            for index in range(options.warmups + options.trials):
                with fresh_stores(root) as audit:
                    for pos, case in enumerate(cases, 1):
                        if case.error:
                            continue
                        try:
                            sample = measure(case, index)
                        except Exception as exc:
                            case.error = f"{type(exc).__name__}: {str(exc)[:360]}"
                            print(
                                f"{case.tool}: {case.error}",
                                file=sys.stderr,
                                flush=True,
                            )
                        else:
                            if index >= options.warmups:
                                case.samples.append(sample)
                        if pos % 25 == 0 or pos == len(cases):
                            print(
                                f"pass {index + 1}  {pos}/{len(cases)}",
                                file=sys.stderr,
                                flush=True,
                            )
                    problems = verify_audit_trail_integrity(audit)
                    if problems:
                        raise RuntimeError(f"invalid benchmark audit: {problems[:3]}")
            rows = [case.row() for case in cases]
            return {
                "metadata": metadata,
                "counts": dict(Counter(r["status"] for r in rows)),
                "rows": rows,
            }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", action="append", default=[])
    parser.add_argument("--runtime", action="append", default=[])
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="one validation pass only")
    parser.add_argument("--json", type=Path)
    options = parser.parse_args(argv)
    if options.trials < 5 or options.warmups < 0:
        parser.error("use at least five trials and a nonnegative warmup count")
    if options.smoke:
        options.trials, options.warmups = 1, 0
    return options


def main(argv=None) -> int:
    options = parse_args(argv)
    report = benchmark(options)
    if options.json:
        options.json.parent.mkdir(parents=True, exist_ok=True)
        options.json.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    for row in report["rows"]:
        timing = (
            f"{row['median_ms']:.3f} ms  MAD {row['mad_ms']:.3f} ms"
            if row["median_ms"] is not None
            else row["reason"]
        )
        print(f"{row['runtime']}/{row['tool']}  {row['status']}  {timing}")
    print(report["counts"])
    return int(bool(report["counts"].get("error")))


if __name__ == "__main__":
    raise SystemExit(main())
