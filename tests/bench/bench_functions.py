"""Collect per-definition timings from real Python callers on CPython 3.12+.

Usage: python -m tests.bench.bench_functions --out build/profile.json -- tests
Only project functions are timed. Pytest owns data isolation via conftest.
No argument values, absolute paths or tracebacks are saved. Reports are
workload profiles, not estimates of the speed of an uninstrumented call.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import threading
from pathlib import Path
from time import perf_counter_ns

SRC = Path(__file__).resolve().parents[2] / "src" / "standard_quant_tools"


def inventory(root=SRC):
    """Key decorated, nested and repeated definitions by their code location."""
    rows = {}
    for path in sorted(root.rglob("*.py")):
        file = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=file)

        def visit(node, scope):
            if isinstance(node, ast.ClassDef):
                scope += node.name + "."
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                first = min([node.lineno] + [d.lineno for d in node.decorator_list])
                key = (file, first, node.name)
                body = node.body
                if ast.get_docstring(node) is not None:
                    body = body[1:]
                stub = len(body) == 1 and (
                    isinstance(body[0], ast.Pass)
                    or isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and body[0].value.value is Ellipsis
                    or isinstance(body[0], ast.Raise)
                    and isinstance(body[0].exc, ast.Name)
                    and body[0].exc.id == "NotImplementedError"
                )
                rows[key] = {
                    "file": file,
                    "line": first,
                    "stub": stub,
                    "name": scope + node.name,
                    "digest": hashlib.sha256(ast.dump(node).encode()).hexdigest(),
                }
                scope += node.name + ".<locals>."
            for child in ast.iter_child_nodes(node):
                visit(child, scope)

        visit(tree, "")
    return rows


def bucket(ns):
    # Round down with <1/64 relative error. Fixed memory even for inner
    # loops that run millions of times. Keep the sums at full precision.
    shift = max(0, ns.bit_length() - 7)
    return (ns >> shift) << shift


class Timing:
    def __init__(self):
        self.starts = self.segments = self.exceptions = 0
        self.wall = self.own = 0
        self.hist = {}

    def record(self, elapsed, child, raised):
        self.segments += 1
        self.exceptions += raised
        self.wall += elapsed
        self.own += elapsed - child
        lower = bucket(elapsed)
        self.hist[lower] = self.hist.get(lower, 0) + 1

    def export(self):
        return {
            "starts": self.starts,
            "segments": self.segments,
            "exceptions": self.exceptions,
            "inclusive_ns": self.wall,
            "local_ns": self.own,
            "bins": sorted(self.hist.items()),
        }


class Profile:
    """Time active segments in this interpreter, including worker threads.

    Each yield closes a segment. Resume or throw starts the next one, so
    a suspended generator does not include its consumer's work. Local
    time removes only the monitored child segments, retaining library
    calls, I/O, lock waits and profiler overhead.
    """

    def __init__(self, root=SRC):
        self.root = root.resolve()
        self.definitions = inventory(self.root)
        self.paths = {}
        self.codes = {}
        self.times = {key: Timing() for key in self.definitions}
        self.thread = threading.local()
        self.lost = 0

    def _lookup(self, code):
        # Code equality ignores the filename. Retain the object to keep
        # its identity stable even when a module is unloaded and reloaded.
        identity = id(code)
        if identity not in self.codes:
            filename = code.co_filename
            if filename not in self.paths:
                file = None
                if not filename.startswith("<") and self.root.name in filename:
                    path = Path(filename).resolve()
                    if path.is_relative_to(self.root):
                        file = path.relative_to(self.root).as_posix()
                self.paths[filename] = file
            key = (self.paths[filename], code.co_firstlineno, code.co_name)
            self.codes[identity] = (code, self.times.get(key))
        return self.codes[identity][1]

    def _enter(self, code, offset, *args):
        timing = self._lookup(code)
        if timing is None:
            return sys.monitoring.DISABLE
        self._push(code, timing, True)

    def _push(self, code, timing, start):
        stack = getattr(self.thread, "stack", None)
        if stack is None:
            stack = self.thread.stack = []
        timing.starts += start
        stack.append([code, timing, perf_counter_ns(), 0])

    def _resume(self, code, offset):
        timing = self._lookup(code)
        if timing is None:
            return sys.monitoring.DISABLE
        self._push(code, timing, False)

    def _throw(self, code, offset, error):
        # PY_THROW and PY_UNWIND are global events and cannot be disabled
        # at a specific instruction. Other event types can be.
        timing = self._lookup(code)
        if timing is not None:
            self._push(code, timing, False)

    def _unwind(self, code, offset, error):
        if self.codes.get(id(code), (None, None))[1] is not None:
            self._finish(code, True)

    def _exit(self, code, offset, result):
        if self.codes.get(id(code), (None, None))[1] is None:
            return sys.monitoring.DISABLE
        self._finish(code, False)

    def _finish(self, code, raised):
        now = perf_counter_ns()
        stack = getattr(self.thread, "stack", None)
        if not stack or stack[-1][0] is not code:
            self.lost += 1
            if stack:
                stack.clear()
            return
        _, timing, start, child = stack.pop()
        elapsed = now - start
        if stack:
            stack[-1][3] += elapsed
        timing.record(elapsed, child, raised)

    def __enter__(self):
        if not hasattr(sys, "monitoring"):
            raise RuntimeError("The function profiler requires CPython 3.12+")
        m = sys.monitoring
        e = m.events
        self.events = {
            e.PY_START: self._enter,
            e.PY_RESUME: self._resume,
            e.PY_THROW: self._throw,
            e.PY_RETURN: self._exit,
            e.PY_YIELD: self._exit,
            e.PY_UNWIND: self._unwind,
        }
        m.use_tool_id(m.PROFILER_ID, "sqt-function-profile")
        try:
            for event, callback in self.events.items():
                m.register_callback(m.PROFILER_ID, event, callback)
            m.set_events(m.PROFILER_ID, sum(self.events))
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *args):
        m = sys.monitoring
        m.set_events(m.PROFILER_ID, 0)
        for event in self.events:
            m.register_callback(m.PROFILER_ID, event, None)
        m.free_tool_id(m.PROFILER_ID)

    def export(self):
        return {
            "format": 1,
            "python": sys.version.split()[0],
            "unmatched_exits": self.lost,
            "rows": [
                {**desc, **self.times[key].export()}
                for key, desc in self.definitions.items()
            ],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("tests", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    import pytest

    tests = args.tests
    if tests[:1] == ["--"]:
        tests = tests[1:]
    if not tests:
        tests = ["-m", "not integration and not benchmark and not slow", "tests"]
    with Profile() as profile:
        rc = pytest.main(tests)
    result = profile.export()
    result["pytest_exit"] = int(rc)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, separators=(",", ":")), encoding="utf8")
    print(
        sum(row["segments"] > 0 for row in result["rows"]),
        "timed definitions,",
        profile.lost,
        "unmatched exits",
    )
    return int(rc) or int(bool(profile.lost))


if __name__ == "__main__":
    raise SystemExit(main())
