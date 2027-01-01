"""Guard timing boundaries, request isolation and offline outcomes."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from standard_quant_tools.error import ValidationError
from tests.bench import bench_tools as bench
from tests.surface import hermetic


def _case(fn, *, expected=None):
    runtime = SimpleNamespace(name="research", dispatch=fn)
    model = SimpleNamespace(model_fields={"run_id": None, "out_path": None})
    args = {"run_id": "fixed", "out_path": "out/report.zip", "nested": [1.0]}
    return bench.Case(runtime, "probe", model, args, expected)


def test_measure_times_dispatch_only_and_uses_fresh_arguments(monkeypatch):
    calls = []
    events = []

    def dispatch(name, args):
        events.append("dispatch")
        calls.append(args)
        args["nested"].append(2)
        return {"n": len(args["nested"])}

    def clock():
        events.append("clock")
        return 2_000_000 * len(events)

    def validate(*args, **kwargs):
        events.append("validate")
        assert kwargs["allow_nan"] is False

    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter_ns=clock))
    monkeypatch.setattr(bench, "json", SimpleNamespace(dumps=validate))
    case = _case(dispatch)
    assert [bench.measure(case, i) for i in range(2)] == [4.0, 4.0]
    assert events == ["clock", "dispatch", "clock", "validate"] * 2
    assert case.baseline["nested"] == [1.0]
    assert calls[0]["nested"] == calls[1]["nested"] == [1.0, 2]
    assert calls[0]["run_id"] != calls[1]["run_id"]
    assert calls[0]["out_path"] != calls[1]["out_path"]


def test_distinguishes_documented_refusal_from_bad_baseline_or_bad_result():
    def refuse(*args):
        raise ValidationError("fixture has no configured market depth feed")

    case = _case(refuse, expected="missing feed")
    case.samples.append(bench.measure(case, 0))
    assert case.row()["status"] == "expected_refusal"
    assert case.row()["refusal_type"] == "ValidationError"
    with pytest.raises(ValidationError):
        bench.measure(_case(refuse), 0)
    with pytest.raises(RuntimeError, match="expected refusal"):
        bench.measure(_case(lambda *args: {}, expected="missing feed"), 0)
    with pytest.raises(ValueError):
        bench.measure(_case(lambda *args: {"bad": float("nan")}), 0)


def test_incomplete_samples_never_become_a_published_median():
    case = _case(lambda *args: {})
    case.samples = [3.0, 5.0, 1.0, 2.0, 100.0]
    row = case.row()
    assert (row["median_ms"], row["mad_ms"]) == (3.0, 2.0)
    assert (row["min_ms"], row["max_ms"]) == (1.0, 100.0)
    assert row["status"] == "ok"
    case.error = "failed after warmup"
    row = case.row()
    assert row["status"] == "error"
    assert row["samples_ms"] == []
    assert row["median_ms"] is row["mad_ms"] is None
    json.dumps(row, allow_nan=False)


def test_offline_context_restores_settings_and_supports_asyncio_pipes(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(hermetic, "install", lambda patch: None)
    monkeypatch.setattr(hermetic, "uninstall", lambda: None)
    monkeypatch.setenv("SQT_MODEL_MIRROR_URL", "should-never-be-read")
    monkeypatch.setenv("SQT_POLYGON_API_KEY", "must-disappear")
    previous_cwd = Path.cwd()
    previous_audit = os.environ.get("SQT_AUDIT_DIR")
    original_connect = socket.socket.connect
    with bench.offline(tmp_path) as files:
        assert Path.cwd() == tmp_path
        assert files.is_relative_to(tmp_path)
        assert os.environ["SQT_EXTERNAL_DIRS"] == str(files)
        assert "SQT_POLYGON_API_KEY" not in os.environ
        assert "SQT_MODEL_MIRROR_URL" not in os.environ
        left, right = socket.socketpair()
        with left, right:
            left.sendall(b"hello")
            assert right.recv(5) == b"hello"
        with socket.socket() as client:
            with pytest.raises(RuntimeError, match="unexpected network"):
                client.connect(("127.0.0.1", 0))
    assert socket.socket.connect is original_connect
    assert Path.cwd() == previous_cwd
    assert os.environ["SQT_POLYGON_API_KEY"] == "must-disappear"
    assert os.environ.get("SQT_AUDIT_DIR") == previous_audit


def test_each_pass_restores_promotions_and_the_initial_audit(tmp_path):
    for name in ("runs", "audit"):
        store = tmp_path / name
        store.mkdir()
        (store / "record").write_bytes(b"original")
    for _ in range(2):
        with bench.fresh_stores(tmp_path) as trail:
            for key in ("SQT_RUNS_DIR", "SQT_AUDIT_DIR"):
                path = Path(os.environ[key]) / "record"
                assert path.read_bytes() == b"original"
                path.write_bytes(b"change")
        assert (trail / "record").read_bytes() == b"original"


def test_short_runs_require_explicit_smoke_mode():
    with pytest.raises(SystemExit):
        bench.parse_args(["--trials", "4"])
    with pytest.raises(SystemExit):
        bench.parse_args(["--warmups", "-1"])
    options = bench.parse_args(["--smoke"])
    assert (options.warmups, options.trials) == (0, 1)
    options = bench.parse_args([])
    assert (options.warmups, options.trials) == (1, 5)
