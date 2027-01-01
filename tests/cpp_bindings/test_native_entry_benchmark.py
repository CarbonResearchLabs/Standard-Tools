"""Coverage, timing boundaries and parity of the raw binding benchmark."""

import gc
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tests.bench import bench_native_entries as bench


def test_measures_calls_only_and_keeps_sizes_and_rounds_separate():
    calls = []
    times = iter([5, 7, 13, 24, 32, 43, 106, 109, 112, 121, 130, 155])

    def scale(values, *, factor):
        calls.append(values.shape)
        return values * factor

    def workload(core, rng):
        data = rng.normal(size=(3, 2))
        scaled = core.scale(data, factor=2)
        core.scale(np.asfortranarray(scaled), factor=3)
        core.reduce(scaled)

    report = bench.benchmark(
        SimpleNamespace(scale=scale, reduce=np.sum),
        rounds=2,
        warmup=2,
        workload=workload,
        clock=times.__next__,
    )
    # The fixture pass and two warm-ups supplied real results to the workload
    # without touching the clock. Each timed round reads it twice per case.
    assert len(calls) == 2 * (1 + 2 + 2)
    assert next(times, None) is None
    scale_entry = report["entries"]["scale"]
    a, b = scale_entry["cases"]
    assert a["args"][0]["strides"] == [16, 8]
    assert b["args"][0]["strides"] == [8, 24]
    assert b["kwargs"] == {"factor": 3}
    assert a["runs_ns"] == [2, 3] and b["runs_ns"] == [11, 9]
    assert scale_entry["median_call_ns"] == 6.25
    assert scale_entry["round_ns"] == [13, 12]
    assert scale_entry["median_round_ns"] == 12.5
    assert report["workload"] == {
        "calls_per_round": 3,
        "round_ns": [24, 37],
        "median_round_ns": 30.5,
    }
    bench.check_parity(report, json.loads(json.dumps(report, allow_nan=False)))


def _single(core, rng):
    core.one(rng.normal(size=4))


def test_refuses_incomplete_coverage():
    core = SimpleNamespace(one=np.sum, missed=np.max, _private=np.min)
    with pytest.raises(ValueError, match="missed"):
        bench.benchmark(core, workload=_single)


def test_detects_unstable_measured_outputs_and_restores_gc():
    previous = gc.isenabled()
    values = iter([1.0, 1.0, 2.0])
    core = SimpleNamespace(one=lambda a: (next(values), None))
    with pytest.raises(ValueError, match="output changed"):
        bench.benchmark(core, workload=_single, warmup=1)
    assert gc.isenabled() == previous


def test_rejects_mutation_even_when_the_output_is_constant():
    def mutate(values):
        values[0] += 1
        return 1.0

    with pytest.raises(ValueError, match="modified input"):
        bench.benchmark(
            SimpleNamespace(one=mutate), workload=_single, warmup=1, rounds=1
        )


@pytest.mark.parametrize(
    ("name", "result"),
    [
        ("one", None),
        ("one", np.empty(0)),
        ("run_portfolio_simulation", {"status": 2, "bar": 1}),
        ("garch11_fit", {"success": False, "message": "failed"}),
    ],
)
def test_rejects_deterministic_failure_results(name, result):
    with pytest.raises(ValueError, match=name):
        bench._check_reference(name, result)


def test_parity_checks_exact_nested_values_shapes_and_fixture_identity():
    def run(value, seed=5):
        core = SimpleNamespace(one=lambda a: {"outputs": (value, None, np.nan)})
        return bench.benchmark(core, rounds=1, warmup=1, seed=seed, workload=_single)

    report = run(np.array([0.0]))
    with pytest.raises(ValueError, match="seeds"):
        bench.check_parity(report, run(np.array([0.0]), seed=4))
    for different in [np.array([-0.0]), np.array([0], np.int64), np.array([[0.0]])]:
        with pytest.raises(ValueError, match="output_sha256"):
            bench.check_parity(report, run(different))
    baseline = run(np.array([0.0]))
    baseline["entries"]["one"]["cases"][0]["input_sha256"] = "changed"
    with pytest.raises(ValueError, match="input_sha256"):
        bench.check_parity(report, baseline)


@pytest.mark.slow
def test_native_replay_checks_all_public_bindings():
    core = pytest.importorskip("standard_quant_tools._sqt_core")
    report = bench.benchmark(core, rounds=2, warmup=1)
    assert set(report["entries"]) == {
        key
        for key in dir(core)
        if not key.startswith("_") and callable(getattr(core, key))
    }
    assert len(report["entries"]["rsi"]["cases"]) > 1
    for entry in report["entries"].values():
        for case in entry["cases"]:
            assert len(case["runs_ns"]) == 2
            assert all(ns >= 0 for ns in case["runs_ns"])
