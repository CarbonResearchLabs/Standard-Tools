"""Timing and publication checks independent of the host CPU speed."""

import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.bench.bench_functions import Profile, bucket
from tests.bench.bench_report import python_table, quantile, tool_table


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="CPython 3.12+")
def test_profile_separates_clones_threads_and_resumed_frames(tmp_path):
    monitor = sys.monitoring
    if monitor.get_tool(monitor.PROFILER_ID) is not None:
        pytest.skip("profiler already in use")
    source = """
def inner(n):
    if n:
        return inner(n-1)
    return 5
def fail():
    raise ValueError
def stream():
    try:
        yield inner(1)
    except KeyError:
        yield 6
"""
    copies = []
    for label in ("first", "second"):
        file = tmp_path / (label + ".py")
        file.write_text(source, encoding="utf-8")
        space = {}
        exec(compile(source, str(file), "exec"), space)
        copies.append(space)
    with pytest.raises(RuntimeError, match="stop"):
        with Profile(tmp_path) as p:
            with ThreadPoolExecutor(max_workers=1) as pool:
                assert pool.submit(copies[0]["inner"], 2).result() == 5
            with pytest.raises(ValueError):
                copies[0]["fail"]()
            stream = copies[1]["stream"]()
            assert next(stream) == 5
            assert stream.throw(KeyError()) == 6
            assert list(stream) == []
            raise RuntimeError("stop")
    assert monitor.get_tool(monitor.PROFILER_ID) is None
    report = p.export()
    assert report["unmatched_exits"] == 0
    rows = {(r["file"], r["name"]): r for r in report["rows"]}
    assert rows["first.py", "inner"]["starts"] == 3
    assert rows["second.py", "inner"]["starts"] == 2
    assert rows["first.py", "fail"]["exceptions"] == 1
    assert rows["second.py", "fail"]["segments"] == 0
    row = rows["second.py", "stream"]
    assert (row["starts"], row["segments"], row["exceptions"]) == (1, 3, 0)
    assert 0 <= row["local_ns"] <= row["inclusive_ns"]


def test_histogram_bounds_and_nearest_rank():
    for ns in (0, 1, 99, 1023, 65535, 10**12 - 1):
        assert ns * 63 <= bucket(ns) * 64 <= ns * 64
    assert quantile({}, 50) is None
    assert quantile({1000: 10, 2000: 10}, 50) == 1.0
    assert quantile({1000: 18, 2000: 2}, 95) == 2.0


def test_merge_tracks_implementation_and_rejects_stale_or_failed_runs():
    definition = dict(file="module.py", name="work", line=10, digest="new", stub=False)
    row = dict(
        definition,
        line=9,
        segments=1,
        starts=1,
        exceptions=0,
        inclusive_ns=1000,
        local_ns=700,
        bins=[[1000, 1]],
    )
    report = dict(format=1, pytest_exit=0, unmatched_exits=0, rows=[row])
    stale = dict(report, rows=[dict(row, digest="old")])
    (merged,) = python_table([definition], [report, stale, report], [])
    assert merged["line"] == 10 and merged["segments"] == 2
    assert merged["local_ms"] == 0.0014
    for bad in [
        stale,
        dict(report, pytest_exit=1),
        dict(report, unmatched_exits=1),
        dict(report, rows=[dict(row, bins=[])]),
    ]:
        with pytest.raises(ValueError):
            list(python_table([definition], [bad], []))


def test_missing_trial_is_not_published_as_a_measurement():
    partial = dict(tool="incomplete", runtime="sample", status="ok", samples_ms=[0.01])
    with pytest.raises(ValueError, match="incomplete"):
        list(tool_table(dict(metadata={"trials": 2}, rows=[partial])))
    with pytest.raises(ValueError, match="smoke"):
        list(tool_table(dict(metadata={"trials": 1, "smoke": True}, rows=[partial])))
