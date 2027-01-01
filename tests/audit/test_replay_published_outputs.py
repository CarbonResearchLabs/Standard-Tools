"""Compare a recorded panel without republishing or trusting its summary."""

import pandas as pd
import pytest

from standard_quant_tools.agent.runtimes import handoff, resolve
from standard_quant_tools.audit.hashing import hash_payload
from standard_quant_tools.audit.replay import verify_replay
from standard_quant_tools.error import ValidationError


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path))
    monkeypatch.setenv("SQT_AUDIT_ENABLED", "0")
    return tmp_path


def _record(runtime, tool, **args):
    output = resolve(runtime).dispatch(tool, args)
    return dict(
        request_id="original",
        tool_name=tool,
        input=args,
        status="ok",
        output_hash=hash_payload(output),
    )


@pytest.fixture
def spread(runs):
    quotes = pd.DataFrame(
        dict(bid_price=[100.0, 101.0], ask_price=[101.0, 103.0]),
        index=pd.date_range("2026-12-31 19:00", periods=2, freq="s", tz="UTC"),
    )
    source = handoff.publish(quotes, "quote_panel", "tape", "quotes")
    return _record(
        "microstructure",
        "get_quoted_spread_series",
        quote_panel_ref=source,
        run_id="tape",
        name="spreads",
    )


def _snapshot(root):
    return {
        p: (p.stat().st_mtime_ns, p.read_bytes())
        for p in root.rglob("*")
        if p.is_file()
    }


def test_replay_compares_existing_frame_without_writing(runs, spread):
    original = _snapshot(runs)
    result = verify_replay(spread)
    assert result.output_match
    assert "sqt://quote_panel/tape/spreads" in " ".join(result.notes)
    assert _snapshot(runs) == original
    with pytest.raises(ValidationError, match="already published"):
        resolve("microstructure").dispatch(spread["tool_name"], spread["input"])


@pytest.mark.parametrize("change", ["value", "attrs", "producer"])
def test_summary_alone_cannot_certify_a_changed_panel(runs, spread, change):
    ref = "sqt://quote_panel/tape/spreads"
    frame = handoff.resolve(ref)
    producer = spread["tool_name"]
    if change == "value":
        frame.iloc[0, 0] += 0.01
    elif change == "attrs":
        frame.attrs["adjusted"] = True
    else:
        producer = "different"
    handoff.publish(frame, "quote_panel", "tape", "spreads", producer, overwrite=True)
    before = _snapshot(runs)
    with pytest.raises(ValidationError, match="Replay .* differs"):
        verify_replay(spread)
    assert _snapshot(runs) == before
    # A duplicate that originally failed should still reproduce that failure.
    failed = dict(spread, status="error", error_type="ValidationError")
    assert verify_replay(failed).output_match


def test_replay_of_external_registration_checks_fingerprint(runs):
    p = runs / "trades.csv"
    p.write_text("timestamp,price,size\n2026-12-31T19:00:00Z,30,1\n")
    rec = _record(
        "data",
        "register_external_dataset",
        path=str(p),
        kind="tick_tape",
        run_id="tape",
        name="trades",
    )
    before = _snapshot(runs)
    assert verify_replay(rec).output_match
    assert _snapshot(runs) == before
    p.write_text("timestamp,price,size\n2026-12-31T19:00:00Z,30,100\n")
    with pytest.raises(ValidationError, match="Replay metadata differs"):
        verify_replay(rec)
