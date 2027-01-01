"""
The reference layer could move a price across runtimes but not state one.

References exist so bulk values cross runtimes WITHOUT passing through the
conversation, and every tool honoured that literally: `describe_reference`
returns shape, `convert_reference` returns another reference, and
`FetchResult` is ref/kind/rows/columns/start/end. So an agent could fetch
NVDA's daily OHLCV, confirm every anchor date was present, hand the frame to
an analysis tool -- and never be able to say what the close was.

A deep-research worker hit exactly that wall and submitted a typed null:
"the data exists but cannot be materialized into a returns table in this
interface ... This is an API boundary, not a data gap." Its whole task was
lost. The findings that did survive had back-solved prices from scalars,
which an adversarial verifier correctly graded overstated.

`read_reference` is the missing half of `describe_reference`: what is IN it,
bounded so the reason references exist still holds.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from standard_quant_tools.agent.models import ReadReferenceInput
from standard_quant_tools.agent.runtimes import handoff, resolve
from standard_quant_tools.agent.runtimes.meta.tools import (
    _READ_REFERENCE_MAX_ROWS,
    read_reference,
)


@pytest.fixture(autouse=True)
def runs_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("SQT_AUDIT_DIR", str(tmp_path / "audit"))
    return tmp_path


@pytest.fixture
def closes():
    """Ten sessions of closes, the shape the lost task was working in."""
    index = pd.date_range("2026-06-01", periods=10, freq="D")
    frame = pd.DataFrame(
        {
            "close": [205.16 + i for i in range(10)],
            "volume": [1000 + i for i in range(10)],
        },
        index=index,
    )
    return handoff.publish(
        frame, "returns_panel", "run_read", "closes", producer="test"
    )


def test_an_anchor_date_yields_its_actual_close(closes):
    """The question the whole failure was about: the close on a given day."""
    result = read_reference(ReadReferenceInput(ref=closes, dates=["2026-06-04"]))

    assert result.returned == 1
    assert result.rows[0]["close"] == pytest.approx(208.16)


def test_a_date_index_is_addressable_by_its_date(closes):
    """The index renders as '2026-06-04 00:00:00'; nobody asks that way."""
    result = read_reference(ReadReferenceInput(ref=closes, dates=["2026-06-04"]))
    assert result.rows[0]["index"].startswith("2026-06-04")


def test_an_absent_date_is_reported_not_raised(closes):
    """A holiday in an anchor list must not cost the caller the other rows."""
    result = read_reference(
        ReadReferenceInput(ref=closes, dates=["2026-06-04", "2026-01-01"])
    )

    assert result.missing == ["2026-01-01"]
    assert result.returned == 1


def test_naming_nothing_returns_both_ends(closes):
    result = read_reference(ReadReferenceInput(ref=closes))

    assert result.total_rows == 10
    assert result.rows[0]["index"].startswith("2026-06-01")
    assert result.rows[-1]["index"].startswith("2026-06-10")


def test_an_unknown_column_is_reported_not_raised(closes):
    result = read_reference(
        ReadReferenceInput(ref=closes, head=2, columns=["close", "nope"])
    )

    assert result.columns == ["close"]
    assert result.missing_columns == ["nope"]
    assert "volume" not in result.rows[0]


def test_the_window_is_bounded_and_says_when_it_capped():
    """The cap is the design: a reader that returns a frame undoes references."""
    index = pd.date_range("2020-01-01", periods=_READ_REFERENCE_MAX_ROWS + 40, freq="D")
    frame = pd.DataFrame({"close": range(len(index))}, index=index)
    ref = handoff.publish(frame, "returns_panel", "run_big", "big", producer="test")

    result = read_reference(ReadReferenceInput(ref=ref, head=len(index)))

    assert result.returned == _READ_REFERENCE_MAX_ROWS
    assert result.truncated is True
    assert result.total_rows == len(index)


@pytest.mark.parametrize("kind", ["analytic_series", "equity_curve"])
@pytest.mark.parametrize("name", [None, "level", "index"])
def test_curve_values_reach_the_meta_runtime(kind, name):
    dates = pd.date_range("2026-01-01", periods=3, name="session")
    curve = pd.Series([1.0, float("nan"), 1.02], index=dates, name=name)
    ref = handoff.publish(curve, kind, "run_curve", "curve", producer="test")
    column = "index_value" if name == "index" else name or "value"
    result = resolve("meta").dispatch(
        "read_reference",
        {
            "ref": ref,
            "dates": ["2026-01-02", "2026-01-03"],
            "columns": [name or "value"],
        },
    )
    assert result["columns"] == [column]
    assert result["kind"] == kind
    assert result["rows"] == [
        {"index": str(dates[1]), column: None},
        {"index": str(dates[2]), column: 1.02},
    ]
    assert isinstance(handoff.resolve(ref, expect=kind), pd.Series)


def test_a_column_named_index_cannot_overwrite_the_row_label():
    frame = pd.DataFrame(
        {"index": [7], "index_value": [9]}, index=pd.Index(["day"], name="session")
    )
    ref = handoff.publish(frame, "analytic_frame", "run_collision", "frame")
    result = read_reference(ReadReferenceInput(ref=ref))
    assert result.columns == ["index_value_2", "index_value"]
    assert result.rows == [{"index": "day", "index_value_2": 7, "index_value": 9}]
    selected = read_reference(
        ReadReferenceInput(ref=ref, columns=["index_value_2", "index", "absent"])
    )
    assert selected.rows == [{"index": "day", "index_value_2": 7}]
    assert selected.missing_columns == ["absent"]


def test_large_identifiers_do_not_round_to_match_the_price_dtype():
    frame = pd.DataFrame({"order_id": [2**60 + 1], "price": [17.25]})
    ref = handoff.publish(frame, "trade_log", "run_trades", "mixed")
    result = read_reference(ReadReferenceInput(ref=ref))
    assert result.rows[0]["order_id"] == 2**60 + 1
    assert type(result.rows[0]["order_id"]) is int


def test_time_and_nullable_values_are_strict_json_scalars():
    frame = pd.DataFrame(
        {
            "when": [pd.Timestamp("2026-01-01"), pd.NaT],
            "count": pd.array([4, pd.NA], dtype="Int64"),
            "ratio": [1.5, float("inf")],
        }
    )
    ref = handoff.publish(frame, "analytic_frame", "run_scalars", "mixed")
    result = read_reference(ReadReferenceInput(ref=ref))
    json.dumps(result.model_dump(), allow_nan=False)
    assert result.rows[0]["when"].startswith("2026-01-01")
    assert result.rows[1] == {"index": "1", "when": None, "count": None, "ratio": None}


def test_overlap_between_head_and_tail_is_read_once(closes):
    result = read_reference(ReadReferenceInput(ref=closes, head=7, tail=6))
    assert len({row["index"] for row in result.rows}) == result.returned == 10
    assert not result.truncated


def test_an_external_handle_is_never_materialized_by_a_preview(tmp_path):
    tape = tmp_path / "trades.parquet"
    pd.DataFrame(
        {"timestamp": [pd.Timestamp("2026-01-01")], "price": [10.0], "size": [4]}
    ).to_parquet(tape, index=False)
    ref, _ = handoff.publish_external(str(tape), "tick_tape", "run_external", "trades")
    with pytest.raises(ValueError, match="tick_tape.*not tabular"):
        read_reference(ReadReferenceInput(ref=ref))


def test_a_mapping_is_refused_by_name():
    ref = handoff.publish(
        {"A": {"2026-01-01": 1.0}}, "signal_panel", "run_signal", "panel"
    )
    with pytest.raises(ValueError, match="signal_panel.*not tabular"):
        read_reference(ReadReferenceInput(ref=ref))


def test_an_unknown_argument_is_rejected_not_ignored():
    with pytest.raises(Exception):
        ReadReferenceInput(ref="sqt://returns_panel/r/n", rows=5)
