"""The execution tool must create the same usable labels as the Python API."""

import json
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError as SchemaError

from standard_quant_tools import audit
from standard_quant_tools.agent.runtimes import all_runtimes
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.agent import modeling_dispatch
from standard_quant_tools.modeling.agent.execution_tools import (
    BuildExecutionPanelInput,
    BuildExecutionPanelResult,
    build_execution_panel,
)
from standard_quant_tools.modeling.agent.tools import _load_dataset_panel


def _time(seconds):
    return pd.Timestamp("2026-03-04T14:00:00Z") + pd.Timedelta(seconds=seconds)


@pytest.fixture
def tape(tmp_path, monkeypatch):
    directory = tmp_path / "submitted"
    directory.mkdir()
    monkeypatch.setenv("SQT_EXTERNAL_DIRS", str(directory))
    orders = pd.DataFrame(
        {
            "order_id": ["001", "1", "2", "3"],
            "entity": ["NA"] * 4,
            "submitted_at": [_time(i) for i in (0, 20, 40, 60)],
            "side": ["buy", "sell", "buy", "sell"],
            "quantity": [10] * 4,
            "observed_until": [_time(i) for i in (10, 30, 45, 70)],
            "cancelled_at": [pd.NaT, pd.NaT, pd.NaT, _time(63)],
            "future_profit": [10, 20, 30, 40],
        }
    )
    fills = pd.DataFrame(
        {
            "order_id": ["001", "1"],
            "filled_at": [_time(1), _time(21)],
            "quantity": [3, 10],
            "price": [100, 100],
        }
    )
    quotes = pd.DataFrame(
        [
            ("NA", _time(base + seconds), mid - 1, mid + 1)
            for base in (0, 20)
            for seconds, mid in [(-1, 100), (0, 200), (0.5, 102), (3.25, 104)]
        ],
        columns=["entity", "observed_at", "bid", "ask"],
    )
    orders.to_csv(directory / "orders.csv", index=False)
    fills.to_csv(directory / "fills.csv", index=False)
    quotes.to_parquet(directory / "quotes.parquet", index=False)
    return {
        "orders_path": str(directory / "orders.csv"),
        "fills_path": str(directory / "fills.csv"),
        "target_type": "fill_probability",
        "interval": "1s",
        "horizon": "10s",
    }


def test_runtime_dispatch_preserves_identifier_spelling_and_label_ends(tape, tmp_path):
    response = all_runtimes()["modeling"].dispatch("build_execution_panel", tape)
    result = BuildExecutionPanelResult.model_validate(response)
    assert result.target_id == "fill_probability:10"
    assert result.entities == ["NA"]
    assert result.orders == 4
    assert result.rows == 3
    assert result.excluded_by_reason == {"administrative_censor": 1}
    assert result.feature_ids == ["side", "order_quantity"]
    assert Path(result.source_path).is_relative_to(tmp_path / "runs")
    panel, meta, _ = _load_dataset_panel(result.dataset_id)
    assert meta["source"] == "build_execution_panel"
    assert result.data_hash == meta["data_hash"]
    assert panel["target"].tolist() == [1, 1, 0]
    assert panel["label_end_date"].tolist() == [_time(1), _time(21), _time(63)]
    assert {"future_profit", "order_id", "event"}.isdisjoint(panel)


def test_execution_replay_compares_the_panel_contents(tape, tmp_path):
    modeling_dispatch("build_execution_panel", tape)
    [day] = audit._iter_day_files(tmp_path / "audit")
    [entry] = day.read_text(encoding="utf-8").splitlines()
    record = json.loads(entry)
    assert record["tool_name"] == "build_execution_panel"
    assert audit.verify_replay(record).output_match is True

    # A different execution quantity changes the panel while preserving
    # dimensions, feature names, label counts and the dataset time range.
    path = Path(tape["orders_path"])
    orders = pd.read_csv(path, dtype=str, keep_default_na=False)
    orders.loc[0, "quantity"] = "11"
    orders.to_csv(path, index=False)
    assert audit.verify_replay(record).output_match is False


def test_complete_fill_survival_registration_and_censoring(tape):
    args = dict(tape, target_type="time_to_fill", fill_rule="complete", horizon_bars=10)
    first = modeling_dispatch("build_execution_panel", args)
    second = modeling_dispatch("build_execution_panel", args)
    assert first["dataset_id"] != second["dataset_id"]
    assert first["source_path"] != second["source_path"]
    assert first["excluded_by_reason"] == {}
    assert first["fill_rule"] == "complete"
    panel, meta, _ = _load_dataset_panel(first["dataset_id"])
    assert meta["targets"][0]["event_column"] == "event"
    assert "event" not in meta["feature_ids"]
    assert panel["target"].tolist() == [10, 1, 5, 3]
    assert panel["event"].tolist() == [0, 1, 0, 0]
    assert panel["label_end_date"].tolist() == [_time(i) for i in (10, 21, 45, 63)]


@pytest.mark.parametrize(
    "target, expected",
    [("future_markout", 0.04), ("adverse_selection", -2 / 102)],
)
def test_markout_tool_uses_post_fill_observation_time(tape, target, expected):
    args = dict(
        tape,
        target_type=target,
        quotes_path=str(Path(tape["orders_path"]).with_name("quotes.parquet")),
        markout_horizon="2s",
        max_quote_age="1s",
    )
    response = modeling_dispatch("build_execution_panel", args)
    assert response["excluded_by_reason"] == {"administrative_censor": 1, "unfilled": 1}
    panel, _, _ = _load_dataset_panel(response["dataset_id"])
    assert panel["book_mid"].tolist() == [100, 100]
    assert panel["target"].tolist() == pytest.approx([expected, -expected])
    assert panel["label_end_date"].tolist() == [_time(3.25), _time(23.25)]


def test_empty_fills_keep_the_header_and_unfilled_outcomes(tape):
    Path(tape["fills_path"]).write_text(
        "order_id,filled_at,quantity,price\n", encoding="utf-8"
    )
    result = build_execution_panel(BuildExecutionPanelInput(**tape))
    panel, _, _ = _load_dataset_panel(result.dataset_id)
    assert panel["target"].tolist() == [0, 0, 0]


@pytest.mark.parametrize(
    "change,message",
    [
        ({"horizon_bars": 9}, "horizon_bars"),
        ({"interval": "3s"}, "horizon_bars"),
        ({"interval": "event"}, "horizon_bars"),
        ({"interval": "0s"}, "interval"),
        ({"horizon": "10"}, "horizon"),
        ({"target_type": "future_markout"}, "quotes and markout_horizon"),
        ({"markout_horizon": "1s"}, "markout_horizon"),
        ({"max_quote_age": "1s"}, "quotes and max_quote_age"),
    ],
)
def test_invalid_timing_does_not_create_a_dataset(tape, tmp_path, change, message):
    with pytest.raises(ValidationError, match=message):
        modeling_dispatch("build_execution_panel", {**tape, **change})
    assert not list((tmp_path / "runs").glob("*/*.parquet"))
    assert not list((tmp_path / "runs").glob("*/dataset_meta.json"))


def test_explicit_nominal_horizon_for_irregular_events(tape):
    args = dict(tape, interval="event", horizon_bars=4)
    result = build_execution_panel(BuildExecutionPanelInput(**args))
    assert result.target_id == "fill_probability:4"
    assert result.interval == "event"
    assert result.horizon_bars == 4


@pytest.mark.parametrize(
    "change",
    [
        {"horizon_bars": True},
        {"horizon_bars": 0},
        {"horizon_bars": 1.5},
        {"target_type": "unsupported"},
        {"fill_rule": "last"},
        {"output_path": "../not-a-panel.parquet"},
    ],
)
def test_execution_input_rejects_invalid_schema(tape, change):
    with pytest.raises(SchemaError):
        modeling_dispatch("build_execution_panel", {**tape, **change})


@pytest.mark.parametrize("field", ["orders_path", "fills_path", "quotes_path"])
def test_every_tape_read_honors_external_data_roots(tape, tmp_path, field):
    outside = tmp_path / "outside.csv"
    outside.write_text("irrelevant\n1\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="SQT_EXTERNAL_DIRS"):
        modeling_dispatch("build_execution_panel", {**tape, field: str(outside)})


def test_failed_registration_leaves_no_panel_or_dataset(tape, tmp_path):
    # One eligible decision time cannot define a start/end training range.
    path = Path(tape["orders_path"])
    orders = pd.read_csv(path, dtype=str, keep_default_na=False).iloc[:1]
    orders.to_csv(path, index=False)
    fills_path = Path(tape["fills_path"])
    fills = pd.read_csv(fills_path, dtype=str).iloc[:1]
    fills.to_csv(fills_path, index=False)
    with pytest.raises(SchemaError, match="start .*before end"):
        modeling_dispatch("build_execution_panel", tape)
    assert path.is_file() and fills_path.is_file()
    assert not list((tmp_path / "runs").glob("*/*.parquet"))
    assert not list((tmp_path / "runs").glob("*/dataset_meta.json"))
