"""The option comparison can be called and trained on through modeling dispatch."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError as SchemaError

from standard_quant_tools.agent.runtimes import all_runtimes
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.agent import modeling_dispatch
from standard_quant_tools.modeling.agent.tools import _load_dataset_panel
from standard_quant_tools.modeling.agent.variance_tools import (
    ImpliedRealizedVariancePanelInput,
)
from standard_quant_tools.modeling.derivative_variance import (
    implied_realized_variance_panel as compare,
)

TOOL = "implied_realized_variance_panel"


@pytest.fixture
def tapes(tmp_path, monkeypatch):
    root = tmp_path / "inputs"
    root.mkdir()
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("SQT_EXTERNAL_DIRS", str(root))
    times = pd.date_range("2025-01-01T15:00:00Z", periods=6, freq="D")
    quotes = pd.DataFrame(
        {
            "entity": "001",
            "quote_time": times[:-2],
            "available_time": times[:-2],
            "expiry_time": times[2:],
            "implied_volatility": [0.23, 0.24, 0.22, 0.25],
            "bid_iv": 0.21,
            "ask_iv": 0.26,
        }
    )
    observations = pd.DataFrame(
        {
            "entity": "001",
            "observation_time": times,
            "available_time": times,
            "price": [100.0, 99.0, 98.0, 102.0, 101.0, 99.0],
        }
    )
    args = {
        "quotes_path": str(root / "quotes.csv"),
        "observations_path": str(root / "underlying.parquet"),
        "observation_grid": [t.isoformat() for t in times],
    }
    quotes.to_csv(args["quotes_path"], index=False)
    observations.to_parquet(args["observations_path"], index=False)
    return args, quotes, observations, times


@pytest.mark.parametrize("layout", ["shared", "per_entity", "csv", "parquet"])
def test_exactly_the_python_comparison_for_every_schedule_form(tapes, tmp_path, layout):
    args, quotes, observations, times = tapes
    if layout == "per_entity":
        args["observation_grid"] = {"001": args["observation_grid"]}
    elif layout in {"csv", "parquet"}:
        path = tmp_path / "inputs" / f"schedule.{layout}"
        if layout == "csv":
            observations[["entity", "observation_time"]].to_csv(path, index=False)
        else:
            observations[["observation_time"]].to_parquet(path, index=False)
        args["observation_grid"] = str(path)
    args.update(as_of=times[3].isoformat(), year_days=360)
    expected = compare(
        quotes, observations, observation_grid=times, year_days=360, as_of=times[3]
    )
    actual = all_runtimes()["modeling"].dispatch(TOOL, args)
    json.dumps(actual, allow_nan=False)
    assert actual["dataset_id"] is None
    assert actual["diagnostics"] == expected["diagnostics"]
    assert actual["diagnostics"]["status_counts"] == {"ok": 2, "pending": 2}
    path = Path(actual["source_path"])
    assert path.is_relative_to(tmp_path / "runs")
    pd.testing.assert_frame_equal(
        pd.read_parquet(path), expected["panel"], check_dtype=False
    )


def test_cutoff_before_first_quote_gives_coverage_and_no_file(tapes, tmp_path):
    args, *_ = tapes
    result = modeling_dispatch(TOOL, dict(args, as_of="2024-12-31T00:00:00Z"))
    assert result["diagnostics"]["available_quotes"] == 0
    assert result["diagnostics"]["mean_quote_variance_spread"] is None
    assert result["source_path"] is None
    assert result["dataset_id"] is None
    assert not list((tmp_path / "runs").rglob("*.parquet"))


def test_training_uses_unannualized_returns_and_publication_time(tapes, tmp_path):
    args, _, observations, times = tapes
    # The late interior mark delays the first label beyond option expiry.
    late = times[2] + pd.Timedelta(hours=1)
    observations.loc[1, "available_time"] = late
    observations.to_parquet(args["observations_path"], index=False)
    result = modeling_dispatch(TOOL, dict(args, horizon=2, interval="1d"))
    panel, meta, _ = _load_dataset_panel(result["dataset_id"])
    assert result["target_id"] == "future_realized_variance:2"
    assert meta["source"] == TOOL
    assert result["data_hash"] == meta["data_hash"]
    assert Path(meta["panel_path"]) == Path(result["source_path"])
    assert len(list((tmp_path / "runs").rglob("*.parquet"))) == 1
    assert (
        result["feature_ids"]
        == meta["feature_ids"]
        == [
            "entry_price",
            "year_fraction",
            "implied_variance",
            "bid_implied_variance",
            "ask_implied_variance",
        ]
    )
    assert panel["label_end_date"].iloc[0] == late
    assert panel["target"].iloc[0] == pytest.approx(
        np.square(np.diff(np.log([100.0, 99.0, 98.0]))).mean()
    )
    assert pd.isna(panel["target"].iloc[1])  # late spot at the second entry
    assert any("null" in warning for warning in result["warnings"])
    assert "variance_spread" not in panel.columns
    assert "observed_observations" not in panel.columns


def test_registered_dataset_trains_and_purges_in_the_existing_experiment(tapes):
    args, _, _, _ = tapes
    times = pd.date_range("2024-01-01T14:00:00Z", periods=240, freq="D")
    price = np.exp(np.sin(np.arange(len(times)) / 10.0)) * 80
    pd.DataFrame(
        {
            "entity": "XYZ",
            "quote_time": times[:-2],
            "available_time": times[:-2],
            "expiry_time": times[2:],
            "implied_volatility": 0.1 + price[:-2] / 1000,
        }
    ).to_csv(args["quotes_path"], index=False)
    pd.DataFrame(
        {
            "entity": "XYZ",
            "observation_time": times,
            "available_time": times,
            "price": price,
        }
    ).to_parquet(args["observations_path"], index=False)
    args["observation_grid"] = [t.isoformat() for t in times]
    built = modeling_dispatch(TOOL, dict(args, horizon=2, interval="1d"))
    assert built["feature_ids"] == ["entry_price", "year_fraction", "implied_variance"]
    result = modeling_dispatch(
        "run_model_experiment",
        {
            "dataset_id": built["dataset_id"],
            "spec": {
                "task": "regression",
                "estimator": {"type": "ridge"},
                "validation": {
                    "method": "walk_forward",
                    "scheme": "expanding",
                    "train_window": 120,
                    "test_window": 30,
                    "n_splits": 3,
                },
            },
        },
    )
    assert result["model_id"]
    assert result["n_folds"] >= 3
    assert result["validation_report"]["n_train_rows_purged_overlap"] > 0


@pytest.mark.parametrize(
    "change",
    [
        {"year_days": True},
        {"year_days": float("nan")},
        {"horizon": True, "interval": "1d"},
        {"horizon": 2},
        {"interval": "1d"},
        {"interval": " ", "horizon": 2},
        {"observation_grid": []},
        {"observation_grid": {"001": ["2025-01-01T15:00:00Z"]}},
        {"observation_grid": {"001": [1, 2]}},
        {"feature_columns": ["realized_variance"]},
    ],
)
def test_malformed_inputs_fail_before_reading_tapes(tapes, change):
    args, *_ = tapes
    with pytest.raises(SchemaError):
        ImpliedRealizedVariancePanelInput.model_validate({**args, **change})


@pytest.mark.parametrize(
    "field", ["quotes_path", "observations_path", "observation_grid"]
)
def test_every_file_is_checked_against_external_directories(tapes, tmp_path, field):
    args, *_ = tapes
    args[field] = str(tmp_path / "outside.csv")
    with pytest.raises(ValidationError, match="SQT_EXTERNAL_DIRS"):
        modeling_dispatch(TOOL, args)
    assert not list((tmp_path / "runs").rglob("*.parquet"))


def test_comparable_contracts_are_never_silently_combined_into_one_label(tapes):
    args, quotes, *_ = tapes
    pd.concat(
        [quotes.assign(contract_id="001"), quotes.assign(contract_id="1")]
    ).to_csv(args["quotes_path"], index=False)
    compared = modeling_dispatch(TOOL, args)
    assert compared["diagnostics"]["complete_quotes"] == 8
    assert compared["diagnostics"]["distinct_complete_windows"] == 4
    assert set(pd.read_parquet(compared["source_path"]).contract_id) == {"001", "1"}
    with pytest.raises(ValidationError, match="one contract"):
        modeling_dispatch(TOOL, dict(args, horizon=2, interval="1d"))


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"horizon": 3}, "grid intervals"),
        ({"as_of": "2025-01-01T15:00:00Z"}, "No complete"),
        ({"as_of": "2025-01-03"}, "timezone-aware"),
        ({"observation_grid": {"XYZ": ["2025-01-01", "2025-01-02"]}}, "001"),
    ],
)
def test_invalid_dataset_requests_leave_no_orphan_panel(
    tapes, tmp_path, overrides, reason
):
    args, *_ = tapes
    args.update(horizon=2, interval="1d")
    with pytest.raises(ValidationError, match=reason):
        modeling_dispatch(TOOL, {**args, **overrides})
    assert not list((tmp_path / "runs").rglob("*.parquet"))
