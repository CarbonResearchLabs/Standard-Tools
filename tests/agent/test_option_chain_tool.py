"""Option chain publication and asset identity at the file boundary."""

import json

import pandas as pd
import pytest
from pydantic import ValidationError as SchemaError

from standard_quant_tools.agent.runtimes import handoff, resolve
from standard_quant_tools.agent.runtimes.derivatives.chain_tools import (
    BuildOptionChainInput,
    build_option_chain,
)
from standard_quant_tools.error import ValidationError


@pytest.fixture
def local_chain(tmp_path, monkeypatch):
    root = tmp_path / "inputs"
    root.mkdir()
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("SQT_EXTERNAL_DIRS", str(root))
    quotes = pd.DataFrame(
        {
            "contract_id": ["001", "1", "invalid"],
            "underlying": "NA",
            "quote_time": "2025-05-01T10:00:00-04:00",
            "available_time": "2025-05-01T14:00:01Z",
            "expiry_time": "2025-06-20T20:00:00Z",
            "option_type": ["call", "put", "put"],
            "strike": 100,
            "exercise_style": "european",
            "multiplier": 100,
            "bid": [3.1, 3.1, 3.8],
            "ask": 3.3,
            "unrelated": "private",
        }
    )
    path = root / "chain.csv"
    quotes.to_csv(path, index=False)
    kwargs = {
        "quotes_path": str(path),
        "as_of": "2025-05-01T14:00:05Z",
        "underlying": "NA",
        "spot": 100.0,
        "risk_free_rate": 0.02,
        "max_quote_age": "2min",
        "run_id": "example",
        "name": "chain",
    }
    return root, quotes, kwargs


def test_csv_keeps_distinct_contract_ids_and_publishes_diagnostics(local_chain):
    _, _, kwargs = local_chain
    out = build_option_chain(BuildOptionChainInput(**kwargs))
    assert out.ref == "sqt://option_chain/example/chain"
    assert out.rows == 3
    assert out.diagnostics.status_counts == {"ok": 2, "crossed": 1}
    assert out.diagnostics.usable_contracts == 2
    assert out.diagnostics.usable_expiries == 1
    assert out.diagnostics.underlying == "NA"
    assert out.warnings
    response = json.dumps(out.model_dump(), allow_nan=False)
    assert "contract_id" not in response
    assert kwargs["quotes_path"] not in response
    panel = handoff.resolve(out.ref, expect="option_chain")
    assert panel["contract_id"].tolist() == ["001", "1", "invalid"]
    assert panel["underlying"].eq("NA").all()
    assert panel["is_call"].tolist() == [True, False, False]
    assert panel["as_of"].eq(pd.Timestamp(kwargs["as_of"])).all()
    assert panel["quote_age_seconds"].eq(5).all()
    assert "unrelated" not in panel
    with pytest.raises(ValidationError, match="already published"):
        build_option_chain(BuildOptionChainInput(**kwargs))


def test_separate_definitions_publish_the_same_terms(local_chain):
    root, rows, kwargs = local_chain
    tape = rows[["contract_id", "quote_time", "available_time", "bid", "ask"]]
    definitions = rows.drop(columns=["quote_time", "bid", "ask"]).assign(
        available_time="2025-01-01T00:00:00Z"
    )
    tape.to_parquet(root / "quotes.parquet", index=False)
    definitions.to_csv(root / "terms.csv", index=False)
    out = build_option_chain(
        BuildOptionChainInput(
            **{
                **kwargs,
                "quotes_path": str(root / "quotes.parquet"),
                "definitions_path": str(root / "terms.csv"),
            }
        )
    )
    panel = handoff.resolve(out.ref, expect="option_chain")
    assert panel["strike"].eq(100).all()
    assert (
        panel["definition_available_time"]
        .eq(pd.Timestamp("2025-01-01T00:00:00Z"))
        .all()
    )
    assert panel["status"].tolist() == ["ok", "ok", "crossed"]


@pytest.mark.parametrize("field", ["quotes_path", "definitions_path"])
def test_paths_must_remain_within_external_roots(local_chain, tmp_path, field):
    _, rows, kwargs = local_chain
    path = tmp_path / "outside.csv"
    rows.to_csv(path, index=False)
    kwargs[field] = str(path)
    with pytest.raises(ValidationError, match="SQT_EXTERNAL_DIRS"):
        build_option_chain(BuildOptionChainInput(**kwargs))


def test_insufficient_coverage_never_publishes(local_chain):
    _, _, kwargs = local_chain
    with pytest.raises(ValidationError, match="min_contracts=3"):
        build_option_chain(BuildOptionChainInput(**kwargs, min_contracts=3))
    # A successful retry at the same address proves the refusal wrote nothing.
    out = build_option_chain(BuildOptionChainInput(**kwargs, min_contracts=2))
    assert out.diagnostics.usable_contracts == 2


@pytest.mark.parametrize(
    "change",
    [
        {"min_contracts": True},
        {"spot": 0},
        {"spot": float("inf")},
        {"risk_free_rate": "2%"},
        {"max_relative_spread": -0.1},
        {"approximate_american": 1},
        {"overwrite": True},
    ],
)
def test_schema_rejects_bad_settings(local_chain, change):
    _, _, kwargs = local_chain
    with pytest.raises(SchemaError):
        BuildOptionChainInput(**{**kwargs, **change})


def test_derivatives_runtime_publishes_a_chain(local_chain):
    _, _, kwargs = local_chain
    result = resolve("derivatives").dispatch("build_option_chain", kwargs)
    assert result["ref"] == "sqt://option_chain/example/chain"
    assert result["diagnostics"]["usable_contracts"] == 2
