"""History follows expression inputs, including their own lag columns."""

import pytest

from standard_quant_tools.data.factory import DataFactory
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.agent import modeling_dispatch
from standard_quant_tools.modeling.dataset.builder import build_dataset
from standard_quant_tools.modeling.features import FEATURE_REGISTRY, TemporalSupport
from standard_quant_tools.modeling.specs import DatasetSpec

from .test_price_jump_screen import _frames, _provider

BASE = [
    {"id": "technical.rsi", "alias": "fast", "lags": [1, 4]},
    {"id": "market.momentum", "alias": "slow", "params": {"lookback": 40}},
]
EXPRESSIONS = [
    {"name": "spread", "op": "difference", "inputs": ["fast", "slow"], "lags": [6]},
    {"name": "level", "op": "sum", "inputs": ["spread", "slow"], "lags": [3, 7]},
]


def _warmup(**args):
    return modeling_dispatch("estimate_feature_warmup", args)


@pytest.fixture
def dataset(patched_multi_factory):
    built = modeling_dispatch(
        "build_model_dataset",
        {
            "spec": {
                "universe": ["AAA", "BBB", "CCC"],
                "start": "2022-01-03",
                "end": "2023-12-29",
                "features": BASE,
                "derived": EXPRESSIONS,
                "target": {"horizon": 5},
            }
        },
    )
    return built["dataset_id"]


def test_direct_and_recorded_specs_price_the_same_chained_outputs(dataset):
    direct = _warmup(features=BASE, derived=EXPRESSIONS)
    assert _warmup(dataset_id=dataset) == direct
    assert direct["bars_required"] == 40 + 7
    assert direct["bars_required_converged"] == 139 + 7
    entry = direct["per_feature"]["level"]
    assert entry["resolved"] == 40
    assert entry["converged"] == 139
    assert entry["recursive"] is True
    assert entry["lags"] == [3, 7]
    assert any("sum of spread and slow" in w for w in direct["warnings"])


@pytest.mark.parametrize(
    "name, bars, converged",
    [
        ("spread", 46, 145),
        ("level", 47, 146),
        ("level__lag3", 43, 142),
        ("fast__lag1", 15, 140),
        ("slow", 40, 40),
    ],
)
def test_explicit_column_does_not_charge_for_sibling_lags(
    dataset, name, bars, converged
):
    result = _warmup(dataset_id=dataset, features=[name])
    assert list(result["per_feature"]) == [name]
    assert result["bars_required"] == bars
    assert result["bars_required_converged"] == converged


def test_only_materialized_lags_are_addressable(dataset):
    with pytest.raises(ValidationError, match="not a column"):
        _warmup(dataset_id=dataset, features=["level__lag4"])


def test_inspection_names_the_expression_inputs_and_realized_lags(dataset):
    result = modeling_dispatch("inspect_dataset", {"dataset_id": dataset})
    assert [c["name"] for c in result["columns"]] == ["fast", "slow", "spread", "level"]
    last = result["columns"][-1]
    assert last["id"] == "derived.sum"
    assert last["params"] == {"inputs": ["spread", "slow"]}
    assert last["lag_columns"] == ["level__lag3", "level__lag7"]


def test_leakage_checks_each_source_behind_a_named_derived_lag(dataset, monkeypatch):
    args = {"dataset_id": dataset, "feature_ids": ["level__lag3"]}
    checked = modeling_dispatch("check_leakage", args)
    assert checked["safe"], checked["findings"]
    assert list(checked["screen"]) == ["level__lag3"]
    assert any(
        "level__lag3 -> technical.rsi, market.momentum" in note
        for note in checked["notes"]
    )
    monkeypatch.setitem(
        FEATURE_REGISTRY,
        "technical.rsi",
        FEATURE_REGISTRY["technical.rsi"].model_copy(
            update={"temporal_support": TemporalSupport.CURRENT_ONLY}
        ),
    )
    violation = modeling_dispatch("check_leakage", args)
    assert not violation["safe"]
    assert any("technical.rsi" in f["problem"] for f in violation["findings"])


def test_leakage_screens_every_expression_reading_a_requested_catalog_id(dataset):
    result = modeling_dispatch(
        "check_leakage", {"dataset_id": dataset, "feature_ids": ["market.momentum"]}
    )
    assert set(result["screen"]) == {
        "slow",
        "spread",
        "spread__lag6",
        "level",
        "level__lag3",
        "level__lag7",
    }


def test_order_and_lag_restrictions_match_the_builder():
    with pytest.raises(ValidationError, match="spread"):
        _warmup(features=BASE, derived=EXPRESSIONS[::-1])
    with pytest.raises(ValidationError, match="cannot be lagged"):
        _warmup(features=[{"id": "fundamental.diluted_eps", "lags": [3]}])


def test_derived_lag_propagates_to_its_sources_in_split_screen(monkeypatch):
    provider = _provider(_frames())
    monkeypatch.setattr(DataFactory, "get_provider", lambda *_: provider)
    spec = DatasetSpec(
        universe=["AAA", "BBB", "CCC"],
        start="2022-01-03",
        end="2023-12-29",
        features=BASE,
        derived=EXPRESSIONS,
        target={"horizon": 5},
    )
    result = build_dataset(spec)
    assert result["price_jumps"][0]["reach_bars"] == 139 + 7
