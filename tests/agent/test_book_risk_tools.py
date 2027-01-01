"""The three option-book workflows reach the existing analytics through dispatch."""

import json

import pytest
from pydantic import ValidationError as SchemaError

from standard_quant_tools.agent.runtimes import owner_of, resolve
from standard_quant_tools.agent.runtimes.derivatives.book_tools import (
    BOOK_TOOL_DEFS,
    AttributeOptionPnlInput,
    FindGammaCrossingsInput,
    StressOptionBookInput,
)
from standard_quant_tools.analysis import book_risk


@pytest.fixture
def book():
    return {
        "spots": {"XYZ": 100},
        "options": [
            {
                "underlying": "XYZ",
                "strike": 100,
                "option_type": "call",
                "quantity": -2,
                "multiplier": 100,
                "volatility": 0.3,
                "time_to_expiry": 0.2,
            }
        ],
    }


@pytest.mark.parametrize(
    "tool,extra,key",
    [
        (
            "stress_option_book",
            {"spot_shocks": [-0.02, 0.02], "elapsed_days": [0, 2]},
            "scenarios",
        ),
        ("find_gamma_crossings", {"spot_low": 70, "spot_high": 130}, "profile"),
        (
            "attribute_option_pnl",
            {"end_spots": {"XYZ": 102}, "elapsed_days": 2, "end_volatilities": [0.31]},
            "totals",
        ),
    ],
)
def test_derivatives_dispatch_reaches_the_same_calculation(book, tool, extra, key):
    inputs = {**book, **extra}
    assert owner_of(tool) == "derivatives"
    result = resolve("derivatives").dispatch(tool, inputs)
    json.dumps(result, allow_nan=False)
    assert result[key] == getattr(book_risk, tool)(**inputs)[key]
    if tool == "find_gamma_crossings":
        assert result["zero_gamma_spot"] is None
        assert result["reason"]
        assert result["net_gamma_at_low"] < 0


@pytest.mark.parametrize(
    "model", [StressOptionBookInput, FindGammaCrossingsInput, AttributeOptionPnlInput]
)
def test_signed_contract_schema_requires_an_explicit_multiplier(book, model):
    del book["options"][0]["multiplier"]
    with pytest.raises(SchemaError, match="multiplier"):
        model(**book)


@pytest.mark.parametrize(
    "name,value",
    [
        ("quantity", True),
        ("quantity", 0),
        ("volatility", float("inf")),
        ("expiry", "2026-01-01"),
        ("strike", -2),
        ("ticker", "XYZ"),
    ],
)
def test_bad_leg_is_refused_before_any_pricing(book, name, value):
    book["options"][0][name] = value
    with pytest.raises(SchemaError):
        StressOptionBookInput(**book)


def test_no_setting_can_disappear_between_models_and_python():
    import inspect

    for handler, _, model in BOOK_TOOL_DEFS:
        fn = getattr(book_risk, handler.__name__)
        assert set(model.model_fields) == set(inspect.signature(fn).parameters)
        assert model.model_json_schema()["additionalProperties"] is False
