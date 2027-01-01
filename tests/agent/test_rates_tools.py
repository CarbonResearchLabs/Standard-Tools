"""The typed swap interface preserves coupon terms and signed node risks."""

import inspect
import json

import pytest
from pydantic import ValidationError as SchemaError

from standard_quant_tools.agent.runtimes import owner_of, resolve
from standard_quant_tools.agent.runtimes.derivatives.rates_tools import (
    RATES_TOOL_DEFS,
    PriceInterestRateSwapInput,
    PriceInterestRateSwapResult,
    price_interest_rate_swap,
)
from standard_quant_tools.analysis import rates_derivatives as rates
from standard_quant_tools.error import ValidationError


@pytest.fixture
def terms():
    return {
        "valuation_date": "2027-02-01",
        "notional": 1_000_000,
        "direction": "receive_fixed",
        "fixed_rate": 0.05,
        "fixed_day_count": "30/360",
        "floating_day_count": "ACT/360",
        "fixed_periods": [{"start_date": "2027-01-01", "end_date": "2028-01-01"}],
        "floating_periods": [
            {"start_date": "2027-01-01", "end_date": "2027-07-01", "fixing": 0.04},
            {"start_date": "2027-07-01", "end_date": "2028-01-01"},
        ],
        "discount_curve": {"2028-01-01": 0.035},
        "projection_curve": {"2027-10-01": 0.038, "2028-01-01": 0.043},
        "spread_bps": 12.5,
    }


def test_handler_schema_covers_the_python_contract(terms):
    handler, description, model = RATES_TOOL_DEFS[0]
    assert "interest rate swap" in description
    assert handler is price_interest_rate_swap
    assert model is PriceInterestRateSwapInput
    assert set(model.model_fields) == set(
        inspect.signature(rates.price_interest_rate_swap).parameters
    )
    out = handler(model(**terms))
    assert isinstance(out, PriceInterestRateSwapResult)
    assert json.loads(out.model_dump_json()) == rates.price_interest_rate_swap(**terms)
    assert [row.status for row in out.cashflows] == ["reset", "fixed", "projected"]
    assert out.cashflows[0].rate == pytest.approx(0.04125)
    assert out.cashflows[0].amount < 0 < out.cashflows[1].amount
    assert out.buckets[-1].curve == "projection"


def test_public_dispatch_matches_python(terms):
    assert owner_of("price_interest_rate_swap") == "derivatives"
    result = resolve("derivatives").dispatch("price_interest_rate_swap", terms)
    expected = rates.price_interest_rate_swap(**terms)
    json.dumps(result, allow_nan=False)
    for key in ("par_rate", "dirty_pv", "clean_pv", "dv01", "cashflows", "buckets"):
        assert result[key] == expected[key]


def test_settled_swap_explains_undefined_par_in_strict_json(terms):
    terms.update(
        valuation_date="2028-01-01",
        discount_curve={"2029-01-01": 0.02},
        projection_curve=None,
    )
    model = PriceInterestRateSwapInput(**terms)
    result = price_interest_rate_swap(model)
    assert result.dirty_pv == 0
    assert result.par_rate is None
    assert any("Par rate is undefined" in line for line in result.warnings)
    assert json.loads(result.model_dump_json())["par_rate"] is None


def test_missing_historical_rate_does_not_silently_project(terms):
    del terms["floating_periods"][0]["fixing"]
    with pytest.raises(ValidationError, match="needs a fixing"):
        price_interest_rate_swap(PriceInterestRateSwapInput(**terms))


@pytest.mark.parametrize(
    "name,value",
    [
        ("direction", "buy"),
        ("notional", True),
        ("notional", 0),
        ("fixed_rate", "0.05"),
        ("spread_bps", float("inf")),
        ("floating_day_count", "ACT/252"),
        ("discount_curve", {}),
        ("discount_curve", {"2028-01-01": True}),
        ("projection_curve", {"2028-01-01": float("nan")}),
        ("fixed_periods", []),
        ("floating_periods", [{}] * (rates.MAX_PERIODS + 1)),
        ("currency", "USD"),
    ],
)
def test_bad_input_is_refused_by_the_public_schema(terms, name, value):
    terms[name] = value
    with pytest.raises(SchemaError):
        PriceInterestRateSwapInput(**terms)


@pytest.mark.parametrize(
    "leg,key,value",
    [
        ("fixed_periods", "fixing", 0.04),
        ("fixed_periods", "rate", 0.01),
        ("floating_periods", "fixing", True),
        ("floating_periods", "reset_date", 20261231),
        ("floating_periods", "notional", 200),
    ],
)
def test_nested_terms_are_strict(terms, leg, key, value):
    terms[leg][0][key] = value
    with pytest.raises(SchemaError):
        PriceInterestRateSwapInput(**terms)
