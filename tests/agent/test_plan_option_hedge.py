"""Public tool arguments, validation and serialized integer hedge results."""

import json

import pydantic
import pytest

from standard_quant_tools.agent.runtimes import resolve
from standard_quant_tools.agent.runtimes.derivatives.hedge_tools import (
    HEDGE_TOOL_DEFS,
    PlanOptionHedgeInput,
    PlanOptionHedgeResult,
    plan_option_hedge,
)
from standard_quant_tools.error import ValidationError


def _args():
    position = dict(
        underlying="AAA",
        option_type="put",
        strike=50.0,
        volatility=0.24,
        expiry="2027-07-02",
        multiplier=25.0,
        quantity=-4.0,
    )
    option = {k: v for k, v in position.items() if k != "quantity"}
    return dict(
        options=[position],
        spots={"AAA": 52.0},
        underlying_units={"AAA": -20.0},
        valuation_date="2027-01-02",
        rates={"AAA": 0.03},
        hedges=[
            dict(option, name="put", max_buy_lots=2, lot_size=2, cost_per_unit=0.25),
            dict(
                name="stock",
                underlying="AAA",
                max_buy_lots=3,
                lot_size=10,
                cost_bps=1.0,
            ),
        ],
    )


def test_hedge_definition_declares_callable_and_serializable_result():
    ((handler, description, model),) = HEDGE_TOOL_DEFS
    assert handler is plan_option_hedge
    assert model is PlanOptionHedgeInput
    assert "integer" in description
    out = handler(model.model_validate_json(json.dumps(_args())))
    assert isinstance(out, PlanOptionHedgeResult)
    assert out.trades[0].quantity == 4 and out.trades[0].at_limit
    assert out.trades[1].quantity == 20
    assert out.objective_after == pytest.approx(1.104)
    assert out.estimated_cost == pytest.approx(1.104)
    assert PlanOptionHedgeResult.model_validate_json(out.model_dump_json()) == out
    for x in out.by_underlying[0].residual.values():
        assert x == pytest.approx(0, abs=1e-10)


def test_dispatch_exposes_cash_costs_and_residuals(tmp_path, monkeypatch):
    monkeypatch.setenv("SQT_AUDIT_DIR", str(tmp_path / "audit"))
    monkeypatch.setenv("SQT_RUNS_DIR", str(tmp_path / "runs"))
    args = dict(_args(), max_cost=0.5)
    got = resolve("derivatives").dispatch("plan_option_hedge", args)
    assert got["estimated_cost"] <= 0.5
    assert got["risk_after"] > 0
    assert got["by_underlying"][0]["underlying"] == "AAA"
    json.dumps(got, allow_nan=False)


@pytest.mark.parametrize(
    "bad",
    [
        {"lot_size": False},
        {"lot_size": 0.5},
        {"max_buy_lots": -1},
        {"max_sell_lots": "1"},
        {"quantity": 1},
        {"cost_bps": 10001},
        {"cost_per_unit": float("nan")},
        {"foo": 1},
        {"option_type": "stock"},
        {"exercise_style": "american"},
    ],
)
def test_strict_candidate_schema_catches_unknown_and_coerced_terms(bad):
    args = _args()
    args["hedges"][0].update(bad)
    with pytest.raises(pydantic.ValidationError):
        PlanOptionHedgeInput(**args)


def test_invalid_contract_has_actionable_validation_failure():
    args = _args()
    del args["hedges"][0]["multiplier"]
    with pytest.raises(ValidationError, match=r"hedges\[0\].*multiplier"):
        plan_option_hedge(PlanOptionHedgeInput(**args))
