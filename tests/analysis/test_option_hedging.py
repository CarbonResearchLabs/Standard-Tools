"""Check integer hedge orders against repricing and independent lot grids."""

from __future__ import annotations

import copy
import itertools
import json
import math

import numpy as np
import pytest

from standard_quant_tools.analysis import (
    book_risk,
    option_book,
)
from standard_quant_tools.analysis import option_hedging as planner
from standard_quant_tools.analysis import options_batch
from standard_quant_tools.error import ValidationError


def _option(**kwargs):
    line = dict(
        underlying="A",
        option_type="call",
        strike=100.0,
        volatility=0.22,
        multiplier=100.0,
        quantity=3.0,
        time_to_expiry=0.5,
    )
    return dict(line, **kwargs)


def _shares(**kwargs):
    return dict(
        dict(name="shares", underlying="A", max_buy_lots=200, max_sell_lots=200),
        **kwargs,
    )


def _hedge(**kwargs):
    line = _option()
    del line["quantity"]
    return dict(line, name="call", max_sell_lots=8) | kwargs


def _plan(hedges, **settings):
    data = dict(
        options=[_option()],
        spots={"A": 100.0},
        rates={"A": 0.04},
        dividend_yields={"A": 0.02},
    )
    return planner.plan_option_hedge(hedges=hedges, **dict(data, **settings))


def _book(options, units=None):
    return option_book.aggregate_option_book(
        options,
        {"A": 100.0},
        {"A": 0.04},
        underlying_units=units,
        dividend_yields={"A": 0.02},
        spot_shocks=[0.01],
    )["by_underlying"][0]


def test_exact_stock_and_option_offset_reconciles_with_current_marks():
    rows = [
        _shares(cost_bps=2, lot_size=5, max_sell_lots=2),
        _hedge(cost_per_unit=0.40, cost_bps=10),
    ]
    data = copy.deepcopy(rows)
    result = _plan(rows, underlying_units={"A": 10})
    assert data == rows
    assert result["exhaustive"]
    assert result["solver"] == "enumeration"
    stock, option = result["trades"]
    assert stock["lots"] == -2 and stock["quantity"] == -10 and stock["at_limit"]
    assert option["lots"] == option["quantity"] == -3 and not option["at_limit"]
    assert option["gross_notional"] == 30000
    assert result["gross_notional"] == 31000
    expected = _book([_option()], {"A": 10})
    assert result["signed_value"] == pytest.approx(-expected["market_value"])
    assert stock["estimated_cost"] == pytest.approx(0.2)
    assert option["estimated_cost"] == pytest.approx(
        1.20 - 0.001 * option["signed_value"]
    )
    assert option["signed_value"] == pytest.approx(-3 * option["unit_price"])
    exposure = result["by_underlying"][0]
    for greek in planner.GREEKS:
        assert exposure["before"][greek] == pytest.approx(expected[greek])
        assert exposure["after"][greek] == pytest.approx(0, abs=1e-10)
        assert exposure["residual"][greek] == pytest.approx(0, abs=1e-10)
    assert result["risk_before"] == pytest.approx(
        abs(expected["dollar_delta"]) * 0.01
        + abs(expected["dollar_gamma"]) * 0.005
        + abs(expected["dollar_vega"])
    )
    assert result["objective_after"] == pytest.approx(result["estimated_cost"])
    assert result["net_cash_required"] == pytest.approx(
        result["signed_value"] + result["estimated_cost"]
    )
    json.dumps(result, allow_nan=False)


def test_delta_target_conversion_and_discrete_lot_residual():
    opening = _book([_option()])["delta_units"]
    result = _plan(
        [_shares(lot_size=7)],
        weights={"delta_units": 1.0},
        targets={"A": {"dollar_delta": (opening + 12) * 100.0}},
    )
    assert result["trades"][0]["lots"] == 2
    assert result["trades"][0]["quantity"] == 14
    row = result["by_underlying"][0]
    assert row["target"]["delta_units"] == pytest.approx(opening + 12)
    assert row["residual"]["dollar_delta"] == pytest.approx(200.0)
    assert row["residual"]["delta_units"] == pytest.approx(2.0)
    assert result["risk_after"] == pytest.approx(2.0)
    assert row["after"]["dollar_gamma"] == row["before"]["dollar_gamma"]


def test_heterogeneous_book_matches_independent_brute_force_on_both_caps():
    call = _option(quantity=1.25)
    put = _option(
        option_type="put", strike=98.0, volatility=0.3, multiplier=10.0, quantity=-4.0
    )
    hedges = [
        _shares(lot_size=5, max_sell_lots=5, max_buy_lots=2, cost_bps=1.5),
        _hedge(
            name="p",
            option_type="put",
            max_buy_lots=4,
            max_sell_lots=2,
            multiplier=10.0,
            strike=98.0,
            volatility=0.30,
            lot_size=2,
            cost_per_unit=0.4,
        ),
    ]
    weights = {
        "delta_units": 0.5,
        "dollar_gamma": 0.1,
        "dollar_theta": 5,
        "dollar_rho": 0.02,
    }
    out = _plan(
        hedges,
        options=[call, put],
        weights=weights,
        cost_weight=0.7,
        max_cost=2,
        max_gross_notional=4600,
    )
    trials = []
    for shares, contracts in itertools.product(range(-5, 3), range(-2, 5)):
        gross = abs(shares) * 500 + abs(contracts) * 2000
        fee = abs(shares) * 0.075 + abs(contracts) * 0.8
        if gross > 4600 or fee > 2:
            continue
        option_lines = [call]
        if put["quantity"] + contracts * 2:
            option_lines.append(dict(put, quantity=put["quantity"] + contracts * 2))
        state = _book(option_lines, {"A": shares * 5} if shares else {})
        loss = sum(w * abs(state[k]) for k, w in weights.items()) + 0.7 * fee
        trials.append((loss, fee, gross, shares, contracts))
    best = min(trials)
    assert out["objective_after"] == pytest.approx(best[0])
    assert out["estimated_cost"] == pytest.approx(best[1])
    assert out["gross_notional"] == best[2]
    assert [x["lots"] for x in out["trades"]] == list(best[3:])


def test_cross_underlying_deltas_never_cancel_in_loss_or_budgets():
    result = _plan(
        [_shares(underlying="A", max_sell_lots=100), _shares(underlying="B", name="B")],
        options=[_option(quantity=1), _option(underlying="B", quantity=-1)],
        rates={"A": 0.04, "B": 0.04},
        dividend_yields={"A": 0.02, "B": 0.02},
        spots={"A": 100.0, "B": 100.0},
        weights={"delta_units": 1},
        max_gross_notional=3000,
    )
    delta = _book([_option(quantity=1)])["delta_units"]
    assert result["risk_before"] == pytest.approx(2 * delta)
    assert result["gross_notional"] == 3000
    assert result["risk_after"] == pytest.approx(2 * delta - 30)
    assert sum(abs(t["quantity"]) for t in result["trades"]) == 30


@pytest.mark.parametrize("lots", [200, 1000000])
def test_asymmetric_limits_and_hard_budgets(lots):
    plan = _plan(
        [_shares(lot_size=3, max_sell_lots=lots, cost_per_unit=0.25)],
        max_cost=5.25,
        max_gross_notional=5000,
    )
    assert plan["trades"][0]["lots"] == -7
    assert plan["estimated_cost"] == 5.25
    assert plan["gross_notional"] == 2100
    assert plan["exhaustive"] == (lots == 200)
    gross = _plan([_shares(lot_size=3, max_sell_lots=lots)], max_gross_notional=1499.99)
    assert gross["trades"][0]["lots"] == -4
    assert gross["trades"][0]["quantity"] == -12


def test_cost_penalty_can_favor_no_trade_and_zero_fee_limit():
    h = _shares(cost_per_unit=100)
    default = _plan([h])
    unconstrained = _plan([h], cost_weight=0)
    bound = _plan([h], cost_weight=0, max_cost=0)
    assert default["trades"][0]["lots"] == bound["trades"][0]["lots"] == 0
    assert default["objective_after"] == default["objective_before"]
    assert unconstrained["risk_after"] < default["risk_after"]
    assert unconstrained["estimated_cost"] > 0 and bound["estimated_cost"] == 0


def test_satisfied_or_immovable_target_does_not_trigger_trades():
    result = _plan([_shares()], weights={"dollar_vega": 1})
    assert result["solver"] == "no_movable_risk"
    assert result["risk_before"] == result["risk_after"] > 0
    assert result["estimated_cost"] == result["gross_notional"] == 0
    hedged = _plan([_hedge()], options=[_option(quantity=-1), _option(quantity=1)])
    assert hedged["objective_after"] == 0 and hedged["trades"][0]["lots"] == 0


def test_large_domain_uses_bounded_solver_and_rechecks_feasible_orders():
    result = _plan(
        [_shares(max_sell_lots=1000000), _hedge(max_sell_lots=500)],
        underlying_units={"A": 10},
    )
    assert not result["exhaustive"]
    assert result["solver"] in {"bounded_milp", "integer_refinement"}
    assert result["objective_after"] == pytest.approx(0, abs=1e-9)
    assert [x["lots"] for x in result["trades"]] == [-10, -3]
    assert any("bounded integer search" in msg for msg in result["warnings"])


def test_unusable_numerical_solution_cannot_spend_more_than_the_budget(monkeypatch):
    monkeypatch.setattr(
        planner._Search, "_integer_seed", lambda self: np.array([-400, -20])
    )
    result = _plan(
        [_shares(max_sell_lots=1000), _hedge(max_sell_lots=500)],
        max_gross_notional=3000,
        max_cost=0,
    )
    assert result["gross_notional"] <= 3000
    assert result["estimated_cost"] == 0
    assert result["trades"][0]["lots"] == -30
    assert result["trades"][1]["lots"] == 0


def test_portable_starting_point_and_limited_refinement(monkeypatch):
    monkeypatch.setattr(planner._Search, "_integer_seed", lambda self: None)
    out = _plan(
        [_shares(max_sell_lots=1000000), _hedge(max_sell_lots=500)],
        max_gross_notional=15100,
    )
    assert out["solver"] == "integer_refinement"
    assert out["objective_after"] < out["objective_before"]
    assert out["gross_notional"] <= 15100


def test_stock_only_underlying_can_be_hedged_with_an_option():
    out = _plan(
        [_hedge(underlying="B", multiplier=5)],
        spots={"A": 100.0, "B": 100.0},
        rates={"A": 0.04, "B": 0.05},
        underlying_units={"B": 10.0},
        weights={"delta_units": 1.0},
    )
    row = next(x for x in out["by_underlying"] if x["underlying"] == "B")
    assert row["before"]["delta_units"] == 10
    assert row["before"]["dollar_gamma"] == 0
    assert out["trades"][0]["quantity"] < 0
    assert abs(row["after"]["delta_units"]) < 10


def test_large_independent_universe_equals_each_single_name_plan():
    args = dict(
        options=[_option(), _option(underlying="B", quantity=-3)],
        spots={"A": 100.0, "B": 100.0},
        rates={"A": 0.04, "B": 0.04},
        dividend_yields={"A": 0.02, "B": 0.02},
    )
    hedges = [_shares(), _shares(underlying="B", name="other")]
    out = _plan(hedges, **args)
    one = _plan([_shares()])
    assert out["solver"] == "independent_underlyings"
    x = one["trades"][0]["lots"]
    assert [row["lots"] for row in out["trades"]] == [x, -x]
    assert out["objective_after"] == pytest.approx(2 * one["objective_after"])
    limited = _plan(hedges, max_gross_notional=1000.0, **args)
    assert limited["solver"] != "independent_underlyings"
    assert limited["gross_notional"] == 1000.0


def test_fractional_multiplier_cannot_bypass_duplicate_limits():
    first = _hedge(multiplier=0.1)
    with pytest.raises(ValidationError, match="Duplicate hedge"):
        _plan([first, dict(first, name="second", lot_size=3)])


def test_act365_and_existing_native_kernel_match_portable_path(monkeypatch):
    args = dict(
        options=[_option(time_to_expiry=None, expiry="2028-01-01", quantity=-2)],
        valuation_date="2027-01-01",
    )
    hedges = [_hedge(time_to_expiry=1, max_buy_lots=3), _shares()]
    direct = _plan(hedges, **args)
    monkeypatch.setattr(options_batch, "HAS_CPP", False)
    portable = _plan(hedges, **args)
    assert [x["quantity"] for x in direct["trades"]] == [2, 0]
    assert [x["quantity"] for x in portable["trades"]] == [2, 0]
    for k in ("risk_before", "risk_after", "net_cash_required"):
        assert direct[k] == pytest.approx(portable[k], abs=1e-10)


@pytest.mark.parametrize(
    "hedges",
    [
        [],
        [_shares()] * 33,
        [None],
        [_shares(name=" ")],
        [_shares(underlying="B")],
        [_shares(lot_size=True)],
        [_shares(lot_size=1.5)],
        [_shares(max_sell_lots=-1)],
        [_shares(max_buy_lots=0, max_sell_lots=0)],
        [_shares(max_buy_lots=1_000_001)],
        [_shares(cost_per_unit=-1)],
        [_shares(cost_bps=10_001)],
        [_shares(cost_bps=math.inf)],
        [_shares(strike=1)],
        [_shares(quantity=1)],
        [_shares(option_type="stock")],
        [_hedge(volatility=None)],
        [_hedge(multiplier=0)],
        [_hedge(time_to_expiry=-0.1)],
        [_hedge(expiry="2027-03-01")],
        [_hedge(option_type="future")],
        [_shares(), _hedge(name="shares")],
        [_shares(), _shares(name="second")],
        [_hedge(), _hedge(name="dup", lot_size=2, volatility=0.33)],
    ],
)
def test_bad_candidates_are_refused(hedges):
    with pytest.raises(ValidationError):
        _plan(hedges)


@pytest.mark.parametrize(
    "bad",
    [
        dict(options=[]),
        dict(options=[_option(quantity=math.nan)]),
        dict(weights={}),
        dict(weights={"gamma": 1}),
        dict(weights={"delta_units": -1}),
        dict(weights={"delta_units": True}),
        dict(weights={"delta_units": 0}),
        dict(targets={"X": {"delta_units": 12}}),
        dict(targets={"A": {"dollar_vega": np.inf}}),
        dict(targets={"A": {"dollar_rho": 20}}),
        dict(targets={"A": {"delta_units": 1.0, "dollar_delta": 1.0}}),
        dict(max_cost=-1),
        dict(max_gross_notional=False),
        dict(max_gross_notional=math.inf),
        dict(cost_weight=math.nan),
        dict(cost_weight=1e308, max_cost=0, weights={"dollar_delta": 1e308}),
    ],
)
def test_bad_targets_costs_or_exposures_are_refused(bad):
    with pytest.raises(ValidationError):
        _plan([_shares(cost_per_unit=2)], **bad)


@pytest.mark.parametrize(
    "changes",
    [
        {"quantity": True},
        {"quantity": 1e308},
        {"multiplier": 1e307},
        {"quantity": 10**400},
        {"exercise_style": "american"},
    ],
)
def test_aggregate_book_refuses_unrepresentable_or_inapplicable_positions(changes):
    with pytest.raises(ValidationError):
        _book([_option(**changes)])


def test_stock_only_position_cannot_exceed_scenario_price_domain():
    with pytest.raises(ValidationError, match="Shocked spots"):
        book_risk.stress_option_book(
            [_option()], {"A": 100.0, "B": 1e12}, underlying_units={"B": 1.0}
        )


def test_cost_grid_reuses_each_expiry_and_excludes_settled_lines():
    out = book_risk.stress_option_book(
        [_option(time_to_expiry=10 / 365, quantity=3), _option(quantity=-4)],
        {"A": 100.0},
        spot_shocks=[0.0, 0.02, -0.02],
        volatility_shifts=[0.04, 0.0],
        elapsed_days=[10.0, 0.0, 3.0],
        cost_per_contract=0.5,
    )
    for row in out["scenarios"]:
        assert row["expired_lines"] == int(row["elapsed_days"] == 10.0)
        assert row["liquidation_cost"] == (2.0 if row["elapsed_days"] == 10.0 else 3.5)
