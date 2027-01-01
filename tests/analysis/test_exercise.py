"""American exercise, implied volatility and single-contract tool boundaries."""

import itertools
import json
import math

import numpy as np
import pytest
from pydantic import ValidationError as InputError

from standard_quant_tools.agent.runtimes.derivatives import exercise_tools as tools
from standard_quant_tools.analysis import pricing
from standard_quant_tools.analysis.exercise import (
    american_implied_volatility,
    analyze_american_exercise,
)
from standard_quant_tools.error import ValidationError

BASE = {
    "spot": 100.0,
    "strike": 105.0,
    "option_type": "put",
    "risk_free_rate": 0.05,
    "time_to_expiry": 0.5,
}


def _analyze(volatility=0.2, **overrides):
    return analyze_american_exercise(volatility=volatility, **{**BASE, **overrides})


def _invert(price, **overrides):
    return american_implied_volatility(price, **{**BASE, **overrides})


def _reference(spot, strike, t, rate, q, vol, steps, call, american):
    """Small scalar tree using exp((up moves - down moves) * jump)."""
    dt = t / steps
    jump = vol * math.sqrt(dt)
    prob = (math.exp((rate - q) * dt) - math.exp(-jump)) / (
        math.exp(jump) - math.exp(-jump)
    )

    def payoff(level, up_moves):
        stock = spot * math.exp((2 * up_moves - level) * jump)
        return max(0.0, stock - strike if call else strike - stock)

    values = [payoff(steps, i) for i in range(steps + 1)]
    for level in reversed(range(steps)):
        held = [
            math.exp(-rate * dt) * ((1 - prob) * below + prob * above)
            for below, above in itertools.pairwise(values)
        ]
        values = (
            [max(payoff(level, i), v) for i, v in enumerate(held)] if american else held
        )
    return values[0], held[0]


@pytest.mark.parametrize(
    ("side", "spot", "rate", "q", "exercise"),
    [
        ("put", 60.0, 0.1, 0.0, True),
        ("call", 140.0, 0.0, 0.1, True),
        ("put", 100.0, 0.05, 0.0, False),
        ("call", 102.0, 0.03, 0.0, False),
        ("call", 103.0, -0.03, 0.01, False),
    ],
)
def test_root_decision_against_an_independent_scalar_tree(
    side, spot, rate, q, exercise
):
    args = (spot, 105.0, 0.5, rate, q, 0.2, 13, side == "call")
    american, held = _reference(*args, True)
    european, _ = _reference(*args, False)
    result = _analyze(
        spot=spot, risk_free_rate=rate, dividend_yield=q, option_type=side, steps=13
    )
    assert result["american_price"] == pytest.approx(american, abs=1e-11)
    assert result["european_price"] == pytest.approx(european, abs=1e-11)
    assert result["continuation_value"] == pytest.approx(held, abs=1e-11)
    assert result["exercise_now"] is exercise
    assert result["early_exercise_premium"] == pytest.approx(american - european)
    assert result["american_price"] == max(
        result["intrinsic_value"], result["continuation_value"]
    )


def test_no_dividend_call_has_no_premium_even_on_a_coarse_grid():
    result = _analyze(option_type="call", steps=10, grid_tolerance=1e-7)
    assert result["early_exercise_premium"] == pytest.approx(0, abs=1e-12)
    assert abs(result["european_lattice_error"]) > 1e-7
    assert result["status"] == "coarse_lattice"
    assert not result["converged"]
    assert result["warnings"]


def test_same_grid_premium_and_signed_convergence_diagnostics():
    result = _analyze()
    params = dict(**BASE, volatility=0.2)
    american = pricing.price_option(
        **params, model="binomial", american=True, steps=200
    )
    european = pricing.price_option(**params, model="binomial", steps=200)
    refined = pricing.price_option(**params, model="binomial", american=True, steps=400)
    analytic = pricing.price_option(**params)
    assert result["american_price"] == american["price"]
    assert result["delta"] == american["delta"]
    assert result["gamma"] == american["gamma"]
    assert result["early_exercise_premium"] == american["price"] - european["price"]
    assert result["early_exercise_premium"] > 0
    assert result["refinement_change"] == refined["price"] - american["price"]
    assert result["european_lattice_error"] == pytest.approx(
        european["price"] - analytic["price"], abs=1e-12
    )
    assert result["refined_steps"] == 2 * result["steps"]
    assert result["grid_converged"]
    assert result["status"] == "ok"


@pytest.mark.parametrize(
    ("vol", "kwargs"),
    [
        (0.2, {}),
        (0.65, {"option_type": "call", "dividend_yield": 0.12}),
        (1.35, {"time_to_expiry": 0.05, "dividend_yield": 0.07}),
        (0.3, {"strike": 100.0, "risk_free_rate": -0.015}),
        (0.43, {"steps": 101, "risk_free_rate": -0.02, "dividend_yield": -0.04}),
        (0.18, {"time_to_expiry": 1 / 365, "strike": 100.0}),
        (0.51, {"time_to_expiry": 2.0, "steps": 50, "risk_free_rate": 0.15}),
    ],
)
def test_fixed_step_inversion_round_trip(vol, kwargs):
    market = pricing.price_option(
        **{**BASE, **kwargs}, model="binomial", american=True, volatility=vol
    )["price"]
    iv = _invert(market, **kwargs)
    assert iv["converged"] and not iv["at_bound"]
    assert iv["implied_volatility"] == pytest.approx(vol, abs=1e-8)
    assert iv["american_price"] == pytest.approx(market, abs=1e-6)
    assert iv["price_error"] == iv["american_price"] - market
    lo, hi = iv["volatility_bracket"]
    assert lo <= iv["implied_volatility"] <= hi
    assert hi - lo <= 1e-8
    json.dumps(iv, allow_nan=False)


@pytest.mark.parametrize(
    ("side", "rate", "yield_", "limit"),
    [("put", -0.15, 0.0, 105.0), ("call", 0.0, -0.15, 100.0)],
)
def test_negative_carry_can_raise_the_upper_bound_above_spot_or_strike(
    side, rate, yield_, limit
):
    args = {
        "option_type": side,
        "risk_free_rate": rate,
        "dividend_yield": yield_,
        "time_to_expiry": 2,
    }
    price = _analyze(volatility=2.0, **args)["american_price"]
    assert price > limit
    result = _invert(price, **args)
    assert result["upper_bound"] == pytest.approx(limit * math.exp(0.3))
    assert result["implied_volatility"] == pytest.approx(2)


def test_grid_convergence_is_separate_from_root_convergence():
    result = _invert(8, steps=10, grid_tolerance=1e-9)
    assert result["converged"]
    assert not result["grid_converged"]
    assert result["warnings"]


@pytest.mark.parametrize(
    ("target", "kwargs"),
    [
        (45.0, {"spot": 60.0}),
        (105.0, {}),
        (0.0, {"option_type": "call"}),
        (100 - 80 * math.exp(-0.025), {"option_type": "call", "strike": 80.0}),
    ],
)
def test_price_at_a_bound_never_returns_a_fictitious_iv(target, kwargs):
    result = _invert(target, **kwargs)
    assert result["at_bound"]
    assert not result["converged"]
    assert result["iterations"] == 0
    assert result["implied_volatility"] is None
    assert result["exercise_now"] is None
    assert result["warnings"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("price", [4.9, 106.0])
def test_prices_outside_bounds_are_invalid(price):
    with pytest.raises(ValidationError, match="no-arbitrage"):
        _invert(price)


@pytest.mark.parametrize(
    ("price", "kwargs", "status"),
    [
        (8, {"max_iterations": 1}, "max_iterations"),
        (30, {"time_to_expiry": 1e-5}, "above_volatility_cap"),
        (
            8,
            {"steps": 10, "risk_free_rate": 9, "time_to_expiry": 5},
            "no_valid_bracket",
        ),
        (1e-6, {"strike": 100.0, "risk_free_rate": 0}, "below_lattice_floor"),
    ],
)
def test_unresolved_inversion_reports_why(price, kwargs, status):
    result = _invert(price, **kwargs)
    assert result["status"] == status
    assert result["warnings"]
    assert not result["converged"]
    assert result["implied_volatility"] is None
    assert result["american_price"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("spot", True),
        ("strike", float("inf")),
        ("time_to_expiry", 0.0),
        ("risk_free_rate", float("nan")),
        ("dividend_yield", 11.0),
        ("grid_tolerance", -0.01),
        ("steps", 10.5),
        ("steps", 2001),
        ("option_type", "CALL"),
    ],
)
def test_contract_validation_shared_across_both_paths(field, value):
    with pytest.raises(ValidationError, match=field):
        _invert(8, **{field: value})
    with pytest.raises(ValidationError, match=field):
        _analyze(**{field: value})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tol": 0},
        {"tol_sigma": np.inf},
        {"max_iterations": True},
        {"max_iterations": 129},
    ],
)
def test_invalid_solver_controls(kwargs):
    with pytest.raises(ValidationError):
        _invert(8, **kwargs)


def test_fractional_steps_cannot_silently_use_another_number_of_nodes():
    with pytest.raises(ValidationError, match="integer"):
        pricing.price_option(**BASE, volatility=0.2, model="binomial", steps=100.5)


def test_unrepresentable_highest_node_raises_before_either_induction_runs():
    with np.errstate(all="raise"), pytest.raises(ValidationError, match="overflow"):
        _analyze(volatility=100, time_to_expiry=10)


def test_underflowing_spot_strike_ratio_still_has_a_finite_log():
    params = {"spot": 1e-315, "strike": 1e12, "time_to_expiry": 0.03}
    assert params["spot"] / params["strike"] == 0
    result = _analyze(**params, volatility=2.0, steps=50)
    assert result["european_reference_price"] == pytest.approx(
        params["strike"] * math.exp(-0.05 * params["time_to_expiry"])
    )
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("model", ["bachelier", "black_scholes", "black_76"])
def test_unresolvable_diffusion_width_is_a_validation_error(model):
    with pytest.raises(ValidationError, match="underflows"):
        pricing.price_option(
            **{**BASE, "time_to_expiry": 1e-60}, volatility=1e-310, model=model
        )


def test_unrepresentable_greek_is_never_replaced_by_a_silent_null():
    with pytest.raises(ValidationError, match="gamma"):
        pricing.price_option(
            **{**BASE, "strike": 100}, volatility=1e-310, model="bachelier"
        )


@pytest.mark.skipif(not pricing.HAS_CPP, reason="native lattice unavailable")
def test_native_and_fallback_inversion_and_grid_checks_match(monkeypatch):
    cases = [
        (8, {}),
        (9, {"option_type": "call", "dividend_yield": 0.07, "steps": 101}),
    ]
    native = [_invert(price, **kwargs) for price, kwargs in cases]
    monkeypatch.setattr(pricing, "HAS_CPP", False)
    assert native == [_invert(price, **kwargs) for price, kwargs in cases]


def test_handlers_preserve_results_and_schema_for_unsolved_prices():
    for function, description, model in tools.EXERCISE_TOOL_DEFS:
        assert description
        if function is tools.american_implied_volatility:
            for price in (5.0, 8.0):
                result = function(model(**BASE, option_price=price))
                assert result.model_dump() == _invert(price)
        else:
            assert function is tools.analyze_american_exercise
            result = function(model(**BASE, volatility=0.2))
            assert result.model_dump() == _analyze()
        json.dumps(result.model_dump(), allow_nan=False)
    with pytest.raises(InputError):
        tools.AmericanImpliedVolatilityInput(**BASE, option_price=8.0, steps=20.9)
