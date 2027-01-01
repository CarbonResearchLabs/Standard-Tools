"""Continuous-yield American options on the existing CRR lattice.

The quote, its hedge and its exercise decision use exactly the requested
number of steps. A separate repricing at twice that resolution measures
grid sensitivity. Re-solving on a moving grid would change the instrument
being inverted and could manufacture an apparent root.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

from standard_quant_tools.analysis import pricing
from standard_quant_tools.analysis.options import (
    BOUND_TOLERANCE,
    SIGMA_HIGH,
    SIGMA_LOW,
    _validate_option_inputs,
    _validate_rates,
)
from standard_quant_tools.analysis.options_batch import _brent
from standard_quant_tools.error import ValidationError

MAX_EXERCISE_STEPS = 2_000
MAX_IV_ITERATIONS = 128
DEFAULT_GRID_TOLERANCE = 0.01


def _number(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValidationError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValidationError(f"{name} is too large") from exc
    if not math.isfinite(result):
        raise ValidationError(f"{name} must be a finite number")
    return result


def _positive(value: Real, name: str) -> float:
    result = _number(value, name)
    if result <= 0:
        raise ValidationError(f"{name} must be positive")
    return result


def _count(value: int, name: str, low: int, high: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not low <= value <= high
    ):
        raise ValidationError(f"{name} must be an integer in [{low}, {high}]")
    return int(value)


@dataclass(frozen=True)
class _Contract:
    spot: float
    strike: float
    time: float
    rate: float
    side: str
    carry_yield: float
    steps: int
    grid_tolerance: float

    @property
    def intrinsic(self) -> float:
        value = self.spot - self.strike
        return max(0.0, value if self.side == "call" else -value)

    def quote(
        self, vol: float, *, american: bool = True, refined: bool = False
    ) -> pricing._LatticeQuote:
        return pricing._lattice_quote(
            self.spot,
            self.strike,
            self.time,
            vol,
            self.rate,
            self.side,
            self.carry_yield,
            american,
            self.steps * (2 if refined else 1),
        )

    def bounds(self) -> tuple[float, float]:
        """Exercise now or hold to expiry for the lower bound.

        With negative yields a call can exceed spot. With negative rates a
        put can exceed strike. Bound the corresponding discounted asset or
        cash over every possible exercise time.
        """
        stock = self.spot * math.exp(-self.carry_yield * self.time)
        cash = self.strike * math.exp(-self.rate * self.time)
        if not math.isfinite(stock) or not math.isfinite(cash):
            raise ValidationError(
                "Discounted spot or strike exceeds floating-point range"
            )
        if self.side == "call":
            return max(self.intrinsic, stock - cash), max(self.spot, stock)
        return max(self.intrinsic, cash - stock), max(self.strike, cash)

    def diagnostics(
        self, vol: float, american: pricing._LatticeQuote
    ) -> dict[str, Any]:
        european = self.quote(vol, american=False).price
        refined = self.quote(vol, refined=True).price
        reference = pricing.price_option(
            spot=self.spot,
            strike=self.strike,
            time_to_expiry=self.time,
            volatility=vol,
            risk_free_rate=self.rate,
            option_type=self.side,
            dividend_yield=self.carry_yield,
        )["price"]
        change = refined - american.price
        error = european - reference
        grid_ok = max(abs(change), abs(error)) <= self.grid_tolerance
        # Ties (including a worthless OTM contract) carry no exercise gain.
        # Allow for roundoff accumulated across backward induction.
        roundoff = self.steps * math.ulp(max(self.spot, self.strike))
        exercise_now = self.intrinsic > american.continuation + roundoff
        warnings = []
        if not grid_ok:
            warnings.append(
                "The American refinement change or European lattice error exceeds "
                "grid_tolerance. Increase steps and check sensitivity before use."
            )
        if exercise_now:
            warnings.append(
                "Intrinsic value exceeds continuation. Delta and gamma are lattice "
                "hedges from later nodes, which assume the position is retained."
            )
        return {
            "model": "binomial",
            "status": "ok" if grid_ok else "coarse_lattice",
            "converged": grid_ok,
            "volatility": vol,
            "american_price": american.price,
            "european_price": european,
            "early_exercise_premium": max(0.0, american.price - european),
            "intrinsic_value": self.intrinsic,
            "continuation_value": american.continuation,
            "exercise_now": exercise_now,
            "delta": american.delta,
            "gamma": american.gamma,
            "steps": self.steps,
            "refined_steps": 2 * self.steps,
            "refined_price": refined,
            "refinement_change": change,
            "european_reference_price": reference,
            "european_lattice_error": error,
            "grid_tolerance": self.grid_tolerance,
            "grid_converged": grid_ok,
            "warnings": warnings,
        }


def _contract(
    spot,
    strike,
    time_to_expiry,
    risk_free_rate,
    option_type,
    dividend_yield,
    steps,
    grid_tolerance,
    volatility,
) -> _Contract:
    contract = _Contract(
        _positive(spot, "spot"),
        _positive(strike, "strike"),
        _positive(time_to_expiry, "time_to_expiry"),
        _number(risk_free_rate, "risk_free_rate"),
        option_type,
        _number(dividend_yield, "dividend_yield"),
        _count(steps, "steps", 10, MAX_EXERCISE_STEPS),
        _positive(grid_tolerance, "grid_tolerance"),
    )
    if not isinstance(option_type, str):
        raise ValidationError("option_type must be 'call' or 'put'")
    _validate_option_inputs(
        contract.spot, contract.strike, contract.time, volatility, contract.side
    )
    _validate_rates(contract.rate, contract.carry_yield, contract.time)
    return contract


def analyze_american_exercise(
    *,
    spot: float,
    strike: float,
    time_to_expiry: float,
    volatility: float,
    risk_free_rate: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    steps: int = pricing.DEFAULT_BINOMIAL_STEPS,
    grid_tolerance: float = DEFAULT_GRID_TOLERANCE,
) -> dict[str, Any]:
    """Price an unexpired American option and compare exercise with continuation.

    Inputs are per unit of underlying, years, and annual decimal volatility,
    continuously compounded rates and yield. Cash dividend dates are outside
    this model. The premium compares identical American and European trees.
    grid_tolerance is in price units. The two numerical checks are diagnostics,
    not a rigorous bound on American pricing error.
    """
    vol = _positive(volatility, "volatility")
    contract = _contract(
        spot,
        strike,
        time_to_expiry,
        risk_free_rate,
        option_type,
        dividend_yield,
        steps,
        grid_tolerance,
        vol,
    )
    return contract.diagnostics(vol, contract.quote(vol))


def american_implied_volatility(
    option_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    *,
    steps: int = pricing.DEFAULT_BINOMIAL_STEPS,
    tol: float = 1e-6,
    tol_sigma: float = 1e-8,
    max_iterations: int = 64,
    grid_tolerance: float = DEFAULT_GRID_TOLERANCE,
) -> dict[str, Any]:
    """Invert the fixed-step American CRR price using bracketed Brent iterations.

    Prices are per underlying unit. Maturity is positive years. Rates, yield
    and volatility are annual decimals. The price must satisfy American
    no-arbitrage bounds. A quote at a bound, especially at immediate exercise,
    does not determine a unique positive volatility. In this case and on a
    failed search the result has a null implied_volatility and an explanation.

    The search starts above the minimum volatility for a valid CRR probability
    and ends by 500% annual volatility, sooner if the refined grid would
    overflow. Convergence requires a price residual within tol and a bracket
    within tol_sigma or an exact root. grid_converged separately tests price
    sensitivity at this volatility. Neither check measures market uncertainty.
    """
    target = _number(option_price, "option_price")
    if target < 0:
        raise ValidationError("option_price must be nonnegative")
    tol = _positive(tol, "tol")
    tol_sigma = _positive(tol_sigma, "tol_sigma")
    limit = _count(max_iterations, "max_iterations", 1, MAX_IV_ITERATIONS)
    c = _contract(
        spot,
        strike,
        time_to_expiry,
        risk_free_rate,
        option_type,
        dividend_yield,
        steps,
        grid_tolerance,
        SIGMA_LOW,
    )
    lower, upper = c.bounds()
    slack = BOUND_TOLERANCE * max(upper, 1.0)
    if target < lower - slack or target > upper + slack:
        raise ValidationError(
            f"option_price={target:g} falls outside the American no-arbitrage "
            f"bounds [{lower:g}, {upper:g}]"
        )
    # u > exp((r-q)dt) > d is strict. Separate the two exponents by
    # enough that their exponentials stay distinct after rounding.
    dt = c.time / c.steps
    if dt == 0.0:
        raise ValidationError("time_to_expiry is too small for this lattice")
    lo = max(
        SIGMA_LOW,
        abs(c.rate - c.carry_yield) * math.sqrt(dt) + 1e-12 / math.sqrt(dt),
    )
    cap = min(SIGMA_HIGH, pricing._max_lattice_volatility(c.spot, c.time, 2 * c.steps))
    bracket = [lo, cap] if lo < cap else []
    common = {
        "option_price": target,
        "lower_bound": lower,
        "upper_bound": upper,
        "at_bound": target - lower <= slack or upper - target <= slack,
        "volatility_bracket": bracket,
    }

    def failed(status, warning, iterations=0, error=None):
        return {
            **common,
            "model": "binomial",
            "status": status,
            "converged": False,
            "volatility": None,
            "implied_volatility": None,
            "iterations": iterations,
            "price_error": error,
            "american_price": None,
            "european_price": None,
            "early_exercise_premium": None,
            "intrinsic_value": c.intrinsic,
            "continuation_value": None,
            "exercise_now": None,
            "delta": None,
            "gamma": None,
            "steps": c.steps,
            "refined_steps": 2 * c.steps,
            "refined_price": None,
            "refinement_change": None,
            "european_reference_price": None,
            "european_lattice_error": None,
            "grid_tolerance": c.grid_tolerance,
            "grid_converged": None,
            "warnings": [warning],
        }

    if common["at_bound"]:
        return failed(
            "at_bound",
            "Price is at an American bound. Immediate exercise or a limiting "
            "payoff can reproduce this price without identifying a unique IV.",
        )
    if not bracket:
        return failed(
            "no_valid_bracket",
            "No numerically valid volatility range for these steps, rates and expiry.",
        )
    quotes: dict[float, pricing._LatticeQuote] = {}

    def residual(vol: float) -> float:
        quote = c.quote(vol)
        quotes[vol] = quote
        diff = quote.price - target
        if diff == 0:
            bracket[:] = [vol, vol]
        elif diff < 0:
            bracket[0] = vol
        else:
            bracket[1] = vol
        return diff

    low_error = residual(lo)
    if low_error >= -slack:
        return failed(
            "below_lattice_floor",
            "Price is at or below the lowest identifiable volatility on this grid. "
            "Increase steps or verify the quote and carry.",
            error=low_error,
        )
    hi = min(cap, max(0.30, 2 * lo))
    high_error = residual(hi)
    while high_error < 0 and hi < cap:
        hi = min(cap, 2 * hi)
        high_error = residual(hi)
    if high_error < 0:
        return failed(
            "above_volatility_cap",
            f"Price exceeds the lattice value at the volatility ceiling {cap:g}.",
            error=high_error,
        )
    if high_error == 0:
        root, used = hi, 0
    else:
        # _brent uses a relative step above unit volatility. Tighten it
        # there to honor the absolute sigma tolerance at every root.
        precision = min(tol_sigma, tol / max(upper, 1.0)) / max(1.0, hi)
        root, used = _brent(
            residual,
            bracket[0],
            hi,
            quotes[bracket[0]].price - target,
            high_error,
            max(precision, math.ulp(hi)),
            max_evaluations=limit,
        )
    result = quotes[root]
    error = result.price - target
    if abs(error) > tol or bracket[1] - bracket[0] > tol_sigma:
        exhausted = used >= limit
        return failed(
            "max_iterations" if exhausted else "precision_limit",
            "IV search stopped before both tolerances were met. Check the "
            "iteration limit, price scale and resolvable precision.",
            used,
            error,
        )
    return {
        **common,
        **c.diagnostics(root, result),
        "status": "ok",
        "converged": True,
        "iterations": used,
        "implied_volatility": root,
        "price_error": error,
    }


__all__ = ["american_implied_volatility", "analyze_american_exercise"]
