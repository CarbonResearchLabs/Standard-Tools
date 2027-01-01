"""Single-contract American exercise diagnostics and implied volatility."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.analysis import exercise
from standard_quant_tools.analysis.pricing import DEFAULT_BINOMIAL_STEPS

from .models import _OptionTerms


class _AmericanContract(_OptionTerms):
    steps: int = Field(
        DEFAULT_BINOMIAL_STEPS,
        ge=10,
        le=exercise.MAX_EXERCISE_STEPS,
        description="CRR steps. A separate check doubles this count at the same volatility.",
    )
    grid_tolerance: float = Field(
        exercise.DEFAULT_GRID_TOLERANCE,
        gt=0,
        description="Absolute tolerance, in price units, for both grid diagnostics.",
    )


class AnalyzeAmericanExerciseInput(_AmericanContract):
    volatility: float = Field(
        gt=0, le=100, description="Annual decimal volatility. Use 0.20 for 20%."
    )


class AmericanImpliedVolatilityInput(_AmericanContract):
    option_price: float = Field(
        ge=0, description="Observed American premium per unit of underlying."
    )
    tol: float = Field(1e-6, gt=0, description="Absolute repricing tolerance.")
    tol_sigma: float = Field(
        1e-8, gt=0, description="Absolute search tolerance in decimal volatility."
    )
    max_iterations: int = Field(
        64, ge=1, le=exercise.MAX_IV_ITERATIONS, description="Brent iteration limit."
    )


class _ExerciseResult(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model: Literal["binomial"]
    status: str
    converged: bool
    steps: int
    refined_steps: int
    intrinsic_value: float
    grid_tolerance: float
    warnings: list[str]


class AnalyzeAmericanExerciseResult(_ExerciseResult):
    """The requested tree, its European control and a second tree at twice the steps."""

    volatility: float
    american_price: float
    european_price: float
    early_exercise_premium: float
    continuation_value: float
    exercise_now: bool
    delta: float
    gamma: float
    refined_price: float
    refinement_change: float
    european_reference_price: float
    european_lattice_error: float
    grid_converged: bool


class AmericanImpliedVolatilityResult(_ExerciseResult):
    """Converged describes IV inversion. Grid sensitivity is reported independently."""

    option_price: float
    lower_bound: float
    upper_bound: float
    at_bound: bool
    volatility_bracket: list[float]
    iterations: int
    implied_volatility: float | None
    price_error: float | None
    volatility: float | None
    american_price: float | None
    european_price: float | None
    early_exercise_premium: float | None
    continuation_value: float | None
    exercise_now: bool | None
    delta: float | None
    gamma: float | None
    refined_price: float | None
    refinement_change: float | None
    european_reference_price: float | None
    european_lattice_error: float | None
    grid_converged: bool | None


def analyze_american_exercise(
    input_data: AnalyzeAmericanExerciseInput,
) -> AnalyzeAmericanExerciseResult:
    return AnalyzeAmericanExerciseResult(
        **exercise.analyze_american_exercise(**input_data.model_dump())
    )


def american_implied_volatility(
    input_data: AmericanImpliedVolatilityInput,
) -> AmericanImpliedVolatilityResult:
    return AmericanImpliedVolatilityResult(
        **exercise.american_implied_volatility(**input_data.model_dump())
    )


EXERCISE_TOOL_DEFS = [
    (
        analyze_american_exercise,
        (
            "Price one American call or put at a supplied volatility. Compare immediate "
            "exercise with continuation and measure the early-exercise premium on matched "
            "CRR trees. Check grid sensitivity by doubling steps and comparing the European "
            "tree with Black-Scholes. Uses a continuous dividend yield."
        ),
        AnalyzeAmericanExerciseInput,
    ),
    (
        american_implied_volatility,
        (
            "Infer annual decimal volatility from an American option premium on a fixed "
            "CRR tree with continuous yield. Report repricing error, early-exercise "
            "premium and separate grid checks. Returns null IV at exercise bounds or "
            "when no reliable root is available within the 500% search ceiling."
        ),
        AmericanImpliedVolatilityInput,
    ),
]
