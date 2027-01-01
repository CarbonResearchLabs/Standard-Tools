"""Sampling controls for path-dependent option pricing."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.agent.models import Seed
from standard_quant_tools.analysis import option_paths

from .models import _OptionTerms


class PricePathDependentOptionInput(_OptionTerms):
    payoff: option_paths.PathPayoff = Field(
        description="Fixed-strike Asian, lookback or discretely monitored barrier. No rebate."
    )
    volatility: float = Field(
        ge=1e-8, le=100, description="Annual lognormal volatility as a decimal."
    )
    observations: int | list[float] = Field(
        12,
        description="1 to 4096 equal intervals or increasing positive year fractions ending exactly at expiry. Asian fixings exclude spot. Barriers and extrema include spot.",
    )
    barrier: float | None = Field(
        None,
        gt=0,
        le=1e12,
        description="Absolute price level, required only for knock-in or knock-out options. Touch counts.",
    )
    pairs: int = Field(
        16_384,
        ge=2,
        le=option_paths._MAX_PAIRS,
        description="Independent antithetic pairs. Pairs times observation count may not exceed 32 million.",
    )
    seed: Seed = Field(
        0, description="Random seed shared by the base and both delta bumps."
    )


class PricePathDependentOptionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    payoff: option_paths.PathPayoff
    option_type: str
    observations: int
    pairs: int
    paths: int
    seed: int
    price: float
    standard_error: float
    confidence_95: list[float] = Field(
        description="Normal approximation for simulation uncertainty. Excludes model error."
    )
    delta: float
    delta_standard_error: float
    spot_bump_fraction: float
    positive_payoff_fraction: float
    barrier_hit_fraction: float | None
    geometric_price: float | None
    raw_price: float
    raw_standard_error: float
    control_variate: bool
    warnings: list[str]


def price_path_dependent_option(
    input_data: PricePathDependentOptionInput,
) -> PricePathDependentOptionResult:
    return PricePathDependentOptionResult(
        **option_paths.price_path_dependent_option(**input_data.model_dump())
    )


PATH_TOOL_DEFS = [
    (
        price_path_dependent_option,
        "Price a discrete Asian, fixed-strike lookback or barrier option under lognormal dynamics with constant rates. "
        "Return a common-shock delta and paired sampling errors. Arithmetic Asians use the geometric option as a control variate. "
        "Only future observations are supported.",
        PricePathDependentOptionInput,
    )
]
