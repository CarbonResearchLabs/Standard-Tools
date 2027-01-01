"""Typed entry points for full repricing, signed gamma and mark attribution."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.agent.runtimes._json_safe import ExplainsNulls
from standard_quant_tools.analysis import book_risk

from .models import MAX_OPTION_LINES, MAX_UNDERLYINGS, OptionBookLine


class _RiskLine(OptionBookLine):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Positions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    options: list[_RiskLine] = Field(
        min_length=1,
        max_length=MAX_OPTION_LINES,
        description="European option legs, each with signed contracts and the actual multiplier. Use one currency.",
    )
    spots: dict[str, float] = Field(
        min_length=1,
        max_length=MAX_UNDERLYINGS,
        description="Current positive spot of each underlying held.",
    )
    rates: dict[str, float] | None = Field(
        None,
        max_length=MAX_UNDERLYINGS,
        description="Continuous annual decimal rates by option underlying. Omit for zero rates.",
    )
    dividend_yields: dict[str, float] | None = Field(
        None,
        max_length=MAX_UNDERLYINGS,
        description="Continuous annual decimal yields. Unspecified underlyings use zero.",
    )
    valuation_date: str | None = Field(
        None, description="Opening ISO date for legs using expiry dates (ACT/365F)."
    )


class _HedgedPositions(_Positions):
    underlying_units: dict[str, float] | None = Field(
        None,
        max_length=MAX_UNDERLYINGS,
        description="Signed shares held alongside options.",
    )


class StressOptionBookInput(_HedgedPositions):
    spot_shocks: list[float] = Field(
        default_factory=lambda: [-0.1, 0.0, 0.1],
        min_length=1,
        max_length=book_risk.MAX_SCENARIOS,
        description="Common fractional moves, e.g. -0.10 for a 10% fall.",
    )
    volatility_shifts: list[float] = Field(
        default_factory=lambda: [0.0, 0.05],
        min_length=1,
        max_length=book_risk.MAX_SCENARIOS,
        description="Additive decimal changes, e.g. 0.05 raises annual IV by five volatility points.",
    )
    elapsed_days: list[float] = Field(
        default_factory=lambda: [0.0],
        min_length=1,
        max_length=book_risk.MAX_SCENARIOS,
        description="Calendar days through the first expiry, inclusive. Expiring options cash-settle at intrinsic.",
    )
    cost_per_contract: float = Field(
        0, ge=0, description="Closing cost in currency units per gross live contract."
    )
    stock_cost_bps: float = Field(
        0,
        ge=0,
        le=10000,
        description="Exit cost in basis points of absolute ending stock notional.",
    )


class FindGammaCrossingsInput(_Positions):
    spot_low: float = Field(gt=0, le=1e12, description="Lower spot in the scan.")
    spot_high: float = Field(
        gt=0, le=1e12, description="Upper spot, greater than spot_low."
    )
    n_grid: int = Field(
        201,
        ge=3,
        le=book_risk.MAX_GRID,
        description="Scan resolution before refining sign changes. Smaller intervals resolve closer roots.",
    )


class AttributeOptionPnlInput(_HedgedPositions):
    end_spots: dict[str, float] = Field(
        min_length=1,
        max_length=MAX_UNDERLYINGS,
        description="Ending spot for every held underlying.",
    )
    end_volatilities: list[float] = Field(
        min_length=1,
        max_length=MAX_OPTION_LINES,
        description="One annual decimal IV per option, in input order. Keep opening IV on any leg settling at expiry.",
    )
    elapsed_days: float = Field(
        ge=0, description="Elapsed calendar days through the first expiry, inclusive."
    )
    start_marks: list[float] | None = Field(
        None,
        min_length=1,
        max_length=MAX_OPTION_LINES,
        description="Optional observed per-unit opening prices in option order. Supply with end_marks.",
    )
    end_marks: list[float] | None = Field(
        None,
        min_length=1,
        max_length=MAX_OPTION_LINES,
        description="Observed per-unit ending prices in option order, intrinsic at expiry.",
    )
    transaction_costs: float = Field(
        0.0, ge=0, description="Total costs in book currency, deducted once."
    )


class _Scenario(BaseModel):
    spot_shock: float
    volatility_shift: float
    elapsed_days: float
    expired_lines: int
    option_pnl: float
    stock_pnl: float
    full_pnl: float
    liquidation_cost: float
    net_pnl: float


class StressOptionBookResult(BaseModel):
    base_value: float
    n_options: int
    n_underlyings: int
    scenarios: list[_Scenario]
    worst_index: int = Field(description="Zero-based index of minimum net P&L.")
    best_index: int = Field(description="Zero-based index of maximum net P&L.")
    warnings: list[str]


class _GammaPoint(BaseModel):
    spot: float
    net_gamma: float
    dollar_gamma: float = Field(
        description="Net gamma times spot squared divided by 100."
    )


class FindGammaCrossingsResult(ExplainsNulls):
    null_reasons = {
        "zero_gamma_spot": "No sign change was detected in the bracket. See reason and grid_step.",
        "reason": "At least one crossing was found.",
    }
    underlying: str
    reference_spot: float
    zero_gamma_spot: float | None
    crossing_found: bool
    crossings: list[float]
    n_crossings: int
    net_gamma_at_low: float
    net_gamma_at_high: float
    bracket: list[float]
    n_grid: int
    grid_step: float
    refinement_evaluations: int
    reason: str | None
    profile: list[_GammaPoint] = Field(
        description="Up to 41 samples from the actual search grid, including both endpoints."
    )
    warnings: list[str]


class _Bridge(BaseModel):
    delta_pnl: float = Field(
        description="Opening option delta and signed stock exposure times the spot change."
    )
    gamma_pnl: float
    vega_pnl: float
    theta_pnl: float
    model_pnl: float
    residual_pnl: float = Field(
        description="Full model repricing less the four opening-Greek contributions."
    )
    mark_basis_pnl: float = Field(
        description="Observed less modeled change, zero when marks were omitted."
    )
    gross_pnl: float


class AttributeOptionPnlResult(BaseModel):
    basis: Literal["observed_marks", "model"]
    elapsed_days: float
    expired_lines: int
    totals: _Bridge
    by_underlying: dict[str, _Bridge]
    transaction_costs: float
    net_pnl: float
    warnings: list[str]


def stress_option_book(input_data: StressOptionBookInput) -> StressOptionBookResult:
    return StressOptionBookResult(
        **book_risk.stress_option_book(**input_data.model_dump())
    )


def find_gamma_crossings(
    input_data: FindGammaCrossingsInput,
) -> FindGammaCrossingsResult:
    return FindGammaCrossingsResult(
        **book_risk.find_gamma_crossings(**input_data.model_dump())
    )


def attribute_option_pnl(
    input_data: AttributeOptionPnlInput,
) -> AttributeOptionPnlResult:
    return AttributeOptionPnlResult(
        **book_risk.attribute_option_pnl(**input_data.model_dump())
    )


BOOK_TOOL_DEFS = [
    (
        stress_option_book,
        "Reprice a signed European option and stock book under the Cartesian product "
        "of spot moves, IV shifts and elapsed days, up to 256 scenarios. Report "
        "liquidation costs, cash settlement at first expiry and worst net P&L.",
        StressOptionBookInput,
    ),
    (
        find_gamma_crossings,
        "Scan one underlying for sign changes in net gamma at fixed implied volatility "
        "using signed option positions and multipliers. Return refined roots, the "
        "nearest crossing and a sampled exposure profile. No dealer positions are inferred.",
        FindGammaCrossingsInput,
    ),
    (
        attribute_option_pnl,
        "Reconcile a fixed European option book's P&L by underlying using opening Greeks and full repricing. "
        "Report delta, gamma, vega, theta, residual, optional observed mark differences, "
        "stock hedges and transaction costs.",
        AttributeOptionPnlInput,
    ),
]
