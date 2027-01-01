"""Typed interface to the per-underlying integer hedge planner."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.analysis import option_hedging as hedge

from .book_tools import _HedgedPositions
from .models import MAX_UNDERLYINGS


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Hedge(_Record):
    name: str = Field(min_length=1, description="Unique order label.")
    underlying: str = Field(
        min_length=1, description="An underlying already held in the book."
    )
    option_type: Literal["call", "put"] | None = Field(
        None,
        description="Omit all option terms to trade shares. Options require strike, volatility, multiplier and one expiry.",
    )
    strike: float | None = Field(None, gt=0, le=1e12)
    volatility: float | None = Field(
        None, gt=0, le=100, description="Annualized implied volatility as a decimal."
    )
    multiplier: float | None = Field(
        None, gt=0, description="Actual underlying units per option contract."
    )
    time_to_expiry: float | None = Field(
        None, gt=0, le=100, description="Years to expiry, or supply expiry."
    )
    expiry: str | None = Field(
        None, description="ISO date measured from valuation_date on ACT/365F."
    )
    lot_size: int = Field(
        1, ge=1, le=hedge.MAX_LOTS, description="Shares or contracts per lot."
    )
    max_buy_lots: int = Field(
        0,
        ge=0,
        le=hedge.MAX_LOTS,
        description="Maximum lots to buy. Set at least one order limit above zero.",
    )
    max_sell_lots: int = Field(
        0,
        ge=0,
        le=hedge.MAX_LOTS,
        description="Maximum lots to sell, including any allowed shorts.",
    )
    cost_per_unit: float = Field(
        0.0, ge=0, description="Cost per share or per option contract."
    )
    cost_bps: float = Field(
        0.0,
        ge=0,
        le=10000,
        description="Additional cost in basis points of absolute trade value, using option premiums for contracts.",
    )


class PlanOptionHedgeInput(_HedgedPositions):
    hedges: list[_Hedge] = Field(
        min_length=1,
        max_length=hedge.MAX_HEDGES,
        description="One candidate per tradeable instrument. Buy and sell limits constrain new lots.",
    )
    targets: dict[str, dict[str, float]] | None = Field(
        None,
        max_length=MAX_UNDERLYINGS,
        description="Desired post-trade Greeks by underlying, default zero. Delta in units and dollars is converted at spot.",
    )
    weights: dict[str, float] | None = Field(
        None,
        max_length=len(hedge.GREEKS),
        description="Nonnegative weights for absolute deviations in "
        + ", ".join(hedge.GREEKS)
        + ". Default dollar_delta 0.01, dollar_gamma 0.005 and dollar_vega 1. Supplying weights sets omitted weights to zero.",
    )
    cost_weight: float = Field(
        1.0,
        ge=0,
        description="Multiply total estimated trading costs by this penalty in the objective.",
    )
    max_cost: float | None = Field(
        None, ge=0, description="Maximum total trading costs, in the book currency."
    )
    max_gross_notional: float | None = Field(
        None,
        ge=0,
        description="Cap on total absolute spot notional traded. Options use spot times contracts times multiplier.",
    )


class _Order(_Record):
    name: str
    underlying: str
    instrument: Literal["stock", "call", "put"]
    lots: int
    quantity: int = Field(
        description="Signed shares or contracts. Positive buys and negative sells."
    )
    unit_price: float = Field(
        description="Model price per share or per contract including its multiplier."
    )
    gross_notional: float
    signed_value: float
    estimated_cost: float
    at_limit: bool


class _Exposure(_Record):
    underlying: str
    before: dict[str, float]
    target: dict[str, float]
    after: dict[str, float]
    residual: dict[str, float] = Field(
        description="Post-trade exposure less target, including zero-weight Greeks."
    )


class PlanOptionHedgeResult(_Record):
    trades: list[_Order]
    by_underlying: list[_Exposure]
    weights: dict[str, float]
    risk_before: float
    risk_after: float
    objective_before: float
    objective_after: float
    estimated_cost: float
    gross_notional: float
    signed_value: float
    net_cash_required: float = Field(
        description="Signed premium and share value plus estimated costs. Negative means net proceeds."
    )
    solver: str
    exhaustive: bool = Field(
        description="True only when every integer combination was enumerated."
    )
    warnings: list[str]


def plan_option_hedge(input_data: PlanOptionHedgeInput) -> PlanOptionHedgeResult:
    return PlanOptionHedgeResult(**hedge.plan_option_hedge(**input_data.model_dump()))


HEDGE_TOOL_DEFS = [
    (
        plan_option_hedge,
        "Size integer lots of shares and European options to hedge a book under trading-cost and gross-notional limits. "
        "Score absolute Greek deviations separately for each underlying, plus a trading-cost penalty. "
        "Returns signed orders, cash required and residual exposures. Large searches may miss a better combination.",
        PlanOptionHedgeInput,
    ),
]
