"""Bounded contract selection and strike-strip measurements."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.analysis import option_financing
from standard_quant_tools.analysis import option_strip as strip
from standard_quant_tools.analysis.option_surface import MAX_DAYS

from .surface_tools import _resolve_chain


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    chain_ref: str = Field(
        min_length=1, description="The option_chain reference from build_option_chain."
    )


class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class _Snapshot(_Output):
    underlying: str
    as_of: str
    n_quotes: int
    excluded_quotes: int
    american_proxies: int
    warnings: list[str]


class ScreenOptionContractsInput(_Input):
    option_type: Literal["call", "put", "both"] = "both"
    min_days: float = Field(
        0.0, ge=0, le=MAX_DAYS, description="Inclusive minimum calendar days remaining."
    )
    max_days: float = Field(
        MAX_DAYS,
        ge=0,
        le=MAX_DAYS,
        description="Inclusive maximum calendar days remaining.",
    )
    min_abs_delta: float = Field(0.0, ge=0)
    max_abs_delta: float | None = Field(None, ge=0)
    target_abs_delta: float = Field(
        0.5, ge=0, description="Rank by distance to this absolute mid-IV delta."
    )
    min_bid: float = Field(
        0.0, ge=0, description="Minimum premium bid per unit of underlying."
    )
    max_relative_spread: float | None = Field(
        None,
        ge=0,
        le=2,
        description="Upper bound on (ask - bid) / midpoint, in decimal units.",
    )
    max_quote_age_seconds: float | None = Field(None, ge=0)
    rank_by: Literal["delta", "spread", "expiry", "freshness"] = Field(
        "delta",
        description="Ascending distance to target delta, relative spread, days remaining or quote age.",
    )
    limit: int = Field(10, ge=1, le=strip._ROW_LIMIT)


class _Contract(_Output):
    contract_id: str
    expiry: str
    days: float
    option_type: Literal["call", "put"]
    strike: float
    multiplier: float
    bid: float
    ask: float
    relative_spread: float
    quote_age_seconds: float
    delta: float
    delta_distance: float
    mid_iv: float


class ScreenOptionContractsResult(_Snapshot):
    rank_by: str
    matched: int
    truncated: bool
    contracts: list[_Contract]


class _SingleExpiry(_Input):
    expiry_days: float | None = Field(
        None,
        gt=0,
        le=MAX_DAYS,
        description="Use the nearest listed expiry in calendar days. Ties choose the earlier one. Omit for the earliest expiry.",
    )


class _ForwardQuote(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    underlying: str = Field(min_length=1)
    expiry: str = Field(description="Exact option expiry with timezone.")
    as_of: str = Field(
        description="When this forward snapshot was known, with timezone."
    )
    bid: float = Field(gt=0, le=1e15)
    ask: float = Field(gt=0, le=1e15)


class _ForwardComparison(_Output):
    bid: float
    ask: float
    as_of: str
    age_seconds: float
    below_bid_pairs: int
    above_ask_pairs: int
    overlapping_pairs: int
    rejected_skew: int
    joint_overlap: bool | None


class AnalyzeOptionFinancingInput(_SingleExpiry):
    forward_quote: _ForwardQuote | None = Field(
        None,
        description="Compare the quoted forward range with synchronized synthetic pairs for this expiry.",
    )
    strike_steps: int = Field(
        1,
        ge=1,
        le=10000,
        description="Number of intervals in the matched strike grid separating box legs.",
    )
    fee_per_contract: float = Field(
        0.0,
        ge=0,
        le=1e12,
        description="Cash fee for each opening contract, in the currency of the option.",
    )
    max_quote_age_seconds: float | None = Field(None, ge=0)
    max_leg_skew_seconds: float | None = Field(
        None,
        ge=0,
        description="Maximum time between the oldest and newest quotes in each pair and box.",
    )
    limit: int = Field(10, ge=1, le=strip._ROW_LIMIT)


class _Box(_Output):
    low_strike: float
    high_strike: float
    low_call: str
    low_put: str
    high_call: str
    high_put: str
    max_leg_skew_seconds: float
    payoff: float
    debit: float
    credit: float
    lending_rate: float
    borrowing_rate: float
    spread_bps: float


class AnalyzeOptionFinancingResult(_Snapshot):
    expiry: str
    expiry_days: float
    exercise_style: str
    multiplier: float
    risk_free_rate: float
    fee_per_contract: float
    model_forward: float
    forward_lower: float
    forward_upper: float
    common_forward: bool
    model_outside_pairs: int
    forward_comparison: _ForwardComparison | None
    paired_strikes: int
    unpaired_quotes: int
    rejected_pair_skew: int
    rejected_box_skew: int
    nonpositive_boxes: int
    matched_boxes: int
    truncated: bool
    boxes: list[_Box]


class AnalyzeImpliedDistributionInput(_SingleExpiry):
    threshold: float | None = Field(
        None,
        gt=0,
        description="Underlying price within the observed strike range. Defaults to the forward.",
    )


class _Knot(_Output):
    strike: float
    left_spread_probability: float
    right_spread_probability: float
    linear_mass: float = Field(
        description="Interior mass under linear interpolation of the undiscounted calls."
    )


class _Slice(_Output):
    expiry: str
    expiry_days: float
    forward: float
    n_strikes: int
    duplicate_side_quotes: int
    paired_strikes: int
    itm_fallbacks: int
    verticals_checked: int
    vertical_violations: int
    butterflies_checked: int
    butterfly_violations: int


class AnalyzeImpliedDistributionResult(_Snapshot, _Slice):
    lowest_strike: float
    highest_strike: float
    threshold: float
    probability_above_lower: float
    probability_above_upper: float
    unresolved_left: float
    unresolved_right: float
    interior_mass: float
    knots: list[_Knot] = Field(
        description="At most 50 interior knots. The mass totals use all strikes."
    )
    truncated: bool


class EstimateImpliedVarianceInput(_Input):
    tenor_days: float = Field(
        30.0,
        gt=0,
        le=MAX_DAYS,
        description="ACT/365F horizon within the quoted expiries. Interpolation uses total variance.",
    )


class _Expiry(_Slice):
    max_log_strike_gap: float
    forward_interpolated: bool
    put_contribution: float
    call_contribution: float
    total_variance: float


class EstimateImpliedVarianceResult(_Snapshot):
    tenor_days: float
    lower_strike_ratio: float
    upper_strike_ratio: float
    far_weight: float
    total_variance: float
    annualized_variance: float
    implied_volatility: float
    expiries: list[_Expiry]


def _calculate(function, args: _Input):
    return function(
        _resolve_chain(args.chain_ref), **args.model_dump(exclude={"chain_ref"})
    )


def screen_option_contracts(
    input_data: ScreenOptionContractsInput,
) -> ScreenOptionContractsResult:
    return ScreenOptionContractsResult(
        **_calculate(strip.screen_option_contracts, input_data)
    )


def analyze_implied_distribution(
    input_data: AnalyzeImpliedDistributionInput,
) -> AnalyzeImpliedDistributionResult:
    return AnalyzeImpliedDistributionResult(
        **_calculate(strip.analyze_implied_distribution, input_data)
    )


def estimate_implied_variance(
    input_data: EstimateImpliedVarianceInput,
) -> EstimateImpliedVarianceResult:
    return EstimateImpliedVarianceResult(
        **_calculate(strip.estimate_implied_variance, input_data)
    )


def analyze_option_financing(
    input_data: AnalyzeOptionFinancingInput,
) -> AnalyzeOptionFinancingResult:
    return AnalyzeOptionFinancingResult(
        **_calculate(option_financing.analyze_option_financing, input_data)
    )


STRIP_TOOL_DEFS = [
    (
        analyze_option_financing,
        "Estimate same-expiry forward bounds and four-leg box financing rates from paired call and put bids and asks. "
        "Compare a quoted forward range and account for fees, multiplier, timing and strike spacing. The fixed payoff assumes European exercise and matching deliverables.",
        AnalyzeOptionFinancingInput,
    ),
    (
        screen_option_contracts,
        "Filter a published option chain by side, calendar maturity, absolute delta, minimum bid, "
        "quote age and spread. Rank the matching contracts with deterministic tie breaks. "
        "Quote age and spread are liquidity proxies and do not guarantee execution.",
        ScreenOptionContractsInput,
    ),
    (
        analyze_implied_distribution,
        "Bound the risk-neutral probability of finishing above a threshold at one observed expiry "
        "using European call spreads. Check monotonicity and convexity, report interior mass under "
        "linear interpolation and leave both tails unresolved.",
        AnalyzeImpliedDistributionInput,
    ),
    (
        estimate_implied_variance,
        "Estimate implied variance by integrating out-of-the-money premiums on the common "
        "strike-to-forward range of the bracketing expiries. Report the contribution from each "
        "wing, strike gaps and truncation. This uses the strip of quoted prices without fitting a smile.",
        EstimateImpliedVarianceInput,
    ),
]
