"""Explicit fixed and term-rate schedules with discount and projection risk."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.analysis import rates_derivatives as rates

_DayCount = Literal["ACT/360", "ACT/365F", "ACT/ACT", "30/360"]
_Side = Literal["pay_fixed", "receive_fixed"]
_Rate = Annotated[float, Field(ge=-rates.MAX_ABS_RATE, le=rates.MAX_ABS_RATE)]
_Curve = Annotated[
    dict[str, _Rate], Field(min_length=1, max_length=rates.MAX_CURVE_NODES)
]


class _Terms(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _FixedPeriod(_Terms):
    start_date: str = Field(description="Accrual start, YYYY-MM-DD.")
    end_date: str = Field(description="Accrual end, YYYY-MM-DD.")
    payment_date: str | None = Field(
        None, description="Payment on or after end_date. Omit to pay on end_date."
    )


class _FloatingPeriod(_FixedPeriod):
    reset_date: str | None = Field(
        None, description="Rate reset on or before start_date. Defaults to start_date."
    )
    fixing: _Rate | None = Field(
        None,
        description="Observed annual decimal index rate, excluding spread. Required "
        "for unpaid coupons reset before valuation. A same-day reset projects if omitted.",
    )


class PriceInterestRateSwapInput(_Terms):
    valuation_date: str = Field(
        description="YYYY-MM-DD. Payments on or before this day have settled."
    )
    notional: float = Field(
        gt=0, le=rates.MAX_ABS_AMOUNT, description="Constant principal in one currency."
    )
    direction: _Side
    fixed_rate: _Rate = Field(description="Fixed coupon as an annual decimal.")
    fixed_day_count: _DayCount
    floating_day_count: _DayCount
    fixed_periods: list[_FixedPeriod] = Field(
        min_length=1,
        max_length=rates.MAX_PERIODS,
        description="Ordered, contiguous accruals with all calendar adjustments applied.",
    )
    floating_periods: list[_FloatingPeriod] = Field(
        min_length=1,
        max_length=rates.MAX_PERIODS,
        description="Contiguous simple term-rate coupons. Match the fixed leg's "
        "first start and last end. Intermediate dates may differ.",
    )
    discount_curve: _Curve = Field(
        description="Future YYYY-MM-DD dates mapped to ACT/365F annual continuous "
        "zero rates in decimals. Log-linear discount factors must cover all payments."
    )
    projection_curve: _Curve | None = Field(
        None,
        description="Separate zero curve in the same format, covering projected "
        "accruals. Omit for one shared curve.",
    )
    spread_bps: float = Field(
        0.0,
        ge=-rates.MAX_SPREAD_BPS,
        le=rates.MAX_SPREAD_BPS,
        description="Basis points added to observed and projected floating index rates.",
    )


class _Coupon(_Terms):
    start_date: str
    end_date: str
    payment_date: str
    accrual_factor: float
    rate: float = Field(description="All-in annual decimal coupon rate.")
    amount: float = Field(description="Signed cash payment. Receipts are positive.")
    accrued: float
    discount_factor: float
    pv: float


class _FixedCoupon(_Coupon):
    leg: Literal["fixed"]
    status: Literal["fixed"]


class _FloatingCoupon(_Coupon):
    leg: Literal["floating"]
    status: Literal["reset", "projected"]
    reset_date: str
    index_rate: float = Field(description="Annual decimal rate before the spread.")


_CashFlow = Annotated[_FixedCoupon | _FloatingCoupon, Field(discriminator="leg")]


class _Bucket(_Terms):
    curve: Literal["shared", "discount", "projection"]
    date: str
    zero_rate: float
    dv01: float = Field(
        description="First-order dirty PV change for a 1 bp fall at this node."
    )


class PriceInterestRateSwapResult(_Terms):
    valuation_date: str
    direction: _Side
    notional: float
    fixed_rate: float
    spread_bps: float
    fixed_day_count: _DayCount
    floating_day_count: _DayCount
    curve_mode: Literal["single", "dual"]
    paid_fixed_periods: int
    paid_floating_periods: int
    fixed_leg_pv: float
    floating_leg_pv: float
    dirty_pv: float = Field(description="Signed PV of all unpaid coupons.")
    accrued: float = Field(description="Signed undiscounted accrued interest.")
    clean_pv: float = Field(description="Dirty PV less accrued interest.")
    par_rate: float | None = Field(
        description="Fixed rate for zero dirty PV. Undefined once all fixed payments settle."
    )
    fixed_coupon_pv01: float = Field(
        description="Dirty PV change for a 1 bp increase in the fixed coupon."
    )
    dv01: float = Field(
        description="First-order dirty PV change for a 1 bp fall across all zero curves."
    )
    discount_dv01: float
    projection_dv01: float
    buckets: list[_Bucket]
    cashflows: list[_CashFlow] = Field(
        description="All unpaid coupons, ordered by payment date."
    )
    warnings: list[str]


def price_interest_rate_swap(
    input_data: PriceInterestRateSwapInput,
) -> PriceInterestRateSwapResult:
    return PriceInterestRateSwapResult(
        **rates.price_interest_rate_swap(**input_data.model_dump())
    )


RATES_TOOL_DEFS = [
    (
        price_interest_rate_swap,
        (
            "Price a vanilla fixed versus floating interest rate swap and calculate "
            "its par coupon, clean and dirty PV, signed DV01 and zero-curve bucket risks. "
            "Use explicit dates and known resets. Project remaining simple term rates "
            "from a shared or separate curve. No overnight compounding or calendar adjustments."
        ),
        PriceInterestRateSwapInput,
    )
]
