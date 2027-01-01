"""Value a vanilla single-currency term-rate swap against supplied zero curves.

Both legs use explicit, already adjusted dates. Each floating coupon fixes
once, in advance, on the simple rate for its accrual interval. The notional
is constant and never exchanged. Overnight compounding, optionality and
amortization need other cash flow models.

Write L(t) = -log D(t) for the integrated zero rate. Linear interpolation
of L is log-linear interpolation of discount factors. For any requested
date only two curve nodes can have nonzero derivatives. Discounting and
forward projection pass their sensitivities back through those same two
weights, so the full bucket report costs one pass through the coupons.
"""

from __future__ import annotations

import datetime as dt
import math
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any, Literal

from standard_quant_tools._cash_bounds import MAX_ABS_AMOUNT, MAX_ABS_RATE
from standard_quant_tools.delta_one.daycount import CONVENTIONS, year_fraction
from standard_quant_tools.error import ValidationError

__all__ = ["price_interest_rate_swap"]

MAX_PERIODS = 600
MAX_CURVE_NODES = 512
MAX_SPREAD_BPS = MAX_ABS_RATE * 10_000
_BP = 1e-4
_Date = str | dt.date
_Schedule = Sequence[Mapping[str, Any]]
_Rates = Mapping[_Date, float]
_PERIOD_KEYS = frozenset({"start_date", "end_date", "payment_date"})
_FLOATING_KEYS = _PERIOD_KEYS | {"reset_date", "fixing"}


def _date(value: Any, field: str) -> dt.date:
    """Use exactly one calendar date, with no implicit timezone conversion."""
    if isinstance(value, dt.date) and not isinstance(value, dt.datetime):
        day = value
    else:
        try:
            day = dt.date.fromisoformat(value)
        except (TypeError, ValueError):
            raise ValidationError(
                f"{field} must be a date in YYYY-MM-DD form."
            ) from None
        if day.isoformat() != value:
            raise ValidationError(f"{field} must be a date in YYYY-MM-DD form.")
    # ACT/ACT splits at January 1 of the next year.
    if day.year == dt.MAXYEAR:
        raise ValidationError(f"{field} must be before year {dt.MAXYEAR}.")
    return day


def _number(value: Any, field: str, bound: float = MAX_ABS_RATE) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not -bound <= value <= bound
    ):
        raise ValidationError(f"{field} must be finite and in [{-bound:g}, {bound:g}].")
    return float(value)


@dataclass(frozen=True, slots=True)
class _Point:
    integrated_rate: float
    # Partial derivatives of L with respect to the node zero rates.
    weights: tuple[tuple[int, float], ...]


class _Curve:
    """An ACT/365F continuous zero curve with an implicit D(valuation) = 1."""

    def __init__(self, rates: _Rates, valuation: dt.date, name: str):
        if not isinstance(rates, Mapping) or not 1 <= len(rates) <= MAX_CURVE_NODES:
            raise ValidationError(
                f"{name} needs 1 to {MAX_CURVE_NODES} dated zero rates."
            )
        points = {}
        for date, rate in rates.items():
            day = _date(date, f"{name} key")
            if day <= valuation:
                raise ValidationError(f"{name} nodes must follow valuation_date.")
            if day in points:
                raise ValidationError(f"{name} repeats the date {day}.")
            points[day] = _number(rate, f"{name}[{day}]")
        self.name = name
        self.dates = sorted(points)
        self.rates = [points[d] for d in self.dates]
        self.valuation = valuation
        self.cache = {valuation: _Point(0.0, ())}
        for i, date in enumerate(self.dates):
            years = year_fraction(valuation, date, convention="ACT/365F")
            integrated = self.rates[i] * years
            # A projected coupon can involve three log factors. Keep their
            # product and its derivatives representable even at large size.
            if abs(integrated) > 200:
                raise ValidationError(
                    f"{name}[{date}] exceeds the supported log discount range of ±200."
                )
            self.cache[date] = _Point(integrated, ((i, years),))

    def at(self, day: dt.date) -> _Point:
        cached = self.cache.get(day)
        if cached is not None:
            return cached
        right = bisect_left(self.dates, day)
        if right == len(self.dates) or day < self.valuation:
            raise ValidationError(
                f"{self.name} must cover {day}. No extrapolation beyond "
                f"{self.valuation} through {self.dates[-1]}."
            )
        start = self.dates[right - 1] if right else self.valuation
        end = self.dates[right]
        left_point = self.cache[start]
        right_point = self.cache[end]
        w = (day - start).days / (end - start).days
        weights = tuple((i, (1.0 - w) * t) for i, t in left_point.weights) + (
            (right, w * right_point.weights[0][1]),
        )
        point = _Point(
            (1.0 - w) * left_point.integrated_rate + w * right_point.integrated_rate,
            weights,
        )
        self.cache[day] = point
        return point


class _Sensitivity:
    """Accumulate signed PV changes for a one-basis-point fall in zero rates."""

    def __init__(self, curve: _Curve):
        self.curve = curve
        self.contributions: list[list[float]] = [[] for _ in curve.dates]

    def add(self, point: _Point, negative_derivative: float) -> None:
        for i, weight in point.weights:
            self.contributions[i].append(negative_derivative * weight * _BP)

    def total(self) -> float:
        return math.fsum(x for terms in self.contributions for x in terms)

    def rows(self, role: str, shared: _Sensitivity | None = None) -> list[dict]:
        rows = []
        for i, terms in enumerate(self.contributions):
            combined = terms if shared is None else terms + shared.contributions[i]
            rows.append(
                {
                    "curve": role,
                    "date": self.curve.dates[i].isoformat(),
                    "zero_rate": self.curve.rates[i],
                    "dv01": math.fsum(combined),
                }
            )
        return rows


@dataclass(frozen=True, slots=True)
class _Period:
    start: dt.date
    end: dt.date
    payment: dt.date
    factor: float
    reset: dt.date | None
    fixing: float | None


def _schedule(
    periods: _Schedule, leg: str, day_count: str, valuation: dt.date
) -> list[_Period]:
    field = f"{leg}_periods"
    if (
        not isinstance(periods, Sequence)
        or isinstance(periods, (str, bytes))
        or not 1 <= len(periods) <= MAX_PERIODS
    ):
        raise ValidationError(f"{field} needs 1 to {MAX_PERIODS} periods.")
    if not isinstance(day_count, str) or day_count not in CONVENTIONS:
        raise ValidationError(f"{leg}_day_count must be one of {sorted(CONVENTIONS)}.")
    floating = leg == "floating"
    keys = _FLOATING_KEYS if floating else _PERIOD_KEYS
    schedule: list[_Period] = []
    for i, p in enumerate(periods):
        label = f"{field}[{i}]"
        if not isinstance(p, Mapping):
            raise ValidationError(f"{label} must be a mapping of period terms.")
        if any(key not in keys for key in p):
            raise ValidationError(f"{label} takes only {sorted(keys)}.")
        start = _date(p.get("start_date"), f"{label}.start_date")
        end = _date(p.get("end_date"), f"{label}.end_date")
        payment = (
            end
            if p.get("payment_date") is None
            else _date(p["payment_date"], f"{label}.payment_date")
        )
        if not start < end <= payment:
            raise ValidationError(
                f"{label} needs start_date < end_date <= payment_date."
            )
        if schedule and schedule[-1].end != start:
            raise ValidationError(f"{field} must be ordered and contiguous at {label}.")
        if schedule and schedule[-1].payment > payment:
            raise ValidationError(f"{field} payment dates must be nondecreasing.")
        factor = year_fraction(start, end, convention=day_count)
        if factor <= 0:
            raise ValidationError(f"{label} has no positive accrual under {day_count}.")
        reset = fixing = None
        if floating:
            reset = (
                start
                if p.get("reset_date") is None
                else _date(p["reset_date"], f"{label}.reset_date")
            )
            if reset > start:
                raise ValidationError(f"{label}.reset_date cannot follow start_date.")
            if p.get("fixing") is not None:
                if reset > valuation:
                    raise ValidationError(f"{label} supplies a future fixing.")
                fixing = _number(p["fixing"], f"{label}.fixing")
            elif reset < valuation < payment:
                raise ValidationError(
                    f"{label} needs a fixing for its past reset on {reset}. "
                    "The coupon is still unpaid."
                )
        schedule.append(_Period(start, end, payment, factor, reset, fixing))
    return schedule


def _accrued(
    period: _Period, valuation: dt.date, convention: str, amount: float
) -> float:
    if valuation <= period.start:
        return 0.0
    if valuation >= period.end:
        return amount
    elapsed = year_fraction(period.start, valuation, convention=convention)
    return amount * (elapsed / period.factor)


def price_interest_rate_swap(
    *,
    valuation_date: _Date,
    notional: float,
    fixed_rate: float,
    direction: Literal["pay_fixed", "receive_fixed"],
    fixed_day_count: str,
    floating_day_count: str,
    fixed_periods: _Schedule,
    floating_periods: _Schedule,
    discount_curve: _Rates,
    projection_curve: _Rates | None = None,
    spread_bps: float = 0.0,
) -> dict[str, Any]:
    """Value remaining fixed and simple floating coupons on a constant notional.

    Supply each leg as ordered contiguous periods with start_date and
    end_date. Optional payment_date defaults to end_date. On the floating
    leg reset_date defaults to start_date. A past reset needs a fixing
    (annual decimal excluding spread) until payment. At a reset on the
    valuation date a supplied fixing is used, otherwise the rate is projected.
    Payments through valuation_date are already settled.

    Curve keys are future dates. Values are annual continuous zero rates
    under ACT/365F. Discount factors interpolate log-linearly from one at
    valuation and never extrapolate. Omit projection_curve to share the
    discount curve. All dates are calendar dates with adjustments supplied
    by the caller. Rates are decimals except spread_bps.

    Receipts are positive. Clean PV subtracts signed undiscounted accrued
    interest from dirty PV. Par is the fixed coupon that zeros dirty PV on
    remaining cash flows. fixed_coupon_pv01 measures a 1 bp higher coupon.
    Curve DV01 is the first-order dirty PV change for a 1 bp fall in the
    supplied zero rates. In single-curve mode each bucket includes both
    discounting and projection. Historical fixings never move with a curve.
    """
    valuation = _date(valuation_date, "valuation_date")
    size = _number(notional, "notional", MAX_ABS_AMOUNT)
    if size <= 0:
        raise ValidationError("notional must be positive. Use direction for the side.")
    coupon = _number(fixed_rate, "fixed_rate")
    spread_bps = _number(spread_bps, "spread_bps", MAX_SPREAD_BPS)
    spread = spread_bps * _BP
    if not isinstance(direction, str) or direction not in (
        "pay_fixed",
        "receive_fixed",
    ):
        raise ValidationError("direction must be pay_fixed or receive_fixed.")
    fixed = _schedule(fixed_periods, "fixed", fixed_day_count, valuation)
    floating = _schedule(floating_periods, "floating", floating_day_count, valuation)
    if fixed[0].start != floating[0].start or fixed[-1].end != floating[-1].end:
        raise ValidationError("Both legs must share an accrual start and maturity.")

    discount = _Curve(discount_curve, valuation, "discount_curve")
    projection = (
        discount
        if projection_curve is None
        else _Curve(projection_curve, valuation, "projection_curve")
    )
    discount_risk = _Sensitivity(discount)
    projection_risk = _Sensitivity(projection)
    warnings = []
    flows = []
    fixed_size = size if direction == "receive_fixed" else -size
    annuity = []
    projected_or_reset = []
    paid = {"fixed": 0, "floating": 0}
    same_day = False
    for leg, periods, convention, signed in (
        ("fixed", fixed, fixed_day_count, fixed_size),
        ("floating", floating, floating_day_count, -fixed_size),
    ):
        for period in periods:
            if period.payment <= valuation:
                paid[leg] += 1
                continue
            payment = discount.at(period.payment)
            df = math.exp(-payment.integrated_rate)
            extra = {}
            if period.reset is None:
                status = "fixed"
                rate = coupon
                annuity.append(period.factor * df)
            else:
                if period.fixing is not None:
                    status = "reset"
                    index_rate = period.fixing
                else:
                    status = "projected"
                    same_day |= period.reset == valuation
                    start = projection.at(period.start)
                    end = projection.at(period.end)
                    # Simple forward = (D(start)/D(end) - 1) / accrual.
                    change = end.integrated_rate - start.integrated_rate
                    index_rate = math.expm1(change) / period.factor
                    slope = signed * df * math.exp(change)
                    projection_risk.add(start, slope)
                    projection_risk.add(end, -slope)
                rate = index_rate + spread
                projected_or_reset.append(rate * period.factor * df)
                extra = {
                    "reset_date": period.reset.isoformat(),
                    "index_rate": index_rate,
                }
            amount = signed * period.factor * rate
            pv = amount * df
            discount_risk.add(payment, pv)
            flows.append(
                {
                    "leg": leg,
                    "status": status,
                    "start_date": period.start.isoformat(),
                    "end_date": period.end.isoformat(),
                    "payment_date": period.payment.isoformat(),
                    "accrual_factor": period.factor,
                    "rate": rate,
                    "amount": amount,
                    "accrued": _accrued(period, valuation, convention, amount),
                    "discount_factor": df,
                    "pv": pv,
                    **extra,
                }
            )

    if same_day:
        warnings.append(
            "A reset on valuation_date has no fixing. Its rate is projected."
        )
    annuity_pv = math.fsum(annuity)
    par = None
    if annuity_pv:
        par = math.fsum(projected_or_reset) / annuity_pv
        if not math.isfinite(par):
            raise ValidationError("The par rate exceeds the supported numeric range.")
    else:
        warnings.append("Par rate is undefined. All fixed payments have settled.")

    flows.sort(key=lambda row: row["payment_date"])
    dirty = math.fsum(row["pv"] for row in flows)
    accrued = math.fsum(row["accrued"] for row in flows)
    if projection is discount:
        buckets = discount_risk.rows("shared", projection_risk)
    else:
        buckets = discount_risk.rows("discount") + projection_risk.rows("projection")
    return {
        "valuation_date": valuation.isoformat(),
        "direction": direction,
        "notional": size,
        "fixed_rate": coupon,
        "spread_bps": spread_bps,
        "fixed_day_count": fixed_day_count,
        "floating_day_count": floating_day_count,
        "curve_mode": "single" if projection is discount else "dual",
        "paid_fixed_periods": paid["fixed"],
        "paid_floating_periods": paid["floating"],
        "fixed_leg_pv": math.fsum(row["pv"] for row in flows if row["leg"] == "fixed"),
        "floating_leg_pv": math.fsum(
            row["pv"] for row in flows if row["leg"] == "floating"
        ),
        "dirty_pv": dirty,
        "accrued": accrued,
        "clean_pv": dirty - accrued,
        "par_rate": par,
        "fixed_coupon_pv01": fixed_size * annuity_pv * _BP,
        "dv01": math.fsum(row["dv01"] for row in buckets),
        "discount_dv01": discount_risk.total(),
        "projection_dv01": projection_risk.total(),
        "buckets": buckets,
        "cashflows": flows,
        "warnings": warnings,
    }
