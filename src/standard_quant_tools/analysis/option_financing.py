"""Same-expiry synthetic forwards and box funding at displayed bid and ask."""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from .option_strip import _check_limit, _contract_quotes, _control, _nearest_day
from .option_surface import _clock


def _above(left, right):
    # Equality, including a last-bit difference from discounting, is a touch.
    scale = np.maximum(1.0, np.maximum(np.abs(left), np.abs(right)))
    return left - right > 1e-12 * scale


def _compare_forward(quote, info, expiry, age_cap, skew, lo, hi, bids, asks, warnings):
    """Compare a known two-sided quote only with time-aligned synthetic pairs."""
    if quote is None:
        return None
    fields = {"underlying", "expiry", "as_of", "bid", "ask"}
    if not isinstance(quote, Mapping) or set(quote) != fields:
        raise ValidationError(
            "forward_quote needs underlying, expiry, as_of, bid and ask."
        )
    if (
        not isinstance(quote["underlying"], str)
        or quote["underlying"] != info["underlying"]
    ):
        raise ValidationError("forward_quote must match the chain underlying.")
    stamp, maturity = _clock(
        pd.Series([quote["as_of"], quote["expiry"]], name="forward_quote", dtype=object)
    )
    if maturity != pd.Timestamp(expiry):
        raise ValidationError(
            "forward_quote expiry must match the chosen option expiry."
        )
    age = (pd.Timestamp(info["as_of"]).value - stamp.value) / 1e9
    if age < 0 or age > age_cap:
        raise ValidationError(
            "forward_quote must be known at the cutoff and within the age limit."
        )
    bid, ask = (
        _control(quote[key], "forward_quote." + key, high=1e15)
        for key in ("bid", "ask")
    )
    if not 0 < bid <= ask:
        raise ValidationError("forward_quote requires 0 < bid <= ask.")
    usable = np.maximum(hi, age) - np.minimum(lo, age) <= skew
    count = int(usable.sum())
    below = int(np.count_nonzero(usable & _above(bid, asks)))
    above = int(np.count_nonzero(usable & _above(bids, ask)))
    joint = None
    if count:
        lower = max(bid, float(bids[usable].max()))
        upper = min(ask, float(asks[usable].min()))
        joint = not _above(lower, upper)
    else:
        warnings.append(
            "No synthetic pair passed the skew limit against the forward quote."
        )
    return dict(
        bid=bid,
        ask=ask,
        as_of=stamp.isoformat(),
        age_seconds=age,
        below_bid_pairs=below,
        above_ask_pairs=above,
        overlapping_pairs=count - below - above,
        rejected_skew=len(lo) - count,
        joint_overlap=joint,
    )


def analyze_option_financing(
    chain: pd.DataFrame,
    *,
    expiry_days: float | None = None,
    strike_steps: int = 1,
    fee_per_contract: float = 0.0,
    forward_quote: Mapping[str, Any] | None = None,
    max_quote_age_seconds: float | None = None,
    max_leg_skew_seconds: float | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Infer bid/ask forward intervals and continuously compounded box rates.

    Pair each call with its put at the same strike. Boxes span strike_steps
    adjacent intervals of the matched grid. Compare only one exercise style,
    multiplier and settlement convention at a time. A box pays its width at
    expiry only for European exercise and matched deliverables. All premiums
    are per unit. Each of the four opening trades incurs the stated fee.
    An optional forward_quote has underlying, expiry, as_of, bid and ask.
    Use the time the two-sided snapshot became known. A skew rejection
    against the forward affects only that comparison, never the box sample.
    """
    from standard_quant_tools.modeling.derivative_variance import _numbers

    _check_limit(limit)
    if (
        isinstance(strike_steps, bool)
        or not isinstance(strike_steps, Integral)
        or not 1 <= strike_steps <= 10000
    ):
        raise ValidationError("strike_steps must be an integer from 1 to 10000.")
    gap = int(strike_steps)
    fee = _control(fee_per_contract, "fee_per_contract", high=1e12)
    age_cap = (
        math.inf
        if max_quote_age_seconds is None
        else _control(max_quote_age_seconds, "max_quote_age_seconds")
    )
    skew = (
        math.inf
        if max_leg_skew_seconds is None
        else _control(max_leg_skew_seconds, "max_leg_skew_seconds")
    )
    data, info, warnings = _contract_quotes(chain)
    for field in ("risk_free_rate", "exercise_style", "quote_time"):
        if field not in data:
            raise ValidationError(f"Missing option chain field {field}.")
    _numbers(data, "risk_free_rate")
    days = _nearest_day(data, expiry_days, warnings)
    part = data.loc[data.days.eq(days)]
    years = days / 365.0
    expiry = part.expiry.iloc[0].isoformat()
    rate = float(part.risk_free_rate.iloc[0])
    if part.risk_free_rate.nunique() != 1 or abs(rate * years) > 100:
        raise ValidationError("Use one supported risk-free rate at the chosen expiry.")
    ages = (pd.Timestamp(info["as_of"]) - part.quote_time).dt.total_seconds()
    if not np.allclose(ages, part.quote_age_seconds, rtol=1e-10, atol=1e-9):
        raise ValidationError("quote_age_seconds is inconsistent with quote_time.")
    part = part.loc[ages <= age_cap]
    if part.empty:
        raise ValidationError("No quotes passed the age limit at the chosen expiry.")
    if part.multiplier.nunique() != 1 or part.exercise_style.nunique() != 1:
        raise ValidationError(
            "Use one multiplier and exercise style for the entire strip."
        )
    multiplier = float(part.multiplier.iloc[0])
    if (
        not 1e-10 <= multiplier < np.iinfo(np.int32).max
        or (part[["strike", "ask"]] > 1e15).any().any()
    ):
        raise ValidationError("Unsupported contract multiplier, strike or premium.")
    if part.duplicated(["strike", "is_call"]).any():
        raise ValidationError(
            "Ambiguous contracts. Supply one call and put series per strike."
        )
    # Align by strike, never by the incoming contract order. Keep both
    # sides of every quote and never turn a midpoint into an executable leg.
    calls = part.loc[part.is_call].set_index("strike")
    puts = part.loc[~part.is_call].set_index("strike")
    matched = calls.index.intersection(puts.index).sort_values()
    calls, puts = calls.loc[matched], puts.loc[matched]
    ca, pa = calls.quote_age_seconds.to_numpy(), puts.quote_age_seconds.to_numpy()
    keep = np.abs(ca - pa) <= skew
    calls, puts = calls.loc[keep], puts.loc[keep]
    k = matched.to_numpy(dtype=float)[keep]
    lo = np.minimum(ca, pa)[keep]
    hi = np.maximum(ca, pa)[keep]
    if len(k) <= gap:
        raise ValidationError(
            "Insufficient matched strikes for strike_steps after quote age and skew checks."
        )
    bid = calls.bid.to_numpy() - puts.ask.to_numpy()
    ask = calls.ask.to_numpy() - puts.bid.to_numpy()
    factor = math.exp(rate * years)
    fwd_bid = k + (bid - 2 * fee / multiplier) * factor
    fwd_ask = k + (ask + 2 * fee / multiplier) * factor
    lower, upper = float(fwd_bid.max()), float(fwd_ask.min())
    model = float(part.forward.iloc[0])
    common = not _above(lower, upper)
    comparison = _compare_forward(
        forward_quote, info, expiry, age_cap, skew, lo, hi, fwd_bid, fwd_ask, warnings
    )
    if not common:
        warnings.append(
            "The paired forward intervals have no common level. Check quote timing, carry, deliverables and exercise rights."
        )
    if part.exercise_style.iloc[0] == "american":
        warnings.append(
            "Early assignment breaks the fixed box payoff. Rates are European-equivalent diagnostics only."
        )
    warnings.append(
        "Assumes identical settlement and deliverables. Displayed legs can move independently. Depth, margin and closing fees are excluded."
    )
    # Long box = buy low synthetic, sell high synthetic. The inverse
    # trade finances the holder at the smaller net proceeds.
    width = (k[gap:] - k[:-gap]) * multiplier
    debit = (ask[:-gap] - bid[gap:]) * multiplier + 4 * fee
    credit = (bid[:-gap] - ask[gap:]) * multiplier - 4 * fee
    leg_skew = np.maximum(hi[gap:], hi[:-gap]) - np.minimum(lo[gap:], lo[:-gap])
    within = leg_skew <= skew
    eligible = within & (debit > 0) & (credit > 0) & (width > 0)
    nonpositive = int(np.count_nonzero(within & ~eligible))
    if nonpositive:
        warnings.append(
            f"Excluded {nonpositive} boxes with nonpositive cash amounts. An implied funding rate is undefined."
        )
    idx = np.flatnonzero(eligible)
    if len(idx):
        # Rank by the borrowing/lending gap. Include strike as a stable tie breaker.
        spread = np.log(debit[idx]) - np.log(credit[idx])
        idx = idx[np.lexsort((k[idx], spread))]
    else:
        warnings.append("No four-leg box passed the time and cash-flow checks.")
    rows = []
    cids = calls.contract_id.to_numpy()
    pids = puts.contract_id.to_numpy()
    for i in idx[:limit]:
        j = i + gap
        lend = math.log(float(width[i])) - math.log(float(debit[i]))
        borrow = math.log(float(width[i])) - math.log(float(credit[i]))
        rows.append(
            dict(
                low_strike=float(k[i]),
                high_strike=float(k[j]),
                low_call=str(cids[i]),
                low_put=str(pids[i]),
                high_call=str(cids[j]),
                high_put=str(pids[j]),
                max_leg_skew_seconds=float(leg_skew[i]),
                payoff=float(width[i]),
                debit=float(debit[i]),
                credit=float(credit[i]),
                lending_rate=lend / years,
                borrowing_rate=borrow / years,
                spread_bps=(borrow - lend) * 10000 / years,
            )
        )
    return dict(
        **info,
        expiry=expiry,
        expiry_days=days,
        exercise_style=str(part.exercise_style.iloc[0]),
        multiplier=multiplier,
        risk_free_rate=rate,
        fee_per_contract=fee,
        model_forward=model,
        forward_lower=lower,
        forward_upper=upper,
        common_forward=common,
        forward_comparison=comparison,
        model_outside_pairs=int(
            np.count_nonzero(_above(fwd_bid, model) | _above(model, fwd_ask))
        ),
        paired_strikes=len(k),
        unpaired_quotes=len(part) - 2 * len(matched),
        rejected_pair_skew=int((~keep).sum()),
        rejected_box_skew=int((~within).sum()),
        nonpositive_boxes=nonpositive,
        matched_boxes=len(idx),
        truncated=len(idx) > limit,
        boxes=rows,
        warnings=warnings,
    )


__all__ = ["analyze_option_financing"]
