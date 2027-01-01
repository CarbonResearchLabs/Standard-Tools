"""Contract selection and forward-normalized option strips at a single cutoff.

Distribution and variance estimates use observed premiums. The chain's IV
and Greeks are available to the screener, but no volatility model is refit
or used to invent option prices outside the quoted strikes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from .option_surface import MAX_DAYS, _side_nodes, _spread_checks, _usable_snapshot

_RANK = {
    "delta": "delta_distance",
    "spread": "relative_spread",
    "expiry": "days",
    "freshness": "quote_age_seconds",
}
_PRICE_FIELDS = ("bid", "ask", "mid")
_SCREEN = ("contract_id", "multiplier", "delta", "quote_age_seconds")
_ROW_LIMIT = 50
_TOL = 1e-8


def _control(value, field: str, *, high=math.inf) -> float:
    try:
        valid = (
            isinstance(value, Real)
            and not isinstance(value, bool)
            and 0 <= value <= high
            and math.isfinite(value)
        )
    except OverflowError:
        valid = False
    if not valid:
        raise ValidationError(f"{field} must be a nonnegative finite number in range.")
    return float(value)


def _prices(chain: pd.DataFrame, *, screening=False):
    from standard_quant_tools.modeling.derivative_variance import _numbers

    extra = _SCREEN if screening else ("risk_free_rate",)
    data, info = _usable_snapshot(chain, extra=(*_PRICE_FIELDS, *extra))
    for field in (*_PRICE_FIELDS, *extra):
        if field != "contract_id":
            _numbers(data, field, positive=field in (*_PRICE_FIELDS, "multiplier"))
    if (data.bid > data.ask).any() or not np.allclose(
        data.mid, data.bid + (data.ask - data.bid) / 2, rtol=1e-10, atol=1e-12
    ):
        raise ValidationError(
            "Usable contracts need uncrossed quotes and accurate midpoints."
        )
    info["as_of"] = info["as_of"].isoformat()
    warnings = []
    if info["excluded_quotes"]:
        warnings.append(
            f"Skipped {info['excluded_quotes']} contracts without status 'ok'."
        )
    if info["american_proxies"]:
        warnings.append(
            "American quotes use a European approximation. Early exercise can affect these results."
        )
    return data, info, warnings


def _check_limit(limit: int) -> None:
    if (
        isinstance(limit, bool)
        or not isinstance(limit, Integral)
        or not 1 <= limit <= _ROW_LIMIT
    ):
        raise ValidationError(f"limit must be an integer between 1 and {_ROW_LIMIT}.")


def _contract_quotes(chain: pd.DataFrame):
    data, info, warnings = _prices(chain, screening=True)
    ids = data.contract_id
    if not all(isinstance(x, str) and x.strip() for x in ids) or ids.duplicated().any():
        raise ValidationError(
            "contract_id must uniquely name each contract in a snapshot."
        )
    if (data.quote_age_seconds < 0).any():
        raise ValidationError("quote_age_seconds cannot be negative.")
    return data, info, warnings


def _nearest_day(
    data: pd.DataFrame, expiry_days: float | None, warnings: list[str]
) -> float:
    observed = np.unique(data.days)
    if expiry_days is None:
        days = observed[0]
    else:
        target = _control(expiry_days, "expiry_days", high=MAX_DAYS)
        if target == 0:
            raise ValidationError("expiry_days must be positive.")
        days = observed[np.argmin(np.abs(observed - target))]
        if abs(days - target) > 1e-10:
            warnings.append(f"Using the nearest actual expiry at {days:g} days.")
    return float(days)


def screen_option_contracts(
    chain: pd.DataFrame,
    *,
    option_type: str = "both",
    min_days: float = 0.0,
    max_days: float = MAX_DAYS,
    min_abs_delta: float = 0.0,
    max_abs_delta: float | None = None,
    target_abs_delta: float = 0.5,
    min_bid: float = 0.0,
    max_relative_spread: float | None = None,
    max_quote_age_seconds: float | None = None,
    rank_by: str = "delta",
    limit: int = 10,
) -> dict[str, Any]:
    """Rank live contracts by a selected ascending criterion, breaking ties
    by spread, absolute-delta distance, maturity, strike and contract id.

    Quote age and spread are execution proxies. They do not measure depth
    or guarantee a fill. Maturity is exact elapsed time in calendar days.
    """
    if not isinstance(option_type, str) or option_type not in ("both", "call", "put"):
        raise ValidationError("option_type must be call, put or both.")
    if not isinstance(rank_by, str) or rank_by not in _RANK:
        raise ValidationError(f"rank_by must be one of {sorted(_RANK)}.")
    _check_limit(limit)
    d1 = _control(min_days, "min_days", high=MAX_DAYS)
    d2 = _control(max_days, "max_days", high=MAX_DAYS)
    a1 = _control(min_abs_delta, "min_abs_delta")
    a2 = math.inf if max_abs_delta is None else _control(max_abs_delta, "max_abs_delta")
    if d1 > d2 or a1 > a2:
        raise ValidationError(
            "Minimum days and absolute delta cannot exceed their maxima."
        )
    target = _control(target_abs_delta, "target_abs_delta")
    bid_floor = _control(min_bid, "min_bid")
    spread_cap = (
        math.inf
        if max_relative_spread is None
        else _control(max_relative_spread, "max_relative_spread", high=2)
    )
    age_cap = (
        math.inf
        if max_quote_age_seconds is None
        else _control(max_quote_age_seconds, "max_quote_age_seconds")
    )
    data, info, warnings = _contract_quotes(chain)
    data["relative_spread"] = (data.ask - data.bid) / data.mid
    data["delta_distance"] = (data.delta.abs() - target).abs()
    data["option_type"] = np.where(data.is_call, "call", "put")
    selected = data.days.between(d1, d2)
    selected &= data.delta.abs().between(a1, a2)
    selected &= (data.bid >= bid_floor) & (data.relative_spread <= spread_cap)
    selected &= data.quote_age_seconds <= age_cap
    if option_type != "both":
        selected &= data.option_type.eq(option_type)
    order = list(
        dict.fromkeys(
            [
                _RANK[rank_by],
                "relative_spread",
                "delta_distance",
                "days",
                "strike",
                "contract_id",
            ]
        )
    )
    kept = [
        "contract_id",
        "expiry",
        "days",
        "option_type",
        "strike",
        "multiplier",
        "bid",
        "ask",
        "relative_spread",
        "quote_age_seconds",
        "delta",
        "delta_distance",
        "mid_iv",
    ]
    matches = data.loc[selected, kept].sort_values(order).head(int(limit)).copy()
    matches["expiry"] = matches.expiry.map(lambda stamp: stamp.isoformat())
    total = int(selected.sum())
    if not total:
        warnings.append(
            "No contract passed all constraints. Relax the maturity, delta or execution filters."
        )
    return {
        **info,
        "rank_by": rank_by,
        "matched": total,
        "truncated": total > int(limit),
        "contracts": matches.to_dict(orient="records"),
        "warnings": warnings,
    }


@dataclass(frozen=True)
class _Strip:
    days: float
    expiry: str
    forward: float
    strikes: np.ndarray
    z: np.ndarray
    calls: np.ndarray
    counts: dict[str, int]


def _strip(data: pd.DataFrame, day: float, warnings: list[str]) -> _Strip:
    """Recover normalized, undiscounted calls from same-expiry midpoints."""
    part = data.loc[data.days.eq(day)].copy()
    rate = float(part.risk_free_rate.iloc[0])
    forward = float(part.forward.iloc[0])
    if part.risk_free_rate.nunique() != 1 or abs(rate * day / 365) > 700:
        raise ValidationError(
            "Provide one supported continuously compounded rate per expiry."
        )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        premium = part.mid.to_numpy() * math.exp(rate * day / 365) / forward
        ratio = part.strike.to_numpy() / forward
        calls = np.where(part.is_call, premium, premium + (1 - ratio))
    if (
        not np.isfinite(calls).all()
        or not np.isfinite(ratio).all()
        or (ratio <= 0).any()
        or (calls < np.maximum(1 - ratio, 0) - _TOL).any()
        or (calls > 1 + _TOL).any()
    ):
        raise ValidationError(f"Quotes violate European call bounds at {day:g} days.")
    part["normalized_call"] = calls
    nodes, counts = _side_nodes(part, "normalized_call")
    strikes = nodes.strike.to_numpy()
    z = strikes / forward
    c = nodes.normalized_call.to_numpy()
    if len(z) < 3 or not z[0] < 1 < z[-1]:
        raise ValidationError(
            f"Expiry at {day:g} days needs at least 3 distinct strikes spanning the forward."
        )
    checks = _spread_checks(nodes.days.to_numpy(), z, c)
    if checks["vertical_violations"] or checks["butterfly_violations"]:
        raise ValidationError(
            f"The {day:g}-day midpoints fail the European call checks with "
            f"{checks['vertical_violations']} vertical and {checks['butterfly_violations']} "
            "butterfly violations. Check stale quotes, carry and exercise style."
        )
    # A convex call curve must also extend to C(0) = F and tend to zero.
    # A flat final segment with positive value admits no such extension.
    slopes = np.diff(c) / np.diff(z)
    if (c[0] - 1) / z[0] > slopes[0] + _TOL or (slopes[-1] >= 0 and c[-1] > _TOL):
        raise ValidationError(f"The {day:g}-day call curve violates its tail bounds.")
    if counts["duplicate_side_quotes"]:
        warnings.append(f"Averaged repeated quotes on the same side at {day:g} days.")
    if counts["itm_fallbacks"]:
        warnings.append(f"Some {day:g}-day strikes had only an in-the-money quote.")
    return _Strip(
        float(day),
        part.expiry.iloc[0].isoformat(),
        forward,
        strikes,
        z,
        c,
        {**counts, **checks},
    )


def analyze_implied_distribution(
    chain: pd.DataFrame,
    *,
    expiry_days: float | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Bound the risk-neutral probability of finishing above a strike.

    A normalized call spread measures the *average* survival probability
    across its interval. Monotonicity brackets the probability at any
    threshold using spreads fully to the left and fully to the right.
    Differences between adjacent spread values give the interior atoms
    of the piecewise linear call interpolation only. The mass outside the
    interior knots is unresolved and is never redistributed over them.
    """
    data, info, warnings = _prices(chain)
    days = _nearest_day(data, expiry_days, warnings)
    strip = _strip(data, days, warnings)
    strike = strip.strikes
    level = strip.forward if threshold is None else _control(threshold, "threshold")
    z = strip.z
    if not strike[0] <= level <= strike[-1]:
        raise ValidationError(
            f"threshold must be within the quoted strikes [{strike[0]:g}, {strike[-1]:g}]."
        )
    q = -np.diff(strip.calls) / np.diff(z)
    # _strip refuses economically meaningful violations. Removing residual
    # roundoff prevents negative mass or probabilities above one.
    q = np.minimum.accumulate(np.clip(q, 0.0, 1.0))
    left = np.flatnonzero(strike[1:] <= level)
    right = np.flatnonzero(strike[:-1] >= level)
    upper = float(q[left[-1]]) if len(left) else 1.0
    lower = float(q[right[0]]) if len(right) else 0.0
    mass = q[:-1] - q[1:]
    n = len(mass)
    shown = np.linspace(0, n - 1, min(n, _ROW_LIMIT), dtype=int)
    knots = [
        {
            "strike": float(strike[i + 1]),
            "left_spread_probability": float(q[i]),
            "right_spread_probability": float(q[i + 1]),
            "linear_mass": float(mass[i]),
        }
        for i in shown
    ]
    warnings.append(
        "Risk-neutral probabilities reflect European midpoints. The tails are unresolved "
        "and interior masses depend on piecewise linear call interpolation."
    )
    return {
        **info,
        **strip.counts,
        "expiry": strip.expiry,
        "expiry_days": strip.days,
        "forward": strip.forward,
        "lowest_strike": float(strike[0]),
        "highest_strike": float(strike[-1]),
        "threshold": level,
        "probability_above_lower": lower,
        "probability_above_upper": upper,
        "unresolved_left": float(1 - q[0]),
        "unresolved_right": float(q[-1]),
        "interior_mass": float(mass.sum()),
        "knots": knots,
        "truncated": len(knots) < n,
        "warnings": warnings,
    }


def _integrate(strip: _Strip, lower: float, upper: float) -> dict[str, Any]:
    """Trapezoidal log-contract quadrature on common forward strike ratios.

    Include the forward so no interval crosses the put/call switch.
    The normalized undiscounted OTM premium is C/F - max(1 - K/F, 0).
    The 2 in the log-contract integral cancels the trapezoid's half.
    """
    inner = strip.z[(strip.z > lower) & (strip.z < upper)]
    z = np.unique(np.r_[lower, inner, 1.0, upper])
    call = np.interp(z, strip.z, strip.calls)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        integrand = np.maximum(call - np.maximum(1 - z, 0), 0) / (z * z)
        interval_values = np.diff(z) * (integrand[:-1] + integrand[1:])
        total = float(interval_values.sum())
        gap = float(np.diff(np.log(strip.z)).max())
    if not math.isfinite(total) or total <= 0:
        raise ValidationError(
            f"Unrepresentable or zero variance at {strip.days:g} days."
        )
    split = int(np.searchsorted(z, 1.0))
    return {
        **strip.counts,
        "expiry": strip.expiry,
        "expiry_days": strip.days,
        "forward": strip.forward,
        "max_log_strike_gap": gap,
        "forward_interpolated": bool(
            not np.isclose(strip.z, 1, atol=1e-12, rtol=0).any()
        ),
        "put_contribution": float(interval_values[:split].sum()),
        "call_contribution": float(interval_values[split:].sum()),
        "total_variance": total,
    }


def estimate_implied_variance(
    chain: pd.DataFrame,
    *,
    tenor_days: float = 30.0,
) -> dict[str, Any]:
    """Finite-strike option replication with no assumed volatility smile.

    For bracketing expiries the normalized strike intervals are intersected
    first. Otherwise a change in wing coverage alone changes the variance
    interpolated through time. No tails beyond those intervals are added.
    """
    target = _control(tenor_days, "tenor_days", high=MAX_DAYS)
    data, info, warnings = _prices(chain)
    days = np.unique(data.days)
    j = int(np.searchsorted(days, target))
    if j < len(days) and days[j] == target:
        chosen = days[j : j + 1]
        weight = 0.0
    elif j == len(days) or j == 0:
        raise ValidationError(
            f"tenor_days must be bracketed by actual expiries in [{days[0]:g}, {days[-1]:g}]."
        )
    else:
        chosen = days[j - 1 : j + 1]
        weight = float((target - chosen[0]) / (chosen[-1] - chosen[0]))
    strips = [_strip(data, day, warnings) for day in chosen]
    lower = float(max(s.z[0] for s in strips))
    upper = float(min(s.z[-1] for s in strips))
    parts = [_integrate(s, lower, upper) for s in strips]
    near = parts[0]["total_variance"]
    far = parts[-1]["total_variance"]
    if far < near - 1e-12:
        warnings.append(
            "Total variance decreases between expiries on the common strike range."
        )
    total = (1 - weight) * near + weight * far
    annual = total * (365 / target)
    if not math.isfinite(annual):
        raise ValidationError("Cannot annualize this variance on the requested tenor.")
    warnings.append(
        "Finite strike coverage omits both tails. Coarse strike spacing and midpoint noise "
        "can affect the quadrature. Results are not a published volatility index."
    )
    return {
        **info,
        "tenor_days": target,
        "lower_strike_ratio": lower,
        "upper_strike_ratio": upper,
        "far_weight": weight,
        "total_variance": total,
        "annualized_variance": annual,
        "implied_volatility": math.sqrt(annual),
        "expiries": parts,
        "warnings": warnings,
    }


__all__ = [
    "analyze_implied_distribution",
    "estimate_implied_variance",
    "screen_option_contracts",
]
