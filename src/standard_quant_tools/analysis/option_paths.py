"""Discrete fixed-strike path payoffs under risk-neutral lognormal dynamics."""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Any, Literal

import numpy as np

from standard_quant_tools.error import ValidationError

from .derivatives import _option_inputs
from .options import black_scholes_price
from .options_batch import _native

PathPayoff = Literal[
    "asian_arithmetic",
    "asian_geometric",
    "lookback",
    "up_in",
    "up_out",
    "down_in",
    "down_out",
]
_BARRIERS = ("up_in", "up_out", "down_in", "down_out")
_MAX_STEPS = 4096
_MAX_PAIRS = 500_000
_MAX_DRAWS = 32_000_000
_BLOCK = 524_288
_BUMP = 0.001


def _python_pairs(
    z: np.ndarray, drift: np.ndarray, scale: np.ndarray, averages: bool
) -> np.ndarray:
    """Reduce a block, retaining one row per independent pair of paths."""
    walk = np.cumsum(z * scale, axis=1)
    out = np.empty((len(walk), 2, 3))
    for side, log_path in enumerate((drift + walk, drift - walk)):
        out[:, side, 0] = np.exp(log_path[:, -1])
        if averages:
            out[:, side, 1] = np.exp(log_path).mean(axis=1)
            out[:, side, 2] = np.exp(log_path.mean(axis=1))
        else:
            out[:, side, 1] = np.exp(np.minimum(log_path.min(axis=1), 0.0))
            out[:, side, 2] = np.exp(np.maximum(log_path.max(axis=1), 0.0))
    return out


def _real(value, name: str) -> float:
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            v = float(value)
            if math.isfinite(v):
                return v
        except OverflowError:
            pass
    raise ValidationError(f"{name} must be a finite real number.")


def _dates(observations, years: float) -> np.ndarray:
    if isinstance(observations, Integral) and not isinstance(observations, bool):
        if 1 <= observations <= _MAX_STEPS:
            return np.linspace(0.0, years, int(observations) + 1)[1:]
    elif (
        isinstance(observations, (list, tuple)) and 1 <= len(observations) <= _MAX_STEPS
    ):
        dates = np.array([_real(t, "observation time") for t in observations])
        if dates[0] > 0 and np.all(np.diff(dates) > 0) and dates[-1] == years:
            return dates
    raise ValidationError(
        "observations must be a count from 1 to 4096 or increasing positive year fractions ending at time_to_expiry."
    )


def _geometric_expectation(
    spot: float, strike: float, sign: int, drift: np.ndarray, scale: np.ndarray
) -> float:
    # Each successive independent increment enters one fewer fixing of log G.
    n = len(scale)
    weights = np.arange(n, 0, -1, dtype=float) / n
    variance = float(np.square(scale * weights).sum())
    vol = math.sqrt(variance)
    mean = float(drift.mean())
    forward = spot * math.exp(mean + 0.5 * variance)
    # The log average is normal. Reuse the vanilla pricer at zero carry
    # with its total volatility over one unit of time. Normalize the
    # inputs before applying the external discount at actual maturity.
    unit = max(forward, strike)
    price = black_scholes_price(
        forward / unit, strike / unit, 1.0, 0.0, vol, "call" if sign > 0 else "put"
    )
    return max(0.0, unit * price)


def price_path_dependent_option(
    *,
    payoff: PathPayoff,
    spot: float,
    strike: float,
    time_to_expiry: float,
    volatility: float,
    risk_free_rate: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    observations: int | list[float] = 12,
    barrier: float | None = None,
    pairs: int = 16_384,
    seed: int = 0,
) -> dict[str, Any]:
    """Price future discrete fixings with antithetic paths and a paired standard error.

    The terminal cash flow is a fixed-strike European call or put on the
    sample average, the most favorable monitored price, or the final spot
    conditional on touching (in) or avoiding (out) a barrier. No rebate.
    Spot counts for the extrema and barrier, never as an Asian fixing.
    All future fixings are equally weighted, including on irregular dates.
    The delta uses a central 0.1% spot bump with the same shocks and fixed
    absolute strike and barrier. The estimate is per underlying unit.
    """
    if not isinstance(payoff, str) or payoff not in (
        *_BARRIERS,
        "asian_arithmetic",
        "asian_geometric",
        "lookback",
    ):
        raise ValidationError("Unknown path payoff.")
    if not isinstance(option_type, str) or option_type not in ("call", "put"):
        raise ValidationError("option_type must be call or put.")
    spot, strike, years, sigma, rate, yield_rate = (
        _real(v, k)
        for k, v in (
            ("spot", spot),
            ("strike", strike),
            ("time_to_expiry", time_to_expiry),
            ("volatility", volatility),
            ("risk_free_rate", risk_free_rate),
            ("dividend_yield", dividend_yield),
        )
    )
    _option_inputs(
        spot=spot,
        strike=strike,
        time_to_expiry=years,
        volatility=sigma,
        risk_free_rate=rate,
        dividend_yield=yield_rate,
    )
    if spot <= 0 or strike <= 0:
        raise ValidationError("spot and strike must be positive.")
    if max(abs(rate), abs(yield_rate)) * years > 40 or sigma * math.sqrt(years) > 6:
        raise ValidationError(
            "Extreme carry or volatility over this horizon prevents reliable simulation."
        )
    dates = _dates(observations, years)
    for name, value, lower, upper in (
        ("pairs", pairs, 2, _MAX_PAIRS),
        ("seed", seed, 0, 2**32 - 1),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or not lower <= value <= upper
        ):
            raise ValidationError(f"{name} must be an integer from {lower} to {upper}.")
    pairs, seed = int(pairs), int(seed)
    if len(dates) * pairs > _MAX_DRAWS:
        raise ValidationError(f"pairs times observations must not exceed {_MAX_DRAWS}.")
    if payoff in _BARRIERS:
        barrier = _real(barrier, "barrier")
        if not 0 < barrier <= 1e12:
            raise ValidationError("barrier must be positive and at most 1e12.")
    elif barrier is not None:
        raise ValidationError("barrier only applies to a knock-in or knock-out payoff.")
    sign = 1 if option_type == "call" else -1
    averages = payoff.startswith("asian")
    control = payoff == "asian_arithmetic"
    drift = (rate - yield_rate - 0.5 * sigma * sigma) * dates
    scale = sigma * np.sqrt(np.diff(dates, prepend=0.0))
    discount = math.exp(-rate * years)
    rng = np.random.default_rng(seed)
    kernel = _native("option_path_pairs") or _python_pairs
    spots = (spot, spot * (1 - _BUMP), spot * (1 + _BUMP))
    geo = (
        [_geometric_expectation(s, strike, sign, drift, scale) for s in spots]
        if averages
        else None
    )
    # Simulate only a bounded block of paths. Keep the paired observations
    # for a centered variance calculation even when the residual is tiny.
    samples = np.empty((pairs, 3))
    unadjusted = np.empty(pairs) if control else None
    hits = positive = 0
    block = min(32768, max(1, _BLOCK // len(dates)))
    for start in range(0, pairs, block):
        stop = min(start + block, pairs)
        shocks = rng.standard_normal((stop - start, len(dates)))
        stats = kernel(shocks, drift, scale, averages)
        if payoff == "lookback":
            base = stats[:, :, 2 if sign > 0 else 1]
        elif averages:
            base = stats[:, :, 1 if control else 2]
        else:
            base = stats[:, :, 0]
        for i, s in enumerate(spots):
            cash = np.maximum(sign * (s * base - strike), 0.0)
            if barrier is not None:
                touched = (
                    stats[:, :, 2] * s >= barrier
                    if payoff.startswith("up")
                    else stats[:, :, 1] * s <= barrier
                )
                if i == 0:
                    hits += int(touched.sum())
                cash *= touched if payoff.endswith("_in") else ~touched
            if i == 0:
                positive += int(np.count_nonzero(cash))
            if control:
                assert geo is not None and unadjusted is not None
                if i == 0:
                    unadjusted[start:stop] = 0.5 * discount * (cash[:, 0] + cash[:, 1])
                # Fixed coefficient avoids estimating it on the same sample.
                cash -= np.maximum(sign * (s * stats[:, :, 2] - strike), 0.0)
                cash += geo[i]
            samples[start:stop, i] = 0.5 * discount * (cash[:, 0] + cash[:, 1])
    center = samples[:, 0]
    delta = (samples[:, 2] - samples[:, 1]) / (2 * _BUMP * spot)
    price = float(center.mean())
    error = float(center.std(ddof=1) / math.sqrt(pairs))
    warnings = []
    if barrier is not None:
        warnings.append(
            "The barrier is monitored at inception and on listed dates only. Crossings between dates do not count."
        )
        if spots[1] <= barrier <= spots[2]:
            warnings.append(
                "The spot bump straddles the barrier. Delta includes a change in initial knock status."
            )
    if pairs < 100 or positive < 30:
        warnings.append(
            "Few observations or positive payoffs. A small sampled error can miss rare events."
        )
    if price < 0:
        warnings.append(
            "The control estimate is negative from sampling noise. Increase pairs and inspect the raw estimate."
        )
    if sigma * math.sqrt(years) > 2:
        warnings.append(
            "High total volatility makes rare paths influential. Sampling error can be understated."
        )
    return dict(
        payoff=payoff,
        option_type=option_type,
        observations=len(dates),
        pairs=pairs,
        paths=2 * pairs,
        seed=seed,
        price=price,
        standard_error=error,
        confidence_95=[
            price - 1.959963984540054 * error,
            price + 1.959963984540054 * error,
        ],
        delta=float(delta.mean()),
        delta_standard_error=float(delta.std(ddof=1) / math.sqrt(pairs)),
        spot_bump_fraction=_BUMP,
        positive_payoff_fraction=positive / (2 * pairs),
        barrier_hit_fraction=hits / (2 * pairs) if barrier is not None else None,
        geometric_price=geo[0] * discount if geo is not None else None,
        raw_price=float(unadjusted.mean()) if unadjusted is not None else price,
        raw_standard_error=(
            float(unadjusted.std(ddof=1) / math.sqrt(pairs))
            if unadjusted is not None
            else error
        ),
        control_variate=control,
        warnings=warnings,
    )


__all__ = ["price_path_dependent_option"]
