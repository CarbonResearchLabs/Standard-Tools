"""Constant-maturity features from one point-in-time option chain.

Each expiry is a piecewise linear curve of total variance in log(K/F).
At a fixed coordinate the time interpolation is linear in total variance
as well. Both axes are restricted to observed support. A diagnostic
describes a problem with this European-equivalent mid curve. It cannot
establish that a trade is executable across bid and ask.
"""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any, Sequence

import numpy as np
import pandas as pd

from standard_quant_tools._jsonsafe import finite_float
from standard_quant_tools.error import ValidationError

from . import options_batch

DEFAULT_TENORS = (30, 60, 90)
DEFAULT_STEP = 0.05
MAX_TENORS = 24
MAX_DAYS = 36_500
MIN_STEP = 1e-4
MAX_STEP = 2.0
_EPS = 1e-12
_REQUIRED = (
    "underlying",
    "as_of",
    "expiry",
    "time_to_expiry",
    "strike",
    "is_call",
    "forward",
    "log_moneyness",
    "mid_iv",
    "status",
)


def _clock(series: pd.Series) -> pd.Series:
    """Use the same decision clock as the chain and variance tools."""
    from standard_quant_tools.modeling.derivative_variance import _utc

    return pd.Series(_utc(series, series.name), index=series.index)


def _boolean(series: pd.Series) -> np.ndarray:
    if not pd.api.types.is_bool_dtype(series) or series.isna().any():
        raise ValidationError(f"{series.name} must contain booleans.")
    return series.to_numpy(dtype=bool)


def _usable_snapshot(
    chain: pd.DataFrame, *, extra: Sequence[str] = ()
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate one decision time before any selection by strike or expiry."""
    from standard_quant_tools.modeling.derivative_variance import _numbers

    if not isinstance(chain, pd.DataFrame) or chain.empty:
        raise ValidationError("Expected 1 nonempty option chain.")
    if not chain.columns.is_unique:
        raise ValidationError("An option chain cannot have duplicate columns.")
    missing = [key for key in (*_REQUIRED, *extra) if key not in chain]
    if missing:
        raise ValidationError(f"Missing option chain columns {missing}.")
    underlying = chain["underlying"].iloc[0]
    if (
        not isinstance(underlying, str)
        or not underlying.strip()
        or not chain["underlying"].eq(underlying).fillna(False).all()
    ):
        raise ValidationError("Expected one underlying per snapshot.")
    clock = _clock(chain["as_of"])
    as_of = clock.iloc[0]
    if not clock.eq(as_of).all():
        raise ValidationError("Expected one as_of timestamp per snapshot.")
    data = chain.loc[chain["status"].eq("ok").fillna(False)].reset_index(drop=True)
    if data.empty:
        raise ValidationError("No usable option quotes with status 'ok'.")

    # Both effective time and publication time must be known at the cutoff.
    published = None
    for field in ("definition_available_time", "available_time", "quote_time"):
        if field in data:
            stamp = _clock(data[field])
            if (stamp > as_of).any():
                raise ValidationError(f"{field} is later than as_of.")
            if field == "quote_time":
                # Keep the validated UTC instants for downstream age checks.
                data[field] = stamp
            if field == "available_time":
                published = stamp
            elif (
                field == "quote_time"
                and published is not None
                and (stamp > published).any()
            ):
                raise ValidationError("A quote cannot be available before quote_time.")
    proxy_count = 0
    if "exercise_style" in data:
        style = data["exercise_style"]
        if not style.isin(["european", "american"]).all():
            raise ValidationError("Unknown exercise_style in usable option quotes.")
        american = style.eq("american").to_numpy(dtype=bool)
        proxy_count = int(american.sum())
        if proxy_count and (
            "european_approximation" not in data
            or not _boolean(data["european_approximation"])[american].all()
        ):
            raise ValidationError(
                "American IV requires an explicit European approximation."
            )

    expiry = _clock(data["expiry"])
    try:
        days = (expiry - as_of).dt.total_seconds().to_numpy() / 86_400.0
    except (OverflowError, ValueError) as exc:
        raise ValidationError("expiry is outside the supported horizon.") from exc
    for name in ("time_to_expiry", "strike", "forward", "mid_iv", "log_moneyness"):
        _numbers(data, name, positive=name != "log_moneyness")
    years = data["time_to_expiry"].to_numpy()
    if (
        (days <= 0).any()
        or (days > MAX_DAYS).any()
        or not np.allclose(days / 365.0, years, rtol=1e-10, atol=1e-14)
    ):
        raise ValidationError(
            "time_to_expiry must match positive ACT/365F time to expiry."
        )
    strike = data["strike"].to_numpy()
    forward = data["forward"].to_numpy()
    iv = data["mid_iv"].to_numpy()
    if (iv > options_batch._MAX_VOLATILITY).any():
        raise ValidationError("mid_iv exceeds the supported range.")
    x = np.log(strike) - np.log(forward)
    if not np.allclose(x, data["log_moneyness"], rtol=1e-10, atol=_EPS):
        raise ValidationError("log_moneyness is inconsistent with log(strike/forward).")
    data["is_call"] = _boolean(data["is_call"])
    data["days"] = days
    data["expiry"] = expiry
    if data.groupby("days")["forward"].nunique().gt(1).any():
        raise ValidationError("All contracts at one expiry must have the same forward.")
    return data, {
        "underlying": underlying,
        "as_of": as_of,
        "n_quotes": len(chain),
        "excluded_quotes": len(chain) - len(data),
        "american_proxies": proxy_count,
    }


def _side_nodes(sample: pd.DataFrame, column: str):
    """Select one value per strike, preferring the out-of-the-money side."""
    # Average within each side first. Multiple lines representing the same
    # side cannot give that side extra weight at the money.
    keys = ["days", "forward", "strike"]
    sides = (
        sample.groupby([*keys, "is_call"], sort=True)[column].mean().unstack("is_call")
    )
    sides = sides.reindex(columns=[False, True])
    nodes = sides.index.to_frame(index=False)
    x = np.log(nodes.strike.to_numpy()) - np.log(nodes.forward.to_numpy())
    puts = sides[False].to_numpy()
    calls_iv = sides[True].to_numpy()
    atm = np.abs(x) <= _EPS
    preferred = np.where(x < 0, puts, calls_iv)
    fallback = ~np.isfinite(preferred)
    chosen = np.where(fallback, np.where(x < 0, calls_iv, puts), preferred)
    paired = np.isfinite(puts) & np.isfinite(calls_iv)
    chosen[atm & paired] = (0.5 * puts + 0.5 * calls_iv)[atm & paired]
    nodes[column] = chosen
    nodes["x"] = x
    if (nodes.groupby("days")["x"].diff() <= 2 * _EPS).any():
        raise ValidationError("Distinct strikes are numerically indistinguishable.")
    return nodes, {
        "n_strikes": len(nodes),
        "duplicate_side_quotes": len(sample) - int(sides.count().sum()),
        "paired_strikes": int(paired.sum()),
        "itm_fallbacks": int((fallback & ~atm).sum()),
    }


def _nodes(chain: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    data, info = _usable_snapshot(chain)
    nodes, counts = _side_nodes(data, "mid_iv")
    nodes["iv"] = nodes.pop("mid_iv")
    nodes["variance"] = nodes.iv * nodes.iv * (nodes.days / 365.0)
    if (nodes.variance <= 0).any() or not np.isfinite(nodes.variance).all():
        raise ValidationError("Total implied variance must be positive and finite.")
    return nodes, {**info, **counts}


def _interp(points: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Snap numerical equality at knots, including the two edge strikes."""
    upper = np.searchsorted(x, points)
    lo = np.maximum(upper - 1, 0)
    hi = np.minimum(upper, len(x) - 1)
    out = np.full(len(points), np.nan)
    inside = lo != hi
    a, b = lo[inside], hi[inside]
    weight = (points[inside] - x[a]) / (x[b] - x[a])
    out[inside] = y[a] + weight * (y[b] - y[a])
    for near in (lo, hi):
        equal = np.abs(points - x[near]) <= _EPS
        out[equal] = y[near[equal]]
    return out


def _python_grid(log_strikes, variance, offsets, days, targets, x):
    """Reference implementation of the compiled ragged surface kernel."""
    observed = np.empty((len(days), len(x)))
    calendar = np.empty((len(days) - 1, 4))
    for i in range(len(days)):
        here = slice(offsets[i], offsets[i + 1])
        observed[i] = _interp(x, log_strikes[here], variance[here])
        if not i:
            continue
        prev = slice(offsets[i - 1], offsets[i])
        knots = np.union1d(log_strikes[prev], log_strikes[here])
        gap = _interp(knots, log_strikes[here], variance[here]) - _interp(
            knots, log_strikes[prev], variance[prev]
        )
        valid = np.isfinite(gap)
        if not valid.any():
            calendar[i - 1] = (0, 0, np.nan, np.nan)
            continue
        worst = np.nanargmin(gap)
        calendar[i - 1] = (valid.sum(), (gap < -_EPS).sum(), gap[worst], knots[worst])

    requested = np.full((len(targets), len(x)), np.nan)
    for i, j in enumerate(np.searchsorted(days, targets)):
        if j == len(days):
            continue
        if days[j] == targets[i]:
            requested[i] = observed[j]
        elif j:
            weight = (targets[i] - days[j - 1]) / (days[j] - days[j - 1])
            requested[i] = observed[j - 1] + weight * (observed[j] - observed[j - 1])
    return observed, requested, calendar


def _strike_checks(
    days: np.ndarray, forward: np.ndarray, strike: np.ndarray, iv: np.ndarray
) -> dict[str, int]:
    """Call spread bounds and butterfly convexity on irregular strike grids.

    Price all strikes as undiscounted calls, including the strikes that used
    put IV. With the same forward and expiry, a call spread's secant slope
    belongs to [-1, 0] and successive slopes must not decrease.
    """
    prices = options_batch.black_scholes_greeks_batch(
        forward, strike, days / 365.0, iv, 0.0, greeks=("price",)
    )["price"]
    return _spread_checks(days, strike, prices)


def _spread_checks(days, strike, prices):
    """Count vertical spread and convexity violations within each expiry."""
    same_expiry = days[1:] == days[:-1]
    slopes = np.zeros(len(same_expiry))
    slopes[same_expiry] = np.diff(prices)[same_expiry] / np.diff(strike)[same_expiry]
    triple = same_expiry[:-1] & same_expiry[1:]
    return {
        "verticals_checked": int(same_expiry.sum()),
        "vertical_violations": int(((slopes < -1.0 - 1e-8) | (slopes > 1e-8)).sum()),
        "butterflies_checked": int(triple.sum()),
        "butterfly_violations": int((triple & (np.diff(slopes) < -1e-8)).sum()),
    }


def _controls(tenors_days, step):
    try:
        tenors = list(tenors_days)
    except TypeError as exc:
        raise ValidationError("tenors_days must be a sequence of whole days.") from exc
    if (
        not 1 <= len(tenors) <= MAX_TENORS
        or any(
            not isinstance(day, Integral)
            or isinstance(day, bool)
            or not 1 <= day <= MAX_DAYS
            for day in tenors
        )
        or len(set(tenors)) != len(tenors)
    ):
        raise ValidationError(
            f"tenors_days needs 1 to {MAX_TENORS} distinct integers in [1, {MAX_DAYS}]."
        )
    if (
        not isinstance(step, Real)
        or isinstance(step, bool)
        or not MIN_STEP <= step <= MAX_STEP
    ):
        raise ValidationError(
            f"log_moneyness_step must be in [{MIN_STEP}, {MAX_STEP}]."
        )
    return sorted(int(day) for day in tenors), float(step)


def analyze_option_surface(
    chain: pd.DataFrame,
    *,
    tenors_days: Sequence[int] = DEFAULT_TENORS,
    log_moneyness_step: float = DEFAULT_STEP,
) -> dict[str, Any]:
    """Build a wide surface-feature row and bounded diagnostics for one chain.

    Time is measured in calendar days on ACT/365F. At each expiry prefer
    out-of-the-money quotes, taking the mean of both sides at the forward.
    A tenor uses the two immediately adjacent expiries, or one exact slice.
    Every column is based on data available at the same decision instant.

    Skew is (right IV - left IV)/(2h), curvature is the centered second
    difference divided by h squared, and h is log_moneyness_step. Adjacent
    term slopes are changes in ATM IV per year. Undefined features remain
    missing in the frame and appear as None in the returned tenor summary.
    """
    tenors, h = _controls(tenors_days, log_moneyness_step)
    nodes, info = _nodes(chain)
    x = np.array([-h, 0.0, h])
    raw_days = nodes.days.to_numpy()
    days, counts = np.unique(raw_days, return_counts=True)
    offsets = np.r_[0, counts.cumsum()].astype(np.int64)
    targets = np.asarray(tenors, dtype=float)
    quoted = _strike_checks(
        raw_days, nodes.forward.to_numpy(), nodes.strike.to_numpy(), nodes.iv.to_numpy()
    )
    kernel = options_batch._native("option_surface_grid") or _python_grid
    observed, requested, calendar = kernel(
        nodes.x.to_numpy(), nodes.variance.to_numpy(), offsets, days, targets, x
    )
    iv = np.sqrt(requested / (targets[:, None] / 365.0))
    covered = np.isfinite(iv[:, 1])
    if not covered.any():
        raise ValidationError(
            "No requested tenor has ATM support. Choose tenors bracketed by "
            f"observed expiries ({days[0]:.8g} to {days[-1]:.8g} days) with "
            "strikes at or across the forward on each required expiry."
        )
    row, column = np.nonzero(np.isfinite(iv))
    interpolated = _strike_checks(
        targets[row], np.ones(len(row)), np.exp(x[column]), iv[row, column]
    )
    diagnostics = {
        "quoted": quoted,
        "interpolated": interpolated,
        "calendar_pairs": len(calendar),
        "calendar_pairs_without_overlap": int((calendar[:, 0] == 0).sum()),
        "calendar_knots_checked": int(calendar[:, 0].sum()),
        "calendar_violations": int(calendar[:, 1].sum()),
        "observed_atm_expiries": int(np.isfinite(observed[:, 1]).sum()),
    }
    if diagnostics["calendar_violations"]:
        i = int(np.nanargmin(calendar[:, 2]))
        diagnostics["worst_calendar"] = {
            "from_days": float(days[i]),
            "to_days": float(days[i + 1]),
            "log_moneyness": float(calendar[i, 3]),
            "variance_change": float(calendar[i, 2]),
        }
    feature_values: dict[str, float] = {}
    summaries = []
    for i, day in enumerate(tenors):
        left, atm, right = iv[i]
        status = "ok"
        if day < days[0] or day > days[-1]:
            status = "outside_expiries"
        elif not covered[i]:
            status = "missing_atm"
        elif not np.isfinite([left, right]).all():
            status = "missing_wing"
        values = {
            "atm_iv": atm,
            "left_iv": left,
            "right_iv": right,
            "atm_total_variance": requested[i, 1],
            "skew": (right - left) / (2 * h),
            "curvature": (right + left - 2 * atm) / (h * h),
        }
        for key, value in values.items():
            feature_values[f"{key}_{day}d"] = float(value)
        summary = {"tenor_days": day, "status": status}
        summary.update({key: finite_float(v) for key, v in values.items()})
        if i:
            prev = tenors[i - 1]
            slope = (atm - iv[i - 1, 1]) * (365.0 / (day - prev))
            feature_values[f"atm_term_slope_{prev}d_{day}d"] = float(slope)
            summary["atm_term_slope"] = finite_float(slope)
        summaries.append(summary)

    warnings = []
    if info["excluded_quotes"]:
        warnings.append(
            f"Excluded {info['excluded_quotes']} quotes without status 'ok'."
        )
    if info["american_proxies"]:
        warnings.append(
            f"{info['american_proxies']} American quotes use European-equivalent IV. "
            "Early exercise can distort the surface and its consistency checks."
        )
    if info["duplicate_side_quotes"]:
        warnings.append(
            "Averaged repeated IV quotes within a strike, expiry and option side."
        )
    if info["itm_fallbacks"]:
        warnings.append(
            "Used in-the-money IV where the out-of-the-money side was absent."
        )
    if any(s["status"] != "ok" for s in summaries):
        warnings.append(
            "Some requested tenors lack coverage. No strike or time extrapolation was used."
        )
    if diagnostics["calendar_pairs_without_overlap"] or len(days) == 1:
        warnings.append(
            "Calendar comparisons require two expiries with overlapping strikes in log(K/F)."
        )
    if quoted["butterflies_checked"] == 0:
        warnings.append("No expiry has three usable strikes for a butterfly check.")
    if diagnostics["calendar_violations"] or any(
        checks["vertical_violations"] or checks["butterfly_violations"]
        for checks in (quoted, interpolated)
    ):
        warnings.append(
            "The mid-IV surface failed consistency checks. No quotes were repaired."
        )
    # Persist the grid convention beside the features. Equal tenor labels
    # alone are insufficient for comparing the wings across snapshots.
    frame = pd.DataFrame(
        [
            {
                "underlying": info["underlying"],
                "as_of": info["as_of"],
                "log_moneyness_step": h,
                **feature_values,
            }
        ]
    )
    return {
        **info,
        "as_of": info["as_of"].isoformat(),
        "n_expiries": len(days),
        "log_moneyness_step": h,
        "tenors": summaries,
        "diagnostics": diagnostics,
        "warnings": warnings,
        "features": frame,
    }


__all__ = ["analyze_option_surface"]
