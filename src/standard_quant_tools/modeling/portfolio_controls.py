"""Align decisions and constraints with the market the book can trade."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from standard_quant_tools.backtest.valuation import bounded_valuation_calendar
from standard_quant_tools.error import ValidationError

from .specs import PortfolioSimSpec, PredictionTransformSpec


def execution_inputs(
    prices: dict[str, pd.DataFrame], spec: PortfolioSimSpec
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Terms shared by single-model portfolios and combined sleeve replay."""
    kwargs = {
        "asset_cost_pct": spec.asset_cost_pct,
        "asset_adv_participation": spec.asset_adv_participation,
        "use_impact_model": spec.use_impact_model,
        "impact_coefficient": spec.impact_coefficient,
        "impact_lookback": spec.impact_lookback,
        "commission_model": spec.commission_model,
        "per_share_rate": spec.per_share_rate,
        "min_commission": spec.min_commission,
    }
    if spec.calendar_policy == "bounded_carry":
        prices, kwargs["tradable"] = bounded_valuation_calendar(
            prices, spec.max_stale_bars
        )
    return prices, kwargs


def check_names(
    spec: PredictionTransformSpec, names: list[str], costs: dict[str, float]
) -> None:
    """Check the whole universe once before slicing the daily cross-section."""
    available = set(names)
    for field, members in [
        ("max_trade_weight", spec.max_trade_weight),
        ("asset_cost_pct", costs),
        ("asset_quadratic_cost", spec.asset_quadratic_cost),
        *[(f"group {g}", group) for g, group in spec.groups.items()],
    ]:
        unknown = set(members) - available
        if unknown:
            raise ValidationError(f"{field} names unknown assets: {sorted(unknown)}")
    if spec.factor_loadings and set(spec.factor_loadings) != available:
        raise ValidationError(
            "factor_loadings must cover exactly the score panel's assets."
        )
    if any(not 0 <= cost <= 1 for cost in costs.values()):
        raise ValidationError("asset_cost_pct must be in [0, 1].")


def exposure_constraints(
    spec: PredictionTransformSpec, names: list[str]
) -> dict[str, Any]:
    """Absent names have zero exposure, including in entirely absent groups."""
    terms: dict[str, Any] = {}
    if spec.groups:
        live = set(names)
        groups = {}
        for group, members in spec.groups.items():
            present = [n for n in members if n in live]
            if present:
                groups[group] = present
            elif spec.group_min.get(group, 0) > 0 or spec.group_max.get(group, 0) < 0:
                raise ValidationError(
                    f"Cannot meet the exposure bound for absent group {group!r}."
                )
        if groups:
            terms.update(
                groups=groups,
                group_min={g: v for g, v in spec.group_min.items() if g in groups},
                group_max={g: v for g, v in spec.group_max.items() if g in groups},
            )
    if spec.factor_loadings:
        terms.update(
            factor_loadings={n: spec.factor_loadings[n] for n in names},
            exposure_min=spec.exposure_min or None,
            exposure_max=spec.exposure_max or None,
        )
    return terms


def trade_limits(
    spec: PredictionTransformSpec,
    names: list[str],
    start: np.ndarray,
    lower: float,
    upper: float,
) -> tuple[Any, Any]:
    if not spec.max_trade_weight:
        return lower, upper
    cap = np.array([spec.max_trade_weight.get(n, np.inf) for n in names])
    return np.maximum(lower, start - cap), np.minimum(upper, start + cap)


def timestamp_string(value: Any) -> str:
    stamp = pd.Timestamp(value)
    if stamp.tz is None and stamp == stamp.normalize():
        return stamp.date().isoformat()
    return stamp.isoformat()
