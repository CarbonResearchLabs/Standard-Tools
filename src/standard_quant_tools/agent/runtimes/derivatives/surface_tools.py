"""Publish comparable option features from a single reviewed chain."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.analysis import option_surface as surface
from standard_quant_tools.error import ValidationError

ANALYZE_OPTION_SURFACE_DESCRIPTION = (
    "Turn a build_option_chain reference into constant-maturity ATM IV, "
    "skew, curvature and term slopes at one decision time. Interpolate total "
    "variance within the observed strikes and expiries only. Check calendar, "
    "vertical spread and butterfly consistency before using the published "
    "option_surface feature row in join_point_in_time."
)


class OptionSurfaceInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    chain_ref: str = Field(
        min_length=1, description="The option_chain reference from build_option_chain."
    )
    tenors_days: list[int] = Field(
        default_factory=lambda: list(surface.DEFAULT_TENORS),
        min_length=1,
        max_length=surface.MAX_TENORS,
        description=(
            "Distinct calendar-day tenors in [1, 36500], default 30, 60 and 90. "
            "The surface needs ATM coverage for at least one requested tenor."
        ),
    )
    log_moneyness_step: float = Field(
        surface.DEFAULT_STEP,
        ge=surface.MIN_STEP,
        le=surface.MAX_STEP,
        description=(
            "Symmetric wing distance h in log(strike/forward). Skew uses the "
            "central IV difference over 2h and curvature the second difference over h squared."
        ),
    )
    run_id: str = Field(
        min_length=1, description="Groups the surface with related artifacts."
    )
    name: str = Field(min_length=1, description="Fresh artifact name within the run.")


class _Tenor(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    tenor_days: int
    status: Literal["ok", "outside_expiries", "missing_atm", "missing_wing"]
    atm_iv: float | None
    left_iv: float | None
    right_iv: float | None
    atm_total_variance: float | None
    skew: float | None
    curvature: float | None
    atm_term_slope: float | None = Field(
        None,
        description="ATM IV change per year from the previous requested tenor, if both are available.",
    )


class _StrikeChecks(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verticals_checked: int
    vertical_violations: int
    butterflies_checked: int
    butterfly_violations: int


class _CalendarGap(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    from_days: float
    to_days: float
    log_moneyness: float
    variance_change: float


class _Diagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quoted: _StrikeChecks
    interpolated: _StrikeChecks
    calendar_pairs: int
    calendar_pairs_without_overlap: int
    calendar_knots_checked: int
    calendar_violations: int
    observed_atm_expiries: int
    worst_calendar: _CalendarGap | None = None


class OptionSurfaceResult(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    surface_ref: str = Field(
        description="One wide feature row keyed by underlying and as_of. Pass as market_refs to join_point_in_time."
    )
    underlying: str
    as_of: str
    n_quotes: int
    excluded_quotes: int
    n_strikes: int = Field(description="Distinct expiry and strike pairs used.")
    duplicate_side_quotes: int
    paired_strikes: int
    itm_fallbacks: int
    american_proxies: int
    n_expiries: int
    log_moneyness_step: float
    tenors: list[_Tenor]
    diagnostics: _Diagnostics = Field(
        description="Checks on European-equivalent mid-IV curves. Trading costs and bid-ask spreads are excluded."
    )
    warnings: list[str]


def _resolve_chain(chain_ref: str):
    """Every chain consumer uses the same published snapshot contract."""
    from standard_quant_tools.agent.runtimes import handoff

    if not chain_ref.startswith("sqt://option_chain/"):
        raise ValidationError(
            "Expected 1 sqt://option_chain/<run_id>/<name> reference from build_option_chain."
        )
    return handoff.resolve(chain_ref, expect="option_chain")


def analyze_option_surface(input_data: OptionSurfaceInput) -> OptionSurfaceResult:
    """Keep the snapshot on disk and return a bounded summary by tenor."""
    from standard_quant_tools.agent.runtimes import handoff

    result = surface.analyze_option_surface(
        _resolve_chain(input_data.chain_ref),
        tenors_days=input_data.tenors_days,
        log_moneyness_step=input_data.log_moneyness_step,
    )
    frame = result.pop("features")
    ref = handoff.publish(
        frame,
        "option_surface",
        input_data.run_id,
        input_data.name,
        producer="analyze_option_surface",
    )
    return OptionSurfaceResult(surface_ref=ref, **result)
