"""Summarize daily equity studies and publish complete histories."""

from __future__ import annotations

from collections import Counter
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.agent._tool_definitions import tool_registry
from standard_quant_tools.agent.runtimes.handoff import publish, resolve
from standard_quant_tools.equity import studies
from standard_quant_tools.error import ValidationError

from .models import _BENCHMARK, _COMPACT, _NAME, _RETURNS, _RUN_ID
from .tools import _publish_scores, _read_panel


class _StudyInput(BaseModel):
    model_config = ConfigDict(**_COMPACT, allow_inf_nan=False)
    run_id: str = Field(..., description=_RUN_ID)
    name: str = Field(..., description=_NAME)
    as_of: str | None = Field(
        None, description="Last completed session to include, YYYY-MM-DD."
    )


class _ParticipationInput(_StudyInput):
    eligibility_ref: str | None = Field(
        None,
        description="Binary eligibility_ref score_panel from compute_equity_liquidity. Missing names and dates are excluded.",
    )


def _mask(data: _ParticipationInput) -> pd.DataFrame | None:
    if data.eligibility_ref is None:
        return None
    return _read_panel(data.eligibility_ref, "score_panel", "eligibility_ref")


class MarketBreadthInput(_ParticipationInput):
    price_panel_ref: str = Field(
        ...,
        description="Wide daily closing prices or stacked OHLCV from fetch_ohlcv_panel.",
    )
    trend_window: int = Field(50, ge=2, le=5000)
    high_window: int = Field(
        252,
        ge=2,
        le=5000,
        description="Preceding closes for strict highs and lows, excluding today.",
    )
    thrust_window: int = Field(
        10,
        ge=2,
        le=5000,
        description="Exponential smoothing span and maximum sessions between thresholds.",
    )
    thrust_low: float = Field(0.4, ge=0, le=1)
    thrust_high: float = Field(0.615, ge=0, le=1)
    calendar: str | None = Field(
        None, description="Named exchange sessions. Omit for the observed union."
    )


class MarketBreadthResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    breadth_ref: str
    as_of: str
    n_dates: int
    observed: int
    return_count: int
    advancers: int
    decliners: int
    unchanged: int
    advance_fraction: float | None
    advance_decline_line: float | None
    trend_count: int
    above_trend_fraction: float | None
    breakout_count: int
    new_highs: int
    new_lows: int
    oscillator: float | None
    thrust: bool
    warnings: list[str]


def analyze_market_breadth(input_data: MarketBreadthInput) -> MarketBreadthResult:
    source = resolve(input_data.price_panel_ref, expect="price_panel")
    options = input_data.model_dump(
        exclude={"price_panel_ref", "eligibility_ref", "run_id", "name"}
    )
    out = studies.analyze_market_breadth(
        source, eligibility=_mask(input_data), **options
    )
    last = out.iloc[-1]
    warnings = [
        "The eligible universe is measured at the close. A changing count can move breadth independently of prices."
    ]
    if input_data.eligibility_ref is None:
        warnings.append(
            "Using every supplied security. A present-day list can omit delisted names."
        )
    if any(last[key] == 0 for key in ("return_count", "trend_count", "breakout_count")):
        warnings.append(
            "A zero denominator means no eligible complete windows. Counts of zero highs or lows then carry no signal."
        )
    if pd.isna(last.oscillator):
        warnings.append(
            "The oscillator needs a full run of sessions with at least one advance or decline."
        )
    ref = publish(
        out,
        kind="analytic_frame",
        run_id=input_data.run_id,
        name=input_data.name,
        producer="analyze_market_breadth",
    )
    return MarketBreadthResult(
        breadth_ref=ref,
        as_of=str(out.index[-1].date()),
        n_dates=len(out),
        warnings=warnings,
        **{key: None if pd.isna(value) else value for key, value in last.items()},
    )


class _SectorChange(BaseModel):
    model_config = _COMPACT
    entity: str = Field(..., min_length=1)
    sector: str | None = Field(..., description="Use null for a removal.")
    effective_date: str
    available_date: str = Field(
        ..., description="Publication date. Used no earlier than the next day."
    )


class SectorRotationInput(_ParticipationInput):
    returns_ref: str = Field(..., description=_RETURNS)
    groups: dict[str, str] | None = Field(
        None, description="Fixed ticker-to-sector map. Supply this or sector_history."
    )
    sector_history: list[_SectorChange] | None = Field(
        None,
        min_length=1,
        max_length=100000,
        description="Dated classification changes with effective and publication dates.",
    )
    benchmark: str | None = Field(
        None,
        description="Benchmark column excluded from sectors. Default is the equal-weight mapped, eligible universe.",
    )
    window: int = Field(20, ge=2, le=5000)
    min_members: int = Field(
        2,
        ge=1,
        le=100000,
        description="Minimum valid constituent returns per sector per session.",
    )


class SectorRotationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rotation_ref: str
    scores_ref: str = Field(
        description="Each column is a sector, scored by compounded excess return."
    )
    as_of: str
    n_sectors: int
    n_dates: int
    leaders: dict[str, float] = Field(
        description="Up to ten largest excess returns on the final session."
    )
    leadership_changes: int
    warnings: list[str]


def measure_sector_rotation(input_data: SectorRotationInput) -> SectorRotationResult:
    returns = _read_panel(input_data.returns_ref, "returns_panel", "returns_ref")
    options = input_data.model_dump(
        exclude={"returns_ref", "eligibility_ref", "run_id", "name"}
    )
    out = studies.measure_sector_rotation(
        returns, eligibility=_mask(input_data), **options
    )
    scores = (
        out.reset_index(drop=True)
        .assign(date=out.index)
        .pivot(index="date", columns="sector", values="excess_return")
    )
    if not scores.notna().any().any():
        raise ValidationError(
            f"0 complete sector windows. Need {input_data.window} consecutive sessions with at least {input_data.min_members} members and a benchmark return."
        )
    last = scores.iloc[-1].dropna().nlargest(10)
    warnings = [
        "A sector compounds daily equal-weight returns, rebalanced across observed constituents. Tied leaders do not count as a handover."
    ]
    if input_data.groups is not None:
        warnings.append(
            "Static classifications apply to every date. Supply sector_history to respect reclassifications and their publication dates."
        )
    if input_data.eligibility_ref is not None:
        warnings.append(
            "Only prior-session eligibility controls which current returns enter the sector."
        )
    if last.empty:
        warnings.append(
            "No sector has a full window on the final session. The score history covers earlier dates."
        )
    producer = "measure_sector_rotation"
    ref = publish(
        out,
        kind="analytic_frame",
        run_id=input_data.run_id,
        name=f"{input_data.name}_rotation",
        producer=producer,
    )
    scores_ref = _publish_scores(
        scores, input_data.run_id, f"{input_data.name}_scores", producer
    )
    return SectorRotationResult(
        rotation_ref=ref,
        scores_ref=scores_ref,
        as_of=str(scores.index[-1].date()),
        n_sectors=scores.shape[1],
        n_dates=scores.shape[0],
        leaders=last.to_dict(),
        leadership_changes=int(out.new_leader.sum()),
        warnings=warnings,
    )


class _EarningsRelease(BaseModel):
    model_config = ConfigDict(**_COMPACT, allow_inf_nan=False)
    ticker: str = Field(..., min_length=1)
    date: str = Field(
        ...,
        description="Announcement date in the trading session calendar, YYYY-MM-DD.",
    )
    timing: Literal["before_open", "after_close", "unknown"] = "unknown"
    surprise: float = Field(
        ...,
        description="First reported EPS minus strictly prior consensus for the same fiscal period.",
    )


class EarningsDriftInput(_StudyInput):
    returns_ref: str = Field(..., description=_RETURNS)
    events: list[_EarningsRelease] = Field(..., min_length=1, max_length=5000)
    benchmark: str | None = Field(None, description=_BENCHMARK)
    model: Literal["market", "market_adjusted", "mean_adjusted"] = "market_adjusted"
    horizons: list[int] = Field(
        default_factory=lambda: [1, 5, 20],
        min_length=1,
        max_length=12,
        description="Distinct post-reaction sessions from 1 to 252.",
    )
    neutral_band: float = Field(
        0.0,
        ge=0,
        description="Absolute EPS surprise at or below this goes in the inline bucket.",
    )
    min_estimation: int = Field(
        20,
        ge=3,
        le=250,
        description="Minimum usable sessions in the preceding 250 sessions.",
    )


class _BucketSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    n_events: int
    mean_reaction: float
    mean_post_car: dict[str, float]
    median_post_car: dict[str, float]


class EarningsDriftResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    events_ref: str
    n_events: int
    n_used: int
    skipped_by_reason: dict[str, int]
    buckets: dict[str, _BucketSummary]
    warnings: list[str]


def analyze_earnings_drift(input_data: EarningsDriftInput) -> EarningsDriftResult:
    returns = _read_panel(input_data.returns_ref, "returns_panel", "returns_ref")
    options = input_data.model_dump(exclude={"returns_ref", "run_id", "name"})
    study = studies.analyze_earnings_drift(returns, **options)
    events = study["events"]
    buckets = {}
    fields = [f"post_car_{h}" for h in sorted(input_data.horizons)]
    for label, group in events.groupby("bucket", sort=True):
        buckets[label] = _BucketSummary(
            n_events=len(group),
            mean_reaction=group.reaction.mean(),
            mean_post_car=group[fields].mean().to_dict(),
            median_post_car=group[fields].median().to_dict(),
        )
    skipped = Counter(x["reason"].split(":")[0] for x in study["skipped"])
    ref = publish(
        events,
        kind="analytic_frame",
        run_id=input_data.run_id,
        name=input_data.name,
        producer="analyze_earnings_drift",
    )
    return EarningsDriftResult(
        events_ref=ref,
        n_events=len(input_data.events),
        n_used=len(events),
        skipped_by_reason=dict(skipped),
        buckets=buckets,
        warnings=study["warnings"],
    )


TOOL_DEFS, TOOL_DISPATCH = tool_registry(
    [
        (
            analyze_market_breadth,
            "Measure equity market participation from a daily price panel and publish the full breadth history. "
            "Counts advances, declines, unchanged closes, moving-average participation and fresh highs and lows with separate denominators. "
            "Reports a smoothed breadth thrust and accepts the eligibility mask from compute_equity_liquidity.",
            MarketBreadthInput,
        ),
        (
            measure_sector_rotation,
            "Rank sectors by compounded excess return and publish the rotation history and sector score panel. "
            "Supply static groups or dated sector_history. Tracks advancing constituents, rank changes and transfers of leadership. "
            "An optional eligibility mask takes effect on the next return.",
            SectorRotationInput,
        ),
        (
            analyze_earnings_drift,
            "Separate earnings reaction from subsequent abnormal returns by surprise bucket. "
            "Before-open releases count that session. After-close and uncertain releases start on the next session. "
            "Measures drift from session +1 on a common sample through the longest horizon and publishes individual event outcomes.",
            EarningsDriftInput,
        ),
    ]
)
