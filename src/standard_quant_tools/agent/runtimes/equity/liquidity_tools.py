"""Build a reusable liquidity panel from one published daily equity tape."""

from __future__ import annotations

from collections import Counter

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.agent._tool_definitions import tool_registry
from standard_quant_tools.agent.runtimes.handoff import publish, resolve
from standard_quant_tools.equity.liquidity import MAX_PANEL_CELLS, equity_liquidity

from .models import _COMPACT, _RUN_ID
from .tools import _publish_scores


class EquityLiquidityInput(BaseModel):
    model_config = ConfigDict(**_COMPACT, allow_inf_nan=False)

    price_panel_ref: str = Field(
        ...,
        description="Daily sqt://price_panel/... from fetch_ohlcv_panel. Use a common currency and matched close/share-volume adjustment basis.",
    )
    symbol: str | None = Field(
        None,
        min_length=1,
        description="Required for a single fetch_ohlcv series with no entity column.",
    )
    window: int = Field(
        20,
        ge=2,
        le=MAX_PANEL_CELLS,
        description="Trailing sessions including today's completed bar.",
    )
    min_coverage: float = Field(
        0.8, ge=0, le=1, description="Minimum observed fraction of the window."
    )
    min_adv: float = Field(
        0.0, ge=0, description="Minimum average daily close times shares traded."
    )
    min_price: float = Field(0.0, ge=0)
    max_zero_volume_fraction: float = Field(1.0, ge=0, le=1)
    max_zero_return_fraction: float = Field(1.0, ge=0, le=1)
    max_amihud: float | None = Field(
        None,
        ge=0,
        description="Maximum mean absolute decimal return per million of traded notional.",
    )
    calendar: str | None = Field(
        None,
        min_length=1,
        description="Exchange calendar, e.g. XNYS. Omit to use the union of observed sessions.",
    )
    as_of: str | None = Field(
        None, description="Last completed daily session to include, YYYY-MM-DD."
    )
    run_id: str = Field(..., description=_RUN_ID)
    name: str = Field(
        ..., description="Prefix for metrics, eligibility and qualified ADV scores."
    )


class EquityLiquidityResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metrics_ref: str = Field(
        description="Daily equity_liquidity rows with entity, measurements, counts, eligibility and exclusion reasons."
    )
    eligibility_ref: str = Field(
        description="Binary score_panel, one for eligible and zero otherwise."
    )
    scores_ref: str | None = Field(
        None,
        description="Trailing ADV score_panel restricted to eligible names. Null if no session qualified.",
    )
    as_of: str
    n_names: int
    n_dates: int
    window: int
    n_available: int
    n_eligible: int
    rejected_by_reason: dict[str, int] = Field(
        description="Latest session. A security can fail several checks."
    )
    leaders: list[str] = Field(
        description="Up to ten eligible names on the latest session by descending ADV."
    )
    warnings: list[str]


def compute_equity_liquidity(input_data: EquityLiquidityInput) -> EquityLiquidityResult:
    """Screen every session using only bars observed by that session's close."""
    source = resolve(input_data.price_panel_ref, expect="price_panel")
    options = input_data.model_dump(exclude={"price_panel_ref", "run_id", "name"})
    frame = equity_liquidity(source, **options)
    producer = "compute_equity_liquidity"
    name = input_data.name
    run_id = input_data.run_id
    # The calculation returns the full session-major grid. View it wide
    # without building and sorting a multi-index for each publication.
    last_day = frame["date"].iloc[-1]
    latest = frame.loc[frame["date"] == last_day]
    columns = pd.Index(latest["entity"])
    sessions = pd.DatetimeIndex(frame["date"].iloc[:: len(columns)])

    def wide(field: str) -> pd.DataFrame:
        return pd.DataFrame(
            frame[field].to_numpy().reshape(len(sessions), len(columns)),
            index=sessions,
            columns=columns,
            copy=False,
        )

    mask = wide("eligible")
    leaders = latest.loc[latest["eligible"]].nlargest(10, "adv")
    counts = Counter(
        reason
        for reasons in latest["reasons"]
        for reason in reasons.split("|")
        if reason
    )
    warnings = [
        "These are closing observations. Trade on a later bar. Liquidity is "
        "estimated from close and share volume, with no FX or split conversion.",
        "Membership is limited to the supplied securities. Missing bars do not "
        "identify halts, delistings or short availability.",
    ]
    if input_data.calendar is None:
        warnings.append(
            "Using observed dates. Sessions absent for every ticker cannot be "
            "detected without an exchange calendar."
        )
    if input_data.as_of and str(last_day.date()) != input_data.as_of:
        warnings.append(
            f"The last session through {input_data.as_of} is {last_day.date()}."
        )
    if not len(leaders):
        warnings.append(
            "No security qualified on the last session. See rejected_by_reason."
        )
    metrics = publish(
        frame,
        kind="equity_liquidity",
        run_id=run_id,
        name=f"{name}_metrics",
        producer=producer,
    )
    eligibility = _publish_scores(
        mask.astype(float), run_id, f"{name}_eligible", producer
    )
    scores = None
    if frame["eligible"].any():
        qualified = wide("adv").where(mask)
        scores = _publish_scores(qualified, run_id, f"{name}_adv", producer)
    return EquityLiquidityResult(
        metrics_ref=metrics,
        eligibility_ref=eligibility,
        scores_ref=scores,
        as_of=str(last_day.date()),
        n_names=mask.shape[1],
        n_dates=mask.shape[0],
        window=input_data.window,
        n_available=int(latest["available"].sum()),
        n_eligible=int(latest["eligible"].sum()),
        rejected_by_reason=dict(counts),
        leaders=leaders["entity"].tolist(),
        warnings=warnings,
    )


TOOL_DEFS, TOOL_DISPATCH = tool_registry(
    [
        (
            compute_equity_liquidity,
            "Screen daily equity bars for tradability and publish liquidity measures, "
            "an eligibility mask and eligible ADV scores. Reads fetch_ohlcv_panel "
            "or a single fetch_ohlcv with symbol. Each completed session reports "
            "coverage, dollar volume, Amihud per million and zero-return and "
            "zero-volume fractions. Missing sessions break returns. An eligible "
            "name must trade today and pass every selected limit.",
            EquityLiquidityInput,
        )
    ]
)
