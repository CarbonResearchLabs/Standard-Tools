"""Turn the corporate action tool's dated rows into reusable equity returns."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.agent._tool_definitions import tool_registry
from standard_quant_tools.agent.runtimes.handoff import publish, resolve
from standard_quant_tools.equity.total_returns import (
    DividendBasis,
    PriceBasis,
)
from standard_quant_tools.equity.total_returns import (
    build_equity_total_returns as _returns,
)

from .fundamentals_models import CorporateActionsResult
from .models import _RUN_ID


class EquityTotalReturnsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    price_panel_ref: str = Field(
        description="Daily OHLCV price_panel reference. Dividend-adjusted prices are refused."
    )
    actions: list[CorporateActionsResult] = Field(
        min_length=1,
        description="One get_corporate_actions result per symbol. Confirm completeness and express each dividend in the units of its ex-date close, after any split.",
    )
    price_basis: PriceBasis = Field(
        description="Apply splits only to raw closes. Split-adjusted prices require dividends on the same share basis."
    )
    dividend_basis: DividendBasis | None = Field(
        None,
        description="Required for cash. Use ex_date units after any same-day split for raw closes. Use split_adjusted units with the identical adjustment horizon for adjusted closes. Yahoo dividends already reflect later splits.",
    )
    symbol: str | None = Field(
        None, description="Required for a single price series without an entity column."
    )
    calendar: str | None = Field(
        None, description="Exchange calendar for gaps, e.g. XNYS."
    )
    as_of: str | None = Field(
        None, description="Last completed session date, YYYY-MM-DD."
    )
    run_id: str = Field(description=_RUN_ID)
    name: str = Field(description="Fresh name for this returns panel.")


class EquityTotalReturnsResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    returns_ref: str
    sessions: int
    securities: int
    applied_splits: int
    applied_dividends: int
    skipped_action_dates: int
    outside_action_dates: int
    warnings: list[str]


def build_equity_total_returns(
    input_data: EquityTotalReturnsInput,
) -> EquityTotalReturnsResult:
    panel = resolve(input_data.price_panel_ref, expect="price_panel")
    result = _returns(
        panel, **input_data.model_dump(exclude={"price_panel_ref", "run_id", "name"})
    )
    returns = result.pop("returns")
    ref = publish(
        returns,
        "returns_panel",
        input_data.run_id,
        input_data.name,
        producer="build_equity_total_returns",
    )
    return EquityTotalReturnsResult(
        returns_ref=ref, sessions=len(returns), securities=returns.shape[1], **result
    )


TOOL_DEFS, TOOL_DISPATCH = tool_registry(
    [
        (
            build_equity_total_returns,
            "Compute shareholder returns from daily equity prices and ex-date splits and dividends. "
            "Uses one action schedule per security and publishes a returns_panel for factors, sector studies and portfolio risk. "
            "Use prices without dividend adjustment and specify whether splits are already reflected. Missing sessions break returns.",
            EquityTotalReturnsInput,
        )
    ]
)
