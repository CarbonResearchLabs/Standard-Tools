"""Look through sleeve allocations and execute one netted account."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.agent.runtimes import handoff
from standard_quant_tools.audit.hashing import canonical_frame_hash
from standard_quant_tools.backtest.financing import _compact_schema
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.model_sleeves import replay_model_sleeves as _replay
from standard_quant_tools.modeling.specs import PortfolioSimSpec


class ReplayModelSleevesInput(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra=_compact_schema)

    sleeve_weights_refs: Dict[str, str] = Field(
        ...,
        min_length=2,
        max_length=20,
        description="Sleeve name to underlying weight_panel reference, e.g. each target_weights_ref from build_model_sleeves.",
    )
    allocations_ref: str = Field(
        ...,
        description="weight_panel with the same sleeves as columns. Each row is a decision as of that bar, executed under portfolio.fill_price.",
    )
    price_panel_ref: str = Field(
        ...,
        description="Stacked price_panel from fetch_ohlcv_panel, indexed by timestamp with entity and Close, plus Open for next_open fills.",
    )
    portfolio: PortfolioSimSpec = Field(
        default_factory=PortfolioSimSpec,
        description="Shared cash, costs, liquidity, financing, leverage and calendar policy.",
    )
    run_id: str = Field(
        ...,
        description="Run under which the replay's account and holdings are published.",
    )


class ModelSleeveReplayResult(BaseModel):
    equity_curve_ref: str
    target_weights_ref: str
    position_weights_ref: str = Field(
        ...,
        description="Actual marked weights per name at each close, after fills and costs.",
    )
    netting_ref: str = Field(
        ...,
        description="Per decision gross exposure before and after netting. Reduction is an exposure difference, not a cost saving.",
    )
    initial_capital: float
    final_equity: float
    cumulative_return: float
    mean_gross_reduction: float
    n_rebalances: int
    n_capped: int
    blocked_orders: Dict[str, int]
    assets: List[str]
    warnings: List[str]


def _weights(ref: str, price_dates: pd.DatetimeIndex) -> pd.DataFrame:
    frame = pd.DataFrame(handoff.resolve(ref, expect="weight_panel"))
    try:
        dates = [pd.Timestamp(value) for value in frame.index]
        aware = {date.tz is not None for date in dates}
        if len(aware) > 1 or (aware == {True} and price_dates.tz is None):
            raise ValueError("incompatible timezones")
        if aware == {True}:
            frame.index = pd.to_datetime(dates, utc=True).tz_convert(price_dates.tz)
        else:
            frame.index = pd.DatetimeIndex(dates, tz=price_dates.tz)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValidationError(
            f"{ref!r}: weight dates must match the price clock: {exc}"
        ) from exc
    return frame.sort_index()


def replay_model_sleeves(
    input_data: ReplayModelSleevesInput,
) -> ModelSleeveReplayResult:
    """Replay on the supplied bars, with no additional provider requests."""
    panel = handoff.resolve(input_data.price_panel_ref, expect="price_panel")
    if (
        not isinstance(panel.index, pd.DatetimeIndex)
        or "entity" not in panel
        or "Close" not in panel
        or panel["entity"].isna().any()
        or not all(isinstance(name, str) for name in panel["entity"].unique())
    ):
        raise ValidationError(
            "price_panel_ref needs timestamp-indexed OHLCV bars with entity and Close, as published by fetch_ohlcv_panel."
        )
    prices = {
        ticker: bars.drop(columns="entity").sort_index()
        for ticker, bars in panel.groupby("entity", sort=False, observed=True)
    }
    allocations = _weights(input_data.allocations_ref, panel.index)
    sleeve_weights = {
        name: _weights(ref, panel.index)
        for name, ref in input_data.sleeve_weights_refs.items()
    }
    result = _replay(
        prices, sleeve_weights, allocations, portfolio=input_data.portfolio
    )

    def publish(data, kind, name):
        frame = data.to_frame() if isinstance(data, pd.Series) else data
        return handoff.publish(
            data,
            kind,
            input_data.run_id,
            f"{name}_{canonical_frame_hash(frame)}",
            producer="replay_model_sleeves",
            overwrite=True,
        )

    log = result["rebalance_log"]
    warnings = list(result["warnings"])
    if input_data.portfolio.fill_price == "close":
        warnings.append(
            "Close fills assume the allocation and each sleeve target were known before that close."
        )
    return ModelSleeveReplayResult(
        equity_curve_ref=publish(
            result["equity_curve"], "equity_curve", "replay_equity"
        ),
        target_weights_ref=publish(
            result["target_weights"], "weight_panel", "replay_targets"
        ),
        position_weights_ref=publish(
            result["position_weights"], "weight_panel", "replay_positions"
        ),
        netting_ref=publish(result["netting"], "analytic_frame", "replay_netting"),
        initial_capital=input_data.portfolio.initial_capital,
        final_equity=result["final_equity"],
        cumulative_return=result["final_equity"] / input_data.portfolio.initial_capital
        - 1.0,
        mean_gross_reduction=float(result["netting"]["gross_reduction"].mean()),
        n_rebalances=len(log),
        n_capped=int(log["n_capped"].sum()),
        blocked_orders=result.get("blocked_orders", {}),
        assets=list(result["target_weights"].columns),
        warnings=warnings,
    )


TOOL_DEFS = [
    (
        "replay_model_sleeves",
        "Nets underlying positions across model sleeves and replays one shared account on a supplied OHLCV panel, publishing targets, holdings, exposure offsets and equity. "
        "Use build_model_sleeves target_weights_refs and a sleeve allocation weight_panel. "
        "Dates are decisions. Budgets carry forward, and inactive sleeves hold cash until their first target. "
        "Costs, liquidity and financing apply to net trades once.",
        ReplayModelSleevesInput,
    )
]
TOOL_DISPATCH = {
    "replay_model_sleeves": (replay_model_sleeves, ReplayModelSleevesInput)
}
