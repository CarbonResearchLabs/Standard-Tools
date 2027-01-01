"""Register measured order outcomes using the same builder as the Python API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.error import ValidationError

from ..dataset.records import read_dataset_meta
from ..execution_labels import FillRule, Target, _duration
from ..execution_labels import build_execution_panel as _build_execution_panel
from .panel_io import read_tape, register_panel

BUILD_EXECUTION_PANEL_DESCRIPTION = (
    "Build a modeling dataset from submitted orders, fills and optional quotes. "
    "Choose fill_probability, censored time_to_fill, future_markout or "
    "adverse_selection. Returns a dataset_id for run_model_experiment and "
    "counts excluded orders by reason. Supply local CSV or Parquet files in "
    "the runs directory or SQT_EXTERNAL_DIRS and at least two distinct "
    "eligible submission times. Use register_external_panel if the labels "
    "are already computed."
)


class BuildExecutionPanelInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    orders_path: str = Field(
        min_length=1,
        description=(
            "Orders including unfilled ones. Columns order_id, entity, "
            "submitted_at, side (buy or sell), quantity and at least one of "
            "observed_until, cancelled_at or terminal_at per order. Optional "
            "limit_price. Use a consistent timezone convention across files, "
            "e.g. 2026-03-04T14:00:00Z."
        ),
    )
    fills_path: str = Field(
        min_length=1,
        description=(
            "Complete fill history over the order coverage periods. Columns "
            "order_id, filled_at, quantity and price. Include fill_id to "
            "distinguish otherwise identical prints."
        ),
    )
    target_type: Target = Field(
        description=(
            "fill_probability records fills under the observed cancellation "
            "policy. time_to_fill records elapsed seconds and a censoring "
            "indicator. future_markout measures side-signed return from fill "
            "VWAP to post-fill mid. adverse_selection uses the opposite sign "
            "and the pre-fill mid. The last two require quotes and a markout "
            "horizon and exclude unfilled orders."
        )
    )
    horizon: str = Field(
        min_length=1,
        description="Maximum wait after submission for a fill, e.g. '10s'.",
    )
    interval: str = Field(
        min_length=1,
        description=(
            "Nominal bar duration, e.g. '1s' or '100ms'. For irregular bars "
            "give the interval name and an explicit horizon_bars."
        ),
    )
    horizon_bars: int | None = Field(
        None,
        gt=0,
        strict=True,
        description=(
            "Nominal bar count for the fill horizon. Derived automatically "
            "when the horizon is a whole number of intervals. Actual label "
            "end times govern purging, including waits for markout quotes."
        ),
    )
    fill_rule: FillRule = Field(
        "first",
        description=(
            "first combines prints at the first fill instant. complete "
            "requires the full quantity and uses the order VWAP."
        ),
    )
    quotes_path: str | None = Field(
        None,
        min_length=1,
        description=(
            "Quotes with entity, observed_at, bid and ask. Include bid_size "
            "and ask_size together for depth and imbalance. Only quotes "
            "observed strictly before submission enter decision features."
        ),
    )
    max_quote_age: str | None = Field(
        None,
        min_length=1,
        description=(
            "Required with quotes. Maximum backward quote age and forward "
            "delay for the first eligible post-fill quote, e.g. '500ms'."
        ),
    )
    markout_horizon: str | None = Field(
        None,
        min_length=1,
        description=(
            "Delay after fill before measuring the mid, e.g. '2s'. Required "
            "only for future_markout and adverse_selection."
        ),
    )


class BuildExecutionPanelResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(description="Pass to run_model_experiment.")
    source_path: str = Field(description="Parquet file backing the registered dataset.")
    data_hash: str = Field(description="Content hash verified on every dataset load.")
    rows: int
    entities: list[str]
    feature_ids: list[str]
    target_id: str
    start: str
    end: str
    interval: str
    orders: int = Field(description="Orders supplied, including exclusions.")
    excluded_by_reason: dict[str, int] = Field(
        description="Counts of orders omitted from the registered dataset."
    )
    fill_rule: FillRule
    horizon: str
    horizon_bars: int
    max_quote_age: str | None
    markout_horizon: str | None
    warnings: list[str]


def _nominal_bars(args: BuildExecutionPanelInput) -> int:
    """Do not round a wall-clock horizon into a different training label."""
    wait = _duration(args.horizon, "horizon")
    interval = args.interval.strip()
    # An event-based panel can have a nominal count but no fixed clock.
    # For a fixed interval, use the same nanosecond parser as the builder.
    if interval.isalpha():
        bars = None
    else:
        count, remainder = divmod(wait, _duration(interval, "interval"))
        bars = None if remainder else count
    if bars is None:
        if args.horizon_bars is None:
            raise ValidationError(
                "Supply horizon_bars explicitly for an irregular interval or "
                "a fill horizon that is not a whole number of bars."
            )
        return args.horizon_bars
    if args.horizon_bars is not None and args.horizon_bars != bars:
        raise ValidationError(
            f"horizon_bars={args.horizon_bars} conflicts with horizon="
            f"{args.horizon!r} at interval={interval!r}. Expected {bars}."
        )
    return bars


def build_execution_panel(
    input_data: BuildExecutionPanelInput,
) -> BuildExecutionPanelResult:
    """Build, persist and register a dataset in one audited tool call."""
    bars = _nominal_bars(input_data)
    orders = read_tape(input_data.orders_path, string_columns=("order_id", "entity"))
    fills = read_tape(
        input_data.fills_path, string_columns=("order_id", "entity", "fill_id")
    )
    quotes = (
        read_tape(input_data.quotes_path, string_columns=("entity",))
        if input_data.quotes_path is not None
        else None
    )
    result = _build_execution_panel(
        orders,
        fills,
        target_type=input_data.target_type,
        horizon=input_data.horizon,
        fill_rule=input_data.fill_rule,
        quotes=quotes,
        markout_horizon=input_data.markout_horizon,
        max_quote_age=input_data.max_quote_age,
    )
    # Only the store chooses a destination. Keep feature, event and label
    # end column selection centralized in ExecutionPanel.registration_kwargs.
    registration = result.registration_kwargs(
        "", horizon_bars=bars, interval=input_data.interval.strip()
    )
    del registration["path"]
    registered = register_panel(
        result.panel, source="build_execution_panel", registration=registration
    )
    # The source file gets a new modification time on every replay. The
    # dataset hash covers the registered values independently of that time.
    meta, _ = read_dataset_meta(registered.dataset_id)
    return BuildExecutionPanelResult(
        dataset_id=registered.dataset_id,
        source_path=registered.source_path,
        data_hash=meta["data_hash"],
        rows=registered.rows,
        entities=registered.entities,
        feature_ids=registered.feature_ids,
        target_id=registered.target_id,
        start=registered.start,
        end=registered.end,
        interval=registered.interval,
        orders=len(orders),
        excluded_by_reason=result.excluded["reason"].value_counts().to_dict(),
        fill_rule=result.fill_rule,
        horizon=input_data.horizon,
        horizon_bars=bars,
        max_quote_age=input_data.max_quote_age,
        markout_horizon=input_data.markout_horizon,
        warnings=registered.warnings,
    )


__all__ = [
    "BUILD_EXECUTION_PANEL_DESCRIPTION",
    "BuildExecutionPanelInput",
    "BuildExecutionPanelResult",
    "build_execution_panel",
]
