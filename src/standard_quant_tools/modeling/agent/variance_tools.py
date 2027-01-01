"""Agent access to the maturity-matched implied and realized variance panel."""

from __future__ import annotations

from typing import Annotated

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from standard_quant_tools.error import ValidationError

from ..dataset.records import read_dataset_meta
from ..derivative_variance import implied_realized_variance_panel as _compare
from .models import RegisterExternalPanelResult
from .panel_io import read_tape, register_panel, save_panel

IMPLIED_REALIZED_VARIANCE_PANEL_DESCRIPTION = (
    "Compare supplied option IV or European bid/ask prices with realized "
    "variance on an exact, timezone-aware underlying schedule. Read local "
    "CSV or Parquet tapes and return coverage and the panel path. Set "
    "horizon and interval to register mean squared one-bar log returns as "
    "future_realized_variance with publication-time purging for run_model_experiment."
)

_Path = Annotated[str, Field(min_length=1)]
_Grid = Annotated[list[str], Field(min_length=2)]
_EntityGrids = Annotated[dict[str, _Grid], Field(min_length=1)]


class ImpliedRealizedVariancePanelInput(BaseModel):
    """A quote tape, an underlying tape and their intended sampling schedule."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    quotes_path: _Path = Field(
        description=(
            "CSV or Parquet under SQT_RUNS_DIR or SQT_EXTERNAL_DIRS with entity, "
            "quote_time, available_time, expiry_time and annual decimal "
            "implied_volatility (optional bid_iv and ask_iv), or European bid, "
            "ask, strike, option_type (call or put), risk_free_rate and "
            "dividend_yield in annual continuously compounded decimals. Supply "
            "distinct contract_id strings for simultaneous contracts."
        )
    )
    observations_path: _Path = Field(
        description=(
            "CSV or Parquet in an allowed directory with entity, observation_time, "
            "available_time and positive price. All times on both tapes and the "
            "grid must have explicit time zones."
        )
    )
    observation_grid: _Grid | _EntityGrids | _Path = Field(
        description=(
            "Expected instants in strictly increasing order, including exact "
            "quote and expiry times. Supply a list of ISO timestamps, a mapping "
            "from entity to lists, or an allowed CSV or Parquet path with "
            "observation_time and optionally entity. Use the intended schedule "
            "so missing observations can be detected."
        )
    )
    as_of: str | None = Field(
        default=None,
        min_length=1,
        description="Include only data published by this timezone-aware ISO timestamp.",
    )
    year_days: float = Field(
        default=365.0,
        ge=1,
        le=366,
        description="Days per year for annualization on the elapsed-time clock.",
    )
    horizon: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Set with interval to register a future_realized_variance dataset. "
            "Every quote must span this many grid intervals. Registration "
            "requires one contract per entity and decision time. Omit both "
            "fields to retain an unrestricted comparison panel."
        ),
    )
    interval: str | None = Field(
        default=None,
        min_length=1,
        pattern=r"\S",
        description="Sampling interval of one grid bar, such as '1d' or '5m'.",
    )

    @model_validator(mode="after")
    def _registration_parameters(self) -> ImpliedRealizedVariancePanelInput:
        if (self.horizon is None) != (self.interval is None):
            raise ValueError("Supply horizon and interval together for registration.")
        return self


class _VarianceDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    input_quotes: int
    as_of: str | None
    available_quotes: int
    complete_quotes: int
    distinct_complete_windows: int
    status_counts: dict[str, int]
    iv_source: str
    year_days: float
    variance_units: str
    total_variance_units: str
    mean_quote_variance_spread: float | None
    weighting: str


class ImpliedRealizedVariancePanelResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_path: str | None = Field(
        description=(
            "Parquet with every available quote in input order, its status, "
            "implied and realized variance, spreads and label_available_time. "
            "Spreads are implied minus realized in annualized variance units. "
            "Null when no quote was available."
        )
    )
    diagnostics: _VarianceDiagnostics
    dataset_id: str | None = Field(
        default=None,
        description="When registered, pass this dataset to run_model_experiment.",
    )
    data_hash: str | None = Field(
        default=None,
        description="Verified content hash of the registered modeling dataset.",
    )
    feature_ids: list[str] = Field(default_factory=list)
    target_id: str | None = Field(
        default=None,
        description=(
            "Registered target measured as mean squared one-bar log returns, "
            "without annualization. Purging uses the last publication time."
        ),
    )
    warnings: list[str] = Field(default_factory=list)


def _schedule(grid: _Grid | _EntityGrids | _Path):
    """Preserve supplied order and gaps, including on a per-entity schedule."""
    if not isinstance(grid, str):
        return grid

    frame = read_tape(grid, string_columns=("entity",))
    if "observation_time" not in frame or frame.empty:
        raise ValidationError(
            "The observation_grid file needs rows with an observation_time column."
        )
    if "entity" not in frame:
        return frame["observation_time"]
    if not all(isinstance(x, str) and x.strip() for x in frame["entity"]):
        raise ValidationError("observation_grid.entity must contain nonempty strings.")
    return {
        entity: group["observation_time"]
        for entity, group in frame.groupby("entity", sort=False, observed=True)
    }


def _register(
    panel: pd.DataFrame, *, horizon: int, interval: str, has_bounds: bool
) -> RegisterExternalPanelResult:
    """Expose only information known at entry to the experiment engine."""
    if not panel["status"].eq("ok").any():
        raise ValidationError(
            "No complete quote window to register. Omit horizon and interval "
            "to inspect coverage and missing observations."
        )
    if panel["expected_observations"].ne(horizon + 1).any():
        raise ValidationError(
            f"Every window must span horizon={horizon} grid intervals for "
            "registration. Compare mixed maturities without horizon and interval."
        )
    if panel.duplicated(["entity", "quote_time"]).any():
        raise ValidationError(
            "Registration needs one contract per entity and quote_time. "
            "Omit horizon and interval to compare simultaneous contracts."
        )
    if panel["quote_time"].nunique() < 2:
        raise ValidationError(
            "Registration needs at least two distinct quote times. Omit "
            "horizon and interval to compare a single decision time."
        )

    # The registry's future_realized_variance is the mean of squared one-bar
    # increments. Dividing the existing total keeps it in those units even on
    # grids spanning weekends or daylight-saving transitions.
    panel["realized_variance_per_bar"] = panel["realized_total_variance"] / horizon
    features = ["entry_price", "year_fraction", "implied_variance"]
    if has_bounds:
        features.extend(["bid_implied_variance", "ask_implied_variance"])
    return register_panel(
        panel,
        source="implied_realized_variance_panel",
        registration={
            "horizon": horizon,
            "interval": interval,
            "date_column": "quote_time",
            "target_column": "realized_variance_per_bar",
            "target_type": "future_realized_variance",
            "label_end_column": "label_available_time",
            "feature_columns": features,
        },
    )


def implied_realized_variance_panel(
    input_data: ImpliedRealizedVariancePanelInput,
) -> ImpliedRealizedVariancePanelResult:
    """Compare local quote and mark tapes, optionally registering a fixed horizon."""
    quotes = read_tape(input_data.quotes_path, string_columns=("entity", "contract_id"))
    observations = read_tape(input_data.observations_path, string_columns=("entity",))
    comparison = _compare(
        quotes,
        observations,
        observation_grid=_schedule(input_data.observation_grid),
        year_days=input_data.year_days,
        as_of=input_data.as_of,
    )
    panel = comparison["panel"]
    diagnostics = _VarianceDiagnostics.model_validate(comparison["diagnostics"])
    if input_data.horizon is None or input_data.interval is None:
        if panel.empty:
            return ImpliedRealizedVariancePanelResult(
                source_path=None,
                diagnostics=diagnostics,
                warnings=["No available quotes. No panel was written."],
            )
        return ImpliedRealizedVariancePanelResult(
            source_path=save_panel(panel, name="implied_realized_variance_panel"),
            diagnostics=diagnostics,
        )

    registered = _register(
        panel,
        horizon=input_data.horizon,
        interval=input_data.interval,
        has_bounds="bid_iv" in quotes or "bid" in quotes,
    )
    meta, _ = read_dataset_meta(registered.dataset_id)
    return ImpliedRealizedVariancePanelResult(
        source_path=registered.source_path,
        diagnostics=diagnostics,
        dataset_id=registered.dataset_id,
        data_hash=meta["data_hash"],
        feature_ids=registered.feature_ids,
        target_id=registered.target_id,
        warnings=registered.warnings,
    )


__all__ = [
    "IMPLIED_REALIZED_VARIANCE_PANEL_DESCRIPTION",
    "ImpliedRealizedVariancePanelInput",
    "ImpliedRealizedVariancePanelResult",
    "implied_realized_variance_panel",
]
