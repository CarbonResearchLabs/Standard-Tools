"""Publish a point-in-time chain while keeping the quote rows on disk."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from standard_quant_tools.analysis.option_chain import build_option_chain as _build
from standard_quant_tools.analysis.options import MAX_RATE

BUILD_OPTION_CHAIN_DESCRIPTION = (
    "Build a single-underlying option chain as of a timezone-aware instant from "
    "local CSV or Parquet quotes and contract terms. Screen stale, crossed and "
    "wide quotes. Publish an option_chain reference with bid, midpoint and ask "
    "IV, forward moneyness and midpoint Greeks. American contracts require "
    "explicit opt-in to a European approximation. Inspect status counts before "
    "using the result."
)


class BuildOptionChainInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    quotes_path: str = Field(
        min_length=1,
        description=(
            "CSV or Parquet under SQT_RUNS_DIR or SQT_EXTERNAL_DIRS with contract_id "
            "(string), quote_time, available_time, bid and ask per unit. Include "
            "the terms from definitions_path on each quote when omitting that "
            "file. Every timestamp needs an explicit timezone. If both timestamps "
            "tie per contract, include nonnegative integer quote_sequence in "
            "original feed order. The highest sequence wins ties."
        ),
    )
    definitions_path: str | None = Field(
        None,
        min_length=1,
        description=(
            "Optional second CSV or Parquet with contract_id, available_time and "
            "terms underlying, expiry_time, strike, option_type (call or put), "
            "exercise_style (european or american) and multiplier. A terms update "
            "takes effect at publication and requires a fresh quote."
        ),
    )
    as_of: str = Field(
        min_length=1,
        description="Decision instant with explicit timezone, e.g. 2025-06-02T14:30:00Z. Expiry clock is ACT/365F.",
    )
    underlying: str = Field(
        min_length=1,
        description="Exact identifier of the single underlying on this tape.",
    )
    spot: float = Field(
        gt=0,
        le=1e12,
        description="Underlying price known at as_of on the same basis as the strikes.",
    )
    risk_free_rate: float = Field(
        ge=-MAX_RATE,
        le=MAX_RATE,
        description="Continuously compounded annual risk-free rate at as_of, as a decimal.",
    )
    dividend_yield: float = Field(
        0.0,
        ge=-MAX_RATE,
        le=MAX_RATE,
        description="Continuous annual dividend yield at as_of, as a decimal.",
    )
    max_quote_age: str = Field(
        min_length=1,
        description="Maximum elapsed time since the quote event, e.g. '30s' or '2min'.",
    )
    max_relative_spread: float | None = Field(
        None,
        ge=0,
        le=2,
        description="Optional maximum (ask - bid) / mid as a fraction.",
    )
    approximate_american: bool = Field(
        False,
        description="Permit European BSM for American contracts, omitting early exercise.",
    )
    min_contracts: int = Field(
        1,
        ge=1,
        description="Refuse publication below this many usable contracts across all expiries.",
    )
    run_id: str = Field(min_length=1, description="Groups this workflow's artifacts.")
    name: str = Field(min_length=1, description="Fresh artifact name within the run.")


class _ChainDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    underlying: str
    as_of: str
    available_quotes: int
    usable_contracts: int
    usable_expiries: int
    american_approximations: int
    status_counts: dict[str, int]


class BuildOptionChainResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref: str = Field(
        description="Published option_chain reference. Only status='ok' rows passed all screens."
    )
    rows: int = Field(
        description="One row per observed contract, including rejected quotes."
    )
    diagnostics: _ChainDiagnostics
    warnings: list[str]


def build_option_chain(input_data: BuildOptionChainInput) -> BuildOptionChainResult:
    """Read fenced files, build the chain and publish exactly one immutable snapshot."""
    from standard_quant_tools.agent.runtimes import handoff
    from standard_quant_tools.modeling.agent.panel_io import read_tape

    string_columns = ("contract_id", "underlying", "option_type", "exercise_style")
    quotes = read_tape(input_data.quotes_path, string_columns=string_columns)
    definitions = (
        read_tape(input_data.definitions_path, string_columns=string_columns)
        if input_data.definitions_path is not None
        else None
    )
    result = _build(
        quotes,
        definitions=definitions,
        **input_data.model_dump(
            exclude={"quotes_path", "definitions_path", "run_id", "name"}
        ),
    )
    panel = result["panel"]
    return BuildOptionChainResult(
        ref=handoff.publish(
            panel,
            "option_chain",
            input_data.run_id,
            input_data.name,
            producer="build_option_chain",
        ),
        rows=len(panel),
        diagnostics=result["diagnostics"],
        warnings=result["warnings"],
    )
