"""Shared return streams for factor estimation and candidate screening."""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from standard_quant_tools.agent.runtimes.streams import (
    _panel,
    columns_only_with_ref,
    dated_streams,
    exactly_one_source,
    finite_dated_streams,
    returns_ref_streams,
)
from standard_quant_tools.error import ValidationError

MAX_ASSETS = 1000
MAX_FACTORS = 50


def _side(
    inline: Optional[Dict[str, Dict[str, float]]],
    ref: Optional[str],
    columns: Optional[List[str]],
    what: str,
    inline_field: str,
    ref_field: str,
) -> Dict[str, Any]:
    """One side's series, as dated Series by name: the inline values, or the
    reference's columns (those named in `columns`, in that order)."""
    if ref is None:
        assert inline is not None  # one of the two, by the model
        return dated_streams(inline, what=what, field=inline_field)
    return returns_ref_streams(ref, what=what, columns=columns, field=ref_field)


class FactorSources(BaseModel):
    model_config = ConfigDict(extra="forbid")

    _tool: ClassVar[str]
    _identity: ClassVar[str] = "an identity"

    returns: Optional[Dict[str, Dict[str, float]]] = Field(
        None,
        description="{asset: {ISO date: return}}; aligned with the factors on "
        "the dates they share.",
    )
    returns_ref: Optional[str] = Field(
        None, description="A returns_panel reference in place of returns."
    )
    columns: Optional[List[str]] = Field(
        None, min_length=1, description="returns_ref's assets; default all."
    )
    factors: Optional[Dict[str, Dict[str, float]]] = Field(
        None, description="{factor: {ISO date: return}}."
    )
    factors_ref: Optional[str] = Field(
        None, description="A returns_panel reference in place of factors."
    )
    factor_columns: Optional[List[str]] = Field(
        None, min_length=1, description="factors_ref's factors; default all."
    )

    @field_validator("returns", "factors")
    @classmethod
    def _finite_values(cls, v: Optional[Dict], info) -> Optional[Dict]:
        most = MAX_ASSETS if info.field_name == "returns" else MAX_FACTORS
        return finite_dated_streams(v, info.field_name, most=most)

    @model_validator(mode="after")
    def _one_source_each(self) -> "FactorSources":
        for inline, ref, columns in (
            ("returns", "returns_ref", "columns"),
            ("factors", "factors_ref", "factor_columns"),
        ):
            exactly_one_source(self, inline, ref, self._tool)
            columns_only_with_ref(self, columns, ref)
        return self

    def resolve_sources(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Resolve each distinct panel once, keeping the requested column order."""
        if self.returns_ref is not None and self.returns_ref == self.factors_ref:
            from standard_quant_tools.portfolio.streams import streams_from_panel

            panel = _panel(self.returns_ref, self._tool, "returns_ref")
            assets = streams_from_panel(panel, what=self._tool, columns=self.columns)
            factors = streams_from_panel(
                panel, what=self._tool, columns=self.factor_columns
            )
        else:
            assets = _side(
                self.returns,
                self.returns_ref,
                self.columns,
                self._tool,
                "returns",
                "returns_ref",
            )
            factors = _side(
                self.factors,
                self.factors_ref,
                self.factor_columns,
                self._tool,
                "factors",
                "factors_ref",
            )
        for side, values, most in (
            ("asset", assets, MAX_ASSETS),
            ("factor", factors, MAX_FACTORS),
        ):
            if len(values) > most:
                raise ValidationError(
                    f"{self._tool}: {len(values)} {side} series, more than the {most} one "
                    "call takes. Name the ones you want in columns or "
                    "factor_columns."
                )
        both = [name for name in assets if name in factors]
        if both:
            raise ValidationError(
                f"{self._tool}: {both[:5]} named both as an asset and as a factor. Each "
                "name is one series on the common calendar, and an asset regressed "
                f"on itself is {self._identity}; rename one side's series or leave it out."
            )
        return assets, factors
