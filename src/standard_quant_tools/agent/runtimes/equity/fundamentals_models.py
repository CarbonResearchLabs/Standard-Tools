"""
Inputs and results of the equity runtime's fundamentals tools.

THESE TAKE A TICKER AND FETCH, unlike the selection tools beside them, which
take panels. Every figure is what the provider serves TODAY: Yahoo's
statements are the latest restated values with no filing date, so nothing
here is point in time, and every result that rests on them says so. A
history built from these figures would read later restatements into the
past; the point-in-time route is the modeling runtime's Polygon features.

Schemas are compact for the same reason as `models`: each byte is paid once
per tool in a runtime that shares one budget.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Literal, Optional, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

from standard_quant_tools.agent.runtimes._json_safe import ExplainsNulls
from standard_quant_tools.data.factory import ProviderName
from standard_quant_tools.equity.fundamentals import RATIO_DEFINITIONS
from standard_quant_tools.error import ValidationError

from .models import _COMPACT, Stat

Ratio = Literal[
    "pe",
    "pb",
    "ps",
    "ev_ebitda",
    "ev_sales",
    "p_fcf",
    "fcf_yield",
    "earnings_yield",
    "dividend_yield",
    "gross_margin",
    "operating_margin",
    "net_margin",
    "roa",
    "roe",
    "roic",
    "current_ratio",
    "debt_to_equity",
    "net_debt_to_ebitda",
    "interest_coverage",
    "asset_turnover",
    "revenue_growth",
    "eps_growth",
    "fcf_margin",
    "capex_to_revenue",
    "accruals_ratio",
]
assert set(get_args(Ratio)) == set(RATIO_DEFINITIONS), "Ratio drifted from the library"

_SYMBOL = "Ticker, e.g. 'AAPL'."
_SOURCE = "Data provider; None uses the default."
_FREQUENCY = "annual: the latest fiscal year. quarterly: the trailing four quarters."


def _iso_date(value: Optional[str], field: str) -> Optional[str]:
    if value is None:
        return None
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date().isoformat()
    except ValueError:
        raise ValidationError(
            f"{field}={value!r} is not a YYYY-MM-DD date, e.g. '2024-12-31'."
        ) from None


def _symbol(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValidationError("symbol is empty; pass a ticker such as 'AAPL'.")
    return value


class _SymbolInput(BaseModel):
    model_config = _COMPACT

    symbol: str = Field(..., min_length=1, max_length=32, description=_SYMBOL)
    source: Optional[ProviderName] = Field(None, description=_SOURCE)

    @field_validator("symbol")
    @classmethod
    def _clean(cls, value: str) -> str:
        return _symbol(value)


# ── get_financial_statements ─────────────────────────────────────────────


class StatementsInput(_SymbolInput):
    frequency: Literal["annual", "quarterly"] = "annual"
    periods: int = Field(8, ge=1, le=40, description="Most recent periods returned.")


class StatementPeriodRow(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")

    period_end: str
    filed: Optional[str] = Field(None, description="Filing date, when known.")
    items: Dict[str, Stat] = Field(
        default_factory=dict, description="Canonical line item -> value."
    )


class StatementsResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    frequency: str
    source: str
    point_in_time: bool
    currency: Optional[str] = None
    periods: List[StatementPeriodRow] = Field(default_factory=list)
    unmapped: List[str] = Field(
        default_factory=list, description="Provider labels with no canonical name."
    )
    warnings: List[str] = Field(default_factory=list)


# ── analyze_fundamentals ─────────────────────────────────────────────────


class FundamentalsInput(_SymbolInput):
    frequency: Literal["annual", "quarterly"] = Field("annual", description=_FREQUENCY)


class FundamentalsResult(ExplainsNulls):
    null_reasons = {"*": "an input it needs is missing or not meaningful; see warnings"}

    model_config = ConfigDict(extra="forbid")

    symbol: str
    as_of_period: Optional[str] = None
    basis: str
    market_cap: Stat = None
    enterprise_value: Stat = None
    ratios: Dict[str, Stat] = Field(default_factory=dict)
    definitions: Dict[str, str] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


# ── score_accounting_quality ─────────────────────────────────────────────


class AccountingQualityInput(_SymbolInput):
    altman_variant: Literal["public_manufacturer", "private", "non_manufacturer"] = (
        Field(
            "public_manufacturer",
            description="Altman Z model: original Z, Z' (private) or Z'' (non-manufacturer).",
        )
    )


class PiotroskiSummary(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")

    score: Optional[int] = None
    max_possible: int = 0
    signals: Dict[str, Optional[int]] = Field(
        default_factory=dict, description="Signal -> 1, 0, or null if not computable."
    )


class AltmanSummary(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")

    variant: str
    score: Stat = None
    zone: Optional[str] = None
    components: Dict[str, Stat] = Field(default_factory=dict)


class BeneishSummary(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")

    score: Stat = None
    flag: Optional[bool] = Field(None, description="Score above -1.78.")
    indices: Dict[str, Stat] = Field(default_factory=dict)
    missing_indices: List[str] = Field(default_factory=list)


class AccountingQualityResult(ExplainsNulls):
    null_reasons = {"*": "the statements lack an item it needs; see warnings"}

    model_config = ConfigDict(extra="forbid")

    symbol: str
    as_of_period: Optional[str] = None
    piotroski: PiotroskiSummary
    altman: AltmanSummary
    beneish: BeneishSummary
    sloan_accruals: Stat = Field(None, description="(NI - CFO) / average assets.")
    warnings: List[str] = Field(default_factory=list)


# ── compare_peer_fundamentals ────────────────────────────────────────────

DEFAULT_PEER_METRICS: List[str] = [
    "pe",
    "ev_ebitda",
    "fcf_yield",
    "gross_margin",
    "operating_margin",
    "roic",
    "revenue_growth",
    "debt_to_equity",
]


class PeerComparisonInput(_SymbolInput):
    peers: List[str] = Field(
        ..., min_length=1, max_length=40, description="Tickers to compare against."
    )
    metrics: List[Ratio] = Field(
        default_factory=lambda: list(DEFAULT_PEER_METRICS),
        min_length=1,
        max_length=25,
    )
    frequency: Literal["annual", "quarterly"] = Field("annual", description=_FREQUENCY)
    same_sector_only: bool = Field(
        False, description="Keep only peers in the target's provider sector."
    )

    @field_validator("peers")
    @classmethod
    def _peers(cls, value: List[str]) -> List[str]:
        cleaned = [_symbol(v) for v in value]
        if len(set(cleaned)) != len(cleaned):
            raise ValidationError(f"peers lists a ticker twice: {cleaned}.")
        return cleaned


class PeerMetric(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")

    target: Stat = None
    peer_median: Stat = None
    peer_count: int = 0
    percentile: Stat = Field(None, description="0..1 among peers and target.")
    robust_z: Stat = None
    relative: Stat = Field(None, description="target / median - 1.")
    favorable: Optional[bool] = None


class PeerComparisonResult(ExplainsNulls):
    null_reasons = {"*": "too few peers report it, or the target does not"}

    model_config = ConfigDict(extra="forbid")

    symbol: str
    group: Optional[str] = None
    peers_used: List[str] = Field(default_factory=list)
    failed: Dict[str, str] = Field(
        default_factory=dict, description="Ticker -> why it could not be scored."
    )
    metrics: Dict[str, PeerMetric] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


# ── get_corporate_actions / get_earnings_dates ───────────────────────────


class CorporateActionsInput(_SymbolInput):
    start_date: Optional[str] = Field(None, description="YYYY-MM-DD.")
    end_date: Optional[str] = Field(None, description="YYYY-MM-DD.")

    @field_validator("start_date", "end_date")
    @classmethod
    def _dates(cls, value: Optional[str], info) -> Optional[str]:
        return _iso_date(value, info.field_name)


class Dividend(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")

    date: str
    amount: Stat = None


class Split(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")

    date: str
    ratio: Stat = Field(None, description="New shares per old, e.g. 4.0 for 4:1.")


class CorporateActionsResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str
    dividends: List[Dividend] = Field(default_factory=list)
    splits: List[Split] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class EarningsDatesInput(_SymbolInput):
    limit: int = Field(12, ge=1, le=100, description="Most recent announcements.")


class EarningsEvent(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")

    date: str
    eps_estimate: Stat = None
    eps_reported: Stat = None
    surprise_pct: Stat = None


class EarningsDatesResult(ExplainsNulls):
    null_reasons = {"*": "the provider has no figure for it, or it is still to come"}

    model_config = ConfigDict(extra="forbid")

    symbol: str
    events: List[EarningsEvent] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


# ── build_stock_tearsheet ────────────────────────────────────────────────


class TearsheetInput(_SymbolInput):
    benchmark: str = Field("SPY", min_length=1, max_length=32)
    end_date: Optional[str] = Field(
        None, description="YYYY-MM-DD the price history ends; default today."
    )

    @field_validator("end_date")
    @classmethod
    def _end(cls, value: Optional[str]) -> Optional[str]:
        return _iso_date(value, "end_date")


class TearsheetResult(ExplainsNulls):
    null_reasons = {"*": "the provider did not serve what it needs; see warnings"}

    model_config = ConfigDict(extra="forbid")

    symbol: str
    name: Optional[str] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    as_of: Optional[str] = None
    price: Dict[str, Stat] = Field(
        default_factory=dict,
        description="Return, volatility, beta, drawdown, momentum over a year.",
    )
    valuation: Dict[str, Stat] = Field(default_factory=dict)
    quality: Dict[str, Stat] = Field(default_factory=dict)
    growth: Dict[str, Stat] = Field(default_factory=dict)
    balance_sheet: Dict[str, Stat] = Field(default_factory=dict)
    accounting_scores: Dict[str, Stat] = Field(default_factory=dict)
    next_earnings_date: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


__all__ = [
    "AccountingQualityInput",
    "AccountingQualityResult",
    "CorporateActionsInput",
    "CorporateActionsResult",
    "DEFAULT_PEER_METRICS",
    "EarningsDatesInput",
    "EarningsDatesResult",
    "FundamentalsInput",
    "FundamentalsResult",
    "PeerComparisonInput",
    "PeerComparisonResult",
    "StatementsInput",
    "StatementsResult",
    "TearsheetInput",
    "TearsheetResult",
]
