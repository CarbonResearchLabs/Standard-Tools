"""
Inputs and results of the equity runtime's tools.

PANELS ARRIVE AS REFERENCES, small things inline. A returns panel or a
score panel is published by another tool (`fetch_returns_panel`, or a tool
here) and named by its `sqt://` reference, so nothing bulk crosses the
conversation; a sector map, a list of events, a set of weights are small
enough to be arguments. Every panel a tool here produces is published as a
`score_panel` ({ticker: {date: score}}, higher = more attractive), which is
the kind `construct_weights_from_scores`, `convert_reference` and every
evaluation tool here already read.

THE SCHEMAS ARE KEPT SHORT ON PURPOSE: field titles and model docstrings
are dropped from the advertised schema (`_COMPACT`), as the finance
runtime's are, because each byte is paid once per tool in a runtime that
shares one budget. The docstrings here are for readers of the code.
"""

from __future__ import annotations

from typing import Annotated, Dict, List, Literal, Optional

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from standard_quant_tools.agent.runtimes._json_safe import ExplainsNulls, finite_or_none
from standard_quant_tools.backtest.financing import _compact_schema
from standard_quant_tools.data.factory import ProviderName
from standard_quant_tools.equity.price_factors import FACTORS
from standard_quant_tools.error import ValidationError

Stat = Annotated[Optional[float], BeforeValidator(finite_or_none)]

_COMPACT = ConfigDict(extra="forbid", json_schema_extra=_compact_schema)

PriceFactor = Literal[
    "momentum_12_1",
    "reversal_1m",
    "low_volatility",
    "low_beta",
    "residual_momentum",
    "high_52w_proximity",
]
NormalizeStep = Literal["winsorize", "zscore", "rank", "group_demean", "residualize"]

#: The most names a call maps, ranks or groups. A cross-section wider than
#: this is a universe for `fetch_returns_panel` and a reference, not an
#: argument list.
MAX_NAMES = 1000

_RETURNS = "An `sqt://returns_panel/...` of simple daily returns (fetch_returns_panel)."
_SCORES = "An `sqt://score_panel/...`; higher = more attractive."
_BENCHMARK = (
    "A column of the returns panel to use as the market, excluded from the "
    "names scored (e.g. 'SPY'). Omitted: the equal-weighted mean of every "
    "column, which includes the names themselves."
)
_GROUPS = (
    "Ticker -> sector or industry (map_ticker_sectors). Names not in it have "
    "no group-relative value."
)
_SOURCE = "Data provider; None uses the default."
_RUN_ID = "Groups this workflow's references."
_NAME = "Names the published panel within the run."


def _unique(values: List, field: str) -> List:
    if len(set(values)) != len(values):
        raise ValidationError(f"{field} lists a value twice: {values}.")
    return values


# ── map_ticker_sectors ───────────────────────────────────────────────────


class MapTickerSectorsInput(BaseModel):
    """Tickers to classify, at the sector or industry level."""

    model_config = _COMPACT

    tickers: List[str] = Field(..., min_length=1, max_length=MAX_NAMES)
    level: Literal["sector", "industry"] = "sector"
    source: Optional[ProviderName] = Field(
        None, description="Data provider; None uses the default."
    )

    @field_validator("tickers")
    @classmethod
    def _tickers(cls, value: List[str]) -> List[str]:
        return _unique([t.strip() for t in value], "tickers")


class MapTickerSectorsResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: str
    groups: Dict[str, str] = Field(
        default_factory=dict, description="Ticker -> group, for the names mapped."
    )
    group_sizes: Dict[str, int] = Field(default_factory=dict)
    unmapped: List[str] = Field(
        default_factory=list,
        description="Names with no classification; never pooled into 'Unknown'.",
    )
    warnings: List[str] = Field(default_factory=list)


# ── compute_price_factors ────────────────────────────────────────────────


class PriceFactorsInput(BaseModel):
    model_config = _COMPACT

    returns_ref: str = Field(..., description=_RETURNS)
    factors: List[PriceFactor] = Field(
        default_factory=lambda: list(FACTORS), min_length=1, max_length=len(FACTORS)
    )
    benchmark: Optional[str] = Field(None, description=_BENCHMARK)
    run_id: str = Field(..., description=_RUN_ID)
    name: str = Field(
        ..., description="Prefix: each factor is published as <name>_<factor>."
    )

    @field_validator("factors")
    @classmethod
    def _factors(cls, value: List[str]) -> List[str]:
        return _unique(value, "factors")


class FactorSummary(ExplainsNulls):
    """One factor's panel: where it is, and who leads it on the last date."""

    model_config = ConfigDict(extra="forbid")

    ref: str
    lookback: int = Field(..., description="Trading days of history it needs.")
    first_date: Optional[str] = Field(
        None, description="The first date with a value; null if none."
    )
    leaders: List[str] = Field(
        default_factory=list, description="Top five on the last date."
    )
    laggards: List[str] = Field(
        default_factory=list, description="Bottom five on the last date."
    )


class PriceFactorsResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refs: Dict[str, str] = Field(
        default_factory=dict, description="Factor -> its published score panel."
    )
    factors: Dict[str, FactorSummary] = Field(default_factory=dict)
    benchmark: str
    as_of: Optional[str] = None
    n_dates: int = 0
    n_names: int = 0
    warnings: List[str] = Field(default_factory=list)


# ── rank_relative_strength ───────────────────────────────────────────────


class RelativeStrengthInput(BaseModel):
    model_config = _COMPACT

    returns_ref: str = Field(..., description=_RETURNS)
    windows: List[int] = Field(
        default_factory=lambda: [63, 126, 252],
        min_length=1,
        max_length=6,
        description="Lookbacks in trading days.",
    )
    benchmark: Optional[str] = Field(None, description=_BENCHMARK)
    groups: Optional[Dict[str, str]] = Field(None, description=_GROUPS)
    top_n: int = Field(20, ge=1, le=MAX_NAMES, description="Rows returned inline.")
    run_id: Optional[str] = Field(
        None, description="With name: publish the score panel."
    )
    name: Optional[str] = Field(None, description="With run_id.")

    @field_validator("windows")
    @classmethod
    def _windows(cls, value: List[int]) -> List[int]:
        for window in value:
            if not 5 <= window <= 2520:
                raise ValidationError(
                    f"windows holds {window}; each lookback must be 5 to 2520 "
                    "trading days."
                )
        return _unique(value, "windows")


class RelativeStrengthRow(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")

    ticker: str
    rank: Optional[int] = Field(
        None, description="1 = strongest; null when the name has no score."
    )
    score: Stat = Field(None, description="Mean percentile rank across windows.")
    group: Optional[str] = None
    excess: Dict[str, Stat] = Field(
        default_factory=dict, description="Window -> return less the benchmark's."
    )
    excess_vs_group: Dict[str, Stat] = Field(
        default_factory=dict,
        description="Window -> return less its group's median.",
    )


class RelativeStrengthResult(ExplainsNulls):
    null_reasons = {
        "excess": "the name lacks the window's history",
        "excess_vs_group": "the name has no group, or its group has one name",
        "score": "the name lacks history in every window",
    }

    model_config = ConfigDict(extra="forbid")

    benchmark: str
    as_of: Optional[str] = None
    n_names: int = 0
    rows: List[RelativeStrengthRow] = Field(default_factory=list)
    score_ref: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


# ── normalize_score_panel ────────────────────────────────────────────────


class NormalizeScoresInput(BaseModel):
    model_config = _COMPACT

    scores_ref: str = Field(..., description=_SCORES)
    steps: List[NormalizeStep] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="Applied in order, each within every date.",
    )
    groups: Optional[Dict[str, str]] = Field(
        None, description="group_demean: " + _GROUPS
    )
    exposure_refs: Optional[Dict[str, str]] = Field(
        None,
        description="residualize: exposure name -> score_panel ref, e.g. a "
        "low_beta panel from compute_price_factors.",
    )
    winsor_lower: float = Field(0.01, ge=0.0, lt=0.5)
    winsor_upper: float = Field(0.99, gt=0.5, le=1.0)
    run_id: str = Field(..., description=_RUN_ID)
    name: str = Field(..., description=_NAME)

    @field_validator("steps")
    @classmethod
    def _steps(cls, value: List[str]) -> List[str]:
        return _unique(value, "steps")


class NormalizeScoresResult(ExplainsNulls):
    null_reasons = {
        "*": "too few names on enough dates to measure it",
    }

    model_config = ConfigDict(extra="forbid")

    ref: str
    steps: List[str]
    n_dates: int = 0
    n_names: int = 0
    exposure_correlation: Dict[str, Stat] = Field(
        default_factory=dict,
        description="Exposure -> mean per-date correlation with the result.",
    )
    group_r2: Stat = Field(
        None, description="Mean per-date R^2 of the result on the groups."
    )
    n_nan_introduced: int = 0
    warnings: List[str] = Field(default_factory=list)


# ── combine_factor_scores ────────────────────────────────────────────────


class CombineScoresInput(BaseModel):
    model_config = _COMPACT

    factors: Dict[str, str] = Field(
        ...,
        min_length=1,
        max_length=12,
        description="Factor name -> its score_panel ref.",
    )
    weights: Dict[str, float] = Field(
        ...,
        description="Factor name -> weight, the same names as factors. "
        "Normalized to sum |w| = 1; a negative weight inverts a factor.",
    )
    standardize: Literal["zscore", "rank", "none"] = "zscore"
    missing: Literal["require_all", "renormalize"] = Field(
        "require_all",
        description="require_all: a name missing a factor gets no score. "
        "renormalize: it is scored on the factors it has.",
    )
    explain_date: Optional[str] = Field(
        None, description="YYYY-MM-DD to break down; default the last date."
    )
    top_n: int = Field(20, ge=1, le=MAX_NAMES)
    run_id: str = Field(..., description=_RUN_ID)
    name: str = Field(..., description=_NAME)


class CompositeRow(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")

    ticker: str
    rank: int
    composite: Stat = None
    contributions: Dict[str, Stat] = Field(
        default_factory=dict,
        description="Factor -> weight x standardized value; sums to composite.",
    )


class CombineScoresResult(ExplainsNulls):
    null_reasons = {
        "*": "the factors overlap on too few names and dates to measure it",
    }

    model_config = ConfigDict(extra="forbid")

    ref: str
    weights: Dict[str, float] = Field(
        default_factory=dict, description="As applied, sum |w| = 1."
    )
    explain_date: Optional[str] = None
    rows: List[CompositeRow] = Field(default_factory=list)
    factor_correlations: Dict[str, Stat] = Field(
        default_factory=dict,
        description="'a|b' -> mean per-date rank correlation.",
    )
    warnings: List[str] = Field(default_factory=list)


# ── evaluate_factor_panel ────────────────────────────────────────────────


class EvaluateFactorInput(BaseModel):
    model_config = _COMPACT

    scores_ref: str = Field(..., description=_SCORES)
    returns_ref: str = Field(..., description=_RETURNS)
    horizon: int = Field(
        1, ge=1, le=126, description="Forward return bars, from t+1 to t+horizon."
    )
    n_quantiles: int = Field(5, ge=2, le=10)
    method: Literal["spearman", "pearson"] = "spearman"
    groups: Optional[Dict[str, str]] = Field(
        None, description="For the IC within each group. " + _GROUPS
    )
    min_names: int = Field(
        10, ge=3, le=MAX_NAMES, description="Dates with fewer names are skipped."
    )
    alpha: float = Field(0.05, gt=0.0, lt=0.5)
    run_id: Optional[str] = Field(
        None, description="With name: publish the per-date IC series."
    )
    name: Optional[str] = Field(None, description="With run_id.")


class QuantileReturn(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")

    quantile: int = Field(..., description="1 = lowest scores.")
    mean_forward_return: Stat = None


class EvaluateFactorResult(ExplainsNulls):
    null_reasons = {
        "*": "too few evaluated dates or names to estimate it",
        "beats_null": "fewer than 20 dates were evaluated",
    }

    model_config = ConfigDict(extra="forbid")

    n_dates: int = 0
    n_names: Stat = Field(None, description="Median names per evaluated date.")
    ic_mean: Stat = None
    ic_std: Stat = None
    icir: Stat = Field(None, description="Per period, not annualized.")
    icir_annualized: Stat = None
    ic_t_stat: Stat = Field(None, description="Newey-West, lag horizon - 1.")
    ic_p_value: Stat = None
    hit_rate: Stat = Field(None, description="Share of dates with IC > 0.")
    beats_null: Optional[bool] = Field(
        None, description="IC > 0 and significant at alpha; null if too few dates."
    )
    quantile_returns: List[QuantileReturn] = Field(default_factory=list)
    long_short_mean: Stat = None
    long_short_t_stat: Stat = None
    monotonicity: Stat = Field(
        None, description="Rank correlation of quantile with its mean return."
    )
    top_quantile_turnover: Stat = None
    ic_by_group: Optional[Dict[str, Stat]] = None
    ic_series_ref: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


# ── run_fama_macbeth ─────────────────────────────────────────────────────


class FamaMacBethInput(BaseModel):
    model_config = _COMPACT

    characteristics: Dict[str, str] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Characteristic name -> its score_panel ref.",
    )
    returns_ref: str = Field(..., description=_RETURNS)
    horizon: int = Field(1, ge=1, le=126)
    standardize: bool = Field(
        True, description="Z-score each characteristic within each date."
    )
    nw_lag: Optional[int] = Field(
        None, ge=0, le=252, description="Newey-West lag; default horizon - 1."
    )
    min_names: Optional[int] = Field(None, ge=3, le=MAX_NAMES)


class Premium(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")

    name: str
    mean: Stat = None
    t_stat: Stat = None
    p_value: Stat = None
    n_dates: int = 0


class FamaMacBethResult(ExplainsNulls):
    null_reasons = {"*": "too few cross-sections to estimate it"}

    model_config = ConfigDict(extra="forbid")

    premia: List[Premium] = Field(default_factory=list)
    mean_r2: Stat = None
    n_dates: int = 0
    median_names: Stat = None
    warnings: List[str] = Field(default_factory=list)


# ── run_event_study ──────────────────────────────────────────────────────


class Event(BaseModel):
    model_config = _COMPACT

    ticker: str = Field(..., min_length=1)
    date: str = Field(
        ..., description="YYYY-MM-DD; day 0 is the next session on or after."
    )


class EventStudyInput(BaseModel):
    model_config = _COMPACT

    returns_ref: str = Field(..., description=_RETURNS)
    events: List[Event] = Field(..., min_length=1, max_length=5000)
    benchmark: Optional[str] = Field(None, description=_BENCHMARK)
    model: Literal["market", "mean_adjusted", "market_adjusted"] = "market"
    estimation_start: int = Field(-250, le=-2)
    estimation_end: int = Field(-30, le=-1)
    event_start: int = Field(-5, ge=-60, le=0)
    event_end: int = Field(5, ge=0, le=120)
    min_estimation: int = Field(100, ge=20, le=1000)


class DayStat(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")

    day: int
    mean_ar: Stat = None
    t_stat: Stat = None
    caar: Stat = None


class EventCar(ExplainsNulls):
    model_config = ConfigDict(extra="forbid")
    null_reasons = {"beta": "only the market model estimates a benchmark beta"}

    ticker: str
    date: str
    day0: Optional[str] = Field(
        None, description="First session on or after the supplied event date."
    )
    car: Stat = None
    beta: Stat = Field(None, description="Market beta fitted in the estimation window.")


class SkippedEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str
    date: str
    reason: str


class EventStudyResult(ExplainsNulls):
    null_reasons = {"*": "too few usable events to estimate it"}

    model_config = ConfigDict(extra="forbid")

    model: str
    benchmark: str
    n_events: int = 0
    n_used: int = 0
    car_mean: Stat = None
    car_t_stat: Stat = Field(None, description="Cross-sectional t.")
    car_bmp_t_stat: Stat = Field(
        None, description="Boehmer-Musumeci-Poulsen standardized t."
    )
    car_sign_test_p: Stat = None
    days: List[DayStat] = Field(default_factory=list)
    per_event: List[EventCar] = Field(default_factory=list)
    skipped: List[SkippedEvent] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
