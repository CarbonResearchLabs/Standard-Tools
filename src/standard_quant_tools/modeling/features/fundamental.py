"""
Fundamental features, computed from point-in-time filing records.

WHAT MAKES THESE DIFFERENT FROM EVERY OTHER FEATURE HERE. A technical
feature reads bars, and a bar is knowable at its own close. A filing is
not: it describes a quarter that ended weeks before anyone could read it,
and it may be restated months later. So these features never see OHLCV.
Their `fn` takes the provider's point-in-time RECORD SET -- one row per
version of a fact, stamped with `event_time` (the period it describes)
and `available_time` (when it could first be acted on) -- and returns a
value series in the same schema. The dataset builder then joins that onto
the panel by availability time, which is the join `dataset/point_in_time`
exists to make impossible to get wrong.

TWO KINDS OF TRANSFORM, AND WHY THE SECOND IS THE HARD ONE. A ratio within
one filing (net margin) is a row-wise map: each version of the filing
yields one version of the ratio, available when that filing was. A
comparison ACROSS filings (revenue growth, year over year) is not: its
value at time t is a function of the version of THIS quarter's filing
known at t and the version of LAST year's filing known at t, and either
can be restated. The derived series therefore has a version at every time
at which either input changed, and `_paired_versions` builds exactly that
set rather than pairing each current version with whatever the prior
fact's final value happened to be -- which would read a restatement nobody
had seen yet.

TRAILING TWELVE MONTHS, AND THE QUARTER THAT IS NOT FILED. The features
from `roa_ttm` on read quarterly AND annual records (`record_timeframes`):
a flow summed over four quarters needs the fourth, which exists only inside
the 10-K, and is derived as the year less its first three quarters from
the 10-K's filing date. A balance-sheet item is a stock and is never
summed. `features.ttm` holds the rule and its no-lookahead argument; the
features here only choose fields and a formula. Their Polygon field names
are its documented Financials vX keys, and how often a live pull carries
each has not been measured.

`max_staleness_days` is a parameter of every feature here, because a
quarterly figure older than about four months has been superseded and a
feed that stops updating would otherwise supply its last value forever.
"""

from __future__ import annotations

from typing import Any, List

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from . import ttm
from .base import FeatureContext, FeatureDefinition, FeatureScope, TemporalSupport
from .registry import register_feature

#: The point-in-time record schema, written out here rather than imported
#: from `modeling.dataset.point_in_time`: the dataset package imports the
#: builder, which imports the specs, which import this package, and a
#: feature module importing the dataset package back would close a cycle
#: at import time. The names are the schema; the join module owns the
#: rules.
ENTITY = "entity"
EVENT_TIME = "event_time"
AVAILABLE_TIME = "available_time"

#: The column a point-in-time transform returns its value in; the builder
#: renames it to the feature's output name.
VALUE = "value"

#: Polygon's financials fields, as `<statement>.<key>`.
REVENUES = "income_statement.revenues"
NET_INCOME = "income_statement.net_income_loss"
DILUTED_EPS = "income_statement.diluted_earnings_per_share"
GROSS_PROFIT = "income_statement.gross_profit"
BASIC_SHARES = "income_statement.basic_average_shares"
OPERATING_CASH_FLOW = "cash_flow_statement.net_cash_flow_from_operating_activities"
INVESTING_CASH_FLOW = "cash_flow_statement.net_cash_flow_from_investing_activities"
ASSETS = "balance_sheet.assets"
LIABILITIES = "balance_sheet.liabilities"

#: Said by every feature below that reads a field beyond the three the
#: first features read: the names are Polygon's documented Financials vX
#: keys, and how often a live pull actually carries each one has not been
#: measured -- this repository holds no API key. A field a filing omits
#: arrives as NaN and the feature is NaN for that version.
COVERAGE_UNMEASURED = (
    "Live field coverage on Polygon is unmeasured: the names are its "
    "documented Financials vX keys, and a filing that omits one yields NaN."
)

#: The filing timeframes a trailing-twelve-month or balance-sheet feature
#: reads: the fourth quarter exists only inside the annual record.
_WITH_ANNUAL = ["quarterly", "annual"]

#: Period keys a cross-filing transform needs. A quarter is identified by
#: its fiscal year and period ("Q1".."Q4"), not by its calendar end date,
#: because fiscal calendars differ by company and a 52/53-week year moves
#: the end date by days.
FISCAL_YEAR = "fiscal_year"
FISCAL_PERIOD = "fiscal_period"

_SCHEMA = (ENTITY, EVENT_TIME, AVAILABLE_TIME)


def _require(records: pd.DataFrame, columns: List[str], feature_id: str) -> None:
    missing = [c for c in columns if c not in records.columns]
    if missing:
        raise ValidationError(
            f"feature {feature_id!r}: the point-in-time records carry no "
            f"column(s) {missing}. The provider was asked for them; a record "
            "set from another source needs the same columns to serve this "
            "feature."
        )


def _row_wise(records: pd.DataFrame, values: pd.Series) -> pd.DataFrame:
    """One derived version per record version."""
    out = records[list(_SCHEMA)].copy()
    out[VALUE] = values.to_numpy(dtype=float)
    return out


def diluted_eps(records: pd.DataFrame, context: FeatureContext, **params: Any):
    """Diluted earnings per share as filed, every version of it."""
    _require(records, [DILUTED_EPS], "fundamental.diluted_eps")
    return _row_wise(records, records[DILUTED_EPS].astype(float))


def net_margin(records: pd.DataFrame, context: FeatureContext, **params: Any):
    """Net income over revenues, within one filing. NaN where revenues are
    not positive: a margin on zero or negative revenue is not a margin."""
    _require(records, [NET_INCOME, REVENUES], "fundamental.net_margin")
    revenue = records[REVENUES].astype(float)
    income = records[NET_INCOME].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = income / revenue
    ratio = ratio.where(revenue > 0)
    return _row_wise(records, ratio)


def _paired_versions(
    records: pd.DataFrame, field: str, periods_back: int
) -> pd.DataFrame:
    """
    Every version of (this period's value, the value `periods_back` fiscal
    years earlier) as it was known at each point in time.

    For one fact C with versions at times c1 < c2 < ... and its prior fact
    P with versions at p1 < p2 < ..., the derived series changes at every
    time in the union of both, from the first time both exist. At each such
    time t the pair is (latest C version at or before t, latest P version
    at or before t). Rows: `entity`, `event_time` (C's), `available_time`
    (t), `current`, `prior`.
    """
    keys = [ENTITY, FISCAL_YEAR, FISCAL_PERIOD]
    frame = records[keys + [EVENT_TIME, AVAILABLE_TIME, field]].copy()
    frame[FISCAL_YEAR] = frame[FISCAL_YEAR].astype(int)
    frame[FISCAL_PERIOD] = frame[FISCAL_PERIOD].astype(str)
    frame = frame.sort_values(AVAILABLE_TIME, kind="stable")
    # A version with no availability time was never available, so it can
    # be neither a change point nor the version known at one.
    frame = frame[frame[AVAILABLE_TIME].notna()]
    # Facts numbered in order of first appearance; a row with no entity
    # belongs to none.
    fact = frame.groupby(keys, sort=False).ngroup().to_numpy()
    rows_of = np.flatnonzero(fact >= 0)
    order = rows_of[np.argsort(fact[rows_of], kind="stable")]
    bounds = np.flatnonzero(np.diff(fact[order])) + 1
    members = np.split(order, bounds) if len(order) else []

    entities = frame[ENTITY].tolist()
    years = frame[FISCAL_YEAR].tolist()
    periods = frame[FISCAL_PERIOD].tolist()
    event_times = list(frame[EVENT_TIME])
    available = list(frame[AVAILABLE_TIME])
    times = pd.DatetimeIndex(frame[AVAILABLE_TIME]).asi8.tolist()
    values = [float(v) for v in frame[field].tolist()]
    by_fact = {}
    for positions in members:
        first = int(positions[0])
        key = (entities[first], years[first], periods[first])
        by_fact[key] = positions.tolist()

    rows = []
    for (entity, year, period), current in by_fact.items():
        prior = by_fact.get((entity, year - periods_back, period))
        if prior is None:
            continue
        event_time = event_times[current[0]]
        # Both version lists are in availability order. Walk the union of
        # their times from the first current version, pairing at each the
        # last version of each fact available by then.
        change_points = sorted(
            {times[r]: r for r in prior + current}.items(), key=lambda kv: kv[0]
        )
        c = p = -1
        for t, at in change_points:
            if t < times[current[0]]:
                continue
            while c + 1 < len(current) and times[current[c + 1]] <= t:
                c += 1
            while p + 1 < len(prior) and times[prior[p + 1]] <= t:
                p += 1
            if p < 0:
                continue
            rows.append(
                (
                    entity,
                    event_time,
                    available[at],
                    values[current[c]],
                    values[prior[p]],
                )
            )
    return pd.DataFrame(
        rows, columns=[ENTITY, EVENT_TIME, AVAILABLE_TIME, "current", "prior"]
    )


def revenue_growth_yoy(records: pd.DataFrame, context: FeatureContext, **params: Any):
    """
    Revenue growth against the same fiscal period one year earlier, with a
    version at every time either filing changed.

    NaN where the prior year's revenue is not positive.
    """
    feature_id = "fundamental.revenue_growth_yoy"
    _require(records, [REVENUES, FISCAL_YEAR, FISCAL_PERIOD], feature_id)
    pairs = _paired_versions(records, REVENUES, periods_back=1)
    out = pairs[list(_SCHEMA)].copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        growth = pairs["current"] / pairs["prior"] - 1.0
    out[VALUE] = growth.where(pairs["prior"] > 0).to_numpy(dtype=float)
    return out


#: Four months: a quarterly figure older than that has been superseded by
#: the next filing, and a row still reading it is reading a feed that
#: stopped.
_DEFAULT_STALENESS_DAYS = 120

register_feature(
    FeatureDefinition(
        id="fundamental.diluted_eps",
        description=(
            "Diluted earnings per share as filed, joined by filing date; a "
            "restatement is a new version from the date it was filed."
        ),
        fn=diluted_eps,
        default_params={"max_staleness_days": _DEFAULT_STALENESS_DAYS},
        temporal_support=TemporalSupport.PIT_SAFE,
        scope=FeatureScope.POINT_IN_TIME,
        lookback=0,
        frame_kind="fundamentals",
        fields=[DILUTED_EPS],
    )
)

register_feature(
    FeatureDefinition(
        id="fundamental.net_margin",
        description=(
            "Net income over revenues within one filing, joined by filing "
            "date; NaN where revenues are not positive."
        ),
        fn=net_margin,
        default_params={"max_staleness_days": _DEFAULT_STALENESS_DAYS},
        temporal_support=TemporalSupport.PIT_SAFE,
        scope=FeatureScope.POINT_IN_TIME,
        lookback=0,
        frame_kind="fundamentals",
        fields=[NET_INCOME, REVENUES],
    )
)

register_feature(
    FeatureDefinition(
        id="fundamental.revenue_growth_yoy",
        description=(
            "Revenue growth against the same fiscal period a year earlier, "
            "with a version at every time either filing changed, so a "
            "restated prior year is read from the day it was restated."
        ),
        fn=revenue_growth_yoy,
        default_params={"max_staleness_days": _DEFAULT_STALENESS_DAYS},
        temporal_support=TemporalSupport.PIT_SAFE,
        scope=FeatureScope.POINT_IN_TIME,
        lookback=0,
        frame_kind="fundamentals",
        fields=[REVENUES],
    )
)

# ---------------------------------------------------------------------------
# Trailing-twelve-month and balance-sheet features. Each reads quarterly AND
# annual records (`record_timeframes`), because the fourth quarter's flows
# exist only inside the annual report; `features.ttm` holds the rule.
# ---------------------------------------------------------------------------


def _period_keyed(records: pd.DataFrame, fields: List[str], feature_id: str) -> None:
    _require(records, [FISCAL_YEAR, FISCAL_PERIOD, *fields], feature_id)


def roa_ttm(records: pd.DataFrame, context: FeatureContext, **params: Any):
    """
    Return on assets: trailing-twelve-month net income over total assets.

    `NI_ttm / assets`, where NI_ttm sums the last four fiscal quarters known
    at t (Q4 derived as annual less Q1..Q3) and assets is the balance sheet
    of the latest period known at t -- the period-end figure, not an
    average. NaN where assets are not positive or a quarter is missing.

    Reads `income_statement.net_income_loss` and `balance_sheet.assets`.
    Live field coverage on Polygon is unmeasured.
    """
    feature_id = "fundamental.roa_ttm"
    _period_keyed(records, [NET_INCOME, ASSETS], feature_id)
    return ttm.combine(
        [ttm.ttm_flow(records, NET_INCOME), ttm.latest_stock(records, ASSETS)],
        ttm.ratio,
    )


def gross_margin_ttm(records: pd.DataFrame, context: FeatureContext, **params: Any):
    """
    Gross margin over the trailing twelve months: `gross_profit_ttm /
    revenues_ttm`, NaN where TTM revenue is not positive or a quarter is
    missing.

    Reads `income_statement.gross_profit` and `income_statement.revenues`.
    Polygon omits gross profit for filers that report none (banks,
    insurers); live field coverage is unmeasured.
    """
    feature_id = "fundamental.gross_margin_ttm"
    _period_keyed(records, [GROSS_PROFIT, REVENUES], feature_id)
    return ttm.combine(
        [ttm.ttm_flow(records, GROSS_PROFIT), ttm.ttm_flow(records, REVENUES)],
        ttm.ratio,
    )


def accruals(records: pd.DataFrame, context: FeatureContext, **params: Any):
    """
    Total accruals scaled by assets: `(NI_ttm - CFO_ttm) / assets`, the part
    of trailing-twelve-month earnings not backed by operating cash.

    Reads `income_statement.net_income_loss`,
    `cash_flow_statement.net_cash_flow_from_operating_activities` and
    `balance_sheet.assets`. A 10-Q's cash-flow statement is year-to-date in
    the filing itself; whether Polygon's quarterly records carry the
    quarter alone, as its documentation implies, is part of the live field
    coverage that is unmeasured.
    """
    feature_id = "fundamental.accruals"
    _period_keyed(records, [NET_INCOME, OPERATING_CASH_FLOW, ASSETS], feature_id)
    return ttm.combine(
        [
            ttm.ttm_flow(records, NET_INCOME),
            ttm.ttm_flow(records, OPERATING_CASH_FLOW),
            ttm.latest_stock(records, ASSETS),
        ],
        lambda income, cash, assets: ttm.ratio(income - cash, assets),
    )


def fcf_to_assets_ttm(records: pd.DataFrame, context: FeatureContext, **params: Any):
    """
    Free cash flow over assets, trailing twelve months:
    `(CFO_ttm + CFI_ttm) / assets`.

    Polygon's Financials vX cash-flow statement carries no capital
    expenditure line, so free cash flow here is operating plus INVESTING
    cash flow -- which also nets acquisitions and purchases and sales of
    securities, and is a proxy for capex-only FCF, not the same number.

    Reads `cash_flow_statement.net_cash_flow_from_operating_activities`,
    `cash_flow_statement.net_cash_flow_from_investing_activities` and
    `balance_sheet.assets`. Live field coverage on Polygon is unmeasured.
    """
    feature_id = "fundamental.fcf_to_assets_ttm"
    _period_keyed(
        records, [OPERATING_CASH_FLOW, INVESTING_CASH_FLOW, ASSETS], feature_id
    )
    return ttm.combine(
        [
            ttm.ttm_flow(records, OPERATING_CASH_FLOW),
            ttm.ttm_flow(records, INVESTING_CASH_FLOW),
            ttm.latest_stock(records, ASSETS),
        ],
        lambda operating, investing, assets: ttm.ratio(operating + investing, assets),
    )


def leverage(records: pd.DataFrame, context: FeatureContext, **params: Any):
    """
    Total liabilities over total assets, from the balance sheet of the
    latest period known at t (the annual record's for a fiscal year end).
    NaN where assets are not positive.

    Reads `balance_sheet.liabilities` and `balance_sheet.assets`. Live
    field coverage on Polygon is unmeasured.
    """
    feature_id = "fundamental.leverage"
    _period_keyed(records, [LIABILITIES, ASSETS], feature_id)
    return ttm.combine(
        [ttm.latest_stock(records, LIABILITIES), ttm.latest_stock(records, ASSETS)],
        ttm.ratio,
    )


def asset_growth_yoy(records: pd.DataFrame, context: FeatureContext, **params: Any):
    """
    Total-asset growth against the same fiscal period one year earlier,
    `assets / assets_prior_year - 1`, both versions as known at t. NaN where
    the prior year's assets are unreported or not positive.

    Reads `balance_sheet.assets`. Live field coverage on Polygon is
    unmeasured.
    """
    _period_keyed(records, [ASSETS], "fundamental.asset_growth_yoy")
    return ttm.stock_growth_yoy(records, ASSETS)


def net_issuance_yoy(records: pd.DataFrame, context: FeatureContext, **params: Any):
    """
    Net share issuance: the change in basic weighted-average shares against
    the same fiscal period one year earlier, `shares / shares_prior - 1`.
    Positive is issuance, negative is buybacks. At a fiscal year end the
    comparison is of the two annual weighted averages; otherwise of the two
    quarterly ones. NaN where the prior figure is missing or not positive.

    Reads `income_statement.basic_average_shares` (Financials vX carries no
    shares-outstanding count on the balance sheet, so the weighted average
    stands in for it and lags a buyback inside the quarter). Live field
    coverage on Polygon is unmeasured.
    """
    _period_keyed(records, [BASIC_SHARES], "fundamental.net_issuance_yoy")
    return ttm.stock_growth_yoy(records, BASIC_SHARES)


def _register_with_annual(
    feature_id: str, fn: Any, fields: List[str], description: str
) -> None:
    register_feature(
        FeatureDefinition(
            id=feature_id,
            description=f"{description} {COVERAGE_UNMEASURED}",
            fn=fn,
            default_params={"max_staleness_days": _DEFAULT_STALENESS_DAYS},
            temporal_support=TemporalSupport.PIT_SAFE,
            scope=FeatureScope.POINT_IN_TIME,
            lookback=0,
            frame_kind="fundamentals",
            fields=fields,
            record_timeframes=list(_WITH_ANNUAL),
        )
    )


_register_with_annual(
    "fundamental.roa_ttm",
    roa_ttm,
    [NET_INCOME, ASSETS],
    "Trailing-twelve-month net income over the latest total assets; the "
    "fourth quarter is the annual figure less the first three, and a missing "
    "quarter gives NaN, never a three-quarter sum.",
)
_register_with_annual(
    "fundamental.gross_margin_ttm",
    gross_margin_ttm,
    [GROSS_PROFIT, REVENUES],
    "Trailing-twelve-month gross profit over trailing-twelve-month "
    "revenues; NaN where TTM revenue is not positive.",
)
_register_with_annual(
    "fundamental.accruals",
    accruals,
    [NET_INCOME, OPERATING_CASH_FLOW, ASSETS],
    "(TTM net income - TTM operating cash flow) / latest total assets: the "
    "earnings not backed by operating cash.",
)
_register_with_annual(
    "fundamental.fcf_to_assets_ttm",
    fcf_to_assets_ttm,
    [OPERATING_CASH_FLOW, INVESTING_CASH_FLOW, ASSETS],
    "(TTM operating + TTM investing cash flow) / latest total assets; a free "
    "cash flow proxy, since Financials vX carries no capex line.",
)
_register_with_annual(
    "fundamental.leverage",
    leverage,
    [LIABILITIES, ASSETS],
    "Total liabilities over total assets from the latest balance sheet known.",
)
_register_with_annual(
    "fundamental.asset_growth_yoy",
    asset_growth_yoy,
    [ASSETS],
    "Total-asset growth against the same fiscal period a year earlier, both "
    "balance sheets as known at the row's date.",
)
_register_with_annual(
    "fundamental.net_issuance_yoy",
    net_issuance_yoy,
    [BASIC_SHARES],
    "Change in basic weighted-average shares against the same fiscal period "
    "a year earlier: issuance positive, buybacks negative.",
)

__all__ = [
    "ASSETS",
    "BASIC_SHARES",
    "COVERAGE_UNMEASURED",
    "DILUTED_EPS",
    "FISCAL_PERIOD",
    "FISCAL_YEAR",
    "GROSS_PROFIT",
    "INVESTING_CASH_FLOW",
    "LIABILITIES",
    "NET_INCOME",
    "OPERATING_CASH_FLOW",
    "REVENUES",
    "VALUE",
    "accruals",
    "asset_growth_yoy",
    "diluted_eps",
    "fcf_to_assets_ttm",
    "gross_margin_ttm",
    "leverage",
    "net_issuance_yoy",
    "net_margin",
    "revenue_growth_yoy",
    "roa_ttm",
]
