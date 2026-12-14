"""
Trailing-twelve-month flows and latest stocks from point-in-time filings.

Pure functions over the point-in-time record schema -- one row per VERSION
of a filing, stamped with `event_time` (the period end) and
`available_time` (the filing date) -- returning a value series in the same
schema, with a version at every time the answer could have changed. The
dataset builder joins that series onto the panel by `available_time`, so
nothing here decides what a row may read; what is decided here is what
the value WAS at each availability time.

THE FOURTH QUARTER IS NOT A QUARTERLY RECORD. A company files three 10-Qs
and a 10-K: the fourth quarter's flows exist only inside the annual
figure. Polygon's quarterly timeframe therefore has no Q4, and four
quarterly records in a row never span a fiscal year end. So, for a flow
(income, cash flow):

    Q4(y) = FY(y) - Q1(y) - Q2(y) - Q3(y)

from the versions of all four facts known at time t. It becomes available
when its LAST input did -- in practice the 10-K's filing date -- and it
changes whenever any input is restated. A directly reported Q4 record (a
source that serves one) is used as it is and wins over the derivation.

    TTM(t) = the sum of the four consecutive fiscal quarters ending at the
             latest quarter REPORTED by t, each at its version known at t.

"Reported" counts an annual record as reporting Q4 even when Q1..Q3 are
incomplete, so a missing quarter anywhere in the window makes the TTM NaN
-- never a three-quarter sum and never a silently older window. The value
is anchored at the reported quarter's period end (`event_time`).

A BALANCE-SHEET ITEM IS A STOCK, not a flow: it is not summed. Its value
at t is the one reported for the latest period known at t; the annual
record's balance sheet is the fiscal year end's, so it stands for Q4
directly. Year-over-year on a stock compares that value with the same
fiscal period one year earlier, as known at t.

NO LOOKAHEAD, BY CONSTRUCTION. Every evaluation at time t reads only rows
whose `available_time <= t` -- the state is built by walking the rows in
availability order, and a row is folded in only once the walk reaches its
time -- so a record with a later availability time changes nothing at or
before t. The tests perturb exactly those records and check.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ENTITY = "entity"
EVENT_TIME = "event_time"
AVAILABLE_TIME = "available_time"
VALUE = "value"
FISCAL_YEAR = "fiscal_year"
FISCAL_PERIOD = "fiscal_period"
#: Polygon labels each record `quarterly` or `annual`; a record set from
#: another source may carry only `fiscal_period`, where "FY" says the same.
TIMEFRAME = "timeframe"

#: Fiscal quarter labels and their position within the year.
QUARTERS: Dict[str, int] = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
#: The fiscal period label of an annual record.
ANNUAL = "FY"

OUTPUT_COLUMNS = [ENTITY, EVENT_TIME, AVAILABLE_TIME, VALUE]

#: (year, "Q1".."Q4" or "FY") -> (value, period end) as known at the
#: current walk time.
_Known = Dict[Tuple[int, str], Tuple[float, pd.Timestamp]]


def is_annual(records: pd.DataFrame) -> pd.Series:
    """Which rows are annual records: `timeframe == 'annual'` or a
    `fiscal_period` of 'FY'. All False when neither column is present."""
    annual = pd.Series(False, index=records.index)
    if TIMEFRAME in records.columns:
        annual |= records[TIMEFRAME].astype(str).str.strip().str.lower() == "annual"
    if FISCAL_PERIOD in records.columns:
        annual |= records[FISCAL_PERIOD].astype(str).str.strip().str.upper() == ANNUAL
    return annual


def _facts(records: pd.DataFrame, field: str) -> pd.DataFrame:
    """The rows a fiscal-period transform can place: entity, fiscal year,
    slot ('Q1'..'Q4' or 'FY'), both times and the value, in availability
    order. Rows with another period label (a half year) or no fiscal year
    are left out: they are not quarters and cannot be put in a window."""
    slot = records[FISCAL_PERIOD].astype(str).str.strip().str.upper()
    slot = slot.where(~is_annual(records), ANNUAL)
    year = pd.to_numeric(records[FISCAL_YEAR], errors="coerce")
    keep = slot.isin(list(QUARTERS) + [ANNUAL]) & year.notna()
    facts = pd.DataFrame(
        {
            ENTITY: records[ENTITY],
            "year": year,
            "slot": slot,
            EVENT_TIME: pd.to_datetime(records[EVENT_TIME]),
            AVAILABLE_TIME: pd.to_datetime(records[AVAILABLE_TIME]),
            VALUE: pd.to_numeric(records[field], errors="coerce").astype(float),
        }
    ).loc[keep]
    facts["year"] = facts["year"].astype(int)
    return facts.sort_values(AVAILABLE_TIME, kind="stable")


def _index(year: int, slot: str) -> int:
    """A fiscal quarter's position on one line; FY stands for Q4."""
    return year * 4 + (QUARTERS["Q4"] if slot == ANNUAL else QUARTERS[slot])


def _quarter(
    known: _Known, index: int, *, flow: bool
) -> Optional[Tuple[float, pd.Timestamp]]:
    """
    The quarter at `index` as known now: (value, period end), or None when
    nothing reports it.

    Q4 from an annual record: a flow is the year less its first three
    quarters (NaN when any of them is unknown); a stock is the year-end
    figure itself.
    """
    year, position = divmod(index, 4)
    slot = f"Q{position + 1}"
    if (year, slot) in known:
        return known[(year, slot)]
    if position != QUARTERS["Q4"] or (year, ANNUAL) not in known:
        return None
    annual, end = known[(year, ANNUAL)]
    if not flow:
        return annual, end
    parts = [known.get((year, f"Q{k}")) for k in (1, 2, 3)]
    if any(part is None for part in parts):
        return np.nan, end
    return annual - sum(part[0] for part in parts), end


Evaluate = Callable[[_Known, int], Tuple[pd.Timestamp, float]]


def _batches(
    frame: pd.DataFrame,
) -> Tuple[np.ndarray, List[Any], List[bool], List[bool]]:
    """
    The rows of an availability-ordered `frame` regrouped per entity, in
    entity order, keeping availability order within each entity: the row
    positions, each row's entity, whether a row starts a new entity and
    whether it ends a batch (the last row of one entity at one availability
    time). Rows without an entity or an availability time belong to no
    batch and are left out, as a groupby on either would leave them out.
    """
    codes, uniques = pd.factorize(frame[ENTITY], sort=True)
    times = pd.DatetimeIndex(frame[AVAILABLE_TIME]).asi8
    rows = np.flatnonzero((codes >= 0) & (times != pd.NaT.value))
    order = rows[np.argsort(codes[rows], kind="stable")]
    codes, times = codes[order], times[order]
    starts = np.ones(len(order), dtype=bool)
    starts[1:] = codes[1:] != codes[:-1]
    ends = np.ones(len(order), dtype=bool)
    ends[:-1] = starts[1:] | (times[1:] != times[:-1])
    entities = list(uniques.take(codes)) if len(order) else []
    return order, entities, starts.tolist(), ends.tolist()


def _walk(facts: pd.DataFrame, evaluate: Evaluate) -> pd.DataFrame:
    """
    Per entity, fold the rows in availability order and evaluate at every
    availability time: the state at t holds the latest version of each
    fact with `available_time <= t` and nothing later.

    `evaluate` receives that state and the latest fiscal quarter anything
    in it reports (an annual record reporting its Q4), which the walk keeps
    as a running maximum rather than rescanning the state at every time.
    """
    order, entities, starts, ends = _batches(facts)
    years = facts["year"].to_numpy()[order].tolist()
    slots = facts["slot"].to_numpy()[order].tolist()
    values = facts[VALUE].to_numpy()[order].tolist()
    period_ends = list(facts[EVENT_TIME].iloc[order])
    available = list(facts[AVAILABLE_TIME].iloc[order])
    rows: List[tuple] = []
    known: _Known = {}
    anchor = 0
    for k, (year, slot) in enumerate(zip(years, slots)):
        index = _index(year, slot)
        if starts[k]:
            known = {}
            anchor = index
        elif index > anchor:
            anchor = index
        known[(year, slot)] = (float(values[k]), period_ends[k])
        if ends[k]:
            end, value = evaluate(known, anchor)
            rows.append((entities[k], end, available[k], value))
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def ttm_flow(records: pd.DataFrame, field: str) -> pd.DataFrame:
    """
    The trailing-twelve-month sum of a FLOW `field`, with a version at every
    availability time of the entity's records (see the module docstring).

    NaN where any of the four quarters is unknown, including a fourth
    quarter whose annual record or first three quarters are missing.
    """

    def evaluate(known: _Known, anchor: int):
        end = _quarter(known, anchor, flow=True)[1]
        total = 0.0
        for index in range(anchor - 3, anchor + 1):
            quarter = _quarter(known, index, flow=True)
            if quarter is None:
                return end, np.nan
            total += quarter[0]
        return end, float(total)

    return _walk(_facts(records, field), evaluate)


def latest_stock(records: pd.DataFrame, field: str) -> pd.DataFrame:
    """A STOCK `field` (a balance-sheet item) as reported for the latest
    fiscal period known at each availability time; an annual record's
    figure is its fiscal year end's."""

    def evaluate(known: _Known, anchor: int):
        value, end = _quarter(known, anchor, flow=False)
        return end, float(value)

    return _walk(_facts(records, field), evaluate)


def stock_growth_yoy(records: pd.DataFrame, field: str) -> pd.DataFrame:
    """
    A stock's change against the same fiscal period one year earlier,
    `current / prior - 1`, both as known at each availability time.

    NaN where the prior period is unreported or not positive.
    """

    def evaluate(known: _Known, anchor: int):
        value, end = _quarter(known, anchor, flow=False)
        prior = _quarter(known, anchor - 4, flow=False)
        if prior is None or not prior[0] > 0:
            return end, np.nan
        return end, float(value / prior[0] - 1.0)

    return _walk(_facts(records, field), evaluate)


def combine(parts: Sequence[pd.DataFrame], fn: Callable[..., float]) -> pd.DataFrame:
    """
    A value computed from several value series, each as known at t.

    The result has a version at every availability time of any part, from
    the first time every part has one, and is anchored at the latest of
    the parts' period ends. `fn` receives the parts' values in order.
    """
    tagged = []
    for k, part in enumerate(parts):
        frame = part[OUTPUT_COLUMNS].copy()
        frame["_part"] = k
        tagged.append(frame)
    if not tagged:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    stacked = pd.concat(tagged, ignore_index=True).sort_values(
        AVAILABLE_TIME, kind="stable"
    )
    order, entities, starts, ends = _batches(stacked)
    part_ids = stacked["_part"].to_numpy()[order].tolist()
    values = stacked[VALUE].to_numpy()[order].tolist()
    period_ends = list(stacked[EVENT_TIME].iloc[order])
    available = list(stacked[AVAILABLE_TIME].iloc[order])
    rows: List[tuple] = []
    n = len(parts)
    current: List[Optional[Tuple[float, pd.Timestamp]]] = []
    missing = n
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, part in enumerate(part_ids):
            if starts[k]:
                current = [None] * n
                missing = n
            if current[part] is None:
                missing -= 1
            current[part] = (float(values[k]), period_ends[k])
            if not ends[k] or missing:
                continue
            value = float(fn(*[known[0] for known in current]))
            end = max(known[1] for known in current)
            rows.append((entities[k], end, available[k], value))
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def ratio(numerator: float, denominator: float) -> float:
    """`numerator / denominator`, NaN unless the denominator is positive."""
    if not denominator > 0:
        return np.nan
    return numerator / denominator


__all__ = [
    "ANNUAL",
    "QUARTERS",
    "combine",
    "is_annual",
    "latest_stock",
    "ratio",
    "stock_growth_yoy",
    "ttm_flow",
]
