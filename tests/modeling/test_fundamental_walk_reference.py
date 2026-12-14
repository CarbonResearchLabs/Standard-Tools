"""
The point-in-time fundamental transforms against a straightforward
reference: a per-entity, per-availability-time groupby walk that re-reads
the state with pandas at every step. The library walks plain lists in one
pass instead; every fundamental feature must return the same frame, bit
for bit, on a record set planted with restatements, same-day amendments,
missing quarters, a fiscal-year change, half-year labels, NaN values and a
directly reported fourth quarter.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.modeling.features import fundamental as F
from standard_quant_tools.modeling.features import ttm
from standard_quant_tools.modeling.features.base import FeatureContext

ENTITY, EVENT_TIME, AVAILABLE_TIME, VALUE = (
    ttm.ENTITY,
    ttm.EVENT_TIME,
    ttm.AVAILABLE_TIME,
    ttm.VALUE,
)


# --------------------------------------------------------------------------
# Reference implementation
# --------------------------------------------------------------------------


def _ref_latest(known):
    if not known:
        return None
    return max(ttm._index(year, slot) for year, slot in known)


def _ref_walk(facts, evaluate):
    rows: List[dict] = []
    for entity, group in facts.groupby(ENTITY, sort=True):
        known: Dict[Tuple[int, str], Tuple[float, pd.Timestamp]] = {}
        for when, batch in group.groupby(AVAILABLE_TIME, sort=True):
            for year, slot, end, value in zip(
                batch["year"], batch["slot"], batch[EVENT_TIME], batch[VALUE]
            ):
                known[(int(year), str(slot))] = (float(value), pd.Timestamp(end))
            result = evaluate(known)
            if result is None:
                continue
            end, value = result
            rows.append(
                {ENTITY: entity, EVENT_TIME: end, AVAILABLE_TIME: when, VALUE: value}
            )
    return pd.DataFrame(rows, columns=ttm.OUTPUT_COLUMNS)


def ref_ttm_flow(records, field):
    def evaluate(known):
        anchor = _ref_latest(known)
        if anchor is None:
            return None
        end = ttm._quarter(known, anchor, flow=True)[1]
        total = 0.0
        for index in range(anchor - 3, anchor + 1):
            quarter = ttm._quarter(known, index, flow=True)
            if quarter is None:
                return end, np.nan
            total += quarter[0]
        return end, float(total)

    return _ref_walk(ttm._facts(records, field), evaluate)


def ref_latest_stock(records, field):
    def evaluate(known):
        anchor = _ref_latest(known)
        if anchor is None:
            return None
        value, end = ttm._quarter(known, anchor, flow=False)
        return end, float(value)

    return _ref_walk(ttm._facts(records, field), evaluate)


def ref_stock_growth_yoy(records, field):
    def evaluate(known):
        anchor = _ref_latest(known)
        if anchor is None:
            return None
        value, end = ttm._quarter(known, anchor, flow=False)
        prior = ttm._quarter(known, anchor - 4, flow=False)
        if prior is None or not prior[0] > 0:
            return end, np.nan
        return end, float(value / prior[0] - 1.0)

    return _ref_walk(ttm._facts(records, field), evaluate)


def ref_combine(parts, fn):
    tagged = []
    for k, part in enumerate(parts):
        frame = part[ttm.OUTPUT_COLUMNS].copy()
        frame["_part"] = k
        tagged.append(frame)
    stacked = pd.concat(tagged, ignore_index=True).sort_values(
        AVAILABLE_TIME, kind="stable"
    )
    rows: List[dict] = []
    n = len(parts)
    for entity, group in stacked.groupby(ENTITY, sort=True):
        current: Dict[int, Tuple[float, pd.Timestamp]] = {}
        for when, batch in group.groupby(AVAILABLE_TIME, sort=True):
            for k, end, value in zip(batch["_part"], batch[EVENT_TIME], batch[VALUE]):
                current[int(k)] = (float(value), pd.Timestamp(end))
            if len(current) < n:
                continue
            values = [current[k][0] for k in range(n)]
            end = max(current[k][1] for k in range(n))
            with np.errstate(divide="ignore", invalid="ignore"):
                value = float(fn(*values))
            rows.append(
                {ENTITY: entity, EVENT_TIME: end, AVAILABLE_TIME: when, VALUE: value}
            )
    return pd.DataFrame(rows, columns=ttm.OUTPUT_COLUMNS)


def ref_paired_versions(records, field, periods_back):
    keys = [ENTITY, F.FISCAL_YEAR, F.FISCAL_PERIOD]
    frame = records[keys + [EVENT_TIME, AVAILABLE_TIME, field]].copy()
    frame[F.FISCAL_YEAR] = frame[F.FISCAL_YEAR].astype(int)
    frame[F.FISCAL_PERIOD] = frame[F.FISCAL_PERIOD].astype(str)
    frame = frame.sort_values(AVAILABLE_TIME, kind="stable")
    by_fact = {key: group for key, group in frame.groupby(keys, sort=False)}
    rows = []
    for (entity, year, period), current in by_fact.items():
        prior = by_fact.get((entity, year - periods_back, period))
        if prior is None:
            continue
        event_time = current[EVENT_TIME].iloc[0]
        change_points = sorted(
            set(current[AVAILABLE_TIME]).union(prior[AVAILABLE_TIME])
        )
        first = current[AVAILABLE_TIME].min()
        for t in change_points:
            if t < first:
                continue
            c = current[current[AVAILABLE_TIME] <= t]
            p = prior[prior[AVAILABLE_TIME] <= t]
            if p.empty:
                continue
            rows.append(
                {
                    ENTITY: entity,
                    EVENT_TIME: event_time,
                    AVAILABLE_TIME: t,
                    "current": float(c[field].iloc[-1]),
                    "prior": float(p[field].iloc[-1]),
                }
            )
    return pd.DataFrame(
        rows, columns=[ENTITY, EVENT_TIME, AVAILABLE_TIME, "current", "prior"]
    )


def ref_revenue_growth_yoy(records):
    pairs = ref_paired_versions(records, F.REVENUES, periods_back=1)
    out = pairs[[ENTITY, EVENT_TIME, AVAILABLE_TIME]].copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        growth = pairs["current"] / pairs["prior"] - 1.0
    out[VALUE] = growth.where(pairs["prior"] > 0).to_numpy(dtype=float)
    return out


REFERENCE = {
    "revenue_growth_yoy": ref_revenue_growth_yoy,
    "roa_ttm": lambda r: ref_combine(
        [ref_ttm_flow(r, F.NET_INCOME), ref_latest_stock(r, F.ASSETS)], ttm.ratio
    ),
    "gross_margin_ttm": lambda r: ref_combine(
        [ref_ttm_flow(r, F.GROSS_PROFIT), ref_ttm_flow(r, F.REVENUES)], ttm.ratio
    ),
    "accruals": lambda r: ref_combine(
        [
            ref_ttm_flow(r, F.NET_INCOME),
            ref_ttm_flow(r, F.OPERATING_CASH_FLOW),
            ref_latest_stock(r, F.ASSETS),
        ],
        lambda income, cash, assets: ttm.ratio(income - cash, assets),
    ),
    "fcf_to_assets_ttm": lambda r: ref_combine(
        [
            ref_ttm_flow(r, F.OPERATING_CASH_FLOW),
            ref_ttm_flow(r, F.INVESTING_CASH_FLOW),
            ref_latest_stock(r, F.ASSETS),
        ],
        lambda operating, investing, assets: ttm.ratio(operating + investing, assets),
    ),
    "leverage": lambda r: ref_combine(
        [ref_latest_stock(r, F.LIABILITIES), ref_latest_stock(r, F.ASSETS)],
        ttm.ratio,
    ),
    "asset_growth_yoy": lambda r: ref_stock_growth_yoy(r, F.ASSETS),
    "net_issuance_yoy": lambda r: ref_stock_growth_yoy(r, F.BASIC_SHARES),
}

FIELDS = [
    F.REVENUES,
    F.NET_INCOME,
    F.GROSS_PROFIT,
    F.OPERATING_CASH_FLOW,
    F.INVESTING_CASH_FLOW,
    F.ASSETS,
    F.LIABILITIES,
    F.BASIC_SHARES,
    F.DILUTED_EPS,
]


# --------------------------------------------------------------------------
# Planted records
# --------------------------------------------------------------------------


def _planted(n_entities=24, years=7, seed=11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_entities):
        entity = f"E{(e * 7) % n_entities:03d}"  # not in sorted order
        # Every fifth entity moves its fiscal year end from December to
        # June half-way through, so period ends shift and one quarter of
        # the transition year is never filed.
        shift_year = 2012 + years // 2 if e % 5 == 0 else None
        for y in range(2012, 2012 + years):
            month0 = 6 if shift_year is not None and y >= shift_year else 0
            periods = [
                ("Q1", "quarterly", 3),
                ("Q2", "quarterly", 6),
                ("Q3", "quarterly", 9),
                ("FY", "annual", 12),
            ]
            if e % 7 == 3:  # serves its fourth quarter directly
                periods.append(("Q4", "quarterly", 12))
            if e % 6 == 1:  # also files a half-year record, not a quarter
                periods.append(("H1", "quarterly", 6))
            for period, timeframe, month in periods:
                if shift_year == y and period == "Q2":
                    continue
                if rng.random() < 0.06:  # a missing quarter or year
                    continue
                end = pd.Timestamp(y, 1, 1) + pd.DateOffset(months=month + month0)
                end = end - pd.Timedelta(days=1)
                lag = int(rng.integers(20, 70))
                filed = end + pd.Timedelta(days=lag)
                scale = 4.0 if period == "FY" else 1.0
                values = {
                    F.REVENUES: rng.uniform(-5, 100) * scale,
                    F.NET_INCOME: rng.normal(5, 3) * scale,
                    F.GROSS_PROFIT: rng.uniform(10, 40) * scale,
                    F.OPERATING_CASH_FLOW: rng.normal(6, 3) * scale,
                    F.INVESTING_CASH_FLOW: -rng.uniform(1, 4) * scale,
                    F.ASSETS: rng.uniform(-50, 1000),
                    F.LIABILITIES: rng.uniform(100, 500),
                    F.BASIC_SHARES: rng.uniform(-5, 110),
                    F.DILUTED_EPS: rng.normal(1, 0.3),
                }
                for name in values:
                    if rng.random() < 0.03:
                        values[name] = np.nan
                base = {
                    ENTITY: entity,
                    EVENT_TIME: end,
                    AVAILABLE_TIME: filed,
                    F.FISCAL_YEAR: y,
                    F.FISCAL_PERIOD: period,
                    "timeframe": timeframe,
                }
                rows.append({**base, **values})
                draw = rng.random()
                if draw < 0.15:  # a restatement months later
                    later = filed + pd.Timedelta(days=int(rng.integers(1, 400)))
                    revised = {k: v * rng.uniform(0.9, 1.1) for k, v in values.items()}
                    rows.append({**base, AVAILABLE_TIME: later, **revised})
                elif draw < 0.22:  # an amendment filed the same day
                    revised = {k: v * rng.uniform(0.9, 1.1) for k, v in values.items()}
                    rows.append({**base, **revised})
    frame = pd.DataFrame(rows)
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


CONTEXT = FeatureContext(interval="1d")


@pytest.mark.parametrize("seed", [11, 12, 13])
@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_every_fundamental_feature_matches_the_reference(name, seed):
    records = _planted(seed=seed)
    expected = REFERENCE[name](records)
    actual = getattr(F, name)(records, CONTEXT)
    assert len(expected) > 50
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True), expected.reset_index(drop=True)
    )


@pytest.mark.parametrize("field", [F.NET_INCOME, F.ASSETS])
def test_the_walks_match_the_reference(field):
    records = _planted(seed=5)
    for new, ref in [
        (ttm.ttm_flow, ref_ttm_flow),
        (ttm.latest_stock, ref_latest_stock),
        (ttm.stock_growth_yoy, ref_stock_growth_yoy),
    ]:
        pd.testing.assert_frame_equal(new(records, field), ref(records, field))


def test_the_walks_match_the_reference_with_zoned_times():
    records = _planted(seed=6)
    for column in (EVENT_TIME, AVAILABLE_TIME):
        records[column] = records[column].dt.tz_localize("UTC")
    pd.testing.assert_frame_equal(
        F.accruals(records, CONTEXT), REFERENCE["accruals"](records)
    )
    pd.testing.assert_frame_equal(
        F.revenue_growth_yoy(records, CONTEXT),
        REFERENCE["revenue_growth_yoy"](records),
    )


def test_no_records_give_the_same_empty_frame():
    records = _planted(seed=7).iloc[:0]
    for name in ("accruals", "leverage", "asset_growth_yoy", "revenue_growth_yoy"):
        pd.testing.assert_frame_equal(
            getattr(F, name)(records, CONTEXT), REFERENCE[name](records)
        )


def test_a_row_without_an_entity_is_left_out_as_before():
    records = _planted(seed=8)
    records.loc[records.index[:5], ENTITY] = None
    for name in ("roa_ttm", "asset_growth_yoy"):
        pd.testing.assert_frame_equal(
            getattr(F, name)(records, CONTEXT), REFERENCE[name](records)
        )


def test_a_version_never_available_does_not_break_the_pairing():
    """A record with no filing date is not a version anyone could read: it
    neither creates a change point nor supplies a value, and a fact whose
    only version has no date pairs with nothing."""
    records = _planted(seed=9)
    dated = F.revenue_growth_yoy(records, CONTEXT)
    undated = records.iloc[[0]].copy()
    undated[AVAILABLE_TIME] = pd.NaT
    undated[F.FISCAL_YEAR] = 2019  # a year after the last: no dated version
    restated = records.iloc[[1]].copy()
    restated[AVAILABLE_TIME] = pd.NaT
    restated[F.REVENUES] = 1e9  # an undated restatement of a dated fact
    with_undated = pd.concat([records, undated, restated], ignore_index=True)
    # Assigning NaT can change the column's unit (pandas 3 stores
    # microseconds); keep the planted records' unit so only the undated
    # rows differ.
    with_undated[AVAILABLE_TIME] = with_undated[AVAILABLE_TIME].astype(
        records[AVAILABLE_TIME].dtype
    )
    pd.testing.assert_frame_equal(F.revenue_growth_yoy(with_undated, CONTEXT), dated)
