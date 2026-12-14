"""
The OOS calendar check counts the business days between adjacent dates with
numpy. The count must be `len(pd.bdate_range(prev, curr)) - 1` exactly --
`np.busday_count(prev, curr)` alone is one short whenever curr is a
business day -- so the same gaps are refused.
"""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.bridge import (
    _MAX_GAP_BUSINESS_DAYS,
    _assert_continuous_calendar,
)


def _reference_gaps(dates):
    return [
        (prev, curr)
        for prev, curr in zip(dates[:-1], dates[1:])
        if len(pd.bdate_range(prev, curr)) - 1 > _MAX_GAP_BUSINESS_DAYS
    ]


def _refused(dates):
    try:
        _assert_continuous_calendar(dates, "src")
    except ValidationError as exc:
        return str(exc)
    return None


def _reference_message(dates):
    gaps = _reference_gaps(dates)
    if not gaps:
        return None
    first_prev, first_curr = gaps[0]
    return (
        f"src: OOS prediction dates are discontinuous — {len(gaps)} gap(s) "
        f"longer than {_MAX_GAP_BUSINESS_DAYS} business days, the first between "
        f"{pd.Timestamp(first_prev).date()} and {pd.Timestamp(first_curr).date()}."
    )


def test_counts_equal_bdate_range_on_random_pairs():
    rng = np.random.default_rng(0)
    start = pd.Timestamp("2019-01-01")
    for _ in range(400):
        prev = start + pd.Timedelta(days=int(rng.integers(0, 2000)))
        curr = prev + pd.Timedelta(days=int(rng.integers(0, 30)))
        dates = pd.DatetimeIndex([prev, curr])
        want = _reference_message(dates)
        got = _refused(dates)
        if want is None:
            assert got is None, (prev, curr)
        else:
            assert got is not None and got.startswith(want), (prev, curr)


@pytest.mark.parametrize(
    "prev,curr",
    [
        # Monday to the Monday two weeks on: 10 business days, accepted.
        ("2024-01-01", "2024-01-15"),
        # Monday to the Tuesday after: 11, refused.
        ("2024-01-01", "2024-01-16"),
        # Friday to the Monday 11 business days on.
        ("2024-01-05", "2024-01-22"),
        # Ending on a Saturday: the range has no session for curr.
        ("2024-01-01", "2024-01-13"),
        ("2024-01-01", "2024-01-20"),
        # Starting on a Sunday.
        ("2023-12-31", "2024-01-15"),
        ("2023-12-31", "2024-01-16"),
    ],
)
def test_the_business_day_edge(prev, curr):
    dates = pd.DatetimeIndex([prev, curr])
    want = _reference_message(dates)
    got = _refused(dates)
    assert (got is None) == (want is None)
    if want is not None:
        assert got.startswith(want)


def test_plain_busday_count_would_be_one_long_on_a_weekend_end():
    # Monday 2024-01-01 to Saturday 2024-01-13: nine sessions after the first.
    prev, curr = np.datetime64("2024-01-01"), np.datetime64("2024-01-13")
    assert len(pd.bdate_range(str(prev), str(curr))) - 1 == 9
    assert np.busday_count(prev, curr + np.timedelta64(1, "D")) - 1 == 9
    assert np.busday_count(prev, curr) == 10
    # Friday 2023-12-29 to that Saturday the range counts 10 (accepted)
    # where the plain count says 11 (refused).
    friday = np.datetime64("2023-12-29")
    assert len(pd.bdate_range(str(friday), str(curr))) - 1 == 10
    assert np.busday_count(friday, curr) == 11
    assert _refused(pd.DatetimeIndex([str(friday), str(curr)])) is None


def test_time_zone_aware_and_intraday_dates():
    dates = pd.DatetimeIndex(
        ["2024-01-01 23:00", "2024-01-16 01:00", "2024-01-17 22:00"]
    ).tz_localize("America/New_York")
    want = _reference_message(dates)
    got = _refused(dates)
    assert want is not None and got.startswith(want)
