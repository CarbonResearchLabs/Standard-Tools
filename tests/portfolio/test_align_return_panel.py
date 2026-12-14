"""
align_return_panel aligns a wide returns frame in one pass where it can. The
aligned frame -- values, dates, index frequency, column order -- the report,
and every refusal must be those of `align_return_streams` over
`streams_from_panel`.
"""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.portfolio import streams as streams_mod
from standard_quant_tools.portfolio.streams import (
    align_return_panel,
    align_return_streams,
    streams_from_panel,
)


def _per_stream(frame, min_overlap, columns=None):
    return align_return_streams(
        streams_from_panel(frame, what="w", columns=columns),
        min_overlap=min_overlap,
        what="w",
    )


def _random_panel(rng):
    n = int(rng.integers(5, 60))
    k = int(rng.integers(1, 6))
    freq = rng.choice(["B", "D", "h", "none"])
    if freq == "none":
        pool = pd.date_range("2020-01-01", periods=200).to_numpy()
        index = pd.DatetimeIndex(np.sort(rng.choice(pool, n, replace=False)))
    else:
        index = pd.date_range("2020-01-01", periods=n, freq=freq)
    if rng.random() < 0.3:
        index = index.tz_localize("UTC")
    frame = pd.DataFrame(
        rng.normal(0, 0.01, (n, k)), index=index, columns=[f"c{i}" for i in range(k)]
    )
    for j in range(k):
        draw = rng.random()
        if draw < 0.25:
            frame.iloc[: int(rng.integers(0, n // 2)), j] = np.nan
        elif draw < 0.5:
            frame.iloc[n - int(rng.integers(0, n // 2)) :, j] = np.nan
        elif draw < 0.7:
            frame.iloc[rng.random(n) < 0.2, j] = np.nan
    if rng.random() < 0.3:
        frame = frame.iloc[rng.permutation(n)]
    elif rng.random() < 0.2:
        frame = frame.iloc[::-1]
    return frame


def _assert_same(got, want):
    pd.testing.assert_frame_equal(got[0], want[0], check_exact=True, check_freq=True)
    assert got[1] == want[1]


def test_random_panels_align_as_the_streams_do():
    rng = np.random.default_rng(7)
    compared = 0
    for _ in range(300):
        frame = _random_panel(rng)
        try:
            want = _per_stream(frame, 1)
        except ValidationError as exc:
            with pytest.raises(ValidationError) as got:
                align_return_panel(frame, min_overlap=1, what="w")
            assert str(got.value) == str(exc)
            continue
        assert streams_mod._aligned_panel_or_none(frame, 1, "w", None) is not None
        _assert_same(align_return_panel(frame, min_overlap=1, what="w"), want)
        compared += 1
    assert compared > 200


def test_chosen_columns_and_string_dates():
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        rng.normal(0, 0.01, (40, 4)),
        index=[str(d.date()) for d in pd.bdate_range("2023-01-02", periods=40)],
        columns=["a", "b", "c", "d"],
    )
    frame.iloc[:5, 2] = np.nan
    got = align_return_panel(frame, min_overlap=3, what="w", columns=["c", "a"])
    _assert_same(got, _per_stream(frame, 3, ["c", "a"]))
    assert list(got[0].columns) == ["c", "a"]


def _base(n=30):
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        rng.normal(0, 0.01, (n, 3)),
        index=pd.bdate_range("2022-01-03", periods=n),
        columns=["a", "b", "c"],
    )


def _refusal_cases():
    level = _base()
    level["b"] = 100 + np.arange(30.0)
    infinite = _base()
    infinite.iloc[4, 1] = np.inf
    blank = _base()
    blank["c"] = np.nan
    disjoint = _base()
    disjoint.iloc[:20, 0] = np.nan
    disjoint.iloc[10:, 1] = np.nan
    repeated_date = _base()
    repeated_date.index = repeated_date.index[:-1].append(repeated_date.index[:1])
    repeated_name = _base()
    repeated_name.columns = ["a", "a", "c"]
    text = _base().astype(object)
    text.iloc[2, 0] = "n/a"
    positional = _base().reset_index(drop=True)
    missing_date = _base()
    missing_date.index = missing_date.index.insert(3, pd.NaT)[:-1]
    return {
        "level": (level, 2, None),
        "infinite": (infinite, 2, None),
        "blank column": (blank, 2, None),
        "short overlap": (disjoint, 5, None),
        "repeated date": (repeated_date, 2, None),
        "repeated name": (repeated_name, 2, None),
        "text": (text, 2, None),
        "positional": (positional, 2, None),
        "missing date": (missing_date, 2, None),
        "unknown column": (_base(), 2, ["a", "z"]),
        "min_overlap zero": (_base(), 0, None),
        "min_overlap bool": (_base(), True, None),
    }


@pytest.mark.parametrize("case", sorted(_refusal_cases()))
def test_refusals_read_as_the_per_stream_steps(case):
    frame, min_overlap, columns = _refusal_cases()[case]
    with pytest.raises(ValidationError) as want:
        _per_stream(frame, min_overlap, columns)
    with pytest.raises(ValidationError) as got:
        align_return_panel(frame, min_overlap=min_overlap, what="w", columns=columns)
    assert str(got.value) == str(want.value)


def test_a_level_column_near_the_line_is_decided_by_the_exact_rule():
    frame = _base()
    frame["b"] = 0.9999999999  # just under the line: accepted, slowly
    assert streams_mod._aligned_panel_or_none(frame, 2, "w", None) is None
    _assert_same(
        align_return_panel(frame, min_overlap=2, what="w"), _per_stream(frame, 2)
    )
