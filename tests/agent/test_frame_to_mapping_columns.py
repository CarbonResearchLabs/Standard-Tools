"""
`handoff._frame_to_mapping` reads each column from one float array with the
labels stringified once. The mapping -- keys, values and key order -- must
be what the per-cell `dropna().items()` walk gave, and a column name that
appears twice is refused.
"""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.agent.runtimes import handoff
from standard_quant_tools.error import ValidationError


def _reference(frame):
    return {
        str(column): {
            str(index): float(value) for index, value in frame[column].dropna().items()
        }
        for column in frame.columns
    }


def _assert_same(got, want):
    assert got == want
    assert list(got) == list(want)
    for key in want:
        assert list(got[key]) == list(want[key])
        for label in want[key]:
            # -0.0 == 0.0, so compare the bits too.
            assert np.float64(got[key][label]).tobytes() == (
                np.float64(want[key][label]).tobytes()
            )


def _panel(seed, n_dates=60, n_entities=7):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        rng.normal(size=(n_dates, n_entities)),
        index=pd.bdate_range("2021-01-04", periods=n_dates),
        columns=[f"T{i}" for i in range(n_entities)],
    )
    return frame.mask(rng.random(frame.shape) < 0.2)


@pytest.mark.parametrize(
    "make",
    [
        lambda: _panel(0),
        lambda: _panel(1).set_axis([str(d.date()) for d in _panel(1).index]),
        lambda: _panel(2).tz_localize("UTC"),
        lambda: _panel(3).astype("float32"),
        lambda: _panel(4).astype("Float64"),
        lambda: pd.DataFrame(
            {
                "ints": [1, 2, 3, 4],
                "bools": [True, False, True, True],
                "objects": ["1.5", None, "-0.0", "2"],
                "edges": [np.inf, -np.inf, -0.0, np.nan],
                "empty": [np.nan] * 4,
            },
            index=[3, 1, 3, 0],  # repeated label: the later value wins
        ),
        lambda: pd.DataFrame({1: [0.5, np.nan], "x": [np.nan, 2.0]}),
        lambda: pd.DataFrame(index=pd.bdate_range("2021-01-04", periods=3)),
        lambda: pd.DataFrame({"a": []}, dtype=float),
    ],
)
def test_mapping_equals_the_per_cell_walk(make):
    frame = make()
    _assert_same(handoff._frame_to_mapping(frame), _reference(frame))


@pytest.mark.parametrize(
    "columns", [["A", "A"], [1, "1"]], ids=["repeated", "same-string"]
)
def test_a_column_named_twice_is_refused(columns):
    frame = pd.DataFrame([[1.0, 2.0]], columns=columns, index=["2024-01-02"])
    with pytest.raises(ValidationError, match="more than once"):
        handoff._frame_to_mapping(frame)


def test_text_that_is_not_a_number_is_still_an_error():
    frame = pd.DataFrame({"a": ["1.5", "x"]})
    with pytest.raises(ValueError):
        handoff._frame_to_mapping(frame)
