"""
The panel kernels read a 2-D panel in place in whatever order it arrives.

`fit_preprocess_stats`, `apply_preprocess_stats`, `standardize_by_date` and
`rank_by_date` used to require C order, and a DataFrame's `to_numpy()` is
Fortran-ordered, so every call paid a transposing copy on the way in and,
under pandas 3, another building the frame from a C-ordered result. They now
take the strides as they are and answer in the order they were given. The
arithmetic and its order are unchanged, so every layout -- C, Fortran, a
strided or reversed view, a stride that is not a whole number of doubles --
must answer the same doubles as the C-ordered panel, NaN payloads included.

Row counts straddle apply's 8,192-row blocks on the Fortran path.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

_cpp: Any = None
try:
    from standard_quant_tools import _sqt_core as _cpp  # type: ignore[attr-defined]

    HAS_CPP = True
except ImportError:
    HAS_CPP = False

pytestmark = pytest.mark.skipif(not HAS_CPP, reason="_sqt_core not built")


def _panel(rows, cols, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, (rows, cols))
    x[rng.random(x.shape) < 0.05] = np.nan
    x[:, 0] = np.round(x[:, 0], 1)  # ties for the ranks
    if rows > 3:
        x[3, -1] = np.frombuffer(np.uint64(0xFFF8000000000123).tobytes())[0]
    return x


def _byte_offset(x):
    """The same values in a view whose row stride is not a whole number of
    doubles, which the bindings copy to C order first."""
    row_bytes = x.shape[1] * 8 + 1
    raw = np.zeros(x.shape[0] * row_bytes + 8, dtype=np.uint8)
    view = np.ndarray(x.shape, dtype=np.float64, buffer=raw, strides=(row_bytes, 8))
    view[...] = x
    return view


def _layouts(x):
    """(name, array) pairs holding the values of `x` in different layouts."""
    padded = np.empty((x.shape[0] * 2, x.shape[1] + 1))
    padded[::2, :-1] = x
    flipped = np.ascontiguousarray(x[::-1, ::-1])[::-1, ::-1]
    return [
        ("F", np.asfortranarray(x)),
        ("strided", padded[::2, :-1]),
        ("reversed", flipped),
        ("F slice", np.asfortranarray(np.hstack([x, x]))[:, : x.shape[1]]),
    ]


def _same(a, b):
    a = np.ascontiguousarray(a)
    b = np.ascontiguousarray(b)
    assert a.shape == b.shape
    assert a.tobytes() == b.tobytes(), np.flatnonzero(a.ravel() != b.ravel())[:5]


def _kernels(x, codes, n_dates):
    stats = _cpp.fit_preprocess_stats(np.ascontiguousarray(x), 0.01, 0.99)
    return {
        "fit": lambda v: np.stack(
            [
                _cpp.fit_preprocess_stats(v, 0.01, 0.99)[k]
                for k in ("lo", "hi", "mean", "std")
            ]
        ),
        "apply": lambda v: _cpp.apply_preprocess_stats(
            v, stats["lo"], stats["hi"], stats["mean"], stats["std"]
        ),
        "standardize": lambda v: _cpp.standardize_by_date(v, codes, n_dates, 3.0),
        "rank": lambda v: _cpp.rank_by_date(v, codes, n_dates),
    }


@pytest.mark.parametrize("rows", [1, 2, 9, 8_191, 8_192, 8_193, 20_011])
@pytest.mark.parametrize("cols", [1, 3])
def test_every_layout_answers_the_c_ordered_bits(rows, cols):
    x = _panel(rows, cols, rows * 10 + cols)
    n_dates = max(1, rows // 7)
    codes = (np.arange(rows, dtype=np.int64) * 5) % n_dates
    kernels = _kernels(x, codes, n_dates)
    for kernel in kernels.values():
        want = kernel(np.ascontiguousarray(x))
        for _layout, view in _layouts(x):
            _same(kernel(view), want)
        _same(kernel(_byte_offset(x)), want)


def test_a_fortran_panel_comes_back_fortran_and_the_rest_c():
    x = _panel(500, 4, 1)
    codes = np.repeat(np.arange(50, dtype=np.int64), 10)
    for name, kernel in _kernels(x, codes, 50).items():
        if name == "fit":
            continue
        assert kernel(np.asfortranarray(x)).flags.f_contiguous, name
        assert kernel(np.ascontiguousarray(x)).flags.c_contiguous, name
        assert kernel(_layouts(x)[1][1]).flags.c_contiguous, name


def test_a_single_column_is_both_orders_and_comes_back_c():
    x = _panel(300, 1, 2)
    codes = np.zeros(300, dtype=np.int64)
    out = _cpp.rank_by_date(x, codes, 1)
    assert out.flags.c_contiguous and out.flags.f_contiguous


def test_an_integer_panel_is_cast_as_before():
    x = np.arange(60, dtype=np.int64).reshape(20, 3) % 7
    codes = np.zeros(20, dtype=np.int64)
    _same(
        _cpp.rank_by_date(x, codes, 1),
        _cpp.rank_by_date(x.astype(np.float64), codes, 1),
    )
    _same(
        _cpp.rank_by_date(np.asfortranarray(x), codes, 1),
        _cpp.rank_by_date(x.astype(np.float64), codes, 1),
    )


def test_a_read_only_frame_block_is_read_in_place():
    """pandas 3 hands back its block read-only; nothing is written to it."""
    frame = pd.DataFrame(_panel(1_000, 3, 4))
    values = frame.to_numpy()
    values.flags.writeable = False
    before = values.copy()
    codes = np.repeat(np.arange(100, dtype=np.int64), 10)
    for kernel in _kernels(before, codes, 100).values():
        kernel(values)
    _same(values, before)


class TestTheInfinityRefusal:
    """The kernel flags an infinite column during its gather; the refusal
    still names the column of the first infinity in row-major order."""

    @pytest.mark.parametrize("order", ["C", "F"])
    def test_names_the_row_major_first_column(self, order):
        x = np.random.default_rng(5).normal(0, 1, (200, 6))
        x[150, 1] = np.inf  # first in memory in Fortran order
        x[40, 4] = -np.inf  # first in row-major order
        x[40, 5] = np.inf
        with pytest.raises(ValueError, match="column 4 holds an infinite value"):
            _cpp.fit_preprocess_stats(np.array(x, order=order), 0.01, 0.99)

    @pytest.mark.parametrize("order", ["C", "F"])
    def test_one_infinity_anywhere(self, order):
        for row, col in ((0, 0), (199, 5), (99, 2)):
            x = np.random.default_rng(row).normal(0, 1, (200, 6))
            x[row, col] = -np.inf
            with pytest.raises(ValueError, match=f"column {col} holds"):
                _cpp.fit_preprocess_stats(np.array(x, order=order), 0.01, 0.99)

    def test_nan_is_not_infinite(self):
        x = np.full((10, 2), np.nan)
        out = _cpp.fit_preprocess_stats(np.asfortranarray(x), 0.01, 0.99)
        assert np.isnan(out["lo"]).all() and (out["std"] == 1.0).all()
