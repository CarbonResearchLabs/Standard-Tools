"""
The price-factor windows answer the same doubles as the numpy loops.

Momentum and reversal are compounded over a sliding view instead of a
loop over dates; low volatility, low beta, residual momentum and the
52-week high run in `_sqt_core`. Each is held to the per-window numpy code
it replaced, bit for bit (the sign of a zero included), on panels with
gaps, one ticker or many, a benchmark column or the equal-weighted market.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.equity import price_factors as pf

_cpp: Any = None
try:
    from standard_quant_tools import _sqt_core as _cpp  # type: ignore[attr-defined]

    HAS_CPP = hasattr(_cpp, "rolling_residual_momentum")
except ImportError:
    HAS_CPP = False

requires_cpp = pytest.mark.skipif(not HAS_CPP, reason="price-factor kernels not built")


def _same_bits(a: np.ndarray, b: np.ndarray) -> None:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert a.shape == b.shape
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    keep = ~np.isnan(a)
    np.testing.assert_array_equal(
        np.ascontiguousarray(a[keep]).view(np.uint64),
        np.ascontiguousarray(b[keep]).view(np.uint64),
    )


def _panel(rows: int, names: int, seed: int, gap: float = 0.04) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = rng.normal(0.0004, 0.02, (rows, names))
    values[rng.random(values.shape) < gap] = np.nan
    values[: rows // 5, 0] = np.nan  # a late listing
    if names > 2:
        values[100:400, 2] = np.nan  # a long gap
    return pd.DataFrame(
        values,
        index=pd.bdate_range("2015-01-01", periods=rows),
        columns=[f"T{i}" for i in range(names)],
    )


# The loop over dates momentum and reversal used before the sliding view.
def _loop_compound(r: np.ndarray, window: int, need: int, take: int) -> np.ndarray:
    return pf._rolling(r, window, lambda s: pf._compound(r[s][:take], need))


@pytest.mark.parametrize("names", [1, 2, 7])
@pytest.mark.parametrize("coverage", [0.8, 1.0])
def test_momentum_and_reversal_are_the_loop(names, coverage):
    r = np.asfortranarray(_panel(600, names, names).to_numpy())
    m = pd.DataFrame(r).mean(axis=1).to_numpy() if names > 1 else r[:, 0]
    formation = pf.LOOKBACKS["momentum_12_1"] - pf._SKIP
    need = pf._needed(coverage, formation)
    _same_bits(pf._momentum(r, m, coverage), _loop_compound(r, 252, need, formation))
    w = pf.LOOKBACKS["reversal_1m"]
    need = pf._needed(coverage, w)
    _same_bits(pf._reversal(r, m, coverage), -_loop_compound(r, w, need, w))


def test_rolling_compound_on_a_short_history_is_all_nan():
    out = pf._rolling_compound(np.full((10, 3), 0.01), 21, 5)
    assert out.shape == (10, 3) and np.isnan(out).all()


@requires_cpp
@pytest.mark.parametrize(
    "rows,names,benchmark",
    [
        (400, 1, False),
        (400, 2, False),
        (500, 3, True),
        (700, 12, False),
        (300, 40, True),
    ],
)
@pytest.mark.parametrize("coverage", [0.8, 0.95])
def test_every_factor_is_the_numpy_loop(monkeypatch, rows, names, benchmark, coverage):
    frame = _panel(rows, names + int(benchmark), rows + names)
    benchmark = frame.columns[-1] if benchmark else None
    native = pf.compute_price_factors(frame, benchmark=benchmark, min_coverage=coverage)
    monkeypatch.setattr(pf, "HAS_CPP", False)
    numpy_loop = pf.compute_price_factors(
        frame, benchmark=benchmark, min_coverage=coverage
    )
    assert native["warnings"] == numpy_loop["warnings"]
    for name in pf.FACTORS:
        _same_bits(
            native["factors"][name].to_numpy(), numpy_loop["factors"][name].to_numpy()
        )
        assert native["factors"][name].index.equals(numpy_loop["factors"][name].index)
        assert list(native["factors"][name].columns) == list(
            numpy_loop["factors"][name].columns
        )


@requires_cpp
def test_a_c_ordered_panel_is_read_as_its_values():
    r = _panel(300, 4, 3).to_numpy()
    m = pd.DataFrame(r).mean(axis=1).to_numpy()
    fortran = _cpp.rolling_low_beta(np.asfortranarray(r), m, 252, 202)
    _same_bits(_cpp.rolling_low_beta(np.ascontiguousarray(r), m, 252, 202), fortran)


@requires_cpp
def test_refusals():
    r = np.zeros((300, 2))
    with pytest.raises(ValueError, match="2-D"):
        _cpp.rolling_low_volatility(np.zeros(300), 63, 50, 1.0)
    with pytest.raises(ValueError, match="window"):
        _cpp.rolling_high_52w_proximity(r, 0, 1)
    with pytest.raises(ValueError, match="dates"):
        _cpp.rolling_low_beta(r, np.zeros(299), 252, 3)
    with pytest.raises(ValueError, match="formation"):
        _cpp.rolling_residual_momentum(r, np.zeros(300), 252, 253, 3, 2)
