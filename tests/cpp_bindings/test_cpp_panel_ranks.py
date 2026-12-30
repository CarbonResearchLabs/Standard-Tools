"""
The panel kernels rank as pandas does, bit for bit, at every cross-section
length.

From 256 values a cross-section is ranked by a radix sort on the values'
bits rather than by a comparison sort. The two can only disagree on the
order of equal values, and a tie takes the mean of its ordinals whatever its
order inside, so the ranks must not move. Held here against
`groupby(...).rank()` either side of the switch, with ties, both zeros, both
infinities and gaps, and through the Spearman correlation, per date and
pooled (whose sort is split into runs and merged).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

_cpp: Any = None
try:
    from standard_quant_tools import _sqt_core as _cpp  # type: ignore[attr-defined]

    HAS_CPP = hasattr(_cpp, "rank_by_date")
except ImportError:
    HAS_CPP = False

pytestmark = pytest.mark.skipif(not HAS_CPP, reason="rank_by_date not built")


def _panel(n_dates: int, n_names: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    codes = np.repeat(np.arange(n_dates, dtype=np.int64), n_names)
    values = rng.normal(0, 1, (codes.size, 3))
    values[:, 1] = np.round(values[:, 1], 1)  # ties
    values[::7, 2] = -0.0
    values[3::7, 2] = 0.0
    values[5::97, 0] = np.inf
    values[6::97, 0] = -np.inf
    values[rng.random(values.shape) < 0.05] = np.nan
    return codes, values


@pytest.mark.parametrize("n_names", [7, 255, 256, 257, 1031])
def test_rank_by_date_is_pandas_rank(n_names):
    codes, values = _panel(5, n_names, n_names)
    got = _cpp.rank_by_date(values, codes, 5)
    want = pd.DataFrame(values).groupby(codes).rank().to_numpy()
    np.testing.assert_array_equal(got, want)
    assert got.tobytes() == want.tobytes()


@pytest.mark.parametrize("order", ["C", "F", "reversed"])
@pytest.mark.parametrize("n_names", [1, 31, 257, 1031])
def test_counts_share_the_ranking_mask_and_layout(order, n_names):
    codes, values = _panel(6, n_names, 49)
    values[codes == 3, 1] = np.nan
    order_by_row = np.random.default_rng(4).permutation(len(values))
    codes = codes[order_by_row]
    values = values[order_by_row]
    if order == "reversed":
        codes, values = codes[::-1].copy(), values[::-1, ::-1]
    else:
        values = np.asarray(values, order=order)
    values.flags.writeable = False
    ranks, counts = _cpp._rank_and_counts(values, codes, 7)
    expected = pd.DataFrame(values).groupby(codes).transform("count")
    assert ranks.tobytes() == _cpp.rank_by_date(values, codes, 7).tobytes()
    assert counts.tobytes() == expected.to_numpy(dtype=float).tobytes()
    assert ranks.flags.f_contiguous == counts.flags.f_contiguous == (order == "F")
    assert not np.shares_memory(ranks, counts)


@pytest.mark.parametrize("n_names", [255, 256, 300, 4099])
def test_spearman_is_pearson_of_pandas_ranks(n_names):
    codes, values = _panel(4, n_names, 100 + n_names)
    x, y = values[:, 0].copy(), values[:, 1].copy()
    got = _cpp.cross_sectional_correlation(x, y, codes, 4, True)
    keep = ~(np.isnan(x) | np.isnan(y))
    frame = pd.DataFrame({"x": x[keep], "y": y[keep]})
    ranks = frame.groupby(codes[keep]).rank()
    want = _cpp.cross_sectional_correlation(
        ranks["x"].to_numpy(), ranks["y"].to_numpy(), codes[keep], 4, False
    )
    assert got.tobytes() == want.tobytes()


def test_pooled_spearman_is_pearson_of_pandas_ranks():
    rng = np.random.default_rng(8)
    x = np.round(rng.normal(0, 1, 80_000), 2)
    y = np.round(0.3 * x + rng.normal(0, 1, 80_000), 2)
    x[:2] = [-0.0, 0.0]
    codes = np.zeros(x.size, dtype=np.int64)
    got = _cpp.cross_sectional_correlation(x, y, codes, 1, True)
    want = _cpp.cross_sectional_correlation(
        pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy(), codes, 1, False
    )
    assert got.tobytes() == want.tobytes()
