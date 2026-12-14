"""
`reality_check_draws` is `_rc_bootstrap_means`' numpy draw loop, bit for bit.

The generator stays in Python, so a seeded p-value cannot move; what could
move is the summation order, which numpy picks from the layout (blocks one
after another with several columns, pairwise with one). Both are held here
against the numpy loop on random data, with the sign of every zero.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.backtesting import overfitting

_cpp: Any = None
try:
    from standard_quant_tools import _sqt_core as _cpp  # type: ignore[attr-defined]

    HAS_CPP = hasattr(_cpp, "reality_check_draws")
except ImportError:
    HAS_CPP = False

pytestmark = pytest.mark.skipif(not HAS_CPP, reason="reality_check_draws not built")


def _bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a).view(np.uint64)


def _both(monkeypatch, differences, n_bootstrap, block_size, seed, **kw):
    native = overfitting._rc_bootstrap_means(
        differences, n_bootstrap, block_size, seed, **kw
    )
    monkeypatch.setattr(overfitting, "HAS_CPP", False)
    numpy_loop = overfitting._rc_bootstrap_means(
        differences, n_bootstrap, block_size, seed, **kw
    )
    monkeypatch.setattr(overfitting, "HAS_CPP", True)
    return native, numpy_loop


@pytest.mark.parametrize(
    "n,k,block_size",
    [
        (250, 1, 20),  # one column: pairwise over 12 blocks
        (250, 3, 20),
        (500, 1, 1),  # 499 blocks pairwise, split recursively
        (20_000, 1, 2),  # past numpy's 8,192-value buffer
        (1_000, 50, 7),
        (120, 2, 30),  # four blocks
    ],
)
@pytest.mark.parametrize(
    "studentise,circular", [(False, True), (True, False), (True, True)]
)
def test_the_draws_are_the_numpy_loops(
    monkeypatch, n, k, block_size, studentise, circular
):
    rng = np.random.default_rng(n * 31 + k)
    differences = rng.normal(0.0002, 0.01, (n, k))
    (draws, errors), (ref_draws, ref_errors) = _both(
        monkeypatch,
        differences,
        150,
        block_size,
        11,
        studentise=studentise,
        circular=circular,
    )
    np.testing.assert_array_equal(_bits(draws), _bits(ref_draws))
    if studentise:
        np.testing.assert_array_equal(_bits(errors), _bits(ref_errors))
    else:
        assert errors is None and ref_errors is None


@pytest.mark.parametrize("method", ["white", "hansen_spa"])
def test_seeded_p_values_do_not_move(monkeypatch, method):
    rng = np.random.default_rng(4)
    index = pd.bdate_range("2020-01-01", periods=400)
    candidates = pd.DataFrame(rng.normal(0.0003, 0.01, (400, 12)), index=index)
    benchmark = pd.Series(rng.normal(0.0001, 0.01, 400), index=index)

    def run():
        return overfitting.reality_check(
            candidate_returns=candidates,
            benchmark_returns=benchmark,
            method=method,
            n_bootstrap=300,
            seed=5,
        )

    native = run()
    monkeypatch.setattr(overfitting, "HAS_CPP", False)
    assert native == run()


def test_the_pairwise_question_does_not_move(monkeypatch):
    rng = np.random.default_rng(8)
    index = pd.bdate_range("2020-01-01", periods=300)
    strategy = pd.Series(rng.normal(0.0005, 0.01, 300), index=index)
    alternatives = pd.DataFrame(rng.normal(0.0002, 0.01, (300, 1)), index=index)

    def run():
        return overfitting.reality_check(
            question="beats_every_alternative",
            strategy_returns=strategy,
            alternative_returns=alternatives,
            n_bootstrap=400,
            seed=9,
        )

    native = run()
    monkeypatch.setattr(overfitting, "HAS_CPP", False)
    assert native == run()


def test_refusals():
    block = np.zeros((10, 2))
    starts = np.zeros((3, 4), dtype=np.int64)
    with pytest.raises(ValueError, match="outside"):
        _cpp.reality_check_draws(block, block, starts + 10, 3, 2, 8, 1.0, False)
    with pytest.raises(ValueError, match="integer"):
        _cpp.reality_check_draws(
            block, block, starts.astype(float), 3, 2, 8, 1.0, False
        )
    with pytest.raises(ValueError, match="whole"):
        _cpp.reality_check_draws(block, block, starts, 5, 2, 8, 1.0, False)
    with pytest.raises(ValueError, match="one shape"):
        _cpp.reality_check_draws(block, np.zeros((10, 3)), starts, 3, 2, 8, 1.0, False)
