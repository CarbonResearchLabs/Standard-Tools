"""
The native stochastic oscillator returns the monotonic-deque kernel's bits.

The kernel finds each window's highest high and lowest low from block
extremes (a suffix of one block of k_period bars joined to a prefix of the
next) where it used to keep two monotonic deques of indices. The answer must
not move a bit, so the deque algorithm is written out below in plain Python
-- the same comparisons, pops and arithmetic, in IEEE doubles -- and the
native result is compared with it as raw 64-bit patterns, which also tells
+0.0 from -0.0. That matters: the one way two equal extremes can differ is
the sign of a zero, and the deques kept the newest of tied extremes.

The cases cross the block boundary (series lengths that are and are not a
multiple of the period, a period of one bar and of the whole series), carry
missing and infinite values in each input, and are full of ties.
"""

from collections import deque
from typing import Any

import numpy as np
import pytest

_cpp: Any = pytest.importorskip(
    "standard_quant_tools._sqt_core", reason="native extension not built"
)


def _deque_stochastic(high, low, close, k_period: int, d_period: int) -> np.ndarray:
    n = len(close)
    out = np.full((n, 2), np.nan)
    if k_period < 1 or n < k_period or d_period <= 0:
        return out
    h, lo, c = (list(map(float, a)) for a in (high, low, close))
    fin = np.isfinite
    k_vals = [float("nan")] * n
    max_dq: deque = deque()
    min_dq: deque = deque()
    missing = 0
    for i in range(n):
        ws = i - k_period + 1
        if ws >= 1 and (not fin(h[ws - 1]) or not fin(lo[ws - 1])):
            missing -= 1
        h_missing, l_missing = not fin(h[i]), not fin(lo[i])
        if h_missing or l_missing:
            missing += 1
        while max_dq and max_dq[0] < ws:
            max_dq.popleft()
        while min_dq and min_dq[0] < ws:
            min_dq.popleft()
        if not h_missing:
            while max_dq and h[max_dq[-1]] <= h[i]:
                max_dq.pop()
            max_dq.append(i)
        if not l_missing:
            while min_dq and lo[min_dq[-1]] >= lo[i]:
                min_dq.pop()
            min_dq.append(i)
        if i >= k_period - 1 and missing == 0 and fin(c[i]):
            hi, low_ = h[max_dq[0]], lo[min_dq[0]]
            rng = hi - low_
            k_vals[i] = 100.0 * (c[i] - low_) / rng if rng > 0.0 else 0.0
    sk, count, nan_k = 0.0, 0, 0
    for i in range(k_period - 1, n):
        k_in = k_vals[i]
        out[i, 0] = k_in
        if not fin(k_in):
            nan_k += 1
        else:
            sk += k_in
        count += 1
        if count >= d_period:
            out[i, 1] = sk / d_period if nan_k == 0 else float("nan")
            k_out = k_vals[i - d_period + 1]
            if not fin(k_out):
                nan_k -= 1
            else:
                sk -= k_out
    return out


def _bits(values: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(values, dtype=np.float64)).view(np.uint64)


def _assert_same_bits(native: Any, reference: Any) -> None:
    native, reference = np.asarray(native), np.asarray(reference)
    assert native.shape == reference.shape
    differ = np.flatnonzero(_bits(native) != _bits(reference))
    assert differ.size == 0, (
        f"{differ.size} values differ, first at flat index {differ[:5]}: "
        f"native {native.ravel()[differ[:5]]} vs reference "
        f"{reference.ravel()[differ[:5]]}"
    )


def _series(kind: str, n: int, seed: int):
    rng = np.random.default_rng(seed)
    if kind == "prices":
        close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        high = close * (1 + np.abs(rng.normal(0, 0.005, n)))
        low = close * (1 - np.abs(rng.normal(0, 0.005, n)))
        return high, low, close
    high = np.round(rng.normal(0, 1, n), 1)
    low = high - np.abs(np.round(rng.normal(0, 0.5, n), 1))
    close = np.round((high + low) / 2, 1)
    if kind == "gaps":
        for arr in (high, low, close):
            hit = rng.random(n) < 0.04
            arr[hit] = rng.choice([np.nan, np.inf, -np.inf], hit.sum())
    if kind == "zeros":
        for arr in (high, low, close):
            hit = rng.random(n) < 0.4
            arr[hit] = rng.choice([0.0, -0.0], hit.sum())
    return high, low, close


@pytest.mark.parametrize("kind", ["prices", "ties", "gaps", "zeros"])
@pytest.mark.parametrize("n", [1, 13, 14, 28, 251])
@pytest.mark.parametrize("k_period", [1, 2, 5, 14, 15, 64, 251])
def test_native_stochastic_equals_the_deque_algorithm(kind, n, k_period):
    if k_period > n:
        pytest.skip("period longer than the series")
    high, low, close = _series(kind, n, seed=n * 1000 + k_period)
    for d_period in (1, 3):
        _assert_same_bits(
            _cpp.stochastic_oscillator(high, low, close, k_period, d_period),
            _deque_stochastic(high, low, close, k_period, d_period),
        )


def test_a_zero_low_takes_the_sign_of_the_newest_zero():
    # close - lo is -0.0 against a +0.0 low and +0.0 against a -0.0 low, so
    # %K shows which zero the window's minimum was read from.
    for signs in ([0.0, -0.0, 0.0], [-0.0, 0.0, -0.0], [0.0, 0.0, -0.0]):
        low = np.array(signs)
        high = np.ones(3)
        close = np.full(3, -0.0)
        _assert_same_bits(
            _cpp.stochastic_oscillator(high, low, close, 2, 1),
            _deque_stochastic(high, low, close, 2, 1),
        )


def test_the_panel_returns_the_single_series_bits():
    rng = np.random.default_rng(7)
    shape = (9, 300)
    high = np.round(rng.normal(0, 1, shape), 1)
    low = high - np.abs(np.round(rng.normal(0, 0.5, shape), 1))
    close = (high + low) / 2
    low[rng.random(shape) < 0.2] = -0.0
    high[rng.random(shape) < 0.02] = np.nan
    res = _cpp.technical_indicators_panel(
        high, low, close, compute_stochastic=True, stoch_k_period=14, stoch_d_period=3
    )
    for t in range(shape[0]):
        _assert_same_bits(
            np.asarray(res["stochastic_oscillator"])[t],
            _deque_stochastic(high[t], low[t], close[t], 14, 3),
        )
