"""Native and NumPy scans against an independent, direct window calculation."""

from math import fsum

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.equity import liquidity as module

requires_cpp = pytest.mark.skipif(
    not module.HAS_CPP, reason="liquidity kernel not built"
)


def _panel(rows, names):
    rng = np.random.default_rng(123)
    prices = rng.uniform(1, 30, (rows, names))
    volumes = rng.integers(0, 30, (rows, names)).astype(float)
    prices[5::6] = prices[4 : rows - 1 : 6]
    prices[4::7, ::2] = np.nan
    volumes[1::5, 1::2] = np.nan
    volumes[::9] = 0.0
    return prices, volumes


def _reference(prices, volumes, window):
    """Recompute each window directly, including its first day's predecessor."""
    rows, names = prices.shape
    out = np.empty((7, rows, names))
    for j in range(names):
        for t in range(rows):
            dollars, impacts, returns = [], [], []
            for day in range(max(0, t - window + 1), t + 1):
                price, shares = prices[day, j], volumes[day, j]
                if np.isnan(price) or np.isnan(shares):
                    continue
                dollars.append(price * shares)
                if (
                    day == 0
                    or np.isnan(prices[day - 1, j])
                    or np.isnan(volumes[day - 1, j])
                ):
                    continue
                change = price / prices[day - 1, j] - 1.0
                returns.append(change)
                if shares > 0:
                    impacts.append(abs(change) / (price * shares) * 1e6)
            out[:, t, j] = [
                fsum(dollars),
                fsum(impacts),
                len(dollars),
                len(returns),
                len(impacts),
                dollars.count(0),
                returns.count(0),
            ]
    return out


@pytest.mark.parametrize("window", [2, 3, 7, 20, 40, 41, 100])
def test_sums_match_a_direct_window_oracle(window):
    close, volume = _panel(41, 4)
    expected = _reference(close, volume, window)
    actual = module._numpy_totals(close, volume, window)
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=0)
    if module.HAS_CPP:
        native = module._cpp_core.rolling_equity_liquidity(close, volume, window)
        np.testing.assert_array_equal(
            np.asarray(actual).view(np.uint64), np.asarray(native).view(np.uint64)
        )


def test_expired_outlier_leaves_no_residual_in_later_windows():
    prices = np.array([1, 1, 1, 1, 1, 1, 1, 1], dtype=float)[:, None]
    shares = np.array([2, 1e24, 4, 5, 6, 7, 8, 9], dtype=float)[:, None]
    totals = module._numpy_totals(prices, shares, 3)
    assert totals[0][4, 0] == 15.0
    if module.HAS_CPP:
        native = module._cpp_core.rolling_equity_liquidity(prices, shares, 3)
        np.testing.assert_array_equal(totals, native)


@requires_cpp
@pytest.mark.parametrize(
    "rows,names,window", [(0, 2, 2), (3, 0, 2), (1, 1, 30), (170, 17, 20), (801, 6, 63)]
)
def test_native_layout_and_empty_axes(rows, names, window):
    close, volume = _panel(rows, names)
    native = module._cpp_core.rolling_equity_liquidity(close, volume, window)
    assert len(native) == 7
    assert all(a.shape == close.shape and a.flags.f_contiguous for a in native)
    expected = module._numpy_totals(close, volume, window)
    np.testing.assert_array_equal(native, expected)
    alternate = module._cpp_core.rolling_equity_liquidity(
        np.asfortranarray(close), np.asfortranarray(volume), window
    )
    np.testing.assert_array_equal(native, alternate)


@requires_cpp
def test_public_path_calls_kernel_and_thresholds_are_bit_identical(monkeypatch):
    prices, shares = _panel(200, 8)
    frames = [
        pd.DataFrame(
            a, index=pd.bdate_range("2023-01-02", periods=200), columns=list("ABCDEFGH")
        )
        for a in (prices, shares)
    ]
    calls = []
    original = module._cpp_core.rolling_equity_liquidity

    def record(*args):
        calls.append(args[-1])
        return original(*args)

    monkeypatch.setattr(module._cpp_core, "rolling_equity_liquidity", record)
    options = dict(
        window=21,
        min_adv=200,
        min_coverage=0.7,
        max_zero_volume_fraction=0.15,
        max_amihud=4000,
    )
    actual = module.equity_liquidity(*frames, **options)
    assert calls == [21]
    monkeypatch.setattr(module, "HAS_CPP", False)
    fallback = module.equity_liquidity(*frames, **options)
    assert calls == [21]
    pd.testing.assert_frame_equal(actual, fallback, check_exact=True)


@requires_cpp
def test_native_validates_shape_window_and_inputs():
    kernel = module._cpp_core.rolling_equity_liquidity
    a = np.ones((4, 3))
    for x, y in [(a, a[:, :1]), (a[:, 0], a), (a, a.ravel())]:
        with pytest.raises(ValueError, match="shape"):
            kernel(x, y, 3)
    for width in [0, -1, 1]:
        with pytest.raises(ValueError, match="window"):
            kernel(a, a, width)
    for prices, volumes in [
        (a * 0, a),
        (a, -a),
        (a * np.inf, a),
        (a, a * np.inf),
        (a * 1e300, a * 1e300),
    ]:
        with pytest.raises(ValueError):
            kernel(prices, volumes, 2)


@requires_cpp
def test_large_partial_blocks_preserve_all_seven_totals_and_first_error():
    # Large enough to cross the parallel policy threshold. Compare with
    # the independent NumPy implementation, including the short last block.
    prices, volume = _panel(2051, 53)
    kernel = module._cpp_core.rolling_equity_liquidity
    expected = module._numpy_totals(prices, volume, 63)
    actual = kernel(prices, volume, 63)
    for x, y in zip(expected, actual):
        np.testing.assert_array_equal(x.view(np.uint64), y.view(np.uint64))
    # The lower column fails later in row order. Preserve that error even
    # when a worker on another column encounters a different failure first.
    prices[-1, 0] = -1.0
    prices[0, -1], volume[0, -1] = 1e-300, 1e-300
    with pytest.raises(ValueError, match="positive closes"):
        kernel(prices, volume, 63)
    with pytest.raises(ValueError, match="underflow"):
        kernel(prices[:, 1:], volume[:, 1:], 63)
