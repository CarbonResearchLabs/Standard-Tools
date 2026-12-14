"""
backtest_grid builds a registry strategy's signal rows with each indicator
computed once per distinct value. The rows, and so the whole results table,
must equal calling the registry function once per combination.
"""

from itertools import product

import numpy as np
import pandas as pd
import pytest

import standard_quant_tools.backtest.strategies as strategies_mod
from standard_quant_tools.backtest import backtest_grid
from standard_quant_tools.backtest.strategies import STRATEGY_REGISTRY
from standard_quant_tools.error import ValidationError

GRIDS = {
    "sma_crossover": {"fast_period": [3, 5, 8], "slow_period": [5, 13, 21]},
    "rsi_mean_reversion": {
        "period": [5, 9, 14],
        "oversold": [20, 30.0, 35],
        "overbought": [65, 70],
    },
    "macd_crossover": {"fast": [5, 8], "slow": [13, 21], "signal": [4, 9]},
    "bollinger_reversion": {"period": [5, 10, 20], "num_std": [1.0, 2, 2.5]},
    "donchian_breakout": {"entry_period": [5, 10, 20], "exit_period": [3, 5, 10]},
    "momentum_timeseries": {"lookback": [5, 20, 60], "threshold": [0.0, 0.03]},
    "vwap_reversion": {"period": [5, 10, 20], "entry_threshold": [0.005, 0.02]},
    "adx_trend": {"adx_period": [7, 14], "adx_threshold": [15, 25.0]},
}


def _frame(n=400, seed=3, gap=True):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, n)))
    high = close * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.006, n)))
    frame = pd.DataFrame(
        {
            "Open": close,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": rng.integers(100_000, 1_000_000, n).astype(float),
        },
        index=pd.bdate_range("2015-01-02", periods=n),
    )
    if gap:
        # A missing bar mid-series: every indicator window holding it is NaN.
        frame.iloc[150, frame.columns.get_loc("Close")] = np.nan
    return frame


def _reference_rows(name, frame, grid):
    keys = list(grid)
    return [
        STRATEGY_REGISTRY[name](frame, **dict(zip(keys, combo))).to_numpy(
            dtype=np.float64
        )
        for combo in product(*grid.values())
    ]


@pytest.mark.parametrize("name", sorted(GRIDS))
@pytest.mark.parametrize("gap", [False, True])
def test_rows_equal_the_per_combination_call(name, gap):
    frame = _frame(gap=gap)
    grid = GRIDS[name]
    keys = list(grid)
    params = [dict(zip(keys, combo)) for combo in product(*grid.values())]
    rows = STRATEGY_REGISTRY[name].grid_signal_rows(frame, params)
    expected = _reference_rows(name, frame, grid)
    assert len(rows) == len(expected)
    for got, want in zip(rows, expected):
        assert got.dtype == np.float64
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("name", sorted(set(GRIDS) - {"sma_crossover"}))
def test_grid_table_equals_the_per_combination_table(name, monkeypatch):
    frame = _frame(gap=False)
    grid = GRIDS[name]
    fast = backtest_grid(frame, name, grid, n_workers=1)

    # The same registry function without its grid form is called once per
    # combination, which is how every grid was built before.
    plain = STRATEGY_REGISTRY[name]

    def per_combination(df, **params):
        return plain(df, **params)

    monkeypatch.setitem(STRATEGY_REGISTRY, name, per_combination)
    slow = backtest_grid(frame, name, grid, n_workers=1)
    pd.testing.assert_frame_equal(fast, slow)


def test_a_replaced_registry_entry_is_still_called_per_combination(monkeypatch):
    frame = _frame(gap=False)
    calls = []
    real = STRATEGY_REGISTRY["rsi_mean_reversion"]

    def spy(df, **params):
        calls.append(params)
        return real(df, **params)

    monkeypatch.setitem(STRATEGY_REGISTRY, "rsi_mean_reversion", spy)
    grid = GRIDS["rsi_mean_reversion"]
    backtest_grid(frame, "rsi_mean_reversion", grid, n_workers=1)
    assert len(calls) == len(list(product(*grid.values())))


def test_a_bad_value_raises_as_the_registry_does():
    frame = _frame(gap=False)
    params = [{"period": 14}, {"period": -3}]
    with pytest.raises(ValidationError) as grid_err:
        STRATEGY_REGISTRY["rsi_mean_reversion"].grid_signal_rows(frame, params)
    with pytest.raises(ValidationError) as single_err:
        STRATEGY_REGISTRY["rsi_mean_reversion"](frame, period=-3)
    assert str(grid_err.value) == str(single_err.value)


def test_each_indicator_is_computed_once_per_distinct_value(monkeypatch):
    frame = _frame(gap=False)
    periods = []
    real_rsi = strategies_mod.rsi

    def counting_rsi(series, period):
        periods.append(period)
        return real_rsi(series, period)

    monkeypatch.setattr(strategies_mod, "rsi", counting_rsi)
    grid = GRIDS["rsi_mean_reversion"]
    keys = list(grid)
    params = [dict(zip(keys, combo)) for combo in product(*grid.values())]
    STRATEGY_REGISTRY["rsi_mean_reversion"].grid_signal_rows(frame, params)
    assert sorted(periods) == sorted(grid["period"])


class TestStateMachineDispatch:
    """The Donchian and VWAP loops run on the native kernel until numba has
    compiled its own copy in this process, then on numba; both give the same
    positions."""

    def _arrays(self):
        rng = np.random.default_rng(11)
        close = 100 + np.cumsum(rng.normal(0, 1, 3000))
        high = pd.Series(close).rolling(20).max().shift(1).to_numpy()
        low = pd.Series(close).rolling(10).min().shift(1).to_numpy()
        mean = pd.Series(close).rolling(20).mean().to_numpy().copy()
        mean[1500:1510] = np.nan
        return close, high, low, mean

    def test_kernels_agree(self):
        close, high, low, mean = self._arrays()
        if strategies_mod.HAS_CPP:
            core = strategies_mod._cpp_core
            np.testing.assert_array_equal(
                core.donchian_state_machine(close, high, low),
                strategies_mod._donchian_state_machine(close, high, low),
            )
            np.testing.assert_array_equal(
                core.vwap_reversion_state_machine(close, mean, 0.02),
                strategies_mod._vwap_reversion_state_machine(close, mean, 0.02),
            )

    def test_compiled_numba_is_preferred(self, monkeypatch):
        if not strategies_mod.HAS_NUMBA:
            pytest.skip("numba is not installed")
        close, high, low, mean = self._arrays()
        want_d = strategies_mod._donchian_state_machine(close, high, low)
        want_v = strategies_mod._vwap_reversion_state_machine(close, mean, 0.02)

        class NoKernel:
            def __getattr__(self, name):
                raise AssertionError(f"native {name} called after numba compiled")

        monkeypatch.setattr(strategies_mod, "_cpp_core", NoKernel())
        monkeypatch.setattr(strategies_mod, "HAS_CPP", True)
        np.testing.assert_array_equal(
            strategies_mod._donchian_positions(close, high, low), want_d
        )
        np.testing.assert_array_equal(
            strategies_mod._vwap_reversion_positions(close, mean, 0.02), want_v
        )

    def test_uncompiled_numba_defers_to_the_native_kernel(self, monkeypatch):
        if not strategies_mod.HAS_CPP:
            pytest.skip("the native extension is not built")
        close, high, low, mean = self._arrays()
        monkeypatch.setattr(strategies_mod, "_jit_compiled", lambda fn: False)
        calls = []
        core = strategies_mod._cpp_core

        class Recording:
            def donchian_state_machine(self, *a):
                calls.append("donchian")
                return core.donchian_state_machine(*a)

            def vwap_reversion_state_machine(self, *a):
                calls.append("vwap")
                return core.vwap_reversion_state_machine(*a)

        monkeypatch.setattr(strategies_mod, "_cpp_core", Recording())
        strategies_mod._donchian_positions(close, high, low)
        strategies_mod._vwap_reversion_positions(close, mean, 0.02)
        assert calls == ["donchian", "vwap"]
