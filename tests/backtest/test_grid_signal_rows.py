"""
backtest_grid builds a registry strategy's signal rows with each indicator
computed once per distinct value. The rows, and so the whole results table,
must equal calling the registry function once per combination.
"""

from functools import wraps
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
    matrix = STRATEGY_REGISTRY[name].grid_signal_rows._matrix(frame, params)
    expected = _reference_rows(name, frame, grid)
    assert matrix.dtype == np.float64 and matrix.flags.c_contiguous
    np.testing.assert_array_equal(
        matrix.view(np.uint64), np.vstack(expected).view(np.uint64)
    )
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


def test_flat_bollinger_bands_close_a_lot_without_reopening_it():
    frame = _frame(n=30, gap=False)
    frame["Close"] = 100.0
    strategy = STRATEGY_REGISTRY["bollinger_reversion"]
    params = {"period": 4, "num_std": 1.0}
    assert not strategy(frame, **params).any()
    frame.iloc[10:, frame.columns.get_loc("Close")] = 95.0
    expected = np.zeros(len(frame))
    expected[10:13] = 1.0
    np.testing.assert_array_equal(strategy(frame, **params), expected)
    rows = strategy.grid_signal_rows(frame, [params])
    np.testing.assert_array_equal(rows[0], expected)

    # The first three bars have mean 100 and sample standard deviation
    # exactly 1, so the third close touches a distinct lower band.
    frame["Close"] = [101.0, 100.0] + [99.0] * (len(frame) - 2)
    params = {"period": 3, "num_std": 1.0}
    expected[:] = 0.0
    expected[2:4] = 1.0
    np.testing.assert_array_equal(strategy(frame, **params), expected)
    np.testing.assert_array_equal(
        strategy.grid_signal_rows(frame, [params])[0], expected
    )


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


@pytest.mark.parametrize("name", ["sma_crossover", "macd_crossover"])
def test_wrapped_strategy_cannot_inherit_unrelated_signals(monkeypatch, name):
    calls = []

    @wraps(STRATEGY_REGISTRY[name])
    def flat(frame, **params):
        calls.append(params)
        return pd.Series(0.0, index=frame.index)

    monkeypatch.setitem(STRATEGY_REGISTRY, name, flat)
    grid = {key: values[:2] for key, values in GRIDS[name].items()}
    result = backtest_grid(_frame(gap=False), name, grid, n_workers=2)
    assert len(calls) == len(result) == 2 ** len(grid)
    assert (result["num_trades"] == 0).all()


@pytest.mark.parametrize("name", ["sma_crossover", "macd_crossover"])
def test_decorated_grid_rows_take_precedence_over_copied_matrix(monkeypatch, name):
    from standard_quant_tools.backtest import engine

    if not engine.HAS_CPP:
        pytest.skip("Only the native batch uses the grid row hook")
    strategy = STRATEGY_REGISTRY[name]
    calls = []

    @wraps(strategy.grid_signal_rows)
    def flat_rows(frame, params):
        calls.append(len(params))
        return [np.zeros(len(frame)) for _ in params]

    monkeypatch.setattr(strategy, "grid_signal_rows", flat_rows)
    result = backtest_grid(_frame(gap=False), name, GRIDS[name], n_workers=1)
    assert calls == [len(result)]
    assert (result["total_return"] == 0.0).all()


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


def test_macd_grid_reuses_close_emas_within_each_frame(monkeypatch):
    periods = []
    real = strategies_mod.ema

    def counting_ema(series, period):
        if period in (5, 8, 13):
            periods.append(period)
        return real(series, period)

    monkeypatch.setattr(strategies_mod, "ema", counting_ema)
    name = "macd_crossover"
    # Revisit the same pair after a different pair to exercise cache eviction.
    grid = {"signal": [2, 4], "slow": [13], "fast": [5, 8]}
    params = [dict(zip(grid, combo)) for combo in product(*grid.values())]
    for seed in (3, 4):
        frame = _frame(seed=seed, gap=False)
        matrix = STRATEGY_REGISTRY[name].grid_signal_rows._matrix(frame, params)
        np.testing.assert_array_equal(matrix, _reference_rows(name, frame, grid))
        assert sorted(periods) == [5, 8, 13]
        periods.clear()


@pytest.mark.parametrize("bad_close", [None, np.nan, np.inf])
def test_macd_grid_preserves_input_and_inverted_pair_errors(bad_close):
    frame = _frame(gap=False)
    if bad_close is not None:
        frame["Close"] = bad_close
    fn = STRATEGY_REGISTRY["macd_crossover"]
    params = {"fast": 20, "slow": 10}
    with pytest.raises(ValidationError) as single:
        fn(frame, **params)
    with pytest.raises(ValidationError) as grid:
        fn.grid_signal_rows._matrix(frame, [params])
    assert str(grid.value) == str(single.value)


class TestStateMachineDispatch:
    """Native, Numba and scalar paths must produce the same positions."""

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

    @pytest.mark.parametrize("packed, count", [(False, 3000), (True, 1023)])
    def test_warm_numba_for_small_or_scalar_inputs(self, monkeypatch, packed, count):
        monkeypatch.setattr(strategies_mod, "_PACKED_SIGNALS", packed)
        if not strategies_mod.HAS_NUMBA:
            pytest.skip("numba is not installed")
        close, high, low, mean = (a[:count] for a in self._arrays())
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

    @pytest.mark.parametrize(
        "packed, count, warm",
        [(False, 3000, False), (True, 64, False), (True, 1024, True)],
    )
    def test_calls_native_on_cold_or_large_packed_inputs(
        self, monkeypatch, packed, count, warm
    ):
        if not strategies_mod.HAS_CPP:
            pytest.skip("the native extension is not built")
        close, high, low, mean = (a[:count] for a in self._arrays())
        monkeypatch.setattr(strategies_mod, "_PACKED_SIGNALS", packed)
        monkeypatch.setattr(strategies_mod, "_jit_compiled", lambda fn: warm)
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
