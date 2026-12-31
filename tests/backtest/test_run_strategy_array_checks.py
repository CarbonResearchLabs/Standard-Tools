"""
run_strategy and backtest_grid answer their price checks, the total-loss
guard, turnover and the dispersion test from NumPy arrays when the columns
are plain numeric. Each must give what the Series arithmetic gives: the same
numbers, the same index labels and the same refusals.
"""

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.backtest import engine
from standard_quant_tools.backtest.engine import (
    _turnover_and_cost,
    backtest_grid,
    run_strategy,
)
from standard_quant_tools.backtest.ranking import _as_float_array, rank_order
from standard_quant_tools.backtest.screens import split_screen_warnings
from standard_quant_tools.error import ValidationError
from standard_quant_tools.numeric_contract import require_positive_price_series

FILLS = ["close", "next_open", "hl2_exploratory"]


def _bars(n=120, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = close * (1 + rng.normal(0, 0.004, n))
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(close, open_) * 1.003,
            "Low": np.minimum(close, open_) * 0.997,
            "Close": close,
            "Volume": np.full(n, 1e6),
        },
        index=pd.bdate_range("2021-01-04", periods=n, name="date"),
    )


def _reference_turnover(signals, cost):
    executed = signals.shift(1).fillna(0.0)
    pos_diff = executed.diff().fillna(executed.iloc[0])
    turnover = float(pos_diff.abs().sum())
    return {
        "turnover": round(turnover, 6),
        "realized_cost_pct": round(turnover * float(cost), 6),
    }


@pytest.mark.parametrize(
    "values",
    [
        [1.0],
        [0.0, 1.0],
        [-0.0, 1.0, -1.0, 0.5, -0.0, 0.25],
        list(np.random.default_rng(4).uniform(-1, 1, 333)),
        [1, 0, 1, 1, 0],
    ],
)
def test_turnover_matches_the_lagged_series_arithmetic(values):
    signals = pd.Series(values)
    arr = signals.to_numpy(dtype=np.float64)
    assert _turnover_and_cost(signals, 0.0015, arr) == _reference_turnover(
        signals, 0.0015
    )
    assert _turnover_and_cost(signals, 0.0015) == _reference_turnover(signals, 0.0015)


def test_a_bool_signal_keeps_the_series_turnover():
    signals = pd.Series([True, False, True, True])
    arr = signals.to_numpy(dtype=np.float64)
    assert _turnover_and_cost(signals, 0.001, arr) == _reference_turnover(
        signals, 0.001
    )


@pytest.mark.parametrize("fill", FILLS)
def test_a_signal_index_keeps_its_own_name_on_the_python_path(fill, monkeypatch):
    monkeypatch.setattr(engine, "HAS_CPP", False)
    bars = _bars()
    rng = np.random.default_rng(2)
    signals = pd.Series(
        rng.choice([0.0, 1.0], len(bars)), index=bars.index.rename("when")
    )
    result = run_strategy(bars, signals, fill_price=fill, include_trade_log=True)
    # The rows are named as the label lookup names them: after the signal's
    # index on pandas 3, after the looked-up index on pandas 2.
    assert result["equity_curve"].index.name == signals.loc[bars.index].index.name


@pytest.mark.parametrize("fill", FILLS)
@pytest.mark.parametrize("native", [False, True])
def test_bars_are_priced_once_when_reporting_trades(fill, native, monkeypatch):
    if native and not engine.HAS_CPP:
        pytest.skip("native extension not built")
    if not native:
        monkeypatch.setattr(engine, "HAS_CPP", False)
    bars = _bars()
    signal = pd.Series(
        np.resize([0.0, 0.5, 1.0, -1.0, -0.5, 0.5, 0.0], len(bars)), index=bars.index
    )
    calls = []
    raw = engine._strategy_bar_returns

    def count(*args, **kwargs):
        calls.append(1)
        return raw(*args, **kwargs)

    monkeypatch.setattr(engine, "_strategy_bar_returns", count)
    kwargs = dict(fill_price=fill, cash_rate=0.02, borrow_fee_bps=17)
    logged = run_strategy(bars, signal, include_trade_log=True, **kwargs)
    assert len(calls) == (0 if native else 1)
    compact = run_strategy(bars, signal, **kwargs)
    assert len(calls) == (0 if native else 2)
    assert "trade_log" not in compact
    assert logged.pop("trade_log").shape[0] == compact["num_trades"]
    pd.testing.assert_series_equal(
        logged.pop("equity_curve"), compact.pop("equity_curve"), check_exact=True
    )
    assert compact == logged


@pytest.mark.parametrize(
    "fill, column, bad",
    [
        ("next_open", "Open", -1.0),
        ("hl2_exploratory", "Low", 0.0),
        ("hl2_exploratory", "High", -1.0),
        ("next_open", "Open", np.nan),
    ],
)
@pytest.mark.parametrize("strategy", ["sma_crossover", "momentum_timeseries"])
def test_a_grid_checks_each_fill_component(fill, column, bad, strategy):
    bars = _bars()
    bars.iloc[10, bars.columns.get_loc(column)] = bad
    axes = (
        {"fast_period": [5], "slow_period": [10]}
        if strategy == "sma_crossover"
        else {"lookback": [5]}
    )
    with pytest.raises(ValidationError, match=column):
        backtest_grid(bars, strategy, axes, fill_price=fill, n_workers=1)


def test_an_unknown_grid_fill_does_not_silently_become_close():
    with pytest.raises(ValidationError, match="fill_price must be"):
        backtest_grid(_bars(), "sma_crossover", {"fast_period": [5]}, fill_price="typo")


@pytest.mark.parametrize(
    "dtype, high, low, close",
    [
        (np.uint8, 200, 198, 199),
        (np.int16, 21_000, 19_000, 20_000),
        (np.float64, 1.1e308, 9e307, 1e308),
    ],
)
def test_hl2_fill_cannot_overflow_before_averaging(dtype, high, low, close):
    bars = pd.DataFrame(
        {"High": high, "Low": low, "Close": close},
        dtype=dtype,
        index=pd.bdate_range("2024-01-02", periods=20),
    )
    # Enter and hold through the last close. An incorrect entry price shows
    # up in both the trade log and the return on this flat market.
    signal = pd.Series(1.0, index=bars.index)
    kwargs = {"fill_price": "hl2_exploratory", "commission_pct": 0, "slippage_pct": 0}
    result = run_strategy(bars, signal, include_trade_log=True, **kwargs)
    assert result["trade_log"].iloc[0]["entry_price"] == close
    assert result["total_return"] == 0.0
    grid = backtest_grid(bars, lambda df: signal, {}, n_workers=1, **kwargs)
    assert grid.iloc[0]["total_return"] == 0.0


def test_hl2_preserves_float64_midpoints_when_the_sum_is_finite():
    bars = _bars()
    high, low = bars["High"].copy(), bars["Low"].copy()
    high.iloc[0] = low.iloc[0] = np.nextafter(0.0, 1.0)
    np.testing.assert_array_equal(engine._hl2_prices(high, low), (high + low) / 2.0)


@pytest.mark.parametrize("period", [2.7, True, "5", 100_001])
def test_a_fused_grid_checks_periods_as_the_registry_does(period):
    with pytest.raises(ValidationError, match="fast_period"):
        backtest_grid(
            _bars(),
            "sma_crossover",
            {"fast_period": [period], "slow_period": [20]},
            n_workers=1,
        )


def test_grid_validates_values_that_compare_equal_to_a_valid_period():
    with pytest.raises(ValidationError, match="fast_period"):
        backtest_grid(
            _bars(),
            "sma_crossover",
            {"fast_period": [1, True], "slow_period": [20]},
            n_workers=1,
        )


def test_numpy_thresholds_work_like_python_numbers():
    grid = {
        "period": [np.int32(10)],
        "oversold": [np.float32(25)],
        "overbought": [np.int64(70)],
    }
    actual = backtest_grid(_bars(), "rsi_mean_reversion", grid, n_workers=1)
    expected = backtest_grid(
        _bars(),
        "rsi_mean_reversion",
        {"period": [10], "oversold": [25.0], "overbought": [70]},
        n_workers=1,
    )
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_valid_numpy_period_axes_keep_their_values():
    got = backtest_grid(
        _bars(),
        "sma_crossover",
        {"fast_period": np.arange(3, 6), "slow_period": [np.float32(12)]},
        n_workers=1,
    )
    assert sorted(got["fast_period"]) == [3, 4, 5]
    assert (got["slow_period"] == 12).all()


@pytest.mark.parametrize("fill", FILLS)
@pytest.mark.parametrize("native", [False, True])
def test_bad_prices_are_refused_with_the_validator_message(fill, native, monkeypatch):
    if native and not engine.HAS_CPP:
        pytest.skip("native extension not built")
    if not native:
        monkeypatch.setattr(engine, "HAS_CPP", False)
    column = {"close": "Close", "next_open": "Open", "hl2_exploratory": "Low"}[fill]
    for bad in (-5.0, 0.0, np.nan, np.inf):
        bars = _bars()
        bars.iloc[30, bars.columns.get_loc(column)] = bad
        signals = pd.Series(1.0, index=bars.index)
        with pytest.raises(ValidationError) as expected:
            require_positive_price_series(
                bars[column], column, "run_strategy", allow_nan=False
            )
        with pytest.raises(ValidationError) as got:
            run_strategy(bars, signals, fill_price=fill)
        assert str(got.value) == str(expected.value)


def test_a_text_close_is_still_refused():
    bars = _bars(30)
    bars["Close"] = bars["Close"].map(lambda v: f"{v:.3f}")
    with pytest.raises(TypeError):
        run_strategy(bars, pd.Series(1.0, index=bars.index))


@pytest.mark.parametrize("native", [False, True])
def test_integer_closes_and_a_total_loss(native, monkeypatch):
    if native and not engine.HAS_CPP:
        pytest.skip("native extension not built")
    if not native:
        monkeypatch.setattr(engine, "HAS_CPP", False)
    bars = _bars(40)
    bars["Close"] = np.round(bars["Close"]).astype(np.int64)
    signals = pd.Series(1.0, index=bars.index)
    assert np.isfinite(run_strategy(bars, signals)["total_return"])
    # A 3x short through a +40% bar loses 120% of the account on that bar.
    bars = _bars(40)
    bars.iloc[25, bars.columns.get_loc("Close")] = bars["Close"].iloc[24] * 1.4
    with pytest.raises(ValidationError, match="the position loses -120.0%"):
        run_strategy(bars, pd.Series(-3.0, index=bars.index))


def test_native_grid_columns_are_rounded_and_typed():
    if not engine.HAS_CPP:
        pytest.skip("native extension not built")
    bars = _bars(200)
    grid = backtest_grid(
        bars, "rsi_mean_reversion", {"period": [7, 14], "oversold": [25, 30]}
    )
    assert grid["num_trades"].dtype == np.int64
    for column, digits in engine._BATCH_METRIC_DIGITS.items():
        values = grid[column].to_numpy()
        assert values.dtype == np.float64
        np.testing.assert_array_equal(values, values.round(digits))
    assert list(grid.columns[: len(engine._BATCH_METRIC_COLUMNS)]) == list(
        engine._BATCH_METRIC_COLUMNS
    )


def _listed(values):
    return pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(
        dtype=np.float64
    )


@pytest.mark.parametrize(
    "values",
    [
        np.array([1.0, np.nan, -0.0, 0.0, np.inf, -np.inf, 2.0]),
        np.array([3, 1, 2], dtype=np.int64),
        np.array([1.5, -np.inf], dtype=np.float32),
        pd.Series([0.25, -0.0, np.nan]),
        pd.Series([2**60, 1], dtype=np.uint64),
        np.array([], dtype=float),
    ],
)
def test_numeric_rank_keys_equal_the_listed_conversion(values):
    assert _as_float_array(values).tobytes() == _listed(values).tobytes()
    order, n = rank_order(values, None)
    assert n == int((~np.isfinite(_listed(values))).sum())
    assert sorted(order.tolist()) == list(range(len(values)))


def test_split_screen_reads_float_and_object_closes_alike():
    bars = _bars(80)
    bars.iloc[40:, bars.columns.get_loc("Close")] /= 10
    close = bars["Close"]
    for adjusted in (None, True, False):
        assert split_screen_warnings(close, adjusted) == split_screen_warnings(
            close.astype(object), adjusted
        )
        assert split_screen_warnings(close, adjusted)
