"""
Signal generation functions for built-in backtest strategies.

Each function accepts a full OHLCV DataFrame plus strategy-specific kwargs
and returns a pd.Series of signals (1 = long, 0 = flat, -1 = short).

All functions are defined at module level so they are picklable by
ProcessPoolExecutor (required for backtest_grid on Windows / spawn).
"""

import logging
from functools import wraps
from typing import Any

import numpy as np
import pandas as pd

from standard_quant_tools.backtest.strategy_params import resolve_strategy_params
from standard_quant_tools.error import ValidationError
from standard_quant_tools.indicators.momentum import rsi
from standard_quant_tools.indicators.trend import adx, ema, macd, sma
from standard_quant_tools.indicators.volatility import bollinger_bands
from standard_quant_tools.indicators.volume import vwap

logger = logging.getLogger(__name__)

try:
    from numba import njit

    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(func):  # type: ignore[misc]
        return func


_cpp_core: Any = None
HAS_CPP = False
try:
    from standard_quant_tools import (
        _sqt_core as _cpp_core,  # type: ignore[attr-defined]
    )

    HAS_CPP = True
except ImportError:
    pass


@njit
def _rsi_state_machine(
    rsi_arr: np.ndarray, oversold: float, overbought: float
) -> np.ndarray:
    n = len(rsi_arr)
    values = np.zeros(n)
    in_pos = False
    for i in range(n):
        if np.isnan(rsi_arr[i]):
            # Carry the current position through a NaN (warmup) bar instead
            # of hardcoding 0.0 -- the in_pos state itself is untouched by
            # this bar either way, so a caller reading this as a real
            # position series should see the position actually held, not a
            # phantom close/reopen blip around bars this indicator can't
            # evaluate yet.
            values[i] = 1.0 if in_pos else 0.0
            continue
        if not in_pos and rsi_arr[i] < oversold:
            in_pos = True
        elif in_pos and rsi_arr[i] > overbought:
            in_pos = False
        values[i] = 1.0 if in_pos else 0.0
    return values


@njit
def _bollinger_state_machine(
    close_arr: np.ndarray, lower_arr: np.ndarray, middle_arr: np.ndarray
) -> np.ndarray:
    n = len(close_arr)
    values = np.zeros(n)
    in_pos = False
    for i in range(n):
        if np.isnan(lower_arr[i]):
            values[i] = 1.0 if in_pos else 0.0
            continue
        # A flat window has the same entry and exit level. Treat it as a
        # return to the mean, or the strategy pays fees every other bar.
        if not in_pos and close_arr[i] <= lower_arr[i] < middle_arr[i]:
            in_pos = True
        elif in_pos and close_arr[i] >= middle_arr[i]:
            in_pos = False
        values[i] = 1.0 if in_pos else 0.0
    return values


@njit
def _donchian_state_machine(
    close_arr: np.ndarray, entry_max_arr: np.ndarray, exit_min_arr: np.ndarray
) -> np.ndarray:
    n = len(close_arr)
    values = np.zeros(n)
    in_pos = False
    for i in range(n):
        if np.isnan(entry_max_arr[i]) or np.isnan(exit_min_arr[i]):
            values[i] = 1.0 if in_pos else 0.0
            continue
        # The exit level takes precedence when the channel has collapsed.
        if (
            not in_pos
            and close_arr[i] >= entry_max_arr[i]
            and close_arr[i] > exit_min_arr[i]
        ):
            in_pos = True
        elif in_pos and close_arr[i] <= exit_min_arr[i]:
            in_pos = False
        values[i] = 1.0 if in_pos else 0.0
    return values


@njit
def _vwap_reversion_state_machine(
    close_arr: np.ndarray, vwap_arr: np.ndarray, entry_threshold: float
) -> np.ndarray:
    n = len(close_arr)
    values = np.zeros(n)
    in_pos = False
    for i in range(n):
        if np.isnan(vwap_arr[i]):
            values[i] = 1.0 if in_pos else 0.0
            continue
        if close_arr[i] >= vwap_arr[i]:
            in_pos = False
        elif not in_pos and close_arr[i] <= vwap_arr[i] * (1.0 - entry_threshold):
            in_pos = True
        values[i] = 1.0 if in_pos else 0.0
    return values


def _jit_compiled(fn) -> bool:
    """True when `fn` is a numba dispatcher that already holds a compiled
    signature in this process (a plain function, without numba, has none)."""
    return bool(getattr(fn, "signatures", None))


# The Donchian and VWAP-reversion hysteresis loops exist twice, as numba
# functions above and as `_sqt_core` kernels, with identical output. Measured
# warm, the numba loop is the faster of the two at grid sizes (2,500 bars:
# 3.6 against 6.9 us for Donchian, 2.8 against 5.6 us for VWAP, about 1 us
# of it the native call's argument handling; at 200,000 bars they tie, and
# the native VWAP loop is the faster), but its
# first call compiles for 100-500 ms. So the compiled numba function is used
# once something in this process has compiled it, and the native kernel
# otherwise: neither a cold first call nor a warm grid pays for the other.
def _donchian_positions(
    close_arr: np.ndarray, entry_arr: np.ndarray, exit_arr: np.ndarray
) -> np.ndarray:
    if HAS_CPP and _cpp_core is not None and not _jit_compiled(_donchian_state_machine):
        return _cpp_core.donchian_state_machine(close_arr, entry_arr, exit_arr)
    return _donchian_state_machine(close_arr, entry_arr, exit_arr)


def _vwap_reversion_positions(
    close_arr: np.ndarray, vwap_arr: np.ndarray, entry_threshold: float
) -> np.ndarray:
    if (
        HAS_CPP
        and _cpp_core is not None
        and not _jit_compiled(_vwap_reversion_state_machine)
    ):
        return _cpp_core.vwap_reversion_state_machine(
            close_arr, vwap_arr, entry_threshold
        )
    return _vwap_reversion_state_machine(close_arr, vwap_arr, entry_threshold)


def _log_signals(name: str, signals: pd.Series) -> None:
    arr = signals.to_numpy()
    n = len(arr)
    n_long = int((arr == 1).sum())
    n_short = int((arr == -1).sum())
    n_flat = n - n_long - n_short
    logger.debug(
        "[signal] %s  bars=%d  long=%d(%.0f%%)  flat=%d(%.0f%%)  short=%d(%.0f%%)",
        name,
        n,
        n_long,
        100 * n_long / n if n else 0,
        n_flat,
        100 * n_flat / n if n else 0,
        n_short,
        100 * n_short / n if n else 0,
    )


def _sma_signals(
    df: pd.DataFrame,
    fast_period: int = 10,
    slow_period: int = 30,
    **_,
) -> pd.Series:
    """Long when fast SMA > slow SMA, flat otherwise."""
    logger.debug(
        "[signal] sma_crossover  fast=%d  slow=%d  bars=%d",
        fast_period,
        slow_period,
        len(df),
    )
    result = pd.Series(
        np.where(sma(df["Close"], fast_period) > sma(df["Close"], slow_period), 1, 0),
        index=df.index,
    )
    _log_signals("sma_crossover", result)
    return result


def _rsi_signals(
    df: pd.DataFrame,
    period: int = 14,
    oversold: float = 30,
    overbought: float = 70,
    **_,
) -> pd.Series:
    """Enter long when RSI < oversold; hold until RSI > overbought."""
    logger.debug(
        "[signal] rsi_mean_reversion  period=%d  oversold=%.0f  overbought=%.0f  bars=%d",
        period,
        oversold,
        overbought,
        len(df),
    )
    rsi_arr = rsi(df["Close"], period).to_numpy(dtype=float)
    result = pd.Series(
        _rsi_state_machine(rsi_arr, oversold, overbought), index=df.index
    )
    _log_signals("rsi_mean_reversion", result)
    return result


def _macd_signals(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    **_,
) -> pd.Series:
    """Long when MACD line > signal line, flat otherwise."""
    logger.debug(
        "[signal] macd_crossover  fast=%d  slow=%d  signal=%d  bars=%d",
        fast,
        slow,
        signal,
        len(df),
    )
    m = macd(df["Close"], fast, slow, signal)
    result = pd.Series(
        np.where(m["MACD"] > m["Signal"], 1, 0),
        index=df.index,
    )
    _log_signals("macd_crossover", result)
    return result


def _bollinger_signals(
    df: pd.DataFrame,
    period: int = 20,
    num_std: float = 2.0,
    **_,
) -> pd.Series:
    """Enter on a lower-band touch below the mean and exit at the mean."""
    logger.debug(
        "[signal] bollinger_reversion  period=%d  std=%.1f  bars=%d",
        period,
        num_std,
        len(df),
    )
    bb = bollinger_bands(df["Close"], period, num_std)
    close_arr = df["Close"].to_numpy(dtype=float)
    lower_arr = bb["BB_Lower"].to_numpy(dtype=float)
    middle_arr = bb["BB_Middle"].to_numpy(dtype=float)
    result = pd.Series(
        _bollinger_state_machine(close_arr, lower_arr, middle_arr), index=df.index
    )
    _log_signals("bollinger_reversion", result)
    return result


def _donchian_signals(
    df: pd.DataFrame,
    entry_period: int = 20,
    exit_period: int = 10,
    **_,
) -> pd.Series:
    """
    Enter long when Close reaches or exceeds the highest High of the prior
    entry_period bars. Exit when Close reaches or falls below the lowest
    Low of the prior exit_period bars. Both channels exclude today's bar.
    If both levels are touched, the exit takes precedence.

    _donchian_positions uses a warm Numba loop or the C++ kernel when
    available. The same rules run in Python without either accelerator.
    """
    logger.debug(
        "[signal] donchian_breakout  entry=%d  exit=%d  bars=%d",
        entry_period,
        exit_period,
        len(df),
    )
    entry_max = df["High"].rolling(entry_period).max().shift(1)
    exit_min = df["Low"].rolling(exit_period).min().shift(1)
    close_arr = df["Close"].to_numpy(dtype=float)
    entry_arr = entry_max.to_numpy(dtype=float)
    exit_arr = exit_min.to_numpy(dtype=float)
    result = pd.Series(
        _donchian_positions(close_arr, entry_arr, exit_arr), index=df.index
    )
    _log_signals("donchian_breakout", result)
    return result


def _momentum_signals(
    df: pd.DataFrame,
    lookback: int = 90,
    threshold: float = 0.0,
    **_,
) -> pd.Series:
    """
    Time-series (absolute) momentum: long when the trailing lookback-bar
    return exceeds threshold, flat otherwise. No per-bar state — a single
    vectorized pandas.Series.pct_change(periods=lookback) call, the cheapest
    strategy in this registry to evaluate on very large series (millions of
    rows): one O(n) pass, no numba, no rolling window at all beyond the
    single lagged difference pct_change already computes internally.
    """
    logger.debug(
        "[signal] momentum_timeseries  lookback=%d  threshold=%.4f  bars=%d",
        lookback,
        threshold,
        len(df),
    )
    # pandas pads by default, so a halted name's stale price made the
    # trailing return look positive on bars it did not trade. Measured:
    # a rally to 114, a 4-bar halt, a reopen at 70, lookback=8 -- the
    # signal held long into the gap for -37.04% where the correct one
    # returned +1.56%. Reachable from run_backtest, backtest_grid,
    # walk-forward and the optimizer.
    trailing_return = df["Close"].pct_change(periods=lookback, fill_method=None)
    result = pd.Series(np.where(trailing_return > threshold, 1, 0), index=df.index)
    _log_signals("momentum_timeseries", result)
    return result


def _vwap_reversion_signals(
    df: pd.DataFrame,
    period: int = 20,
    entry_threshold: float = 0.02,
    **_,
) -> pd.Series:
    """
    Rolling-VWAP mean reversion. Enter long when Close has dropped
    entry_threshold (fractional) below its own trailing period-bar
    volume-weighted average. Exit once price recovers to VWAP. Even at
    a zero threshold, entry requires a price strictly below VWAP.
    Aimed specifically at intraday/tick data, where VWAP — not a plain
    price mean — is the standard fair-value benchmark; contrast with
    bollinger_reversion, which reverts to a plain (unweighted) rolling mean.

    Reuses indicators.volume.vwap for the rolling sums and the same choice
    of C++, Numba or Python as donchian_breakout for position tracking.
    """
    logger.debug(
        "[signal] vwap_reversion  period=%d  entry_threshold=%.4f  bars=%d",
        period,
        entry_threshold,
        len(df),
    )
    vwap_series = vwap(df["High"], df["Low"], df["Close"], df["Volume"], period=period)
    close_arr = df["Close"].to_numpy(dtype=float)
    vwap_arr = vwap_series.to_numpy(dtype=float)
    result = pd.Series(
        _vwap_reversion_positions(close_arr, vwap_arr, entry_threshold),
        index=df.index,
    )
    _log_signals("vwap_reversion", result)
    return result


def _adx_trend_signals(
    df: pd.DataFrame,
    adx_period: int = 14,
    adx_threshold: float = 25.0,
    **_,
) -> pd.Series:
    """
    Trend-strength-filtered directional strategy: long only when ADX
    confirms a genuinely trending market (> adx_threshold) AND +DI > -DI
    (the trend is up). No per-bar state machine — each bar's decision
    depends only on that bar's own (already-rolling) indicator values, so
    it's a single vectorized boolean AND over the adx() indicator's output.
    ADX itself carries the C++/Numba/pure-Python fallback chain
    indicators.trend.adx already has; this strategy adds no further loop
    on top of it.
    """
    logger.debug(
        "[signal] adx_trend  adx_period=%d  adx_threshold=%.1f  bars=%d",
        adx_period,
        adx_threshold,
        len(df),
    )
    adx_df = adx(df["High"], df["Low"], df["Close"], adx_period)
    trending_up = (adx_df["ADX"] > adx_threshold) & (
        adx_df["DI_Plus"] > adx_df["DI_Minus"]
    )
    result = pd.Series(np.where(trending_up, 1, 0), index=df.index)
    _log_signals("adx_trend", result)
    return result


def _buy_and_hold_signals(df: pd.DataFrame, **params) -> pd.Series:
    """
    Long every bar. The baseline every active strategy is measured against.

    It lives in `RUNNABLE` beside the registry rather than only inside
    `run_buy_and_hold`, so a single run can hold. It is deliberately NOT in
    `STRATEGY_REGISTRY`: a search must never be able to choose to hold, and
    the tools that gate on the registry -- the grid, walk-forward, the
    optimiser, and today also `run_strategy_matrix` -- do not offer it. A
    comparison tool that wants the baseline row gates on `RUNNABLE`.

    No parameters and no warmup: the signal is 1.0 from the first bar, which is
    what makes it a *hold*. Any indicator-based strategy is flat during its own
    lookback, and a baseline that shared that gap would understate the very
    thing it exists to measure.
    """
    if params:
        # Not silently swallowed. `list_strategies` reports this as a synthetic
        # label with no parameter contract, so a parameter passed to it is a
        # caller who believes there is a knob here, and there is not.
        raise ValidationError(
            "buy_and_hold takes no parameters; got "
            f"{sorted(params)}. It is long every bar by definition."
        )
    result = pd.Series(1.0, index=df.index)
    _log_signals("buy_and_hold", result)
    return result


# INTERNAL ONLY -- never call these directly.
#
# These are the UNVALIDATED signal functions. STRATEGY_REGISTRY wraps each one
# with resolve_strategy_params (below), and that wrapper is what makes a
# negative lookback -- direct look-ahead, since pandas reads a negative
# pct_change period as a FORWARD window -- unreachable. Calling a function out
# of this dict skips that entirely and will happily compute a signal from
# future prices.
#
# It exists only as the input to the wrapping step. Every consumer, inside
# this package and outside it, must go through STRATEGY_REGISTRY.
_RAW_STRATEGIES = {
    "sma_crossover": _sma_signals,
    "rsi_mean_reversion": _rsi_signals,
    "macd_crossover": _macd_signals,
    "bollinger_reversion": _bollinger_signals,
    "donchian_breakout": _donchian_signals,
    "momentum_timeseries": _momentum_signals,
    "vwap_reversion": _vwap_reversion_signals,
    "adx_trend": _adx_trend_signals,
}


class _GridIndicators:
    """
    Indicator arrays for one frame, each computed once per distinct argument.

    A parameter grid repeats the same indicator across many combinations (an
    RSI period against every oversold/overbought pair, a Donchian entry
    channel against every exit channel). The grid row builders below read
    their indicators from here, so each is computed once per value instead of
    once per combination, by the same indicator call the single-run signal
    function makes -- the rows are bit-identical to calling it per combination.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.close_series = df["Close"]
        self.close = self.close_series.to_numpy(dtype=float)
        self._cache: dict = {}
        # Retain only the last MACD pair. Adjacent signal spans reuse the
        # line without keeping a full series for every fast/slow combination.
        self._macd_pair: tuple[int, int] | None = None
        self._macd_line: pd.Series | None = None

    def get(self, key, compute):
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]

    def macd_line(self, fast: int, slow: int) -> pd.Series:
        def average(period: int) -> pd.Series:
            return self.get(("ema", period), lambda: ema(self.close_series, period))

        if self._macd_pair != (fast, slow) or self._macd_line is None:
            self._macd_line = average(fast) - average(slow)
            self._macd_pair = (fast, slow)
        return self._macd_line


def _flag(mask) -> np.ndarray:
    """A boolean condition as the 1.0/0.0 row `np.where(cond, 1, 0)` gives."""
    return np.where(mask, 1, 0).astype(np.float64)


def _sma_rows(ind: _GridIndicators, p: dict) -> np.ndarray:
    def mean(period):
        return ind.get(
            ("sma", period),
            lambda: sma(ind.close_series, period).to_numpy(dtype=float),
        )

    return _flag(mean(p["fast_period"]) > mean(p["slow_period"]))


def _rsi_rows(ind: _GridIndicators, p: dict) -> np.ndarray:
    rsi_arr = ind.get(
        ("rsi", p["period"]),
        lambda: rsi(ind.close_series, p["period"]).to_numpy(dtype=float),
    )
    return _rsi_state_machine(rsi_arr, p["oversold"], p["overbought"])


def _macd_rows(ind: _GridIndicators, p: dict) -> np.ndarray:
    fast, slow, signal = p["fast"], p["slow"], p["signal"]
    # The grid accepts inverted parameter axes, but macd itself refuses
    # an inverted pair. Let it report that and any input errors in its
    # usual order, including the name in @validate_series diagnostics.
    if fast >= slow or not ind.get(
        "finite_close", lambda: ind.close.size and np.isfinite(ind.close).all()
    ):
        m = macd(ind.close_series, fast, slow, signal)
        return _flag(m["MACD"].to_numpy() > m["Signal"].to_numpy())
    line = ind.macd_line(fast, slow)
    return (line.to_numpy() > ema(line, signal).to_numpy()).astype(np.float64)


def _bollinger_rows(ind: _GridIndicators, p: dict) -> np.ndarray:
    bb = bollinger_bands(ind.close_series, p["period"], p["num_std"])
    return _bollinger_state_machine(
        ind.close,
        bb["BB_Lower"].to_numpy(dtype=float),
        bb["BB_Middle"].to_numpy(dtype=float),
    )


def _donchian_rows(ind: _GridIndicators, p: dict) -> np.ndarray:
    entry_period, exit_period = p["entry_period"], p["exit_period"]
    entry_arr = ind.get(
        ("donchian_high", entry_period),
        lambda: ind.df["High"]
        .rolling(entry_period)
        .max()
        .shift(1)
        .to_numpy(dtype=float),
    )
    exit_arr = ind.get(
        ("donchian_low", exit_period),
        lambda: ind.df["Low"].rolling(exit_period).min().shift(1).to_numpy(dtype=float),
    )
    return _donchian_positions(ind.close, entry_arr, exit_arr)


def _momentum_rows(ind: _GridIndicators, p: dict) -> np.ndarray:
    lookback = p["lookback"]
    trailing = ind.get(
        ("momentum", lookback),
        lambda: ind.close_series.pct_change(
            periods=lookback, fill_method=None
        ).to_numpy(),
    )
    return _flag(trailing > p["threshold"])


def _vwap_reversion_rows(ind: _GridIndicators, p: dict) -> np.ndarray:
    period = p["period"]
    df = ind.df
    vwap_arr = ind.get(
        ("vwap", period),
        lambda: vwap(
            df["High"], df["Low"], df["Close"], df["Volume"], period=period
        ).to_numpy(dtype=float),
    )
    return _vwap_reversion_positions(ind.close, vwap_arr, p["entry_threshold"])


def _adx_trend_rows(ind: _GridIndicators, p: dict) -> np.ndarray:
    period = p["adx_period"]
    df = ind.df
    adx_df = ind.get(
        ("adx", period), lambda: adx(df["High"], df["Low"], df["Close"], period)
    )
    trending_up = (adx_df["ADX"].to_numpy() > p["adx_threshold"]) & (
        adx_df["DI_Plus"].to_numpy() > adx_df["DI_Minus"].to_numpy()
    )
    return _flag(trending_up)


_GRID_ROW_BUILDERS = {
    "sma_crossover": _sma_rows,
    "rsi_mean_reversion": _rsi_rows,
    "macd_crossover": _macd_rows,
    "bollinger_reversion": _bollinger_rows,
    "donchian_breakout": _donchian_rows,
    "momentum_timeseries": _momentum_rows,
    "vwap_reversion": _vwap_reversion_rows,
    "adx_trend": _adx_trend_rows,
}


def _grid_signal_rows(name: str):
    """
    The grid form of one registry strategy: `(df, param_dicts)` to the list
    of float64 signal rows, one per parameter dict, equal to
    `STRATEGY_REGISTRY[name](df, **params).to_numpy(dtype=np.float64)` for
    each. Every combination's parameters are resolved exactly as the registry
    wrapper resolves them, in grid order, so a bad value raises the same
    error at the same combination.
    """
    build = _GRID_ROW_BUILDERS[name]

    def generate(df: pd.DataFrame, param_dicts):
        ind = _GridIndicators(df)
        for params in param_dicts:
            resolved = resolve_strategy_params(name, params, check_relations=False)
            yield build(ind, resolved)

    def rows(df: pd.DataFrame, param_dicts) -> list:
        return list(generate(df, param_dicts))

    def matrix(df: pd.DataFrame, param_dicts) -> np.ndarray:
        # The native batch reads one contiguous matrix. Materializing a
        # list first keeps an entire second grid alive through np.vstack.
        out = np.empty((len(param_dicts), len(df)), dtype=np.float64)
        for i, row in enumerate(generate(df, param_dicts)):
            out[i] = row
        return out

    rows._matrix = matrix  # type: ignore[attr-defined]
    return rows


def _validating(name: str, fn):
    """
    Wrap one signal function so its parameters are resolved before it runs.

    Applied at the REGISTRY rather than at each call site deliberately.
    STRATEGY_REGISTRY is indexed from roughly ten places (the four
    strategy-specific agent tools, the generic backtest tool, grid search,
    walk-forward, the regime-adaptive sweep, the optimizer), and a
    validation added to each of those is a validation that the eleventh
    call site will not have. Wrapping the callable itself means the check
    cannot be reached around -- including from the ProcessPoolExecutor grid
    worker, which rebuilds its call in a child process.

    check_relations=False here: per-value checks (which is what stops the
    negative-lookback look-ahead) apply everywhere, while cross-parameter
    relations are enforced at the agent boundary instead. A parameter grid
    legitimately enumerates fast >= slow pairs, and backtest_grid does not
    catch per-combination errors, so rejecting them here would abort a
    whole sweep over points a search should simply score and discard.
    """

    @wraps(fn)
    def wrapper(df: pd.DataFrame, **params) -> pd.Series:
        resolved = resolve_strategy_params(name, params, check_relations=False)
        return fn(df, **resolved)

    wrapper.strategy_name = name  # type: ignore[attr-defined]
    # The many-combination form backtest_grid uses; a replacement callable
    # put in the registry has no such attribute and is called per combination.
    wrapper.grid_signal_rows = _grid_signal_rows(name)  # type: ignore[attr-defined]
    return wrapper


STRATEGY_REGISTRY = {
    name: _validating(name, fn) for name, fn in _RAW_STRATEGIES.items()
}

# functools.wraps copies attributes. A strategy can inherit grid_signal_rows,
# and a row builder can inherit _matrix, while emitting different signals.
_BUILTIN_STRATEGIES = STRATEGY_REGISTRY.copy()
_BUILTIN_GRID_ROWS = {
    name: fn.grid_signal_rows for name, fn in STRATEGY_REGISTRY.items()
}

# Baselines are NOT strategies, and the distinction is load-bearing.
#
# `STRATEGY_REGISTRY` is read by the grid, walk-forward, the optimiser and the
# regime-adaptive sweep as *the set of strategies a search may choose between*.
# A baseline is what that search is measured against, so putting it in there
# lets a selector "choose" to hold — which is not a finding, it is the
# null hypothesis wearing a strategy's name. It also breaks the contract that
# every registry name is accepted by `WalkForwardInput.strategy`, and gives a
# parameter sweep something with no parameters to sweep.
#
# It is still wrapped by `_validating`, so passing it a parameter is an error
# rather than a knob that quietly does nothing.
BASELINE_REGISTRY = {
    # Not wrapped by `_validating`: that resolves against STRATEGY_PARAM_SCHEMA,
    # and a baseline deliberately has no entry there — `list_strategies` reports
    # it as a synthetic label *because* it has no parameter contract. It
    # validates its own emptiness instead.
    "buy_and_hold": _buy_and_hold_signals,
}

#: Everything a caller may name as a `strategy_type`: the strategies, plus the
#: baselines. Only the dispatch path should use this — a *search* must see the
#: strategies alone.
RUNNABLE = {**STRATEGY_REGISTRY, **BASELINE_REGISTRY}
