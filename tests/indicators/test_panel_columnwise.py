"""
A multi-ticker panel computes the wrapper indicators a whole frame at a
time, and must give the bits looping the wrappers one ticker at a time
gives.

A one-ticker panel still goes through the wrappers, so each column of a
multi-ticker panel is compared, byte for byte, with the panel of that ticker
alone on the same bars. The universe holds missing bars, flat windows,
repeated prices and zero and negative-zero volume, and the comparison runs
with the extension serving the wrappers and with no extension anywhere,
where the five native indicators are computed column-wise as well.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from standard_quant_tools.error import ValidationError
from standard_quant_tools.indicators import momentum
from standard_quant_tools.indicators import panel as panel_module
from standard_quant_tools.indicators import trend, volatility
from standard_quant_tools.indicators.panel import (
    _PANEL_SHAPES,
    technical_indicators_panel,
)

ALL = sorted(_PANEL_SHAPES)


def _frame(seed: int, n: int, *, gaps: bool, flat: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 40.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n)))
    if flat:
        close = np.round(close)
        close[n // 4 : n // 2] = close[n // 4]
    high = close * (1.0 + np.abs(rng.normal(0.0, 0.01, n)))
    low = close * (1.0 - np.abs(rng.normal(0.0, 0.01, n)))
    volume = rng.integers(0, 2000, n).astype(float)
    volume[rng.random(n) < 0.2] = 0.0
    volume[rng.random(n) < 0.1] = -0.0
    if flat:
        high[n // 4 : n // 2] = close[n // 4 : n // 2]
        low[n // 4 : n // 2] = close[n // 4 : n // 2]
    frame = pd.DataFrame(
        {"High": high, "Low": low, "Close": close, "Volume": volume},
        index=pd.date_range("2024-01-01", periods=n, freq="B"),
    )
    if gaps:
        for column in frame.columns:
            frame.loc[rng.random(n) < 0.08, column] = np.nan
    return frame


def _universe(n: int, *, gaps: bool = False, flat: bool = False):
    return {
        f"T{i}": _frame(i, n, gaps=gaps, flat=flat and i % 2 == 0) for i in range(5)
    }


@pytest.fixture(params=["extension", "no_extension"])
def backend(request, monkeypatch):
    """With the extension serving the wrappers, or with none anywhere."""
    if request.param == "extension":
        if not panel_module.HAS_CPP:
            pytest.skip("C++ extension not built")
    else:
        for module in (panel_module, momentum, trend, volatility):
            monkeypatch.setattr(module, "HAS_CPP", False)
            monkeypatch.setattr(module, "_cpp_core", None)
    return request.param


def _assert_bitwise_as_one_ticker_panels(universe, names, **options):
    together = technical_indicators_panel(universe, names, **options)
    for ticker, frame in universe.items():
        alone = technical_indicators_panel({ticker: frame}, names, **options)
        for name in names:
            want = alone[name]
            got = together[name][want.columns]
            pd.testing.assert_frame_equal(got, want, check_exact=True)
            assert got.to_numpy().tobytes() == want.to_numpy().tobytes(), name


@pytest.mark.parametrize(
    "shape", ["dense", "gaps", "flat", "flat_gaps", "one_bar", "two_bars"]
)
def test_every_indicator_matches_one_ticker_panels(backend, shape):
    n = {"one_bar": 1, "two_bars": 2}.get(shape, 160)
    universe = _universe(n, gaps="gaps" in shape, flat="flat" in shape)
    _assert_bitwise_as_one_ticker_panels(universe, ALL)


@pytest.mark.parametrize(
    "options",
    [
        dict(
            sma_period=1,
            ema_period=1,
            williams_period=1,
            mfi_period=1,
            atr_simple_period=1,
            macd_fast=1,
            macd_slow=2,
            macd_signal=1,
            vwap_period=1,
            rsi_period=1,
            atr_period=1,
            adx_period=1,
            bollinger_period=2,
            stoch_k_period=1,
            stoch_d_period=1,
        ),
        dict(vwap_period=7, mfi_period=3, sar_af_start=0.05, sar_af_max=0.5),
        dict(sma_period=500, williams_period=500, bollinger_period=500),
    ],
)
def test_non_default_parameters_match_one_ticker_panels(backend, options):
    universe = _universe(160, gaps=True, flat=True)
    _assert_bitwise_as_one_ticker_panels(universe, ALL, **options)


def test_a_later_empty_volume_is_refused_by_the_wrapper_that_reads_it(backend):
    universe = _universe(60)
    universe["T3"] = universe["T3"].assign(Volume=np.nan)
    with pytest.raises(ValidationError, match="Input Series for obv contains no"):
        technical_indicators_panel(universe, ["macd", "obv"])
    # A request that does not read Volume is still answered.
    frames = technical_indicators_panel(universe, ["macd", "sma"])
    assert np.isfinite(frames["sma"]["T3"].iloc[-1])


def test_errors_keep_the_ticker_then_indicator_order(backend):
    universe = _universe(60)
    universe["T2"] = universe["T2"].assign(Close=np.nan)
    # The first ticker's bad period comes before the third ticker's data.
    with pytest.raises(ValidationError, match="period must be > 0"):
        technical_indicators_panel(universe, ["macd", "sma"], sma_period=0)
    with pytest.raises(ValidationError, match="Input Series for macd contains no"):
        technical_indicators_panel(universe, ["macd", "sma"])


@pytest.mark.parametrize("ticker", ["T0", "T3"])
def test_an_overflowing_macd_line_is_refused_by_ema(backend, ticker):
    universe = _universe(60)
    huge = np.where(np.arange(60) < 30, 1.79e308, -1.79e308)
    universe[ticker] = universe[ticker].assign(Close=huge)
    with pytest.raises(ValidationError, match="Input Series for ema contains"):
        technical_indicators_panel(universe, ["sma", "macd"], macd_fast=1, macd_slow=50)


@pytest.mark.parametrize(
    "names,options,expected",
    [
        (["sma", "ema"], {"ema_period": 0}, "period must be > 0"),
        (["macd"], {"macd_fast": 26, "macd_slow": 12}, r"fast \(26\) must be < slow"),
        (["parabolic_sar"], {"sar_af_start": 0.0}, "af_start must be > 0"),
        (["vwap"], {"vwap_period": -1}, "period must be > 0"),
        (["rsi", "bollinger_bands"], {"bollinger_period": 1}, "at least 2"),
        (["stochastic_oscillator"], {"stoch_d_period": 0}, "d_period must be > 0"),
    ],
)
def test_parameter_errors_are_the_wrappers(backend, names, options, expected):
    with pytest.raises(ValidationError, match=expected):
        technical_indicators_panel(_universe(60), names, **options)


def test_frames_do_not_share_memory(backend):
    frames = technical_indicators_panel(_universe(60), ["rsi", "adx", "sma", "macd"])
    arrays = [frame.to_numpy() for frame in frames.values()]
    for i, a in enumerate(arrays):
        for b in arrays[i + 1 :]:
            assert not np.shares_memory(a, b)
