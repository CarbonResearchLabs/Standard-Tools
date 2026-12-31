"""Bar-based trading costs, open/close gaps and residual momentum."""

from __future__ import annotations

import numpy as np
import pandas as pd

from standard_quant_tools.analysis.microstructure_estimators import corwin_schultz_pairs
from standard_quant_tools.error import ValidationError

from .base import FeatureContext, FeatureDefinition, TemporalSupport
from .registry import register_feature


def _price(series: pd.Series) -> pd.Series:
    return series.where((series > 0) & np.isfinite(series)).astype(float)


def overnight_gap(ohlcv: pd.DataFrame, context: FeatureContext) -> pd.Series:
    return _price(ohlcv["Open"]) / _price(ohlcv["Close"]).shift() - 1.0


def intraday_return(ohlcv: pd.DataFrame, context: FeatureContext) -> pd.Series:
    return _price(ohlcv["Close"]) / _price(ohlcv["Open"]) - 1.0


def dollar_volume(
    ohlcv: pd.DataFrame, context: FeatureContext, window: int = 20
) -> pd.Series:
    volume = ohlcv["Volume"].astype(float)
    traded = _price(ohlcv["Close"]) * volume.where((volume >= 0) & np.isfinite(volume))
    return traded.rolling(window).mean()


def corwin_schultz_spread(
    ohlcv: pd.DataFrame, context: FeatureContext, window: int = 20
) -> pd.Series:
    high, low = _price(ohlcv["High"]), _price(ohlcv["Low"])
    valid = high >= low
    high, low = high.where(valid), low.where(valid)
    spread = corwin_schultz_pairs(high.shift(), low.shift(), high, low)
    return spread.clip(lower=0.0).rolling(window).mean()


def roll_spread(
    ohlcv: pd.DataFrame, context: FeatureContext, window: int = 20
) -> pd.Series:
    if window < 2:
        raise ValidationError("liquidity.roll_spread requires window >= 2.")
    close = _price(ohlcv["Close"])
    changes = close.diff()
    covariance = changes.rolling(window).cov(changes.shift())
    # A positive covariance leaves the Roll estimator undefined.
    return 2 * np.sqrt(-covariance.where(covariance <= 0)) / close


def residual_momentum(
    ohlcv: pd.DataFrame,
    context: FeatureContext,
    window: int = 60,
    lookback: int = 20,
) -> pd.Series:
    """Sum innovations from one-step-ahead rolling benchmark regressions."""
    if context.benchmark_close is None:
        raise ValidationError("risk.residual_momentum requires a benchmark close.")
    if window < 2:
        raise ValidationError("risk.residual_momentum requires window >= 2.")
    returns = np.log(_price(ohlcv["Close"])).diff()
    market = np.log(_price(context.benchmark_close.reindex(ohlcv.index))).diff()
    # Coefficients for t are fitted through t-1. Requiring every pair
    # keeps alpha, beta and the innovation on identical sample windows.
    variance = market.rolling(window).var()
    beta = returns.rolling(window).cov(market) / variance.where(variance > 0)
    alpha = returns.rolling(window).mean() - beta * market.rolling(window).mean()
    innovation = returns - alpha.shift() - beta.shift() * market
    return innovation.rolling(lookback).sum()


for _id, _fn, _columns, _params, _bars, _description in (
    (
        "market.overnight_gap",
        overnight_gap,
        ["Open", "Close"],
        {},
        1,
        "Open divided by the preceding bar's close minus one. An overnight gap on daily data.",
    ),
    (
        "market.intraday_return",
        intraday_return,
        ["Open", "Close"],
        {},
        0,
        "Open-to-close return of the current completed bar, in decimal units.",
    ),
    (
        "liquidity.dollar_volume",
        dollar_volume,
        ["Close", "Volume"],
        {"window": 20},
        19,
        "Trailing mean close times volume, in traded quote-currency units for shares.",
    ),
    (
        "liquidity.corwin_schultz_spread",
        corwin_schultz_spread,
        ["High", "Low"],
        {"window": 20},
        20,
        "Trailing mean nonnegative Corwin-Schultz high-low spread estimate in fractional units.",
    ),
    (
        "liquidity.roll_spread",
        roll_spread,
        ["Close"],
        {"window": 20},
        21,
        "Roll spread over consecutive close-change pairs divided by the latest close. Missing for positive autocovariance.",
    ),
    (
        "risk.residual_momentum",
        residual_momentum,
        ["Close"],
        {"window": 60, "lookback": 20},
        80,
        "Trailing sum of log returns unexplained by a rolling benchmark regression fitted through the preceding bar.",
    ),
):
    register_feature(
        FeatureDefinition(
            id=_id,
            description=_description,
            fn=_fn,
            default_params=_params,
            temporal_support=TemporalSupport.PIT_SAFE,
            requires=_columns,
            lookback=_bars,
        )
    )
