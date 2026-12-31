"""Observable range, close variance and conditional benchmark risk.

A daily multi-scale variance design uses the ordinary feature aliases and
lags. Each value is available only after the current bar closes.

    from standard_quant_tools.modeling.specs import FeatureSpec, TargetSpec

    features = [
        FeatureSpec(id="risk.realized_variance", params={"window": n},
                    alias=f"rv_{n}", lags=[1, 5])
        for n in (1, 5, 22)
    ]
    target = TargetSpec(type="future_realized_variance", horizon=5)

The features and target use the same squared decimal log-return units.
Changing the bar interval changes the unit of time. No annualization or
session assumptions enter these formulas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from .base import FeatureContext, FeatureDefinition, TemporalSupport
from .liquidity import _price
from .registry import register_feature

# Differences between logarithms of prices carry floating-point noise
# even when the price ratio is constant.
_LOG_NOISE = 64 * np.finfo(float).eps


def _returns(close: pd.Series) -> pd.Series:
    return np.log(_price(close)).diff()


def range_shock(
    ohlcv: pd.DataFrame, context: FeatureContext, window: int = 20
) -> pd.Series:
    """Z-score versus prior ranges only, retaining the size of a new extreme."""
    high, low = _price(ohlcv["High"]), _price(ohlcv["Low"])
    log_range = (np.log(high) - np.log(low)).where(high >= low)
    previous = log_range.shift(1).rolling(window)
    scale = previous.std(ddof=1)
    return (log_range - previous.mean()) / scale.where(scale > _LOG_NOISE)


def distance_to_high(
    ohlcv: pd.DataFrame, context: FeatureContext, window: int = 252
) -> pd.Series:
    """Signed fractional distance, positive on a close above the prior high."""
    peak = _price(ohlcv["High"]).shift(1).rolling(window).max()
    return _price(ohlcv["Close"]) / peak - 1.0


def realized_variance(
    ohlcv: pd.DataFrame, context: FeatureContext, window: int = 20
) -> pd.Series:
    """Trailing counterpart of the future_realized_variance target."""
    return _returns(ohlcv["Close"]).pow(2).rolling(window).mean()


def downside_variance_share(
    ohlcv: pd.DataFrame, context: FeatureContext, window: int = 20
) -> pd.Series:
    r = _returns(ohlcv["Close"])
    downside = r.clip(upper=0.0).pow(2).rolling(window).sum()
    total = r.pow(2).rolling(window).sum()
    return (downside / total.where(total > 0)).clip(0.0, 1.0)


def ewma_variance(
    ohlcv: pd.DataFrame, context: FeatureContext, span: int = 20
) -> pd.Series:
    """Seed the recursion with the first squared return after every gap."""
    squares = _returns(ohlcv["Close"]).pow(2)
    if not squares.iloc[1:].isna().any():
        return squares.ewm(span=span, adjust=False, min_periods=span).mean()
    # A missing close invalidates both adjacent returns. The EWMA must
    # warm up again on contiguous observations, without carrying a stale
    # estimate into the next run of prices.
    segments = squares.groupby(squares.isna().cumsum(), sort=False)
    return segments.ewm(span=span, adjust=False, min_periods=span).mean().droplevel(0)


def volatility_of_volatility(
    ohlcv: pd.DataFrame,
    context: FeatureContext,
    vol_window: int = 20,
    window: int = 20,
) -> pd.Series:
    rms = np.sqrt(realized_variance(ohlcv, context, window=vol_window))
    return rms.rolling(window).std(ddof=1)


def _downside_exposure(
    close: pd.Series,
    benchmark: pd.Series | None,
    window: int,
    min_observations: int,
    *,
    beta: bool,
) -> pd.Series:
    if benchmark is None:
        raise ValidationError(
            "Downside exposure requires FeatureContext.benchmark_close."
        )
    if not 2 <= min_observations <= window:
        raise ValidationError(
            "Require 2 <= min_observations <= window for downside exposure."
        )
    asset = _returns(close)
    market = _returns(benchmark.reindex(close.index))
    observed = asset.notna() & market.notna()
    # The lookback measures actual bars, not a varying number of bars
    # needed to collect the last k negative returns. No pair bridges a gap.
    complete = observed.rolling(window).sum() == window
    down = observed & (market < 0)
    x, y = market.where(down), asset.where(down)
    sample = x.rolling(window, min_periods=min_observations)
    variance = sample.var()
    covariance = sample.cov(y)
    denominator = variance.where(variance > _LOG_NOISE**2)
    if not beta:
        asset_variance = y.rolling(window, min_periods=min_observations).var()
        denominator = np.sqrt(
            denominator * asset_variance.where(asset_variance > _LOG_NOISE**2)
        )
    result = covariance / denominator
    result = result.where(complete & np.isfinite(result))
    return result if beta else result.clip(-1.0, 1.0)


def downside_correlation(
    ohlcv: pd.DataFrame,
    context: FeatureContext,
    window: int = 60,
    min_observations: int = 10,
) -> pd.Series:
    return _downside_exposure(
        ohlcv["Close"], context.benchmark_close, window, min_observations, beta=False
    )


def downside_beta(
    ohlcv: pd.DataFrame,
    context: FeatureContext,
    window: int = 60,
    min_observations: int = 10,
) -> pd.Series:
    return _downside_exposure(
        ohlcv["Close"], context.benchmark_close, window, min_observations, beta=True
    )


for _id, _fn, _columns, _params, _bars, _description in (
    (
        "market.range_shock",
        range_shock,
        ["High", "Low"],
        {"window": 20},
        20,
        "Current log high/low range in sample standard deviations above the mean of the preceding window. Missing for a flat reference range.",
    ),
    (
        "market.distance_to_high",
        distance_to_high,
        ["High", "Close"],
        {"window": 252},
        252,
        "Close divided by the highest High of the preceding window minus one. A positive fraction measures a breakout.",
    ),
    (
        "risk.realized_variance",
        realized_variance,
        ["Close"],
        {"window": 20},
        20,
        "Trailing mean squared one-bar log close return in decimal units squared. Use aliases with windows 1, 5 and 22 for multiple scales.",
    ),
    (
        "risk.downside_variance_share",
        downside_variance_share,
        ["Close"],
        {"window": 20},
        20,
        "Fraction of trailing squared log returns contributed by negative bars, from zero to one. Missing if total variation is zero.",
    ),
    (
        "risk.ewma_variance",
        ewma_variance,
        ["Close"],
        {"span": 20},
        20,
        "Exponentially weighted squared one-bar log close returns in decimal units squared. Alpha is 2/(span+1). Restarts after gaps.",
    ),
    (
        "risk.volatility_of_volatility",
        volatility_of_volatility,
        ["Close"],
        {"vol_window": 20, "window": 20},
        39,
        "Sample standard deviation over window bars of trailing vol_window-bar RMS log returns, in decimal one-bar return units.",
    ),
    (
        "risk.downside_correlation",
        downside_correlation,
        ["Close"],
        {"window": 60, "min_observations": 10},
        60,
        "Pearson correlation of one-bar log returns with the benchmark on negative benchmark bars within a complete trailing window.",
    ),
    (
        "risk.downside_beta",
        downside_beta,
        ["Close"],
        {"window": 60, "min_observations": 10},
        60,
        "OLS slope with an intercept of one-bar log returns on benchmark returns, conditional on negative benchmark bars within a complete trailing window.",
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
