import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError
from standard_quant_tools.validation import validate_series

logger = logging.getLogger(__name__)


# The arithmetic of the volume indicators, on a Series or on a frame with
# one column per ticker; cumulative and rolling sums run column by column.
# `indicators.panel` calls these on a whole universe.


def obv_values(close: Any, volume: Any) -> Any:
    """`obv` without its name."""
    direction = np.sign(close.diff().fillna(0.0).astype(np.float64))
    return (direction * volume).cumsum()


def vwap_values(
    high: Any, low: Any, close: Any, volume: Any, period: Optional[int]
) -> Any:
    """`vwap` without its checks or its name."""
    typical_price = (high + low + close) / 3.0
    tp_vol = typical_price * volume
    if period is None:
        return tp_vol.cumsum() / volume.cumsum()
    return (
        tp_vol.rolling(window=period, min_periods=period).sum()
        / volume.rolling(window=period, min_periods=period).sum()
    )


def mfi_values(high: Any, low: Any, close: Any, volume: Any, period: int) -> Any:
    """`mfi` without its checks or its name."""
    typical_price = (high + low + close) / 3.0
    raw_money_flow = typical_price * volume

    tp_diff = typical_price.diff()

    # Positive money flow: bars where typical price rose
    pos_flow = raw_money_flow.where(tp_diff > 0, 0.0).rolling(period).sum()
    # Negative money flow: bars where typical price fell (or was flat)
    neg_flow = raw_money_flow.where(tp_diff <= 0, 0.0).rolling(period).sum()

    # When neg_flow = 0 (all bars up), MFI = 100; when pos_flow = 0, MFI = 0.
    # When BOTH are 0 there was no money flow at all in the window (e.g. zero
    # volume), so neither saturation applies and MFI is genuinely undefined —
    # NaN, not the 0.0 the unconditional second .where() used to overwrite the
    # first one with.
    mfr = pos_flow / neg_flow.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + mfr))
    no_flow = (pos_flow == 0) & (neg_flow == 0)
    result = result.where(neg_flow != 0, 100.0)
    result = result.where(pos_flow != 0, 0.0)
    return result.where(~no_flow, np.nan)


@validate_series()
def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """
    On Balance Volume (OBV).
    Cumulative volume signed by the direction of price change.
    A rising OBV confirms an uptrend; divergence signals weakness.
    Pure numpy — no loops needed.
    """
    logger.debug("[obv] bars=%d", len(close))
    result = obv_values(close, volume).rename("OBV")
    # Guarded: the arguments are computed before logger.debug can see the
    # level.
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "[obv] final=%.0f  trend=%s",
            float(result.iloc[-1]),
            "up" if float(result.iloc[-1]) > float(result.iloc[0]) else "down",
        )
    return result


@validate_series()
def vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: Optional[int] = None,
) -> pd.Series:
    """
    Volume Weighted Average Price (VWAP).

    If `period` is None, computes a cumulative session VWAP from the first bar.
    If `period` is given, computes a rolling VWAP over that window.

    Typical price = (H + L + C) / 3 — the standard VWAP numerator.
    """
    if period is not None and period <= 0:
        raise ValidationError(f"period must be > 0, got {period}")
    if not (len(high) == len(low) == len(close) == len(volume)):
        raise ValidationError(
            "vwap: high/low/close/volume must all be the same length, got "
            f"{len(high)}/{len(low)}/{len(close)}/{len(volume)}"
        )
    mode = f"rolling({period})" if period is not None else "cumulative"
    logger.debug("[vwap] mode=%s  bars=%d", mode, len(close))
    result = vwap_values(high, low, close, volume, period).rename("VWAP")
    # Guarded: the dropna is computed before logger.debug can see the level.
    if logger.isEnabledFor(logging.DEBUG):
        valid = result.dropna()
        if not valid.empty:
            logger.debug("[vwap] last=%.4f", float(valid.iloc[-1]))
    return result


@validate_series()
def mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 14,
) -> pd.Series:
    """
    Money Flow Index (MFI) — a volume-weighted RSI.
    Oscillates 0–100. Values below 20 suggest oversold, above 80 overbought.
    Fully vectorized: uses rolling sums of positive/negative money flow.
    """
    if period <= 0:
        raise ValidationError(f"period must be > 0, got {period}")
    if not (len(high) == len(low) == len(close) == len(volume)):
        raise ValidationError(
            "mfi: high/low/close/volume must all be the same length, got "
            f"{len(high)}/{len(low)}/{len(close)}/{len(volume)}"
        )
    return mfi_values(high, low, close, volume, period).rename("MFI")
