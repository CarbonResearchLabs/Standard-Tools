"""Per-observation price impact shared by the rolling liquidity estimators."""

from __future__ import annotations

from typing import TypeVar

import numpy as np
import pandas as pd

_Values = TypeVar("_Values", pd.Series, np.ndarray)


def amihud_impact(returns: _Values, dollar_volume: _Values) -> _Values:
    """Absolute decimal move per million traded, before choosing a window.

    Series retain pandas index alignment. Dense equity panels have already
    aligned their sessions. No-volume rows carry no impact observation.
    """
    if isinstance(dollar_volume, pd.Series):
        denominator = dollar_volume.where(dollar_volume > 0)
    else:
        denominator = np.where(dollar_volume > 0, dollar_volume, np.nan)
    return (abs(returns) / denominator) * 1e6


def bar_impact(close: pd.Series, volume: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Keep the price path intact until adjacent returns have been computed."""
    if close.dtype != np.float64:
        close = close.astype(float)
    if volume.dtype != np.float64:
        volume = volume.astype(float)
    dollars = close * volume
    changes = close.pct_change(fill_method=None)
    return amihud_impact(changes, dollars), dollars
