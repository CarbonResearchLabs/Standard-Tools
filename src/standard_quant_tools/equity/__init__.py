"""Equity selection, shareholder returns, liquidity and event studies.

Price-based studies accept daily bars. Factor and event analyses consume
wide date-by-security panels. The equity runtime publishes their results
for reuse in other analyses and point-in-time modeling.
"""

from .liquidity import equity_liquidity
from .studies import (
    analyze_earnings_drift,
    analyze_market_breadth,
    measure_sector_rotation,
)
from .total_returns import build_equity_total_returns

__all__ = [
    "analyze_earnings_drift",
    "analyze_market_breadth",
    "build_equity_total_returns",
    "equity_liquidity",
    "measure_sector_rotation",
]
