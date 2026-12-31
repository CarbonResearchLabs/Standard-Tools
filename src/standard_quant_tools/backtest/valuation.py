"""Bounded marks for asynchronous markets. An absent bar never fills an order."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError


def bounded_valuation_calendar(
    price_data: Mapping[str, pd.DataFrame], max_stale_bars: int
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Return aligned prices plus the execution mask on the union of bars.

    Start once every asset has printed. Missing rows use the most recent
    close for valuation and zero volume. Invalid data on an observed bar
    is never repaired. Beyond the carry limit a position cannot be marked.
    """
    if not price_data or not isinstance(max_stale_bars, int) or max_stale_bars < 1:
        raise ValidationError("bounded_carry needs prices and max_stale_bars >= 1.")
    calendar = None
    first = None
    for name, frame in price_data.items():
        idx = frame.index
        if (
            not isinstance(idx, pd.DatetimeIndex)
            or not len(idx)
            or idx.has_duplicates
            or idx.hasnans
            or not idx.is_monotonic_increasing
            or "Close" not in frame
        ):
            raise ValidationError(
                f"{name}: bounded_carry requires Close on unique, sorted datetime bars."
            )
        observed = frame["Close"].to_numpy(dtype=float)
        if not np.all(np.isfinite(observed) & (observed > 0)):
            raise ValidationError(f"{name}: invalid observed Close cannot be carried.")
        if calendar is not None and calendar.tz != idx.tz:
            raise ValidationError("bounded_carry requires a common timezone.")
        calendar = idx if calendar is None else calendar.union(idx)
        first = idx[0] if first is None else max(first, idx[0])
    calendar = calendar.sort_values()
    active = calendar[calendar >= first]
    aligned = {}
    masks = {}
    for name, frame in price_data.items():
        observed = active.isin(frame.index)
        masks[name] = observed
        bars = frame.reindex(active).copy()
        if not observed.all():
            marks = (
                frame["Close"]
                .reindex(calendar)
                .ffill(limit=max_stale_bars)
                .reindex(active)
            )
            if marks.isna().any():
                when = marks.index[marks.isna()][0]
                raise ValidationError(
                    f"{name}: no valid valuation at {when} within max_stale_bars={max_stale_bars}. "
                    "Check the market calendar and delisting policy."
                )
            for field in ("Open", "High", "Low", "Close"):
                if field in bars:
                    bars[field] = bars[field].astype(float).where(observed, marks)
            if "Volume" in bars:
                bars.loc[~observed, "Volume"] = 0.0
        aligned[name] = bars
    return aligned, pd.DataFrame(masks, index=active, dtype=bool)
