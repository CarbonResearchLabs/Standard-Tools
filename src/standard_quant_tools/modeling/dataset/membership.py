"""Point-in-time eligibility and aligned peer returns on a shared time axis."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from ..calendar import daily_sessions
from ..specs import DatasetSpec


def _utc_naive(stamp: pd.Timestamp) -> pd.Timestamp:
    return stamp.tz_convert(None) if stamp.tz is not None else stamp


def membership_periods(index: pd.DatetimeIndex, spec: DatasetSpec) -> pd.DataFrame:
    """Zero outside the universe, a new positive ID on each re-entry.

    A pre-announced change waits for its effective date. A late announcement
    waits for publication, and a correction to an older effective date never
    overrides a more recent change. The comparison clock is the same UTC
    instant used by the point-in-time join.
    """
    timeline = defaultdict(list)
    for row in spec.membership:
        effective = _utc_naive(pd.Timestamp(row.effective_time))
        available = pd.Timestamp(row.available_time)
        if spec.pit_date_stamps == "next_day" and available == available.normalize():
            available += pd.DateOffset(days=1)
        available = _utc_naive(available)
        timeline[row.entity].append(
            (max(effective, available), effective, available, row.member)
        )

    dates = (index.tz_convert(None) if index.tz is not None else index).as_unit("ns")
    periods = np.zeros((len(index), len(spec.universe)), dtype=np.int32)
    for j, entity in enumerate(spec.universe):
        changes, codes = [], []
        current = 0
        episode = 0
        latest = None
        for when, effective, _, member in sorted(timeline[entity]):
            if latest is not None and effective < latest:
                continue
            latest = effective
            if member == bool(current):
                continue
            if member:
                episode += 1
            current = episode if member else 0
            changes.append(when)
            codes.append(current)
        if changes:
            # Codes has an extra leading zero for decisions before entry.
            # Pandas 3 may infer microsecond precision for the events and
            # refuse to compare nanosecond decisions against that coarser axis.
            positions = (
                pd.DatetimeIndex(changes)
                .as_unit("ns")
                .searchsorted(dates, side="right")
            )
            periods[:, j] = np.asarray([0, *codes], dtype=np.int32)[positions]
    return pd.DataFrame(periods, index=index, columns=spec.universe)


def aligned_returns(
    close_by_entity: dict[str, pd.Series], spec: DatasetSpec
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Align prices before differencing. No return bridges a missing grid bar.

    With a named daily calendar, include even sessions missing for all
    entities. Other grids use the observed union, so a market-wide break
    does not fabricate overnight or weekend zero-return bars.
    """
    prices = pd.DataFrame(close_by_entity).sort_index()
    if not isinstance(prices.index, pd.DatetimeIndex) or not prices.index.is_unique:
        raise ValidationError("Aligned returns require unique timestamped bars.")
    if spec.calendar and spec.interval == "1d" and len(prices):
        prices = prices.reindex(daily_sessions(prices.index, spec.calendar))
    periods = None
    if spec.membership:
        periods = membership_periods(prices.index, spec)
        prices = prices.where(periods > 0)
    returns = prices.pct_change(fill_method=None)
    if periods is not None:
        # A removal and re-entry between consecutive prints breaks the
        # return even if both observed endpoints were eligible.
        returns = returns.where(periods.eq(periods.shift(1)))
    return returns, periods
