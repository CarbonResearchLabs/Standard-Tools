"""
The refit grid that universe-scope features share.

A rolling refit that is anchored on the frame's FIRST bar makes a
feature's value at date t depend on where the fetched frame begins:
`for end in range(window, n + 1, refit_every)` refits on bars
window-1, window-1+refit_every, ... counted from bar zero, so two frames
that start k bars apart refit on different bars unless k is a multiple of
`refit_every`. That is what the live findings measured (D17): recomputing
`pca_loading(252, 21)` after dropping one leading bar changed every value,
the worst by 33.6%, and the deployed estimator -- which scores on a frame
rebuilt from `as_of - lookback_days`, a different anchor than the training
build -- was fed a different variable under the same column name.

The grid here is a function of each bar's TIMESTAMP alone. Daily and
slower bars are numbered by weekdays since 1970-01-01; a bar refits when
its number is a multiple of `refit_every` and a full window precedes it.
Two frames that both contain a date and its window therefore refit on the
same bars up to that date, whatever either frame's first or last bar is:
dropping leading bars leaves every value the shorter frame can still
compute bit-identical, and truncating trailing bars leaves every value at
or before the cut unchanged, which is the point-in-time property the
network features already pinned. Holidays shift every later weekday count
by the same amount, so they do not break the agreement; an exchange
calendar would number sessions more tightly and is not required.

Faster bars are numbered by their declared interval since the epoch, and
a frame with no datetime index is numbered by position, which is the old
behaviour and the only one available for it.

The price is warm-up: the first refit is the first grid bar with a full
window behind it, up to `refit_every - 1` bars later than the window
itself, and the feature is NaN until then rather than fitted on a bar the
grid does not name.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..calendar import interval_minutes

_EPOCH_DAY = np.datetime64("1970-01-01", "D")
_EPOCH_NS = np.datetime64("1970-01-01", "ns")
_ONE_DAY_NS = 86_400_000_000_000


def bar_ordinals(index, interval: str | None = None) -> np.ndarray:
    """
    A global bar number per row of `index`, a function of the row's own
    timestamp: weekdays since 1970-01-01 for daily-or-slower bars, fixed
    intervals since the epoch for faster ones, the position for an index
    that is not datetimes. Standalone callers without a declared interval
    infer cadence only from observations through the current bar. Dataset
    builds supply the interval and avoid inference even on sparse histories.
    """
    if not pd.api.types.is_datetime64_any_dtype(index):
        return np.arange(len(index), dtype=np.int64)
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    values = idx.values.astype("datetime64[ns]")
    if interval:
        minutes = interval_minutes(interval)
        spacing_ns = minutes * 60_000_000_000 if minutes else _ONE_DAY_NS
        if interval.endswith("s") and interval[:-1].isdigit():
            spacing_ns = int(interval[:-1]) * 1_000_000_000
    else:
        days = values.astype("datetime64[D]")
        ordinals = np.busday_count(_EPOCH_DAY, days).astype(np.int64)
        if not len(values):
            return ordinals
        # The full-sample median lets a denser future change earlier
        # refits. A running median preserves previous decisions. Until a
        # second observation, use minute resolution for an intraday stamp.
        spacing = np.empty(len(values), dtype=np.int64)
        spacing[0] = _ONE_DAY_NS if values[0] == days[0] else 60_000_000_000
        if len(values) > 1:
            spacing[1:] = (
                pd.Series(np.diff(values).astype(np.int64)).expanding().median()
            )
        intraday = spacing < _ONE_DAY_NS
        ordinals[intraday] = values[intraday].astype(np.int64) // np.maximum(
            spacing[intraday], 1
        )
        return ordinals
    if spacing_ns >= _ONE_DAY_NS:
        return np.busday_count(_EPOCH_DAY, values.astype("datetime64[D]")).astype(
            np.int64
        )
    spacing_ns = max(spacing_ns, 1)
    return ((values - _EPOCH_NS).astype(np.int64) // spacing_ns).astype(np.int64)


def refit_mask(
    index, window: int, refit_every: int, interval: str | None = None
) -> np.ndarray:
    """
    Which bars of `index` a rolling estimator refits on: those whose bar
    number is a multiple of `refit_every` and that have `window` bars at or
    before them. Boolean, one entry per row.
    """
    n = len(index)
    has_window = np.arange(n) + 1 >= int(window)
    return has_window & (bar_ordinals(index, interval) % int(refit_every) == 0)


__all__ = ["bar_ordinals", "refit_mask"]
