"""Shared daily bar validation and alignment for equity research."""

from __future__ import annotations

import warnings
from datetime import date
from numbers import Real

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

# Panel size is determined by the dense output grid, including missing bars.
# In particular a long input with one distinct date per ticker must not
# silently expand into an unbounded square allocation.
MAX_PANEL_CELLS = 5_000_000


def _check_size(dates: int, names: int) -> None:
    if dates * names > MAX_PANEL_CELLS:
        raise ValidationError(
            f"Equity panel needs {dates:,} sessions x {names:,} securities, "
            f"above {MAX_PANEL_CELLS:,} rows. Split the universe into smaller panels."
        )


def _cutoff(as_of: str | None) -> pd.Timestamp | None:
    if as_of is None:
        return None
    try:
        stamp = date.fromisoformat(as_of)
        if stamp.isoformat() != as_of:
            raise ValueError
        return pd.Timestamp(stamp).as_unit("ns")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError("as_of must be a session date in YYYY-MM-DD.") from exc


def _days(values: pd.Index | pd.Series) -> pd.DatetimeIndex:
    # pandas interprets an integer embedded in a mixed object index as
    # nanoseconds from the epoch. Require explicit date labels even there.
    if pd.api.types.is_numeric_dtype(values) or (
        not pd.api.types.is_datetime64_any_dtype(values.dtype)
        and pd.api.types.infer_dtype(values, skipna=False) != "string"
        and any(not isinstance(v, (str, date, np.datetime64)) for v in values)
    ):
        raise ValidationError("Expected a date index or a date column for daily bars.")
    try:
        stamps = pd.DatetimeIndex(pd.to_datetime(values, format="mixed"))
        if stamps.hasnans:
            raise ValueError
        local = stamps.tz_localize(None).as_unit("ns")
        days = local.normalize()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(
            "Bars require valid daily dates in one common timezone."
        ) from exc
    # Session closes legitimately vary on short trading days. Keep the
    # local date and flag irregular timestamps without losing those closes.
    if len(local) > 1 and not local.equals(days):
        clock = local.asi8 - days.asi8
        if (clock != clock[0]).any():
            warnings.warn(
                "Daily bar timestamps vary by time of day. Using local dates. "
                "Check that each observation represents a completed session.",
                UserWarning,
                stacklevel=3,
            )
    return days


def _symbols(names: pd.Index) -> None:
    if names.empty or any(
        not isinstance(name, str) or not name.strip() or name.strip() != name
        for name in names
    ):
        raise ValidationError("Each security needs a non-empty, unpadded entity name.")


def _wide(frame: pd.DataFrame, cutoff: pd.Timestamp | None) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates:
        raise ValidationError("Use a wide frame with one column per entity.")
    _symbols(frame.columns)
    days = _days(frame.index)
    data = frame.set_axis(days)
    if cutoff is not None:
        data = data.loc[days <= cutoff]
    if data.index.has_duplicates:
        raise ValidationError("Use one daily bar per date and entity.")
    return data.sort_index()


def _stacked(
    frame: pd.DataFrame, symbol: str | None, cutoff: pd.Timestamp | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(
            "Supply a stacked OHLCV DataFrame or close and volume panels."
        )
    labels = frame.columns.map(lambda name: str(name).strip().lower())
    if labels.has_duplicates or not {"close", "volume"}.issubset(labels):
        raise ValidationError("OHLCV must contain unique Close and Volume columns.")
    source = frame.set_axis(labels, axis=1)
    dates = _days(source["date"] if "date" in source else source.index)
    if cutoff is not None:
        keep = dates <= cutoff
        dates, source = dates[keep], source.loc[keep]
    if source.empty:
        raise ValidationError("No prices on or before the requested session.")
    if "entity" not in source:
        if symbol is None:
            raise ValidationError(
                "Provide symbol for a single OHLCV series, or an entity column "
                "from fetch_ohlcv_panel."
            )
        names = pd.Index([symbol])
        columns = np.zeros(len(dates), dtype=np.intp)
    else:
        columns, names = pd.factorize(pd.Index(source["entity"]), sort=False)
        if (columns < 0).any():
            raise ValidationError("A daily bar cannot have a missing entity.")
    _symbols(names)
    if symbol is not None and list(names) != [symbol]:
        raise ValidationError("symbol conflicts with the OHLCV panel's entity column.")
    rows, sessions = pd.factorize(dates, sort=True)
    _check_size(len(sessions), len(names))
    # Both fields use the same cell addresses. Scatter once per field
    # instead of sorting a multi-index and pivoting each data block.
    cells = columns * len(sessions) + rows
    if (np.bincount(cells) > 1).any():
        raise ValidationError(
            "Use one daily bar per date and entity. Aggregate intraday data first."
        )

    def unpack(field: str) -> pd.DataFrame:
        data = np.full((len(names), len(sessions)), np.nan)
        data.ravel()[cells] = _numeric(source[[field]], field).ravel()
        return pd.DataFrame(data.T, index=sessions, columns=names, copy=False)

    return unpack("close"), unpack("volume")


def _align(
    close: pd.DataFrame,
    volume: pd.DataFrame | None,
    symbol: str | None,
    calendar: str | None,
    cutoff: pd.Timestamp | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if volume is None:
        close, volume = _stacked(close, symbol, cutoff)
    else:
        if symbol is not None:
            raise ValidationError("symbol is only used for a single OHLCV frame.")
        close, volume = _wide(close, cutoff), _wide(volume, cutoff)
        if set(close.columns) != set(volume.columns):
            raise ValidationError(
                "Close and volume panels must cover the same entities."
            )
    dates = close.index.union(volume.index)
    if dates.empty:
        raise ValidationError("No prices on or before the requested session.")
    if calendar is not None:
        from standard_quant_tools.modeling.calendar import (
            daily_sessions,
            validate_calendar_name,
        )

        venue = validate_calendar_name(calendar, "calendar")
        end = dates[-1] if cutoff is None else cutoff
        sessions = daily_sessions(pd.DatetimeIndex([dates[0], end]), venue)
        off_calendar = dates.difference(sessions)
        if len(off_calendar):
            raise ValidationError(
                f"Input contains a non-session date {off_calendar[0].date()} for {venue}."
            )
        dates = sessions.as_unit("ns")
    _check_size(len(dates), len(close.columns))
    columns = close.columns.sort_values()
    return (
        close.reindex(index=dates, columns=columns),
        volume.reindex(index=dates, columns=columns),
    )


def _numeric(frame: pd.DataFrame, name: str) -> np.ndarray:
    if any(
        pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_complex_dtype(dtype)
        or pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
        for dtype in frame.dtypes
    ):
        raise ValidationError(f"{name} must hold real numbers or missing values.")
    # Mixed object columns can conceal booleans or complex scalars. Keep the
    # usual numeric panel on the vectorized path without a per-cell scan.
    for col, dtype in frame.dtypes.items():
        if not pd.api.types.is_numeric_dtype(dtype) and any(
            isinstance(x, (bool, np.bool_, complex, np.complexfloating))
            for x in frame[col].array
        ):
            raise ValidationError(f"{name} must hold real numbers or missing values.")
    try:
        return frame.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(
            f"{name} must hold real numbers or missing values."
        ) from exc


def _values(frame: pd.DataFrame, name: str) -> np.ndarray:
    array = _numeric(frame, name)
    if (
        np.isinf(array).any()
        or (array < 0).any()
        or (name == "Close" and (array == 0).any())
    ):
        raise ValidationError(
            "Use finite, positive closes and nonnegative volume or NaN."
        )
    return np.asfortranarray(array)


def _threshold(name: str, value: Real, *, fraction: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value < 0
        or (fraction and value > 1)
    ):
        domain = "a fraction between 0 and 1" if fraction else "finite and nonnegative"
        raise ValidationError(f"{name} must be {domain}.")
