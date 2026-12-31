"""Build order-level execution outcomes from a recorded order and quote tape.

No bars, simulated fills or future book state enter decision features.
The caller supplies the orders actually submitted and a complete fill
history through each order's stated observation endpoint. Quote times
must mean *observed by the strategy*, including any reporting delay.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

Target = Literal[
    "fill_probability", "time_to_fill", "future_markout", "adverse_selection"
]
FillRule = Literal["first", "complete"]
Duration = str | timedelta | np.timedelta64
_MARKS = ("future_markout", "adverse_selection")
_NAT = np.iinfo(np.int64).min
_MAX_TIME = np.iinfo(np.int64).max


@dataclass(frozen=True)
class ExecutionPanel:
    """Panel ready for Parquet, with row identifiers kept outside the features.

    `order_ids` follows the panel's sorted row order. `excluded` contains
    order_id and reason for outcomes that cannot be labeled. Registration
    requires an explicit nominal bar count and interval because orders can
    arrive irregularly. The actual timestamp in label_end_date controls
    overlap purges, including any wait for a post-fill quote.
    """

    panel: pd.DataFrame
    feature_columns: tuple[str, ...]
    order_ids: tuple[Any, ...]
    excluded: pd.DataFrame
    target_type: Target
    fill_rule: FillRule
    horizon: pd.Timedelta
    markout_horizon: pd.Timedelta | None
    max_quote_age: pd.Timedelta | None

    def registration_kwargs(
        self, path: str | Path, *, horizon_bars: int, interval: str
    ) -> dict[str, Any]:
        """Arguments for RegisterExternalPanelInput after saving panel to path."""
        if (
            isinstance(horizon_bars, bool)
            or not isinstance(horizon_bars, int)
            or horizon_bars < 1
        ):
            raise ValidationError("horizon_bars must be a positive integer.")
        if not isinstance(interval, str) or not interval.strip():
            raise ValidationError(
                "An explicit interval is required for external registration."
            )
        return {
            "path": str(path),
            "feature_columns": list(self.feature_columns),
            "target_type": self.target_type,
            "horizon": horizon_bars,
            "interval": interval,
            "label_end_column": "label_end_date",
            "event_column": "event" if self.target_type == "time_to_fill" else None,
        }


def _require(table, role, *columns):
    if not isinstance(table, pd.DataFrame) or not table.columns.is_unique:
        raise ValidationError(f"{role} must be a DataFrame with unique column names.")
    missing = sorted(set(columns) - set(table))
    if missing:
        raise ValidationError(f"{role} is missing {missing}.")


def _duration(value, field):
    if not isinstance(value, (str, timedelta, np.timedelta64)) or (
        isinstance(value, str) and value.strip().lstrip("+-").isdigit()
    ):
        raise ValidationError(f"{field} needs a duration with units, e.g. '500ms'.")
    try:
        ns = pd.Timedelta(value).value
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(f"Invalid {field} duration.") from exc
    if ns <= 0:
        raise ValidationError(f"{field} must be a positive duration.")
    return ns


def _positive(table, column):
    values = table[column]
    if (
        pd.api.types.is_bool_dtype(values)
        or pd.api.types.is_complex_dtype(values)
        or (
            values.dtype == object
            and any(isinstance(v, (bool, np.bool_)) for v in values)
        )
    ):
        raise ValidationError(f"{column} must be a positive real number.")
    try:
        numbers = pd.to_numeric(values, errors="raise").to_numpy(
            dtype=float, na_value=np.nan
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(f"{column} needs numeric values.") from exc
    if not np.isfinite(numbers).all() or (numbers <= 0).any():
        raise ValidationError(f"{column} must be positive and finite on every row.")
    return numbers


def _identifiers(table, column):
    raw = table[column]
    if raw.isna().any() or raw.astype(str).str.strip().eq("").any():
        raise ValidationError(f"{column} cannot be missing or blank.")
    return raw.astype(str).to_numpy()


class _Clock:
    """Compare nanosecond instants using one timezone convention per tape."""

    def __init__(self):
        self.aware: bool | None = None

    def read(self, table, column, *, optional=False):
        if optional and column not in table:
            return np.full(len(table), _NAT, dtype=np.int64)
        values = table[column]
        missing = values.isna()
        if missing.any() and not optional:
            raise ValidationError(
                f"{column} requires an observed timestamp on every row."
            )
        if missing.all():
            return np.full(len(table), _NAT, dtype=np.int64)
        try:
            if pd.api.types.is_datetime64_any_dtype(values.dtype):
                stamps = pd.DatetimeIndex(values)
            else:
                # Do not let utc=True silently assume a naive timestamp is UTC.
                text = values[~missing].astype(str)
                if not text.str.match(r"^\d{4}-\d\d-\d\d[T ]\d\d:\d\d").all():
                    raise ValueError("expected explicit date and time")
                zoned = text.str.contains(r"(?:[Zz]|[+-]\d\d(?::?\d\d)?)$")
                if zoned.any() and not zoned.all():
                    raise ValueError("mixed time zones")
                stamps = pd.DatetimeIndex(
                    pd.to_datetime(
                        values, format="ISO8601", utc=bool(zoned.all()), errors="raise"
                    )
                )
            result = stamps.as_unit("ns").asi8
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValidationError(
                f"{column} needs compatible timestamps with dates, times and consistent timezone awareness."
            ) from exc
        aware = stamps.tz is not None
        if self.aware is not None and self.aware != aware:
            raise ValidationError(
                f"{column} mixes timezone-aware and naive timestamps across the tape."
            )
        self.aware = aware
        return result

    def dates(self, ns):
        return pd.to_datetime(ns, unit="ns", utc=bool(self.aware))


def _later(start, delay):
    if (start > _MAX_TIME - delay).any():
        raise ValidationError("The execution horizon exceeds the timestamp range.")
    return start + delay


def _endpoints(orders, clock, submitted):
    covered = clock.read(orders, "observed_until", optional=True)
    cancelled = clock.read(orders, "cancelled_at", optional=True)
    terminal = clock.read(orders, "terminal_at", optional=True)
    conflict = (cancelled != _NAT) & (terminal != _NAT) & (cancelled != terminal)
    if conflict.any():
        raise ValidationError(
            "cancelled_at and terminal_at disagree on the final order state."
        )
    terminal = np.maximum(terminal, cancelled)
    covered = np.where(covered == _NAT, terminal, covered)
    if (covered == _NAT).any():
        raise ValidationError(
            "Every order needs observed_until, cancelled_at or terminal_at coverage."
        )
    if (terminal > covered).any():
        raise ValidationError(
            "A terminal or cancellation timestamp exceeds observed_until."
        )
    stop = np.where(terminal != _NAT, terminal, covered)
    if (stop <= submitted).any():
        raise ValidationError("Order coverage must end strictly after submitted_at.")
    return stop, terminal, cancelled


def _executions(
    fills, orders, order_ids, submitted, quantity, stop, cancelled, clock, rule
):
    """Collapse simultaneous prints at the first timestamp or the entire fill."""
    n = len(order_ids)
    execution = np.full(n, _NAT, dtype=np.int64)
    prices = np.zeros(n)
    if fills.empty:
        return execution, prices
    ids = _identifiers(fills, "order_id")
    row = pd.Index(order_ids).get_indexer(ids)
    if (row < 0).any():
        raise ValidationError("A fill references an unknown order_id.")
    for column in ("entity", "side"):
        if column in fills and not np.array_equal(
            _identifiers(fills, column), _identifiers(orders, column)[row]
        ):
            raise ValidationError(f"A fill's {column} conflicts with its order.")
    times = clock.read(fills, "filled_at")
    sizes = _positive(fills, "quantity")
    px = _positive(fills, "price")
    if (times <= submitted[row]).any() or (times > stop[row]).any():
        raise ValidationError(
            "Every fill must follow submission and fall within order coverage."
        )
    if (times == cancelled[row]).any():
        raise ValidationError(
            "A fill tied with cancelled_at has ambiguous execution order."
        )
    if "fill_id" in fills:
        identifiers = [row, _identifiers(fills, "fill_id")]
    else:
        identifiers = [row, times, sizes, px]
    if pd.MultiIndex.from_arrays(identifiers).has_duplicates:
        raise ValidationError(
            "Duplicate fill records. Supply distinct fill_id values for identical prints."
        )

    # Order independent of input arrival, including the sum of fractional fills.
    order = np.lexsort((px, sizes, times, row))
    row, times, sizes, px = [values[order] for values in (row, times, sizes, px)]
    starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
    unique = row[starts]
    with np.errstate(over="ignore"):
        totals = np.add.reduceat(sizes, starts)
    # Permit a few final-place rounding errors, e.g. 0.1 + 0.2 versus 0.3.
    complete = np.isclose(
        totals, quantity[unique], rtol=8 * np.finfo(float).eps, atol=0
    )
    if not np.isfinite(totals).all() or ((totals > quantity[unique]) & ~complete).any():
        raise ValidationError("Total fills exceed the order quantity.")
    if (cancelled[unique[complete]] != _NAT).any():
        raise ValidationError("A completely filled order cannot also be cancelled.")
    if rule == "first":
        execution[unique] = times[starts]
        chosen = times == execution[row]
    else:
        ends = np.r_[starts[1:], len(row)] - 1
        execution[unique[complete]] = times[ends[complete]]
        chosen = execution[row] != _NAT
    rows = row[chosen]
    total = np.bincount(rows, weights=sizes[chosen], minlength=n)
    prices = np.bincount(
        rows, weights=(sizes[chosen] / total[rows]) * px[chosen], minlength=n
    )
    if not np.isfinite(prices).all() or (prices[execution != _NAT] <= 0).any():
        raise ValidationError(
            "Invalid execution VWAP. Check price and quantity scales."
        )
    return execution, prices


class _Book:
    """As-of joins on observation time, preserving the original request order."""

    def __init__(self, quotes, clock, max_age):
        _require(quotes, "quotes", "entity", "observed_at", "bid", "ask")
        if quotes.empty:
            raise ValidationError("Quote coverage is empty.")
        self.max_age = max_age
        self.tape = pd.DataFrame(
            {
                "entity": _identifiers(quotes, "entity"),
                "ns": clock.read(quotes, "observed_at"),
                "row": np.arange(len(quotes)),
            }
        )
        if self.tape.duplicated(["entity", "ns"]).any():
            raise ValidationError(
                "Ambiguous duplicate observations for one quote entity and instant."
            )
        self.times = self.tape["ns"].to_numpy()
        self.tape = self.tape.sort_values("ns")
        bid, ask = _positive(quotes, "bid"), _positive(quotes, "ask")
        if (bid > ask).any():
            raise ValidationError("A quote is crossed (bid > ask).")
        self.mid = bid + (ask - bid) / 2
        self.spread = (ask - bid) / self.mid
        self.sizes = None
        if "bid_size" in quotes or "ask_size" in quotes:
            _require(quotes, "quotes", "bid_size", "ask_size")
            self.sizes = (_positive(quotes, "bid_size"), _positive(quotes, "ask_size"))

    def lookup(self, entities, times, role, *, post=False):
        requested = pd.DataFrame(
            {"entity": entities, "ns": times, "order": np.arange(len(times))}
        )
        joined = pd.merge_asof(
            requested.sort_values("ns"),
            self.tape,
            on="ns",
            by="entity",
            direction="forward" if post else "backward",
            allow_exact_matches=post,
            tolerance=self.max_age,
        )
        if joined["row"].isna().any():
            raise ValidationError(
                f"Missing or stale {role} quote coverage within max_quote_age."
            )
        positions = joined.sort_values("order")["row"].to_numpy(dtype=np.intp)
        # merge_asof computes differences on int64 nanoseconds. Refuse
        # out-of-range pairs if a difference wrapped across centuries.
        delta = self.times[positions] - times if post else times - self.times[positions]
        if (delta < (0 if post else 1)).any() or (delta > self.max_age).any():
            raise ValidationError(
                f"Invalid {role} quote coverage within max_quote_age."
            )
        return positions


def build_execution_panel(
    orders: pd.DataFrame,
    fills: pd.DataFrame,
    *,
    target_type: Target,
    horizon: Duration,
    fill_rule: FillRule = "first",
    quotes: pd.DataFrame | None = None,
    markout_horizon: Duration | None = None,
    max_quote_age: Duration | None = None,
) -> ExecutionPanel:
    """Build a single-target external panel from observed order outcomes.

    Orders require order_id, entity, submitted_at, side (buy or sell),
    quantity and an observation end. observed_until means the last instant
    with complete order coverage. terminal_at or cancelled_at marks the
    irreversible end of an order and can supply that end by itself.
    Fills require order_id, filled_at, quantity and price. Distinct fill_id
    values disambiguate otherwise identical prints. All times must share
    timezone awareness. Zoned observations are normalized to UTC.

    horizon limits the wait after submission. The first rule combines
    prints at the first fill instant. The complete rule waits for full
    size and uses the order VWAP. fill_probability labels actual fills
    under the observed cancellation policy. A known cancellation is a
    negative, while shorter administrative coverage yields an exclusion.
    time_to_fill reports seconds through the fill or censor, plus event.

    Quotes require entity, observed_at, bid and ask. Bid and ask sizes
    are optional as a pair (bid_size and ask_size). Decision features use
    the last quote strictly before submission. A mark needs a separate
    markout_horizon after the selected fill. Use the first quote at or
    after that instant and record its actual time as label_end_date.
    max_quote_age limits both backward age and forward delay. Unfilled
    orders never receive a mark. future_markout is the side-signed decimal
    return from fill VWAP to post-fill mid. adverse_selection is the
    opposite-signed mid return from just before the fill. A positive value
    is unfavorable. No fees enter either quantity.
    """
    if target_type not in ("time_to_fill", "fill_probability", *_MARKS):
        raise ValidationError(f"Unknown execution target_type {target_type!r}.")
    if fill_rule not in ("first", "complete"):
        raise ValidationError("fill_rule must be 'first' or 'complete'.")
    marks = target_type in _MARKS
    if marks and (quotes is None or markout_horizon is None):
        raise ValidationError("Execution marks need quotes and markout_horizon.")
    if not marks and markout_horizon is not None:
        raise ValidationError("markout_horizon applies only to markout targets.")
    if (quotes is None) != (max_quote_age is None):
        raise ValidationError("Supply quotes and max_quote_age together.")
    wait = _duration(horizon, "horizon")
    delay = _duration(markout_horizon, "markout_horizon") if marks else None
    age = _duration(max_quote_age, "max_quote_age") if quotes is not None else None
    _require(orders, "orders", "order_id", "entity", "submitted_at", "side", "quantity")
    _require(fills, "fills", "order_id", "filled_at", "quantity", "price")
    if orders.empty:
        raise ValidationError("No orders supplied.")
    ids = _identifiers(orders, "order_id")
    if pd.Index(ids).has_duplicates:
        raise ValidationError("order_id must be unique.")
    entities = _identifiers(orders, "entity")
    quantity = _positive(orders, "quantity")
    direction = orders["side"].map({"buy": 1.0, "sell": -1.0})
    if direction.isna().any():
        raise ValidationError("Every side must be 'buy' or 'sell'.")
    clock = _Clock()
    start = clock.read(orders, "submitted_at")
    if pd.MultiIndex.from_arrays([entities, start]).has_duplicates:
        raise ValidationError(
            "A panel needs one order per entity and submission instant."
        )
    stop, terminal, cancelled = _endpoints(orders, clock, start)
    deadline = _later(start, wait)
    filled, prices = _executions(
        fills, orders, ids, start, quantity, stop, cancelled, clock, fill_rule
    )
    event = (filled != _NAT) & (filled <= deadline)
    censored = ~event & (stop < deadline) & (terminal == _NAT)
    keep = np.ones(len(ids), dtype=bool)
    if marks:
        keep = event
    elif target_type == "fill_probability":
        keep = ~censored
    if not keep.any():
        raise ValidationError(
            "No eligible outcomes. Check observation coverage and fill_rule."
        )
    excluded = pd.DataFrame(
        {
            "order_id": orders["order_id"].to_numpy()[~keep],
            "reason": np.where(censored[~keep], "administrative_censor", "unfilled"),
        }
    )
    ends = np.where(event, filled, np.minimum(stop, deadline))[keep]
    side = direction.to_numpy(dtype=float)[keep]
    features = {"side": side, "order_quantity": quantity[keep]}
    if "limit_price" in orders:
        features["limit_price"] = _positive(orders, "limit_price")[keep]
    if quotes is not None:
        book = _Book(quotes, clock, age)
        before = book.lookup(entities[keep], start[keep], "pre-decision")
        features["book_mid"] = book.mid[before]
        features["relative_spread"] = book.spread[before]
        features["quote_age_seconds"] = (start[keep] - book.times[before]) / 1e9
        if book.sizes is not None:
            bid, ask = (sizes[before] for sizes in book.sizes)
            scale = np.maximum(bid, ask)
            features["book_imbalance"] = (bid / scale - ask / scale) / (
                bid / scale + ask / scale
            )
            features["same_side_depth"] = np.where(side > 0, bid, ask)
            features["opposite_side_depth"] = np.where(side > 0, ask, bid)
    if marks:
        post = book.lookup(entities[keep], _later(ends, delay), "post-fill", post=True)
        if target_type == "future_markout":
            base = prices[keep]
            sign = side
        else:
            base = book.mid[book.lookup(entities[keep], ends, "pre-fill")]
            sign = -side
        with np.errstate(over="ignore"):
            target = sign * ((book.mid[post] - base) / base)
        if not np.isfinite(target).all():
            raise ValidationError(
                "Execution return overflowed. Check quote and fill units."
            )
        ends = book.times[post]
    elif target_type == "fill_probability":
        target = event[keep].astype(float)
    else:
        target = (ends - start[keep]) / 1e9
    panel = pd.DataFrame(
        {
            "date": clock.dates(start[keep]),
            "entity": entities[keep],
            **features,
            "target": target,
            "label_end_date": clock.dates(ends),
        }
    )
    if target_type == "time_to_fill":
        panel["event"] = event[keep].astype(int)
    panel = panel.sort_values(["date", "entity"])
    return ExecutionPanel(
        panel=panel.reset_index(drop=True),
        feature_columns=tuple(features),
        order_ids=tuple(orders["order_id"].to_numpy()[keep][panel.index]),
        excluded=excluded,
        target_type=target_type,
        fill_rule=fill_rule,
        horizon=pd.Timedelta(wait, unit="ns"),
        markout_horizon=pd.Timedelta(delay, unit="ns") if marks else None,
        max_quote_age=pd.Timedelta(age, unit="ns") if quotes is not None else None,
    )


__all__ = ["ExecutionPanel", "build_execution_panel"]
