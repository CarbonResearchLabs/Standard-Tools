"""Historical breadth, sector rotation and post-earnings return paths."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from ._bars import (
    _align,
    _check_size,
    _cutoff,
    _threshold,
    _values,
    _wide,
)
from .event_study import event_study
from .price_factors import _rolling_compound, _validate_returns

__all__ = [
    "analyze_earnings_drift",
    "analyze_market_breadth",
    "measure_sector_rotation",
]


def _size(value: int, name: str, low: int, high: int) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not low <= value <= high
    ):
        raise ValidationError(f"{name} needs a whole number from {low} to {high}.")


def _eligibility(frame: pd.DataFrame, eligibility: pd.DataFrame | None) -> pd.DataFrame:
    if eligibility is None:
        return pd.DataFrame(True, index=frame.index, columns=frame.columns)
    mask = _wide(eligibility, frame.index[-1])
    if not mask.columns.intersection(frame.columns).size:
        raise ValidationError("Eligibility panel shares 0 tickers with the input.")
    if not mask.index.intersection(frame.index).size:
        raise ValidationError("Eligibility panel shares 0 dates with the input.")
    if not (mask.isna() | mask.isin([0, 1])).all().all():
        raise ValidationError("Eligibility must hold binary 0 or 1 values.")
    return mask.reindex_like(frame).eq(1).fillna(False)


def _fraction(count: pd.Series, population: pd.Series) -> pd.Series:
    return count / population.where(population > 0)


def analyze_market_breadth(
    prices: pd.DataFrame,
    *,
    eligibility: pd.DataFrame | None = None,
    trend_window: int = 50,
    high_window: int = 252,
    thrust_window: int = 10,
    thrust_low: float = 0.4,
    thrust_high: float = 0.615,
    calendar: str | None = None,
    as_of: str | None = None,
) -> pd.DataFrame:
    """Breadth after each close on a stacked OHLCV panel or wide prices.

    Count signs on adjacent closes, trend on complete moving averages,
    and breakouts strictly beyond all preceding high_window closes. A
    decision-time filter controls today's cross-section. Each statistic
    has its own population. Missing observations break rolling windows.

    The breadth oscillator is an exponential average of advances divided
    by advances plus declines. A thrust crosses the upper threshold after
    reaching the lower one in the previous thrust_window sessions. A day
    without directional moves resets the oscillator and its history.
    """
    _size(trend_window, "trend_window", 2, 5000)
    _size(high_window, "high_window", 2, 5000)
    _size(thrust_window, "thrust_window", 2, 5000)
    _threshold("thrust_low", thrust_low, fraction=True)
    _threshold("thrust_high", thrust_high, fraction=True)
    if thrust_low >= thrust_high:
        raise ValidationError("Require 0 <= thrust_low < thrust_high <= 1.")
    if not isinstance(prices, pd.DataFrame):
        raise ValidationError("Supply a daily price panel with at least 1 security.")
    stacked = "entity" in {str(c).lower() for c in prices}
    if not stacked and {"close", "volume"}.issubset({str(c).lower() for c in prices}):
        raise ValidationError("Use fetch_ohlcv_panel to identify at least 1 entity.")
    frame, _ = _align(
        prices, None if stacked else prices, None, calendar, _cutoff(as_of)
    )
    close = pd.DataFrame(
        _values(frame, "Close"), index=frame.index, columns=frame.columns
    )
    live = _eligibility(close, eligibility) & close.notna()
    move = close.diff().where(live)
    counted = move.count(axis=1)
    up = move.gt(0).sum(axis=1)
    down = move.lt(0).sum(axis=1)
    trend = close.rolling(trend_window).mean().where(live)
    previous = close.shift().rolling(high_window)
    highs, lows = previous.max().where(live), previous.min().where(live)
    directional = _fraction(up, up + down)
    segments = directional.isna().cumsum()
    oscillator = directional.groupby(segments).transform(
        lambda block: block.ewm(
            span=thrust_window, adjust=False, min_periods=thrust_window
        ).mean()
    )
    prior_low = oscillator.groupby(segments).transform(
        lambda block: block.shift().rolling(thrust_window, min_periods=1).min()
    )
    crossed = oscillator.ge(thrust_high) & oscillator.shift().lt(thrust_high)
    return pd.DataFrame(
        {
            "observed": live.sum(axis=1),
            "return_count": counted,
            "advancers": up,
            "decliners": down,
            "unchanged": counted - up - down,
            "advance_fraction": _fraction(up, counted),
            "advance_decline_line": (up - down).cumsum().where(counted > 0),
            "trend_count": trend.count(axis=1),
            "above_trend_fraction": _fraction(
                close.gt(trend).sum(axis=1), trend.count(axis=1)
            ),
            "breakout_count": highs.count(axis=1),
            "new_highs": close.gt(highs).sum(axis=1),
            "new_lows": close.lt(lows).sum(axis=1),
            "oscillator": oscillator,
            "thrust": crossed & prior_low.le(thrust_low),
        }
    )


def _sectors(
    frame: pd.DataFrame,
    groups: Mapping[str, str] | None,
    history: Sequence[Mapping[str, Any]] | None,
) -> tuple[np.ndarray, list[str]]:
    """Per-session industry codes. -1 means no known assignment."""
    if (groups is None) == (history is None):
        raise ValidationError("Provide exactly 1 of groups or sector_history.")
    changes = defaultdict(list)
    sectors = set()
    if groups is not None:
        if not isinstance(groups, Mapping) or not groups:
            raise ValidationError("groups needs at least 1 ticker-to-sector label.")
        history = [
            {"entity": entity, "sector": sector} for entity, sector in groups.items()
        ]
    if not history:
        raise ValidationError("sector_history needs at least 1 classification.")
    seen = set()
    for item in history:
        if not isinstance(item, Mapping):
            raise ValidationError("Each sector_history item requires 1 entity.")
        entity, sector = item.get("entity"), item.get("sector")
        if not isinstance(entity, str) or not entity.strip() or "sector" not in item:
            raise ValidationError("Each classification needs 1 entity and sector.")
        if sector is not None and (not isinstance(sector, str) or not sector.strip()):
            raise ValidationError("Specify a nonempty sector or null for a removal.")
        if groups is None:
            effective = _cutoff(item.get("effective_date"))
            available = _cutoff(item.get("available_date"))
            if effective is None or available is None:
                raise ValidationError(
                    "Each classification needs effective_date and available_date."
                )
            key = (entity, effective, available)
            if key in seen:
                raise ValidationError(
                    f"Duplicate sector_history record for {entity} at {available.date()}."
                )
            seen.add(key)
            if available >= frame.index[-1] or effective > frame.index[-1]:
                continue
            when = max(effective, available + pd.Timedelta(days=1))
        else:
            when = effective = available = frame.index[0]
        if entity not in frame.columns:
            continue
        changes[entity].append((when, effective, available, sector))
        if sector is not None:
            sectors.add(sector)
    if not sectors:
        raise ValidationError(
            "No known sector overlaps the returns panel. Supply at least 1 matching assignment."
        )
    labels = sorted(sectors)
    _check_size(len(frame), len(labels))
    codes = np.full(frame.shape, -1, dtype=np.int32)
    identifiers = {label: i for i, label in enumerate(labels)}
    for entity, records in changes.items():
        latest = None
        starts, values = [], [-1]
        for when, effective, _, sector in sorted(records):
            if latest is not None and effective < latest:
                continue
            latest = effective
            starts.append(when)
            values.append(identifiers.get(sector, -1))
        idx = (
            pd.DatetimeIndex(starts)
            .as_unit("ns")
            .searchsorted(frame.index, side="right")
        )
        codes[:, frame.columns.get_loc(entity)] = np.asarray(values, dtype=np.int32)[
            idx
        ]
    return codes, labels


def _daily(returns: pd.DataFrame, as_of: str | None) -> pd.DataFrame:
    frame = _wide(returns, _cutoff(as_of))
    _check_size(len(frame), len(frame.columns))
    return _validate_returns(frame)


def measure_sector_rotation(
    returns: pd.DataFrame,
    *,
    groups: Mapping[str, str] | None = None,
    sector_history: Sequence[Mapping[str, Any]] | None = None,
    eligibility: pd.DataFrame | None = None,
    benchmark: str | None = None,
    window: int = 20,
    min_members: int = 2,
    as_of: str | None = None,
) -> pd.DataFrame:
    """Daily sector leadership and compounded excess returns over complete windows.

    Each return uses the sector effective at that open, restricted to changes
    published by the prior calendar day. An eligibility mask takes effect
    on the next return. A static groups map applies to the whole history.
    The default benchmark is the equal-weighted mapped, eligible universe.
    """
    _size(window, "window", 2, 5000)
    _size(min_members, "min_members", 1, 100000)
    frame = _daily(returns, as_of)
    market = None
    if benchmark is not None:
        if benchmark not in frame:
            raise ValidationError(f"benchmark {benchmark!r} is missing from returns.")
        market = frame.pop(benchmark)
    codes, labels = _sectors(frame, groups, sector_history)
    allowed = _eligibility(frame, eligibility)
    if eligibility is not None:
        allowed = allowed.shift(fill_value=False)
    values = frame.to_numpy()
    valid = (codes >= 0) & allowed.to_numpy(dtype=bool) & np.isfinite(values)
    rows, cols = np.nonzero(valid)
    n = len(labels)
    cells = rows * n + codes[rows, cols]

    def grouped(weights=None):
        return np.bincount(cells, weights=weights, minlength=len(frame) * n).reshape(
            -1, n
        )

    counts = grouped()
    available = counts >= min_members
    contributions = values[rows, cols]
    totals = grouped(contributions)

    def averages(block):
        return np.divide(
            block, counts, where=available, out=np.full(counts.shape, np.nan)
        )

    daily = averages(totals)
    breadth = averages(grouped(contributions > 0))
    if market is None:
        market = frame.where(valid).mean(axis=1)
    compounded = _rolling_compound(daily, window, window)
    benchmark_returns = _rolling_compound(market.to_numpy()[:, None], window, window)
    excess = pd.DataFrame(
        compounded - benchmark_returns, index=frame.index, columns=labels
    )
    if np.isinf(excess.to_numpy()).any():
        raise ValidationError(
            "Non-finite compounded returns. Check simple daily return units."
        )
    ranks = excess.rank(axis=1, ascending=False, method="average")
    leader = ranks.eq(1)
    # Missing or tied leadership has no unique predecessor.
    previous = leader.shift(fill_value=False)
    changed = leader & ~previous
    changed.loc[~previous.any(axis=1)] = False
    out = pd.DataFrame(
        {
            "sector": pd.Index(labels).take(np.tile(np.arange(n), len(frame))),
            "members": counts.ravel(),
            "daily_return": daily.ravel(),
            "advance_fraction": breadth.ravel(),
            "window_return": compounded.ravel(),
            "benchmark_return": np.repeat(benchmark_returns[:, 0], n),
            "excess_return": excess.to_numpy().ravel(),
            "rank": ranks.to_numpy().ravel(),
            "rank_change": (ranks.shift() - ranks).to_numpy().ravel(),
            "leader": leader.to_numpy().ravel(),
            "new_leader": changed.to_numpy().ravel(),
        },
        index=frame.index.repeat(n),
    )
    if sector_history is not None:
        # Classifications become visible when they are first in force, even
        # if a constituent lacks a return. Keep zero-member rows after that
        # to distinguish an empty sector from one not yet known. The last
        # slot collects code -1 (a missing classification).
        first = np.full(n + 1, len(frame), dtype=np.intp)
        sessions = np.arange(len(frame))[:, None]
        np.minimum.at(first, codes, sessions)
        if first[:-1].min() == len(frame):
            raise ValidationError(
                "No sector is in force. Supply at least 1 active classification."
            )
        if first[:-1].any():
            out = out.loc[(sessions >= first[:-1]).ravel()]
    return out


def analyze_earnings_drift(
    returns: pd.DataFrame,
    events: Sequence[Mapping[str, Any]],
    *,
    benchmark: str | None = None,
    model: str = "market_adjusted",
    horizons: Sequence[int] = (1, 5, 20),
    neutral_band: float = 0.0,
    min_estimation: int = 20,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Separate announcement-day abnormal return from subsequent drift.

    Supply first-reported EPS less the consensus observed before disclosure.
    'before_open' can affect that day's return. 'after_close' and 'unknown'
    wait until the first trading day strictly after the announcement date.
    Post-event CAR starts at session +1. Every horizon uses the same events
    with complete paths through the longest horizon.
    """
    frame = _daily(returns, as_of)
    if not isinstance(events, Sequence) or not 1 <= len(events) <= 5000:
        raise ValidationError("Provide 1 to 5000 earnings events.")
    if not isinstance(horizons, Sequence) or not 1 <= len(horizons) <= 12:
        raise ValidationError("Provide 1 to 12 distinct drift horizons.")
    for horizon in horizons:
        _size(horizon, "horizon", 1, 252)
    if len(set(horizons)) != len(horizons):
        raise ValidationError("Use 1 occurrence of each drift horizon.")
    _size(min_estimation, "min_estimation", 3, 250)
    _threshold("neutral_band", neutral_band)
    proposals = {}
    for item in events:
        if not isinstance(item, Mapping):
            raise ValidationError(
                "Each earnings event needs 1 ticker, date and surprise."
            )
        ticker = item.get("ticker")
        timing = item.get("timing", "unknown")
        surprise = item.get("surprise")
        stamp = _cutoff(item.get("date"))
        if not isinstance(ticker, str) or not ticker.strip() or stamp is None:
            raise ValidationError(
                "Each earnings event needs 1 ticker and a YYYY-MM-DD date."
            )
        if timing not in ("before_open", "after_close", "unknown"):
            raise ValidationError("timing must be before_open, after_close or unknown.")
        if (
            isinstance(surprise, bool)
            or not isinstance(surprise, Real)
            or not np.isfinite(surprise)
        ):
            raise ValidationError(
                "Each event needs 1 finite first-reported EPS surprise."
            )
        start = stamp if timing == "before_open" else stamp + pd.Timedelta(days=1)
        key = (ticker, str(start.date()))
        if key in proposals:
            raise ValidationError(
                f"Repeated earnings event for {ticker!r} at {start.date()}."
            )
        proposals[key] = (stamp, timing, float(surprise))
    result = event_study(
        frame,
        list(proposals),
        benchmark=benchmark,
        model=model,
        estimation_window=(-250, -1),
        event_window=(0, max(horizons)),
        min_estimation=min_estimation,
        include_paths=True,
    )
    rows = []
    for event in result["per_event"]:
        stamp, timing, surprise = proposals[event["ticker"], event["date"]]
        path = event["abnormal_returns"]
        drift = np.cumsum(path[1:])
        bucket = (
            "positive"
            if surprise > neutral_band
            else "negative" if surprise < -neutral_band else "inline"
        )
        day0 = pd.Timestamp(event["day0"])
        rows.append(
            {
                "day0": day0,
                "entity": event["ticker"],
                "announcement_date": stamp,
                "timing": timing,
                "surprise": surprise,
                "bucket": bucket,
                "reaction": path[0],
                "window_end": frame.index[frame.index.get_loc(day0) + max(horizons)],
                **{f"post_car_{h}": float(drift[h - 1]) for h in sorted(horizons)},
            }
        )
    if not rows:
        raise ValidationError(
            f"0 of {len(events)} earnings events qualified through session +{max(horizons)}. "
            f"First reason: {result['skipped'][0]['reason']}. Supply more history or shorter horizons."
        )
    panel = pd.DataFrame(rows).sort_values(["day0", "entity"]).set_index("day0")
    skipped = [
        {**record, "date": str(proposals[record["ticker"], record["date"]][0].date())}
        for record in result["skipped"]
    ]
    warnings = list(result["warnings"])
    if any(timing == "unknown" for _, timing, _ in proposals.values()):
        warnings.append(
            "Unknown announcement timing advances to the next session and can miss a same-day reaction."
        )
    warnings.append(
        "The paths are realized outcomes through window_end. Never use them as announcement-day predictors."
    )
    return {"events": panel, "skipped": skipped, "warnings": warnings}
