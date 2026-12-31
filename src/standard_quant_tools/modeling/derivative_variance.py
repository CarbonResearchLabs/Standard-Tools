"""Maturity-matched option and underlying variance on supplied observations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from standard_quant_tools.analysis.derivatives import MAX_VOLATILITY
from standard_quant_tools.analysis.options import implied_volatility
from standard_quant_tools.error import ValidationError

_QUOTE_TIMES = ("quote_time", "available_time", "expiry_time")
_PRICE_INPUTS = (
    "bid",
    "ask",
    "strike",
    "option_type",
    "risk_free_rate",
    "dividend_yield",
)
_IV_BOUNDS = ("bid_iv", "ask_iv")


def _required(frame: pd.DataFrame, columns, name: str) -> None:
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValidationError(f"{name} must be a DataFrame with unique columns.")
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValidationError(f"{name} is missing columns {missing}.")


def _utc(values, name: str) -> pd.DatetimeIndex:
    """Require explicit zones rather than interpreting a local close as UTC."""
    try:
        if isinstance(getattr(values, "dtype", None), pd.DatetimeTZDtype):
            stamps = pd.DatetimeIndex(values).tz_convert("UTC")
        else:
            parsed = [pd.Timestamp(value) for value in values]
            if any(pd.isna(t) or t.tzinfo is None for t in parsed):
                raise ValueError("every timestamp must have a timezone")
            stamps = pd.DatetimeIndex([t.tz_convert("UTC") for t in parsed], tz="UTC")
        if stamps.hasnans:
            raise ValueError("missing timestamp")
        return stamps.as_unit("ns")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(
            f"{name} requires timezone-aware instants: {exc}"
        ) from exc


def _numbers(frame: pd.DataFrame, name: str, *, positive: bool = False) -> None:
    values = frame[name]
    if (
        pd.api.types.is_bool_dtype(values)
        or pd.api.types.is_complex_dtype(values)
        or pd.api.types.is_datetime64_any_dtype(values)
        or pd.api.types.is_timedelta64_dtype(values)
        or (
            pd.api.types.is_object_dtype(values)
            and any(isinstance(v, (bool, np.bool_, complex)) for v in values)
        )
    ):
        raise ValidationError(f"{name} must contain real numbers.")
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    if not np.isfinite(numbers).all() or (positive and (numbers <= 0).any()):
        detail = "positive finite" if positive else "finite"
        raise ValidationError(f"{name} must contain {detail} numbers.")
    frame[name] = numbers


def _prepare(data: pd.DataFrame, *, quotes: bool) -> pd.DataFrame:
    times = _QUOTE_TIMES if quotes else ("observation_time", "available_time")
    what = "quotes" if quotes else "observations"
    _required(data, ("entity", *times), what)
    frame = data.reset_index(drop=True).copy()
    for name in times:
        frame[name] = _utc(frame[name], f"{what}.{name}")
    if (frame.available_time < frame[times[0]]).any():
        raise ValidationError(f"{what}.available_time cannot precede {times[0]}.")
    keys = ["entity", times[0]]
    if quotes:
        keys.append("expiry_time")
        if "contract_id" in frame:
            keys.append("contract_id")
    for column in ("entity", "contract_id") if quotes else ("entity",):
        if column in frame and not all(
            isinstance(v, str) and v.strip() for v in frame[column]
        ):
            raise ValidationError(f"{what}.{column} must contain nonempty strings.")
    if frame.duplicated(keys).any():
        raise ValidationError(
            f"{what} contains duplicate keys {keys}. Supply one observation per "
            "instant and distinct contract_id values for simultaneous options."
        )
    if not quotes:
        _required(frame, ["price"], what)
        _numbers(frame, "price", positive=True)
        return frame
    if (frame.expiry_time <= frame.quote_time).any():
        raise ValidationError("expiry_time must be strictly after quote_time.")
    if "implied_volatility" in frame:
        if "bid" in frame or "ask" in frame:
            raise ValidationError(
                "Supply either option bid/ask prices or implied_volatility with optional bid_iv and ask_iv."
            )
        _numbers(frame, "implied_volatility", positive=True)
        if (frame.implied_volatility > MAX_VOLATILITY).any():
            raise ValidationError(
                "implied_volatility exceeds the supported range. Supply annual decimal volatility."
            )
        if set(_IV_BOUNDS).intersection(frame):
            _required(frame, _IV_BOUNDS, what)
            for name in _IV_BOUNDS:
                _numbers(frame, name)
            if (
                (frame.bid_iv < 0)
                | (frame.bid_iv > frame.implied_volatility)
                | (frame.ask_iv < frame.implied_volatility)
                | (frame.ask_iv > MAX_VOLATILITY)
            ).any():
                raise ValidationError(
                    "Require 0 <= bid_iv <= implied_volatility <= ask_iv within the supported range."
                )
    else:
        _required(frame, _PRICE_INPUTS, what)
        if set(_IV_BOUNDS).intersection(frame):
            raise ValidationError(
                "Use bid_iv and ask_iv only with supplied implied_volatility."
            )
        for name in ("bid", "ask", "strike"):
            _numbers(frame, name, positive=True)
        for name in ("risk_free_rate", "dividend_yield"):
            _numbers(frame, name)
        if (frame.bid > frame.ask).any():
            raise ValidationError("Option bid must not exceed ask.")
        if not frame.option_type.isin(["call", "put"]).all():
            raise ValidationError("option_type must be 'call' or 'put'.")
    return frame


def _volatilities(quote, spot: float, years: float) -> tuple[float, float, float]:
    if hasattr(quote, "implied_volatility"):
        return (
            quote.implied_volatility,
            getattr(quote, "bid_iv", np.nan),
            getattr(quote, "ask_iv", np.nan),
        )
    prices = [quote.bid + (quote.ask - quote.bid) / 2, quote.bid, quote.ask]
    vols = []
    for price in prices:
        result = implied_volatility(
            price,
            spot,
            quote.strike,
            years,
            quote.risk_free_rate,
            option_type=quote.option_type,
            dividend_yield=quote.dividend_yield,
        )
        if not result["converged"] or result["at_bound"]:
            raise ValidationError(
                f"{quote.entity} at {quote.quote_time}: option price {price} "
                "does not identify a converged interior implied volatility."
            )
        vols.append(result["implied_volatility"])
    return vols[0], vols[1], vols[2]


def _path(grid: pd.DatetimeIndex, tape: pd.DataFrame, start: int, stop: int) -> dict:
    """One complete sequence of actual scheduled marks, inclusive at both ends."""
    path = tape.iloc[start : stop + 1]
    prices = path.price.to_numpy(dtype=float)
    observed = int(np.isfinite(prices).sum())
    result = {
        "status": "ok",
        "expected_observations": len(path),
        "observed_observations": observed,
        "entry_price": np.nan,
        "label_available_time": pd.NaT,
        "realized_total_variance": np.nan,
    }
    if not np.isfinite(prices[0]):
        result["status"] = "missing_entry"
    elif path.available_time.iloc[0] > grid[start]:
        result["status"] = "entry_unavailable"
    else:
        result["entry_price"] = prices[0]
        if not np.isfinite(prices[-1]):
            result["status"] = "missing_expiry"
        elif observed != len(path):
            result["status"] = "missing_interior"
        else:
            log_returns = np.diff(np.log(prices))
            result["realized_total_variance"] = float(log_returns @ log_returns)
            result["label_available_time"] = path.available_time.max()
    return result


def implied_realized_variance_panel(
    quotes: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    observation_grid: Sequence | Mapping[str, Sequence],
    year_days: float = 365.0,
    as_of: Any = None,
) -> dict[str, Any]:
    """Compare annualized option IV squared to realized variance over its exact life.

    Every timestamp must include a timezone. Quotes require entity, quote_time,
    available_time, expiry_time and either annual decimal implied_volatility
    (0.20 means 20%, with optional bid_iv and ask_iv) or a European option's
    bid, ask, strike, option_type, risk_free_rate and dividend_yield. Rates
    and yields are continuously compounded annual decimals. Price inputs use
    the existing Black-Scholes-Merton solver on bid, midpoint and ask.
    Use distinct contract_id strings for several options sharing a window.

    Underlying observations require entity, observation_time, available_time
    and a positive price on a consistent basis. Supply one strictly increasing
    observation_grid or a per-entity mapping of grids. The caller supplies
    the intended sampling schedule including exact entry and expiry, allowing
    holidays and early closes. Extra prints are ignored. Gaps are never
    filled. An as_of cutoff includes only data then available.

    Entry is at quote_time and requires both marks to be available then.
    Later observations can be reported late. label_available_time is the
    latest publication in the path, the earliest this outcome can be used.
    Total realized variance is the sum of squared log increments without
    centering. Divide by actual elapsed seconds / (year_days * 86400) for
    annualized variance. Annual implied variance is IV squared. The signed
    difference is implied minus realized, in decimal returns squared per year.

    Returns a panel in input quote order plus descriptive coverage diagnostics.
    A single contract's IV is strike-specific. Overlapping windows and several
    contracts sharing a path provide dependent comparisons.
    """
    if (
        isinstance(year_days, (bool, np.bool_))
        or not isinstance(year_days, Real)
        or not 1 <= year_days <= 366
    ):
        raise ValidationError("year_days must be a real day count from 1 through 366.")
    rows = _prepare(quotes, quotes=True)
    marks = _prepare(observations, quotes=False)
    cutoff = _utc([as_of], "as_of")[0] if as_of is not None else None
    if cutoff is not None:
        rows = rows.loc[rows.available_time <= cutoff]
        marks = marks.loc[marks.available_time <= cutoff]

    grids = {}
    tapes = {}
    by_entity = {
        key: g.set_index("observation_time")
        for key, g in marks.groupby("entity", sort=False)
    }
    empty = marks.iloc[:0].set_index("observation_time")
    shared_grid = (
        None
        if isinstance(observation_grid, Mapping)
        else _utc(observation_grid, "observation_grid")
    )
    for entity in rows.entity.unique():
        if isinstance(observation_grid, Mapping):
            if entity not in observation_grid:
                raise ValidationError(f"No observation_grid supplied for {entity!r}.")
            grid = _utc(observation_grid[entity], "observation_grid")
        else:
            grid = shared_grid
        if len(grid) < 2 or not grid.is_monotonic_increasing or not grid.is_unique:
            raise ValidationError(
                "observation_grid must contain at least two strictly increasing instants."
            )
        grids[entity] = grid
        tapes[entity] = by_entity.get(entity, empty).reindex(grid)

    windows = {}
    results = []
    identifiers = ["entity", *_QUOTE_TIMES]
    if "contract_id" in rows:
        identifiers.append("contract_id")
    for q in rows.itertuples(index=False):
        grid = grids[q.entity]
        start, stop = grid.get_indexer([q.quote_time, q.expiry_time])
        if start < 0 or stop < 0:
            raise ValidationError(
                f"{q.entity}: observation_grid must include both quote_time and expiry_time exactly."
            )
        years = (q.expiry_time.value - q.quote_time.value) / (
            float(year_days) * 86_400_000_000_000
        )
        key = (q.entity, start, stop)
        if key not in windows:
            windows[key] = _path(grid, tapes[q.entity], start, stop)
        result = {name: getattr(q, name) for name in identifiers}
        result.update(windows[key])
        if q.available_time > q.quote_time:
            result.update(
                status="quote_unavailable",
                realized_total_variance=np.nan,
                label_available_time=pd.NaT,
            )
        elif (
            cutoff is not None
            and q.expiry_time > cutoff
            and result["status"] == "missing_expiry"
        ):
            result["status"] = "pending"
        iv, bid_iv, ask_iv = np.nan, np.nan, np.nan
        if (
            np.isfinite(result["entry_price"])
            and result["status"] != "quote_unavailable"
        ):
            iv, bid_iv, ask_iv = _volatilities(q, result["entry_price"], years)
        result.update(
            year_fraction=years,
            implied_volatility=iv,
            implied_variance=iv**2,
            bid_implied_variance=bid_iv**2,
            ask_implied_variance=ask_iv**2,
            implied_total_variance=iv**2 * years,
            realized_variance=result["realized_total_variance"] / years,
        )
        result["variance_spread"] = (
            result["implied_variance"] - result["realized_variance"]
        )
        result["bid_variance_spread"] = bid_iv**2 - result["realized_variance"]
        result["ask_variance_spread"] = ask_iv**2 - result["realized_variance"]
        results.append(result)

    columns = [
        *identifiers,
        "status",
        "expected_observations",
        "observed_observations",
        "entry_price",
        "label_available_time",
        "year_fraction",
        "implied_volatility",
        "implied_variance",
        "bid_implied_variance",
        "ask_implied_variance",
        "implied_total_variance",
        "realized_total_variance",
        "realized_variance",
        "variance_spread",
        "bid_variance_spread",
        "ask_variance_spread",
    ]
    panel = pd.DataFrame(results, columns=columns)
    for name in (*_QUOTE_TIMES, "label_available_time"):
        panel[name] = pd.to_datetime(panel[name], utc=True)
    complete = panel.loc[panel.status == "ok"]
    return {
        "panel": panel,
        "diagnostics": {
            "input_quotes": len(quotes),
            "as_of": cutoff.isoformat() if cutoff is not None else None,
            "available_quotes": len(panel),
            "complete_quotes": len(complete),
            "distinct_complete_windows": len(
                complete.drop_duplicates(["entity", "quote_time", "expiry_time"])
            ),
            "status_counts": {
                str(k): int(v) for k, v in panel.status.value_counts().items()
            },
            "iv_source": (
                "supplied"
                if "implied_volatility" in quotes
                else "European BSM midpoint"
            ),
            "year_days": float(year_days),
            "variance_units": "squared decimal log returns per year",
            "total_variance_units": "squared decimal log returns over the matched interval",
            "mean_quote_variance_spread": (
                float(complete.variance_spread.mean()) if len(complete) else None
            ),
            "weighting": "One comparison per complete quote. Contracts sharing underlying windows reuse their realized path.",
        },
    }


__all__ = ["implied_realized_variance_panel"]
