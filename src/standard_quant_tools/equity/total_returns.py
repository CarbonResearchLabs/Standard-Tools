"""Close-to-close shareholder returns from explicit ex-date actions."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from standard_quant_tools.data.adjustment import return_basis_of, split_adjusted_of
from standard_quant_tools.data.metadata import TOTAL_RETURN, UNKNOWN_RETURN_BASIS
from standard_quant_tools.error import ValidationError

from ._bars import _align, _cutoff, _values

PriceBasis = Literal["raw", "split_adjusted"]
DividendBasis = Literal["ex_date", "split_adjusted"]


def _cash_and_shares(
    events: Mapping[str, Any], symbol: str
) -> dict[pd.Timestamp, dict[str, float]]:
    """A split and a dividend may coincide. Repeated same-type events are ambiguous."""
    result: dict[pd.Timestamp, dict[str, float]] = {}
    for kind, field in (("splits", "ratio"), ("dividends", "amount")):
        rows = events.get(kind, [])
        if not isinstance(rows, (list, tuple)):
            raise ValidationError(f"{symbol} {kind} must be an array.")
        for entry in rows:
            if not isinstance(entry, Mapping) or not isinstance(entry.get("date"), str):
                raise ValidationError(f"{symbol} {kind} need an ex-date in YYYY-MM-DD.")
            day = _cutoff(entry["date"])
            try:
                if isinstance(entry.get(field), bool):
                    raise ValueError
                value = float(entry[field])
            except (TypeError, ValueError, OverflowError, KeyError) as exc:
                raise ValidationError(
                    f"{symbol} {kind} requires a numeric {field}."
                ) from exc
            if (
                not math.isfinite(value)
                or value < 0
                or (field == "ratio" and value == 0)
            ):
                raise ValidationError(
                    f"{symbol} has an invalid {field} on {day.date()}."
                )
            terms = result.setdefault(day, {})
            if field in terms:
                raise ValidationError(f"Duplicate {kind} for {symbol} on {day.date()}.")
            terms[field] = value
    return result


def build_equity_total_returns(
    bars: pd.DataFrame,
    actions: Sequence[Mapping[str, Any]],
    *,
    price_basis: PriceBasis,
    dividend_basis: DividendBasis | None = None,
    symbol: str | None = None,
    calendar: str | None = None,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Return a wide daily panel with splits and cash recognized on the ex-date.

    Supply one corporate action result per security, including empty schedules
    for securities with no events. Dividends are per share on the ex-date,
    after any same-day split, in the same units and currency as that close.
    Declare dividend_basis="ex_date" for raw closes. For split-adjusted
    closes declare "split_adjusted" and use the same adjustment horizon.
    The units of cash cannot be inferred from a partial ledger.

    Missing closes break the series. No future factor rescales history.
    The action ledger is caller-supplied historical data, not evidence of
    when an announcement was known or of the dividend payment date.
    """
    if price_basis not in ("raw", "split_adjusted"):
        raise ValidationError("price_basis must be raw or split_adjusted.")
    if not isinstance(bars, pd.DataFrame):
        raise ValidationError("Supply one daily OHLCV panel.")
    basis = return_basis_of(bars)
    split_flag = split_adjusted_of(bars)
    if bars.attrs.get("return_basis") == "mixed":
        raise ValidationError("A mixed adjustment history needs separate panels.")
    dividend_adjusted = bars.attrs.get("dividend_adjusted")
    if basis == TOTAL_RETURN or (
        isinstance(dividend_adjusted, (bool, np.bool_)) and dividend_adjusted
    ):
        raise ValidationError(
            "Dividend-adjusted prices already include cash distributions."
        )
    if split_flag is not None and split_flag != (price_basis == "split_adjusted"):
        raise ValidationError(
            "price_basis contradicts the panel's split adjustment metadata."
        )
    if not isinstance(actions, Sequence) or not actions:
        raise ValidationError("Supply a corporate action schedule for every security.")
    schedules = {}
    warnings = []
    for group in actions:
        name = group.get("symbol") if isinstance(group, Mapping) else None
        if not isinstance(name, str) or not name.strip() or name in schedules:
            raise ValidationError("Use exactly one action schedule per symbol.")
        if set(group) - {"symbol", "dividends", "splits", "warnings"}:
            raise ValidationError(f"Unexpected keys in the action schedule for {name}.")
        schedules[name] = _cash_and_shares(group, name)
        notes = group.get("warnings", [])
        if not isinstance(notes, (tuple, list)) or not all(
            isinstance(note, str) for note in notes
        ):
            raise ValidationError(
                f"{name} action warnings must be an array of strings."
            )
        warnings.extend(f"{name}: {note}" for note in notes)
    expected = "ex_date" if price_basis == "raw" else "split_adjusted"
    if dividend_basis is not None or any(group.get("dividends") for group in actions):
        if dividend_basis != expected:
            raise ValidationError(
                f"For {price_basis} prices supply dividends on the matching basis "
                f"and declare dividend_basis='{expected}'. Yahoo amounts already "
                "reflect later splits, including those after the requested window."
            )
    close, _ = _align(bars, None, symbol, calendar, _cutoff(as_of))
    if len(close) < 2:
        raise ValidationError("Shareholder returns need at least 2 daily sessions.")
    if set(close) != set(schedules):
        raise ValidationError(
            f"Action schedules must match the panel. Missing {sorted(set(close)-set(schedules))[:5]}, "
            f"unexpected {sorted(set(schedules)-set(close))[:5]}."
        )
    prices = _values(close, "Close")
    # One contiguous divide covers every ordinary session. Actions are sparse.
    # Patch only the affected cells, with no date-by-symbol factor matrices.
    returns = np.full_like(prices, np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        np.divide(prices[1:], prices[:-1], out=returns[1:])
        returns[1:] -= 1.0
    applied_splits = dividends = skipped = outside = 0
    for j, name in enumerate(close):
        for day, terms in schedules[name].items():
            if day < close.index[0] or day > close.index[-1]:
                outside += 1
                continue
            if day not in close.index:
                raise ValidationError(
                    f"{name} action date {day.date()} has no matching session."
                )
            i = close.index.get_loc(day)
            if i == 0 or np.isnan(returns[i, j]):
                skipped += 1
                continue
            shares = terms.get("ratio", 1.0) if price_basis == "raw" else 1.0
            cash = terms.get("amount", 0.0)
            returns[i, j] = (
                shares * (float(prices[i, j]) + cash) / float(prices[i - 1, j]) - 1.0
            )
            applied_splits += int(shares != 1.0)
            dividends += int(cash != 0.0)
    if np.isinf(returns).any():
        raise ValidationError(
            "Shareholder return overflow. Check price and action units."
        )
    if not np.isfinite(returns).any():
        raise ValidationError("No pair of consecutive sessions has usable prices.")
    if split_flag is None or basis == UNKNOWN_RETURN_BASIS:
        warnings.append(
            "Incomplete price metadata. Calculation uses the declared price basis."
        )
    if skipped:
        warnings.append(
            f"{skipped} action dates lack an adjacent close. Returns remain missing."
        )
    if outside:
        warnings.append(
            f"Ignored {outside} action dates outside the observation period."
        )
    if calendar is None:
        warnings.append(
            "Using observed dates. Supply a venue calendar to detect market-wide gaps."
        )
    warnings.append(
        "Coverage and dividend units depend on the supplied schedules. Cash enters on the ex-date."
    )
    frame = pd.DataFrame(returns, index=close.index, columns=close.columns)
    frame.attrs.update(
        return_basis=TOTAL_RETURN, split_adjusted=True, dividend_adjusted=True
    )
    return dict(
        returns=frame,
        applied_splits=applied_splits,
        applied_dividends=dividends,
        skipped_action_dates=skipped,
        outside_action_dates=outside,
        warnings=warnings,
    )
