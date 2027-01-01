"""Session-aligned liquidity measures and a trailing equity universe screen.

One row of the result describes one security after one completed session.
There is no filling or interpolating. Missing bars cost coverage. Reported
zero volume contributes a genuine zero to average daily traded notional.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from standard_quant_tools._liquidity import amihud_impact
from standard_quant_tools.error import ValidationError

from ._bars import MAX_PANEL_CELLS, _align, _cutoff, _threshold, _values

_cpp_core: Any = None
try:
    from standard_quant_tools import _sqt_core as _cpp_core
except ImportError:
    pass

HAS_CPP = hasattr(_cpp_core, "rolling_equity_liquidity")

__all__ = ["equity_liquidity"]


def _sums(values: np.ndarray, window: int) -> np.ndarray:
    """Sum the current block's prefix and the previous block's suffix.

    A cumulative total minus its value a window ago loses small prints
    after an exceptionally large one. This linear-time walk never has
    expired observations in either operand, including for a partial block.
    """
    rows, names = values.shape
    if rows <= window:
        return values.cumsum(axis=0, dtype=np.float64)
    blocks, extra = divmod(rows, window)
    stop = blocks * window
    data = values[:stop].reshape(blocks, window, names)
    prefix = np.cumsum(data, axis=1, dtype=np.float64)
    suffix = np.cumsum(data[:, :0:-1], axis=1, dtype=np.float64)[:, ::-1]
    prefix[1:, :-1] += suffix[:-1]
    result = prefix.reshape(stop, names)
    if extra:
        tail = np.cumsum(values[stop:], axis=0, dtype=np.float64)
        tail += suffix[-1, :extra]
        result = np.concatenate([result, tail])
    return result


def _numpy_totals(
    close: np.ndarray, volume: np.ndarray, window: int
) -> tuple[np.ndarray, ...]:
    observed = ~np.isnan(close) & ~np.isnan(volume)
    pairs = np.zeros_like(observed)
    pairs[1:] = observed[1:] & observed[:-1]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        dollars = np.where(observed, close * volume, 0.0)
        if ((volume > 0) & observed & (dollars == 0)).any():
            raise ValidationError("equity liquidity notional underflow")
        changes = np.zeros_like(close)
        changes[1:] = np.where(pairs[1:], close[1:] / close[:-1] - 1.0, 0.0)
        if not np.isfinite(changes).all():
            raise ValidationError("equity liquidity return overflow")
        traded = pairs & (dollars > 0)
        ratios = np.where(traded, amihud_impact(changes, dollars), 0.0)
        sums = (
            _sums(dollars, window),
            _sums(ratios, window),
            _sums(observed, window),
            _sums(pairs, window),
            _sums(traded, window),
            _sums(observed & (volume == 0), window),
            _sums(pairs & (changes == 0), window),
        )
    if not np.isfinite(sums[0]).all() or not np.isfinite(sums[1]).all():
        raise ValidationError("equity liquidity rolling sum overflow")
    return sums


def _trailing_mean(total: np.ndarray, count: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(total, np.nan)
    np.divide(total, count, out=out, where=count > 0)
    out[: window - 1] = np.nan
    return out


def _screen(
    failures: dict[str, np.ndarray],
) -> tuple[np.ndarray, pd.Index]:
    """Construct each combination of failure messages once."""
    codes = np.zeros_like(next(iter(failures.values())), dtype=np.uint16)
    for bit, failed in enumerate(failures.values()):
        codes[failed] |= 1 << bit
    inverse, unique = pd.factorize(codes.ravel())
    reasons = pd.Index(
        [
            "|".join(name for i, name in enumerate(failures) if code & (1 << i))
            for code in unique
        ],
    )
    return codes == 0, reasons.take(inverse)


def equity_liquidity(
    close: pd.DataFrame,
    volume: pd.DataFrame | None = None,
    *,
    symbol: str | None = None,
    window: int = 20,
    min_coverage: float = 0.8,
    min_adv: float = 0.0,
    min_price: float = 0.0,
    max_zero_volume_fraction: float = 1.0,
    max_zero_return_fraction: float = 1.0,
    max_amihud: float | None = None,
    calendar: str | None = None,
    as_of: str | None = None,
) -> pd.DataFrame:
    """Screen equity liquidity at each daily close, including that day's bar.

    Accept two wide date-by-entity frames, or one stacked frame with Close,
    Volume, entity and a datetime index or date column. A single-name OHLCV
    frame can supply symbol instead of entity. Prices must share a quote
    currency and volume must be in shares on the same split basis.

    Each window spans sessions on the observed union of dates, or the
    named venue's calendar through as_of. Coverage counts complete bars
    over the requested width. ADV averages close times shares over observed
    sessions. A missing bar breaks the return chain. Amihud averages
    absolute decimal returns per million of current traded notional, using
    positive-volume sessions only. A return may need the close one session
    before the window. Counts record the denominator of each measure.

    Every date and entity is retained, including missing and excluded rows.
    A complete window, sufficient coverage and trading today are mandatory.
    A configured limit rejects an unavailable measurement. Reasons are
    separated by a vertical bar. An empty reason means the row is eligible.
    """
    if not isinstance(window, Integral) or isinstance(window, bool) or window < 2:
        raise ValidationError("window must be an integer of at least two sessions.")
    window = int(window)
    if window > MAX_PANEL_CELLS:
        raise ValidationError(f"window exceeds the panel limit of {MAX_PANEL_CELLS:,}.")
    _threshold("min_coverage", min_coverage, fraction=True)
    _threshold("min_adv", min_adv)
    _threshold("min_price", min_price)
    _threshold("max_zero_volume_fraction", max_zero_volume_fraction, fraction=True)
    _threshold("max_zero_return_fraction", max_zero_return_fraction, fraction=True)
    if max_amihud is not None:
        _threshold("max_amihud", max_amihud)
    prices, shares = _align(close, volume, symbol, calendar, _cutoff(as_of))
    p = _values(prices, "Close")
    v = _values(shares, "Volume")
    if HAS_CPP:
        try:
            totals = _cpp_core.rolling_equity_liquidity(p, v, window)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
    else:
        totals = _numpy_totals(p, v, window)
    dollars, ratios, observations, pairs, traded, zero_volume, unchanged = totals
    adv = _trailing_mean(dollars, observations, window)
    amihud = _trailing_mean(ratios, traded, window)
    zero_v = _trailing_mean(zero_volume, observations, window)
    zero_r = _trailing_mean(unchanged, pairs, window)
    coverage = observations / window
    available = ~np.isnan(p) & (v > 0)
    ready = np.broadcast_to(np.arange(len(p))[:, None] >= window - 1, p.shape)
    failures = {
        "insufficient_history": ~ready,
        "missing_close": np.isnan(p),
        "missing_volume": np.isnan(v),
        "zero_volume": v == 0,
        "low_coverage": ready & (coverage < min_coverage),
        "low_price": p < min_price,
        "low_adv": adv < min_adv,
        "excess_zero_volume": zero_v > max_zero_volume_fraction,
        "excess_zero_return": zero_r > max_zero_return_fraction,
    }
    if max_zero_return_fraction < 1.0:
        failures["no_adjacent_returns"] = ready & (pairs == 0)
    if max_amihud is not None:
        failures["no_amihud"] = ready & (traded == 0)
        failures["high_amihud"] = amihud > max_amihud
    eligible, reasons = _screen(failures)
    return pd.DataFrame(
        {
            "date": prices.index.repeat(len(prices.columns)),
            "entity": prices.columns.take(
                np.tile(np.arange(len(prices.columns)), len(prices))
            ),
            "close": p.ravel(),
            "dollar_volume": (p * v).ravel(),
            "adv": adv.ravel(),
            "amihud": amihud.ravel(),
            "zero_return_fraction": zero_r.ravel(),
            "zero_volume_fraction": zero_v.ravel(),
            "coverage": coverage.ravel(),
            "observed_sessions": observations.ravel().astype(np.int32),
            "return_sessions": pairs.ravel().astype(np.int32),
            "amihud_sessions": traded.ravel().astype(np.int32),
            "available": available.ravel(),
            "eligible": eligible.ravel(),
            "reasons": reasons,
        },
        copy=False,
    )
