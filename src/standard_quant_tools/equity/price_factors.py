"""
Six price-only stock-selection factors from a wide panel of daily returns:
12-1 momentum, one-month reversal, low volatility, low beta, residual
momentum and proximity to the 52-week high.

WHY THESE SIX, AND WHY ONLY FROM RETURNS. Each is a published anomaly that
needs nothing but the return history the caller already holds, so it can be
computed point-in-time without a fundamentals vendor: the score at date t
reads the returns at t and before it and nothing after. Each is signed so
that HIGHER IS MORE ATTRACTIVE in the direction the literature found, which
lets a caller rank or combine them without remembering which ones to flip.

Windows are in trading days and all end at t (row 0 of a window is the
oldest):

    momentum_12_1        prod(1 + r) - 1 over t-251 .. t-21
                         (Jegadeesh & Titman 1993; the most recent 21 days
                         are skipped, where returns reverse)
    reversal_1m          -(prod(1 + r) - 1) over t-20 .. t
    low_volatility       -std(r, ddof=1) x sqrt(252) over t-62 .. t
    low_beta             -beta,  beta = cov(r, m) / var(m) over t-251 .. t
    residual_momentum    over t-251 .. t fit r = a + beta m + e by OLS;
                         u = r - beta m over t-251 .. t-21;
                         score = sum(u) / std(u, ddof=1)
                         (Blitz, Huij & Martens 2011, one factor)
    high_52w_proximity   P_t / max(P_{t-251} .. P_t),  P = cumprod(1 + r)
                         within the window, so it is in [0, 1] and is 1 at
                         a new high (George & Hwang 2004)

RESIDUAL MOMENTUM IS A SIMPLIFICATION. Blitz, Huij & Martens regress on the
three Fama-French factors over 36 months; this regresses on one market
series over the same 252 days the score is read from. The idiosyncratic
return u keeps the fitted intercept (it is r - beta m, not r - a - beta m):
with an intercept fitted on the same 252 days the residuals sum to zero over
the window, so their sum over t-251 .. t-21 would be exactly minus their sum
over the last month, and the "momentum" would be a one-month reversal in
disguise. Keeping the intercept makes the score the stock's own drift net
of its market exposure, standardised by its own idiosyncratic volatility.

THE MARKET. `benchmark` names a column of `returns`; that column is the
market and is not scored. Without one the market is the equal-weighted mean
of every column on each date, which INCLUDES the names being scored: with
few names each stock is a large part of its own market, its beta is pulled
toward 1 and its residual toward 0. The result says so.

MISSING DATA. NaN is missing, never zero. A window value is computed only
when at least `min_coverage` of the returns it needs are present (for beta
and residual momentum, present in both the stock and the market); otherwise
it is NaN. A present window compounds the returns it has. A score needing a
missing input is NaN.

WHAT TRAVELS WITH THE RESULT. The universe is the caller's list of names,
usually today's: names that were delisted or acquired are absent, which
flatters every backtest built on these scores (survivorship). A rank across
fewer than ten names is mostly noise. Both are in `warnings` every time.

Refused, naming the argument and the value: a non-DataFrame, an empty
panel, an index that is not a sorted, unique DatetimeIndex, duplicate
columns, a non-numeric column, an infinite value or a return below -100%,
an unknown factor name, a benchmark that is not a column, a `min_coverage`
outside (0, 1], and a history shorter than the longest window requested.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from standard_quant_tools.error import ValidationError

# Optional native fast path for the four windows numpy cannot vectorize
# without changing a bit (low volatility, low beta, residual momentum, the
# 52-week high). The per-window numpy code below is the fallback, and the
# kernels reproduce its arithmetic exactly (see `_sqt_core`'s docstrings).
_cpp_core: Any = None
HAS_CPP = False
try:
    from standard_quant_tools import (
        _sqt_core as _cpp_core,  # type: ignore[attr-defined]
    )

    HAS_CPP = hasattr(_cpp_core, "rolling_residual_momentum")
except ImportError:
    pass

__all__ = ["FACTORS", "LOOKBACKS", "compute_price_factors"]

FACTORS: Tuple[str, ...] = (
    "momentum_12_1",
    "reversal_1m",
    "low_volatility",
    "low_beta",
    "residual_momentum",
    "high_52w_proximity",
)

#: Rows of returns each factor reads, ending at t.
LOOKBACKS: Dict[str, int] = {
    "momentum_12_1": 252,
    "reversal_1m": 21,
    "low_volatility": 63,
    "low_beta": 252,
    "residual_momentum": 252,
    "high_52w_proximity": 252,
}

_SKIP = 21  # days skipped at the end of the momentum formation window
_ANNUALIZE = math.sqrt(252.0)
_FEW_NAMES = 10

_SURVIVORSHIP_WARNING = (
    "The universe is the caller's list of names, usually today's: names that "
    "were delisted or acquired before today are absent, so a backtest on "
    "these scores is survivorship-biased upward."
)


# --------------------------------------------------------------------------
# Shared validation and helpers (also used by relative_strength)
# --------------------------------------------------------------------------


def _validate_returns(returns: Any) -> pd.DataFrame:
    if not isinstance(returns, pd.DataFrame):
        raise ValidationError(
            f"returns is a {type(returns).__name__}, not a pandas DataFrame: "
            "pass a wide frame of simple daily returns, dates by tickers."
        )
    if returns.shape[0] == 0 or returns.shape[1] == 0:
        raise ValidationError(
            f"returns is empty (shape {returns.shape}); pass at least one "
            "date and one ticker."
        )
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValidationError(
            f"returns.index is a {type(returns.index).__name__}, not a "
            "DatetimeIndex: index the frame by date."
        )
    if returns.index.has_duplicates:
        dupes = returns.index[returns.index.duplicated()].unique()[:3]
        raise ValidationError(
            f"returns.index repeats dates ({[str(d.date()) for d in dupes]}); "
            "each date must appear once."
        )
    if not returns.index.is_monotonic_increasing:
        raise ValidationError(
            "returns.index is not sorted ascending; call " "returns.sort_index() first."
        )
    if returns.columns.has_duplicates:
        dupes = list(returns.columns[returns.columns.duplicated()].unique()[:3])
        raise ValidationError(
            f"returns has duplicate columns {dupes}; each ticker must appear once."
        )
    bad = [c for c in returns.columns if not pd.api.types.is_numeric_dtype(returns[c])]
    if bad:
        raise ValidationError(
            f"returns columns {bad[:3]} are not numeric; pass simple returns as "
            "floats (NaN for missing)."
        )
    values = returns.to_numpy(dtype=float)
    if np.isinf(values).any():
        rows, cols = np.nonzero(np.isinf(values))
        raise ValidationError(
            f"returns has an infinite value at {returns.index[rows[0]].date()}, "
            f"{returns.columns[cols[0]]!r} ({int(len(rows))} in all); use NaN "
            "for a missing return."
        )
    with np.errstate(invalid="ignore"):
        below = values < -1.0
    if below.any():
        rows, cols = np.nonzero(below)
        raise ValidationError(
            f"returns has {values[rows[0], cols[0]]!r} at "
            f"{returns.index[rows[0]].date()}, {returns.columns[cols[0]]!r}: a "
            "simple return cannot be below -1 (-100%). Pass simple returns, "
            "not log returns or percentages."
        )
    return returns.astype(float)


def _split_market(
    returns: pd.DataFrame, benchmark: Optional[Hashable]
) -> Tuple[pd.DataFrame, pd.Series, str, List[str]]:
    """(scored names, market series, market label, warnings)."""
    warnings: List[str] = []
    if benchmark is None:
        market = returns.mean(axis=1, skipna=True)
        warnings.append(
            "No benchmark was given, so the market is the equal-weighted mean "
            f"of all {returns.shape[1]} columns on each date. That market "
            "includes the names being scored: each stock is part of its own "
            "market, which pulls betas toward 1 and excess returns toward 0, "
            "most with few names. Pass benchmark=<column> for an index."
        )
        return returns, market, "equal_weight", warnings
    if benchmark not in returns.columns:
        raise ValidationError(
            f"benchmark={benchmark!r} is not a column of returns; pass one of "
            f"{list(returns.columns)[:10]} or None for an equal-weighted market."
        )
    scored = returns.drop(columns=[benchmark])
    if scored.shape[1] == 0:
        raise ValidationError(
            f"benchmark={benchmark!r} is the only column of returns, leaving no "
            "names to score; add the tickers to score."
        )
    return scored, returns[benchmark], str(benchmark), warnings


def _needed(min_coverage: float, window: int) -> int:
    return max(1, int(math.ceil(min_coverage * window - 1e-9)))


def _validate_coverage(min_coverage: Any) -> float:
    try:
        value = float(min_coverage)
    except (TypeError, ValueError):
        raise ValidationError(
            f"min_coverage={min_coverage!r} is not a number; pass a share in "
            "(0, 1], e.g. 0.8."
        ) from None
    if not (math.isfinite(value) and 0.0 < value <= 1.0):
        raise ValidationError(
            f"min_coverage={min_coverage!r} is outside (0, 1]: it is the share "
            "of a window's returns that must be present, e.g. 0.8."
        )
    return value


def _compound(block: np.ndarray, need: int) -> np.ndarray:
    """prod(1 + r) - 1 down axis 0 over present values; NaN below `need`."""
    present = np.isfinite(block)
    count = present.sum(axis=0)
    out = np.prod(np.where(present, 1.0 + block, 1.0), axis=0) - 1.0
    out[count < need] = np.nan
    return out


def _rolling(
    values: np.ndarray,
    window: int,
    fn: Callable[[slice], np.ndarray],
) -> np.ndarray:
    """Apply fn to each window of rows ending at t; NaN before the first."""
    out = np.full(values.shape, np.nan)
    for t in range(window - 1, values.shape[0]):
        out[t] = fn(slice(t - window + 1, t + 1))
    return out


class _CompoundWindows:
    """Growth factors and coverage shared by all lookbacks on one panel.

    Storing each date contiguously lets NumPy multiply across assets
    while keeping the multiplications for each asset in chronological
    order. Prefix products would lose precision and fail at total losses.
    """

    def __init__(self, values: np.ndarray):
        self.growth = np.add(1.0, values, order="C")
        present = np.isfinite(values)
        self.counts: Optional[np.ndarray] = None
        if not present.all():
            self.growth[~present] = 1.0
            self.counts = np.zeros(
                (len(values) + 1,) + values.shape[1:], dtype=np.int64
            )
            np.cumsum(present, axis=0, out=self.counts[1:])

    def compound(
        self, window: int, need: int, take: Optional[int] = None
    ) -> np.ndarray:
        take = window if take is None else take
        out = np.full(self.growth.shape, np.nan)
        starts = len(out) - window + 1
        if starts <= 0 or need > take:
            return out
        windows = sliding_window_view(self.growth, take, axis=0)[:starts]
        result = out[window - 1 :]
        if self.growth.dtype == result.dtype:
            np.prod(windows, axis=-1, out=result)
            result -= 1.0
        else:
            # Preserve the input precision through the subtraction.
            result[:] = np.prod(windows, axis=-1) - 1.0
        if self.counts is not None:
            counts = self.counts[take : take + starts] - self.counts[:starts]
            result[counts < need] = np.nan
        return out


def _rolling_compound(
    values: np.ndarray, window: int, need: int, take: Optional[int] = None
) -> np.ndarray:
    """Compound the first `take` observations of each full window."""
    if len(values) < window:
        return np.full(values.shape, np.nan)
    return _CompoundWindows(values).compound(window, need, take)


def _few_names_warning(count: int) -> Optional[str]:
    if count < _FEW_NAMES:
        return (
            f"Only {count} name(s) are scored: a cross-sectional rank over fewer "
            f"than {_FEW_NAMES} names is noisy, and one name moves it a long way."
        )
    return None


# --------------------------------------------------------------------------
# The factors
# --------------------------------------------------------------------------


def _momentum(r: np.ndarray, m: np.ndarray, cov: float) -> np.ndarray:
    formation = LOOKBACKS["momentum_12_1"] - _SKIP
    need = _needed(cov, formation)
    return _rolling_compound(r, LOOKBACKS["momentum_12_1"], need, formation)


def _reversal(r: np.ndarray, m: np.ndarray, cov: float) -> np.ndarray:
    w = LOOKBACKS["reversal_1m"]
    need = _needed(cov, w)
    return -_rolling_compound(r, w, need)


def _low_vol(r: np.ndarray, m: np.ndarray, cov: float) -> np.ndarray:
    w = LOOKBACKS["low_volatility"]
    need = max(2, _needed(cov, w))
    if HAS_CPP:
        return _cpp_core.rolling_low_volatility(r, w, need, _ANNUALIZE)

    def one(s: slice) -> np.ndarray:
        block = r[s]
        present = np.isfinite(block)
        count = present.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(present, block, 0.0).sum(axis=0) / count
            dev = np.where(present, block - mean, 0.0)
            sd = np.sqrt((dev * dev).sum(axis=0) / (count - 1))
        return -np.where(count >= need, sd, np.nan) * _ANNUALIZE

    return _rolling(r, w, one)


def _beta_parts(
    y: np.ndarray, x: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(beta, pair mask, pair count) of y (W, N) on x (W,), pairwise-complete."""
    mask = np.isfinite(y) & np.isfinite(x)[:, None]
    n = mask.sum(axis=0)
    xs = np.where(mask, x[:, None], 0.0)
    ys = np.where(mask, y, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = xs.sum(axis=0) / n
        my = ys.sum(axis=0) / n
        dx = np.where(mask, xs - mx, 0.0)
        dy = np.where(mask, ys - my, 0.0)
        sxx = (dx * dx).sum(axis=0)
        sxy = (dx * dy).sum(axis=0)
        beta = sxy / sxx
    beta = np.where((n >= 3) & (sxx > 0.0), beta, np.nan)
    return beta, mask, n


def _low_beta(r: np.ndarray, m: np.ndarray, cov: float) -> np.ndarray:
    w = LOOKBACKS["low_beta"]
    need = max(3, _needed(cov, w))
    if HAS_CPP:
        return _cpp_core.rolling_low_beta(r, m, w, need)

    def one(s: slice) -> np.ndarray:
        beta, _, n = _beta_parts(r[s], m[s])
        return -np.where(n >= need, beta, np.nan)

    return _rolling(r, w, one)


def _residual_momentum(r: np.ndarray, m: np.ndarray, cov: float) -> np.ndarray:
    w = LOOKBACKS["residual_momentum"]
    formation = w - _SKIP
    need_fit = max(3, _needed(cov, w))
    need_form = max(2, _needed(cov, formation))
    if HAS_CPP:
        return _cpp_core.rolling_residual_momentum(
            r, m, w, formation, need_fit, need_form
        )

    def one(s: slice) -> np.ndarray:
        y, x = r[s], m[s]
        beta, mask, n = _beta_parts(y, x)
        u = y[:formation] - beta * x[:formation, None]
        fmask = mask[:formation]
        nf = fmask.sum(axis=0)
        u = np.where(fmask, u, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            total = u.sum(axis=0)
            mean = total / nf
            dev = np.where(fmask, u - mean, 0.0)
            sd = np.sqrt((dev * dev).sum(axis=0) / (nf - 1))
            score = total / sd
        ok = (n >= need_fit) & (nf >= need_form) & np.isfinite(beta) & (sd > 0.0)
        return np.where(ok, score, np.nan)

    return _rolling(r, w, one)


def _high_52w(r: np.ndarray, m: np.ndarray, cov: float) -> np.ndarray:
    w = LOOKBACKS["high_52w_proximity"]
    need = _needed(cov, w)
    if HAS_CPP:
        return _cpp_core.rolling_high_52w_proximity(r, w, need)

    def one(s: slice) -> np.ndarray:
        block = r[s]
        count = np.isfinite(block).sum(axis=0)
        prices = np.cumprod(np.where(np.isfinite(block), 1.0 + block, 1.0), axis=0)
        peak = prices.max(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = prices[-1] / peak
        return np.where((count >= need) & (peak > 0.0), ratio, np.nan)

    return _rolling(r, w, one)


_COMPUTE: Dict[str, Callable[[np.ndarray, np.ndarray, float], np.ndarray]] = {
    "momentum_12_1": _momentum,
    "reversal_1m": _reversal,
    "low_volatility": _low_vol,
    "low_beta": _low_beta,
    "residual_momentum": _residual_momentum,
    "high_52w_proximity": _high_52w,
}


def compute_price_factors(
    returns: pd.DataFrame,
    factors: Sequence[str] = FACTORS,
    benchmark: Optional[str] = None,
    min_coverage: float = 0.8,
) -> Dict[str, Any]:
    """
    Price-only factor scores per date and ticker, higher = more attractive.

    `returns` is a wide frame of simple daily returns (DatetimeIndex
    ascending, one column per ticker, NaN for missing). `factors` picks from
    `FACTORS`. `benchmark` names the market column (excluded from the
    scores); None uses the equal-weighted mean of all columns. A window
    value needs at least `min_coverage` of its returns present.

    Returns a dict:

    - ``factors``: ``{name: DataFrame}`` on the input's index, one column
      per scored ticker (every column but the benchmark); NaN until the
      factor's window is full and wherever coverage is short.
    - ``benchmark``: the benchmark column's name, or ``"equal_weight"``.
    - ``lookbacks``: ``{name: rows of returns the factor reads}``.
    - ``warnings``: survivorship, few names, the equal-weight market, and
      names with no score on the last date.
    """
    frame = _validate_returns(returns)
    if isinstance(factors, str):
        factors = [factors]
    names = list(factors)
    if not names:
        raise ValidationError(f"factors is empty; pass one or more of {list(FACTORS)}.")
    unknown = [f for f in names if f not in _COMPUTE]
    if unknown:
        raise ValidationError(
            f"factors {unknown} are not known; valid names are {list(FACTORS)}."
        )
    names = list(dict.fromkeys(names))
    cov = _validate_coverage(min_coverage)

    longest = max(LOOKBACKS[f] for f in names)
    if len(frame) < longest:
        worst = max(names, key=lambda f: LOOKBACKS[f])
        raise ValidationError(
            f"returns has {len(frame)} rows but {worst} reads {longest} trading "
            f"days, {longest - len(frame)} more than given; pass a longer "
            "history or drop that factor."
        )

    scored, market, label, warnings = _split_market(frame, benchmark)
    # Dates down, one ticker per contiguous column: the layout pandas
    # returns, and the one whose numpy sums the native windows reproduce.
    r = np.asfortranarray(scored.to_numpy(dtype=float))
    m = market.to_numpy(dtype=float)

    out: Dict[str, pd.DataFrame] = {}
    for name in names:
        values = _COMPUTE[name](r, m, cov)
        out[name] = pd.DataFrame(values, index=scored.index, columns=scored.columns)

    warnings.insert(0, _SURVIVORSHIP_WARNING)
    few = _few_names_warning(scored.shape[1])
    if few:
        warnings.append(few)
    if "residual_momentum" in names:
        warnings.append(
            "residual_momentum regresses on one market series over 252 days, a "
            "simplification of Blitz, Huij & Martens' three-factor, 36-month "
            "regression; the score keeps the fitted intercept."
        )
    for name in names:
        last = out[name].iloc[-1]
        missing = [str(c) for c in last.index[last.isna()]]
        if missing:
            warnings.append(
                f"{name} has no score on {frame.index[-1].date()} for "
                f"{len(missing)} name(s) ({missing[:5]}): fewer than "
                f"{cov:.0%} of the window's returns are present."
            )

    return {
        "factors": out,
        "benchmark": label,
        "lookbacks": {name: LOOKBACKS[name] for name in names},
        "warnings": warnings,
    }
