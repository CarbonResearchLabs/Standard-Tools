"""
Relative strength: each stock's compounded return over several windows
against a benchmark, a blended cross-sectional score, and where each name
stands within its own group on the last date.

WHY A BLEND OF WINDOWS. Relative strength over one window is a single noisy
draw; averaging the rank over three months, six months and a year (the
defaults) rewards a name that has led on every horizon over one that had a
single good month. Ranks, not raw returns, are averaged so that the year's
larger numbers do not swamp the quarter's.

    excess_w(t)   = prod(1 + r_stock) - prod(1 + r_bench)   over t-w+1 .. t
    pct_w(t)      = (rank of excess_w(t) across names - 1) / (names - 1)
                    ties averaged; 0 = weakest, 1 = strongest; 0.5 alone
    score(t)      = mean over w of pct_w(t), NaN if any window is NaN

Subtracting one benchmark return from every name on a date does not change
their order, so the score is the same with any benchmark; the excess
returns are what the benchmark changes, and they are reported for reading.

THE GROUP VIEW is for the last date only: a stock's window return minus the
median window return of its group (itself included). A group with one name
with data has no peer and gets None, not 0, and the result says which.
Groups are the caller's map, usually TODAY'S classification, so applied to
history it places names in sectors they had not yet joined.

THE MARKET, MISSING DATA AND THE UNIVERSE follow `price_factors`: a
`benchmark` column is the market and is not scored, and without one the
market is the equal-weighted mean of all columns, which includes the names
being ranked; a window value needs `min_coverage` of its returns present
(for the excess, in the benchmark too) and is NaN otherwise; the universe
is the caller's list of names, so the history is survivorship-biased.

Refused, naming the argument and the value: everything `price_factors`
refuses in `returns` and `benchmark`, a window that is not a whole number
from 5 to the number of rows, repeated or no windows, and groups that are
not a mapping of ticker to label.
"""

from __future__ import annotations

import numbers
from typing import Any, Dict, Hashable, List, Optional, Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from standard_quant_tools.equity.normalize import _row_ranks
from standard_quant_tools.equity.price_factors import (
    _SURVIVORSHIP_WARNING,
    _few_names_warning,
    _needed,
    _split_market,
    _validate_coverage,
    _validate_returns,
)
from standard_quant_tools.error import ValidationError

__all__ = ["relative_strength"]

_MIN_WINDOW = 5


def _validate_windows(windows: Any, rows: int) -> List[int]:
    if isinstance(windows, numbers.Integral) and not isinstance(windows, bool):
        windows = [windows]
    try:
        items = list(windows)
    except TypeError:
        raise ValidationError(
            f"windows={windows!r} is not a sequence; pass whole numbers of "
            "trading days, e.g. (63, 126, 252)."
        ) from None
    if not items:
        raise ValidationError("windows is empty; pass e.g. (63, 126, 252).")
    out: List[int] = []
    for w in items:
        if isinstance(w, bool) or not isinstance(w, numbers.Integral):
            raise ValidationError(
                f"windows contains {w!r}, which is not a whole number of "
                "trading days; pass ints, e.g. (63, 126, 252)."
            )
        w = int(w)
        if w < _MIN_WINDOW or w > rows:
            raise ValidationError(
                f"windows contains {w}, outside [{_MIN_WINDOW}, {rows}]: a "
                f"window is at least {_MIN_WINDOW} days and at most the "
                f"{rows} rows of returns given. Pass a longer history or a "
                "shorter window."
            )
        out.append(w)
    if len(set(out)) != len(out):
        raise ValidationError(
            f"windows={items!r} repeats a window, which would weight it twice "
            "in the score; pass each once."
        )
    return out


def _validate_groups(groups: Any) -> Optional[Dict[Hashable, str]]:
    if groups is None:
        return None
    if not isinstance(groups, dict):
        raise ValidationError(
            f"groups is a {type(groups).__name__}, not a dict; pass "
            "{ticker: group label}."
        )
    for key, label in groups.items():
        if label is None or (isinstance(label, float) and np.isnan(label)):
            raise ValidationError(
                f"groups[{key!r}] is {label!r}; leave an unclassified ticker "
                "out of groups instead of giving it an empty label."
            )
    return {k: str(v) for k, v in groups.items()}


def _rolling_compound(values: np.ndarray, window: int, need: int) -> np.ndarray:
    """prod(1 + r) - 1 over the `window` rows ending at each t, over the
    present returns; NaN where fewer than `need` are present and before the
    first full window.

    The product runs over a no-copy sliding view of the rows, multiplying
    them in time order, and the counts come from an integer running sum, so
    every value is the one a loop over the windows would compute."""
    present = np.isfinite(values)
    growth = np.where(present, 1.0 + values, 1.0)
    out = np.full(values.shape, np.nan)
    n_windows = values.shape[0] - window + 1
    if n_windows <= 0:
        return out
    running = np.zeros((values.shape[0] + 1, values.shape[1]), dtype=np.int64)
    np.cumsum(present, axis=0, out=running[1:])
    counts = running[window:] - running[:n_windows]
    compounded = np.prod(sliding_window_view(growth, window, axis=0), axis=-1) - 1.0
    compounded[counts < need] = np.nan
    out[window - 1 :] = compounded
    return out


def _percentile(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame.to_numpy(dtype=np.float64)
    present = ~np.isnan(values)
    counts = present.sum(axis=1)
    spread = np.where(counts > 1, counts - 1.0, np.nan)
    pct = (_row_ranks(values) - 1.0) / spread[:, None]
    single = counts == 1
    if single.any():
        pct[single] = np.where(present[single], 0.5, np.nan)
    return pd.DataFrame(pct, index=frame.index, columns=frame.columns)


def _none_if_nan(value: float) -> Optional[float]:
    return None if not np.isfinite(value) else float(value)


def relative_strength(
    returns: pd.DataFrame,
    windows: Sequence[int] = (63, 126, 252),
    benchmark: Optional[str] = None,
    groups: Optional[Dict[str, str]] = None,
    *,
    min_coverage: float = 0.8,
) -> Dict[str, Any]:
    """
    Excess return over each window, a blended percentile score, and a
    ranked table for the last date.

    `returns` is a wide frame of simple daily returns (DatetimeIndex
    ascending, one column per ticker, NaN for missing). `benchmark` names
    the market column (not ranked); None uses the equal-weighted mean of
    all columns. `groups` maps ticker to a label (sector, industry) for the
    group-relative view. A window value needs `min_coverage` of its returns
    present.

    Returns a dict:

    - ``excess``: ``{window: DataFrame}`` of the stock's compounded return
      minus the benchmark's over the window ending at each date.
    - ``score``: DataFrame, the mean across windows of each date's
      percentile rank (0..1, ties averaged) of excess return.
    - ``latest``: list of dicts for the last date, sorted by score
      descending (NaN scores last, then by ticker): ``ticker``, ``score``,
      ``rank`` (1 = strongest, None without a score), ``excess_<w>``,
      ``group``, ``excess_vs_group_<w>`` (None without a group or peer).
    - ``benchmark``: the benchmark column's name, or ``"equal_weight"``.
    - ``warnings``: survivorship, few names, the equal-weight market,
      today's groups, groups of one and unmapped names.
    """
    frame = _validate_returns(returns)
    wins = _validate_windows(windows, len(frame))
    cov = _validate_coverage(min_coverage)
    group_map = _validate_groups(groups)

    scored, market, label, warnings = _split_market(frame, benchmark)
    warnings.insert(0, _SURVIVORSHIP_WARNING)
    few = _few_names_warning(scored.shape[1])
    if few:
        warnings.append(few)

    r = scored.to_numpy(dtype=float)
    m = market.to_numpy(dtype=float)[:, None]

    raw: Dict[int, pd.DataFrame] = {}
    excess: Dict[int, pd.DataFrame] = {}
    for w in wins:
        need = _needed(cov, w)
        stock = _rolling_compound(r, w, need)
        bench = _rolling_compound(m, w, need)
        raw[w] = pd.DataFrame(stock, index=scored.index, columns=scored.columns)
        excess[w] = pd.DataFrame(
            stock - bench, index=scored.index, columns=scored.columns
        )

    pct = [_percentile(excess[w]) for w in wins]
    score = sum(pct[1:], pct[0]) / float(len(pct))

    # ---- the last date ---------------------------------------------------
    last = scored.index[-1]
    members: Dict[str, List[Hashable]] = {}
    if group_map is not None:
        warnings.append(
            "groups is the caller's classification, usually today's: applied "
            "to history it places names in groups they had not yet joined."
        )
        for ticker in scored.columns:
            if ticker in group_map:
                members.setdefault(group_map[ticker], []).append(ticker)
        unmapped = [str(t) for t in scored.columns if t not in group_map]
        if unmapped:
            warnings.append(
                f"{len(unmapped)} name(s) have no group ({unmapped[:5]}); their "
                "group-relative values are None."
            )
        extra = [str(k) for k in group_map if k not in scored.columns]
        if extra:
            warnings.append(
                f"groups names {len(extra)} ticker(s) not scored here "
                f"({extra[:5]}); they are ignored."
            )
        singles = sorted(g for g, names in members.items() if len(names) == 1)
        if singles:
            warnings.append(
                f"Group(s) {singles[:5]} have one name, so it has no peer: its "
                "group-relative values are None, not 0."
            )

    group_median: Dict[int, Dict[str, float]] = {w: {} for w in wins}
    for w in wins:
        row = raw[w].loc[last]
        for g, names in members.items():
            values = row[names].dropna()
            if len(values) >= 2:
                group_median[w][g] = float(np.median(values.to_numpy()))

    # Plain dicts: a label lookup per ticker in a frame costs far more than
    # the arithmetic it fetches.
    last_score = dict(zip(scored.columns, score.loc[last].to_numpy()))
    last_excess = {
        w: dict(zip(scored.columns, excess[w].loc[last].to_numpy())) for w in wins
    }
    last_raw = {w: dict(zip(scored.columns, raw[w].loc[last].to_numpy())) for w in wins}
    order = sorted(
        scored.columns,
        key=lambda t: (
            not np.isfinite(last_score[t]),
            -last_score[t] if np.isfinite(last_score[t]) else 0.0,
            str(t),
        ),
    )
    latest: List[Dict[str, Any]] = []
    next_rank = 1
    for ticker in order:
        value = _none_if_nan(last_score[ticker])
        entry: Dict[str, Any] = {"ticker": ticker, "score": value}
        entry["rank"] = next_rank if value is not None else None
        if value is not None:
            next_rank += 1
        for w in wins:
            entry[f"excess_{w}"] = _none_if_nan(last_excess[w][ticker])
        group = group_map.get(ticker) if group_map is not None else None
        entry["group"] = group
        for w in wins:
            own = last_raw[w][ticker]
            med = group_median[w].get(group) if group is not None else None
            entry[f"excess_vs_group_{w}"] = (
                _none_if_nan(own - med) if med is not None else None
            )
        latest.append(entry)

    return {
        "excess": excess,
        "score": score,
        "latest": latest,
        "benchmark": label,
        "warnings": warnings,
    }
