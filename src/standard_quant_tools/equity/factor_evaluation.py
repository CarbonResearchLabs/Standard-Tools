"""
Whether a cross-sectional score predicts the returns that FOLLOW it: the
information coefficient with a Newey-West test, quantile portfolios, the
top quantile's turnover, IC within groups, and Fama-MacBeth premia for
several characteristics at once.

THE SCORE AT t IS JUDGED ON BARS t+1 .. t+horizon. The forward return is
compounded over the bars of `returns` after t and never includes t itself:

    fwd_t = prod_{k=1..h} (1 + r_{t+k}) - 1

so a score built from the same day's return carries no credit here, and a
score that is tomorrow's return has an IC of one. A window that runs past
the last bar, or crosses a missing return, is missing, not shortened.

THE IC IS A PER-DATE STATISTIC. On each date with at least `min_names`
names holding both a score and a forward return, the Spearman (or Pearson)
correlation across names is one observation; the test is on the mean of
those observations, not on a pooled correlation, which would mix ranking
skill with market timing.

    IC mean / sd             ICIR per period; x sqrt(252 / h) annualized
    t = mean / sqrt(NW var)  Bartlett kernel, lag h - 1, normal p-value

THE LAG IS h - 1 BECAUSE THE WINDOWS OVERLAP. With h > 1 consecutive
dates share h - 1 bars of forward return, so their ICs are correlated and
the plain t-stat overstates the evidence. Bartlett weights cut at h - 1
recover most, not all, of that long-run variance (about two thirds for a
5-bar overlap), so the t-stat remains somewhat generous.

A VERDICT NEEDS A STATISTIC. `beats_null` is True only when the mean IC is
positive and its p-value is under `alpha`; False when the p-value is not,
or when the IC is significantly NEGATIVE (the score works upside down,
which is said); None below 20 evaluated dates, with the reason.

QUANTILES. Each date's names are cut into `n_quantiles` by average rank
(ties share a quantile), quantile n holding the highest scores, and the
equal-weighted forward return of each is averaged over dates. Returns are
per forward window of h bars, not per bar. Long-short is quantile n less
quantile 1, tested like the IC. Turnover is the share of the top
quantile's names replaced between evaluated dates h bars apart.

FAMA-MACBETH. On each date the forward return is regressed across names on
the characteristics (z-scored within the date when `standardize`, so a
premium is per cross-sectional standard deviation) and an intercept; each
premium's time series is then tested like the IC.

LIMITS, ALWAYS STATED. The universe is whoever is in the frames, which is
usually today's survivors, so names that died or were delisted are missing
and the results lean optimistic. A group map is today's classification
applied to the past.

Refused, naming the argument and the value: a non-DataFrame or a frame
without an ascending, unique DatetimeIndex, an infinite value, a return
below -100%, a horizon under 1, too few quantiles, an alpha outside (0, 1),
no dates or tickers in common, and for Fama-MacBeth an empty dict, a
characteristic named "intercept", or fewer names than parameters on every
date.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from standard_quant_tools._blas import single_threaded_blas
from standard_quant_tools.equity.normalize import _row_corr, _row_ranks, _row_varies
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.validation.comparison import newey_west_variance

__all__ = ["evaluate_factor", "fama_macbeth"]

_MIN_DATES_FOR_VERDICT = 20
_SURVIVORSHIP_WARNING = (
    "The universe is the tickers in the frames, usually today's survivors: "
    "names that were delisted or died are absent, so results lean optimistic."
)


# --------------------------------------------------------------------------
# validation and alignment
# --------------------------------------------------------------------------


def _check_frame(frame: Any, name: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(
            f"{name} is a {type(frame).__name__}, not a DataFrame: pass a wide "
            "frame with dates as the index and tickers as columns."
        )
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValidationError(
            f"{name} has a {type(frame.index).__name__} index: it needs a "
            "DatetimeIndex of dates. Set the date column as the index."
        )
    if frame.index.has_duplicates:
        raise ValidationError(
            f"{name} has {int(frame.index.duplicated().sum())} duplicated "
            "date(s): keep one row per date."
        )
    if not frame.index.is_monotonic_increasing:
        raise ValidationError(
            f"{name}'s dates are not ascending: sort it with .sort_index()."
        )
    if frame.columns.has_duplicates:
        raise ValidationError(
            f"{name} has duplicated ticker columns: keep one column per ticker."
        )
    try:
        values = frame.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"{name} holds non-numeric values: every cell must be a number or "
            "NaN for missing."
        ) from exc
    n_inf = int(np.isinf(values).sum())
    if n_inf:
        raise ValidationError(
            f"{name} holds {n_inf} infinite value(s): replace them with NaN "
            "(missing) or a finite number."
        )
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


def _check_returns(frame: Any) -> pd.DataFrame:
    out = _check_frame(frame, "returns")
    values = out.to_numpy()
    n_bad = int((values < -1.0).sum())
    if n_bad:
        raise ValidationError(
            f"returns holds {n_bad} value(s) below -1: simple returns cannot "
            "lose more than 100%. Pass simple, not percentage or log, returns."
        )
    return out


def _check_horizon(horizon: Any) -> int:
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
        raise ValidationError(
            f"horizon={horizon!r} is not an integer: it is the number of bars "
            "after each date the forward return covers, 1 or more."
        )
    if horizon < 1:
        raise ValidationError(
            f"horizon={horizon!r} is under 1: the forward return starts the "
            "bar after the score, so the shortest horizon is 1."
        )
    return int(horizon)


def _forward_returns(returns: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Compounded return over bars t+1..t+horizon of `returns`' own index;
    NaN when any bar is missing or the window runs past the end."""
    values = returns.to_numpy()
    n = values.shape[0]
    if horizon >= n:
        return pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    # Add one once per bar. Only the first n - horizon rows have a full
    # window. Multiply their factors in chronological order, including
    # missing bars and total losses, with no division by a prior product.
    factors = 1.0 + values[1:]
    out = np.empty_like(values)
    end = n - horizon
    growth = out[:end]
    growth[:] = factors[:end]
    for offset in range(1, horizon):
        growth *= factors[offset : offset + end]
    growth -= 1.0
    out[end:] = np.nan
    return pd.DataFrame(out, index=returns.index, columns=returns.columns)


def _align(
    frames: Dict[str, pd.DataFrame], returns: pd.DataFrame, warnings: List[str]
) -> Tuple[pd.DatetimeIndex, pd.Index]:
    dates = returns.index
    tickers = returns.columns
    for frame in frames.values():
        dates = dates.intersection(frame.index)
        tickers = tickers.intersection(frame.columns)
    names = ", ".join(list(frames) + ["returns"])
    if len(dates) == 0:
        raise ValidationError(
            f"{names} share no dates: the score frames and returns must cover "
            "a common period on the same calendar."
        )
    if len(tickers) == 0:
        raise ValidationError(
            f"{names} share no tickers: the columns must name the same "
            "securities in the same spelling."
        )
    for label, frame in list(frames.items()) + [("returns", returns)]:
        lost_dates = len(frame.index) - len(dates)
        lost_tickers = len(frame.columns) - len(tickers)
        if lost_dates or lost_tickers:
            warnings.append(
                f"{label}: {lost_dates} date(s) and {lost_tickers} ticker(s) "
                "outside the common set were dropped."
            )
    return pd.DatetimeIndex(sorted(dates)), pd.Index(sorted(tickers, key=str))


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------


def _two_sided_p(t_stat: float) -> float:
    return math.erfc(abs(t_stat) / math.sqrt(2.0))


def _nw_test(values: np.ndarray, lag: int) -> Tuple[Optional[float], Optional[float]]:
    """(t-stat, two-sided normal p-value) of the mean, Newey-West at `lag`;
    (None, None) when fewer than two values or no variance."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return None, None
    variance = newey_west_variance(x, lag)
    if not math.isfinite(variance) or variance <= 0.0:
        return None, None
    t_stat = float(x.mean() / math.sqrt(variance))
    return t_stat, _two_sided_p(t_stat)


def _ic(score: np.ndarray, fwd: np.ndarray, method: str) -> np.ndarray:
    mask = np.isfinite(score) & np.isfinite(fwd)
    return _ic_and_scores(score, fwd, method, mask)[0]


def _ic_and_scores(
    score: np.ndarray, fwd: np.ndarray, method: str, mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Return IC and the paired scores used for it (ranks for Spearman)."""
    s = np.where(mask, score, np.nan)
    f = np.where(mask, fwd, np.nan)
    if method == "spearman":
        s, f = _row_ranks(s), _row_ranks(f)
    return _row_corr(s, f), s


def _spearman_1d(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return None
    value = _row_corr(
        _row_ranks(np.where(mask, x, np.nan)[None, :]),
        _row_ranks(np.where(mask, y, np.nan)[None, :]),
    )[0]
    return float(value) if math.isfinite(value) else None


def _none_if_nan(value: float) -> Optional[float]:
    return float(value) if math.isfinite(value) else None


# --------------------------------------------------------------------------
# evaluate_factor
# --------------------------------------------------------------------------


def evaluate_factor(
    scores: pd.DataFrame,
    returns: pd.DataFrame,
    horizon: int = 1,
    n_quantiles: int = 5,
    method: Literal["spearman", "pearson"] = "spearman",
    groups: Optional[Dict[str, str]] = None,
    min_names: int = 10,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Whether `scores` at t rank the forward returns over bars t+1..t+horizon.

    `scores` and `returns` are wide frames (ascending DatetimeIndex, ticker
    columns); `returns` are simple per-bar returns. Forward returns are
    compounded on `returns`' own bars, then both frames are cut to their
    common dates and tickers. Dates with fewer than `min_names` names
    holding both values are skipped. `groups` maps ticker to group; IC by
    group needs max(5, min_names // 2) names of the group on a date.

    Returns `n_dates`, `n_names` (median per evaluated date), `ic_mean`,
    `ic_std`, `icir` (per period), `icir_annualized` (x sqrt(252/h)),
    `ic_t_stat` and `ic_p_value` (Newey-West, lag `nw_lag` = h - 1, normal
    two-sided), `nw_lag`, `hit_rate`, `beats_null`, `quantile_returns`
    ([{quantile, mean_forward_return}], quantile n the highest scores,
    returns per h-bar window), `long_short_mean`, `long_short_t_stat`,
    `monotonicity`, `top_quantile_turnover`, `ic_by_group`, `ic_series`,
    `warnings`.
    """
    horizon = _check_horizon(horizon)
    if method not in ("spearman", "pearson"):
        raise ValidationError(
            f"method={method!r} is not 'spearman' or 'pearson': spearman ranks "
            "both sides first and is the usual choice for scores."
        )
    if isinstance(n_quantiles, bool) or not isinstance(n_quantiles, (int, np.integer)):
        raise ValidationError(f"n_quantiles={n_quantiles!r} is not an integer.")
    if n_quantiles < 2:
        raise ValidationError(
            f"n_quantiles={n_quantiles!r} is under 2: a top and a bottom "
            "bucket are needed for a spread."
        )
    if isinstance(min_names, bool) or not isinstance(min_names, (int, np.integer)):
        raise ValidationError(f"min_names={min_names!r} is not an integer.")
    if min_names < max(3, n_quantiles):
        raise ValidationError(
            f"min_names={min_names!r} is under max(3, n_quantiles="
            f"{n_quantiles}): every quantile needs a name on every evaluated "
            "date. Raise min_names or lower n_quantiles."
        )
    alpha_value = float(alpha)
    if not 0.0 < alpha_value < 1.0:
        raise ValidationError(
            f"alpha={alpha!r} is outside (0, 1): it is the test's size, 0.05 " "for 5%."
        )
    scores = _check_frame(scores, "scores")
    returns = _check_returns(returns)
    if groups is not None and not isinstance(groups, dict):
        raise ValidationError(
            f"groups is a {type(groups).__name__}, not a dict of ticker to group."
        )

    warnings: List[str] = []
    dates, tickers = _align({"scores": scores}, returns, warnings)
    fwd_full = _forward_returns(returns[tickers], horizon)
    fwd = fwd_full.reindex(dates).to_numpy()
    score = scores.reindex(index=dates, columns=tickers).to_numpy()
    lag = horizon - 1

    valid = np.isfinite(score) & np.isfinite(fwd)
    counts = valid.sum(axis=1)
    ic_all, paired_scores = _ic_and_scores(score, fwd, method, valid)
    enough = counts >= min_names
    evaluated = enough & np.isfinite(ic_all)
    n_thin = int((~enough & (counts > 0)).sum())
    n_flat = int((enough & ~np.isfinite(ic_all)).sum())
    n_empty = int((counts == 0).sum())
    if n_thin:
        warnings.append(
            f"{n_thin} date(s) with fewer than min_names={min_names} names "
            "holding both a score and a forward return were skipped."
        )
    if n_flat:
        warnings.append(
            f"{n_flat} date(s) whose scores or forward returns did not vary "
            "across names have no correlation and were skipped."
        )
    if n_empty:
        warnings.append(
            f"{n_empty} date(s) had no name with both a score and a forward "
            f"return (the last {horizon} bar(s) have no complete forward window)."
        )
    warnings.append(_SURVIVORSHIP_WARNING)
    if horizon > 1:
        warnings.append(
            f"Forward windows of {horizon} bars overlap on consecutive dates, "
            "so their ICs are correlated; the t-stats use Newey-West with lag "
            f"{lag} = horizon - 1 to correct for it, which recovers most but "
            "not all of the overlap and so remains somewhat generous."
        )
    if groups is not None:
        warnings.append(
            "groups is today's classification applied to every past date; "
            "names that changed group are counted in their current one."
        )

    ic_series = pd.Series(ic_all[evaluated], index=dates[evaluated], name="ic")
    ic_values = ic_series.to_numpy()
    n_dates = int(ic_values.size)

    result: Dict[str, Any] = {
        "n_dates": n_dates,
        "n_names": float(np.median(counts[evaluated])) if n_dates else None,
        "ic_mean": None,
        "ic_std": None,
        "icir": None,
        "icir_annualized": None,
        "ic_t_stat": None,
        "ic_p_value": None,
        "nw_lag": lag,
        "hit_rate": None,
        "beats_null": None,
        "quantile_returns": [],
        "long_short_mean": None,
        "long_short_t_stat": None,
        "monotonicity": None,
        "top_quantile_turnover": None,
        "ic_by_group": None,
        "ic_series": ic_series,
        "warnings": warnings,
    }
    if n_dates == 0:
        warnings.append(
            "No date had enough names to evaluate: every statistic is None."
        )
        result["beats_null"] = None
        return result

    ic_mean = float(ic_values.mean())
    result["ic_mean"] = ic_mean
    result["hit_rate"] = float((ic_values > 0).mean())
    if n_dates >= 2:
        ic_std = float(ic_values.std(ddof=1))
        result["ic_std"] = ic_std
        if ic_std > 0:
            result["icir"] = ic_mean / ic_std
            result["icir_annualized"] = result["icir"] * math.sqrt(252.0 / horizon)
    t_stat, p_value = _nw_test(ic_values, lag)
    result["ic_t_stat"] = t_stat
    result["ic_p_value"] = p_value

    if n_dates < _MIN_DATES_FOR_VERDICT:
        warnings.append(
            f"beats_null is None: {n_dates} evaluated date(s) is under the "
            f"{_MIN_DATES_FOR_VERDICT} a verdict needs."
        )
    elif p_value is None:
        warnings.append(
            "beats_null is None: the IC series has no variance to test against."
        )
    elif p_value >= alpha_value:
        result["beats_null"] = False
    elif ic_mean > 0:
        result["beats_null"] = True
    else:
        result["beats_null"] = False
        warnings.append(
            f"The mean IC is significantly NEGATIVE (p={p_value:.3g}): the "
            "score predicts in reverse. Flip its sign if that is intended."
        )

    # quantile portfolios
    # Spearman already ranked the same eligible names on every date.
    # A missing score has no bucket, so its return cannot enter a sum.
    ranks = paired_scores[evaluated]
    if method == "pearson":
        ranks = _row_ranks(ranks)
    f_eval = fwd[evaluated]
    n_row = counts[evaluated, None]
    with np.errstate(invalid="ignore"):
        quantile = np.ceil(ranks * n_quantiles / n_row)
    quantile = np.clip(quantile, 1, n_quantiles)
    per_date = np.full((n_dates, n_quantiles), np.nan)
    for q in range(1, n_quantiles + 1):
        in_q = quantile == q
        total = np.where(in_q, f_eval, 0.0).sum(axis=1)
        count = in_q.sum(axis=1)
        per_date[count > 0, q - 1] = total[count > 0] / count[count > 0]
    empty_buckets = int(np.isnan(per_date).sum())
    if empty_buckets:
        warnings.append(
            f"{empty_buckets} quantile-date bucket(s) were empty because tied "
            "scores share a quantile; those buckets are left out of the means."
        )
    q_means = []
    for q in range(n_quantiles):
        col = per_date[:, q]
        col = col[np.isfinite(col)]
        q_means.append(float(col.mean()) if col.size else float("nan"))
    result["quantile_returns"] = [
        {"quantile": q + 1, "mean_forward_return": _none_if_nan(q_means[q])}
        for q in range(n_quantiles)
    ]
    spread = per_date[:, -1] - per_date[:, 0]
    spread = spread[np.isfinite(spread)]
    if spread.size:
        result["long_short_mean"] = float(spread.mean())
        result["long_short_t_stat"] = _nw_test(spread, lag)[0]
    result["monotonicity"] = _spearman_1d(
        np.arange(1, n_quantiles + 1, dtype=np.float64), np.asarray(q_means)
    )

    # top-quantile turnover between evaluated dates `horizon` bars apart
    # Missing score dates still count as bars in the forward return.
    positions = returns.index.get_indexer(ic_series.index)
    top = quantile == n_quantiles
    row_of = {int(p): i for i, p in enumerate(positions)}
    replaced = []
    for i, p in enumerate(positions):
        j = row_of.get(int(p) + horizon)
        if j is None:
            continue
        before = top[i]
        size = int(before.sum())
        if size == 0:
            continue
        kept = int((before & top[j]).sum())
        replaced.append(1.0 - kept / size)
    if replaced:
        result["top_quantile_turnover"] = float(np.mean(replaced))
    else:
        warnings.append(
            f"top_quantile_turnover is None: no two evaluated dates lie "
            f"{horizon} bar(s) apart."
        )

    # IC within groups
    if groups is not None:
        result["ic_by_group"] = _ic_by_group(
            score, fwd, tickers, groups, method, min_names, warnings
        )
    return result


def _ic_by_group(
    score: np.ndarray,
    fwd: np.ndarray,
    tickers: pd.Index,
    groups: Dict[str, str],
    method: str,
    min_names: int,
    warnings: List[str],
) -> Dict[str, float]:
    need = max(5, min_names // 2)
    labels = [groups.get(t) for t in tickers]
    unlabelled = sum(label is None for label in labels)
    if unlabelled:
        warnings.append(
            f"{unlabelled} ticker(s) have no entry in groups and are left out "
            "of ic_by_group."
        )
    out: Dict[str, float] = {}
    skipped: List[str] = []
    for group in sorted({label for label in labels if label is not None}, key=str):
        cols = np.array([label == group for label in labels])
        s = score[:, cols]
        f = fwd[:, cols]
        counts = (np.isfinite(s) & np.isfinite(f)).sum(axis=1)
        ic = _ic(s, f, method)
        ok = (counts >= need) & np.isfinite(ic)
        if ok.any():
            out[group] = float(ic[ok].mean())
        else:
            skipped.append(str(group))
    if skipped:
        warnings.append(
            f"Group(s) {', '.join(skipped)} never had {need} names "
            "(max(5, min_names // 2)) with both values on a date and have no "
            "IC."
        )
    return out


# --------------------------------------------------------------------------
# fama_macbeth
# --------------------------------------------------------------------------


def fama_macbeth(
    characteristics: Dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    horizon: int = 1,
    standardize: bool = True,
    nw_lag: Optional[int] = None,
    min_names: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Fama-MacBeth premia: per date, cross-sectional OLS of the forward return
    over bars t+1..t+horizon on the characteristics at t and an intercept;
    then each coefficient's time series is tested with Newey-West (lag
    `nw_lag`, default horizon - 1) and a normal two-sided p-value.

    Only names with every characteristic and the forward return enter a
    date; dates with fewer than max(min_names or 0, k + 5) such names, or a
    characteristic with no spread across them, are skipped. With
    `standardize` each characteristic is z-scored within the date first,
    so a premium is the forward return per cross-sectional sd.

    Returns `premia` ([{name, mean, t_stat, p_value, n_dates}], "intercept"
    first), `mean_r2`, `n_dates`, `median_names`, `nw_lag`,
    `premia_series` (date x name), `warnings`.
    """
    if not isinstance(characteristics, dict):
        raise ValidationError(
            f"characteristics is a {type(characteristics).__name__}, not a "
            "dict of name to wide DataFrame."
        )
    if not characteristics:
        raise ValidationError(
            "characteristics is empty: pass at least one {name: frame}."
        )
    for name in characteristics:
        if not isinstance(name, str) or not name:
            raise ValidationError(
                f"characteristic name {name!r} is not a non-empty string."
            )
        if name == "intercept":
            raise ValidationError(
                "characteristic name 'intercept' is reserved for the "
                "regression's constant: rename it."
            )
    horizon = _check_horizon(horizon)
    if nw_lag is None:
        lag = horizon - 1
    else:
        if isinstance(nw_lag, bool) or not isinstance(nw_lag, (int, np.integer)):
            raise ValidationError(f"nw_lag={nw_lag!r} is not an integer.")
        if nw_lag < 0:
            raise ValidationError(
                f"nw_lag={nw_lag!r} is negative: 0 is no autocorrelation "
                "correction, horizon - 1 the overlap's."
            )
        lag = int(nw_lag)
    if min_names is not None:
        if isinstance(min_names, bool) or not isinstance(min_names, (int, np.integer)):
            raise ValidationError(f"min_names={min_names!r} is not an integer.")
        if min_names < 0:
            raise ValidationError(f"min_names={min_names!r} is negative.")

    frames = {
        name: _check_frame(frame, f"characteristics[{name!r}]")
        for name, frame in characteristics.items()
    }
    returns = _check_returns(returns)
    warnings: List[str] = []
    dates, tickers = _align(frames, returns, warnings)
    names = list(frames)
    k = len(names)
    need = max(int(min_names or 0), k + 5)

    fwd = _forward_returns(returns[tickers], horizon).reindex(dates).to_numpy()
    stacked = np.stack(
        [frames[n].reindex(index=dates, columns=tickers).to_numpy() for n in names],
        axis=2,
    )  # dates x tickers x k
    complete = np.isfinite(fwd) & np.isfinite(stacked).all(axis=2)
    counts = complete.sum(axis=1)
    if counts.max(initial=0) <= k:
        raise ValidationError(
            f"No date has more names ({int(counts.max(initial=0))}) with every "
            f"characteristic and a forward return than the {k} characteristic(s) "
            "plus an intercept need: pass more names or fewer characteristics."
        )

    columns = ["intercept"] + names
    rows: List[np.ndarray] = []
    row_dates: List[pd.Timestamp] = []
    r2s: List[float] = []
    used_counts: List[int] = []
    corr_sum = np.zeros((k, k))
    corr_n = 0
    n_thin = n_flat = n_singular = 0
    with single_threaded_blas():
        for i, date in enumerate(dates):
            if counts[i] < need:
                if counts[i] > 0:
                    n_thin += 1
                continue
            mask = complete[i]
            x = stacked[i][mask]
            y = fwd[i][mask]
            sd = x.std(axis=0, ddof=1)
            if not (np.all(sd > 0) and np.all(_row_varies(x.T))):
                n_flat += 1
                continue
            if standardize:
                x = (x - x.mean(axis=0)) / sd
            if k > 1:
                corr = np.corrcoef(x, rowvar=False)
                if np.all(np.isfinite(corr)):
                    corr_sum += np.abs(corr)
                    corr_n += 1
            design = np.column_stack([np.ones(x.shape[0]), x])
            coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
            if rank < k + 1:
                n_singular += 1
                continue
            resid = y - design @ coef
            sst = float(((y - y.mean()) ** 2).sum())
            if sst > 0:
                r2s.append(1.0 - float(resid @ resid) / sst)
            rows.append(coef)
            row_dates.append(date)
            used_counts.append(int(mask.sum()))

    if n_thin:
        warnings.append(
            f"{n_thin} date(s) with fewer than {need} complete names "
            "(max(min_names, k + 5)) were skipped."
        )
    if n_flat:
        warnings.append(
            f"{n_flat} date(s) where a characteristic did not vary across "
            "names were skipped."
        )
    if n_singular:
        warnings.append(
            f"{n_singular} date(s) with collinear characteristics (a singular "
            "design) were skipped."
        )
    if corr_n:
        mean_corr = corr_sum / corr_n
        high = [
            f"{names[a]}/{names[b]} ({mean_corr[a, b]:.2f})"
            for a in range(k)
            for b in range(a + 1, k)
            if mean_corr[a, b] > 0.9
        ]
        if high:
            warnings.append(
                "Multicollinearity: the average within-date |correlation| of "
                + ", ".join(high)
                + " exceeds 0.9, so their separate premia are poorly "
                "identified even where their sum is not."
            )
    warnings.append(_SURVIVORSHIP_WARNING)
    if horizon > 1:
        warnings.append(
            f"Forward windows of {horizon} bars overlap on consecutive dates, "
            f"so the premia series are autocorrelated; t-stats use Newey-West "
            f"with lag {lag}"
            + (" = horizon - 1" if nw_lag is None else "")
            + ", which recovers most but not all of the overlap."
        )

    premia_series = pd.DataFrame(
        np.array(rows) if rows else np.empty((0, k + 1)),
        index=pd.DatetimeIndex(row_dates),
        columns=columns,
    )
    premia = []
    for name in columns:
        series = premia_series[name].to_numpy()
        t_stat, p_value = _nw_test(series, lag)
        premia.append(
            {
                "name": name,
                "mean": float(series.mean()) if series.size else None,
                "t_stat": t_stat,
                "p_value": p_value,
                "n_dates": int(series.size),
            }
        )
    if not rows:
        warnings.append("No date could be regressed: every premium is None.")
    return {
        "premia": premia,
        "mean_r2": float(np.mean(r2s)) if r2s else None,
        "n_dates": len(rows),
        "median_names": float(np.median(used_counts)) if used_counts else None,
        "nw_lag": lag,
        "premia_series": premia_series,
        "warnings": warnings,
    }
