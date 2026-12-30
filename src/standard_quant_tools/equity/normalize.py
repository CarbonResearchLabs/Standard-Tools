"""
Per-date normalisation of a stock score: winsorize, z-score, rank, demean
within a group, and residualize on exposures, in the order the caller names.

WHY PER DATE. A score is used to sort names AGAINST EACH OTHER on a date,
so every step here is cross-sectional: a date's output is a function of that
date's row alone. Nothing is fitted across time, so nothing from a later date
reaches an earlier one, and the same row gives the same answer whatever
panel it sits in.

    winsorize      clip to that date's (lower, upper) quantiles (pandas'
                   linear quantile, NaN skipped)
    zscore         (x - mean) / std, ddof=1; NaN when the date has fewer
                   than `min_names` names or no dispersion
    rank           (rank - 1) / (n - 1) - 0.5, ties averaged, so the output
                   lies in [-0.5, 0.5] on every date whatever its breadth;
                   a date with one name is NaN
    group_demean   x - mean(x over the name's group that date); a name with
                   no group, and a group of one, are NaN
    residualize    e = x - [1, E] b, b the per-date OLS of x on an intercept
                   and the k exposures; a name missing any exposure is NaN,
                   and a date with fewer than k + min_names usable names is
                   a NaN row

These are the semantics of the modeling pipeline's `winsorize`,
`cross_sectional_rank` and `group_demean` steps, applied to a wide
date-by-ticker frame rather than a long panel.

NaN IS MISSING AND STAYS MISSING. A step never fills a hole with 0: a zero
score is a claim that the name is average, which a missing one is not. Every
cell a step turns from a number into NaN is counted, per step, and the
reason is in the warnings.

A GROUP OF ONE AND A NAME WITH NO GROUP ARE BOTH NaN, never pooled into an
"Unknown" group: names that share only "nobody knows" are not a sector. The
groups are today's classification applied to every date, and the warning
saying so travels with the result.

THE DIAGNOSTICS CHECK THE STEPS DID WHAT THEY CLAIM. For each exposure the
mean per-date correlation of the final score with it (about 0 after
`residualize`), and with groups the mean per-date R^2 of the final score on
the group dummies (about 0 after `group_demean`).

Refused, naming the argument: an empty, unknown or repeated step,
`group_demean` without `groups`, `residualize` without `exposures`, a panel
without an ascending DatetimeIndex or with repeated tickers, an infinite
score or exposure, winsor limits outside 0 <= lower < upper <= 1, and a
`min_names` below 2.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from standard_quant_tools._blas import single_threaded_blas
from standard_quant_tools.error import ValidationError

_cpp_core: Any = None
HAS_CPP = False
try:
    from standard_quant_tools import (
        _sqt_core as _cpp_core,  # type: ignore[attr-defined]
    )

    HAS_CPP = hasattr(_cpp_core, "rank_by_date")
except ImportError:
    pass

__all__ = ["STEPS", "normalize_scores", "residualize_rows"]

STEPS = ("winsorize", "zscore", "rank", "group_demean", "residualize")


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------


def _check_panel(panel: Any, name: str) -> pd.DataFrame:
    if not isinstance(panel, pd.DataFrame):
        raise ValidationError(
            f"{name} is a {type(panel).__name__}, not a DataFrame. Pass a wide "
            "frame: dates down the index, tickers across the columns."
        )
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise ValidationError(
            f"{name} has a {type(panel.index).__name__} index; it needs a "
            "DatetimeIndex (one row per date)."
        )
    if not panel.index.is_monotonic_increasing or panel.index.has_duplicates:
        raise ValidationError(
            f"{name}'s dates are not strictly ascending. Sort the index and "
            "drop repeated dates before passing it."
        )
    if panel.columns.has_duplicates:
        repeated = sorted({str(c) for c in panel.columns[panel.columns.duplicated()]})
        raise ValidationError(
            f"{name} repeats ticker column(s) {repeated[:5]}. Each ticker must "
            "be one column."
        )
    try:
        values = panel.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"{name} holds values that are not numbers ({exc}). Pass numeric "
            "scores, with NaN for missing."
        ) from exc
    if np.isinf(values).any():
        raise ValidationError(
            f"{name} contains an infinite value. Infinity is not a score; "
            "replace it with NaN (missing) or a finite number."
        )
    return pd.DataFrame(values, index=panel.index, columns=panel.columns)


def _check_min_names(min_names: Any) -> int:
    if isinstance(min_names, bool) or not isinstance(min_names, (int, np.integer)):
        raise ValidationError(f"min_names={min_names!r} is not a whole number.")
    if int(min_names) < 2:
        raise ValidationError(
            f"min_names={min_names!r} is below 2: a cross-section of one name "
            "has no mean or dispersion to normalise against."
        )
    return int(min_names)


# --------------------------------------------------------------------------
# per-date kernels on a (dates x names) float array; shared with composite
# --------------------------------------------------------------------------


def _row_varies(values: np.ndarray) -> np.ndarray:
    """Per row, whether the non-NaN values are not all equal.

    Dispersion is decided on the values themselves, not on a computed
    standard deviation: the mean of n copies of 0.1 is not exactly 0.1, so
    a constant row has a standard deviation of about 1e-17 rather than 0,
    and dividing by it turns a row with no spread into numbers of order 1.
    """
    if values.shape[1] == 0:
        return np.zeros(values.shape[0], dtype=bool)
    high = np.fmax.reduce(values, axis=1, initial=-np.inf)
    low = np.fmin.reduce(values, axis=1, initial=np.inf)
    return high > low


def _row_ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks (1..n) along each row, ties averaged, NaN left NaN.

    The same numbers as `DataFrame.rank(axis=1)`: the native kernel ranks
    every date in one call, and pandas is used only without it.
    """
    values = np.ascontiguousarray(values, dtype=np.float64)
    n_rows, n_cols = values.shape
    if HAS_CPP and values.size:
        codes = np.repeat(np.arange(n_rows, dtype=np.int64), n_cols)
        ranked = _cpp_core.rank_by_date(values.reshape(-1, 1), codes, n_rows)
        return ranked.reshape(n_rows, n_cols)
    return pd.DataFrame(values).rank(axis=1, method="average").to_numpy()


def _row_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson correlation along each row over cells finite in both; NaN on
    rows with fewer than two such cells or no variance in either.

    On ranks every sum here is exact, so the result is the same to the bit
    as correlating each row's compacted ranks one date at a time."""
    mask = np.isfinite(x) & np.isfinite(y)
    count = mask.sum(axis=1)
    xs = np.where(mask, x, 0.0)
    ys = np.where(mask, y, 0.0)
    safe = np.maximum(count, 1)
    dx = np.where(mask, xs - (xs.sum(axis=1) / safe)[:, None], 0.0)
    dy = np.where(mask, ys - (ys.sum(axis=1) / safe)[:, None], 0.0)
    cov = (dx * dy).sum(axis=1)
    denom = np.sqrt((dx * dx).sum(axis=1) * (dy * dy).sum(axis=1))
    out = np.full(x.shape[0], np.nan)
    ok = (
        (count >= 2)
        & (denom > 0.0)
        & _row_varies(np.where(mask, x, np.nan))
        & _row_varies(np.where(mask, y, np.nan))
    )
    out[ok] = cov[ok] / denom[ok]
    return out


def _row_quantiles(block: np.ndarray, q: List[float]) -> np.ndarray:
    """`np.nanquantile(block, q, axis=1)` for a float block.

    nanquantile takes one row at a time, and a row with no NaN reaches
    np.quantile exactly as it stands, so those rows are taken together by
    np.quantile along the rows, which partitions and interpolates each row
    the same way; only the rows holding a NaN go through nanquantile. On
    331 names that was 35 ms of a 50 ms winsorize-and-zscore."""
    full = ~np.isnan(block).any(axis=1)
    if full.all():
        return np.quantile(block, q, axis=1)
    out = np.empty((len(q), block.shape[0]))
    if full.any():
        out[:, full] = np.quantile(block[full], q, axis=1)
    out[:, ~full] = np.nanquantile(block[~full], q, axis=1)
    return out


def _winsorize_rows(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    out = values.copy()
    rows = (~np.isnan(values)).sum(axis=1) >= 2
    if rows.any():
        block = values[rows]
        # nanquantile drops each row's NaN and takes np.quantile of the rest,
        # so the bounds are those of the compacted row; NaN stays NaN below.
        lo, hi = _row_quantiles(block, [lower, upper])
        out[rows] = np.minimum(np.maximum(block, lo[:, None]), hi[:, None])
    return out


def _zscore_rows(values: np.ndarray, min_names: int) -> np.ndarray:
    out = np.full_like(values, np.nan)
    rows = ((~np.isnan(values)).sum(axis=1) >= min_names) & _row_varies(values)
    if rows.any():
        block = values[rows]
        mean = np.nanmean(block, axis=1)
        sd = np.nanstd(block, axis=1, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            scaled = (block - mean[:, None]) / sd[:, None]
        out[rows] = np.where((sd > 0.0)[:, None], scaled, np.nan)
    return out


def _rank_rows(values: np.ndarray) -> np.ndarray:
    n = (~np.isnan(values)).sum(axis=1)[:, None].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (_row_ranks(values) - 1.0) / (n - 1.0) - 0.5
    out[n[:, 0] < 2] = np.nan
    return out


def _group_codes(columns: Sequence[Any], groups: Dict[str, str]) -> np.ndarray:
    """An integer group code per column, -1 for a name with no group."""
    labels = sorted({str(v) for v in groups.values()})
    lookup = {label: k for k, label in enumerate(labels)}
    return np.array(
        [lookup[str(groups[c])] if c in groups else -1 for c in columns],
        dtype=np.int64,
    )


def _group_cells(
    values: np.ndarray, codes: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """The mapped, non-NaN cells as (rows, cols, x, key, n_groups): `key`
    numbers each (date, group) pair so one bincount sums every group of
    every date at once."""
    present = ~np.isnan(values) & (codes >= 0)[None, :]
    rows, cols = np.nonzero(present)
    n_groups = int(codes.max()) + 1 if codes.size else 0
    key = rows * n_groups + codes[cols]
    return rows, cols, values[rows, cols], key, n_groups


def _group_demean_rows(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    out = np.full_like(values, np.nan)
    rows, cols, x, key, n_groups = _group_cells(values, codes)
    if x.size == 0:
        return out
    size = values.shape[0] * n_groups
    sums = np.bincount(key, weights=x, minlength=size)
    counts = np.bincount(key, minlength=size)
    keep = counts[key] >= 2  # a group of one has no within-group position
    k = key[keep]
    out[rows[keep], cols[keep]] = x[keep] - sums[k] / counts[k]
    return out


# A date is solved by lstsq instead when an exposure barely varies on it
# (centred sum of squares under this share of the raw one) or is this close
# to a combination of the exposures before it (1 - R^2 below it): there the
# answer turns on lstsq's cut-off for small singular values.
_ILL_CONDITIONED = 1e-8


def residualize_rows(
    values: np.ndarray, exposures: List[np.ndarray], min_names: int
) -> np.ndarray:
    """Each row (a date) of `values` less its OLS fit on an intercept and
    the same row of each exposure: the per-date `residualize`, shared with
    the modeling pipeline's step of that name.

    Every date is solved at once. Centring each row on its usable names
    removes the intercept; each exposure, less its projection on the ones
    before it (modified Gram-Schmidt), is then projected out of the score.
    The residual is the least-squares one, and as accurate as lstsq's. A
    date with a near-constant or near-collinear exposure is solved by
    lstsq on its own."""
    out = np.full_like(values, np.nan)
    usable = ~np.isnan(values)
    for e in exposures:
        usable &= ~np.isnan(e)
    n = usable.sum(axis=1)
    fit = n >= len(exposures) + min_names
    if not fit.any():
        return out
    safe = np.maximum(n, 1)[:, None]

    def centred(x: np.ndarray) -> np.ndarray:
        filled = np.where(usable, x, 0.0)
        return np.where(usable, filled - filled.sum(axis=1)[:, None] / safe, 0.0)

    def along(direction: np.ndarray, target: np.ndarray, ss: np.ndarray) -> np.ndarray:
        return ((direction * target).sum(axis=1) / ss)[:, None] * direction

    resid = centred(values)
    closed = fit.copy()
    basis: List[Tuple[np.ndarray, np.ndarray]] = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for e in exposures:
            ec = centred(e)
            q = ec
            for b, b_ss in basis:
                q = q - along(b, q, b_ss)
            ec_ss = (ec * ec).sum(axis=1)
            q_ss = (q * q).sum(axis=1)
            raw_ss = (np.where(usable, e, 0.0) ** 2).sum(axis=1)
            closed &= (ec_ss > _ILL_CONDITIONED * raw_ss) & (
                q_ss > _ILL_CONDITIONED * ec_ss
            )
            basis.append((q, q_ss))
            resid = resid - along(q, resid, q_ss)
    cells = usable & closed[:, None]
    out[cells] = resid[cells]

    with single_threaded_blas():
        for i in np.flatnonzero(fit & ~closed):
            row = usable[i]
            design = np.column_stack(
                [np.ones(int(row.sum()))] + [e[i][row] for e in exposures]
            )
            coef, *_ = np.linalg.lstsq(design, values[i][row], rcond=None)
            out[i, row] = values[i][row] - design @ coef
    return out


# --------------------------------------------------------------------------
# diagnostics
# --------------------------------------------------------------------------


def _mean_row_correlation(a: np.ndarray, b: np.ndarray) -> Tuple[Optional[float], int]:
    """Mean over dates of the Pearson correlation of two rows; dates with
    fewer than 3 paired names or no dispersion are skipped."""
    corr = _row_corr(a, b)
    keep = ((~np.isnan(a) & ~np.isnan(b)).sum(axis=1) >= 3) & np.isfinite(corr)
    if not keep.any():
        return None, 0
    return float(np.mean(corr[keep])), int(keep.sum())


def _mean_group_r2(
    values: np.ndarray, codes: np.ndarray
) -> Tuple[Optional[float], int]:
    """Mean over dates of the R^2 of a regression of the row on group dummies
    (between-group sum of squares over total), mapped names only."""
    n_dates = values.shape[0]
    rows, cols, x, key, n_groups = _group_cells(values, codes)
    if x.size == 0:
        return None, 0
    size = n_dates * n_groups
    group_mean = (
        np.bincount(key, weights=x, minlength=size)
        / np.maximum(np.bincount(key, minlength=size), 1)
    )[key]
    count = np.bincount(rows, minlength=n_dates)
    date_mean = np.bincount(rows, weights=x, minlength=n_dates) / np.maximum(count, 1)
    total = np.bincount(rows, weights=(x - date_mean[rows]) ** 2, minlength=n_dates)
    within = np.bincount(rows, weights=(x - group_mean) ** 2, minlength=n_dates)
    mapped = np.full(values.shape, np.nan)
    mapped[rows, cols] = x
    keep = (count >= 3) & (total > 0.0) & _row_varies(mapped)
    if not keep.any():
        return None, 0
    r2 = np.maximum(0.0, 1.0 - within[keep] / total[keep])
    return float(np.mean(r2)), int(keep.sum())


# --------------------------------------------------------------------------
# public
# --------------------------------------------------------------------------


def normalize_scores(
    scores: pd.DataFrame,
    steps: Sequence[str],
    groups: Optional[Dict[str, str]] = None,
    exposures: Optional[Dict[str, pd.DataFrame]] = None,
    winsor_limits: Tuple[float, float] = (0.01, 0.99),
    min_names: int = 5,
) -> Dict[str, Any]:
    """
    Apply `steps` to `scores` in the order given, each date on its own.

    `scores` is a wide frame (ascending DatetimeIndex, one column per
    ticker). `groups` maps ticker -> group label (needed by `group_demean`,
    used by the diagnostics whenever given). `exposures` maps a name such as
    "low_beta" or "log_size" to a frame shaped like `scores`; it is
    reindexed to the scores' dates and tickers, so a cell it does not cover
    is missing. `min_names` is the smallest cross-section `zscore` scales
    and, plus the number of exposures, the smallest `residualize` fits.

    Returns `{"scores", "steps", "diagnostics", "warnings"}`. The
    diagnostics hold `exposure_correlation` ({name: mean per-date
    correlation of the final score with it}), `group_r2` (mean per-date R^2
    on the group dummies, None without groups), `n_nan_introduced` (cells
    that were numbers on the way in and NaN on the way out),
    `nan_introduced_by_step`, and the dates each mean was taken over.
    """
    frame = _check_panel(scores, "scores")
    min_names = _check_min_names(min_names)

    if isinstance(steps, str):
        raise ValidationError(
            f"steps={steps!r} is a string; pass a list of step names, e.g. "
            f"[{steps!r}]."
        )
    steps = [str(s) for s in steps]
    if not steps:
        raise ValidationError(f"steps=[] is empty. Name at least one of {list(STEPS)}.")
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise ValidationError(
            f"steps contains unknown step(s) {unknown}. The steps are "
            f"{list(STEPS)}."
        )
    repeated = sorted({s for s in steps if steps.count(s) > 1})
    if repeated:
        raise ValidationError(
            f"steps repeats {repeated}. Each step runs once; applying the same "
            "per-date transform twice is either a no-op or a mistake."
        )

    lower, upper = (float(v) for v in winsor_limits)
    if not (0.0 <= lower < upper <= 1.0):
        raise ValidationError(
            f"winsor_limits={tuple(winsor_limits)!r} is not 0 <= lower < upper "
            "<= 1. They are quantiles: (0.01, 0.99) clips the outer 1% each side."
        )

    if groups is not None and not isinstance(groups, dict):
        raise ValidationError(
            f"groups is a {type(groups).__name__}; pass a dict of ticker -> "
            "group label."
        )
    if "group_demean" in steps and not groups:
        raise ValidationError(
            "steps includes 'group_demean' but groups is empty. Pass a "
            "{ticker: sector} map (sector_groups builds one); a demean with no "
            "groups has nothing to demean within."
        )
    if exposures is not None and not isinstance(exposures, dict):
        raise ValidationError(
            f"exposures is a {type(exposures).__name__}; pass a dict of name -> "
            "DataFrame shaped like scores."
        )
    if "residualize" in steps and not exposures:
        raise ValidationError(
            "steps includes 'residualize' but exposures is empty. Pass a dict "
            "such as {'low_beta': frame, 'log_size': frame}, each shaped like "
            "scores."
        )

    exposure_values: Dict[str, np.ndarray] = {}
    for name, panel in (exposures or {}).items():
        checked = _check_panel(panel, f"exposures[{name!r}]")
        aligned = checked.reindex(index=frame.index, columns=frame.columns)
        if aligned.notna().to_numpy().sum() == 0:
            raise ValidationError(
                f"exposures[{name!r}] shares no dated ticker with scores. Its "
                "index and columns must be the scores' dates and tickers."
            )
        exposure_values[str(name)] = aligned.to_numpy(dtype=np.float64)

    codes = _group_codes(frame.columns, groups) if groups else None

    warnings: List[str] = []
    values = frame.to_numpy(dtype=np.float64)
    original_finite = ~np.isnan(values)
    nan_by_step: Dict[str, int] = {}

    for step in steps:
        before = ~np.isnan(values)
        if step == "winsorize":
            values = _winsorize_rows(values, lower, upper)
        elif step == "zscore":
            values = _zscore_rows(values, min_names)
        elif step == "rank":
            values = _rank_rows(values)
        elif step == "group_demean":
            values = _group_demean_rows(values, codes)
        else:
            values = residualize_rows(values, list(exposure_values.values()), min_names)
        introduced = int((before & np.isnan(values)).sum())
        nan_by_step[step] = introduced
        if introduced:
            warnings.append(
                _nan_reason(step, introduced, min_names, len(exposure_values))
            )

    if groups:
        warnings.append(
            "THE GROUPS ARE TODAY'S CLASSIFICATION, APPLIED TO EVERY DATE. A "
            "name that changed sector is recorded only where it sits now, and "
            "a name since acquired or delisted is not in the map, so the "
            "demean and the group R^2 remove today's sector from yesterday's "
            "scores."
        )
        unmapped = [str(c) for c, code in zip(frame.columns, codes) if code < 0]
        if unmapped:
            warnings.append(
                f"{len(unmapped)} of {frame.shape[1]} ticker(s) have no group "
                f"({unmapped[:5]}{'...' if len(unmapped) > 5 else ''}). "
                "group_demean makes them NaN and the group R^2 leaves them out; "
                "they are not pooled into an 'Unknown' group."
            )

    result = pd.DataFrame(values, index=frame.index, columns=frame.columns)

    exposure_corr: Dict[str, Optional[float]] = {}
    exposure_dates: Dict[str, int] = {}
    for name, ev in exposure_values.items():
        exposure_corr[name], exposure_dates[name] = _mean_row_correlation(values, ev)
    group_r2, group_dates = (
        _mean_group_r2(values, codes) if codes is not None else (None, 0)
    )

    diagnostics = {
        "exposure_correlation": exposure_corr,
        "exposure_correlation_dates": exposure_dates,
        "group_r2": group_r2,
        "group_r2_dates": group_dates,
        "n_nan_introduced": int((original_finite & np.isnan(values)).sum()),
        "nan_introduced_by_step": nan_by_step,
        "n_dates": int(frame.shape[0]),
        "n_names": int(frame.shape[1]),
    }
    return {
        "scores": result,
        "steps": list(steps),
        "diagnostics": diagnostics,
        "warnings": warnings,
    }


def _nan_reason(step: str, count: int, min_names: int, k: int) -> str:
    reasons = {
        "winsorize": "clipping does not remove values; this should not happen",
        "zscore": (
            f"their date had fewer than min_names={min_names} names or no "
            "dispersion, so there is no scale to divide by"
        ),
        "rank": "their date had a single name, and a one-name rank is not a measurement",
        "group_demean": (
            "the name has no group, or is the only name of its group on that "
            "date, and a group of one has no within-group position"
        ),
        "residualize": (
            "the name was missing an exposure, or its date had fewer than "
            f"k + min_names = {k} + {min_names} names with every exposure, too "
            "few to fit the regression with any precision"
        ),
    }
    return f"{step} made {count} score(s) NaN: {reasons[step]}."
