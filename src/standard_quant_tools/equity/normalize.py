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

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from standard_quant_tools._blas import single_threaded_blas
from standard_quant_tools.error import ValidationError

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


def _winsorize_rows(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    out = values.copy()
    for i in range(values.shape[0]):
        row = values[i]
        finite = ~np.isnan(row)
        if finite.sum() < 2:
            continue
        lo, hi = np.quantile(row[finite], [lower, upper])
        out[i, finite] = np.minimum(np.maximum(row[finite], lo), hi)
    return out


def _zscore_rows(values: np.ndarray, min_names: int) -> np.ndarray:
    out = np.full_like(values, np.nan)
    for i in range(values.shape[0]):
        row = values[i]
        finite = ~np.isnan(row)
        if finite.sum() < min_names:
            continue
        x = row[finite]
        sd = float(np.std(x, ddof=1))
        if not sd > 0.0:
            continue
        out[i, finite] = (x - float(np.mean(x))) / sd
    return out


def _rank_rows(values: np.ndarray) -> np.ndarray:
    out = np.full_like(values, np.nan)
    for i in range(values.shape[0]):
        row = values[i]
        finite = ~np.isnan(row)
        n = int(finite.sum())
        if n < 2:
            continue
        ranks = pd.Series(row[finite]).rank(method="average").to_numpy()
        out[i, finite] = (ranks - 1.0) / (n - 1.0) - 0.5
    return out


def _group_codes(columns: Sequence[Any], groups: Dict[str, str]) -> np.ndarray:
    """An integer group code per column, -1 for a name with no group."""
    labels = sorted({str(v) for v in groups.values()})
    lookup = {label: k for k, label in enumerate(labels)}
    return np.array(
        [lookup[str(groups[c])] if c in groups else -1 for c in columns],
        dtype=np.int64,
    )


def _group_demean_rows(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    out = np.full_like(values, np.nan)
    for i in range(values.shape[0]):
        row = values[i]
        present = ~np.isnan(row) & (codes >= 0)
        for code in np.unique(codes[present]):
            members = present & (codes == code)
            if members.sum() < 2:
                continue
            x = row[members]
            out[i, members] = x - float(np.mean(x))
    return out


def residualize_rows(
    values: np.ndarray, exposures: List[np.ndarray], min_names: int
) -> np.ndarray:
    """Each row (a date) of `values` less its OLS fit on an intercept and
    the same row of each exposure: the per-date `residualize`, shared with
    the modeling pipeline's step of that name."""
    out = np.full_like(values, np.nan)
    k = len(exposures)
    with single_threaded_blas():
        for i in range(values.shape[0]):
            y = values[i]
            usable = ~np.isnan(y)
            for e in exposures:
                usable &= ~np.isnan(e[i])
            if usable.sum() < k + min_names:
                continue
            design = np.column_stack(
                [np.ones(int(usable.sum()))] + [e[i][usable] for e in exposures]
            )
            coef, *_ = np.linalg.lstsq(design, y[usable], rcond=None)
            out[i, usable] = y[usable] - design @ coef
    return out


# --------------------------------------------------------------------------
# diagnostics
# --------------------------------------------------------------------------


def _mean_row_correlation(a: np.ndarray, b: np.ndarray) -> Tuple[Optional[float], int]:
    """Mean over dates of the Pearson correlation of two rows; dates with
    fewer than 3 paired names or no dispersion are skipped."""
    corrs: List[float] = []
    for i in range(a.shape[0]):
        both = ~np.isnan(a[i]) & ~np.isnan(b[i])
        if both.sum() < 3:
            continue
        x = a[i][both] - a[i][both].mean()
        y = b[i][both] - b[i][both].mean()
        denom = math.sqrt(float(np.sum(x * x)) * float(np.sum(y * y)))
        if not denom > 0.0:
            continue
        corrs.append(float(np.sum(x * y)) / denom)
    if not corrs:
        return None, 0
    return float(np.mean(corrs)), len(corrs)


def _mean_group_r2(
    values: np.ndarray, codes: np.ndarray
) -> Tuple[Optional[float], int]:
    """Mean over dates of the R^2 of a regression of the row on group dummies
    (between-group sum of squares over total), mapped names only."""
    r2s: List[float] = []
    for i in range(values.shape[0]):
        row = values[i]
        present = ~np.isnan(row) & (codes >= 0)
        if present.sum() < 3:
            continue
        x = row[present]
        c = codes[present]
        total = float(np.sum((x - x.mean()) ** 2))
        if not total > 0.0:
            continue
        within = 0.0
        for code in np.unique(c):
            g = x[c == code]
            within += float(np.sum((g - g.mean()) ** 2))
        r2s.append(max(0.0, 1.0 - within / total))
    if not r2s:
        return None, 0
    return float(np.mean(r2s)), len(r2s)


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
