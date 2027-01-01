"""
Turning a continuous target into something a ranker can learn from, and
scoring the result.

WHY THIS EXISTS AT ALL. The pipeline judges a cross-sectional model on rank
IC — did it order the names correctly today — while every estimator in the
registry optimizes squared error or log loss. That mismatch is the reason to
add rankers: a learning-to-rank objective trains directly on the pairwise
ordering the scorecard measures, instead of fitting magnitudes and hoping the
ordering follows.

THE CONVERSION IS NOT OPTIONAL. Measured against LightGBM 4.5 and XGBoost
2.0, both rankers REJECT a continuous label outright:

    LightGBMError: label should be int type (met 0.810529) for ranking task
    XGBoostError:  ... (label must be graded relevance)

Shifting the returns to be non-negative does not help; the requirement is
integer relevance grades, not positivity. So a forward return has to become
a grade before a ranker can see it, and doing that badly is the easiest way
to make a ranker worse than the regression it replaced.

WHERE THE GRADES COME FROM. Within each date, independently: rank the
entities by the target and cut the ranking into `n_grades` equal buckets, 0
(worst) to n_grades-1 (best). Per date, because that is what the query group
IS — a ranker learns "AAPL should rank above MSFT *today*", and a grade
pooled across dates would silently be asking it to rank today's names against
last year's.

No leakage is introduced by this. The grades are a monotone transform of the
target within a date, and the target's own forward-looking-ness is already
handled by the embargo and the label-overlap purge.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling._grouping import grouped_order, grouped_rows
from standard_quant_tools.modeling.features.transforms import _ranks_and_counts

from .metrics import cross_sectional_ic, summarize_cross_sectional_ic


def relevance_grades(
    target: np.ndarray, dates: np.ndarray, n_grades: int = 8
) -> np.ndarray:
    """
    Integer relevance grades in [0, n_grades), assigned within each date.

    Ties take the same grade wherever the bucket boundary allows, because
    `rank(method="first")` would otherwise split genuinely equal targets
    across a boundary and teach the ranker an ordering that is not in the
    data. `method="average"` then flooring does that.

    A date with fewer entities than grades cannot fill the buckets. Rather
    than collapsing it to a couple of levels — which quietly changes what
    the objective is optimizing on those dates — its rows are graded across
    however many levels the cross-section supports.
    """
    if n_grades < 2:
        raise ValidationError(f"n_grades must be >= 2, got {n_grades}")
    target = np.asarray(target, dtype=float)
    dates = np.asarray(dates)
    if target.ndim != 1 or dates.ndim != 1:
        raise ValidationError("relevance_grades: target and dates must be 1-D.")
    if target.size != dates.size:
        raise ValidationError(
            f"target and dates must be the same length, got {target.size} and {dates.size}"
        )
    if target.size == 0:
        return np.empty(0, dtype=np.int32)

    # Share the panel rank kernel and its fallback. Undated rows were
    # dropped by groupby and receive grade zero, even when several exist.
    ranked, counted = _ranks_and_counts(
        pd.DataFrame({"target": target}, copy=False), dates
    )
    ranks = ranked.to_numpy(dtype=float)[:, 0]
    counts = counted.to_numpy(dtype=float)[:, 0]

    # Buckets are cut on the RANK, not on the value: a fat-tailed return
    # distribution would put almost every name in one value-bucket, which is
    # exactly the case a ranker is supposed to be robust to.
    levels = np.minimum(counts, float(n_grades))
    with np.errstate(invalid="ignore", divide="ignore"):
        scaled = (ranks - 1.0) * levels / counts
    scaled[pd.isna(dates) | np.isnan(scaled)] = 0.0
    grades = np.floor(scaled).astype(np.int32)
    return np.clip(grades, 0, n_grades - 1)


def group_sizes(dates: np.ndarray) -> np.ndarray:
    """
    Query-group sizes for a DATE-SORTED array, as both rankers want them.

    Both libraries take `group` as consecutive counts and assume the rows
    are already ordered by group — they do not check. Handing them counts
    computed from unsorted rows produces a model that silently trained on
    the wrong groupings, so the caller sorts first and this raises rather
    than trusting.
    """
    dates = np.asarray(dates)
    if dates.size == 0:
        return np.empty(0, dtype=np.int64)
    codes = pd.factorize(dates, sort=False)[0]
    boundaries = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    counts = np.diff(np.r_[boundaries, codes.size])
    if len(np.unique(codes[boundaries])) != len(boundaries):
        raise ValidationError(
            "group_sizes: rows are not sorted by date — a date appears in more "
            "than one run. Both rankers assume consecutive query groups and do "
            "not verify it, so this would train on the wrong groupings."
        )
    return counts.astype(np.int64)


def ndcg_at_k(
    scores: np.ndarray, grades: np.ndarray, dates: np.ndarray, k: int
) -> float:
    """
    Mean NDCG@k across dates — the metric the ranking objective optimizes.

    Reported alongside rank IC rather than instead of it, because they say
    different things. Rank IC weighs the whole cross-section equally; NDCG's
    logarithmic discount weighs the top of the ranking far more heavily,
    which is closer to how a long-only or concentrated book actually uses a
    score. A model can improve one and not the other, and knowing which is
    the point of reporting both.

    Dates whose ideal DCG is zero — every name at grade 0, so no ordering is
    better than any other — are skipped rather than scored 0.0, which would
    be indistinguishable from ranking them backwards.

    Names tied on score are taken in the order their rows arrive within
    the date, so the same rows always give the same number.
    """
    return _ndcg_by_k(scores, grades, dates, (k,))[k]


def _ndcg_by_k(
    scores: np.ndarray, grades: np.ndarray, dates: np.ndarray, ks: "tuple[int, ...]"
) -> Dict[int, float]:
    """
    Mean NDCG@k across dates for every k in `ks`, from one pass over the
    dates: each date's top max(ks) names by score are found once and every
    k reads a prefix of them.

    A row missing its date, score or grade takes no part. Ties on score
    are broken by row order within the date (first row first), which is
    what a stable sort gives; a date's ideal ordering sorts the grades
    themselves, where the tie order cannot change the sum.
    """
    for k in ks:
        if k < 1:
            raise ValidationError(f"k must be >= 1, got {k}")
    nan = {k: float("nan") for k in ks}
    if not ks:
        return nan
    date_values = np.asarray(dates)
    score = np.asarray(scores, dtype=float)
    grade = np.asarray(grades, dtype=float)
    if (
        score.ndim != 1
        or grade.shape != score.shape
        or date_values.shape != score.shape
    ):
        raise ValidationError(
            "ndcg_at_k: scores, grades and dates must be 1-D and the same length."
        )
    keep = ~(pd.isna(date_values) | np.isnan(score) | np.isnan(grade))
    if not keep.any():
        return nan
    if not keep.all():
        date_values, score, grade = date_values[keep], score[keep], grade[keep]
    codes = pd.factorize(date_values, sort=False)[0]
    order, bounds = grouped_order(codes)
    if order is not None:
        score, grade = score[order], grade[order]

    # Dates of one width share a sort and a reduction along contiguous
    # rows. Write into first-seen date order before the final mean, so
    # ragged panels retain the same floating-point summation order.
    sizes = np.diff(bounds)
    deepest = min(max(ks), int(sizes.max()))
    discount = 1.0 / np.log2(np.arange(2, deepest + 2))
    values = {k: np.empty(sizes.size) for k in ks}
    used = {k: np.zeros(sizes.size, dtype=bool) for k in values}
    for group in grouped_rows(sizes):
        size = int(sizes[group[0]])
        if size < 2:
            continue
        depth = min(deepest, size)
        # Bound scratch even for a single nearly-balanced panel. Never
        # allocate the rectangular product of all dates and the widest one.
        chunk = max(1, 262144 // size)
        offset = np.arange(size)
        for start in range(0, group.size, chunk):
            rows = group[start : start + chunk]
            indices = bounds[rows, None] + offset
            s = score[indices]
            g = grade[indices]
            if size > 256 and depth * 4 < size:
                # Pick the leading names in linear time for wide queries.
                # Equal scores across the cut need the full stable ordering
                # on that row, including ties at the first position.
                partial = np.argpartition(-s, depth, axis=1)[:, : depth + 1]
                leaders = np.sort(partial[:, :depth], axis=1)
                best = np.take_along_axis(s, leaders, axis=1)
                top = np.take_along_axis(
                    leaders, np.argsort(-best, axis=1, kind="stable"), axis=1
                )
                cut = np.take_along_axis(s, partial[:, depth:], axis=1)[:, 0]
                tied = best.min(axis=1) == cut
                if tied.any():
                    top[tied] = np.argsort(-s[tied], axis=1, kind="stable")[:, :depth]
                ideal = np.partition(g, size - depth, axis=1)[:, -depth:]
            else:
                top = np.argsort(-s, axis=1, kind="stable")[:, :depth]
                ideal = g
            gain = np.power(2.0, np.take_along_axis(g, top, axis=1)) - 1.0
            ideal_gain = np.power(2.0, np.sort(ideal, axis=1)[:, ::-1][:, :depth]) - 1.0
            for k, result in values.items():
                width = min(k, depth)
                denom = np.sum(ideal_gain[:, :width] * discount[:width], axis=1)
                valid = denom > 0
                numer = np.sum(gain[:, :width] * discount[:width], axis=1)
                used[k][rows] = valid
                result[rows[valid]] = numer[valid] / denom[valid]
    # Preserve NaN from an overflowing gain. Only zero-ideal queries and
    # singleton dates are absent from the mean.
    return {
        k: float(v[used[k]].mean()) if used[k].any() else float("nan")
        for k, v in values.items()
    }


def ranking_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    dates: np.ndarray,
    n_grades: int = 8,
    ks: "tuple[int, ...]" = (5, 10),
) -> Dict[str, float]:
    """
    Out-of-sample metrics for a ranking model.

    Deliberately NOT `regression_metrics`. A ranker's output is an ordering
    score on an arbitrary scale — LambdaRank is invariant to any monotone
    transform of it — so R2 and MAE against a return would be measuring the
    scale of a quantity that has none. Reporting them would invite exactly
    the comparison they cannot support.

    What is reported instead is what survives that invariance: the
    cross-sectional ICs, which depend only on the ordering, and NDCG, which
    is what the objective optimized.
    """
    y_true = np.asarray(y_true, dtype=float)
    scores = np.asarray(scores, dtype=float)
    dates = np.asarray(dates)

    metrics: Dict[str, float] = {}
    for method, prefix in (("pearson", "cs_ic"), ("spearman", "cs_rank_ic")):
        series = cross_sectional_ic(y_true, scores, dates, method)
        metrics.update(summarize_cross_sectional_ic(series, prefix))

    grades = relevance_grades(y_true, dates, n_grades)
    for k, value in _ndcg_by_k(scores, grades, dates, tuple(ks)).items():
        metrics[f"ndcg_at_{k}"] = value
    return metrics


def fold_ic_series(
    y_true: np.ndarray, scores: np.ndarray, dates: np.ndarray
) -> Dict[str, pd.Series]:
    """The per-date IC series a ranking fold contributes to the pooled OOS
    dispersion statistics, in the same shape the regression path returns."""
    return {
        "cs_ic": cross_sectional_ic(y_true, scores, dates, "pearson"),
        "cs_rank_ic": cross_sectional_ic(y_true, scores, dates, "spearman"),
    }
