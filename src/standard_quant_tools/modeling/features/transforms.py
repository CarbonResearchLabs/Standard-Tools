"""Feature-column transforms applied inside dataset.builder / engine.py.
engine.py fits these on train-fold statistics only and applies the same
fitted stats to the test fold — never fit on the full frame first — the
leakage discipline validation/walk_forward.py's split boundary exists to
protect."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

# Optional native fast path, on the same terms as the rest of the package:
# the extension may be absent, and the Python below stays the reference
# implementation and the test oracle. Preprocessing was measured at 47-56%
# of a walk-forward run -- more than the estimator fit and the metrics
# combined -- which is why it is the part that got a kernel.
_cpp_core: Any = None
HAS_CPP = False
try:
    from standard_quant_tools import (
        _sqt_core as _cpp_core,  # type: ignore[attr-defined]
    )

    HAS_CPP = hasattr(_cpp_core, "fit_preprocess_stats")
except ImportError:
    pass

_WINSOR_LOW = 0.01
_WINSOR_HIGH = 0.99


def _date_codes(dates: np.ndarray) -> "tuple[np.ndarray, int]":
    """
    Integer date codes for a cross-sectional transform, and how many there are.

    `pd.factorize` codes a NaT date as -1, and the pandas paths below have
    always treated those rows as one more cross-section of their own -- a
    `groupby` or a sort sees -1 as just another key. The native kernels
    refuse a code outside [0, n_dates) instead (such a row used to come back
    as uninitialised memory), so the NaT rows are given that cross-section
    explicitly here: code `len(uniques)`, one past the real dates. Both
    backends then see the same groups and return the same values for them.
    """
    codes, uniques = pd.factorize(np.asarray(dates), sort=False)
    n_dates = int(len(uniques))
    missing = codes < 0
    if missing.any():
        codes = np.where(missing, n_dates, codes)
        n_dates += 1
    return codes.astype(np.int64), n_dates


def _native_matrix(frame: pd.DataFrame) -> Optional[np.ndarray]:
    """
    The frame as a float64 matrix, or None if it is not the shape the
    kernel accepts.

    Left in the order `to_numpy` returns it -- Fortran for a frame of one
    dtype, pandas' column block transposed. The kernels read either order
    in place and answer in the order they were given, and `_native_frame`
    wraps a Fortran result back into a frame without a copy, so no
    transposing copy is made on either side of the kernel.

    A non-numeric column is the disqualifying case: `to_numpy(dtype=float)`
    would raise on it, and the Python path handles it (or fails with a
    clearer message) perfectly well.
    """
    if frame.empty or frame.shape[1] == 0:
        return None
    try:
        return frame.to_numpy(dtype=np.float64)
    except (TypeError, ValueError):
        return None


def _native_frame(values: np.ndarray, like: pd.DataFrame) -> pd.DataFrame:
    """
    A kernel's fresh result as a frame with `like`'s index and columns.

    `copy=False` because nothing else holds `values`: a Fortran-ordered
    (rows, cols) array is exactly pandas' (cols, rows) block, so it is
    wrapped as it is. Without it pandas 3 copies the array into a new
    block -- 26 ms of a 119 ms fit-and-apply at 146,800 x 30, per frame.
    """
    return pd.DataFrame(values, index=like.index, columns=like.columns, copy=False)


# `winsorize`, `zscore_time_series` and `zscore_cross_sectional` all stood
# here and all three are gone -- which is the pattern worth noticing, not any
# one of them. `winsorize` had zero callers because `fit_preprocessing`
# below inlines the quantile-and-clip rather than calling the helper written
# for it, so the helper aged out while the operation stayed. Reach for this
# module's own functions before writing the arithmetic again.
#
# The other two went for a related reason. The second was the predecessor `standardize_cross_sectional` was
# built ON, left behind disagreeing with its own successor -- NaN for a
# constant cross-section where the successor gives 0.0. The first survived
# only because that one's docstring named it by contrast; with the contrast
# deleted it had no reference in the repo at all, no test and no mention in
# any document.
#
# The cross-sectional work lives in `standardize_cross_sectional`, which
# takes a whole frame rather than a column and carries the sigma clipping
# and the NaN rule that make it correct on a real panel.


def _column_quantiles(X: pd.DataFrame, lower: float, upper: float):
    """
    `{c: float(X[c].quantile(lower))}` and the same for `upper`, every
    column, the doubles those per-column calls return -- from one
    `X.quantile([lower, upper])`.

    Two `Series.quantile` calls per column were the whole of the fit; one
    frame call does every column and both bounds in one pass. pandas
    computes each column's quantiles with one numpy percentile call over
    that column, and with both bounds in the call the column is partitioned
    at both positions at once. That puts the same value at each position,
    but values that compare equal -- -0.0 and +0.0, or two NaNs -- can land
    in a different order, and an interpolated bound can then differ in its
    bits, though only when it is zero or NaN. Those bounds are recomputed
    the per-column way, so the state is the per-column state to the bit.

    Frames the frame call might treat differently from a column at a time
    -- repeated labels, where `X[c]` is itself a frame, or any column that
    is not float64 -- keep the per-column calls.
    """
    columns = X.columns
    one_call = (
        len(columns) > 0
        and columns.is_unique
        and all(dtype == np.float64 for dtype in X.dtypes)
    )
    if not one_call:
        return (
            {c: float(X[c].quantile(lower)) for c in columns},
            {c: float(X[c].quantile(upper)) for c in columns},
        )
    bounds = X.quantile([lower, upper]).to_numpy(dtype=np.float64)
    lo: Dict[Any, float] = {}
    hi: Dict[Any, float] = {}
    for k, c in enumerate(columns):
        low, high = bounds[0, k], bounds[1, k]
        if low == 0.0 or np.isnan(low):
            low = X[c].quantile(lower)
        if high == 0.0 or np.isnan(high):
            high = X[c].quantile(upper)
        lo[c] = float(low)
        hi[c] = float(high)
    return lo, hi


def _column_moments(column: pd.Series) -> tuple[float, float]:
    """Pooled mean and sample standard deviation with a unit flat scale."""
    mean, std = float(column.mean()), float(column.std())
    if not std or pd.isna(std):
        std = 1.0
    return mean, std


def _infinite_columns(frame: pd.DataFrame, matrix: Optional[np.ndarray]) -> List[str]:
    """Report counts per column, reusing the converted matrix when available."""
    if matrix is None:
        frame = frame.select_dtypes(include="number")
        if not frame.shape[1]:
            return []
        matrix = frame.to_numpy(dtype=np.float64)
    bad = np.isinf(matrix)
    if not bad.any():
        return []
    return [
        f"{col!r} ({int(count)})"
        for col, count in zip(frame.columns, bad.sum(axis=0))
        if count
    ]


def _refuse_infinite_training_values(
    train: pd.DataFrame, func: str
) -> Optional[np.ndarray]:
    """
    Refuse +/-inf in the rows a fit is computed from, on both backends.

    NaN is a missing value and the fit skips it. An infinity is not: it is
    an order statistic with no finite neighbour to interpolate towards and
    a value with no z-score. Whenever it sat at or next to a winsorize
    quantile the fitted bound came out infinite on one backend and NaN on
    the other -- the kernel's quantile answers +inf, pandas 2.x's
    interpolation forms inf - inf -- and either way the clipped mean was
    infinite, the scale fell back to 1.0 and every transformed value was
    -inf or NaN. That holds at the default 0.99 as well as at 1.0: one
    infinity among 50 rows sits in the interpolation bracket.

    Refusing is within the transform's contract: build_model_dataset
    already refuses an infinite feature ("a degenerate computation, not a
    missing one"), so no fold of a built dataset can hold one; this closes
    the same door for a frame handed to the fit directly.
    """
    # Object columns can contain ordinary numbers, including infinity.
    # Inspect the converted matrix on both paths and reuse it in the kernel.
    matrix = _native_matrix(train)
    named = _infinite_columns(train, matrix)
    if not named:
        return matrix
    raise ValidationError(
        f"{func}: the training rows hold infinite values in column(s) "
        f"{', '.join(named[:5])}{' and more' if len(named) > 5 else ''}. An "
        "infinity has no quantile to winsorize to and no z-score, so the "
        "fitted bounds, mean and scale would be infinite or undefined. Mark "
        "the value missing with NaN, which the fit skips, or repair or drop "
        "the rows."
    )


def fit_preprocessing(train: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    Fit per-column winsorize bounds (1st/99th percentile) + zscore
    mean/std on `train` only — the fold-boundary leakage discipline
    engine.py exists to enforce: these stats are computed once per fold
    from the training rows, then the SAME stats are applied to both train
    and test via apply_preprocessing, never refit on test.

    NaN is skipped. An infinite training value is refused on both backends
    -- see `_refuse_infinite_training_values`.
    """
    stats, _, _ = _fit_statistics(train, "fit_preprocessing")
    return stats


def _fit_statistics(train: pd.DataFrame, func: str) -> tuple[
    Dict[str, Dict[str, float]],
    Optional[np.ndarray],
    Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
]:
    """Fit once and keep the converted matrix and vectors for a fused apply."""
    matrix = _refuse_infinite_training_values(train, func)
    if HAS_CPP and matrix is not None:
        native = _cpp_core.fit_preprocess_stats(matrix, _WINSOR_LOW, _WINSOR_HIGH)
        lo = np.asarray(native["lo"], dtype=np.float64)
        hi = np.asarray(native["hi"], dtype=np.float64)
        mean = np.asarray(native["mean"], dtype=np.float64)
        std = np.asarray(native["std"], dtype=np.float64)
        stats = {
            col: {
                "lo": float(lo[i]),
                "hi": float(hi[i]),
                "mean": float(mean[i]),
                "std": float(std[i]),
            }
            for i, col in enumerate(train.columns)
        }
        return stats, matrix, (lo, hi, mean, std)

    lower, upper = _column_quantiles(train, _WINSOR_LOW, _WINSOR_HIGH)
    stats = {}
    for col in train.columns:
        clipped = train[col].clip(lower=lower[col], upper=upper[col])
        center, scale = _column_moments(clipped)
        stats[col] = {
            "lo": lower[col],
            "hi": upper[col],
            "mean": center,
            "std": scale,
        }
    return stats, None, None


def _check_preprocessing_stats(stats: Dict[str, Dict[str, float]]) -> None:
    """
    Refuse statistics no fit could have produced, on both backends alike.

    They arrive from a persisted preprocessing_stats.json, so they are not
    necessarily this module's own output. A std of 0 divided into +/-inf
    and NaN, a negative one flipped every sign, and lo > hi was answered
    differently by the two paths -- pandas' clip swaps the bounds, the
    kernel pinned every value to hi. NaN lo/hi/mean stay legal: they are
    what a fit reports for an all-NaN column, beside std = 1.0.
    """
    for col, s in stats.items():
        std, lo, hi = float(s["std"]), float(s["lo"]), float(s["hi"])
        if not (np.isfinite(std) and std > 0.0):
            raise ValidationError(
                f"apply_preprocessing: std for column {col!r} must be finite "
                f"and > 0, got {std}. Refit the statistics with "
                "fit_preprocessing, which never produces one."
            )
        if lo > hi:
            raise ValidationError(
                f"apply_preprocessing: column {col!r} has lo={lo} above "
                f"hi={hi}; the clip bounds must satisfy lo <= hi. Refit the "
                "statistics with fit_preprocessing."
            )


def apply_preprocessing(
    df: pd.DataFrame, stats: Dict[str, Dict[str, float]]
) -> pd.DataFrame:
    """Apply stats produced by fit_preprocessing (fit on train) to any
    frame — train or test — sharing the same feature columns."""
    if stats.get("legacy") is False:
        # The registry writes this marker for a pipeline the per-column
        # form cannot express; `{}` was written before, and `{}` here is
        # the identity, which read as 'no preprocessing'.
        raise ValidationError(
            "apply_preprocessing: this preprocessing_stats.json is a marker, "
            "not a transform: " + str(stats.get("note", ""))
        )
    _check_preprocessing_stats(stats)
    # The native path transforms the WHOLE matrix in one fused pass, so it
    # only applies when the frame is exactly the fitted columns in the
    # fitted order. A frame carrying extra columns, or a partial stats dict,
    # goes down the per-column path, which copies the untouched columns
    # through unchanged — that is a real calling convention here (the engine
    # passes df[feature_ids]) and not worth a second kernel.
    columns: List[str] = list(stats)
    if HAS_CPP and list(df.columns) == columns:
        matrix = _native_matrix(df)
        if matrix is not None:
            transformed = _cpp_core.apply_preprocess_stats(
                matrix,
                np.array([stats[c]["lo"] for c in columns], dtype=np.float64),
                np.array([stats[c]["hi"] for c in columns], dtype=np.float64),
                np.array([stats[c]["mean"] for c in columns], dtype=np.float64),
                np.array([stats[c]["std"] for c in columns], dtype=np.float64),
            )
            return _native_frame(transformed, df)

    out = df.copy()
    for col, s in stats.items():
        clipped = out[col].clip(lower=s["lo"], upper=s["hi"])
        out[col] = (clipped - s["mean"]) / s["std"]
    return out


def rank_within_date(frame: pd.DataFrame, dates: np.ndarray) -> pd.DataFrame:
    """
    Average rank of every value within its own date's cross-section.

    `Series.rank(method="average")` per column per date: 1-based, ties take
    the mean of the ordinals they span, NaN is skipped by the ranking and
    preserved in the output. A missing name does not shift the ranks of the
    names that are present.

    This is the one place in the modelling layer where VECTORISATION LOST.
    pandas' `groupby.rank` is already the good implementation -- a numpy
    rewrite measured 395 ms against its 407 ms at three columns, and slower
    at five -- so the only way past it was the kernel, which does the same
    work in 22 ms. That is why this exists as a kernel and almost nothing
    else in this layer does.

    Three callers rank within a date and each had its own copy of the
    pandas idiom: the ensemble combiner, the feature report's rank turnover,
    and the cross-sectional rank target.
    """
    if frame.empty or frame.shape[1] == 0:
        return frame.copy()

    codes, n_dates = _date_codes(dates)
    if HAS_CPP and hasattr(_cpp_core, "rank_by_date"):
        matrix = _native_matrix(frame)
        if matrix is not None:
            ranked = _cpp_core.rank_by_date(
                matrix,
                np.ascontiguousarray(codes),
                n_dates,
            )
            return _native_frame(ranked, frame)

    grouped = frame.groupby(codes, sort=False)
    return grouped.rank(method="average")


def _ranks_and_counts(
    frame: pd.DataFrame, dates: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share date codes and the count already computed while ranking."""
    if HAS_CPP and hasattr(_cpp_core, "_rank_and_counts"):
        matrix = _native_matrix(frame)
        if matrix is not None:
            codes, n_dates = _date_codes(dates)
            ranks, counts = _cpp_core._rank_and_counts(
                matrix, np.ascontiguousarray(codes), n_dates
            )
            return _native_frame(ranks, frame), _native_frame(counts, frame)
    return rank_within_date(frame, dates), cross_sectional_counts(frame, dates)


def cross_sectional_counts(frame: pd.DataFrame, dates: np.ndarray) -> pd.DataFrame:
    """
    How many entities carried a value for each column on each date.

    The companion to `rank_within_date`: a rank means nothing without the
    size of the cross-section it was taken in, and every caller needs both.
    """
    # The same codes rank_within_date uses, NaT rows included as their own
    # cross-section -- np.bincount would refuse factorize's raw -1.
    codes, n_dates = _date_codes(dates)
    values = frame.to_numpy(dtype=np.float64)
    present = ~np.isnan(values)
    counts = np.empty_like(values)
    for column in range(values.shape[1]):
        per_date = np.bincount(codes[present[:, column]], minlength=n_dates).astype(
            np.float64
        )
        counts[:, column] = per_date[codes]
    return pd.DataFrame(counts, index=frame.index, columns=frame.columns)


def fit_and_apply_preprocessing(
    train: pd.DataFrame, test: pd.DataFrame
) -> "tuple[pd.DataFrame, pd.DataFrame]":
    """
    Fit winsorize/zscore statistics on `train` and apply them to both,
    materialising each frame exactly ONCE.

    Identical in result to `fit_preprocessing` followed by two
    `apply_preprocessing` calls. It exists because that sequence
    materialises the training block twice, and `to_numpy` on a frame of
    more than one block is a full copy, paid per fold, on every fold of
    every walk-forward run and every candidate of every hyperparameter
    search.

    Falls back to the public pair whenever the fast path does not apply, so
    there is exactly one implementation of the arithmetic.
    """
    train_out, test_out, _stats = _fit_and_apply_with_stats(train, test)
    return train_out, test_out


def _fit_and_apply_with_stats(
    train: pd.DataFrame, test: pd.DataFrame
) -> "tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, float]]]":
    """
    The fused fit-and-apply, returning the fitted statistics as well.

    The preprocessing pipeline needs the statistics to persist as the fold
    state and the fused path to keep the single-copy saving above; this is
    the one function that provides both, and `fit_and_apply_preprocessing`
    is the public view of it.
    """
    stats, train_matrix, vectors = _fit_statistics(train, "fit_and_apply_preprocessing")
    if (
        train_matrix is not None
        and vectors is not None
        and list(train.columns) == list(test.columns)
    ):
        test_matrix = _native_matrix(test)
        if test_matrix is not None:
            return (
                _native_frame(
                    _cpp_core.apply_preprocess_stats(train_matrix, *vectors), train
                ),
                _native_frame(
                    _cpp_core.apply_preprocess_stats(test_matrix, *vectors), test
                ),
                stats,
            )
    return (
        apply_preprocessing(train, stats),
        apply_preprocessing(test, stats),
        stats,
    )


def standardize_cross_sectional(
    frame: pd.DataFrame, dates: np.ndarray, clip_sigma: float = 3.0
) -> pd.DataFrame:
    """
    Standardize every column WITHIN each date's cross-section.

    WHY THIS IS A DIFFERENT ANSWER, NOT A DIFFERENT FLAVOUR. Pooled
    z-scoring (fit_preprocessing) computes one mean and standard deviation
    over the whole training panel, which leaves the market factor sitting
    inside every feature: on a day the whole market rallies, every entity's
    momentum reads high together, and a model fed those features can score
    well by learning "today was an up day" rather than "this name is strong
    relative to its peers". For a model whose scorecard is cross-sectional
    IC, that is the wrong thing to have learned. Standardizing within the
    date removes the common component by construction, so what reaches the
    estimator is each entity's position relative to its peers that day.

    NO FOLD-BOUNDARY PROBLEM. Unlike the pooled statistics, these are not
    fitted on train and applied to test: each date is standardized using
    only its own cross-section, which is contemporaneous information — on
    the test date you genuinely do know every entity's features for that
    date. So there is nothing here to leak across the split.

    CLIPPING RATHER THAN QUANTILE WINSORIZING. The pooled path clips to the
    1st/99th percentile, which is meaningful over tens of thousands of
    pooled rows and meaningless within one date: the 1st percentile of a
    20-name cross-section is just its minimum, so "winsorizing" would clip
    the extreme observation to itself and do nothing at all. Clipping at
    `clip_sigma` standard deviations after standardizing is the transform
    that actually bounds an outlier at this sample size.

    A date whose cross-section is constant (or has one usable entity) has
    no dispersion to divide by; those rows become 0.0 — the value they are
    standardized to be, since every entity sits exactly at the mean.
    """
    # Validated on the PYTHON side so both paths agree. The native kernel
    # already rejects a negative clip_sigma; without this the same call
    # raised ValueError on a machine with the extension built and silently
    # skipped clipping on one without it -- a backend divergence, and the
    # kind that only shows up as two users getting different numbers.
    if not (clip_sigma >= 0.0):
        raise ValidationError(
            f"standardize_cross_sectional: clip_sigma must be >= 0, got "
            f"{clip_sigma}. Use 0.0 to disable clipping."
        )
    if frame.empty:
        return frame.copy()

    codes, n_dates = _date_codes(dates)
    if HAS_CPP and hasattr(_cpp_core, "standardize_by_date"):
        matrix = _native_matrix(frame)
        if matrix is not None:
            standardized = _cpp_core.standardize_by_date(
                matrix,
                np.ascontiguousarray(codes),
                n_dates,
                float(clip_sigma),
            )
            return _native_frame(standardized, frame)

    values = frame.to_numpy(dtype=np.float64, copy=True)
    order = np.argsort(codes, kind="stable")
    codes_sorted = codes[order]
    block = values[order]

    starts = np.flatnonzero(np.r_[True, codes_sorted[1:] != codes_sorted[:-1]])
    counts = np.diff(np.r_[starts, codes_sorted.size]).astype(np.float64)

    # Per-date mean and (ddof=1) standard deviation, one reduceat pass per
    # statistic over the whole block rather than a groupby per column.
    #
    # NaN IS SKIPPED BY THE MOMENTS AND PRESERVED IN THE OUTPUT. It did not
    # used to be: a plain reduceat propagates one NaN into the whole date's
    # mean, and the final non-finite sweep then mapped every entity in that
    # date to 0.0 -- so one missing name reported every OTHER name as
    # sitting exactly at the cross-sectional mean. That is the specific
    # fabricated observation panel_stats.hpp says this must not produce.
    #
    # It was known, deliberate and documented as a wart in panel_stats.cpp,
    # on the reasoning that "in practice it never fires: alignment drops NaN
    # rows before the panel reaches the engine." `load_external_panel` broke
    # that premise -- an externally computed panel keeps its warm-up NaNs --
    # so the wart became reachable and had to go.
    row_counts = counts.astype(np.int64)
    present = ~np.isnan(block)
    n_valid = np.add.reduceat(present, starts, axis=0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        total = np.add.reduceat(np.where(present, block, 0.0), starts, axis=0)
        mean = total / np.where(n_valid > 0.0, n_valid, np.nan)
        centered = block - np.repeat(mean, row_counts, axis=0)
        sum_sq = np.add.reduceat(
            np.where(present, centered * centered, 0.0), starts, axis=0
        )
        variance = sum_sq / np.maximum(n_valid - 1.0, 1.0)
        std = np.sqrt(variance)
        std = np.where(std > 0.0, std, np.nan)
        standardized = centered / np.repeat(std, row_counts, axis=0)

    # A PRESENT entity in a cross-section with no dispersion -- flat, or a
    # single usable name -- sits exactly at the mean, so it is 0.0 rather
    # than NaN, which would drop the whole date downstream. An ABSENT one
    # stays absent.
    standardized = np.where(
        present, np.where(np.isfinite(standardized), standardized, 0.0), np.nan
    )
    if clip_sigma > 0:
        np.clip(standardized, -clip_sigma, clip_sigma, out=standardized)

    out = np.empty_like(standardized)
    out[order] = standardized
    return pd.DataFrame(out, index=frame.index, columns=frame.columns)
