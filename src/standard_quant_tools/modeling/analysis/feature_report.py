"""
What a feature is worth, before any model is fitted.

The existing diagnostics answer "which columns did this estimator lean on",
read off `coef_` / `feature_importances_`. That is a statement about one fit,
in units that differ per estimator, and it cannot distinguish a feature that
carries real information from one the model happened to latch onto. It also
arrives too late to be useful: by then the features are already chosen.

This module answers the earlier question — *is this a good feature* — with
four things an agent can act on:

  DISTRIBUTION   how well populated and how well behaved the column is, and
                 how fast it turns over (a feature that reshuffles the
                 cross-section every day is expensive to trade even when it
                 predicts)
  PREDICTIVE     cross-sectional IC and ICIR, plus the decile spread and
                 monotonicity that say whether the relationship is usable or
                 just statistically present
  REDUNDANCY     which features are restatements of one another, so an agent
                 does not put four expressions of the same latent variable
                 into one model and read the split importances as four
                 separate findings
  LEAKAGE        whether the feature's information is actually available when
                 it claims to be

None of it needs a fitted model, so it runs on a dataset alone.

ONE HORIZON, FOR NOW. Everything here is measured against the panel's own
`target` column, because that is the only target a built dataset carries. The
more useful question — *at what horizon* is this feature predictive — needs
multi-horizon targets in the dataset first; the shape of this module is
deliberately per-(feature, target) so that becomes a loop rather than a
rewrite.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from standard_quant_tools._blas import single_threaded_blas
from standard_quant_tools.error import ValidationError
from standard_quant_tools.modeling.validation.metrics import (
    check_ic_method,
)

from ..features.base import require_predictor_columns, reserved_panel_column
from ..features.transforms import _ranks_and_counts
from ..specs import _parse_date
from ..validation import metrics as _metrics
from ..validation.metrics import cross_sectional_ic, summarize_cross_sectional_ic

try:
    # Series.corr's own reduction. pandas changed the Pearson arithmetic
    # between releases, so replacing it with np.corrcoef can move the result.
    from pandas.core.nanops import nancorr as _nancorr
except ImportError:  # pragma: no cover - private helper absent
    _nancorr = None

logger = logging.getLogger(__name__)

# |z| beyond this counts as an outlier for the coverage report. Deliberately
# wide: at 4 sigma a normal column contributes 0.006% of its rows, so anything
# materially above that is a real tail rather than a threshold artefact.
_OUTLIER_SIGMA = 4.0

# Deciles by default. Fewer buckets hide the shape; more of them put too few
# entities in each bucket to mean anything on a small universe.
_DEFAULT_QUANTILES = 10

# A feature must clear this |IC| at shift 0 before the leakage screen will
# flag it, and the margin is deliberately enormous next to what a real signal
# looks like. A rank IC of 0.02-0.03 is a respectable financial feature; 0.05
# is a good one. A feature that is actually reading its own answer produces
# something like 0.99. Setting the floor at 0.05 therefore separates the two
# cases by more than an order of magnitude, and the whole band where "leak"
# and "genuinely skilful" would be hard to tell apart sits below it.
#
# Set low (0.01 was tried) the screen fires on features whose IC is a few
# thousandths — noise, where the shape of the curve means nothing.
_LEAKAGE_MIN_ABS_IC = 0.05

# Above this self-correlation across the shift window, advancing the feature
# cannot reveal much because the feature barely moved. A flat curve is then
# explained by persistence, not by leakage, and the screen abstains.
_LEAKAGE_MAX_PERSISTENCE = 0.95


def _require_columns(panel: pd.DataFrame, feature_ids: Sequence[str]) -> None:
    missing = [c for c in ("date", "entity", "target") if c not in panel.columns]
    if missing:
        raise ValidationError(
            f"feature report: panel is missing required column(s) {missing}. "
            "Pass the frame returned by build_model_dataset under 'panel'."
        )
    unknown = [f for f in feature_ids if f not in panel.columns]
    if unknown:
        raise ValidationError(
            f"feature report: panel has no column(s) {unknown}. "
            f"Available: {sorted(c for c in panel.columns if not reserved_panel_column(c))}"
        )


def _named_once(
    panel: pd.DataFrame,
    feature_ids: Sequence[str],
    caller: str,
    field: str = "feature_ids",
) -> None:
    """
    Refuse a feature named twice, in the request or in the panel.

    A feature is one column. Asked for twice, `panel[list(feature_ids)]`
    returns the column twice, the correlation matrix carries the label
    twice, and a lookup by name returns a frame where a number was
    expected -- which surfaced as pandas' "truth value of a DataFrame is
    ambiguous" from inside the redundancy clustering, naming neither the
    feature nor the argument. A panel with two columns under one name
    reaches the same lookup the same way. The tool doors refuse a repeated
    name in their schemas; this is the same rule for a direct caller.
    """
    # Standalone redundancy reports also serve ordinary factor matrices,
    # where a column such as "event" can be a genuine factor name.
    if "target" in panel and "date" in panel and "entity" in panel:
        require_predictor_columns(feature_ids, caller)
    counts = Counter(feature_ids)
    repeated = sorted(str(name) for name, n in counts.items() if n > 1)
    if repeated:
        raise ValidationError(
            f"{caller}: {field} names {repeated} more than once. Each feature "
            "is one column of the panel; list it once."
        )
    labels = panel.columns[panel.columns.duplicated(keep=False)]
    doubled = sorted({str(name) for name in labels if name in counts})
    if doubled:
        raise ValidationError(
            f"{caller}: the panel has more than one column named {doubled}. "
            "A feature is one column, so a name must pick out exactly one; "
            "drop or rename the copies."
        )


def _panel_dates(frame: pd.DataFrame, caller: str) -> pd.Series:
    """
    The panel's `date` column as timestamps, or a refusal naming it.

    `pd.to_datetime` raises its own parse error on a value it cannot read,
    which names the offending string but neither the column nor the
    function that was asked.
    """
    column = frame["date"]
    try:
        return pd.to_datetime(column)
    except (ValueError, TypeError):
        pass
    try:
        coerced = pd.to_datetime(column, errors="coerce")
        unread = column[coerced.isna() & column.notna()]
        sample = f" such as {[str(v) for v in unread.head(3)]}" if len(unread) else ""
    except (ValueError, TypeError):
        sample = ""
    raise ValidationError(
        f"{caller}: the panel's 'date' column holds values{sample} that do "
        "not parse as dates. Give every row a date, as a timestamp or a "
        "YYYY-MM-DD string."
    )


def _boundary_date(value: Any, field: str, caller: str, dates: Any) -> pd.Timestamp:
    """
    A date that splits the panel, parsed by the same rule the tool doors
    apply to it, or a refusal naming the argument.

    Parsed by `specs._parse_date`, so a direct call and a tool call accept
    and refuse exactly the same strings. Two cases matter beyond a plain
    typo: an empty string, which parses without raising to NaT and then
    compares false against every date -- a split with nothing on either
    side, or a holdout window with no dates in it -- and a date carrying a
    time zone the panel's dates do not (or the reverse), which cannot be
    compared with them at all.
    """
    try:
        parsed = _parse_date(value, field)
    except ValueError:
        raise ValidationError(
            f"{caller}: {field}={value!r} is not a date. Give it as "
            f"YYYY-MM-DD, or leave {field} unset for the default."
        ) from None
    # `dates` is the parsed column (a Series) or its sorted distinct values
    # (a DatetimeIndex); the zone lives in a different place on each.
    panel_tz = dates.tz if isinstance(dates, pd.DatetimeIndex) else dates.dt.tz
    if parsed.tzinfo is not None and panel_tz is None:
        raise ValidationError(
            f"{caller}: {field}={value!r} carries a time zone and the panel's "
            "dates do not, so the two cannot be compared. Give it as a plain "
            "YYYY-MM-DD."
        )
    if parsed.tzinfo is None and panel_tz is not None:
        raise ValidationError(
            f"{caller}: {field}={value!r} has no time zone and the panel's "
            f"dates are in {panel_tz}, so the two cannot be compared. Give it "
            f"in the panel's zone, e.g. {parsed.tz_localize(panel_tz).isoformat()!r}."
        )
    return parsed


def _safe(value: Any) -> float:
    """A float that survives JSON, with non-finite mapped to NaN."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


# ── Distribution ──────────────────────────────────────────────────────────


def feature_distribution_stats(
    panel: pd.DataFrame, feature_ids: Sequence[str]
) -> Dict[str, Dict[str, float]]:
    """
    How well populated and how well behaved each feature is.

    `autocorrelation` is measured WITHIN each entity and averaged, not over
    the stacked column: a pooled autocorrelation over a long panel mostly
    measures the fact that consecutive rows belong to different entities.

    `turnover` is the mean absolute change in an entity's within-date rank
    between consecutive dates, normalized so 0 means the ordering never moves
    and 1 means it is redrawn at random each day. It belongs in a feature
    report because it is the part of a feature's cost that IC cannot see: two
    features with the same IC and very different turnover are not equally
    useful, and the fast one may not survive its own trading costs.
    """
    _named_once(panel, feature_ids, "feature_distribution_stats")
    out: Dict[str, Dict[str, float]] = {}
    n_rows = len(panel)
    grouped = panel.groupby("entity", sort=False)
    turnover = None

    for feature in feature_ids:
        column = panel[feature]
        present = column.notna()
        n_present = int(present.sum())
        values = column[present]

        if n_present == 0:
            out[feature] = {
                "coverage": 0.0,
                "n_missing": float(n_rows),
                "mean": float("nan"),
                "std": float("nan"),
                "skew": float("nan"),
                "kurtosis": float("nan"),
                "outlier_rate": float("nan"),
                "autocorrelation": float("nan"),
                "turnover": float("nan"),
            }
            continue

        std = float(values.std())
        if std > 0 and np.isfinite(std):
            z = (values - float(values.mean())) / std
            outlier_rate = float((z.abs() > _OUTLIER_SIGMA).mean())
        else:
            # A constant column has no dispersion, so nothing can be an
            # outlier in it. 0.0 is the answer, not "undefined".
            outlier_rate = 0.0

        # On one BLAS thread: from pandas 3.1 an autocorrelation is np.dot
        # products, which OpenBLAS splits across threads above 10,000
        # terms, and one entity's 12,000 dates took other last bits at two
        # threads than at one.
        with single_threaded_blas():
            if (
                _nancorr is not None
                and column.dtype == np.dtype("float64")
                and not isinstance(panel["entity"].dtype, pd.CategoricalDtype)
            ):
                # groupby.indices preserves the entity and observation order.
                # Slice the original adjacent pairs *before* removing missing
                # values, just as s.corr(s.shift(1)) does for each group.
                array = column.to_numpy()
                correlations = []
                for rows in grouped.indices.values():
                    group = array[rows]
                    correlations.append(_nancorr(group[1:], group[:-1]))
                autocorr = pd.Series(correlations, dtype=float)
            else:
                autocorr = grouped[feature].apply(lambda s: s.autocorr(lag=1))
        if turnover is None:
            turnover = _RankTurnover(panel)
        out[feature] = {
            "coverage": _safe(n_present / n_rows) if n_rows else 0.0,
            "n_missing": float(n_rows - n_present),
            "mean": _safe(values.mean()),
            "std": _safe(std),
            "skew": _safe(values.skew()),
            "kurtosis": _safe(values.kurt()),
            "outlier_rate": _safe(outlier_rate),
            "autocorrelation": _safe(autocorr.mean()),
            "turnover": _safe(turnover(column)),
        }
    return out


class _RankTurnover:
    """Mean absolute change in normalized rank, ordered once per panel.

    Sorting the keys once and taking the rows carrying a rank produces
    the same entity/date order as dropping missing ranks before each sort.
    Average ranks within a date are independent of that row order.
    """

    def __init__(self, panel: pd.DataFrame) -> None:
        keys = panel[["entity", "date"]].reset_index(drop=True).dropna()
        keys = keys.sort_values(["entity", "date"])
        self.rows = keys.index.to_numpy()
        self.entity = pd.factorize(keys["entity"])[0]
        self.dates = keys["date"].to_numpy()

    def __call__(self, column: pd.Series) -> float:
        if not self.rows.size:
            return float("nan")
        values = column.iloc[self.rows]
        dates, entity = self.dates, self.entity
        # Some object columns only convert to float after dropping pd.NA.
        if values.dtype == object:
            present = values.notna().to_numpy()
            values, dates, entity = values[present], dates[present], entity[present]
        ranks, counts = _ranks_and_counts(values.to_frame(), dates)
        rank, count = ranks.iloc[:, 0], counts.iloc[:, 0]
        # A missing observation or a date with only one name contributes no
        # rank. Bridge the gap to the preceding usable rank for that entity.
        valid = ((count > 1) & rank.notna()).to_numpy()
        if not valid.any():
            return float("nan")
        normalized = (rank[valid] - 1.0) / (count[valid] - 1.0)
        # Retain pandas' reduction for extension dtypes such as Float64.
        delta = normalized.groupby(entity[valid], sort=False).diff().abs()
        return float(delta.mean()) if delta.notna().any() else float("nan")


# ── Predictive ────────────────────────────────────────────────────────────


def feature_predictive_stats(
    panel: pd.DataFrame,
    feature_ids: Sequence[str],
    *,
    n_quantiles: int = _DEFAULT_QUANTILES,
) -> Dict[str, Dict[str, float]]:
    """
    Cross-sectional IC, ICIR, and the decile shape behind them.

    The IC comes from the same `cross_sectional_ic` the engine reports models
    on — deliberately, so a feature's standalone number and a model's number
    are the same quantity, computed by the same (native-accelerated) code.

    IC alone does not say whether a relationship is usable. A feature can have
    a respectable rank IC while all of it lives in one tail, which is a very
    different proposition from a relationship that holds across the whole
    cross-section. So two more numbers come with it:

      quantile_spread  mean target in the top bucket minus the bottom one,
                       in target units — what a long-short on this feature
                       alone would have captured per period, before costs
      monotonicity     rank correlation between bucket index and bucket mean,
                       which is 1.0 for a cleanly ordered relationship and
                       near 0 for one that is real but not monotone

    A feature with a good IC, a good spread and poor monotonicity is telling
    you it works at the extremes and not in the middle. That is worth knowing
    before it goes into a linear model.
    """
    _named_once(panel, feature_ids, "feature_predictive_stats")
    dates = panel["date"].to_numpy()
    # Factorized once for every feature's two ICs rather than inside each
    # of them. Sorted codes factorize to themselves, so every per-date IC is
    # the number it was; only the series' index becomes the code, and the
    # summary reads none of it. A missing date keeps the dates themselves,
    # whose -1 code cross_sectional_ic refuses as it always did.
    codes = pd.factorize(dates, sort=True)[0]
    if not (codes < 0).any():
        dates = codes
    target = panel["target"].to_numpy(dtype=float)
    out: Dict[str, Dict[str, float]] = {}

    for feature in feature_ids:
        values = panel[feature].to_numpy(dtype=float)
        stats: Dict[str, float] = {}
        # Note the argument order: cross_sectional_ic(y_true, y_pred, ...) is
        # symmetric in the correlation, so passing the feature as the
        # "prediction" is exactly the right reading — this asks how well the
        # feature alone would have ranked the cross-section.
        for method, prefix in (("pearson", "ic"), ("spearman", "rank_ic")):
            series = cross_sectional_ic(target, values, dates, method)
            summary = summarize_cross_sectional_ic(series, prefix)
            stats.update({k: _safe(v) for k, v in summary.items()})
        stats.update(_quantile_shape(panel, feature, n_quantiles))
        out[feature] = stats
    return out


def _first_ranks_by_date(
    values: np.ndarray, date_codes: np.ndarray, n_dates: int
) -> "tuple[np.ndarray, np.ndarray]":
    """
    Each row's 1-based rank within its date, ties broken by row order, and
    the size of that date -- `rank(method="first")` per date.

    Sorted as one (dates x widest date) grid, each date's rows in row order
    along its line and the short lines padded with +inf at the end: a
    stable sort along the lines orders each date by value and then by row,
    as a lexsort on (date, value, row) does, and a pad sorts after every
    value, an infinite one included, because it comes after it in the line.
    The lexsort it replaces took 28 ms of a 37 ms `_quantile_shape` at 907
    dates x 100 entities; the whole call is now 16 ms. A grid more than four times the rows -- one wide date among
    many narrow ones -- is ranked by the lexsort instead. NaN is not
    expected: callers drop it first.
    """
    n_rows = values.size
    sizes = np.bincount(date_codes, minlength=n_dates)
    width = int(sizes.max()) if n_rows else 0
    if n_dates * width > 4 * n_rows:
        positions = np.arange(n_rows)
        order = np.lexsort((positions, values, date_codes))
        ordered_codes = date_codes[order]
        starts = np.flatnonzero(np.r_[True, ordered_codes[1:] != ordered_codes[:-1]])
        run = np.diff(np.r_[starts, n_rows])
        within = np.empty(n_rows, dtype=np.int64)
        within[order] = positions - np.repeat(starts, run) + 1
        return within, sizes[date_codes]
    by_date = np.argsort(date_codes, kind="stable")
    starts = np.cumsum(sizes) - sizes
    slot = np.empty(n_rows, dtype=np.int64)
    slot[by_date] = np.arange(n_rows) - np.repeat(starts, sizes)
    grid = np.full((n_dates, width), np.inf)
    grid[date_codes, slot] = values
    order = np.argsort(grid, axis=1, kind="stable")
    ranks = np.empty((n_dates, width), dtype=np.int64)
    np.put_along_axis(
        ranks, order, np.broadcast_to(np.arange(1, width + 1), (n_dates, width)), axis=1
    )
    return ranks[date_codes, slot], sizes[date_codes]


def _quantile_shape(
    panel: pd.DataFrame, feature: str, n_quantiles: int
) -> Dict[str, float]:
    """Bucket each date's cross-section by the feature, then look at the
    average target per bucket across dates."""
    frame = panel[["date", feature, "target"]].dropna()
    if frame.empty:
        return {
            "quantile_spread": float("nan"),
            "monotonicity": float("nan"),
            "n_quantiles": float(n_quantiles),
        }

    # Rank-then-cut rather than qcut on raw values: a feature with heavy
    # ties (a discretized or clipped column) makes qcut raise or produce
    # unequal buckets, and the rank is what the bucketing means anyway.
    #
    # Done as one segmented sort rather than `groupby(...).transform(fn)`
    # with a Python callable, which pandas invokes once per date and which
    # measured at 78 s of a 96 s `feature_predictive_stats` call over 40
    # features. The rank is `rank(method="first")`: ties break by order of
    # appearance within the date.
    values = frame[feature].to_numpy(dtype=float)
    date_codes, date_index = pd.factorize(frame["date"], sort=True)
    within, per_row_size = _first_ranks_by_date(values, date_codes, len(date_index))

    with np.errstate(invalid="ignore"):
        buckets = np.clip(
            np.ceil(within * n_quantiles / per_row_size), 1, n_quantiles
        ).astype(float)
    # A date with fewer entities than buckets cannot be cut into them.
    buckets[per_row_size < n_quantiles] = np.nan
    kept = ~np.isnan(buckets)
    if not kept.any():
        return {
            "quantile_spread": float("nan"),
            "monotonicity": float("nan"),
            "n_quantiles": float(n_quantiles),
        }

    # Mean target per bucket per date, then averaged over dates — not a
    # single pooled mean per bucket. Pooling would weight dates by how many
    # entities they happened to carry.
    #
    # Keyed on integers: the date's sorted code and the bucket, in one
    # number that sorts as the (date, bucket) pair does. Each group holds
    # the same rows in the same order as a groupby on the date column and
    # the bucket, so every mean is the same number, without hashing the
    # dates a second time.
    stride = int(n_quantiles) + 1
    key = date_codes[kept].astype(np.int64) * stride + buckets[kept].astype(np.int64)
    target = frame["target"]
    per_date = (target if kept.all() else target[kept]).groupby(key).mean()
    bucket_of_group = (per_date.index.to_numpy() % stride).astype(float)
    bucket_means = (
        pd.Series(per_date.to_numpy()).groupby(bucket_of_group).mean().sort_index()
    )
    if len(bucket_means) < 2:
        return {
            "quantile_spread": float("nan"),
            "monotonicity": float("nan"),
            "n_quantiles": float(n_quantiles),
        }

    spread = float(bucket_means.iloc[-1] - bucket_means.iloc[0])
    monotonicity = float(
        pd.Series(bucket_means.index.astype(float)).corr(
            pd.Series(bucket_means.to_numpy()), method="spearman"
        )
    )
    return {
        "quantile_spread": _safe(spread),
        "monotonicity": _safe(monotonicity),
        "n_quantiles": float(len(bucket_means)),
    }


# ── Redundancy ────────────────────────────────────────────────────────────

#: VIF at or above this is named in `collinear`, with what explains it. The
#: lower of the two conventional lines ("exceeds 5 or 10", James, Witten,
#: Hastie & Tibshirani, ISLR 2013, s.3.3.3): the other features explain at
#: least 80% of the feature's variance.
VIF_NOTE = 5.0

#: VIF at or above this carries an action in the warnings ("in excess of
#: 10", Kutner, Nachtsheim, Neter & Li, ALSM 5th ed., s.10.5): 90% of the
#: feature's variance is the others'.
VIF_ACTION = 10.0

#: Condition number (largest over smallest eigenvalue of the correlation
#: matrix) at or above which every tool warns. Montgomery, Peck & Vining
#: (s.9.4) read 100-1000 as moderate-to-strong and past 1000 as severe on
#: this scale. Belsley's line of 30 is for the condition INDEX, the square
#: root of this number (30 there is 900 here); the redundancy tool used to
#: draw it at 30 on this scale and warned at a condition index of 5.5.
CONDITION_WARN = 1000.0

#: An eigenvalue at or below the largest times this is zero: the matrix is
#: singular. A correlation matrix with an exact linear dependency comes
#: out of eigvalsh with a smallest eigenvalue of 1e-16 or so rather than
#: 0, which read as a finite condition number of ~1e16 and, through pinv,
#: as VIFs below 1 (an exact copy came out at 0.25).
_SINGULAR_RTOL = 1e-12

#: A feature loading above this on an eigenvector of a zero eigenvalue is
#: part of the exact dependency; below it, it is rounding.
_NULL_LOADING = 1e-8

#: `explained_by` stops at the shortest prefix of the other features
#: (strongest partial correlation first) whose regression reaches this
#: share of the full R-squared, and never lists more than `_EXPLAINED_CAP`.
_EXPLAINED_SHARE = 0.90
_EXPLAINED_CAP = 5


def _abs_rank_ic(stats: Dict[str, Dict[str, float]], feature: str) -> float:
    """|rank IC| of one feature, 0.0 where it is missing or not finite."""
    value = (stats.get(feature) or {}).get("rank_ic_mean")
    return abs(float(value)) if value is not None and np.isfinite(value) else 0.0


def cluster_representative(
    members: Sequence[str], predictive: Dict[str, Dict[str, float]]
) -> str:
    """
    The member of a cluster worth keeping: the strongest |rank IC|, ties
    broken by the FIRST name alphabetically.

    Written as a sort rather than a `max` because `max` on a (value, name)
    key breaks ties toward the LAST name, and two tools would then
    contradict each other on any exact restatement -- which is precisely
    the case a cluster exists to report. A missing or non-finite IC counts
    as 0.0, so it cannot win on a NaN comparison.
    """
    return sorted(members, key=lambda f: (-_abs_rank_ic(predictive, f), f))[0]


def cluster_records(
    clusters: Sequence[Sequence[str]],
    correlation: Dict[str, Dict[str, float]],
    predictive: Dict[str, Dict[str, float]],
) -> List[Dict[str, Any]]:
    """
    The redundancy clusters as `get_feature_redundancy` and
    `select_features` both publish them: sorted members, a representative,
    the strongest pairwise correlation inside the group, and the size.

    ONE builder for both tools. It was written twice, once in each, and two
    tools that resolve the same clusters on the same panel must not be able
    to drift apart: an agent that called both and got two different drop
    lists would have no way to tell which to believe.

    `max_abs_correlation` is None for a single-member cluster. It used to
    be 1.0, which is the value that means "an exact restatement" -- the
    opposite of a feature that restates nothing.
    """
    records: List[Dict[str, Any]] = []
    for members in clusters:
        members = sorted(members)
        pairs = [
            abs(correlation.get(a, {}).get(b, 0.0))
            for a in members
            for b in members
            if a != b
        ]
        records.append(
            {
                "members": members,
                "representative": cluster_representative(members, predictive),
                "max_abs_correlation": max(pairs) if pairs else None,
                "size": len(members),
            }
        )
    records.sort(key=lambda record: (-record["size"], record["representative"]))
    return records


def _explained_r2(matrix: np.ndarray, i: int, chosen: List[int], exact: bool) -> float:
    """R-squared of feature i regressed on the `chosen` features, from the
    correlation matrix alone. A least-squares solve when the chosen block
    may itself be singular."""
    r = matrix[i, chosen]
    block = matrix[np.ix_(chosen, chosen)]
    if exact:
        coef = np.linalg.lstsq(block, r, rcond=None)[0]
    else:
        coef = np.linalg.solve(block, r)
    return float(r @ coef)


def _collinear_entry(
    names: List[str],
    matrix: np.ndarray,
    i: int,
    vif: Optional[float],
    order: List[int],
    partial: Dict[int, Optional[float]],
    in_cluster: bool,
) -> Dict[str, Any]:
    """One feature of the `collinear` block. `order` ranks the other
    features by how much of this one they explain on their own terms;
    `explained_by` is its shortest prefix that reaches 90% of the full
    R-squared."""
    exact = vif is None
    full = 1.0 if exact else 1.0 - 1.0 / vif
    chosen: List[int] = []
    for j in order[:_EXPLAINED_CAP]:
        chosen.append(j)
        if _explained_r2(matrix, i, chosen, exact) >= _EXPLAINED_SHARE * full:
            break
    others = [j for j in range(len(names)) if j != i]
    strongest = max(abs(float(matrix[i, j])) for j in others)
    return {
        "feature": names[i],
        "vif": vif,
        "r_squared": full,
        "vif_from_strongest_pair": (
            1.0 / (1.0 - strongest**2) if 1.0 - strongest**2 > _SINGULAR_RTOL else None
        ),
        "in_cluster": in_cluster,
        "explained_by": [
            {
                "feature": names[j],
                "partial_correlation": partial.get(j),
                "correlation": float(matrix[i, j]),
            }
            for j in chosen
        ],
    }


def _collinear_block(
    names: List[str],
    matrix: np.ndarray,
    inverse: Optional[np.ndarray],
    vif: Dict[str, Optional[float]],
    null_vectors: Optional[np.ndarray],
    clustered: set,
) -> List[Dict[str, Any]]:
    """
    Every feature whose VIF is at or above `VIF_NOTE`, or infinite, highest
    first, with what explains it.

    Pairwise clustering cannot see a feature that is nearly a combination
    of several others when no single pair is close: on the live panel
    rsi_14 has VIF 7.46 and no pair reaches 0.9, so `redundant_features`
    came back empty beside it. This names the others behind each such VIF:
    ordered by |partial correlation| (the correlation left between the two
    once every other feature is held fixed, read off the inverse
    correlation matrix), the shortest prefix whose regression reaches 90%
    of the full R-squared, never more than five. `vif_from_strongest_pair`
    is the VIF that feature's single strongest pair would give alone; the
    gap between it and `vif` is the part no pairwise view shows.

    For a feature in an exact linear dependency (VIF infinite, reported as
    None) the partial correlations are undefined; `explained_by` then
    orders the other members of the dependency by their weight in it.
    """
    entries: List[Dict[str, Any]] = []
    index = {name: k for k, name in enumerate(names)}
    projector = (
        null_vectors @ null_vectors.T
        if null_vectors is not None and null_vectors.size
        else None
    )
    for name in names:
        i = index[name]
        value = vif.get(name, float("nan"))
        if value is None:
            # Part of an exact dependency: the others in it, heaviest first.
            weight = np.abs(projector[i]) if projector is not None else None
            partners = [
                j for j in range(len(names)) if j != i and vif.get(names[j]) is None
            ]
            partners.sort(
                key=lambda j: (-float(weight[j]), -abs(float(matrix[i, j])), names[j])
            )
            entries.append(
                _collinear_entry(
                    names, matrix, i, None, partners, {}, name in clustered
                )
            )
            continue
        if not np.isfinite(value) or value < VIF_NOTE or inverse is None:
            continue
        others = [j for j in range(len(names)) if j != i]
        partial: Dict[int, Optional[float]] = {}
        for j in others:
            scale = float(inverse[i, i] * inverse[j, j])
            partial[j] = (
                float(-inverse[i, j] / np.sqrt(scale))
                if scale > 0 and np.isfinite(scale)
                else None
            )
        others.sort(key=lambda j: (-abs(partial[j] or 0.0), names[j]))
        entries.append(
            _collinear_entry(
                names, matrix, i, float(value), others, partial, name in clustered
            )
        )
    entries.sort(
        key=lambda e: (
            e["vif"] is not None,
            -(e["vif"] if e["vif"] is not None else 0.0),
            e["feature"],
        )
    )
    return entries


def redundancy_report(
    panel: pd.DataFrame,
    feature_ids: Sequence[str],
    *,
    cluster_threshold: float = 0.9,
) -> Dict[str, Any]:
    """
    Which features are restatements of one another.

    An agent that puts RSI, the stochastic oscillator, 20-day momentum and
    MACD into one model may not have supplied four pieces of evidence; on
    some panels it has supplied roughly one, four times. Every
    importance-style diagnostic then splits that one signal across four
    columns and reports each as modest, which is the opposite of the truth.
    Whether they do form one group is a property of the panel: on the live
    panel of 2026-10-03, rsi_14 and pctb_20 correlated at 0.87 and no pair
    of its eight features reached 0.9.

    Three views, because they fail differently:

      correlation       pairwise, easy to read, blind to the case where no
                        single pair is alarming but the set is jointly
                        near-degenerate
      vif               each feature against ALL the others at once, which
                        catches exactly that case
      condition_number  of the correlation matrix — one number for whether
                        the design is degenerate at all

    Clusters are formed by transitive closure over |correlation| above the
    threshold, which is deliberately the crude choice: it needs no linkage
    or distance model, it is easy to explain, and at a threshold this high
    the "chaining" that would make single-linkage clustering misleading is
    not a practical concern. It is also why the clusters and the VIFs can
    disagree: a feature nearly explained by three others, none of them
    close on its own, is in no cluster. `collinear` lists every such
    feature -- VIF at or above `VIF_NOTE`, or infinite -- with the others
    that explain it (see `_collinear_block`).

    A SINGULAR MATRIX IS SAID TO BE ONE. When the smallest eigenvalue is at
    most 1e-12 of the largest, some feature is an exact linear combination
    of others: the condition number is infinite, and each feature loading
    on the zero eigenvalue's eigenvector has an infinite VIF, reported as
    None. Before this, eigvalsh's 1e-16 for that eigenvalue read as a
    condition number of ~1e16 and pinv returned VIFs below 1 -- 0.25 for
    an exact copy, 0.62 for an exact sum -- which no feature can have. The
    other features keep the VIF the pseudo-inverse gives them, which is
    their regression on the rest. A matrix that is not singular takes the
    path it always took, to the bit.
    """
    _named_once(panel, feature_ids, "redundancy_report")
    if len(feature_ids) < 2:
        return {
            "correlation": {},
            "spearman_correlation": {},
            "vif": {},
            "condition_number": float("nan"),
            "clusters": [[f] for f in feature_ids],
            "collinear": [],
        }

    frame = panel[list(feature_ids)].dropna()
    if len(frame) < 2:
        return {
            "correlation": {},
            "spearman_correlation": {},
            "vif": {},
            "condition_number": float("nan"),
            "clusters": [[f] for f in feature_ids],
            "collinear": [],
        }

    pearson = frame.corr(method="pearson")
    spearman = frame.corr(method="spearman")
    clusters = _correlation_clusters(pearson, cluster_threshold)

    # VIF from the inverse correlation matrix: its diagonal IS 1/(1-R2_i),
    # which is the definition, and it costs one inversion instead of one
    # regression per feature.
    vif: Dict[str, Optional[float]] = {}
    condition_number = float("nan")
    collinear: List[Dict[str, Any]] = []
    matrix = pearson.to_numpy(dtype=float)
    names = [str(f) for f in feature_ids]
    if np.all(np.isfinite(matrix)):
        # One BLAS thread for the eigenvalues, the inverse and the regressions
        # behind `collinear`, so the VIFs and the condition number are the
        # same bits whatever thread count the caller's BLAS has: at 50
        # features and more their last bits followed it.
        try:
            with single_threaded_blas():
                eigenvalues = np.linalg.eigvalsh(matrix)
                smallest = float(np.min(eigenvalues))
                largest = float(np.max(eigenvalues))
                inverse: Optional[np.ndarray] = None
                null_vectors: Optional[np.ndarray] = None
                if smallest > largest * _SINGULAR_RTOL:
                    condition_number = largest / smallest
                    inverse = np.linalg.pinv(matrix)
                    for i, feature in enumerate(feature_ids):
                        vif[feature] = _safe(inverse[i, i])
                else:
                    # Singular: at least one feature is an exact linear
                    # combination of the others. Infinity is the honest
                    # answer for the matrix, and for every feature in the
                    # dependency.
                    condition_number = float("inf")
                    values, vectors = np.linalg.eigh(matrix)
                    zero = values <= largest * _SINGULAR_RTOL
                    # eigh and eigvalsh can disagree in the last bit; the
                    # branch was taken on eigvalsh's smallest, so its vector
                    # is null.
                    zero[int(np.argmin(values))] = True
                    null_vectors = vectors[:, zero]
                    kept = vectors[:, ~zero]
                    inverse = (kept / values[~zero]) @ kept.T
                    loading = np.sqrt(np.sum(null_vectors**2, axis=1))
                    for i, feature in enumerate(feature_ids):
                        vif[feature] = (
                            None if loading[i] > _NULL_LOADING else _safe(inverse[i, i])
                        )
                clustered = {m for c in clusters if len(c) > 1 for m in c}
                collinear = _collinear_block(
                    names, matrix, inverse, vif, null_vectors, clustered
                )
        except np.linalg.LinAlgError:  # pragma: no cover - pinv rarely fails
            logger.debug("[modeling] VIF unavailable: correlation matrix is degenerate")

    return {
        "correlation": _frame_to_nested(pearson),
        "spearman_correlation": _frame_to_nested(spearman),
        "vif": vif,
        "condition_number": condition_number,
        "clusters": clusters,
        "collinear": collinear,
    }


def condition_warning(condition_number: Any) -> Optional[str]:
    """
    The one sentence every feature tool says about the condition number,
    or None below `CONDITION_WARN`.

    `analyze_features` drew this line at 1000 and `get_feature_redundancy`
    at 30 -- Belsley's line, which is for the condition INDEX, the square
    root of this number -- so the redundancy tool warned at an index of 5.5
    that its sibling read as healthy, and `select_features` said nothing.
    One function, one line, one sentence.
    """
    try:
        value = float(condition_number)
    except (TypeError, ValueError):
        return None
    if np.isnan(value) or value < CONDITION_WARN:
        return None
    if np.isinf(value):
        return (
            "NOTE: the feature correlation matrix is singular, so its condition "
            "number is infinite (reported as null): at least one feature is an "
            "exact linear combination of others. Above ~1000 a linear model's "
            "coefficients are not individually interpretable — they trade off "
            "against each other almost freely."
        )
    return (
        f"NOTE: the feature correlation matrix has condition number {value:,.0f}. "
        "Above ~1000 a linear model's coefficients are not individually "
        "interpretable — they trade off against each other almost freely."
    )


def collinearity_warnings(
    collinear: Sequence[Dict[str, Any]],
    *,
    cluster_threshold: float,
    pair_list: str,
) -> List[str]:
    """
    The sentences that say what VIF says, from `redundancy_report`'s
    `collinear` block. Shared by `analyze_features`, `get_feature_redundancy`
    and `select_features`, so one panel reads the same in each.

    `pair_list` names, in the caller's own terms, the list that only holds
    pairs above `cluster_threshold` -- the reconciling sentence is about
    why that list and the VIFs disagree, and it has to name the field the
    reader is looking at.
    """
    warnings: List[str] = []
    exact = [e for e in collinear if e.get("vif") is None]
    high = [e for e in collinear if e.get("vif") is not None and e["vif"] >= VIF_ACTION]
    note = [
        e
        for e in collinear
        if e.get("vif") is not None and VIF_NOTE <= e["vif"] < VIF_ACTION
    ]

    def _behind(entry: Dict[str, Any]) -> str:
        named = " and ".join(
            f"{part['feature']} (|r| {abs(part['correlation']):.2f})"
            for part in entry["explained_by"][:2]
        )
        pair = entry.get("vif_from_strongest_pair")
        alone = (
            f"its strongest pair alone would give a VIF of {pair:.1f}"
            if pair is not None
            else "its strongest pair alone is an exact restatement"
        )
        return (
            f"the other features explain {entry['r_squared']:.0%} of "
            f"{entry['feature']}'s variance, mostly {named}, and {alone}"
        )

    if exact:
        names = ", ".join(e["feature"] for e in exact)
        warnings.append(
            f"The feature correlation matrix is singular: {names} are exact "
            "linear combinations of one another, so their VIF is infinite "
            "(reported as null) and no linear model can separate their "
            "coefficients. Drop one feature from each combination; "
            "collinear_features names the others in it."
        )
    if high:
        named = ", ".join(f"{e['feature']} ({e['vif']:.1f})" for e in high)
        warnings.append(
            f"VIF is at or above {VIF_ACTION:.0f} for {named}: "
            f"{_behind(high[0])}. A linear model's coefficients on these are not "
            "individually interpretable; drop or combine one of the features in "
            "collinear_features before reading them."
        )
    if note:
        named = ", ".join(f"{e['feature']} ({e['vif']:.1f})" for e in note)
        warnings.append(
            f"NOTE: VIF is at or above {VIF_NOTE:.0f} for {named}: "
            f"{_behind(note[0])}."
        )
    loose = [e["feature"] for e in collinear if not e.get("in_cluster")]
    if loose:
        warnings.append(
            f"{pair_list} pairs at |r| >= {cluster_threshold:.2f} only, and "
            f"{', '.join(loose)} (VIF at or above {VIF_NOTE:.0f}) "
            f"{'is' if len(loose) == 1 else 'are'} in no such pair. VIF measures "
            "each feature against all the others at once, so dropping one of "
            "them is a modelling choice, not a deduplication."
        )
    return warnings


def _frame_to_nested(frame: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    {row: {column: value}} for a JSON reader.

    Read off one `to_numpy().tolist()` rather than one `.loc` per cell,
    which was quadratic in label lookups (see the CHANGELOG entry of
    2026-10-01). Same keys in the same order, and the same values: a float
    out of `tolist()` is the float `.loc` returned, and `_safe` maps both
    alike. Labels are unique here -- `redundancy_report` refuses a repeated
    feature before the matrix exists.
    """
    columns = [str(col) for col in frame.columns]
    matrix = frame.to_numpy()
    if matrix.dtype.kind == "f":
        # `_safe` on every cell at once: a finite float is itself, anything
        # else is NaN. A correlation matrix always takes this path.
        rows = np.where(np.isfinite(matrix), matrix, np.nan).tolist()
        return {
            str(row): dict(zip(columns, values))
            for row, values in zip(frame.index, rows)
        }
    return {
        str(row): {col: _safe(value) for col, value in zip(columns, values)}
        for row, values in zip(frame.index, matrix.tolist())
    }


def _correlation_clusters(
    correlation: pd.DataFrame, threshold: float
) -> List[List[str]]:
    """
    Transitive closure over |corr| >= threshold: the connected components
    of the graph whose edges are the above-threshold pairs.

    Each pair (i, j) with i before j in column order is read once, off the
    upper triangle, exactly the pairs the per-pair union-find this replaced
    visited -- it made one `.loc` lookup per pair, which was quadratic in
    pandas calls (see the CHANGELOG entry of 2026-10-01). A missing (NaN)
    correlation is no edge. Each cluster lists its members in column order,
    and clusters are ordered largest first, ties by first member's name.

    Names must pick out one row and one column each. `redundancy_report`
    refuses a repeat before building the matrix; this guard keeps the rule
    for any other caller.
    """
    if correlation.columns.has_duplicates or correlation.index.has_duplicates:
        repeated = sorted(
            {str(c) for c in correlation.columns[correlation.columns.duplicated()]}
            | {str(c) for c in correlation.index[correlation.index.duplicated()]}
        )
        raise ValidationError(
            f"feature redundancy: the correlation matrix names {repeated} more "
            "than once. Each feature is one column of the panel; list it once."
        )
    names = list(correlation.columns)
    if len(names) < 2:
        return [[name] for name in names]
    # Rows in column order, so entry (i, j) is the pair (names[i], names[j])
    # whatever order the index is in. NaN compares False, so it is no edge.
    matrix = correlation.loc[names, names].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        edges = np.triu(np.abs(matrix) >= threshold, k=1)
    _, labels = connected_components(csr_matrix(edges), directed=False)

    groups: Dict[int, List[str]] = {}
    for name, label in zip(names, labels.tolist()):
        groups.setdefault(label, []).append(name)
    # Largest first, so the thing an agent should look at is on top.
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


# ── Leakage ───────────────────────────────────────────────────────────────


def lead_lag_ic_curve(
    panel: pd.DataFrame,
    feature: str,
    *,
    max_shift: int = 5,
    method: str = "spearman",
) -> Dict[str, Any]:
    """
    IC of the feature against the SAME target, with the feature shifted in
    time — a causality screen.

    THE SIGN CONVENTION, because it is the whole test. A positive shift
    DELAYS the feature (row t is given the value from t-k, so it knows less);
    a negative shift ADVANCES it (row t is given the value from t+k, so it
    knows more). Shifting happens within each entity, never across the
    stacked panel.

    THREE SHAPES, AND ONLY ONE OF THEM IS A LEAK. Measured on real features,
    the curve comes in three distinct forms, and an early version of this
    screen flagged two of them wrongly because it only knew about the first:

      RAMP   a path-dependent feature (momentum, RSI, MACD). `target[t]`
             spans bars t..t+horizon, so the feature evaluated at t+k has
             already observed part of the answer, and advancing it improves
             IC a great deal. Measured: RSI went from -0.003 at shift 0 to
             +0.680 at shift -5. This is the causal signature.

      FLAT   a slow-moving STATE feature (realized volatility, ADX). Its
             predictive content is about the regime, not about the price
             path, so advancing it reveals almost nothing — and separately,
             a highly autocorrelated feature has barely changed over the
             shift window at all. Measured: realized volatility ran
             +0.005 -> +0.014 across the whole range. **This is innocent**,
             and it is the case the first version of this screen got wrong.

      TENT   a leak. IC peaks sharply AT shift 0 and falls away on BOTH
             sides, because the feature at t contains the answer and any
             displacement in either direction destroys the alignment.
             Measured on a planted leak: -0.001 / +0.762 / **+0.986** /
             +0.762 / -0.001.

    So the test is not "did advancing help" — that confuses RAMP with FLAT.
    It is: **is shift 0 a strict peak, and is that peak enormous?** Both
    conditions, because either alone produces false positives:

      peak    IC(0) must exceed both neighbours on its own sign. A FLAT curve
              has no peak; a RAMP has its maximum at the far left.
      floor   |IC(0)| must clear `_LEAKAGE_MIN_ABS_IC`. A curve made of noise
              has peaks everywhere and they mean nothing.

    `persistence` — the feature's self-correlation across the shift window —
    is reported alongside, and the screen abstains above
    `_LEAKAGE_MAX_PERSISTENCE`: a feature that barely moved cannot be
    expected to say anything new when advanced, so its flat curve carries no
    information either way.

    WHAT THIS DOES NOT CATCH. A leak smaller than the floor. A leak in a
    feature so persistent the screen abstains. And any leak that is constant
    across the whole sample, since this test works by displacement in time
    and a uniformly shifted feature is just a different feature. It is a
    SCREEN, not a proof: it tells an agent where to look.
    """
    require_predictor_columns([feature], "lead_lag_ic_curve")
    return _lead_lag_curves(panel, [feature], max_shift, method)[feature]


def _lead_lag_curves(
    panel: pd.DataFrame, features: Sequence[str], max_shift: int, method: str
) -> Dict[str, Dict[str, Any]]:
    """Share the sorted keys, date codes and target across a report's curves."""
    check_ic_method(method, what="lead_lag_ic_curve")
    if max_shift < 1:
        raise ValidationError(f"max_shift must be >= 1, got {max_shift}")

    frame = panel[["date", "entity", "target"]].reset_index(drop=True)
    frame = frame.sort_values(["entity", "date"])
    rows = frame.index.to_numpy()
    mean_ic = _MeanIC(frame["target"].to_numpy(dtype=float), frame["date"], method)
    entity = pd.factorize(frame["entity"])[0]
    return {
        feature: _shift_curve(
            panel[feature].to_numpy(dtype=float)[rows], entity, mean_ic, max_shift
        )
        for feature in features
    }


def _shift_curve(
    values: np.ndarray, entity: np.ndarray, mean_ic: "_MeanIC", max_shift: int
) -> Dict[str, Any]:
    # Each entity's rows are contiguous in `frame`, so shifting within an
    # entity is the whole column moved `shift` rows, kept only where the
    # row it came from belongs to the same entity. A row with no entity
    # belongs to none and is NaN once shifted; unshifted, every row keeps
    # its value.
    n_rows = len(values)

    curve: Dict[int, float] = {}
    lagged = values
    for shift in range(-max_shift, max_shift + 1):
        if shift == 0:
            shifted = values
        else:
            step = min(abs(shift), n_rows)
            shifted = np.full(n_rows, np.nan)
            if shift > 0:
                dest, src = slice(step, None), slice(None, n_rows - step)
            else:
                dest, src = slice(None, n_rows - step), slice(step, None)
            shifted[dest] = np.where(
                (entity[dest] == entity[src]) & (entity[dest] >= 0), values[src], np.nan
            )
        curve[shift] = _safe(mean_ic(shifted))
        lagged = shifted

    baseline = curve.get(0, float("nan"))
    persistence = _feature_persistence(values, lagged)

    # Signed so that "larger" always means "further in the direction the
    # feature actually predicts" — otherwise a negative-IC feature would be
    # judged by whether its IC got less negative, which is backwards.
    sign = 1.0 if baseline >= 0 else -1.0
    left, right = curve.get(-1, float("nan")), curve.get(1, float("nan"))
    peak_ratio = float("nan")
    if np.isfinite(left) and np.isfinite(right) and baseline:
        neighbour = max(sign * left, sign * right)
        peak_ratio = _safe(sign * baseline / neighbour) if neighbour else float("inf")

    flagged = False
    if not np.isfinite(baseline) or abs(baseline) < _LEAKAGE_MIN_ABS_IC:
        reason = (
            f"|IC| at shift 0 is {abs(baseline):.4f}, below the "
            f"{_LEAKAGE_MIN_ABS_IC} floor. A feature reading its own answer scores "
            "an order of magnitude above this, so the screen cannot separate a "
            "small leak from ordinary skill here and declines to judge"
        )
    elif np.isfinite(persistence) and abs(persistence) > _LEAKAGE_MAX_PERSISTENCE:
        reason = (
            f"the feature is {persistence:.3f} self-correlated across +/-{max_shift} "
            "bars, so it barely moved over the window. Advancing it cannot reveal "
            "much, and a flat curve here says nothing either way"
        )
    elif not (np.isfinite(left) and np.isfinite(right)):
        reason = "IC is undefined at one of the neighbouring shifts"
    elif sign * baseline > sign * left and sign * baseline > sign * right:
        flagged = True
        reason = (
            f"IC peaks sharply AT shift 0 ({baseline:+.4f}) and falls away on both "
            f"sides ({left:+.4f} at -1, {right:+.4f} at +1) — the signature of a "
            "value at t that already contains the answer, since displacing it in "
            "either direction destroys the alignment. An honest feature's IC rises "
            "as it is advanced, because advancing lets it see more of the target "
            "window"
        )
    else:
        best_shift = min(curve, key=lambda k: -sign * curve[k])
        reason = (
            f"IC at shift 0 ({baseline:+.4f}) is not a peak; the curve is best at "
            f"shift {best_shift:+d} ({curve[best_shift]:+.4f}), which is the causal "
            "pattern rather than a leak"
        )

    return {
        "curve": {str(k): v for k, v in sorted(curve.items())},
        "ic_at_zero": baseline,
        "peak_ratio": peak_ratio,
        "persistence": persistence,
        "flagged": flagged,
        "reason": reason,
    }


def _feature_persistence(values: np.ndarray, lagged: np.ndarray) -> float:
    """
    How much the feature retains of itself across the shift window: its
    correlation with `lagged`, the same rows `max_shift` bars earlier.

    Near 1.0 means the lead-lag scan has no power on this feature: it is
    comparing the value against a near-copy of itself, so a flat curve is
    explained by the feature not moving rather than by it knowing too much.
    """
    both = ~np.isnan(values) & ~np.isnan(lagged)
    if int(both.sum()) < 3:
        return float("nan")
    left = values[both]
    right = lagged[both]
    if left.std() == 0 or right.std() == 0:
        return float("nan")
    return _safe(np.corrcoef(left, right)[0, 1])


class _MeanIC:
    """
    `cross_sectional_ic(target, values, dates, method).mean()` for one
    target and set of dates against many feature columns on the same rows,
    NaN when no date is emitted.

    The dates are factorized once here. `cross_sectional_ic` factorizes
    whatever it is handed on every call -- as costly as the correlation
    itself on an object column of Timestamps -- so a caller computing many
    ICs over one panel (a shift curve, a permutation null) paid it on every
    one. With the native kernel present it is called directly on the
    codes; without it the codes, being dense and sorted, factorize to
    themselves inside `cross_sectional_ic`. Either way each mean is the
    number `cross_sectional_ic` gives, bit for bit.
    """

    def __init__(self, target: np.ndarray, dates: Any, method: str) -> None:
        self._method = method
        self._target = np.ascontiguousarray(target, dtype=np.float64)
        codes, uniques = pd.factorize(np.asarray(dates), sort=True)
        self._n_dates = len(uniques)
        self._codes = np.ascontiguousarray(codes, dtype=np.int64)
        self._emit = np.bincount(codes, minlength=self._n_dates) >= 2

    def __call__(self, values: np.ndarray) -> float:
        if not self._emit.any():
            return float("nan")
        if _metrics.HAS_CPP:
            ic = _metrics._cpp_core.cross_sectional_correlation(
                self._target,
                np.ascontiguousarray(values, dtype=np.float64),
                self._codes,
                self._n_dates,
                self._method == "spearman",
            )
            return float(pd.Series(np.asarray(ic)[self._emit], dtype=float).mean())
        series = cross_sectional_ic(self._target, values, self._codes, self._method)
        return float(series.mean()) if len(series) else float("nan")


# ── The report ────────────────────────────────────────────────────────────


def build_feature_report(
    panel: pd.DataFrame,
    feature_ids: Sequence[str],
    *,
    n_quantiles: int = _DEFAULT_QUANTILES,
    cluster_threshold: float = 0.9,
    leakage_max_shift: int = 5,
    include_leakage: bool = True,
) -> Dict[str, Any]:
    """
    Everything above, for one dataset, as a JSON-safe dict.

    `include_leakage` is separable because the lead-lag scan costs
    `2 * leakage_max_shift + 1` cross-sectional IC passes per feature, which
    is the expensive part of the report by a wide margin. It is on by default
    anyway: an agent that can compose features is exactly the caller most
    likely to produce one that cheats, and a screen nobody runs catches
    nothing.
    """
    feature_ids = list(feature_ids)
    _require_columns(panel, feature_ids)
    if not feature_ids:
        raise ValidationError("feature report: no features to analyze")
    _named_once(panel, feature_ids, "build_feature_report")

    report: Dict[str, Any] = {
        "n_rows": int(len(panel)),
        "n_dates": int(panel["date"].nunique()),
        "n_entities": int(panel["entity"].nunique()),
        "n_features": len(feature_ids),
    }

    distribution = feature_distribution_stats(panel, feature_ids)
    predictive = feature_predictive_stats(panel, feature_ids, n_quantiles=n_quantiles)
    report["features"] = {
        feature: {**distribution[feature], **predictive[feature]}
        for feature in feature_ids
    }
    report["redundancy"] = redundancy_report(
        panel, feature_ids, cluster_threshold=cluster_threshold
    )

    if include_leakage:
        leakage = _lead_lag_curves(panel, feature_ids, leakage_max_shift, "spearman")
        report["leakage"] = leakage
        report["leakage_flagged"] = sorted(
            f for f, v in leakage.items() if v["flagged"]
        )

    report["warnings"] = _report_warnings(report, cluster_threshold=cluster_threshold)
    return report


def _report_warnings(
    report: Dict[str, Any], *, cluster_threshold: float = 0.9
) -> List[str]:
    """
    The findings worth surfacing without being asked.

    An agent reading a nested dict will not reliably notice that two features
    are 0.98 correlated. It will notice a sentence saying so.
    """
    warnings: List[str] = []
    features = report.get("features", {})

    thin = [f for f, s in features.items() if s.get("coverage", 1.0) < 0.5]
    if thin:
        warnings.append(
            f"NOTE: {len(thin)} feature(s) are populated on under half the panel "
            f"({', '.join(sorted(thin)[:5])}{'...' if len(thin) > 5 else ''}). "
            "Alignment drops any row where ANY requested feature is missing, so a "
            "thin feature costs rows for every other feature too."
        )

    clusters = [
        c for c in report.get("redundancy", {}).get("clusters", []) if len(c) > 1
    ]
    if clusters:
        biggest = max(clusters, key=len)
        warnings.append(
            f"NOTE: {len(clusters)} group(s) of features are near-duplicates of one "
            f"another, the largest being {biggest}. Importance-style diagnostics "
            "split one signal across such a group and report each member as modest, "
            "which reads as several weak findings rather than one strong one."
        )

    warnings.extend(
        collinearity_warnings(
            report.get("redundancy", {}).get("collinear", []),
            cluster_threshold=cluster_threshold,
            pair_list="report.redundancy.clusters groups",
        )
    )
    condition = condition_warning(
        report.get("redundancy", {}).get("condition_number", float("nan"))
    )
    if condition:
        warnings.append(condition)

    flagged = report.get("leakage_flagged", [])
    if flagged:
        warnings.append(
            f"WARNING: {len(flagged)} feature(s) show IC peaking sharply AT shift 0 "
            f"and falling away on both sides ({', '.join(flagged)}) — the signature of "
            "a value at t that already contains the answer. An honest feature's IC "
            "instead RISES as it is advanced, because advancing lets it see more of "
            "the target window. This is a screen, not a proof: check how each is "
            "computed before trusting or discarding it."
        )

    negative = [
        f
        for f, s in features.items()
        if np.isfinite(s.get("rank_ic_mean", np.nan))
        and abs(s.get("rank_ic_mean", 0.0)) < 0.005
    ]
    if len(negative) == len(features) and features:
        warnings.append(
            "NOTE: no feature reaches |rank IC| of 0.005 on this target. Either the "
            "target horizon is wrong for these features, or there is nothing here to "
            "model — worth resolving before fitting anything."
        )
    return warnings
