"""
Hyperparameter search inside a fold's training window.

WHY NOT GridSearchCV. sklearn's search helpers cross-validate by splitting
ROWS. A modeling panel is stacked (entity, date) rows, so an ordinary
K-fold puts the same date in both the training and the scoring half of an
inner split — every entity on that date is a near-duplicate of the others,
and the search then selects whichever hyperparameter best memorizes them.
The selection is leaked even though the outer walk-forward split is clean,
and the damage shows up as hyperparameters that look excellent in-search
and disappoint out-of-sample. Splitting on DATES, forward in time, is the
only version of this that means anything here.

WHAT IT COSTS. Roughly (grid size x inner_splits) extra fits per outer
fold, on top of the one fit that fold already did. A 12-point grid with 3
inner splits over 20 outer folds is 720 fits where there was 20. That is
the honest price of not hand-picking `alpha`, and it is why the search is
opt-in.

THREE BACKENDS, ONE DISCIPLINE. `grid` scores every combination, `random`
a seeded sample of them, and `tpe` asks optuna's Tree-structured Parzen
Estimator for each next candidate from what the previous ones scored --
which is the one that makes a CONTINUOUS axis (`param_ranges`) worth
declaring, since a grid over a log-spaced regularization strength is
either coarse or enormous. All three cut the same purged, embargoed inner
folds and score them with the same closure; the sampler decides which
parameters to try and nothing else.
"""

from __future__ import annotations

import itertools
import logging
from math import prod
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from ..features.transforms import rank_within_date
from ..preprocessing.base import datetime_values
from .metrics import cross_sectional_ic
from .walk_forward import WalkForwardSplit, label_overlap_mask

logger = logging.getLogger(__name__)

# What `pd.api.types.infer_dtype` calls an object array `_instants` reads as
# datetimes: Timestamps or datetimes, numpy datetime64 scalars, or nothing
# but missing values.
_DATETIME_OBJECTS = frozenset({"datetime", "datetime64", "empty"})


def _instants(values: Any, what: str) -> Tuple[np.ndarray, Optional[str]]:
    """
    Dates as one numpy array the inner folds sort, search and compare
    without a Python object per row, and whether they carried a time zone:
    'aware', 'naive', or None when that cannot be told (no datetime type,
    or no value present).

    A timezone-aware column, index or array is returned as its UTC instants
    (`datetime_values`), a `datetime64` one as it is. An object array of
    Timestamps or datetimes -- what `to_numpy()` returns for a zoned
    column -- is parsed into one of those two, its zones converted to UTC
    when they differ from row to row; one that mixes zoned and naive values
    names no instant for the naive ones and is refused by name. Anything
    else (strings, `datetime.date` objects) is returned as given and
    compared as it always was.

    Instants order, compare and subtract as the zoned Timestamps did, so
    every fold, purge and score cut from them is the one cut from the
    Timestamps; only a calendar label would differ, and none is read here.
    """
    if isinstance(getattr(values, "dtype", None), pd.DatetimeTZDtype):
        return datetime_values(values), "aware"
    array = values.to_numpy() if hasattr(values, "to_numpy") else np.asarray(values)
    if array.dtype.kind == "M":
        return array, "naive"
    if array.dtype != object or (
        pd.api.types.infer_dtype(array, skipna=True) not in _DATETIME_OBJECTS
    ):
        return array, None
    try:
        index = pd.DatetimeIndex(array)
    except (TypeError, ValueError):
        # pandas parses one zone per array: Timestamps in several zones, or
        # zoned and naive ones together, land here.
        zoned = {
            getattr(value, "tzinfo", None) is not None
            for value in array
            if not pd.isna(value)
        }
        if zoned != {True}:
            raise ValidationError(
                f"search_best_params: {what} mixes timezone-aware and naive "
                "datetimes. A naive time names no instant beside a zoned one, "
                "so the label-overlap purge cannot compare them. Give every "
                "value a time zone, or none."
            ) from None
        index = pd.DatetimeIndex(pd.to_datetime(array, utc=True))
    if not index.notna().any():
        return index.to_numpy(), None
    if index.tz is not None:
        return index.tz_convert(None).to_numpy(), "aware"
    return index.to_numpy(), "naive"


def optuna_available() -> bool:
    """Whether optuna can be imported, without importing it."""
    from importlib.util import find_spec

    try:
        return find_spec("optuna") is not None
    except (ImportError, ValueError):
        return False


def require_optuna(where: str) -> None:
    """Refuse, by name, a tpe search on a machine without optuna."""
    if optuna_available():
        return
    raise ValidationError(
        f"{where}: search.method='tpe' needs optuna, which is not installed "
        "in this environment (pip install optuna). 'grid' and 'random' need "
        "nothing; list_modeling_capabilities reports which backends are "
        "available."
    )


def _distinct_in_order(values: Any) -> List[Any]:
    """
    One entry per distinct value, first-seen order kept.

    Equality, not hashing, so an unhashable value compares like any other;
    and equality of the same TYPE, because sklearn reads some parameters by
    their type -- `max_features=1` is one feature and `max_features=1.0`
    is all of them, and `True` is a flag where `1` is a count. Values that
    differ only in type stay two candidates.
    """

    def same(left: Any, right: Any) -> bool:
        if type(left) is not type(right):
            return False
        try:
            return bool(left == right)
        except (TypeError, ValueError):
            return False

    distinct: List[Any] = []
    for value in values:
        if not any(same(seen, value) for seen in distinct):
            distinct.append(value)
    return distinct


def distinct_param_grid(search_spec: Any) -> Dict[str, List[Any]]:
    """
    `param_grid` with each axis's repeated values removed, in the order
    they were first given.

    A repeated value is one candidate listed twice. Enumerated as given, a
    fat-fingered `{"alpha": [0.1, 0.1, 1.0]}` scored 0.1 twice, charged the
    budget for three candidates and reported three to anything that counts
    trials; the count every consumer reads is the distinct one.
    """
    return {
        name: _distinct_in_order(values)
        for name, values in search_spec.param_grid.items()
    }


def duplicate_grid_values(search_spec: Any) -> Dict[str, int]:
    """Per axis, how many repeated values `distinct_param_grid` dropped;
    axes with none are left out, so an empty dict means a clean grid."""
    distinct = distinct_param_grid(search_spec)
    return {
        name: len(values) - len(distinct[name])
        for name, values in search_spec.param_grid.items()
        if len(values) != len(distinct[name])
    }


def grid_duplicates_warning(search_spec: Any) -> Optional[str]:
    """The caveat a result carries when `param_grid` repeated a value, or
    None for a clean grid (and for a search with no grid at all)."""
    if search_spec is None:
        return None
    dropped = duplicate_grid_values(search_spec)
    if not dropped:
        return None
    return (
        f"search.param_grid repeats value(s) on {sorted(dropped)} "
        f"({dropped}); each distinct value is one candidate, scored once, "
        "and the candidate count and fit budget count distinct values only."
    )


def search_candidates(search_spec: Any, random_seed: int) -> List[Dict[str, Any]]:
    """
    The parameter combinations to try, in a deterministic order.

    Public because the experiment plan counts them before anything is
    fitted, and the count the plan reports has to be the list the search
    walks -- same enumeration, same sampling, same seed. A tpe search has
    no list: its candidates are chosen one at a time from the scores of
    the previous ones, so it is counted by `n_search_candidates` and not
    enumerated here.
    """
    if search_spec.method == "tpe":
        raise ValidationError(
            "a tpe search samples its candidates rather than enumerating "
            "them; ask n_search_candidates for how many it will run."
        )
    # The DISTINCT values of each axis: a value listed twice is one
    # candidate, scored once and counted once.
    axes = distinct_param_grid(search_spec)
    names = sorted(axes)
    grid = [
        dict(zip(names, combo))
        for combo in itertools.product(*(axes[n] for n in names))
    ]
    if search_spec.method == "grid" or len(grid) <= search_spec.n_iter:
        return grid
    # Sampled WITHOUT replacement from the enumerated grid rather than by
    # drawing from each axis independently: the same combination twice
    # would spend budget re-measuring a candidate already scored.
    rng = np.random.default_rng(random_seed)
    picks = rng.choice(len(grid), size=search_spec.n_iter, replace=False)
    return [grid[int(i)] for i in sorted(picks)]


def n_search_candidates(search_spec: Any) -> int:
    """
    How many candidates the search will score per outer fold, without
    enumerating them: the size of the grid of DISTINCT values, the random
    sample's size, or the tpe trial budget. What the plan multiplies
    through the inner folds, and so what the fit budget is checked against.
    """
    if search_spec.method == "tpe":
        return int(search_spec.max_trials)
    size = prod(
        max(1, len(values)) for values in distinct_param_grid(search_spec).values()
    )
    if search_spec.method == "random":
        return int(min(size, search_spec.n_iter))
    return int(size)


def halving(search_spec: Any) -> bool:
    """Successive halving: grid or random search with `early_pruning`."""
    return search_spec.method != "tpe" and bool(
        getattr(search_spec, "early_pruning", False)
    )


def n_search_fits(search_spec: Any, n_inner: int) -> int:
    """
    Candidate fits one search makes over `n_inner` inner folds. Under
    successive halving the k-th fold scores ceil(N / 2^k) candidates
    whatever they scored, so the count is exact before anything is fitted;
    otherwise every candidate is fitted on every fold (for tpe, an upper
    bound that pruning can only lower).
    """
    n = n_search_candidates(search_spec)
    if not halving(search_spec):
        return n * int(n_inner)
    total = 0
    for _ in range(int(n_inner)):
        total += n
        n = -(-n // 2)
    return total


def _halve(alive: List[int], per_candidate: List[List[Any]]) -> List[int]:
    """The better half of `alive` by mean score over the folds scored so
    far, ties to the earlier candidate; a candidate with no finite score
    sorts last."""

    def running(c: int) -> float:
        finite = [s for s in per_candidate[c] if s is not None and np.isfinite(s)]
        return float(np.mean(finite)) if finite else float("-inf")

    keep = -(-len(alive) // 2)
    ranked = sorted(alive, key=lambda c: (-running(c), c))
    return sorted(ranked[:keep])


def search_pool_workers(
    method: str, n_candidates: int, n_inner_folds: int, max_parallelism: int
) -> int:
    """
    The threads a search scores its candidates on: 1 when it scores them
    one at a time (a budget of one, a single candidate, a tpe search, or
    no inner fold), else the budget or the (candidate, inner fold) pairs
    left after the first candidate fills the cache, whichever is fewer.

    The same rule the walk-forward folds use, so that a candidate's
    estimator can be given `max_parallelism // workers` threads of its own
    and the threads in use never exceed the budget. Each candidate used to
    get the whole budget as its `n_jobs` inside a pool of budget-many
    workers: a random-forest grid at budget 4 ran sixteen tree builders.
    """
    budget = int(max_parallelism)
    if method == "tpe" or budget <= 1 or n_candidates <= 1 or n_inner_folds < 1:
        return 1
    return int(max(1, min(budget, (n_candidates - 1) * n_inner_folds)))


def rank_turnover(
    predictions: np.ndarray, dates: np.ndarray, entities: np.ndarray
) -> float:
    """
    How much a signal's ordering moves from one date to the next: the
    mean absolute change in each entity's percentile rank between
    consecutive dates, averaged over dates, in [0, 1]. An entity absent
    on either date of a pair contributes nothing to that pair. Zero for
    a signal whose ordering never changes; a signal reshuffled at random
    every date sits near one third.

    A row with a missing prediction or date is not ranked; one with a
    missing entity is ranked with its date but has no one to be compared
    with. A date on which nothing was ranked is passed over, so its
    neighbours are compared with each other. An entity that appears twice
    on a date counts at the mean of its two ranks.
    """
    p = np.asarray(predictions, dtype=float)
    date_values = np.asarray(dates)
    entity_values = np.asarray(entities)
    ranked = ~(np.isnan(p) | pd.isna(date_values))
    date_codes, _ = pd.factorize(date_values[ranked], sort=True)
    p = p[ranked]
    if p.size == 0:
        return 0.0
    # Percentile rank within each date, ties at their mean ordinal.
    counts = np.bincount(date_codes)
    ordinal = rank_within_date(pd.DataFrame({"p": p}), date_codes)["p"].to_numpy()
    pct = ordinal / counts[date_codes]

    # An (entity x date) grid of ranks, entities and dates in sorted order;
    # NaN where an entity has no rank that date.
    placed = ~pd.isna(entity_values[ranked])
    entity_codes, entity_labels = pd.factorize(entity_values[ranked][placed], sort=True)
    date_codes, pct = date_codes[placed], pct[placed]
    n_entities, n_dates = len(entity_labels), int(counts.size)
    cell = entity_codes.astype(np.int64) * n_dates + date_codes
    filled = np.bincount(cell, minlength=n_entities * n_dates)
    grid = np.bincount(cell, weights=pct, minlength=n_entities * n_dates)
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = (grid / filled).reshape(n_entities, n_dates)
    grid = grid[:, (filled.reshape(n_entities, n_dates) > 0).any(axis=0)]
    if grid.shape[1] < 2:
        return 0.0
    # Mean absolute move per date over the entities ranked on both dates of
    # the pair, then the mean over the dates that had any.
    moves = np.abs(np.diff(grid, axis=1))
    paired = ~np.isnan(moves)
    n_paired = paired.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_date = np.where(paired, moves, 0.0).sum(axis=0) / n_paired
    measured = n_paired > 0
    if not measured.any():
        return 0.0
    return float(np.where(measured, per_date, 0.0).sum() / measured.sum())


def _candidate(
    params: Dict[str, Any], fold_scores: List[Any], instability_penalty: float
) -> Dict[str, Any]:
    """
    One candidate's record: its inner folds' mean score and their spread,
    and the objective the search maximizes -- the mean less
    `instability_penalty` times the spread. A candidate that scored well on
    one inner fold and badly on the rest is the one a penalty passes over.
    """
    finite = [float(s) for s in fold_scores if s is not None and np.isfinite(s)]
    mean = float(np.mean(finite)) if finite else float("nan")
    spread = float(np.std(finite)) if finite else float("nan")
    return {
        "params": params,
        "score": mean - float(instability_penalty) * spread if finite else mean,
        "mean_score": mean,
        "score_std": spread,
        "n_folds_scored": len(finite),
    }


def _mark_frontier(results: List[Dict[str, Any]]) -> None:
    """`on_frontier`: no other candidate scored at least as well on average
    AND at least as steadily across the inner folds, and better on one."""
    scored = [r for r in results if np.isfinite(r["mean_score"])]
    for r in results:
        r["on_frontier"] = r in scored and not any(
            o is not r
            and o["mean_score"] >= r["mean_score"]
            and o["score_std"] <= r["score_std"]
            and (o["mean_score"] > r["mean_score"] or o["score_std"] < r["score_std"])
            for o in scored
        )


def _score(
    task: str,
    scoring: str,
    y_true: np.ndarray,
    predictions: np.ndarray,
    probabilities: Optional[np.ndarray],
    dates: np.ndarray,
    *,
    entities: Optional[np.ndarray] = None,
    turnover_penalty: float = 0.0,
    ranking_spec: Any = None,
) -> float:
    """
    One inner fold's score, always oriented so that HIGHER IS BETTER.

    Returns NaN for a fold the metric cannot be computed on (a single-class
    AUC window, say); the caller averages with NaN ignored so one awkward
    inner fold does not disqualify an otherwise good candidate.
    """
    from sklearn.metrics import (
        accuracy_score,
        mean_absolute_error,
        r2_score,
        roc_auc_score,
    )

    if scoring == "ndcg":
        from .ranking import ndcg_at_k, relevance_grades

        if task != "ranking" or ranking_spec is None:
            raise ValidationError("ndcg search needs the ranking task and RankingSpec.")
        grades = relevance_grades(y_true, dates, ranking_spec.n_grades)
        return ndcg_at_k(predictions, grades, dates, ranking_spec.ndcg_at[0])
    if scoring == "neg_qlike":
        from .variance import qlike

        return -qlike(y_true, predictions)
    if scoring == "concordance":
        from .survival import concordance_index

        labels = np.asarray(y_true, dtype=float)
        value, _pairs = concordance_index(labels[:, 0], labels[:, 1], predictions)
        return value
    if scoring == "cs_rank_ic_net_of_turnover":
        if entities is None:
            raise ValidationError(
                "cs_rank_ic_net_of_turnover needs the rows' entities to measure "
                "turnover on."
            )
        series = cross_sectional_ic(y_true, predictions, dates, "spearman")
        ic = float(series.mean()) if len(series) else float("nan")
        return ic - float(turnover_penalty) * rank_turnover(
            predictions, dates, entities
        )
    if scoring in ("cs_rank_ic", "cs_ic"):
        method = "spearman" if scoring == "cs_rank_ic" else "pearson"
        series = cross_sectional_ic(y_true, predictions, dates, method)
        return float(series.mean()) if len(series) else float("nan")
    if scoring == "r2":
        return float(r2_score(y_true, predictions))
    if scoring == "neg_mae":
        return -float(mean_absolute_error(y_true, predictions))
    if scoring == "accuracy":
        return float(accuracy_score(y_true, predictions))
    if scoring == "auc":
        if probabilities is None:
            return float("nan")
        try:
            return float(roc_auc_score(y_true, probabilities))
        except ValueError:
            return float("nan")
    raise ValidationError(f"unknown scoring metric {scoring!r}")


def _inner_splitter(
    n_dates: int, inner_splits: int, embargo: int = 0, scheme: str = "rolling"
) -> Optional[WalkForwardSplit]:
    """
    Size an inner walk-forward so it yields exactly `inner_splits` folds.

    Returns None when the training window is too short to be split that
    many times — the caller then skips the search for that fold rather
    than silently searching on one or two dates, which would select on
    noise and be worse than not searching at all.

    `embargo` is the outer spec's, applied between every inner train and
    test window. It was hardwired to zero, so a spec that asked for a
    five-bar gap on its outer folds got none on the folds that CHOSE its
    parameters. The embargo is taken off the axis before it is divided, so
    the fold count is still exactly `inner_splits`: the last fold ends on
    the last date and every earlier one steps back by one test window.

    `scheme` is the training window's, as `WalkForwardSplit` takes it: the
    search slides a rolling one, and a stacked estimator's inner folds
    expand so its later blocks are predicted from all the history before.
    """
    usable = n_dates - int(embargo)
    test_window = usable // (inner_splits + 1)
    if test_window < 1:
        return None
    train_window = usable - inner_splits * test_window
    if train_window < 1:
        return None
    return WalkForwardSplit(
        train_window=train_window,
        test_window=test_window,
        embargo=int(embargo),
        scheme=scheme,
    )


def _labels_for(task: str, frame: pd.DataFrame) -> np.ndarray:
    """The label a candidate is scored against: `target`, or for survival
    the (duration, event) pair the concordance needs."""
    if task == "survival":
        from .survival import survival_labels

        return survival_labels(frame)
    return frame["target"].to_numpy()


def inner_fold_count(n_dates: int, inner_splits: int, embargo: int = 0) -> int:
    """
    Inner folds a training window of `n_dates` supports: `inner_splits`,
    or zero when the window is too short and the search will not run.

    The plan's question, answered by the splitter's own sizing rule rather
    than a restatement of it.
    """
    return int(inner_splits) if _inner_splitter(n_dates, inner_splits, embargo) else 0


FitPredict = Callable[
    [Dict[str, Any], pd.DataFrame, pd.DataFrame, int],
    Tuple[np.ndarray, Optional[np.ndarray]],
]


def search_best_params(
    *,
    task: str,
    search_spec: Any,
    base_params: Dict[str, Any],
    train_frame: pd.DataFrame,
    feature_ids: List[str],
    random_seed: int,
    fit_predict: FitPredict,
    embargo: int = 0,
    label_end: Optional[np.ndarray] = None,
    purge_basis: Optional[str] = None,
    max_parallelism: int = 1,
    reported_parallelism: Any = None,
    ranking_spec: Any = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Choose estimator parameters using only `train_frame`.

    `fit_predict(params, inner_train, inner_test, fold_index)` is supplied
    by the engine so the search reuses the engine's own preprocessing and
    weighting rather than reimplementing them — a search that normalized
    its data differently from the final fit would select for the wrong
    thing. `fold_index` names the inner fold, which is the same frames for
    every candidate, so the engine can preprocess it once.

    `embargo` and `label_end` are the outer loop's leakage discipline,
    applied to the inner folds. `label_end` is one entry per row of
    `train_frame`, the date its label finishes observing; a training row
    whose label reaches into an inner test window is purged from that
    fold, by the same `label_overlap_mask` the engine applies. Without it
    the inner folds were cut on dates alone, and the candidate that won was
    the one that scored best on rows whose labels had already seen the
    window they were scored against.

    `label_end` may be the label-end column itself, a `datetime64` array,
    or an array of Timestamps. The row dates and the label ends are read
    as instants once, here (see `_instants`), and every fold is cut and
    scored on those. A timezone-aware `date` column with naive label ends,
    or the other way round, is refused by name, as `plan_experiment`
    refuses such a panel: a naive time and a zoned one name no common
    instant.

    Returns (best_params, report). The report carries every candidate's
    score, because "which alpha won" is much less informative than "the
    top four alphas were within 0.001 of each other", and only the second
    tells a reader the search did not actually find anything. It also
    records the embargo and how many rows each inner fold purged, so a
    reader can see the selection ran under the discipline it claims.
    `purge_basis` is how the report names those label ends -- the engine
    passes 'label_end_derived_from_horizon' when it derived them -- and
    defaults to 'label_end'.

    `max_parallelism` is the thread count the candidates are scored on
    (see `search_pool_workers`); `reported_parallelism` is what the report
    says it was, which the engine sets to the budget as the spec asked for
    it -- 'auto' rather than the machine's CPU count, so the report reads
    the same on every machine. Defaults to `max_parallelism`.
    """
    if label_end is not None and len(label_end) != len(train_frame):
        raise ValidationError(
            f"search_best_params: label_end has {len(label_end)} entries for "
            f"{len(train_frame)} training rows; it must be one per row."
        )
    # The dates as instants, read once. A timezone-aware column's
    # `to_numpy()` built a Timestamp per row, and the sorts, searches,
    # purges and per-date scores below then compared them one at a time:
    # on a 31,680-row panel the search spent more time on that than on its
    # fits.
    row_dates, date_zone = _instants(train_frame["date"], "train_frame's 'date'")
    if label_end is not None:
        label_end, end_zone = _instants(label_end, "label_end")
        if date_zone is not None and end_zone is not None and date_zone != end_zone:
            raise ValidationError(
                f"search_best_params: train_frame's 'date' column is "
                f"timezone-{date_zone} and label_end is timezone-{end_zone}. "
                "The label-overlap purge compares each row's label end with "
                "an inner test window's dates, and a naive time and a "
                "timezone-aware one do not name a common instant. Give both "
                "a time zone, or neither."
            )
    dates = np.unique(row_dates)
    splitter = _inner_splitter(len(dates), search_spec.inner_splits, embargo)
    if splitter is None:
        return dict(base_params), {
            "searched": False,
            "method": search_spec.method,
            "reason": (
                f"training window has {len(dates)} dates, too few for "
                f"{search_spec.inner_splits} inner folds with embargo={embargo}"
            ),
        }

    date_code = np.searchsorted(dates, row_dates)
    entities = (
        train_frame["entity"].to_numpy() if "entity" in train_frame.columns else None
    )

    # The inner folds' row masks, cut ONCE: they do not depend on the
    # candidate, and the purge is the same for every one of them.
    fold_masks: List[Tuple[np.ndarray, np.ndarray]] = []
    purged_per_fold: List[int] = []
    for train_pos, test_pos in splitter.split(dates):
        in_train = np.zeros(len(dates), dtype=bool)
        in_train[train_pos] = True
        in_test = np.zeros(len(dates), dtype=bool)
        in_test[test_pos] = True
        train_mask = in_train[date_code]
        test_mask = in_test[date_code]
        test_axis = dates[test_pos]
        overlaps = label_overlap_mask(
            train_mask, row_dates, label_end, test_axis[0], test_axis[-1]
        )
        purged_per_fold.append(int(overlaps.sum()))
        fold_masks.append((train_mask & ~overlaps, test_mask))

    # The inner frames, sliced ONCE: they do not depend on the candidate
    # either, and each was re-sliced from the training frame once per
    # candidate per fold. With them, each test window's dates and entities
    # for the score.
    inner_frames = [
        (train_frame[train_mask], train_frame[test_mask])
        for train_mask, test_mask in fold_masks
    ]
    inner_test_rows = [
        (row_dates[test_mask], None if entities is None else entities[test_mask])
        for _train_mask, test_mask in fold_masks
    ]

    def score_fold(params: Dict[str, Any], fold_index: int) -> Optional[float]:
        """One candidate on one inner fold: its score, NaN when it could
        not be scored, None when the fold itself cannot score anything."""
        inner_train, inner_test = inner_frames[fold_index]
        test_dates, test_entities = inner_test_rows[fold_index]
        if inner_train.empty or inner_test.empty:
            return None
        if task == "classification" and len(np.unique(inner_train["target"])) < 2:
            return None
        if task == "survival" and not (inner_train["event"].to_numpy() == 1).any():
            return None
        try:
            predictions, probabilities = fit_predict(
                params, inner_train, inner_test, fold_index
            )
        except Exception as exc:  # noqa: BLE001
            # One candidate failing to fit (an invalid combination, a
            # degenerate window) must not abort the whole search.
            logger.debug("[modeling] search candidate %s failed: %s", params, exc)
            return float("nan")
        return _score(
            task,
            search_spec.scoring,
            _labels_for(task, inner_test),
            predictions,
            probabilities,
            test_dates,
            entities=test_entities,
            turnover_penalty=float(getattr(search_spec, "turnover_penalty", 0.0)),
            ranking_spec=ranking_spec,
        )

    penalty = float(getattr(search_spec, "instability_penalty", 0.0))
    if search_spec.method == "tpe":
        results = _tpe_trials(
            search_spec, base_params, random_seed, score_fold, len(inner_frames)
        )
    else:
        candidates = list(search_candidates(search_spec, random_seed))
        merged_candidates = [{**base_params, **params} for params in candidates]
        n_folds = len(inner_frames)
        workers = search_pool_workers(
            search_spec.method, len(merged_candidates), n_folds, int(max_parallelism)
        )
        if halving(search_spec):
            # Successive halving: every candidate on the first inner fold,
            # then the better half by running mean on the next, and so on.
            # Fold by fold, so a fold's survivors are known before it runs;
            # the pool, when there is one, scores a fold's survivors side
            # by side after the first has fitted its preprocessing.
            per_candidate = [[] for _ in merged_candidates]
            alive = list(range(len(merged_candidates)))
            for i in range(n_folds):
                if i:
                    alive = _halve(alive, per_candidate)
                per_candidate[alive[0]].append(
                    score_fold(merged_candidates[alive[0]], i)
                )
                rest = alive[1:]
                if workers > 1 and rest:
                    from concurrent.futures import ThreadPoolExecutor

                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        scores = list(
                            pool.map(
                                lambda c: score_fold(merged_candidates[c], i), rest
                            )
                        )
                else:
                    scores = [score_fold(merged_candidates[c], i) for c in rest]
                for c, score in zip(rest, scores):
                    per_candidate[c].append(score)
            finished = set(alive)
        elif workers > 1:
            # The first candidate runs alone, so each inner fold's
            # preprocessing is fitted once and cached before anything
            # reads it; every remaining (candidate, fold) pair is then
            # scored side by side. Scores are gathered in spec order
            # whatever order the threads finish in, so the result is the
            # sequential one.
            from concurrent.futures import ThreadPoolExecutor

            first = [score_fold(merged_candidates[0], i) for i in range(n_folds)]
            jobs = [
                (c, i) for c in range(1, len(merged_candidates)) for i in range(n_folds)
            ]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                rest = list(
                    pool.map(
                        lambda job: score_fold(merged_candidates[job[0]], job[1]), jobs
                    )
                )
            per_candidate = [first] + [
                rest[k * n_folds : (k + 1) * n_folds]
                for k in range(len(merged_candidates) - 1)
            ]
        else:
            per_candidate = [
                [score_fold(merged, i) for i in range(n_folds)]
                for merged in merged_candidates
            ]
        results = [
            _candidate(params, fold_scores, penalty)
            for params, fold_scores in zip(candidates, per_candidate)
        ]
        if halving(search_spec):
            for c, record in enumerate(results):
                record["pruned"] = c not in finished
    _mark_frontier(results)

    scored = [r for r in results if np.isfinite(r["score"])]
    if not scored:
        return dict(base_params), {
            "searched": False,
            "method": search_spec.method,
            "reason": "no candidate could be scored on any inner fold",
            "candidates": results,
        }
    # Under halving a pruned candidate's mean covers only the early folds it
    # reached, which is not comparable with a survivor's; it cannot win.
    finalists = (
        [r for r in scored if not r["pruned"]] if halving(search_spec) else scored
    ) or scored
    best = max(finalists, key=lambda r: r["score"])
    report = {
        "searched": True,
        "method": search_spec.method,
        "scoring": search_spec.scoring,
        "n_candidates": len(results),
        "n_inner_folds": len(fold_masks),
        "max_parallelism": (
            int(max_parallelism)
            if reported_parallelism is None
            else reported_parallelism
        ),
        "turnover_penalty": float(getattr(search_spec, "turnover_penalty", 0.0)),
        "instability_penalty": penalty,
        "embargo": int(embargo),
        # Per inner fold. Zero everywhere means the training window
        # carried no label ends, not that nothing overlapped.
        "n_train_rows_purged_overlap": purged_per_fold,
        "purged_on_label_end": label_end is not None,
        "purge": (
            (purge_basis or "label_end") if label_end is not None else "not_applicable"
        ),
        # Repeated grid values dropped before enumerating, per axis; empty
        # for a clean grid. n_candidates above counts the distinct ones.
        "duplicate_values_dropped": duplicate_grid_values(search_spec),
        "best_params": best["params"],
        "best_score": best["score"],
        # Sorted best-first and kept whole: a caller can see how flat the
        # surface was, which is the difference between a real choice and a
        # coin flip dressed up as one.
        "candidates": sorted(
            results,
            key=lambda r: (-r["score"] if np.isfinite(r["score"]) else float("inf")),
        ),
    }
    if search_spec.scoring == "ndcg":
        report["ndcg_at"] = int(ranking_spec.ndcg_at[0])
        report["n_grades"] = int(ranking_spec.n_grades)
    if search_spec.method == "tpe" or halving(search_spec):
        report["n_trials_pruned"] = sum(1 for r in results if r.get("pruned"))
    return {**base_params, **best["params"]}, report


def _tpe_trials(
    search_spec: Any,
    base_params: Dict[str, Any],
    random_seed: int,
    score_fold: Callable[[Dict[str, Any], int], Optional[float]],
    n_folds: int,
) -> List[Dict[str, Any]]:
    """
    `max_trials` candidates chosen by optuna's TPE sampler, each scored on
    the same inner folds a grid candidate is.

    The sampler is seeded from the spec's `random_seed`, so a fold's search
    is reproducible; the study is in memory and single-threaded, because
    an inner search that ran in parallel would fit the same fold's
    pipeline in several processes at once for no gain. With
    `early_pruning`, a trial reports its running mean after each inner
    fold and is stopped when that falls below the median of the completed
    trials at the same point; its score is what it had when stopped, and
    the report says it was pruned rather than letting a half-scored trial
    pass as a whole one.
    """
    require_optuna("search_best_params")
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def suggest(trial: Any) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        # Distinct choices, as the grid backends enumerate them: a choice
        # listed twice would otherwise be one the sampler starts out twice
        # as likely to draw.
        for name, choices in sorted(distinct_param_grid(search_spec).items()):
            params[name] = trial.suggest_categorical(name, list(choices))
        for name in sorted(search_spec.param_ranges):
            axis = search_spec.param_ranges[name]
            if axis.integer:
                params[name] = trial.suggest_int(
                    name, int(axis.low), int(axis.high), log=bool(axis.log)
                )
            else:
                params[name] = trial.suggest_float(
                    name, float(axis.low), float(axis.high), log=bool(axis.log)
                )
        return params

    results: List[Dict[str, Any]] = []

    def objective(trial: Any) -> float:
        params = suggest(trial)
        merged = {**base_params, **params}
        finite: List[float] = []
        pruned = False
        for fold_index in range(n_folds):
            score = score_fold(merged, fold_index)
            if score is not None and np.isfinite(score):
                finite.append(float(score))
            if search_spec.early_pruning and finite:
                trial.report(float(np.mean(finite)), step=fold_index)
                if trial.should_prune():
                    pruned = True
                    break
        record = _candidate(
            params, finite, float(getattr(search_spec, "instability_penalty", 0.0))
        )
        record["pruned"] = pruned
        results.append(record)
        value = record["score"]
        if pruned:
            raise optuna.TrialPruned()
        if not np.isfinite(value):
            # optuna treats a NaN objective as a failed trial and moves on,
            # which is the right reading of "could not be scored".
            return float("nan")
        return value

    pruner = (
        optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=0)
        if search_spec.early_pruning
        else optuna.pruners.NopPruner()
    )
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=int(random_seed)),
        pruner=pruner,
    )
    study.optimize(objective, n_trials=int(search_spec.max_trials), n_jobs=1)
    return results


__all__ = [
    "distinct_param_grid",
    "duplicate_grid_values",
    "grid_duplicates_warning",
    "inner_fold_count",
    "n_search_candidates",
    "optuna_available",
    "rank_turnover",
    "require_optuna",
    "search_best_params",
    "search_candidates",
    "search_pool_workers",
]
