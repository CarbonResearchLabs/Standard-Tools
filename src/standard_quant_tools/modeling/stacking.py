"""
A learned combination of models, fitted only on outcomes already known.

WHAT IT FITS. At each refit date t the stacker regresses the within-date
rank of the realized target on the within-date ranks of the base models'
OUT-OF-SAMPLE predictions, using only the rows whose label had ended
before t (`label_end_date < t`). The weights it finds are applied to the
next `refit_every` dates of base predictions, and then it refits with the
labels that have matured since. Every stacked prediction is therefore made
with weights that saw no outcome it is being scored on -- the same
walk-forward rule the base models were validated under, applied one level
up.

WHY THE INPUTS ARE ALREADY OUT-OF-SAMPLE. The classic way stacking goes
wrong is fitting the meta-model on what base models predicted about their
own training rows: those predictions are optimistic in a way the
meta-model rewards. The rows read here were each predicted by a fold that
did not train on them, so the meta-model sees base models as they behave
on new data.

WHY THE LABEL END AND NOT THE DATE. A five-day label dated t-2 is not known
at t: its outcome is three sessions away. Fitting on it hands the weights a
look at returns that overlap the very rows they are about to predict. The
cut is on when the outcome became known, which is what the base models'
purge uses too.

WHY NON-NEGATIVE AND ON RANKS. The weights are non-negative least squares
(Breiman's stacked regressions): a base model can be ignored but not
inverted. A negative weight is the meta-model betting that a model which
was wrong will keep being wrong in the same way, which on a few hundred
dates of noisy cross-sections is more often an overfit than a discovery.
Ranks put every base model in the same units, so a weight is a share of
the ordering rather than a conversion between scales. The weights are
reported normalized to sum to one.

WHAT IT SAYS WHEN THERE IS NOTHING TO LEARN. Fitting weights always
succeeds. To judge the final refit, the stacker reports every base
model's mean daily rank correlation with the target over
its training rows and the t-statistic of that mean, deflated for
overlapping labels (divided by the square root of the label's length in
sessions). When no base model clears |t| >= 2 at the last refit the result
warns that the weights were fitted to noise.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from standard_quant_tools.error import ValidationError

from .features.transforms import cross_sectional_counts, rank_within_date

#: Dates between refits when the caller names none: about a month.
DEFAULT_REFIT_EVERY = 21
#: Dates of matured labels the first fit needs when the caller names none:
#: about six months.
DEFAULT_MIN_HISTORY_DATES = 126
#: A training t-statistic below this, for every base model, means the
#: weights describe noise.
NOISE_T = 2.0


def centred_ranks(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Each column as its within-date rank in [-0.5, 0.5]; NaN on a date with
    one entity, which has no cross-section to rank -- 0.0 would read as
    "exactly average" rather than as "no information", the same rule the
    rank TARGET applies.

    Ranks every column in ONE call rather than looping: the panel is
    (date, entity) by model, and the kernel behind `rank_within_date` takes
    the whole matrix. Measured at 368 ms for three models over 500 entities
    and 1,000 dates looped, 22 ms in one call.
    """
    dates = panel.index.get_level_values(0).to_numpy()
    ranks = rank_within_date(panel, dates)
    counts = cross_sectional_counts(panel, dates)
    with np.errstate(invalid="ignore", divide="ignore"):
        centred = (ranks - 1.0) / (counts - 1.0) - 0.5
    return centred.where(counts > 1)


def _label_length(dates: np.ndarray, label_end: np.ndarray) -> float:
    """Median sessions from a row's date to its label end, on the panel's
    own date axis: the overlap a daily correlation series carries."""
    axis = np.unique(dates)
    known = ~pd.isna(label_end)
    if not known.any():
        return 1.0
    start = np.searchsorted(axis, dates[known])
    end = np.searchsorted(axis, label_end[known], side="right") - 1
    return float(max(1.0, np.median(end - start)))


def _daily_correlations(x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Per-date Pearson correlation of each rank column with the rank target
    -- a Spearman correlation of the underlying values."""
    frame = x.copy()
    target_key = object()  # A model may itself be named "__y".
    frame[target_key] = y
    dates = frame.index.get_level_values(0)

    def one(group: pd.DataFrame) -> pd.Series:
        target = group[target_key]
        return group.drop(columns=target_key).apply(lambda column: column.corr(target))

    return frame.groupby(dates, sort=True).apply(one)


def _training_evidence(
    x: pd.DataFrame, y: pd.Series, overlap: float
) -> Dict[str, Dict[str, float]]:
    daily = _daily_correlations(x, y)
    out: Dict[str, Dict[str, float]] = {}
    for model in x.columns:
        series = daily[model].dropna()
        n = len(series)
        mean = float(series.mean()) if n else float("nan")
        spread = float(series.std(ddof=1)) if n > 1 else float("nan")
        if n > 1 and spread > 0:
            t = mean / spread * math.sqrt(n) / math.sqrt(overlap)
        else:
            t = float("nan")
        out[str(model)] = {"rank_ic": mean, "t": float(t), "dates": int(n)}
    return out


def stack_walk_forward(
    base: pd.DataFrame,
    target: pd.Series,
    label_end: pd.Series,
    *,
    refit_every: int = DEFAULT_REFIT_EVERY,
    min_history_dates: int = DEFAULT_MIN_HISTORY_DATES,
) -> Dict[str, Any]:
    """
    Walk-forward non-negative stacking of base predictions.

    `base` is indexed by (date, entity) with one column per base model;
    `target` and `label_end` share that index (a row may lack either -- it
    is then never fitted on). Returns the stacked predictions for the dates
    from the first fit on, the weights of every refit, and the evidence
    behind the last one.
    """
    if refit_every < 1:
        raise ValidationError(f"refit_every must be at least 1; got {refit_every}.")
    if min_history_dates < 1:
        raise ValidationError(
            f"min_history_dates must be at least 1; got {min_history_dates}."
        )
    if base.shape[1] < 2:
        raise ValidationError("stacking needs at least two base models.")

    base = base.sort_index()
    x = centred_ranks(base)
    target = target.reindex(base.index)
    y = centred_ranks(target.to_frame("target"))["target"]
    ends = pd.to_datetime(label_end.reindex(base.index))

    dates = base.index.get_level_values(0).to_numpy()
    end_values = ends.to_numpy()
    axis = np.unique(dates)
    overlap = _label_length(dates, end_values)
    usable = x.notna().all(axis=1).to_numpy()
    fittable = usable & y.notna().to_numpy() & ~pd.isna(end_values)

    models = [str(c) for c in base.columns]
    pieces: List[pd.Series] = []
    fits: List[Dict[str, Any]] = []
    last_train = None
    position = 0
    while position < len(axis):
        start = axis[position]
        train = fittable & (end_values < start)
        train_dates = np.unique(dates[train])
        if len(train_dates) < min_history_dates:
            position += 1
            continue
        block_end = axis[min(position + refit_every, len(axis)) - 1]
        xt = x.to_numpy()[train]
        yt = y.to_numpy()[train]
        weights, _residual = nnls(xt, yt)
        fallback = not np.any(weights > 0)
        if fallback:
            weights = np.ones(len(models))
        weights = weights / weights.sum()
        block = usable & (dates >= start) & (dates <= block_end)
        pieces.append(pd.Series(x.to_numpy()[block] @ weights, index=base.index[block]))
        last_train = train
        fits.append(
            {
                "fit_date": pd.Timestamp(start),
                "applies_through": pd.Timestamp(block_end),
                "train_rows": int(train.sum()),
                "train_dates": int(len(train_dates)),
                "weights": dict(zip(models, map(float, weights))),
                "equal_weight_fallback": bool(fallback),
            }
        )
        position += refit_every

    if last_train is None:
        raise ValidationError(
            f"no date has {min_history_dates} dates of matured labels before "
            f"it: the base models' common out-of-sample rows span "
            f"{len(axis)} dates, and a label counts only once it has ended. "
            "Lower min_history_dates, or stack models validated over a longer "
            "window."
        )

    # Only the final fit's evidence is reported. Keep its exact maturity
    # mask so labels ending during the prediction block stay excluded.
    evidence = _training_evidence(x[last_train], y[last_train], overlap)
    stacked = pd.concat(pieces).rename("prediction")
    weight_table = np.array([[f["weights"][m] for m in models] for f in fits])
    turnover = (
        float(np.abs(np.diff(weight_table, axis=0)).sum(axis=1).mean() / 2.0)
        if len(fits) > 1
        else 0.0
    )
    return {
        "predictions": stacked,
        "fits": fits,
        "final_weights": fits[-1]["weights"],
        "training_evidence": evidence,
        "label_length_sessions": overlap,
        "rows_before_first_fit": int((usable & (dates < fits[0]["fit_date"])).sum()),
        "weight_turnover": turnover,
    }


def stacking_verdict(result: Dict[str, Any]) -> str:
    """One word an agent can act on: 'use_stacked' when some base model's
    training evidence at the last refit clears NOISE_T, else
    'prefer_rank_mean' -- the weights were fitted to noise."""
    best = max(
        (
            abs(e["t"])
            for e in result["training_evidence"].values()
            if np.isfinite(e["t"])
        ),
        default=0.0,
    )
    return "use_stacked" if best >= NOISE_T else "prefer_rank_mean"


def stacking_warnings(result: Dict[str, Any]) -> List[str]:
    """What the fitted weights can and cannot be trusted for."""
    notes: List[str] = []
    evidence = result["training_evidence"]
    if stacking_verdict(result) != "use_stacked":
        listing = ", ".join(
            f"{m} rank IC {e['rank_ic']:+.4f} (t {e['t']:+.2f})"
            for m, e in evidence.items()
        )
        notes.append(
            "WARNING: at the last refit no base model's rank correlation with "
            f"the target cleared |t| >= {NOISE_T:g} over the matured training "
            f"rows ({listing}; t deflated by the "
            f"{result['label_length_sessions']:g}-session label overlap). The "
            "weights were fitted to noise and will move with it: read the "
            "stack as no better than rank_mean until a base model carries "
            "evidence."
        )
    fallbacks = sum(1 for f in result["fits"] if f["equal_weight_fallback"])
    if fallbacks:
        notes.append(
            f"NOTE: {fallbacks} of {len(result['fits'])} refit(s) found every "
            "base model's best non-negative weight to be zero -- each one "
            "anti-correlated with the target over its training rows -- and "
            "fell back to equal weights for that block."
        )
    if result["rows_before_first_fit"]:
        notes.append(
            f"NOTE: {result['rows_before_first_fit']:,} row(s) dated before the "
            f"first refit ({result['fits'][0]['fit_date'].date()}) are not "
            "stacked: no weights could be fitted on outcomes known before "
            "them. The stacked series starts there, and a comparison with "
            "another combination should be made over the same dates."
        )
    if result["weight_turnover"] > 0.25:
        notes.append(
            f"NOTE: the weights moved by {result['weight_turnover']:.0%} of "
            "their total between consecutive refits on average. Weights that "
            "move that much are tracking recent luck as much as skill."
        )
    return notes


def stack_inputs(
    wide: pd.DataFrame, outcomes: Optional[pd.DataFrame]
) -> "tuple[pd.Series, pd.Series]":
    """The target and label end aligned to the base predictions' rows."""
    if outcomes is None:
        raise ValidationError(
            "method='stacked' fits its weights on realized outcomes, and none "
            "were given. Pass the dataset the base models were fit on, whose "
            "target and label_end_date the weights are fitted to."
        )
    missing = [
        c
        for c in ("date", "entity", "target", "label_end_date")
        if c not in outcomes.columns
    ]
    if missing:
        raise ValidationError(
            f"the outcomes frame is missing {missing}: stacking needs each "
            "row's realized target and the date that target became known."
        )
    frame = outcomes[["date", "entity", "target", "label_end_date"]].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["entity"] = frame["entity"].astype(str)
    frame = frame.drop_duplicates(subset=["date", "entity"]).set_index(
        ["date", "entity"]
    )
    aligned = frame.reindex(wide.index)
    return aligned["target"], aligned["label_end_date"]


__all__ = [
    "DEFAULT_MIN_HISTORY_DATES",
    "DEFAULT_REFIT_EVERY",
    "NOISE_T",
    "centred_ranks",
    "stack_inputs",
    "stack_walk_forward",
    "stacking_verdict",
    "stacking_warnings",
]
