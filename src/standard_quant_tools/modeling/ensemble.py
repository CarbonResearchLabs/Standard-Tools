"""
Combining models, without handing the combiner a look at the answer.

WHY THIS IS SAFE BY CONSTRUCTION. The usual way stacking goes wrong is
fitting the meta-model on base predictions the base models made about their
own training rows. Those predictions are optimistic in a way the meta-model
cannot see and will happily exploit, and the resulting ensemble looks
excellent until it meets a new day.

Nothing here can make that mistake, because the only predictions this module
reads are the OUT-OF-SAMPLE ones `run_model_experiment` already persists --
each row predicted by a fold that did not train on it. A combiner reading
those is reading honest predictions whatever it does with them.

THE COMBINERS THAT FIT NOTHING ARE THE DEFAULT, for the same reason. `mean`,
`median` and `rank_mean` have no parameters, so there is nothing to overfit
and the combined series is out-of-sample exactly as much as its inputs were.
`weighted` takes the weights from the caller rather than learning them. A
FITTED combiner is a different animal: `stacked` learns its weights walk-
forward, each block of dates combined with weights fitted only on outcomes
that had become known before it -- see `stacking.py` for the rule and what
it reports when there is nothing to learn.

RANK, NOT LEVEL, IS USUALLY RIGHT. Two models predicting the same thing on
different scales -- a return in basis points and a rank in [-0.5, 0.5] --
average into a number dominated by whichever has the wider spread, which is
a fact about its units and not about its skill. `rank_mean` converts each
model to a within-date rank first, so every model contributes its ORDERING
and none contributes its variance. That is also what the cross-sectional
scorecard measures, so it aligns the combination with the judging.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from standard_quant_tools.error import ValidationError

from . import artifacts as _artifacts
from .prediction_contract import prediction_contract
from .registry.model_registry import load_manifest, resolve_model_artifact
from .specs import SCORE_TASKS
from .stacking import (
    DEFAULT_MIN_HISTORY_DATES,
    DEFAULT_REFIT_EVERY,
    centred_ranks,
    stack_inputs,
    stack_walk_forward,
    stacking_verdict,
    stacking_warnings,
)
from .validation.distributional import INTERVAL_COLUMNS, quantile_columns

#: How the base predictions become one series.
METHODS = ("mean", "median", "rank_mean", "weighted", "stacked")
#: The methods that combine within-date ranks, so models on different
#: scales may enter together.
RANK_METHODS = ("rank_mean", "stacked")

#: The columns a persisted out-of-sample prediction frame carries.
PREDICTION_COLUMNS = ("date", "entity", "prediction")


def load_oos_predictions(
    model_id: str, *, keep_path: bool = False, keep_distribution: bool = False
) -> pd.DataFrame:
    """
    One model's out-of-sample predictions, verified against its manifest.

    `keep_path` keeps the `path` column a combinatorial-CV model's frame
    carries -- under cpcv a (date, entity) is predicted once per path it
    was tested in, so the row is unique only with it. Dropped by default,
    because every consumer that wants ONE prediction per row refuses a cpcv
    model by name rather than silently averaging or picking.

    `keep_distribution` keeps the interval (`lower`, `upper`) and quantile
    columns (`q05` ...) a model trained with intervals or quantiles wrote,
    the quantiles in order of level. Dropped by default, because a consumer
    of the point prediction that finds them has to decide what they mean.
    """
    manifest = load_manifest(model_id)
    uri = manifest.oos_predictions_uri
    if not uri:
        raise ValidationError(
            f"model {model_id!r} records no out-of-sample predictions, so "
            "there is nothing honest to combine. Only a model registered by "
            "run_model_experiment has them."
        )
    # Resolved inside the model's own directory, so a package pulled from
    # an artifact store combines its own predictions rather than looking
    # for the absolute path of the machine that registered it.
    path = resolve_model_artifact(model_id, str(uri))
    # The same check `bridge.py` performs before backtesting, and for the
    # same reason: the structural validation below passes on an edited file
    # that keeps its shape, so a changed prediction column would combine
    # cleanly into numbers the registered model never emitted.
    _artifacts.verify_file(
        path,
        manifest.content_hashes.get("oos_predictions"),
        "oos_predictions",
    )
    frame = _artifacts.load_artifact(str(path))
    missing = [c for c in PREDICTION_COLUMNS if c not in frame.columns]
    if missing:
        raise ValidationError(
            f"model {model_id!r}: its predictions artifact is missing "
            f"{missing}; expected {list(PREDICTION_COLUMNS)}."
        )
    columns = list(PREDICTION_COLUMNS)
    if keep_path and "path" in frame.columns:
        columns.append("path")
    if keep_distribution:
        levels = quantile_columns(frame.columns)
        columns += [c for c in INTERVAL_COLUMNS if c in frame.columns]
        columns += sorted(levels, key=levels.__getitem__)
    out = frame[columns].copy()
    out["date"] = pd.to_datetime(out["date"])
    out["entity"] = out["entity"].astype(str)
    # Reconstruct the source contract for older packages whose parquet
    # files predate prediction metadata.
    out.attrs["prediction_contract"] = {
        **prediction_contract(manifest.task, manifest.target_id),
        "validation_method": getattr(manifest, "validation_method", None),
    }
    return out


def _check_tasks(tasks: Dict[str, str], method: str) -> None:
    """
    Refuse to average quantities that are not the same quantity.

    A classifier emits a probability in [0, 1] and a regressor a return
    around zero. Their mean is arithmetic on incomparable units, and the
    result is dominated by whichever happens to be larger -- which is a
    fact about the encoding, not about either model. `compare_models`
    refuses to RANK across tasks for the same reason; this refuses to
    COMBINE across them.

    Regression and ranking are allowed together: both emit a continuous
    score whose ordering is the meaning, which is what `SCORE_TASKS` names.
    Their LEVELS are not comparable, though -- a ranker's score is
    unscaled and a regressor's is a return -- so only `rank_mean`
    combines them. Measured live, `mean` across the two had standard
    deviations 37x apart, correlated with the ranker at 0.9996 and with
    the regressor at 0.45, and warned about nothing.
    """
    distinct = set(tasks.values())
    if len(distinct) == 1:
        return
    if "survival" in distinct:
        listing = ", ".join(f"{m}={t}" for m, t in sorted(tasks.items()))
        raise ValidationError(
            f"these models answer different questions: {listing}. A survival "
            "model's score is a hazard ordering -- higher means the event "
            "sooner -- not a return forecast, and averaging the two ranks "
            "names by a quantity nobody asked for. Combine survival models "
            "with survival models."
        )
    if distinct <= set(SCORE_TASKS):
        if method not in RANK_METHODS:
            listing = ", ".join(f"{m}={t}" for m, t in sorted(tasks.items()))
            raise ValidationError(
                f"these models emit scores on different scales: {listing}. A "
                "ranking model's score is unscaled and a regression model's is "
                f"a return, so method={method!r} averages levels whose units "
                "differ and the blend is whichever model has the larger scale. "
                "Use method='rank_mean', which compares orderings, to combine a "
                "regression model with a ranking model."
            )
        return
    listing = ", ".join(f"{m}={t}" for m, t in sorted(tasks.items()))
    raise ValidationError(
        f"these models do not predict the same kind of quantity: {listing}. "
        "A classifier's probability lives in [0, 1] and a regressor's return "
        "around zero, so their average is arithmetic on incomparable units "
        "and is dominated by the encoding rather than by either model. "
        "Combine within a task, or convert first and combine the converted "
        "series."
    )


def combine_predictions(
    model_ids: Sequence[str],
    *,
    method: str = "rank_mean",
    weights: Optional[Sequence[float]] = None,
    outcomes: Optional[pd.DataFrame] = None,
    refit_every: int = DEFAULT_REFIT_EVERY,
    min_history_dates: int = DEFAULT_MIN_HISTORY_DATES,
) -> Dict[str, Any]:
    """
    One prediction series from several models' out-of-sample frames.

    Returns the combined frame plus what the combination cost: which rows
    every model covered, and which were dropped because some model had no
    prediction there.

    `outcomes` (date, entity, target, label_end_date) is read by
    method='stacked' only, which fits its weights to it walk-forward;
    `refit_every` and `min_history_dates` shape that fit.
    """
    ids = [str(m) for m in model_ids]
    if len(ids) < 2:
        raise ValidationError(
            f"an ensemble needs at least two models; got {len(ids)}. One "
            "model combined with nothing is that model."
        )
    if len(set(ids)) != len(ids):
        duplicates = sorted({m for m in ids if ids.count(m) > 1})
        raise ValidationError(
            f"model_ids repeats {duplicates}. A model listed twice is "
            "silently double-weighted, which is a weighting decision "
            "disguised as a typo -- use `weights` to say it deliberately."
        )
    if method not in METHODS:
        raise ValidationError(f"method={method!r}; expected one of {list(METHODS)}")

    if method == "weighted":
        if weights is None or len(weights) != len(ids):
            raise ValidationError(
                "method='weighted' needs one weight per model, in the same "
                f"order; got {len(weights) if weights else 0} for "
                f"{len(ids)} models."
            )
        values = np.asarray(weights, dtype="float64")
        if not np.all(np.isfinite(values)):
            raise ValidationError(f"weights must all be finite; got {list(weights)}")
        if values.sum() == 0:
            raise ValidationError(
                "weights sum to zero, so the combination is undefined rather "
                "than neutral."
            )
    if method != "stacked" and outcomes is not None:
        raise ValidationError(
            f"outcomes were supplied with method={method!r}, which fits "
            "nothing to them. Pass method='stacked' to learn weights from "
            "them, or drop them."
        )
    if method != "weighted" and weights is not None:
        raise ValidationError(
            f"weights were supplied with method={method!r}, which ignores "
            "them. Pass method='weighted' to use them, or drop them -- "
            "silently ignoring a weighting the caller asked for is how an "
            "ensemble ends up not being the one anybody designed."
        )

    frames: Dict[str, pd.DataFrame] = {}
    tasks: Dict[str, str] = {}
    targets: Dict[str, str] = {}
    for model_id in ids:
        manifest = load_manifest(model_id)
        tasks[model_id] = manifest.task
        targets[model_id] = manifest.target_id
        frames[model_id] = load_oos_predictions(model_id)
    _check_tasks(tasks, method)
    contracts = [prediction_contract(tasks[key], targets[key]) for key in ids]
    roles = {c["role"] for c in contracts}
    if roles.intersection({"risk", "execution"}) and len(set(targets.values())) != 1:
        raise ValidationError(
            "Ensembles containing variance or execution predictions require identical targets and horizons. Different economic quantities cannot share a score."
        )
    validation_methods = {
        f.attrs.get("prediction_contract", {}).get("validation_method")
        for f in frames.values()
    }
    result_task = (
        next(iter(tasks.values())) if len(set(tasks.values())) == 1 else "ranking"
    )
    if method in RANK_METHODS and result_task != "survival":
        result_task = "ranking"
    result_target = (
        next(iter(targets.values())) if len(set(targets.values())) == 1 else None
    )
    contract = prediction_contract(result_task, result_target)
    contract.update(
        validation_method=next(
            (
                m
                for m in ("cpcv", "purged_kfold", "walk_forward")
                if m in validation_methods
            ),
            None,
        ),
        sources=ids,
        combination_method=method,
    )

    warnings: List[str] = []
    if len(set(targets.values())) > 1:
        listing = ", ".join(f"{m}={t}" for m, t in sorted(targets.items()))
        warnings.append(
            "WARNING: these models were trained on DIFFERENT targets "
            f"({listing}). Their predictions can still be combined, and the "
            "result predicts none of them -- read the ensemble's score "
            "against whichever outcome you actually care about rather than "
            "assuming it inherits one."
        )

    wide = None
    per_model_rows = {}
    for model_id, frame in frames.items():
        per_model_rows[model_id] = int(len(frame))
        series = frame.set_index(["date", "entity"])["prediction"].rename(model_id)
        if series.index.has_duplicates:
            raise ValidationError(
                f"model {model_id!r} has more than one prediction for some "
                "(date, entity). A combination cannot say which to use. A "
                "model validated with method='cpcv' predicts each row once per "
                "path; combine walk-forward models, whose rows are unique."
            )
        wide = series.to_frame() if wide is None else wide.join(series, how="inner")

    assert wide is not None
    if wide.empty:
        raise ValidationError(
            "no (date, entity) row is covered by every model, so there is "
            "nothing to combine. Models validated over different windows "
            "share no out-of-sample rows -- check their train/test spans."
        )

    covered = int(len(wide))
    widest = max(per_model_rows.values())
    if covered < widest:
        warnings.append(
            f"NOTE: {covered:,} of {widest:,} rows are covered by EVERY "
            "model, and only those are combined. A model validated over a "
            "shorter window silently shortens the ensemble; the per-model "
            "row counts are reported so the cost is visible."
        )

    stack: Optional[Dict[str, Any]] = None
    values = centred_ranks(wide) if method in RANK_METHODS else wide
    if method == "stacked":
        target, label_end = stack_inputs(wide, outcomes)
        stack = stack_walk_forward(
            wide,
            target,
            label_end,
            refit_every=refit_every,
            min_history_dates=min_history_dates,
        )
        combined = stack["predictions"].reindex(wide.index)
        combined = combined[
            wide.index.get_level_values(0) >= stack["fits"][0]["fit_date"]
        ]
        warnings.extend(stacking_warnings(stack))
    elif method == "median":
        combined = values.median(axis=1)
    elif method == "weighted":
        w = np.asarray(weights, dtype="float64")
        combined = (values * w).sum(axis=1) / w.sum()
    else:  # mean, rank_mean
        combined = values.mean(axis=1)

    before = int(len(combined))
    combined = combined.dropna()
    if len(combined) < before:
        warnings.append(
            f"NOTE: {before - len(combined):,} row(s) had no combined value "
            "-- for rank_mean that is a date carrying a single entity, which "
            "has no cross-section to rank within."
        )
    if combined.empty:
        raise ValidationError(
            "every combined row is null. For method='rank_mean' this means "
            "no date carries more than one entity, so there is no "
            "cross-section to rank."
        )

    out = combined.rename("prediction").reset_index().sort_values(["date", "entity"])
    out.attrs["prediction_contract"] = contract
    stacking: Dict[str, Any] = {}
    if stack is not None:
        stacking = {
            "verdict": stacking_verdict(stack),
            "final_weights": stack["final_weights"],
            "training_evidence": stack["training_evidence"],
            "first_fit_date": str(stack["fits"][0]["fit_date"].date()),
            "n_fits": len(stack["fits"]),
            "rows_before_first_fit": stack["rows_before_first_fit"],
            "weight_turnover": round(stack["weight_turnover"], 4),
        }
    return {
        "predictions": out.reset_index(drop=True),
        "model_ids": ids,
        "method": method,
        "task": result_task,
        "prediction_contract": contract,
        "n_rows": int(len(out)),
        "rows_per_model": per_model_rows,
        "rows_covered_by_all": covered,
        "correlations": _pairwise_correlation(values),
        # WHICH correlation, because it is not the same one every time.
        # `values` is the RANKED panel under rank_mean and the raw one
        # otherwise, so the number silently changed meaning with the
        # method -- Spearman-like against Pearson -- under one key.
        "correlation_basis": "rank" if method in RANK_METHODS else "level",
        "stacking": stacking,
        "warnings": warnings,
    }


def _pairwise_correlation(panel: pd.DataFrame) -> Dict[str, float]:
    """
    How alike the base models are, pairwise.

    The number that says whether an ensemble was worth building. Two models
    correlated at 0.98 average into approximately either of them, and the
    diversification a combination is supposed to buy is not there -- which
    is invisible in the ensemble's own score and obvious here.
    """
    if panel.shape[1] < 2:
        return {}
    matrix = panel.corr()
    out: Dict[str, float] = {}
    columns = list(matrix.columns)
    for i, left in enumerate(columns):
        for right in columns[i + 1 :]:
            value = matrix.loc[left, right]
            if pd.notna(value):
                out[f"{left}|{right}"] = float(value)
    return out


__all__ = [
    "METHODS",
    "RANK_METHODS",
    "PREDICTION_COLUMNS",
    "combine_predictions",
    "load_oos_predictions",
]
