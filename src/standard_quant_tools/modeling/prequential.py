"""
Prequential learning: predict each date, then learn from the labels that
have closed.

A SEPARATE MODE, NOT A FOLD. Walk-forward validation refits on every fold
and `estimators/online.py` keeps `partial_fit` out of it on purpose: a
model warm-started from the previous fold carries rows that sit inside the
next fold's purge. Here there are no folds to break. The dates are walked
once, in order, and on each date

    1. every row whose label had closed BEFORE the date (label_end_date <
       date) and was not yet learned from is learned from, oldest first;
    2. the date's rows are predicted by the model as it then stands;
    3. those rows wait until their own labels close.

So no prediction comes from a model that has seen its own outcome or any
label still open when it was made -- the guarantee walk-forward's purge
gives, kept row by row rather than fold by fold. The cost is that a model
is never refitted from scratch: an update rule decides how much the past
still counts.

TWO LEARNERS.

- `rls`: recursive least squares, a Kalman filter on the coefficients of a
  linear model with an intercept. `ridge` is its prior precision; with no
  `halflife` it is, at every date, exactly the ridge regression of every
  label learned so far (intercept penalized alike). With a `halflife` in
  dates, the information older rows carry decays by half every `halflife`
  dates, so the coefficients follow a relationship that moves.
- `sgd`: the registered SGD regressor, updated with `partial_fit` on each
  date's newly closed rows, its parameters checked as the estimator's.

Preprocessing is limited to the STATELESS steps (the per-date
cross-sectional ones): a fitted step would need a streaming state of its
own, which none here has. A learner predicts nothing until it has learned
from ten rows per coefficient.

LINEAGE. Every `checkpoint_every` dates, and at the end, a checkpoint
records the date, the rows learned from, the latest label end among them,
the coefficients, and a hash chained to the previous checkpoint's, so a
version of the model names the one it grew from.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from standard_quant_tools._blas import single_threaded_blas
from standard_quant_tools.error import ValidationError

from .preprocessing.base import FoldContext
from .preprocessing.pipeline import fit_pipeline, step_types
from .preprocessing.registry import get_preprocessor

LEARNERS = ("rls", "sgd")

#: Rows learned from per coefficient before the first prediction.
ROWS_PER_COEFFICIENT = 10


class _RecursiveLeastSquares:
    """y = b0 + x'b by recursive least squares with a ridge prior and an
    optional per-date forgetting factor.

    Kept in information form: the precision A (the ridge prior plus every
    learned row's z z', z = [1, x]) and b (the sum of z y), with the
    coefficients the solution of A beta = b. Learning a date's rows is one
    rank-n update of both, which is the same posterior the row-by-row
    Kalman update reaches, without its per-row loop.
    """

    def __init__(self, n_features: int, ridge: float, halflife: Optional[float]):
        k = n_features + 1
        self.beta = np.zeros(k)
        self.precision = np.eye(k) * float(ridge)
        self.weighted_targets = np.zeros(k)
        self.decay = 1.0 if halflife is None else 0.5 ** (1.0 / float(halflife))

    def learn(self, X: np.ndarray, y: np.ndarray) -> None:
        # Older information discounted once per date, before the date's
        # rows, the prior with it.
        design = np.column_stack([np.ones(len(X)), X])
        self.precision *= self.decay
        self.weighted_targets *= self.decay
        self.precision += design.T @ design
        self.weighted_targets += design.T @ y
        self.beta = np.linalg.solve(self.precision, self.weighted_targets)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.beta[0] + X @ self.beta[1:]

    def coefficients(self) -> List[float]:
        return [float(v) for v in self.beta]


class _SGD:
    def __init__(self, params: Dict[str, Any]):
        from sklearn.linear_model import SGDRegressor

        from .estimators.registry import validate_params

        validate_params("regression", "sgd", params)
        self.model = SGDRegressor(**params)
        self.fitted = False

    def learn(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.partial_fit(X, y)
        self.fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def coefficients(self) -> List[float]:
        if not self.fitted:
            return []
        return [float(self.model.intercept_[0])] + [float(v) for v in self.model.coef_]


def _learner(learner: str, params: Dict[str, Any], n_features: int):
    params = dict(params or {})
    if learner == "rls":
        unknown = sorted(set(params) - {"ridge", "halflife"})
        if unknown:
            raise ValidationError(
                f"prequential learner 'rls' takes ridge and halflife; got {unknown}."
            )
        ridge = float(params.get("ridge", 1.0))
        halflife = params.get("halflife")
        if not ridge > 0:
            raise ValidationError(f"rls: ridge must be > 0, got {ridge}.")
        if halflife is not None and not float(halflife) >= 1:
            raise ValidationError(
                f"rls: halflife is in dates and must be >= 1, got {halflife}."
            )
        return _RecursiveLeastSquares(n_features, ridge, halflife)
    if learner == "sgd":
        return _SGD(params)
    raise ValidationError(
        f"unknown prequential learner {learner!r}; expected one of {list(LEARNERS)}."
    )


def _stateless_features(
    panel: pd.DataFrame, feature_ids: Sequence[str], steps: Sequence[Any]
) -> pd.DataFrame:
    """The feature columns after the stateless steps, applied once to the
    whole panel: a stateless step reads each date's own cross-section and
    fits nothing, so applying it date by date gives the same columns."""
    X = panel[list(feature_ids)].astype(float)
    if not steps:
        return X
    fitted = [t for t in step_types(steps) if not get_preprocessor(t).stateless]
    if fitted:
        raise ValidationError(
            f"prequential learning takes stateless preprocessing steps only; "
            f"{fitted} fit a state on training rows, and a prequential run has "
            "no training window to fit it on. Use the cross-sectional steps "
            "(cross_sectional_rank, cross_sectional_standardize, group_demean, "
            "residualize, missing_indicator)."
        )
    ctx = FoldContext(
        dates=panel["date"].to_numpy(), entities=panel["entity"].to_numpy()
    )
    return fit_pipeline(steps, X, ctx)[1]


def run_prequential(
    panel: pd.DataFrame,
    feature_ids: Sequence[str],
    *,
    learner: str = "rls",
    params: Optional[Dict[str, Any]] = None,
    steps: Sequence[Any] = (),
    checkpoint_every: int = 21,
) -> Dict[str, Any]:
    """
    Walk `panel` (date, entity, the feature columns, target,
    label_end_date) once in date order: learn from the labels that closed
    before each date, then predict it.

    Returns `predictions` (date, entity, prediction, target, label_end_date
    for every predicted row), `checkpoints`, and counts.
    """
    for column in ("date", "entity", "target", "label_end_date"):
        if column not in panel.columns:
            raise ValidationError(
                f"run_prequential: the panel has no {column!r} column; the "
                "label's end date is what says when a row may be learned from."
            )
    if int(checkpoint_every) < 1:
        raise ValidationError(f"checkpoint_every must be >= 1, got {checkpoint_every}.")
    panel = panel.sort_values(["date", "entity"], kind="stable").reset_index(drop=True)
    features = _stateless_features(panel, feature_ids, steps)
    X = features.to_numpy(dtype=float)
    columns = list(features.columns)
    y = panel["target"].to_numpy(dtype=float)
    dates = panel["date"].to_numpy()
    label_end = panel["label_end_date"].to_numpy()
    usable = np.isfinite(X).all(axis=1) & np.isfinite(y)
    model = _learner(learner, params or {}, X.shape[1])
    minimum = ROWS_PER_COEFFICIENT * (X.shape[1] + 1)

    early = label_end < dates
    if early.any():
        raise ValidationError(
            f"run_prequential: {int(early.sum())} row(s) have a label_end_date "
            "before their own date; a label cannot close before it opens."
        )
    unique_dates, starts = np.unique(dates, return_index=True)
    bounds = list(starts) + [len(panel)]
    # Rows waiting for their labels, ordered by the date their label
    # closes; learned from oldest label first.
    waiting = np.argsort(label_end, kind="stable")
    waiting = waiting[usable[waiting]]
    # How many of them had closed before each date (label_end < date).
    closed_by = np.searchsorted(label_end[waiting], unique_dates, side="left")

    predictions = np.full(len(panel), np.nan)
    n_learned = 0
    latest_label_end = None
    checkpoints: List[Dict[str, Any]] = []
    previous_hash = ""

    def checkpoint(date) -> None:
        nonlocal previous_hash
        coefficients = model.coefficients()
        digest = hashlib.sha256(
            (previous_hash + repr(coefficients) + str(n_learned)).encode()
        ).hexdigest()[:16]
        checkpoints.append(
            {
                "date": str(pd.Timestamp(date).date()),
                "n_rows_learned": int(n_learned),
                "latest_label_end": (
                    None
                    if latest_label_end is None
                    else str(pd.Timestamp(latest_label_end).date())
                ),
                "coefficients": coefficients,
                "state_hash": digest,
                "previous_hash": previous_hash or None,
            }
        )
        previous_hash = digest

    # On one BLAS thread, so the coefficients do not depend on the core
    # count of the machine.
    with single_threaded_blas():
        for d, date in enumerate(unique_dates):
            rows = np.arange(bounds[d], bounds[d + 1])
            # 1. Learn from every row whose label had closed before this
            # date; such a row's own date is earlier still, so it was
            # predicted first.
            closed = np.sort(
                waiting[(closed_by[d - 1] if d else 0) : closed_by[d]], kind="stable"
            )
            if closed.size:
                model.learn(X[closed], y[closed])
                n_learned += int(closed.size)
                latest_label_end = label_end[closed].max()
            # 2. Predict the date with the model as it now stands.
            if n_learned >= minimum:
                ok = rows[usable[rows]]
                if ok.size:
                    predictions[ok] = model.predict(X[ok])
            # 3. The date's rows now wait for their labels.
            if (d + 1) % int(checkpoint_every) == 0:
                checkpoint(date)
    if unique_dates.size and (unique_dates.size % int(checkpoint_every)):
        checkpoint(unique_dates[-1])

    predicted = np.isfinite(predictions)
    frame = panel.loc[predicted, ["date", "entity", "target", "label_end_date"]]
    frame.insert(2, "prediction", predictions[predicted])
    return {
        "predictions": frame.reset_index(drop=True),
        "checkpoints": checkpoints,
        "learner": learner,
        "params": dict(params or {}),
        "features": columns,
        "n_rows": int(len(panel)),
        "n_rows_unusable": int((~usable).sum()),
        "n_rows_learned": int(n_learned),
        "n_rows_predicted": int(predicted.sum()),
        "first_prediction_date": (
            str(pd.Timestamp(frame["date"].iloc[0]).date()) if len(frame) else None
        ),
        "rows_before_first_prediction": int(minimum),
    }


__all__ = ["LEARNERS", "ROWS_PER_COEFFICIENT", "run_prequential"]
