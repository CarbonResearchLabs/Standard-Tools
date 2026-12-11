"""
A stack of regressors, fitted by nested temporal cross-fitting.

`EstimatorSpec(type="stacked", params={"base": [...], "inner_folds": 4})`
is one estimator to the engine, so every outer walk-forward fold, the
deployed refit and a conformal refit build and fit the WHOLE stack the way
they fit any estimator: one fold lifecycle, whatever is inside it.

INSIDE ONE FIT -- one outer training window:

  1. The window's dates are cut into expanding inner walk-forward folds,
     sized by the search's own rule (`_inner_splitter`), each with an
     embargo of the label horizon before its test block and every training
     row purged whose label reaches into the block.
  2. Each base model is fitted on each inner training block and predicts
     the inner test block. Those predictions are out-of-sample for the
     rows they cover, and they never leave the outer training window.
  3. The meta-model -- non-negative least squares with an intercept -- is
     fitted on those inner out-of-sample predictions against the realized
     target. A base can be ignored, not inverted.
  4. Every base is refit on the whole window, and the stack predicts the
     outer test rows as intercept + weights . base predictions.

So no row's outcome reaches a weight that is used to predict it: the outer
fold's test rows are outside the window, and inside it the weights read
only predictions made by models that had not seen the rows predicted.

Every base fit goes through the engine's `_fit`, so a base with early
stopping holds out its own window's last dates with the horizon embargo,
exactly as it would alone. Bases are fitted on one thread each.

Regression only: a stack of classifiers would combine probabilities, and
its calibration is a separate question this does not answer.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from standard_quant_tools.error import ValidationError

from .bounds import EstimatorParamSchema, ParamBound
from .registry import EstimatorCost, get_estimator_class, register_estimator

#: Base models a stack takes: two is the least that is a combination, and
#: past five the meta-model's weights outrun the inner predictions they are
#: fitted on.
MIN_BASE, MAX_BASE = 2, 5


def _base_is_required(params: Dict[str, Any]) -> None:
    if "base" not in params:
        raise ValidationError(
            "estimator 'stacked' needs params.base: the 2-5 regression "
            'estimators it combines, each {"type": ..., "params": {...}}.'
        )


def validate_base_list(estimator: str, name: str, value: Any) -> None:
    """A stack's `base`: 2-5 entries of {"type", "params"}, each a
    registered regression estimator with params its own schema accepts,
    none of them a stack."""
    from .registry import validate_params

    if not isinstance(value, (list, tuple)) or not (MIN_BASE <= len(value) <= MAX_BASE):
        raise ValidationError(
            f"estimator {estimator!r}: parameter {name!r} must be a list of "
            f"{MIN_BASE} to {MAX_BASE} base estimators, each "
            '{"type": ..., "params": {...}}; got '
            f"{value!r}."
        )
    for entry in value:
        if not isinstance(entry, dict) or set(entry) - {"type", "params"}:
            raise ValidationError(
                f"estimator {estimator!r}: each {name!r} entry is "
                '{"type": ..., "params": {...}}; got '
                f"{entry!r}."
            )
        kind = entry.get("type")
        if kind == "stacked":
            raise ValidationError(
                f"estimator {estimator!r}: a stack cannot contain a stack."
            )
        get_estimator_class("regression", str(kind))
        params = entry.get("params") or {}
        if not isinstance(params, dict):
            raise ValidationError(
                f"estimator {estimator!r}: base {kind!r} params must be a dict; "
                f"got {params!r}."
            )
        validate_params("regression", str(kind), params)


class StackedRegressor(RegressorMixin, BaseEstimator):
    """Base regressors combined by non-negative weights fitted on their
    inner walk-forward out-of-sample predictions. See the module docstring."""

    def __init__(
        self,
        base: Optional[List[Dict[str, Any]]] = None,
        inner_folds: int = 4,
        random_state: int = 0,
    ):
        self.base = base
        self.inner_folds = inner_folds
        self.random_state = random_state

    def _new_bases(self) -> List[Any]:
        from ..engine import _instantiate

        validate_base_list("stacked", "base", self.base)
        return [
            _instantiate(
                get_estimator_class("regression", entry["type"]),
                dict(entry.get("params") or {}),
                int(self.random_state),
                n_jobs=1,
                exact_n_jobs=True,
            )
            for entry in list(self.base or [])
        ]

    def _names(self) -> List[str]:
        names: List[str] = []
        for entry in self.base or []:
            name = str(entry["type"])
            names.append(name if name not in names else f"{name}_{len(names)}")
        return names

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        *,
        sample_index: Any = None,
        horizon: Optional[int] = None,
    ) -> "StackedRegressor":
        from ..engine import _fit
        from ..validation.search import _inner_splitter
        from ..validation.walk_forward import label_overlap_mask

        if sample_index is None:
            raise ValidationError(
                "a stacked estimator cuts its inner folds on the dates of the "
                "rows it is fitted on, and was given none. It is fitted by "
                "run_model_experiment, which supplies them."
            )
        X = np.asarray(X)
        y = np.asarray(y, dtype="float64")
        embargo = max(int(horizon or 0), 0)
        row_dates = np.asarray(sample_index.dates)
        row_label_end = sample_index.label_end
        dates = np.unique(row_dates)
        splitter = _inner_splitter(
            len(dates), int(self.inner_folds), embargo, scheme="expanding"
        )
        if splitter is None:
            raise ValidationError(
                f"a stacked estimator needs {int(self.inner_folds) + 1} inner "
                f"blocks of dates after a {embargo}-date embargo, and this "
                f"training window has {len(dates)} dates. Lower inner_folds or "
                "widen train_window."
            )
        date_code = np.searchsorted(dates, row_dates)

        inner = np.full((len(y), len(self.base or [])), np.nan)
        for train_dates, test_dates in splitter.split(dates):
            in_train = np.zeros(len(dates), dtype=bool)
            in_train[train_dates] = True
            in_test = np.zeros(len(dates), dtype=bool)
            in_test[test_dates] = True
            train_mask = in_train[date_code]
            test_mask = in_test[date_code]
            train_mask &= ~label_overlap_mask(
                train_mask,
                row_dates,
                row_label_end,
                dates[test_dates[0]],
                dates[test_dates[-1]],
            )
            if not train_mask.any():
                continue
            for k, model in enumerate(self._new_bases()):
                _fit(
                    model,
                    X[train_mask],
                    y[train_mask],
                    None if sample_weight is None else sample_weight[train_mask],
                    index=sample_index.take(train_mask),
                    horizon=horizon,
                )
                inner[test_mask, k] = model.predict(X[test_mask])

        covered = ~np.isnan(inner).any(axis=1)
        if covered.sum() < 2:
            raise ValidationError(
                "the stack's inner folds produced no out-of-sample base "
                "predictions to fit its weights on. Widen train_window or "
                "lower inner_folds."
            )
        meta = LinearRegression(positive=True)
        meta.fit(
            inner[covered],
            y[covered],
            sample_weight=None if sample_weight is None else sample_weight[covered],
        )
        self.meta_ = meta
        self.inner_rows_ = int(covered.sum())
        self.inner_correlations_ = [
            float(np.corrcoef(inner[covered, k], y[covered])[0, 1])
            for k in range(inner.shape[1])
        ]

        self.bases_ = self._new_bases()
        for model in self.bases_:
            _fit(
                model,
                X,
                y,
                sample_weight,
                index=sample_index,
                horizon=horizon,
            )
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        stacked = np.column_stack([model.predict(X) for model in self.bases_])
        return self.meta_.predict(stacked)

    def stack_report(self) -> Dict[str, Any]:
        """The learned combination, as a fold or the refit records it."""
        names = self._names()
        return {
            "weights": dict(zip(names, map(float, self.meta_.coef_))),
            "intercept": float(self.meta_.intercept_),
            "inner_rows": self.inner_rows_,
            "inner_correlation": dict(zip(names, self.inner_correlations_)),
        }


def stacking_run_warnings(
    folds: List[Dict[str, Any]], refit: Optional[Dict[str, Any]]
) -> List[str]:
    """Said once per run: the folds, and the deployed refit, whose weights
    are all zero -- every base's inner out-of-sample predictions moved
    against the target or not at all, so the stack predicts its intercept,
    one number for every row, and its out-of-sample score is a constant's."""
    reports = [f["stacking"] for f in folds if f.get("stacking")]
    empty = [r for r in reports if not any(w > 0 for w in r["weights"].values())]
    refit_empty = refit is not None and not any(
        w > 0 for w in refit["weights"].values()
    )
    if not empty and not refit_empty:
        return []
    deployed = (
        " The DEPLOYED refit is one of them: score_model returns the same "
        "number for every entity."
        if refit_empty
        else ""
    )
    return [
        f"WARNING: the stack's weights are all zero in {len(empty)} of "
        f"{len(reports)} fold(s): no base model's inner out-of-sample "
        "predictions correlated positively with the target, so those folds "
        f"predict a constant.{deployed} The bases carry no signal the stack "
        "could use on these features; read each fold's "
        "stacking.inner_correlation."
    ]


register_estimator(
    "regression",
    "stacked",
    StackedRegressor,
    EstimatorParamSchema(
        bounds={
            "base": ParamBound(
                "estimators",
                note=(
                    "2-5 regression estimators, each " '{"type": ..., "params": {...}}'
                ),
            ),
            "inner_folds": ParamBound("int", minimum=2, maximum=10),
        },
        compatibility=(_base_is_required,),
    ),
    # Each base fitted inner_folds + 1 times on one thread. On a 15,030-row,
    # 8-feature window of a daily panel at inner_folds=4: ridge with lasso
    # 0.02 s, ridge with lightgbm 0.58 s, ridge with mlp 14.8 s. Declared
    # by the dearest base a stack may hold.
    cost=EstimatorCost("high", "one"),
)

__all__ = ["StackedRegressor", "stacking_run_warnings", "validate_base_list"]
