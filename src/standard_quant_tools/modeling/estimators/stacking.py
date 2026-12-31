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

GATED ON A FEATURE -- a mixture of experts. With `gate` naming one of the
model's input columns, each base gets two weights instead of one: a for a
row whose gate is low and b for one whose gate is high, and a row's weight
on base k is (1 - z) a_k + z b_k, z its gate value's rank among the
training window's, in [0, 1]. So the prediction is sum_k g_k(x) f_k(x) with
a gate learned, like the plain weights, by non-negative least squares on
the inner out-of-sample predictions -- now of (1 - z) f_k and z f_k. A
rank, not the value: the pipeline may have scaled the column, and a
monotone step leaves the rank as it was. Gate on a regime feature
(risk.hmm_stress_probability, a volatility) and the stack can learn that a
base is worth more in one regime than the other.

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
        if kind == "variance_log_link":
            raise ValidationError(
                "Fit variance_log_link directly. A stack's unconstrained intercept "
                "would discard its guarantee of positive variance predictions."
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
        gate: Optional[str] = None,
        random_state: int = 0,
    ):
        self.base = base
        self.inner_folds = inner_folds
        self.gate = gate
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
        feature_names: Optional[List[str]] = None,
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
        self.gate_column_ = self._gate_column(feature_names)
        if self.gate_column_ is not None:
            # The training window's gate values, sorted: a row's z is the
            # share of them at or below its own.
            values = X[:, self.gate_column_].astype("float64")
            self.gate_values_ = np.sort(values[np.isfinite(values)])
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
                    columns=feature_names,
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
            self._meta_inputs(X[covered], inner[covered]),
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
                columns=feature_names,
            )
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        stacked = np.column_stack([model.predict(X) for model in self.bases_])
        return self.meta_.predict(self._meta_inputs(X, stacked))

    def _gate_column(self, feature_names: Optional[List[str]]) -> Optional[int]:
        if self.gate is None:
            return None
        names = list(feature_names or [])
        if self.gate not in names:
            raise ValidationError(
                f"a stack gated on {self.gate!r} needs it among the model's "
                f"input columns, and they are {names[:12]}"
                + (" ..." if len(names) > 12 else "")
                + ". Add the feature to the dataset, or gate on one it has; a "
                "step that replaces columns (pca) leaves none to gate on."
            )
        return names.index(self.gate)

    def _meta_inputs(self, X: np.ndarray, predictions: np.ndarray) -> np.ndarray:
        """What the meta-model weighs: the bases' predictions, or, gated,
        (1 - z) and z times them."""
        if self.gate_column_ is None:
            return predictions
        values = X[:, self.gate_column_].astype("float64")
        z = np.searchsorted(self.gate_values_, values, side="right") / max(
            len(self.gate_values_), 1
        )
        # A missing gate value sits at the middle: both regimes' weights,
        # equally.
        z = np.where(np.isfinite(values), z, 0.5)[:, None]
        return np.hstack([(1.0 - z) * predictions, z * predictions])

    def stack_report(self) -> Dict[str, Any]:
        """The learned combination, as a fold or the refit records it.
        Gated, `weights` is each base's weight at the median gate value,
        and the two regimes' weights are reported beside it."""
        names = self._names()
        coef = np.asarray(self.meta_.coef_, dtype=float)
        report: Dict[str, Any] = {}
        if self.gate_column_ is None:
            report["weights"] = dict(zip(names, map(float, coef)))
        else:
            low, high = coef[: len(names)], coef[len(names) :]
            report["gate"] = self.gate
            report["weights"] = dict(zip(names, map(float, (low + high) / 2.0)))
            report["weights_low_gate"] = dict(zip(names, map(float, low)))
            report["weights_high_gate"] = dict(zip(names, map(float, high)))
        report["intercept"] = float(self.meta_.intercept_)
        report["inner_rows"] = self.inner_rows_
        report["inner_correlation"] = dict(zip(names, self.inner_correlations_))
        return report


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
            "gate": ParamBound(
                "str",
                allow_none=True,
                note="an input feature id; each base then gets a weight per gate regime",
            ),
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
