"""Regularized additive models with fold-local B-splines and flat tails."""

from __future__ import annotations

from inspect import signature
from typing import Any

import numpy as np
from scipy.interpolate import BSpline
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.utils.validation import check_is_fitted

from standard_quant_tools.error import ValidationError

from ._numerics import matrix, vector, weights
from .bounds import EstimatorParamSchema, ParamBound
from .registry import EstimatorCost, register_estimator, validate_params
from .workspace import check_size, spline_width


class _AdditiveSpline(BaseEstimator):
    """One uniform clamped basis per feature, with an unpenalized intercept.

    The partition of unity makes one basis column redundant. Drop the last
    column per feature. Only arrays and the linear head are persisted, so
    the loader never needs to construct an arbitrary spline object.
    """

    def __init__(self, alpha: float = 1.0, n_knots: int = 5, degree: int = 3):
        self.alpha = alpha
        self.n_knots = n_knots
        self.degree = degree

    def _design(self, X: np.ndarray) -> np.ndarray:
        degree = int(self.degree)
        total = len(self.knots_) - degree - 1
        width = total - 1
        check_size("spline", len(X), width * X.shape[1])
        spline = BSpline(self.knots_, np.eye(total)[:, :-1], degree, extrapolate=False)
        output = np.empty((len(X), width * X.shape[1]))
        for j, (lo, hi) in enumerate(zip(self.minima_, self.maxima_)):
            block = output[:, j * width : (j + 1) * width]
            if lo == hi:
                block.fill(0.0)
            else:
                scaled = (np.clip(X[:, j], lo, hi) - lo) / (hi - lo)
                block[:] = spline(scaled)
        return output

    def _fit(self, X: Any, y: Any, sample_weight: Any, task: str):
        validate_params(task, "spline", self.get_params())
        X = matrix(X)
        y = vector(y, len(X))
        w = weights(sample_weight, len(X))
        valid = w > 0
        X, y, w = X[valid], y[valid], w[valid]
        w *= len(w) / w.sum()
        degree, knots = int(self.degree), int(self.n_knots)
        spline_width(X.shape[1], knots, degree)
        self.minima_ = np.min(X, axis=0)
        self.maxima_ = np.max(X, axis=0)
        if not np.isfinite(self.maxima_ - self.minima_).all():
            raise ValidationError(
                "spline feature range overflowed. Check feature units."
            )
        self.knots_ = np.r_[
            np.zeros(degree), np.linspace(0.0, 1.0, knots), np.ones(degree)
        ]
        if task == "regression":
            head = Ridge(alpha=self.alpha)
        else:
            if not np.array_equal(np.unique(y), [0, 1]):
                raise ValidationError(
                    "spline classification needs both binary labels 0 and 1."
                )
            # sklearn 1.10 names the penalty strength directly. Earlier
            # releases use the reciprocal C.
            if "alpha" in signature(LogisticRegression).parameters:
                head = LogisticRegression(alpha=self.alpha, max_iter=300)
            else:
                head = LogisticRegression(C=1.0 / self.alpha, max_iter=300)
        self.head_ = head.fit(self._design(X), y, sample_weight=w)
        self.n_features_in_ = X.shape[1]
        return self

    def _transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "n_features_in_")
        return self._design(matrix(X, self.n_features_in_))

    def predict(self, X: Any) -> np.ndarray:
        design = self._transform(X)
        return self.head_.predict(design)


class SplineRegressor(RegressorMixin, _AdditiveSpline):
    """An additive ridge fit on the spline basis."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None):
        return self._fit(X, y, sample_weight, "regression")


class SplineClassifier(ClassifierMixin, _AdditiveSpline):
    """An additive logistic fit on the spline basis."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None):
        self._fit(X, y, sample_weight, "classification")
        self.classes_ = self.head_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        design = self._transform(X)
        return self.head_.predict_proba(design)


_SCHEMA = EstimatorParamSchema(
    bounds={
        "alpha": ParamBound("float", 1e-6, 1e6),
        "degree": ParamBound("int", 1, 3),
        "n_knots": ParamBound("int", 2, 16),
    }
)

register_estimator(
    "regression", "spline", SplineRegressor, _SCHEMA, cost=EstimatorCost("low", "one")
)
register_estimator(
    "classification",
    "spline",
    SplineClassifier,
    _SCHEMA,
    cost=EstimatorCost("medium", "one"),
)
