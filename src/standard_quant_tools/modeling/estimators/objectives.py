"""A query-normalized linear ranker and a positive log-link variance forecast."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from standard_quant_tools.error import ValidationError

from ._numerics import matrix, optimize, standardize, vector, weights
from .bounds import EstimatorParamSchema, ParamBound
from .registry import EstimatorCost, register_estimator, validate_params


class ListNetLinear(BaseEstimator):
    """Top-one ListNet with a shared linear score and one loss per date.

    Each row's weight is its prior mass in BOTH softmaxes. A date's loss
    is scaled by the mean of its row weights, so a time-decay multiplier
    changes date influence without changing the within-date objective.
    Zero-mass rows and dates without grade contrasts contribute nothing.
    """

    def __init__(
        self, alpha: float = 0.01, temperature: float = 1.0, max_iter: int = 100
    ):
        self.alpha = alpha
        self.temperature = temperature
        self.max_iter = max_iter

    @property
    def coef_(self) -> np.ndarray:
        """Linear score coefficients in the original feature units."""
        return self._coef

    def fit(self, X: Any, y: Any, *, group: Any, sample_weight: Any = None):
        validate_params("ranking", "listnet_linear", self.get_params())
        X = matrix(X)
        grades = vector(y, len(X))
        if (
            (grades < 0).any()
            or (grades > 30).any()
            or (grades != np.floor(grades)).any()
        ):
            raise ValidationError(
                "ListNet needs integer relevance grades from 0 to 30."
            )
        sizes = np.asarray(group)
        if (
            sizes.ndim != 1
            or sizes.dtype.kind not in "iu"
            or not sizes.size
            or np.any(sizes < 1)
            or np.any(sizes > len(X))
            or int(sizes.sum()) != len(X)
        ):
            raise ValidationError(
                "group must give positive integer query sizes summing to the row count."
            )
        sizes = sizes.astype(np.intp)
        w = weights(sample_weight, len(X))
        query = np.repeat(np.arange(len(sizes)), sizes)
        positive = w > 0
        query, w, X, grades = (
            query[positive],
            w[positive],
            X[positive],
            grades[positive],
        )
        starts = np.flatnonzero(np.r_[True, query[1:] != query[:-1]])
        useful = np.maximum.reduceat(grades, starts) > np.minimum.reduceat(
            grades, starts
        )
        if not useful.any():
            raise ValidationError(
                "ListNet needs a query with two distinct positive-weight grades."
            )
        lengths = np.diff(np.r_[starts, len(X)])
        keep = np.repeat(useful, lengths)
        w, X, grades = w[keep], X[keep], grades[keep]
        lengths = lengths[useful]
        starts = np.r_[0, np.cumsum(lengths[:-1])]
        query = np.repeat(np.arange(len(lengths)), lengths)
        mass = np.add.reduceat(w, starts)
        date_weight = mass / lengths
        date_weight /= date_weight.sum()
        row_mass = (w / mass[query]) * date_weight[query]
        # Standardize under the same date measure as the objective so
        # merely duplicating an entire query does not alter the penalty.
        design, center, scale = standardize(X, row_mass)
        prior = np.log(w)

        def log_softmax(logits):
            shifted = logits - np.maximum.reduceat(logits, starts)[query]
            return shifted - np.log(np.add.reduceat(np.exp(shifted), starts))[query]

        target = np.exp(log_softmax(prior + grades / self.temperature))
        row_weight = date_weight[query]

        def loss(beta):
            log_p = log_softmax(prior + design @ beta)
            value = -(target * row_weight) @ log_p + 0.5 * self.alpha * (beta @ beta)
            gradient = (
                design.T @ ((np.exp(log_p) - target) * row_weight) + self.alpha * beta
            )
            return float(value), gradient

        beta = optimize(loss, np.zeros(X.shape[1]), self.max_iter, "ListNet")
        self._coef = beta / scale
        self.intercept_ = float(-center @ self._coef)
        self.n_features_in_ = X.shape[1]
        self.n_queries_ = len(lengths)
        self.skipped_queries_ = int(len(sizes) - len(lengths))
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "n_features_in_")
        return matrix(X, self.n_features_in_) @ self.coef_ + self.intercept_


class VarianceLogLink(RegressorMixin, BaseEstimator):
    """Fit conditional variance by minimizing regularized QLIKE in log space.

    The intercept is unpenalized. Training uses a convex continuation of
    QLIKE outside the forecast bounds, keeping the gradient informative
    even for an extreme trial step. Prediction always respects the bounds.
    """

    predicts_variance = True

    def __init__(
        self,
        alpha: float = 0.01,
        floor: float = 1e-14,
        ceiling: float = 100.0,
        max_iter: int = 200,
    ):
        self.alpha = alpha
        self.floor = floor
        self.ceiling = ceiling
        self.max_iter = max_iter

    @property
    def coef_(self) -> np.ndarray:
        """Coefficient of each feature in the linear log-variance predictor."""
        return self._coef

    def fit(self, X: Any, y: Any, sample_weight: Any = None):
        validate_params("regression", "variance_log_link", self.get_params())
        X = matrix(X)
        y = vector(y, len(X))
        if (y < 0).any():
            raise ValidationError(
                "variance_log_link needs nonnegative realized variance."
            )
        w = weights(sample_weight, len(X))
        valid = w > 0
        w, X, y = w[valid], X[valid], y[valid]
        w /= w.sum()
        design, center, scale = standardize(X, w)
        lo, hi = np.log([self.floor, self.ceiling])

        def loss(parameters):
            beta = parameters[:-1]
            eta = design @ beta + parameters[-1]
            bounded = np.clip(eta, lo, hi)
            diff = eta - bounded
            ratio = y * np.exp(-bounded)
            # Match value and slope at each endpoint, then add a quadratic
            # outside the admissible range to discourage saturated fits.
            value = w @ (bounded + ratio + diff * (1.0 - ratio + 0.5 * diff))
            derivative = w * (1.0 - ratio + diff)
            gradient = np.r_[
                design.T @ derivative + self.alpha * beta, derivative.sum()
            ]
            return float(value + 0.5 * self.alpha * (beta @ beta)), gradient

        initial = np.zeros(X.shape[1] + 1)
        initial[-1] = np.log(np.clip(w @ y, self.floor, self.ceiling))
        if y.max() <= self.floor or y.min() >= self.ceiling:
            fitted = initial
        else:
            fitted = optimize(loss, initial, self.max_iter, "variance_log_link")
        self._coef = fitted[:-1] / scale
        self.intercept_ = float(fitted[-1] - center @ self._coef)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "n_features_in_")
        eta = matrix(X, self.n_features_in_) @ self.coef_ + self.intercept_
        lo, hi = np.log([self.floor, self.ceiling])
        return np.clip(np.exp(np.clip(eta, lo, hi)), self.floor, self.ceiling)


def _ordered_bounds(params: dict[str, Any]) -> None:
    if params.get("floor", 1e-14) >= params.get("ceiling", 100.0):
        raise ValidationError("variance_log_link needs floor < ceiling.")


_PENALTY = ParamBound("float", 1e-8, 1e4)
_ITERATIONS = ParamBound("int", 1, 1000)

register_estimator(
    "ranking",
    "listnet_linear",
    ListNetLinear,
    EstimatorParamSchema(
        bounds={
            "alpha": _PENALTY,
            "temperature": ParamBound("float", 0.05, 20.0),
            "max_iter": _ITERATIONS,
        }
    ),
    cost=EstimatorCost("low", "one"),
)
register_estimator(
    "regression",
    "variance_log_link",
    VarianceLogLink,
    EstimatorParamSchema(
        bounds={
            "alpha": _PENALTY,
            "floor": ParamBound("float", 1e-20, 1.0),
            "ceiling": ParamBound("float", 1e-12, 1e8),
            "max_iter": _ITERATIONS,
        },
        compatibility=(_ordered_bounds,),
    ),
    cost=EstimatorCost("low", "one"),
)
