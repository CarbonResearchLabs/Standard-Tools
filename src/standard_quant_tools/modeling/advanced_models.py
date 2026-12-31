"""Small, serializable regressors for multiple labels and changing regimes.

The state consists of the fitted arrays and scalars. Neither estimator needs
history from the test set, or a mutable cache of the last prediction batch.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from standard_quant_tools.error import ValidationError

from .estimators.bounds import EstimatorParamSchema, ParamBound
from .estimators.registry import EstimatorCost, register_estimator, validate_params


def _checked_fit(X, y, sample_weight):
    x = np.asarray(X, dtype=np.float64)
    labels = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValidationError("Expected a nonempty feature matrix.")
    if labels.ndim not in (1, 2) or len(labels) != len(x) or not labels.size:
        raise ValidationError("Labels must have one row per sample.")
    if not np.isfinite(x).all() or not np.isfinite(labels).all():
        raise ValidationError(
            "Features and targets must be finite. Impute missing inputs before fitting."
        )
    weights = (
        np.ones(len(x))
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )
    if (
        weights.shape != (len(x),)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not weights.max() > 0
    ):
        raise ValidationError(
            "sample_weight must be finite, nonnegative and have positive mass."
        )
    if not np.isfinite(weights.sum()):
        raise ValidationError("sample_weight total exceeds float64 range.")
    return x, labels.reshape(len(x), -1), weights


def _checked_predict(estimator, X):
    check_is_fitted(estimator, "n_features_in_")
    x = np.asarray(X, dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape[1] != estimator.n_features_in_
        or not np.isfinite(x).all()
    ):
        raise ValidationError(
            f"Expected {estimator.n_features_in_} finite features per sample."
        )
    return x


def _centered_ridge(x, y, weights, alpha, rank=None, balance=False):
    """Penalized least squares with an unpenalized output intercept.

    For A = X'WX + alpha I and C = X'WY, projection on the leading
    eigenspace of C' A^{-1} C gives the constrained optimum. Projecting
    coefficients in Euclidean coordinates would solve a different problem.
    """
    mx = np.average(x, axis=0, weights=weights)
    my = np.average(y, axis=0, weights=weights)
    x = x - mx
    y = y - my
    scale = np.ones(y.shape[1])
    if balance:
        scale = np.sqrt(np.average(y * y, axis=0, weights=weights))
        scale[scale == 0.0] = 1.0
        y = y / scale
    gram = x.T @ (weights[:, None] * x)
    gram.flat[:: gram.shape[0] + 1] += alpha
    cross = x.T @ (weights[:, None] * y)
    coef = np.linalg.solve(gram, cross)
    if rank is not None and rank < min(coef.shape):
        energy = cross.T @ coef
        _, basis = np.linalg.eigh((energy + energy.T) * 0.5)
        top = basis[:, -rank:]
        coef = coef @ top @ top.T
    coef *= scale
    return coef, my - mx @ coef


class ReducedRankRegressor(RegressorMixin, BaseEstimator):
    """Joint ridge regression with a bounded number of shared directions.

    predict returns the primary label. predict_all follows the primary
    with the auxiliary labels in ModelSpec order.
    """

    def __init__(self, alpha=1.0, rank=1, balance_targets=True):
        self.alpha = alpha
        self.rank = rank
        self.balance_targets = balance_targets

    def fit(self, X, y, sample_weight=None):
        validate_params("regression", "reduced_rank", self.get_params())
        x, y, w = _checked_fit(X, y, sample_weight)
        self.components_, self.offsets_ = _centered_ridge(
            x, y, w, self.alpha, self.rank, self.balance_targets
        )
        self.coef_ = self.components_[:, 0].copy()
        self.intercept_ = float(self.offsets_[0])
        self.n_features_in_ = x.shape[1]
        self.n_outputs_ = y.shape[1]
        return self

    def predict_all(self, X):
        return _checked_predict(self, X) @ self.components_ + self.offsets_

    def predict(self, X):
        return self.predict_all(X)[:, 0]


class RegimeMixtureRegressor(RegressorMixin, BaseEstimator):
    """Two weighted ridge experts with a smooth, feature-driven gate.

    The gate center and scale are training statistics. No target is used
    to assign observations to regimes. A constant gate fits one shared
    model. A small amount of shared mass protects an almost empty regime.
    """

    def __init__(self, alpha=1.0, gate_feature=None, temperature=1.0, shared_mass=0.05):
        self.alpha = alpha
        self.gate_feature = gate_feature
        self.temperature = temperature
        self.shared_mass = shared_mass

    def fit(self, X, y, sample_weight=None, feature_names=None):
        validate_params("regression", "regime_mixture", self.get_params())
        if feature_names is None and hasattr(X, "columns"):
            feature_names = list(X.columns)
        x, y, w = _checked_fit(X, y, sample_weight)
        if y.shape[1] != 1:
            raise ValidationError("regime_mixture needs a single response.")
        self.gate_index_ = 0
        if self.gate_feature is not None:
            names = [] if feature_names is None else list(feature_names)
            if len(names) != x.shape[1] or names.count(self.gate_feature) != 1:
                raise ValidationError(
                    f"gate_feature {self.gate_feature!r} must name one column after preprocessing."
                )
            self.gate_index_ = names.index(self.gate_feature)
        gate = x[:, self.gate_index_]
        self.center_ = float(np.average(gate, weights=w))
        self.scale_ = float(np.sqrt(np.average((gate - self.center_) ** 2, weights=w)))
        self.n_features_in_ = x.shape[1]
        p = self.regime_probability(x)
        self.regime_mass_ = float(np.average(p, weights=w))
        experts = []
        for membership in (1 - p, p):
            local = w * ((1 - self.shared_mass) * membership + self.shared_mass * 0.5)
            local = local * (w.sum() / local.sum())
            beta, intercept = _centered_ridge(x, y, local, self.alpha)
            experts.append(np.r_[beta[:, 0], intercept[0]])
        self.experts_ = np.stack(experts)
        return self

    def regime_probability(self, X):
        x = _checked_predict(self, X)
        if self.scale_ == 0.0:
            return np.full(len(x), 0.5)
        return expit(
            ((x[:, self.gate_index_] - self.center_) / self.scale_) / self.temperature
        )

    def predict(self, X):
        x = _checked_predict(self, X)
        p = self.regime_probability(x)
        scores = x @ self.experts_[:, :-1].T + self.experts_[:, -1]
        return (1 - p) * scores[:, 0] + p * scores[:, 1]


_PENALTY = ParamBound("float", 1e-8, 1.0e8)
register_estimator(
    "regression",
    "reduced_rank",
    ReducedRankRegressor,
    EstimatorParamSchema(
        bounds={
            "alpha": _PENALTY,
            "rank": ParamBound("int", 1, 5),
            "balance_targets": ParamBound("bool"),
        }
    ),
    cost=EstimatorCost("low", "one"),
)
register_estimator(
    "regression",
    "regime_mixture",
    RegimeMixtureRegressor,
    EstimatorParamSchema(
        bounds={
            "alpha": _PENALTY,
            "gate_feature": ParamBound("str", allow_none=True),
            "temperature": ParamBound("float", 0.01, 100.0),
            "shared_mass": ParamBound("float", 0.0001, 1.0),
        }
    ),
    cost=EstimatorCost("low", "one"),
)
