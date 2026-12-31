"""A shallow CPU temporal convolution over the dataset's causal lag columns."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from standard_quant_tools.error import ValidationError

from ._numerics import matrix, standardize, vector, weights
from .bounds import EstimatorParamSchema, ParamBound
from .registry import EstimatorCost, register_estimator, validate_params
from .workspace import CONV_BATCH, check_size, lag_layout


class CausalConvRegressor(RegressorMixin, BaseEstimator):
    """Train shared temporal filters, a location-specific readout and a linear skip.

    Each row holds a complete per-entity history built before the split.
    Filters see windows ending at or before the decision instant. No row
    ordering or mutable prediction history enters the convolution. Separate
    current-only features feed a linear skip alongside the current channels.
    """

    def __init__(
        self,
        filters: int = 8,
        kernel_size: int = 2,
        epochs: int = 30,
        learning_rate: float = 0.01,
        alpha: float = 0.001,
        random_state: int = 42,
    ):
        self.filters = filters
        self.kernel_size = kernel_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.random_state = random_state

    def _windows(self, X):
        # (row, channel, lag) -> (row * endpoint, channel * kernel).
        history = X[:, self.channels_]
        windows = np.lib.stride_tricks.sliding_window_view(
            history, int(self.kernel_size), axis=2
        )
        return windows.transpose(0, 2, 1, 3).reshape(-1, self.kernel_.shape[0])

    def _forward(self, X):
        windows = self._windows(X)
        activations = np.tanh(windows @ self.kernel_ + self.bias_)
        scores = (
            activations.reshape(len(X), -1) @ self.readout_
            + X[:, self.current_] @ self.skip_
            + self.offset_[0]
        )
        return scores, windows, activations

    def _gradient(self, X, y, w):
        scores, windows, activations = self._forward(X)
        error = (scores - y) * (w / len(X))
        back = (error[:, None] * self.readout_).reshape(activations.shape)
        back *= 1 - activations**2
        return (
            windows.T @ back + self.alpha * self.kernel_,
            back.sum(axis=0),
            activations.reshape(len(X), -1).T @ error + self.alpha * self.readout_,
            X[:, self.current_].T @ error + self.alpha * self.skip_,
            np.array([error.sum()]),
        )

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        *,
        feature_names: Sequence[str] | None = None,
    ):
        params = self.get_params()
        params.pop("random_state")
        validate_params("regression", "causal_conv", params)
        if feature_names is None and hasattr(X, "columns"):
            feature_names = list(X.columns)
        X = matrix(X)
        if feature_names is None or len(feature_names) != X.shape[1]:
            raise ValidationError(
                "causal_conv needs feature_names for its per-entity lag layout."
            )
        check_size("causal_conv", *X.shape)
        kernel = int(self.kernel_size)
        self.channels_, static = lag_layout(list(feature_names), kernel)
        self.current_ = np.r_[self.channels_[:, -1], static]
        y = vector(y, len(X))
        w = weights(sample_weight, len(X))
        valid = w > 0
        w, X, y = w[valid], X[valid], y[valid]
        w *= len(w) / w.sum()
        X, self.center_, self.scale_ = standardize(X, w)
        self.target_mean_ = float(np.average(y, weights=w))
        y = y - self.target_mean_
        self.target_scale_ = float(np.sqrt(np.average(y**2, weights=w)))
        if not np.isfinite(self.target_scale_):
            raise ValidationError(
                "causal_conv target scale overflowed. Check label units."
            )
        if self.target_scale_ > 0:
            y /= self.target_scale_

        rng = np.random.default_rng(self.random_state)
        channels, history = self.channels_.shape
        filters = int(self.filters)
        inputs = channels * kernel
        outputs = (history - kernel + 1) * filters
        self.kernel_ = rng.normal(0, 1 / np.sqrt(inputs), (inputs, filters))
        self.bias_ = np.zeros(filters)
        self.readout_ = rng.normal(0, 0.1 / np.sqrt(outputs), outputs)
        self.skip_ = np.zeros(len(self.current_))
        self.offset_ = np.zeros(1)

        # Adam optimization. The optimizer state is local to a fit. Weight
        # normalization is global so a batch of low-weight dates stays small.
        parameters = (self.kernel_, self.bias_, self.readout_, self.skip_, self.offset_)
        first = [np.zeros_like(p) for p in parameters]
        second = [np.zeros_like(p) for p in parameters]
        step = 0
        for _ in range(int(self.epochs)):
            order = rng.permutation(len(X))
            for start in range(0, len(X), CONV_BATCH):
                rows = order[start : start + CONV_BATCH]
                gradients = self._gradient(X[rows], y[rows], w[rows])
                step += 1
                for p, m, v, g in zip(parameters, first, second, gradients):
                    m *= 0.9
                    m += 0.1 * g
                    v *= 0.999
                    v += 0.001 * g**2
                    p -= (
                        self.learning_rate
                        * (m / (1 - 0.9**step))
                        / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
                    )
        if not all(np.isfinite(p).all() for p in parameters):
            raise ValidationError("causal_conv diverged. Lower the learning rate.")
        self.feature_names_in_ = np.asarray(feature_names, dtype=str)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "n_features_in_")
        if hasattr(X, "columns") and list(X.columns) != list(self.feature_names_in_):
            raise ValidationError(
                "causal_conv feature order changed between fit and predict."
            )
        X = matrix(X, self.n_features_in_)
        output = np.empty(len(X))
        for start in range(0, len(X), CONV_BATCH):
            block = X[start : start + CONV_BATCH]
            standardized = (block - self.center_) / self.scale_
            output[start : start + len(block)] = self._forward(standardized)[0]
        return output * self.target_scale_ + self.target_mean_


register_estimator(
    "regression",
    "causal_conv",
    CausalConvRegressor,
    EstimatorParamSchema(
        bounds={
            "filters": ParamBound("int", 1, 32),
            "kernel_size": ParamBound(
                "int", 2, 16, note="Needs contiguous lags numbered from 1."
            ),
            "epochs": ParamBound("int", 1, 200),
            "learning_rate": ParamBound("float", 1e-5, 0.1),
            "alpha": ParamBound("float", 0.0, 1.0),
        }
    ),
    cost=EstimatorCost("medium", "one"),
)
