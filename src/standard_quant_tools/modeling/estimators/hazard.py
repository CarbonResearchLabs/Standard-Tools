"""Bounded discrete-time logistic hazards with time-varying feature effects."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from standard_quant_tools.error import ValidationError

from ._numerics import matrix, optimize, standardize, weights
from .bounds import EstimatorParamSchema, ParamBound
from .registry import EstimatorCost, register_estimator, validate_params
from .survival import _split_labels
from .workspace import check_size


def _observations(duration, event, edges):
    """Last observed bin and mask for completed or event-containing bins.

    The right endpoint belongs to the bin. A censored row contributes a
    non-event only for bins completed by the censoring time. An event
    contributes one positive in its bin and no observations after it.
    """
    observed = event.astype(bool)
    last = np.where(
        observed,
        np.searchsorted(edges, duration, side="left"),
        np.searchsorted(edges, duration, side="right") - 1,
    )
    risk_set = np.arange(len(edges))[None, :] <= last[:, None]
    return last, risk_set


class DiscreteHazard(BaseEstimator):
    """Right-censored event likelihood on a training-only event-time grid.

    One intercept per bin, plus shared slopes and optional interactions
    with normalized log time. Compute the full loss in row-by-bin space,
    avoiding an expanded person-period feature matrix. With no explicit
    risk horizon, rank by mean event probability across bin endpoints.
    """

    def __init__(
        self,
        n_bins: int = 12,
        alpha: float = 0.01,
        time_varying: bool = True,
        risk_horizon: float | None = None,
        max_iter: int = 250,
    ):
        self.n_bins = n_bins
        self.alpha = alpha
        self.time_varying = time_varying
        self.risk_horizon = risk_horizon
        self.max_iter = max_iter

    def fit(self, X: Any, y: Any, sample_weight: Any = None):
        validate_params("survival", "discrete_hazard", self.get_params())
        X = matrix(X)
        duration, event = _split_labels(y)
        if len(duration) != len(X):
            raise ValidationError("discrete_hazard needs one survival label per row.")
        w = weights(sample_weight, len(X))
        positive = w > 0
        X, duration, event, w = (
            X[positive],
            duration[positive],
            event[positive],
            w[positive],
        )
        event_times = np.sort(duration[event == 1])
        if not len(event_times):
            raise ValidationError(
                "discrete_hazard needs a positive-weight observed event."
            )
        n = len(event_times)
        bins = min(int(self.n_bins), n)
        # Upper empirical quantiles give actual event times, preserving
        # ties and always including the latest observed event.
        indices = (np.arange(1, bins + 1) * n - 1) // bins
        edges = np.unique(event_times[indices])
        bins = len(edges)
        check_size("discrete_hazard", len(X), bins)
        last, observed = _observations(duration, event, edges)
        valid = last >= 0
        X, w, last, event = X[valid], w[valid], last[valid], event[valid]
        observed = observed[valid]
        w /= w.sum()
        design, center, scale = standardize(X, w)
        p = design.shape[1]
        at_event = np.flatnonzero(event)
        event_bins = last[at_event]
        basis = np.log1p(edges)
        basis = basis / basis[-1] - 0.5 if bins > 1 else np.zeros(1)
        vary = self.time_varying and bins > 1
        # The small intercept penalty keeps the terminal fit finite even
        # if every remaining at-risk subject experiences the event.
        penalty = np.full(bins + p * (2 if vary else 1), float(self.alpha))
        penalty[:bins] = 1e-5

        def loss(parameters):
            logits = parameters[:bins] + (design @ parameters[bins : bins + p])[:, None]
            if vary:
                logits += np.outer(design @ parameters[bins + p :], basis)
            terms = np.logaddexp(0.0, logits)
            terms[at_event, event_bins] -= logits[at_event, event_bins]
            value = w @ np.sum(terms * observed, axis=1)
            derivative = expit(logits)
            derivative[at_event, event_bins] -= 1.0
            derivative *= observed
            derivative *= w[:, None]
            gradient = np.empty_like(parameters)
            gradient[:bins] = derivative.sum(axis=0)
            gradient[bins : bins + p] = design.T @ derivative.sum(axis=1)
            if vary:
                gradient[bins + p :] = design.T @ (derivative @ basis)
            ridge = penalty * parameters
            return float(value + 0.5 * ridge @ parameters), gradient + ridge

        initial = np.zeros_like(penalty)
        initial[:bins] = -np.log(bins)
        fitted = optimize(loss, initial, self.max_iter, "discrete_hazard")
        self.time_grid_ = edges
        self.intercepts_ = fitted[:bins]
        self.slopes_ = fitted[bins : bins + p, None] + np.zeros((p, bins))
        if vary:
            self.slopes_ += np.outer(fitted[bins + p :], basis)
        self.center_ = center
        self.scale_ = scale
        self.n_features_in_ = p
        self.n_at_risk_ = observed.sum(axis=0)
        self.n_events_ = np.bincount(event_bins, minlength=bins)
        return self

    def _survival(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "time_grid_")
        X = matrix(X, self.n_features_in_)
        check_size("discrete_hazard", len(X), len(self.time_grid_))
        logits = ((X - self.center_) / self.scale_) @ self.slopes_ + self.intercepts_
        # log(1 - expit(logit)) = -softplus(logit).
        return np.exp(-np.cumsum(np.logaddexp(0.0, logits), axis=1))

    def predict_survival_function(self, X: Any, times: Any) -> np.ndarray:
        grid = np.asarray(times, dtype=float)
        if grid.ndim != 1 or not np.isfinite(grid).all() or (grid < 0).any():
            raise ValidationError("discrete_hazard requires finite nonnegative times.")
        values = self._survival(X)
        check_size("discrete_hazard", len(values), len(grid))
        indices = np.searchsorted(self.time_grid_, grid, side="right")
        return np.column_stack((np.ones(len(values)), values))[:, indices]

    def predict(self, X: Any) -> np.ndarray:
        if self.risk_horizon is not None:
            return 1.0 - self.predict_survival_function(X, [self.risk_horizon])[:, 0]
        return 1.0 - np.mean(self._survival(X), axis=1)


register_estimator(
    "survival",
    "discrete_hazard",
    DiscreteHazard,
    EstimatorParamSchema(
        bounds={
            "n_bins": ParamBound("int", 2, 64),
            "alpha": ParamBound("float", 1e-6, 1e4),
            "time_varying": ParamBound("bool"),
            "risk_horizon": ParamBound(
                "float",
                1e-12,
                1e15,
                allow_none=True,
                note="Event probability by this duration, otherwise averaged across fitted bin endpoints.",
            ),
            "max_iter": ParamBound("int", 1, 1000),
        }
    ),
    cost=EstimatorCost("medium", "one"),
)
