"""
A Gaussian hidden Markov model: Baum-Welch to fit it, the forward filter to
read it.

FILTERED, NOT SMOOTHED. Two probabilities of the regime at t can be read
off a fitted HMM:

    filtered   P(S_t | x_1 .. x_t)   -- what was knowable at t
    smoothed   P(S_t | x_1 .. x_T)   -- revised by everything after t

Only the first can stand on a historical row a model trains or trades on.
`fit_gaussian_hmm` uses smoothed posteriors INTERNALLY, to estimate the
parameters from a window, which is legitimate when the window ends at the
date the parameters are used from; `filter_states` is the only reader of a
state probability this module offers.

STATES ARE ORDERED BY VARIANCE, so state 0 is always the calmest and the
last the most volatile. Baum-Welch returns its states in whatever order the
start put them; without the sort, two fits on neighbouring windows could
swap the labels, and a feature reading "state 1" would flip from stress to
calm between one refit and the next.

The start is fixed -- zero means, the window's variance scaled down and up,
persistent transitions -- so a fit is a function of its window alone.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from standard_quant_tools._jit import njit
from standard_quant_tools.error import ValidationError

#: Observations a fit needs: below this the transition matrix is estimated
#: from a handful of switches.
MIN_OBS = 100
#: A state's variance is held above this share of the window's, so a state
#: cannot collapse onto one observation and take the likelihood to infinity.
_VARIANCE_FLOOR = 1e-3
#: The start: the calm state at half the window's variance and the stressed
#: one at twice it, each persisting 95% of steps.
_START_SCALES = (0.5, 2.0)
_START_STAY = 0.95


@njit(cache=True)
def _emissions_into(x, means, variances, out):
    """Each observation's Gaussian density under each state, into `out`."""
    n, k = x.shape[0], means.shape[0]
    for t in range(n):
        for s in range(k):
            z = x[t] - means[s]
            out[t, s] = np.exp(-0.5 * z * z / variances[s]) / np.sqrt(
                2.0 * np.pi * variances[s]
            )


@njit(cache=True)
def _emissions(x, means, variances):
    out = np.empty((x.shape[0], means.shape[0]))
    _emissions_into(x, means, variances, out)
    return out


@njit(cache=True)
def _forward_into(emit, start, trans, alpha, prior):
    """Scaled forward pass into `alpha`: alpha[t] = P(S_t | x_1..x_t).
    Returns the log likelihood, the sum of the log scales. `prior` is
    scratch of length k."""
    n, k = emit.shape
    loglik = 0.0
    for s in range(k):
        prior[s] = start[s]
    for t in range(n):
        total = 0.0
        for s in range(k):
            alpha[t, s] = prior[s] * emit[t, s]
            total += alpha[t, s]
        if total <= 0.0:
            total = 1e-300
        for s in range(k):
            alpha[t, s] /= total
        loglik += np.log(total)
        for s in range(k):
            acc = 0.0
            for r in range(k):
                acc += alpha[t, r] * trans[r, s]
            prior[s] = acc
    return loglik


@njit(cache=True)
def _forward(emit, start, trans):
    """Scaled forward pass: alpha[t] = P(S_t | x_1..x_t), and the log
    likelihood as the sum of the log scales."""
    alpha = np.empty(emit.shape)
    loglik = _forward_into(emit, start, trans, alpha, np.empty(emit.shape[1]))
    return alpha, loglik


@njit(cache=True)
def _backward_into(emit, trans, beta):
    """Scaled backward pass into `beta`, normalized per step like the
    forward one."""
    n, k = emit.shape
    for s in range(k):
        beta[n - 1, s] = 1.0
    for t in range(n - 2, -1, -1):
        total = 0.0
        for r in range(k):
            acc = 0.0
            for s in range(k):
                acc += trans[r, s] * emit[t + 1, s] * beta[t + 1, s]
            beta[t, r] = acc
            total += acc
        if total <= 0.0:
            total = 1e-300
        for r in range(k):
            beta[t, r] /= total


@njit(cache=True)
def _baum_welch(x, means, variances, trans, start, max_iter, tol, floor):
    """
    EM from the given start until the log likelihood stops moving. `means`,
    `variances`, `trans` and `start` are updated in place and returned.

    Every array is allocated once, before the first iteration; the
    iterations only write into them, and every sum runs in index order.
    """
    n, k = x.shape[0], means.shape[0]
    emit = np.empty((n, k))
    alpha = np.empty((n, k))
    beta = np.empty((n, k))
    gamma = np.empty((n, k))
    prior = np.empty(k)
    xi = np.empty((k, k))
    block = np.empty((k, k))
    last = -np.inf
    loglik = -np.inf
    iterations = 0
    for it in range(max_iter):
        iterations = it + 1
        _emissions_into(x, means, variances, emit)
        loglik = _forward_into(emit, start, trans, alpha, prior)
        _backward_into(emit, trans, beta)
        # Smoothed state probabilities.
        for t in range(n):
            total = 0.0
            for s in range(k):
                gamma[t, s] = alpha[t, s] * beta[t, s]
                total += gamma[t, s]
            if total > 0.0:
                for s in range(k):
                    gamma[t, s] /= total
        # Expected transitions, each step's block normalized on its own.
        for r in range(k):
            for s in range(k):
                xi[r, s] = 0.0
        for t in range(n - 1):
            total = 0.0
            for r in range(k):
                for s in range(k):
                    block[r, s] = (
                        alpha[t, r] * trans[r, s] * emit[t + 1, s] * beta[t + 1, s]
                    )
                    total += block[r, s]
            if total > 0.0:
                for r in range(k):
                    for s in range(k):
                        xi[r, s] += block[r, s] / total
        for s in range(k):
            start[s] = gamma[0, s]
        for r in range(k):
            row = 0.0
            for s in range(k):
                row += xi[r, s]
            if row > 0.0:
                for s in range(k):
                    trans[r, s] = xi[r, s] / row
        for s in range(k):
            weight = 0.0
            for t in range(n):
                weight += gamma[t, s]
            if weight <= 0.0:
                continue
            moment = 0.0
            for t in range(n):
                moment += gamma[t, s] * x[t]
            mean = moment / weight
            spread = 0.0
            for t in range(n):
                spread += gamma[t, s] * (x[t] - mean) ** 2
            means[s] = mean
            variances[s] = max(spread / weight, floor)
        if np.abs(loglik - last) < tol * max(1.0, np.abs(loglik)):
            break
        last = loglik
    return means, variances, trans, start, loglik, iterations


def fit_gaussian_hmm(
    x: np.ndarray, *, max_iter: int = 200, tol: float = 1e-8
) -> Dict[str, Any]:
    """
    Fit a two-state Gaussian HMM -- calm and stressed -- to `x` by
    Baum-Welch from a fixed start.

    Returns means, variances, the transition matrix and the stationary
    distribution, each ordered by variance (state 0 calmest), with the log
    likelihood and the iterations run.
    """
    x = np.asarray(x, dtype="float64")
    if x.ndim != 1 or len(x) < MIN_OBS:
        raise ValidationError(
            f"fit_gaussian_hmm needs a 1-D series of at least {MIN_OBS} "
            f"observations; got shape {x.shape}."
        )
    if not np.all(np.isfinite(x)):
        raise ValidationError("fit_gaussian_hmm: the series has NaN or inf.")
    scale = float(np.var(x))
    if not scale > 0.0:
        raise ValidationError("fit_gaussian_hmm: the series has no variance.")
    stay = _START_STAY
    trans = np.array([[stay, 1.0 - stay], [1.0 - stay, stay]])
    means = np.zeros(2)
    variances = np.array([s * scale for s in _START_SCALES])
    start = np.full(2, 0.5)
    means, variances, trans, start, loglik, iterations = _baum_welch(
        x, means, variances, trans, start, max_iter, tol, _VARIANCE_FLOOR * scale
    )
    order = np.argsort(variances)
    trans = trans[np.ix_(order, order)]
    return {
        "means": means[order],
        "variances": variances[order],
        "transition": trans,
        "stationary": stationary_distribution(trans),
        "log_likelihood": float(loglik),
        "iterations": int(iterations),
    }


def stationary_distribution(trans: np.ndarray) -> np.ndarray:
    """The distribution a chain with transition matrix `trans` settles to."""
    values, vectors = np.linalg.eig(trans.T)
    vector = np.real(vectors[:, np.argmin(np.abs(values - 1.0))])
    vector = np.abs(vector)
    return vector / vector.sum()


def filter_states(
    x: np.ndarray, fit: Dict[str, Any], prior: "np.ndarray | None" = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    The filtered state probabilities P(S_t | x_1..x_t) of `x` under a fitted
    model, from `prior` (the stationary distribution when None), and the
    prior for the observation after the last -- so a filter can be carried
    forward one batch at a time without revisiting the past.
    """
    x = np.asarray(x, dtype="float64")
    start = fit["stationary"] if prior is None else np.asarray(prior, dtype="float64")
    emit = _emissions(x, fit["means"], fit["variances"])
    alpha, _ = _forward(emit, start, fit["transition"])
    following = alpha[-1] @ fit["transition"] if len(alpha) else start
    return alpha, following


__all__ = [
    "MIN_OBS",
    "filter_states",
    "fit_gaussian_hmm",
    "stationary_distribution",
]
