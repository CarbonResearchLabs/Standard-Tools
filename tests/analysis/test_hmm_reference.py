"""
Baum-Welch against a reference that allocates fresh arrays at every
iteration and sums with array reductions. The library allocates once and
writes in place; with every sum in the same order, the fit must be the same
bit for bit -- parameters, log likelihood and iteration count.
"""

import numpy as np
import pytest
from numba import njit

from standard_quant_tools.analysis import hmm


@njit(cache=False)
def _ref_emissions(x, means, variances):
    n, k = x.shape[0], means.shape[0]
    out = np.empty((n, k))
    for t in range(n):
        for s in range(k):
            z = x[t] - means[s]
            out[t, s] = np.exp(-0.5 * z * z / variances[s]) / np.sqrt(
                2.0 * np.pi * variances[s]
            )
    return out


@njit(cache=False)
def _ref_forward(emit, start, trans):
    n, k = emit.shape
    alpha = np.empty((n, k))
    loglik = 0.0
    prior = start.copy()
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
    return alpha, loglik


@njit(cache=False)
def _ref_backward(emit, trans):
    n, k = emit.shape
    beta = np.ones((n, k))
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
    return beta


@njit(cache=False)
def _ref_baum_welch(x, means, variances, trans, start, max_iter, tol, floor):
    n, k = x.shape[0], means.shape[0]
    last = -np.inf
    loglik = -np.inf
    iterations = 0
    for it in range(max_iter):
        iterations = it + 1
        emit = _ref_emissions(x, means, variances)
        alpha, loglik = _ref_forward(emit, start, trans)
        beta = _ref_backward(emit, trans)
        gamma = alpha * beta
        for t in range(n):
            total = gamma[t].sum()
            if total > 0.0:
                gamma[t] /= total
        xi = np.zeros((k, k))
        for t in range(n - 1):
            block = np.empty((k, k))
            total = 0.0
            for r in range(k):
                for s in range(k):
                    block[r, s] = (
                        alpha[t, r] * trans[r, s] * emit[t + 1, s] * beta[t + 1, s]
                    )
                    total += block[r, s]
            if total > 0.0:
                xi += block / total
        start = gamma[0].copy()
        for r in range(k):
            row = xi[r].sum()
            if row > 0.0:
                trans[r] = xi[r] / row
        for s in range(k):
            weight = gamma[:, s].sum()
            if weight <= 0.0:
                continue
            mean = (gamma[:, s] * x).sum() / weight
            var = (gamma[:, s] * (x - mean) ** 2).sum() / weight
            means[s] = mean
            variances[s] = max(var, floor)
        if np.abs(loglik - last) < tol * max(1.0, np.abs(loglik)):
            break
        last = loglik
    return means, variances, trans, start, loglik, iterations


def _series(kind, n, seed):
    rng = np.random.default_rng(seed)
    if kind == "two_regimes":
        calm = rng.random(n) < 0.8
        return np.where(calm, 0.01, 0.03) * rng.standard_normal(n)
    if kind == "drift":
        return 0.002 + 0.015 * rng.standard_normal(n)
    if kind == "outliers":  # densities underflow to zero at the spikes
        x = 0.01 * rng.standard_normal(n)
        x[rng.integers(0, n, 5)] = 40.0
        return x
    raise ValueError(kind)


def _start(x, k):
    scale = float(np.var(x))
    trans = np.full((k, k), 0.05 / (k - 1))
    np.fill_diagonal(trans, 0.95)
    return (
        np.linspace(-0.001, 0.001, k) if k > 2 else np.zeros(k),
        np.geomspace(0.5, 2.0, k) * scale,
        trans,
        np.full(k, 1.0 / k),
        1e-3 * scale,
    )


def _same_bits(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(
        np.all((a.view(np.int64) == b.view(np.int64)) | (np.isnan(a) & np.isnan(b)))
    )


@pytest.mark.parametrize("kind", ["two_regimes", "drift", "outliers"])
@pytest.mark.parametrize("n,k", [(120, 2), (504, 2), (1000, 2), (504, 3)])
@pytest.mark.parametrize("seed", [0, 1])
def test_baum_welch_matches_the_reference_bit_for_bit(kind, n, k, seed):
    x = _series(kind, n, seed)
    means, variances, trans, start, floor = _start(x, k)
    ours = hmm._baum_welch(
        x, means.copy(), variances.copy(), trans.copy(), start.copy(), 200, 1e-8, floor
    )
    reference = _ref_baum_welch(
        x, means.copy(), variances.copy(), trans.copy(), start.copy(), 200, 1e-8, floor
    )
    for got, expected in zip(ours[:5], reference[:5]):
        assert _same_bits(got, expected)
    assert ours[5] == reference[5]


def test_the_forward_filter_matches_the_reference():
    x = _series("two_regimes", 700, 3)
    fit = hmm.fit_gaussian_hmm(x[:504])
    emit = _ref_emissions(x, fit["means"], fit["variances"])
    alpha, loglik = _ref_forward(emit, fit["stationary"], fit["transition"])
    got, following = hmm.filter_states(x, fit)
    assert _same_bits(got, alpha)
    assert _same_bits(following, alpha[-1] @ fit["transition"])
    assert _same_bits(hmm._emissions(x, fit["means"], fit["variances"]), emit)
    assert hmm._forward(emit, fit["stationary"], fit["transition"])[1] == loglik
