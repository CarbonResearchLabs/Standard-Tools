"""
The native GARCH(1,1) fit (`_sqt_core.garch11_fit`) against
scipy.optimize's L-BFGS-B driven with the analytic gradient, the way
`_fit_rescaled` drove it before the fit moved into the extension. The
reference is kept here, not in the library.

The native fit runs SciPy's algorithm from the same starts and then Newton
from where it stopped, so on every sample it must end at least as likely as
SciPy's fit, and where SciPy's fit is at a maximum the two must agree.
"""

from typing import Any

import numpy as np
import pytest

_cpp: Any = None
try:
    from standard_quant_tools import _sqt_core as _cpp  # type: ignore[attr-defined]

    HAS_CPP = True
except ImportError:
    HAS_CPP = False

from standard_quant_tools.analysis import garch as garch_module

pytestmark = [
    pytest.mark.skipif(not HAS_CPP, reason="_sqt_core not built"),
    pytest.mark.skipif(not garch_module.HAS_SCIPY, reason="scipy not installed"),
]

STARTS = np.array([[1.0 - a - b, a, b] for a, b in garch_module._STARTS])


def _native(z2, **options):
    opts = {**garch_module._OPTIONS, **options}
    return _cpp.garch11_fit(
        z2,
        STARTS,
        garch_module._LOWER,
        garch_module._UPPER,
        opts["ftol"],
        opts["gtol"],
        opts["maxiter"],
    )


def _scipy_reference(z2):
    """Three-start L-BFGS-B with the analytic gradient, best objective wins."""
    from scipy.optimize import minimize

    def fun(p):
        nll, grad = _cpp.garch11_neg_loglik_grad(z2, *p, True)
        return float(nll), np.asarray(grad)

    best = None
    for x0 in STARTS:
        opt = minimize(
            fun,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=garch_module._BOUNDS,
            options=garch_module._OPTIONS,
        )
        if best is None or opt.fun < best.fun:
            best = opt
    return best


def _nll(params, z2):
    return _cpp.garch11_neg_loglik(z2, *params, True)


def _simulate(n, omega, alpha, beta, seed, *, t_dof=None):
    rng = np.random.default_rng(seed)
    variance = omega / max(1.0 - alpha - beta, 1e-3)
    out = np.empty(n)
    for i in range(n):
        shock = (
            rng.standard_normal()
            if t_dof is None
            else rng.standard_t(t_dof) / np.sqrt(t_dof / (t_dof - 2))
        )
        out[i] = np.sqrt(variance) * shock
        variance = omega + alpha * out[i] ** 2 + beta * variance
    return out


def _z2(returns):
    resid_sq = (returns - returns.mean()) ** 2
    return resid_sq / resid_sq.mean()


def _samples():
    out = []
    for seed in range(4):
        for n in (100, 252, 504, 2000):
            out.append((f"garch-{n}-{seed}", _simulate(n, 2e-6, 0.08, 0.90, seed)))
            out.append((f"strong-{n}-{seed}", _simulate(n, 5e-6, 0.25, 0.65, seed)))
            out.append((f"igarch-{n}-{seed}", _simulate(n, 1e-7, 0.05, 0.949, seed)))
            out.append(
                (f"t4-{n}-{seed}", _simulate(n, 2e-6, 0.10, 0.88, seed, t_dof=4))
            )
            out.append(
                (f"noise-{n}-{seed}", np.random.default_rng(seed).normal(0, 0.01, n))
            )
            spiked = _simulate(n, 2e-6, 0.08, 0.90, seed + 50)
            spiked[n // 2] = 0.3
            out.append((f"outlier-{n}-{seed}", spiked))
    for n in (5, 12, 30):
        out.append((f"tiny-{n}", _simulate(n, 2e-6, 0.08, 0.90, 1)))
    return out


SAMPLES = _samples()


class TestAgainstScipy:
    @pytest.mark.parametrize("name,returns", SAMPLES, ids=[s[0] for s in SAMPLES])
    def test_never_less_likely_than_scipy(self, name, returns):
        z2 = _z2(returns)
        native = _native(z2)
        reference = _scipy_reference(z2)
        f_native, f_scipy = _nll(native["x"], z2), _nll(reference.x, z2)
        assert f_native <= f_scipy + 1e-9 * max(abs(f_scipy), 1.0)
        assert native["fun"] == pytest.approx(f_native, rel=1e-12)

    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("n", [504, 2000])
    def test_agrees_with_scipy_on_garch_samples(self, n, seed):
        """Where the sample has an ARCH effect SciPy's fit reaches the
        maximum, and the two agree to well below the precision the data
        give the parameters."""
        z2 = _z2(_simulate(n, 5e-6, 0.25, 0.65, seed))
        native = _native(z2)
        reference = _scipy_reference(z2)
        np.testing.assert_allclose(native["x"], reference.x, atol=1e-6)
        assert native["success"] is True
        assert native["status"] == 0

    def test_a_flat_ridge_converges_past_where_scipy_stops(self):
        """On white noise the likelihood is nearly flat along beta, and
        L-BFGS-B's relative-reduction test stops partway along the ridge
        with a gradient the convergence check accepts: on this sample SciPy
        stops at beta 0.888, 0.91 nats below the maximum Newton reaches at
        beta 0.994."""
        z2 = _z2(np.random.default_rng(5).normal(0, 0.01, 2520))
        native = _native(z2)
        reference = _scipy_reference(z2)
        assert _nll(native["x"], z2) < _nll(reference.x, z2) - 0.5
        assert native["status"] == 0
        projected = garch_module._projected_gradient_norm(native["x"], native["jac"])
        assert projected / z2.size < garch_module._GRADIENT_TOL


class TestFitContract:
    def test_sparse_shocks_converge_at_the_variance_floor(self):
        """Two offsetting shocks followed by a long flat stretch pin omega
        to its lower bound. The resulting ill-conditioned curvature can
        force L-BFGS-B to discard its history and retry from the last point.
        Check the constrained optimum without fixing the number of retries.
        """
        returns = np.zeros(64)
        returns[2:4] = (1 / 64, -1 / 64)
        z2 = _z2(returns)
        fit = _native(z2)
        assert fit["success"] and fit["status"] == 0
        assert fit["x"][0] == garch_module._LOWER[0]
        assert fit["jac"][0] > 0.0
        projected = garch_module._projected_gradient_norm(fit["x"], fit["jac"])
        assert projected / z2.size < garch_module._GRADIENT_TOL
        assert fit["fun"] == _nll(fit["x"], z2)
        assert fit["fun"] <= _nll([garch_module._LOWER[0], 0.03, 0.38], z2)

    def test_gradient_is_the_kernels_at_the_answer(self):
        z2 = _z2(_simulate(1000, 2e-6, 0.15, 0.80, 7))
        native = _native(z2)
        nll, grad = _cpp.garch11_neg_loglik_grad(z2, *native["x"], True)
        assert native["fun"] == nll
        np.testing.assert_array_equal(native["jac"], grad)

    def test_an_iteration_limit_is_status_one(self):
        z2 = _z2(_simulate(2000, 2e-6, 0.15, 0.80, 11))
        native = _native(z2, maxiter=1)
        assert native["status"] == 1
        assert native["success"] is False
        assert native["nit"] == 1
        assert "ITERATIONS" in native["message"]

    def test_the_lowest_objective_wins_and_the_first_keeps_a_tie(self):
        z2 = _z2(_simulate(1000, 2e-6, 0.15, 0.80, 3))
        lower, upper = garch_module._LOWER, garch_module._UPPER
        twice = _cpp.garch11_fit(
            z2, np.vstack([STARTS[1], STARTS[1]]), lower, upper, 1e-12, 1e-8, 2000
        )
        assert twice["start"] == 0
        every = _native(z2)
        for row in STARTS:
            one = _cpp.garch11_fit(z2, row[None, :], lower, upper, 1e-12, 1e-8, 2000)
            assert every["fun"] <= one["fun"]

    def test_bad_arguments_are_refused(self):
        z2 = _z2(_simulate(300, 2e-6, 0.08, 0.90, 0))
        lower, upper = garch_module._LOWER, garch_module._UPPER
        with pytest.raises(ValueError, match="starts"):
            _cpp.garch11_fit(z2, np.ones(3), lower, upper, 1e-12, 1e-8, 10)
        with pytest.raises(ValueError, match="3 values"):
            _cpp.garch11_fit(z2, STARTS, np.zeros(2), upper, 1e-12, 1e-8, 10)
        with pytest.raises(ValueError, match="maxiter"):
            _cpp.garch11_fit(z2, STARTS, lower, upper, 1e-12, 1e-8, -1)
        bad = z2.copy()
        bad[3] = np.nan
        with pytest.raises(ValueError, match="finite"):
            _cpp.garch11_fit(bad, STARTS, lower, upper, 1e-12, 1e-8, 10)


class TestHessian:
    @pytest.mark.parametrize(
        "params",
        [(0.05, 0.08, 0.87), (0.3, 0.2, 0.5), (0.02, 0.3, 0.75), (0.01, 0.1, 0.95)],
    )
    def test_matches_the_differenced_gradient(self, params):
        """(0.02, 0.3, 0.75) and (0.01, 0.1, 0.95) have alpha + beta >= 1,
        where the stationarity penalty adds to the alpha-beta block."""
        z2 = _z2(_simulate(600, 2e-6, 0.15, 0.80, 2))
        nll, grad, hess = _cpp.garch11_neg_loglik_grad_hess(z2, *params)
        ref_nll, ref_grad = _cpp.garch11_neg_loglik_grad(z2, *params, True)
        assert nll == ref_nll
        np.testing.assert_array_equal(grad, ref_grad)
        np.testing.assert_array_equal(hess, hess.T)
        step = 1e-6
        for j in range(3):
            up, down = np.array(params, float), np.array(params, float)
            up[j] += step
            down[j] -= step
            g_up = _cpp.garch11_neg_loglik_grad(z2, *up, True)[1]
            g_down = _cpp.garch11_neg_loglik_grad(z2, *down, True)[1]
            column = (np.asarray(g_up) - np.asarray(g_down)) / (2 * step)
            np.testing.assert_allclose(hess[:, j], column, rtol=1e-5, atol=1e-3)


class TestFallbackAgrees:
    @pytest.mark.parametrize("seed", range(3))
    def test_native_and_scipy_fallback_reach_the_same_fit(self, seed, monkeypatch):
        """The fit without the extension (scipy.optimize, finite-difference
        gradient) and with it agree on a sample with an ARCH effect, and the
        native one is never the less likely."""
        z2 = _z2(_simulate(1500, 5e-6, 0.20, 0.70, seed))
        _, native, _ = garch_module._fit_rescaled(z2)
        monkeypatch.setattr(garch_module, "HAS_CPP", False)
        fallback_opt, fallback, _ = garch_module._fit_rescaled(z2)
        np.testing.assert_allclose(native, fallback, atol=1e-4)
        assert _nll(native, z2) <= _nll(fallback, z2) + 1e-9 * abs(fallback_opt.fun)
