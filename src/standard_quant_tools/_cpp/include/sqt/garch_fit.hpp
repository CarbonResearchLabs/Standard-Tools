#pragma once

#include <cstddef>

namespace sqt {

/**
 * GARCH(1,1) penalized negative log-likelihood with its gradient and
 * Hessian in (omega, alpha, beta), in one pass of the variance recursion.
 *
 * The objective is garch11_neg_loglik(..., penalize=true) and the gradient
 * is garch11_neg_loglik_grad's, term for term in the same order, so both
 * agree with those kernels to the last bit. The Hessian differentiates the
 * recursion once more:
 *
 *   d2 sigma2[t] / d theta_i d theta_j = beta * d2 sigma2[t-1] / d theta_i d theta_j
 *       + [i is beta] * d sigma2[t-1] / d theta_j
 *       + [j is beta] * d sigma2[t-1] / d theta_i
 *
 * which is zero in every (omega, alpha) pair, so only the three second
 * derivatives involving beta are carried. A floored variance has no
 * sensitivity to any parameter, so the recursion's first and second
 * derivatives restart at zero there, as the gradient's do.
 *
 * @param hess  Out: the symmetric 3x3 Hessian, row-major, 9 values.
 * @returns     The penalized negative log-likelihood (0 for n == 0).
 */
double garch11_neg_loglik_grad_hess(
    const double* resid_sq,
    std::size_t   n,
    double        omega,
    double        alpha,
    double        beta,
    double        grad[3],
    double        hess[9]);

/** Why a fit stopped. The values are SciPy L-BFGS-B's `status`. */
enum class Garch11FitStatus : int {
    converged       = 0,  ///< a convergence test below was met
    iteration_limit = 1,  ///< maxiter iterations taken without convergence
    line_search     = 2,  ///< no step along the search path decreased the objective
};

/** Which test ended a converged fit. */
enum class Garch11FitStop : int {
    none           = 0,
    gradient       = 1,  ///< largest projected-gradient component <= gtol
    rel_reduction  = 2,  ///< the reduction of f, made or predicted, <= ftol relative
};

struct Garch11FitResult {
    double           x[3]    = {0.0, 0.0, 0.0};
    double           fun     = 0.0;
    double           grad[3] = {0.0, 0.0, 0.0};
    Garch11FitStatus status  = Garch11FitStatus::line_search;
    Garch11FitStop   stop    = Garch11FitStop::none;
    int              nit     = 0;  ///< iterations of the winning start
    int              nfev    = 0;  ///< objective evaluations over every start
    int              start   = -1; ///< index of the winning start
};

/**
 * Maximum likelihood for GARCH(1,1) on `resid_sq`: the penalized negative
 * log-likelihood of garch11_neg_loglik minimized on the box
 * [lower, upper] from each of `n_starts` starting points (row-major,
 * n_starts x 3). The start with the lowest objective at its end wins, the
 * earliest on a tie. The starts share nothing they write, so when the work
 * is worth a parallel region (omp_policy) they run on separate threads;
 * each start's fit, and so the result, is the same at any thread count.
 *
 * From each start the fit runs in two stages.
 *
 * 1. L-BFGS-B 3.0 (Byrd, Lu, Nocedal and Zhu 1995; Morales and Nocedal
 *    2011) with SciPy's defaults -- 10 correction pairs, at most 20
 *    evaluations a line search, the More-Thuente line search with
 *    ftol 1e-3, gtol 0.9, xtol 0.1 -- and its stopping rules: the largest
 *    projected-gradient component at most `gtol`, a relative reduction of
 *    f at most `ftol`, or `maxiter` iterations. It takes SciPy's path from
 *    the same start, so it ends at the local optimum SciPy's ends at: the
 *    likelihood has several on samples with little ARCH effect, and which
 *    one a fit reaches depends on the path.
 *
 * 2. Projected Newton with the exact Hessian of
 *    garch11_neg_loglik_grad_hess, from where stage 1 stopped, for the
 *    iterations stage 1 left of `maxiter`. Stage 1's relative-reduction
 *    test stops it early on the flat ridge of a sample with little ARCH
 *    effect, and SciPy's the same, sometimes nats short of the optimum
 *    with a gradient the convergence check still accepts; Newton converges
 *    there to rounding. It only accepts steps that lower the objective, so
 *    a fit never ends worse than its first stage. Each iteration splits
 *    the parameters into a free set and an epsilon-active set (Bertsekas
 *    1982: within min(1e-6, |x - P(x - g)|) of a bound with the gradient
 *    pushing out); the free block takes a Newton step, the Hessian shifted
 *    by a multiple of the identity until it factors when it is not
 *    positive definite, an active parameter a diagonally scaled gradient
 *    step, and the step is projected onto the box and halved until it
 *    meets an Armijo condition along the projection arc. It stops
 *    converged on the gradient test; when, with the free block's Hessian
 *    positive definite and every active parameter on its bound, half the
 *    Newton decrement is at most `ftol` relative to max(|f|, 1); or when an
 *    unshifted, unhalved Newton step lowered f by at most `ftol` relative.
 *
 * The status is stage 1's iteration limit when it hit one (stage 2 does
 * not run); converged when either stage converged; otherwise stage 2's.
 * `nit` counts both stages' iterations. `upper` entries may be +infinity;
 * `resid_sq` must be finite.
 */
Garch11FitResult garch11_fit(
    const double* resid_sq,
    std::size_t   n,
    const double* starts,
    std::size_t   n_starts,
    const double  lower[3],
    const double  upper[3],
    double        ftol,
    double        gtol,
    int           maxiter);

}  // namespace sqt
