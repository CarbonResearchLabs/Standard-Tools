/**
 * C++ unit tests for sqt::garch11_neg_loglik_grad_hess and sqt::garch11_fit.
 *
 * Run via CTest:
 *   ctest --test-dir build --config Release -V -R cpp_garch_fit
 */

#include "sqt/garch.hpp"
#include "sqt/garch_fit.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static int g_tests_run    = 0;
static int g_tests_failed = 0;

#define CHECK(cond) \
    do { \
        ++g_tests_run; \
        if (!(cond)) { \
            ++g_tests_failed; \
            std::fprintf(stderr, "FAIL  %s  line %d: %s\n", __func__, __LINE__, #cond); \
        } \
    } while (false)

static const double kInf = std::numeric_limits<double>::infinity();
static const double kLower[3] = {1e-12, 1e-8, 1e-8};
static const double kUpper[3] = {kInf, 1.0 - 1e-8, 1.0 - 1e-8};
static const double kStarts[9] = {0.05, 0.05, 0.90, 0.10, 0.10, 0.80, 0.20, 0.20, 0.60};

// Squared demeaned residuals of a simulated GARCH(1,1), divided by their
// mean, as the Python caller passes them.
static std::vector<double> simulate_z2(std::size_t n, double omega, double alpha,
                                       double beta, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<double> r(n);
    double s2 = omega / (1.0 - alpha - beta);
    double mean = 0.0;
    for (std::size_t t = 0; t < n; ++t) {
        r[t] = std::sqrt(s2) * normal(rng);
        s2 = omega + alpha * r[t] * r[t] + beta * s2;
        mean += r[t];
    }
    mean /= static_cast<double>(n);
    double ms = 0.0;
    for (std::size_t t = 0; t < n; ++t) {
        r[t] = (r[t] - mean) * (r[t] - mean);
        ms += r[t];
    }
    ms /= static_cast<double>(n);
    for (double& v : r) v /= ms;
    return r;
}

static double projected_gradient_max(const double x[3], const double g[3]) {
    double m = 0.0;
    for (int i = 0; i < 3; ++i) {
        const bool blocked = (x[i] <= kLower[i] && g[i] > 0.0) || (x[i] >= kUpper[i] && g[i] < 0.0);
        if (!blocked && std::abs(g[i]) > m) m = std::abs(g[i]);
    }
    return m;
}

// The value and gradient are the existing gradient kernel's, bit for bit.
static void test_value_and_gradient_match_the_gradient_kernel() {
    const auto z2 = simulate_z2(800, 2e-6, 0.1, 0.85, 1);
    const double params[4][3] = {
        {0.05, 0.08, 0.87}, {0.3, 0.2, 0.5}, {0.01, 0.3, 0.75}, {1e-12, 1e-8, 0.999}};
    for (const auto& p : params) {
        double g_ref[3], g[3], h[9];
        const double f_ref =
            sqt::garch11_neg_loglik_grad(z2.data(), z2.size(), p[0], p[1], p[2], true, g_ref);
        const double f = sqt::garch11_neg_loglik_grad_hess(z2.data(), z2.size(), p[0], p[1], p[2], g, h);
        CHECK(f == f_ref);
        for (int i = 0; i < 3; ++i) CHECK(g[i] == g_ref[i]);
    }
}

// The Hessian against central differences of the analytic gradient,
// including the penalty branch (alpha + beta >= 1) and a symmetric result.
static void test_hessian_matches_differenced_gradient() {
    const auto z2 = simulate_z2(600, 2e-6, 0.15, 0.8, 2);
    const double params[4][3] = {
        {0.05, 0.08, 0.87}, {0.3, 0.2, 0.5}, {0.02, 0.25, 0.70}, {0.01, 0.10, 0.95}};
    for (const auto& p : params) {
        double g[3], h[9];
        sqt::garch11_neg_loglik_grad_hess(z2.data(), z2.size(), p[0], p[1], p[2], g, h);
        for (int j = 0; j < 3; ++j) {
            const double step = 1e-6;
            double up[3] = {p[0], p[1], p[2]}, dn[3] = {p[0], p[1], p[2]};
            up[j] += step;
            dn[j] -= step;
            double gu[3], gd[3], hh[9];
            sqt::garch11_neg_loglik_grad_hess(z2.data(), z2.size(), up[0], up[1], up[2], gu, hh);
            sqt::garch11_neg_loglik_grad_hess(z2.data(), z2.size(), dn[0], dn[1], dn[2], gd, hh);
            for (int i = 0; i < 3; ++i) {
                const double fd = (gu[i] - gd[i]) / (2.0 * step);
                const double scale = std::abs(fd) + 1.0;
                CHECK(std::abs(h[i * 3 + j] - fd) <= 1e-5 * scale);
            }
        }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) CHECK(h[i * 3 + j] == h[j * 3 + i]);
    }
}

// A fit on a simulated GARCH reaches a maximum: a negligible projected
// gradient, and no better point a small step away in any parameter.
static void test_fit_reaches_the_maximum() {
    const double omega = 5e-6, alpha = 0.25, beta = 0.65;
    for (unsigned seed = 0; seed < 5; ++seed) {
        const auto z2 = simulate_z2(4000, omega, alpha, beta, seed);
        const auto r = sqt::garch11_fit(z2.data(), z2.size(), kStarts, 3, kLower, kUpper,
                                        1e-12, 1e-8, 2000);
        CHECK(r.status == sqt::Garch11FitStatus::converged ||
              r.status == sqt::Garch11FitStatus::line_search);
        CHECK(projected_gradient_max(r.x, r.grad) / 4000.0 < 1e-6);
        // No point on a grid around the answer is better.
        for (int i = 0; i < 3; ++i) {
            for (double rel : {-1e-3, 1e-3}) {
                double p[3] = {r.x[0], r.x[1], r.x[2]};
                p[i] *= (1.0 + rel);
                if (p[i] < kLower[i] || p[i] > kUpper[i]) continue;
                const double f = sqt::garch11_neg_loglik(z2.data(), z2.size(), p[0], p[1], p[2], true);
                CHECK(f >= r.fun);
            }
        }
        CHECK(r.x[1] > 0.1 && r.x[1] < 0.4);
        CHECK(r.x[2] > 0.5 && r.x[2] < 0.8);
    }
}

// White noise has no ARCH effect: alpha ends on its lower bound and the
// projected gradient there is zero, not short of a maximum.
static void test_white_noise_puts_alpha_on_its_bound() {
    std::mt19937_64 rng(9);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<double> z2(2000);
    double mean = 0.0;
    for (double& v : z2) { v = normal(rng); mean += v; }
    mean /= 2000.0;
    double ms = 0.0;
    for (double& v : z2) { v = (v - mean) * (v - mean); ms += v; }
    ms /= 2000.0;
    for (double& v : z2) v /= ms;
    const auto r = sqt::garch11_fit(z2.data(), z2.size(), kStarts, 3, kLower, kUpper,
                                    1e-12, 1e-8, 2000);
    CHECK(r.x[0] >= kLower[0] && r.x[1] >= kLower[1] && r.x[2] >= kLower[2]);
    CHECK(r.x[1] <= kUpper[1] && r.x[2] <= kUpper[2]);
    CHECK(projected_gradient_max(r.x, r.grad) / 2000.0 < 1e-4);
}

// One iteration is not enough to converge: the fit stops on the iteration
// limit after it, with no second stage.
static void test_iteration_limit() {
    const auto z2 = simulate_z2(1000, 2e-6, 0.15, 0.8, 4);
    const auto r = sqt::garch11_fit(z2.data(), z2.size(), kStarts, 1, kLower, kUpper,
                                    1e-12, 1e-8, 1);
    CHECK(r.status == sqt::Garch11FitStatus::iteration_limit);
    CHECK(r.nit == 1);
    CHECK(projected_gradient_max(r.x, r.grad) > 1e-8);
}

// The lowest objective wins and the first start keeps a tie.
static void test_selection_rule() {
    const auto z2 = simulate_z2(1000, 2e-6, 0.15, 0.8, 5);
    const double same[6] = {0.10, 0.10, 0.80, 0.10, 0.10, 0.80};
    const auto tie = sqt::garch11_fit(z2.data(), z2.size(), same, 2, kLower, kUpper,
                                      1e-12, 1e-8, 2000);
    CHECK(tie.start == 0);
    const auto all = sqt::garch11_fit(z2.data(), z2.size(), kStarts, 3, kLower, kUpper,
                                      1e-12, 1e-8, 2000);
    for (std::size_t s = 0; s < 3; ++s) {
        const auto one = sqt::garch11_fit(z2.data(), z2.size(), kStarts + 3 * s, 1, kLower,
                                          kUpper, 1e-12, 1e-8, 2000);
        CHECK(all.fun <= one.fun);
    }
}

static bool same_fit(const sqt::Garch11FitResult& a, const sqt::Garch11FitResult& b) {
    return std::memcmp(a.x, b.x, sizeof a.x) == 0 &&
           std::memcmp(&a.fun, &b.fun, sizeof a.fun) == 0 &&
           std::memcmp(a.grad, b.grad, sizeof a.grad) == 0 && a.status == b.status &&
           a.stop == b.stop && a.nit == b.nit;
}

// The starts may run on several threads: the fit is still each start's own
// fit, the winner chosen in start order, and the evaluations summed over
// every start, whatever the thread count. 2,520 values put three starts
// over the parallel threshold.
static void test_starts_run_together_as_they_run_alone() {
    const auto z2 = simulate_z2(2520, 2e-6, 0.12, 0.85, 6);
    const auto all = sqt::garch11_fit(z2.data(), z2.size(), kStarts, 3, kLower, kUpper,
                                      1e-12, 1e-8, 2000);
    int nfev = 0;
    sqt::Garch11FitResult best;
    for (std::size_t s = 0; s < 3; ++s) {
        const auto one = sqt::garch11_fit(z2.data(), z2.size(), kStarts + 3 * s, 1, kLower,
                                          kUpper, 1e-12, 1e-8, 2000);
        nfev += one.nfev;
        if (s == 0 || one.fun < best.fun) {
            best = one;
            best.start = static_cast<int>(s);
        }
    }
    CHECK(same_fit(all, best));
    CHECK(all.start == best.start);
    CHECK(all.nfev == nfev);
#ifdef _OPENMP
    const int threads = omp_get_max_threads();
    for (int t : {1, 2, 3, 8}) {
        omp_set_num_threads(t);
        const auto again = sqt::garch11_fit(z2.data(), z2.size(), kStarts, 3, kLower,
                                            kUpper, 1e-12, 1e-8, 2000);
        CHECK(same_fit(again, all) && again.start == all.start && again.nfev == all.nfev);
    }
    omp_set_num_threads(threads);
#endif
}

static void test_empty_start_set() {
    const auto z2 = simulate_z2(512, 0.05, 0.10, 0.85, 42);
    const auto fit = sqt::garch11_fit(z2.data(), z2.size(), nullptr, 0,
                                      kLower, kUpper, 1e-12, 1e-8, 2000);
    CHECK(fit.start == -1);
    CHECK(fit.nfev == 0 && fit.nit == 0);
    CHECK(fit.stop == sqt::Garch11FitStop::none);
    CHECK(fit.status == sqt::Garch11FitStatus::line_search);
}

int main() {
    test_empty_start_set();
    test_value_and_gradient_match_the_gradient_kernel();
    test_hessian_matches_differenced_gradient();
    test_fit_reaches_the_maximum();
    test_white_noise_puts_alpha_on_its_bound();
    test_iteration_limit();
    test_selection_rule();
    test_starts_run_together_as_they_run_alone();
    std::printf("%d checks, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
