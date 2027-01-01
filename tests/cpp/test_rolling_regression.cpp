/**
 * C++ unit tests for sqt::rolling_factor_loadings and sqt::rolling_beta
 * (rolling_regression.cpp).
 *
 * Build (all platforms):
 *   cmake -B build -DSQT_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
 *   cmake --build build --config Release
 *
 * Run via CTest:
 *   ctest --test-dir build --config Release -V -R cpp_rolling_regression
 */

#include "sqt/rolling_regression.hpp"

#include "sqt/isa_dispatch.hpp"
#include "sqt/qr.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

// ── Tiny assertion helpers ────────────────────────────────────────────────────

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

#define CHECK_NEAR(a, b, tol) \
    CHECK(std::abs((a) - (b)) <= (tol))

#define CHECK_TRUE(cond)   CHECK(cond)
#define CHECK_FALSE(cond)  CHECK(!(cond))
#define CHECK_NAN(val)     CHECK(std::isnan(val))
#define CHECK_NOT_NAN(val) CHECK(!std::isnan(val))

// ── Deterministic pseudo-random generator (no <random> dependency, matches
//    the style used elsewhere in this test suite for reproducible inputs) ──

static double pseudo_random(std::uint64_t& state) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    std::uint64_t x = state;
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33;
    return (static_cast<double>(x >> 11) / 9007199254740992.0) * 2.0 - 1.0;  // [-1, 1)
}

// ── Independent reference solver: dense Gaussian elimination with partial
//    pivoting on the normal equations, sharing NO code with cholesky_solve()
//    or build_normal_equations() -- an honest cross-check of the production
//    (lower-triangle-only) implementation, not a copy of it. ──────────────

static bool gauss_solve(std::vector<double> A, std::vector<double> b, int p,
                         std::vector<double>& x) {
    for (int col = 0; col < p; ++col) {
        int pivot = col;
        double best = std::abs(A[col * p + col]);
        for (int r = col + 1; r < p; ++r) {
            const double v = std::abs(A[r * p + col]);
            if (v > best) { best = v; pivot = r; }
        }
        if (best < 1e-12) return false;
        if (pivot != col) {
            for (int c = 0; c < p; ++c) std::swap(A[col * p + c], A[pivot * p + c]);
            std::swap(b[col], b[pivot]);
        }
        for (int r = col + 1; r < p; ++r) {
            const double factor = A[r * p + col] / A[col * p + col];
            for (int c = col; c < p; ++c) A[r * p + c] -= factor * A[col * p + c];
            b[r] -= factor * b[col];
        }
    }
    x.assign(p, 0.0);
    for (int r = p - 1; r >= 0; --r) {
        double s = b[r];
        for (int c = r + 1; c < p; ++c) s -= A[r * p + c] * x[c];
        x[r] = s / A[r * p + r];
    }
    return true;
}

// Builds the FULL (all p^2 entries, including upper triangle) normal
// equations directly from a window of bars -- an independent re-derivation,
// not a call into build_normal_equations().
static void reference_beta(
    const double* y, const double* factors, int start, int end,
    int k, int p, std::vector<double>& beta_out, bool& ok)
{
    std::vector<double> XtX(p * p, 0.0), Xty(p, 0.0);
    for (int i = start; i < end; ++i) {
        const double* fi = factors + i * k;
        for (int r = 0; r < p; ++r) {
            const double xr = (r == 0) ? 1.0 : fi[r - 1];
            for (int c = 0; c < p; ++c) {
                XtX[r * p + c] += xr * ((c == 0) ? 1.0 : fi[c - 1]);
            }
            Xty[r] += xr * y[i];
        }
    }
    ok = gauss_solve(XtX, Xty, p, beta_out);
}

// ── rolling_factor_loadings tests ───────────────────────────────────────────

static void test_nan_prefix_and_shape() {
    const int n = 50, k = 2, window = 10;
    std::vector<double> y(n), factors(n * k);
    std::uint64_t state = 42;
    for (int i = 0; i < n; ++i) {
        y[i] = pseudo_random(state);
        for (int f = 0; f < k; ++f) factors[i * k + f] = pseudo_random(state);
    }
    auto out = sqt::rolling_factor_loadings(y.data(), factors.data(), n, k, window);
    CHECK(out.size() == static_cast<std::size_t>(n) * (k + 1));
    for (int i = 0; i < window - 1; ++i)
        for (int j = 0; j <= k; ++j) CHECK_NAN(out[i * (k + 1) + j]);
    CHECK_NOT_NAN(out[(window - 1) * (k + 1)]);
}

static void test_single_factor_recovers_known_coefficients() {
    // y = 3.0 + 2.0*x, no noise -> every window's fit must recover this exactly.
    const int n = 40, k = 1, window = 15;
    std::vector<double> x(n), y(n);
    std::uint64_t state = 7;
    for (int i = 0; i < n; ++i) {
        x[i] = pseudo_random(state) * 10.0;
        y[i] = 3.0 + 2.0 * x[i];
    }
    auto out = sqt::rolling_factor_loadings(y.data(), x.data(), n, k, window);
    for (int i = window - 1; i < n; ++i) {
        CHECK_NEAR(out[i * (k + 1) + 0], 3.0, 1e-8);
        CHECK_NEAR(out[i * (k + 1) + 1], 2.0, 1e-8);
    }
}

static void test_matches_independent_reference_multi_factor() {
    // Cross-check against a from-scratch Gaussian-elimination reference
    // (full p^2 normal equations, sharing no code with the production
    // lower-triangle-only path) across many random windows -- this is the
    // real correctness proof that removing the upper-triangle computation
    // didn't change any observable output.
    const int n = 200, k = 3, p = k + 1, window = 25;
    std::vector<double> y(n), factors(n * k);
    std::uint64_t state = 12345;
    for (int i = 0; i < n; ++i) {
        y[i] = pseudo_random(state) * 5.0;
        for (int f = 0; f < k; ++f) factors[i * k + f] = pseudo_random(state) * 3.0;
    }
    auto out = sqt::rolling_factor_loadings(y.data(), factors.data(), n, k, window);

    int checked = 0;
    for (int i = window - 1; i < n; i += 7) {  // sample every 7th bar
        std::vector<double> ref_beta;
        bool ok = false;
        reference_beta(y.data(), factors.data(), i - window + 1, i + 1, k, p, ref_beta, ok);
        if (!ok) continue;  // singular window -- production code would also emit NaN here
        for (int j = 0; j < p; ++j)
            CHECK_NEAR(out[i * p + j], ref_beta[j], 1e-8);
        ++checked;
    }
    CHECK_TRUE(checked > 10);  // sanity: the loop above actually exercised real windows
}

static void test_singular_window_produces_nan() {
    // Two identical factor columns -> XtX singular -> cholesky_solve fails
    // -> NaN, exactly like the pre-existing Python-level test of this case.
    const int n = 40, k = 2, window = 20;
    std::vector<double> y(n), factors(n * k);
    std::uint64_t state = 99;
    for (int i = 0; i < n; ++i) {
        y[i] = pseudo_random(state);
        const double v = pseudo_random(state);
        factors[i * k + 0] = v;
        factors[i * k + 1] = v;  // duplicate column
    }
    auto out = sqt::rolling_factor_loadings(y.data(), factors.data(), n, k, window);
    CHECK_NAN(out[(window - 1) * (k + 1) + 0]);
}

static void test_large_magnitude_recovers_known_coefficients() {
    // Same construction as test_single_factor_recovers_known_coefficients,
    // but x is scaled to ~1e6 magnitude instead of O(1) -- exercises
    // cholesky_solve's relative-epsilon singularity threshold (replacing a
    // fixed absolute `s <= 1e-14` that didn't scale with the matrix's own
    // magnitude): XtX's diagonal entries here are ~1e12, so a threshold
    // that stayed fixed at an O(1)-scale absolute value could fail to
    // reject a genuinely near-singular window at this scale (see the
    // companion NaN test below). Deliberately zero-mean-ish random scaling
    // (not a huge constant offset + tiny variation) -- an offset-based
    // construction hits a separate, out-of-scope raw-moment catastrophic-
    // cancellation issue in build_normal_equations' uncentered sums, which
    // this test isn't targeting.
    const int n = 40, k = 1, window = 15;
    std::vector<double> x(n), y(n);
    std::uint64_t state = 2024;
    for (int i = 0; i < n; ++i) {
        x[i] = pseudo_random(state) * 1.0e6;
        y[i] = 3.0 + 2.0 * x[i];
    }
    auto out = sqt::rolling_factor_loadings(y.data(), x.data(), n, k, window);
    for (int i = window - 1; i < n; ++i) {
        CHECK_NEAR(out[i * (k + 1) + 0], 3.0, 1e-4);
        CHECK_NEAR(out[i * (k + 1) + 1], 2.0, 1e-12);
    }
}

static void test_singular_window_at_large_magnitude_produces_nan() {
    // Same duplicate-column construction as test_singular_window_produces_nan,
    // but scaled to ~1e6 magnitude -- proves the relative-epsilon threshold
    // isn't accidentally MORE permissive at large scale than the old fixed
    // absolute threshold was: a genuinely singular window (two identical
    // factor columns) must still be rejected (NaN output) regardless of
    // the matrix's magnitude, since two identical columns make the exact
    // same direction singular whether their magnitude is O(1) or O(1e6).
    const int n = 40, k = 2, window = 20;
    std::vector<double> y(n), factors(n * k);
    std::uint64_t state = 9901;
    for (int i = 0; i < n; ++i) {
        y[i] = pseudo_random(state) * 1.0e6;
        const double v = pseudo_random(state) * 1.0e6;
        factors[i * k + 0] = v;
        factors[i * k + 1] = v;  // duplicate column
    }
    auto out = sqt::rolling_factor_loadings(y.data(), factors.data(), n, k, window);
    CHECK_NAN(out[(window - 1) * (k + 1) + 0]);
}

static void test_window_larger_than_n_all_nan() {
    const int n = 10, k = 1, window = 50;
    std::vector<double> y(n), x(n);
    std::uint64_t state = 3;
    for (int i = 0; i < n; ++i) { y[i] = pseudo_random(state); x[i] = pseudo_random(state); }
    auto out = sqt::rolling_factor_loadings(y.data(), x.data(), n, k, window);
    for (double v : out) CHECK_NAN(v);
}

static void test_underdetermined_window_all_nan() {
    // window < k+2 leaves fewer observations than the k+1 coefficients being
    // estimated, so every window is underdetermined and the whole result is
    // NaN. Pinned on the C++ side too because the PYTHON fallback used to
    // disagree here: numpy.linalg.lstsq returned its minimum-norm solution
    // instead of NaN, so the same call produced numbers or NaN depending only
    // on whether the extension was built. analysis/multi_factor.py now
    // short-circuits to NaN before dispatching, matching this kernel.
    const int n = 40, k = 1;
    std::vector<double> y(n), x(n);
    std::uint64_t state = 7;
    for (int i = 0; i < n; ++i) { y[i] = pseudo_random(state); x[i] = pseudo_random(state); }

    for (int window = 1; window <= k + 1; ++window) {
        auto out = sqt::rolling_factor_loadings(y.data(), x.data(), n, k, window);
        for (double v : out) CHECK_NAN(v);
    }

    // window == k+2 is the smallest DETERMINED window -- must produce values,
    // so the guard above can't silently swallow every legitimate call too.
    auto ok = sqt::rolling_factor_loadings(y.data(), x.data(), n, k, k + 2);
    bool any_finite = false;
    for (double v : ok) if (!std::isnan(v)) { any_finite = true; break; }
    CHECK_TRUE(any_finite);
}

// ── rolling_beta tests (no existing C++ coverage before this file) ─────────

static void test_rolling_beta_recovers_known_slope() {
    // y = 1.5*x + noise-free -> beta must converge to exactly 1.5.
    const int n = 60, window = 20;
    std::vector<double> x(n), y(n);
    std::uint64_t state = 55;
    for (int i = 0; i < n; ++i) {
        x[i] = pseudo_random(state) * 4.0;
        y[i] = 1.5 * x[i];
    }
    auto out = sqt::rolling_beta(y.data(), x.data(), n, window);
    for (int i = window - 1; i < n; ++i) CHECK_NEAR(out[i], 1.5, 1e-6);
}

static void test_rolling_beta_nan_prefix() {
    const int n = 30, window = 10;
    std::vector<double> x(n), y(n);
    std::uint64_t state = 21;
    for (int i = 0; i < n; ++i) { x[i] = pseudo_random(state); y[i] = pseudo_random(state); }
    auto out = sqt::rolling_beta(y.data(), x.data(), n, window);
    for (int i = 0; i < window - 1; ++i) CHECK_NAN(out[i]);
    CHECK_NOT_NAN(out[window - 1]);
}

// ── rolling_beta: runtime ISA dispatch (item L) ─────────────────────────────
//
// rolling_beta_into dispatches to an AVX2+FMA reduction when
// detect_isa_features().avx2 is true, otherwise the portable scalar path.
// NOT bit-identical between the two (SIMD lane accumulation reorders the
// sum) -- tolerance-gated here, comparing the AVX2 path (this machine is
// AVX2-capable, so this is the real dispatched path in every other test in
// this file) against the scalar path forced via the test-only override
// hook -- the only practical way to exercise "runs correctly on a
// non-AVX2 CPU" without physical access to one.

static void test_isa_rejects_inconsistent_cpu_and_os_masks() {
    // Probe synthetic CPUID and XCR0 values without issuing XGETBV or
    // executing a kernel under fabricated hardware capabilities.
    constexpr unsigned fma = 1u << 12;
    constexpr unsigned xsave = 1u << 26;
    constexpr unsigned osxsave = 1u << 27;
    constexpr unsigned avx = 1u << 28;
    constexpr unsigned avx2 = 1u << 5;
    constexpr unsigned leaf1 = fma | xsave | osxsave | avx;
    int reads = 0;
    auto enabled = [&] { ++reads; return 0x7ULL; };
    for (const unsigned absent : {xsave, osxsave, avx}) {
        const auto f = sqt::detail::decode_x86_isa(leaf1 & ~absent, avx2, enabled);
        CHECK(!f.avx2 && !f.fma);
        CHECK(reads == 0);
    }
    for (const auto xcr0 : {0ULL, 1ULL, 3ULL, 5ULL}) {
        const auto f = sqt::detail::decode_x86_isa(leaf1, avx2, [=] { return xcr0; });
        CHECK(!f.avx2 && !f.fma);
    }
    const auto only_avx2 = sqt::detail::decode_x86_isa(leaf1 & ~fma, avx2, enabled);
    CHECK(!only_avx2.avx2 && !only_avx2.fma);
    const auto only_fma = sqt::detail::decode_x86_isa(leaf1, 0, enabled);
    CHECK(!only_fma.avx2 && only_fma.fma);
    const auto both = sqt::detail::decode_x86_isa(leaf1, avx2, enabled);
    CHECK(both.avx2 && both.fma);
}

static void test_isa_overrides_only_remove_supported_features() {
    sqt::reset_isa_features_override_for_testing();
    const auto native = sqt::detect_isa_features();
    for (const bool avx2 : {false, true}) {
        for (const bool fma : {false, true}) {
            sqt::force_isa_features_for_testing({avx2, fma});
            const auto masked = sqt::detect_isa_features();
            CHECK(masked.avx2 == (native.avx2 && avx2 && fma));
            CHECK(masked.fma == (native.fma && fma));
        }
    }
    sqt::reset_isa_features_override_for_testing();
    const auto restored = sqt::detect_isa_features();
    CHECK(restored.avx2 == native.avx2 && restored.fma == native.fma);
}

static void test_rolling_beta_avx2_matches_scalar_tolerance() {
    struct Case { int n, window; bool huge_baseline; };
    const Case cases[] = {
        {500, 60, false},
        {500, 60, true},   // large-baseline cancellation stress, same shape
                            // as the existing large-baseline fix this file
                            // already covers for the scalar path
        {200, 7, false},   // window not a multiple of 4 -> exercises the
                            // AVX2 kernel's scalar tail
        {37, 37, false},   // window == n (single output value)
    };

    for (const auto& c : cases) {
        std::vector<double> x(c.n), y(c.n);
        std::uint64_t state = 909;
        for (int i = 0; i < c.n; ++i) {
            double xv = pseudo_random(state) * 3.0;
            double yv = pseudo_random(state) * 3.0;
            if (c.huge_baseline) { xv += 1e9; yv += 1e9; }
            x[i] = xv;
            y[i] = yv;
        }

        sqt::reset_isa_features_override_for_testing();
        auto out_avx2 = sqt::rolling_beta(y.data(), x.data(), c.n, c.window);

        sqt::force_isa_features_for_testing({false, false});
        auto out_scalar = sqt::rolling_beta(y.data(), x.data(), c.n, c.window);
        sqt::reset_isa_features_override_for_testing();

        for (int i = c.window - 1; i < c.n; ++i) {
            if (std::isnan(out_scalar[i])) {
                CHECK_NAN(out_avx2[i]);
            } else {
                CHECK_NEAR(out_avx2[i], out_scalar[i], 1e-6);
            }
        }
    }
}

static void test_rolling_beta_forced_scalar_path_correct() {
    // With the AVX2 path forced off, the scalar path alone must still
    // recover a known slope exactly (same assertion as
    // test_rolling_beta_recovers_known_slope, but with the dispatch
    // explicitly pinned to scalar rather than relying on this machine
    // happening to route there).
    sqt::force_isa_features_for_testing({false, false});
    const int n = 60, window = 20;
    std::vector<double> x(n), y(n);
    std::uint64_t state = 55;
    for (int i = 0; i < n; ++i) {
        x[i] = pseudo_random(state) * 4.0;
        y[i] = 1.5 * x[i];
    }
    auto out = sqt::rolling_beta(y.data(), x.data(), n, window);
    sqt::reset_isa_features_override_for_testing();

    for (int i = window - 1; i < n; ++i) CHECK_NEAR(out[i], 1.5, 1e-6);
}

// ── rolling_beta: what the sliding sums must survive ────────────────────────

// Two-pass per-window beta, recomputed from scratch for every window: shares
// no state with the kernel, so agreement means the sliding sums are right.
static double two_pass_beta(const std::vector<double>& y,
                            const std::vector<double>& x, int end, int window) {
    double mx = 0.0, my = 0.0;
    for (int j = end - window + 1; j <= end; ++j) { mx += x[j]; my += y[j]; }
    mx /= window;
    my /= window;
    double sxy = 0.0, sxx = 0.0;
    for (int j = end - window + 1; j <= end; ++j) {
        sxy += (x[j] - mx) * (y[j] - my);
        sxx += (x[j] - mx) * (x[j] - mx);
    }
    return sxy / sxx;
}

static void check_outlier_case(bool force_scalar) {
    // One large FINITE value among 0.01-scale returns. It is subtracted back
    // out when it leaves the window, and takes the sums' low-order digits
    // with it: measured, a 1e8 print left 19 consecutive betas wrong by up to
    // 9.6x (signs flipped) until the next scheduled rebuild. Positions 60
    // and 120 are rebuild starts at window 60, where the print used to
    // become the reference point itself; 100 is not.
    const int n = 200, window = 60;
    if (force_scalar) sqt::force_isa_features_for_testing({false, false});
    for (double magnitude : {1e5, 1e8}) {
        for (int pos : {60, 100, 120}) {
            for (int side = 0; side < 2; ++side) {
                std::vector<double> x(n), y(n);
                std::uint64_t state = 1000 + static_cast<std::uint64_t>(pos);
                for (int i = 0; i < n; ++i) {
                    x[i] = 0.01 * pseudo_random(state);
                    y[i] = 0.001 + 1.3 * x[i] + 0.001 * pseudo_random(state);
                }
                (side == 0 ? x : y)[pos] = magnitude;
                auto out = sqt::rolling_beta(y.data(), x.data(), n, window);
                for (int i = window - 1; i < n; ++i) {
                    if (i - window + 1 <= pos && pos <= i) continue;  // inside
                    const double want = two_pass_beta(y, x, i, window);
                    CHECK(std::abs(out[i] - want) <= 1e-9 * std::abs(want));
                }
            }
        }
    }
    if (force_scalar) sqt::reset_isa_features_override_for_testing();
}

static void test_rolling_beta_finite_outlier_leaving_the_window() {
    check_outlier_case(false);  // the dispatched path (AVX2 on this machine)
    check_outlier_case(true);   // the portable scalar path
}

static void test_rolling_beta_bad_bar_is_nan_for_exactly_its_windows() {
    // A NaN or inf cannot be subtracted back out of a running sum, so the
    // output used to stay NaN until the refresh cadence caught up -- up to
    // window-1 clean windows after the bad bar had left. It must be NaN for
    // exactly the windows that contain it, and right again after.
    const int n = 60, window = 5, bad = 10;
    for (bool force_scalar : {false, true}) {
        for (double poison : {std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::infinity()}) {
            for (int side = 0; side < 2; ++side) {
                if (force_scalar) sqt::force_isa_features_for_testing({false, false});
                std::vector<double> x(n), y(n);
                std::uint64_t state = 77;
                for (int i = 0; i < n; ++i) {
                    x[i] = pseudo_random(state);
                    y[i] = 0.5 * x[i] + 0.1 * pseudo_random(state);
                }
                (side == 0 ? x : y)[bad] = poison;
                auto out = sqt::rolling_beta(y.data(), x.data(), n, window);
                if (force_scalar) sqt::reset_isa_features_override_for_testing();
                for (int i = window - 1; i < n; ++i) {
                    const bool contains = (i - window + 1 <= bad && bad <= i);
                    if (contains) {
                        CHECK_NAN(out[i]);
                    } else {
                        const double want = two_pass_beta(y, x, i, window);
                        CHECK_NEAR(out[i], want, 1e-12 * std::max(1.0, std::abs(want)));
                    }
                }
            }
        }
    }
}

static void test_rolling_beta_clean_series_matches_two_pass() {
    // The null case: on ordinary data the shrink test never fires, so the
    // output is the two-pass beta to rounding on every window.
    const int n = 2000, window = 60;
    std::vector<double> x(n), y(n);
    std::uint64_t state = 7;
    for (int i = 0; i < n; ++i) {
        x[i] = 0.01 * pseudo_random(state);
        y[i] = 0.8 * x[i] + 0.002 * pseudo_random(state);
    }
    auto out = sqt::rolling_beta(y.data(), x.data(), n, window);
    for (int i = window - 1; i < n; ++i) {
        const double want = two_pass_beta(y, x, i, window);
        CHECK(std::abs(out[i] - want) <= 1e-12 * std::abs(want));
    }
}

// ── rolling_beta: what an output hash can promise across ISA paths ──────────
//
// A decision record hashes a tool's output bit for bit, and the trail's
// stated contract is that the hash reproduces only on the same native build
// and the same instruction-set path; across paths the outputs agree to
// twelve significant digits. Both halves are measured here on return-scale
// data rather than assumed: the AVX2+FMA reduction accumulates in four
// lanes and fuses each multiply-add, so its sums round differently from the
// scalar loop's, and that difference reaches the betas.

static bool same_bits(double a, double b) {
    std::uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof ua);
    std::memcpy(&ub, &b, sizeof ub);
    return ua == ub;
}

static void test_rolling_beta_isa_paths_agree_to_twelve_significant_digits() {
    sqt::reset_isa_features_override_for_testing();
    const bool real_avx2 = sqt::detect_isa_features().avx2;
    int differing_total = 0;
    for (int window : {20, 60, 252}) {
        const int n = 2520;  // ten years of daily bars
        std::vector<double> x(n), y(n);
        std::uint64_t state = 4242 + static_cast<std::uint64_t>(window);
        for (int i = 0; i < n; ++i) {
            x[i] = 0.01 * pseudo_random(state);
            y[i] = 0.0002 + 1.1 * x[i] + 0.01 * pseudo_random(state);
        }

        sqt::reset_isa_features_override_for_testing();
        auto dispatched = sqt::rolling_beta(y.data(), x.data(), n, window);
        sqt::force_isa_features_for_testing({false, false});
        auto scalar = sqt::rolling_beta(y.data(), x.data(), n, window);
        sqt::reset_isa_features_override_for_testing();

        int differing = 0, rounded_apart = 0;
        double worst = 0.0;
        for (int i = window - 1; i < n; ++i) {
            CHECK_NOT_NAN(scalar[i]);
            if (same_bits(dispatched[i], scalar[i])) continue;
            ++differing;
            const double rel = std::abs(dispatched[i] - scalar[i]) / std::abs(scalar[i]);
            worst = std::max(worst, rel);
            // Twelve significant digits as a tolerance: half a unit in the
            // twelfth digit is at least 5e-13 of the value.
            CHECK(rel <= 5e-13);
            // ...and as the audit trail's rounded hash sees it: both values
            // printed to twelve significant digits.
            char a[32], b[32];
            std::snprintf(a, sizeof a, "%.11e", dispatched[i]);
            std::snprintf(b, sizeof b, "%.11e", scalar[i]);
            if (std::strcmp(a, b) != 0) ++rounded_apart;
        }
        differing_total += differing;
        std::printf("  rolling_beta window=%d: %d of %d betas differ in their last bits "
                    "between the dispatched (%s) and scalar paths; worst relative "
                    "difference %.3g; %d round apart at twelve significant digits\n",
                    window, differing, n - window + 1,
                    real_avx2 ? "avx2+fma" : "scalar", worst, rounded_apart);
    }
    // On an AVX2 machine the two paths are different arithmetic, and the
    // contract says so; if they ever became bit-identical, the contract and
    // the documentation behind it would be describing a difference that is
    // no longer there. Without AVX2 both runs take the scalar path.
    if (real_avx2) {
        CHECK(differing_total > 0);
    } else {
        CHECK(differing_total == 0);
    }
}

// ── The fused fixed-size QR against qr::lstsq, bit for bit ─────────────────

static bool same_doubles(const double* a, const double* b, std::size_t n) {
    return n == 0 || std::memcmp(a, b, n * sizeof(double)) == 0;
}

static void test_rolling_beta_restarts_at_each_clean_run() {
    // Overlapping gaps in different legs must restart the refresh cycle
    // on the first clean window, even if only one result fits before a gap.
    constexpr int width = 13;
    std::vector<double> x(255), y(255);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = 1e8 + std::cos(0.13 * i);
        y[i] = 1e9 + std::sin(0.31 * i);
    }
    x[0] = x[28] = x[30] = std::numeric_limits<double>::infinity();
    y[14] = y[29] = y[130] = std::numeric_limits<double>::quiet_NaN();
    const auto got = sqt::rolling_beta(y.data(), x.data(), x.size(), width);
    for (std::size_t i : {0, 14, 28, 29, 30, 130}) CHECK(std::isnan(got[i]));
    for (std::size_t start : {1, 15, 31, 131}) {
        const std::size_t len = start < 31 ? width : (start == 31 ? 99 : 124);
        const auto expected = sqt::rolling_beta(y.data() + start, x.data() + start, len, width);
        CHECK(std::isfinite(expected[width - 1]));
        CHECK(same_doubles(got.data() + start, expected.data(), len));
    }
}

// Designs that reach every branch of the factorization: well conditioned,
// a duplicated column (rank-deficient), an all-zero column (normx == 0 and an
// unscaled column), a column at 1e-9 scale beside unit ones, signed zeros,
// a NaN, and T equal to K (no RSS rows).
static void fill_design(std::vector<double>& A, std::vector<double>& b, int T, int K,
                        int kind, std::uint64_t& state) {
    A.assign(static_cast<std::size_t>(T) * K, 0.0);
    b.assign(static_cast<std::size_t>(T), 0.0);
    for (int i = 0; i < T; ++i) {
        for (int j = 0; j < K; ++j) A[i * K + j] = pseudo_random(state);
        b[i] = pseudo_random(state);
    }
    if (kind == 1 && K > 1) for (int i = 0; i < T; ++i) A[i * K + K - 1] = A[i * K];
    if (kind == 2) for (int i = 0; i < T; ++i) A[i * K + (K - 1) / 2] = (i % 2) ? 0.0 : -0.0;
    if (kind == 3) for (int i = 0; i < T; ++i) A[i * K] *= 1e-9;
    if (kind == 4) A[(T / 2) * K + K / 2] = std::numeric_limits<double>::quiet_NaN();
    if (kind == 5) b[T - 1] = std::numeric_limits<double>::quiet_NaN();
}

template <int K>
static void check_lstsq_small_matches_lstsq() {
    std::uint64_t state = 7000 + K;
    for (int kind = 0; kind < 6; ++kind) {
        for (const int T : {K, K + 1, K + 2, 17, 60, 253}) {
            if (T < K) continue;
            std::vector<double> A, b;
            fill_design(A, b, T, K, kind, state);
            std::vector<double> A2 = A, b2 = b;

            std::vector<int> perm(K), perm2(K);
            const auto ref = sqt::qr::lstsq(A.data(), b.data(), T, K, perm.data());

            std::vector<double> v(static_cast<std::size_t>(T));
            std::vector<double> beta(K, -7.0);
            const bool full = sqt::qr::lstsq_small<K>(A2.data(), b2.data(), T, perm2.data(),
                                                      v.data(), beta.data());
            CHECK(full == ref.full_rank);
            // Same factorization, same transformed response, same pivots.
            CHECK(same_doubles(A.data(), A2.data(), A.size()));
            CHECK(same_doubles(b.data(), b2.data(), b.size()));
            CHECK(perm == perm2);
            if (full) CHECK(same_doubles(beta.data(), ref.beta.data(), K));
            else      for (int j = 0; j < K; ++j) CHECK(beta[j] == -7.0);  // untouched
        }
    }
}

static void test_lstsq_small_matches_lstsq_bit_for_bit() {
    check_lstsq_small_matches_lstsq<1>();
    check_lstsq_small_matches_lstsq<2>();
    check_lstsq_small_matches_lstsq<3>();
    check_lstsq_small_matches_lstsq<4>();
    check_lstsq_small_matches_lstsq<5>();
    check_lstsq_small_matches_lstsq<6>();
    check_lstsq_small_matches_lstsq<7>();
    check_lstsq_small_matches_lstsq<8>();
}

// Every column count the kernel dispatches (intercept + 1..7 factors, the
// fixed-size solve) and two past it (the general one), against a plain loop
// over qr::lstsq. Enough windows that the region goes parallel where the
// build has OpenMP.
static void test_rolling_factor_loadings_matches_per_window_lstsq() {
    for (const int k : {1, 2, 3, 4, 5, 6, 7, 8, 9}) {
        const int p = k + 1, window = 3 * p + 20, n = 900;
        std::uint64_t state = 31 + k;
        std::vector<double> y(n), F(static_cast<std::size_t>(n) * k);
        for (int i = 0; i < n; ++i) {
            for (int c = 0; c < k; ++c) F[i * k + c] = pseudo_random(state) * 0.01;
            y[i] = pseudo_random(state) * 0.01;
        }
        // A duplicated factor, a zero factor, a NaN and a tiny factor, each in
        // its own stretch of bars.
        if (k > 1) for (int i = 100; i < 200; ++i) F[i * k + 1] = F[i * k];
        for (int i = 300; i < 380; ++i) F[i * k + k - 1] = 0.0;
        F[500 * k] = std::numeric_limits<double>::quiet_NaN();
        for (int i = 600; i < 700; ++i) F[i * k] *= 1e-8;

        const auto got = sqt::rolling_factor_loadings(y.data(), F.data(), n, k, window);

        std::vector<double> want(static_cast<std::size_t>(n) * p,
                                 std::numeric_limits<double>::quiet_NaN());
        std::vector<double> A(static_cast<std::size_t>(window) * p), b(window);
        std::vector<int> perm(p);
        for (int i = window - 1; i < n; ++i) {
            for (int r = 0; r < window; ++r) {
                const int t = i - window + 1 + r;
                A[r * p] = 1.0;
                for (int c = 0; c < k; ++c) A[r * p + c + 1] = F[t * k + c];
                b[r] = y[t];
            }
            const auto sol = sqt::qr::lstsq(A.data(), b.data(), window, p, perm.data());
            if (sol.full_rank)
                for (int j = 0; j < p; ++j) want[i * p + j] = sol.beta[j];
        }
        const bool same = same_doubles(got.data(), want.data(), want.size());
        if (!same) std::fprintf(stderr, "  rolling_factor_loadings bits differ at k=%d\n", k);
        CHECK(same);
    }
}

int main() {
    test_nan_prefix_and_shape();
    test_single_factor_recovers_known_coefficients();
    test_matches_independent_reference_multi_factor();
    test_singular_window_produces_nan();
    test_large_magnitude_recovers_known_coefficients();
    test_singular_window_at_large_magnitude_produces_nan();
    test_window_larger_than_n_all_nan();
    test_underdetermined_window_all_nan();
    test_lstsq_small_matches_lstsq_bit_for_bit();
    test_rolling_factor_loadings_matches_per_window_lstsq();
    test_rolling_beta_recovers_known_slope();
    test_rolling_beta_restarts_at_each_clean_run();
    test_rolling_beta_nan_prefix();
    test_isa_rejects_inconsistent_cpu_and_os_masks();
    test_isa_overrides_only_remove_supported_features();
    test_rolling_beta_avx2_matches_scalar_tolerance();
    test_rolling_beta_forced_scalar_path_correct();
    test_rolling_beta_finite_outlier_leaving_the_window();
    test_rolling_beta_bad_bar_is_nan_for_exactly_its_windows();
    test_rolling_beta_clean_series_matches_two_pass();
    test_rolling_beta_isa_paths_agree_to_twelve_significant_digits();

    std::printf("\n%d / %d tests passed.\n",
                g_tests_run - g_tests_failed, g_tests_run);
    return g_tests_failed > 0 ? 1 : 0;
}
