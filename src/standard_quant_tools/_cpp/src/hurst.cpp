#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/hurst.hpp"

#include "sqt/numerics.hpp"
#include "sqt/omp_policy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

// Four doubles fit a YMM register on AVX targets. Keep the SSE2 and
// plain-double implementations for baseline builds and parity tests.
#if defined(__AVX__) && !defined(SQT_PORTABLE_QUAD)
#define SQT_HURST_AVX_QUAD 1
#include <immintrin.h>
#elif (defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || \
       (defined(_M_IX86_FP) && _M_IX86_FP >= 2)) && !defined(SQT_PORTABLE_QUAD)
#define SQT_HURST_SSE2_QUAD 1
#include <emmintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sqt {

// ── Helpers ──────────────────────────────────────────────────────────────────

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

std::string classify(double h) {
    if (h > 0.55) return "trending";
    if (h < 0.45) return "mean_reverting";
    return "random_walk";
}

}  // namespace


// ── Utility functions ─────────────────────────────────────────────────────────

std::vector<int> log_sizes(int min_w, int max_w, int n_points) {
    std::unordered_set<int> seen;
    std::vector<int>        sizes;

    const double log_min = std::log10(static_cast<double>(min_w));
    const double log_max = std::log10(static_cast<double>(max_w));

    for (int i = 0; i < n_points; ++i) {
        const double t  = (n_points > 1) ? static_cast<double>(i) / (n_points - 1) : 0.0;
        const int    sz = static_cast<int>(std::pow(10.0, log_min + t * (log_max - log_min)));
        if (sz >= min_w && sz <= max_w && seen.insert(sz).second) {
            sizes.push_back(sz);
        }
    }
    std::sort(sizes.begin(), sizes.end());
    return sizes;
}


std::pair<double, double> ols_slope_r2(
    const std::vector<double>& x,
    const std::vector<double>& y)
{
    const int m = static_cast<int>(x.size());
    if (m < 2) return {kNaN, kNaN};

    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int i = 0; i < m; ++i) {
        sx  += x[i];
        sy  += y[i];
        sxx += x[i] * x[i];
        sxy += x[i] * y[i];
    }

    // NaN (not {0.0, 0.0}) for a degenerate fit: a slope of exactly 0.0 is a
    // legitimate Hurst value that classify() labels "mean_reverting", so
    // returning it as the failure sentinel silently mislabeled an
    // unfittable series as a confidently mean-reverting one. hurst_exponent()
    // already guards on isnan(h) and maps it to the "unknown" regime.
    // Relative-epsilon threshold, scaled to the denominator's own magnitude,
    // for the same reason as rolling_beta_into's matching fix.
    const double denom = m * sxx - sx * sx;
    if (numerics::is_negligible_pivot(denom, static_cast<double>(m) * sxx))
        return {kNaN, kNaN};

    const double slope     = (m * sxy - sx * sy) / denom;
    const double intercept = (sy - slope * sx) / m;

    const double y_mean = sy / m;
    double ss_res = 0.0, ss_tot = 0.0;
    for (int i = 0; i < m; ++i) {
        const double residual = y[i] - (intercept + slope * x[i]);
        ss_res += residual * residual;
        const double dev = y[i] - y_mean;
        ss_tot += dev * dev;
    }
    // ss_tot is a sum of squares, so the only meaningful question is whether
    // it is negligible relative to its own scale -- same relative-epsilon
    // convention as the pivot test above.
    const double r2 =
        numerics::is_negligible_pivot(ss_tot, ss_tot) ? 0.0 : 1.0 - ss_res / ss_tot;

    return {slope, r2};
}


// ── DFA-1 ─────────────────────────────────────────────────────────────────────

namespace {

// Shared implementation behind both the public dfa() and the internal
// scratch-based rolling_hurst_into() fast path. `y_scratch`, if non-null, is
// a caller-owned buffer reused across many calls (one per rolling window)
// instead of a fresh `std::vector<double> y(n)` allocation every call;
// passing nullptr reproduces dfa()'s original always-allocate-locally
// behavior exactly, so dfa() itself (public, standalone-tested) stays
// byte-identical in every way that matters -- same code path, just an extra
// indirection through a pointer that's always null on that path.
std::pair<std::vector<double>, std::vector<double>>
dfa_impl(const double* arr, std::size_t n, int min_w, int max_w, int n_points,
          std::vector<double>* y_scratch)
{
    // Step 1: mean-centred cumulative sum
    double mean = 0.0;
    for (std::size_t i = 0; i < n; ++i) mean += arr[i];
    mean /= static_cast<double>(n);

    std::vector<double> local_y;
    std::vector<double>& y = y_scratch ? *y_scratch : local_y;
    y.resize(n);
    double cs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        cs  += arr[i] - mean;
        y[i] = cs;
    }

    const auto sizes = log_sizes(min_w, max_w, n_points);
    std::vector<double> flucts, valid_sizes;

    for (const int sz : sizes) {
        // n_chunks is n/sz, which can exceed INT_MAX for a large series
        // even though sz itself (a window size) fits comfortably in int --
        // compute and iterate it in size_t space rather than narrowing n
        // first, which would silently wrap for n > INT_MAX.
        const std::size_t sz_sz    = static_cast<std::size_t>(sz);
        const std::size_t n_chunks = n / sz_sz;
        if (n_chunks < 2) continue;   // need ≥ 2 chunks for a meaningful fit

        // Precompute x-statistics (same for every chunk of size sz)
        const double x_mean = (sz - 1) * 0.5;
        double x_var = 0.0;
        for (int j = 0; j < sz; ++j) {
            const double d = j - x_mean;
            x_var += d * d;
        }
        x_var /= sz;  // mean of squared deviations, matching numpy's .mean()

        double rms_acc = 0.0;
        for (std::size_t chunk = 0; chunk < n_chunks; ++chunk) {
            const double* seg      = y.data() + chunk * sz_sz;
            double        seg_mean = 0.0;
            for (int j = 0; j < sz; ++j) seg_mean += seg[j];
            seg_mean /= sz;

            // Analytic linear-detrend coefficients
            // b = mean((x-x_mean)*(seg-seg_mean)) / x_var
            //   = [sum_j (j-x_mean)*(seg_j-seg_mean) / sz] / x_var
            double cross = 0.0;
            for (int j = 0; j < sz; ++j)
                cross += (j - x_mean) * (seg[j] - seg_mean);
            const double b = (x_var > 0.0) ? cross / (sz * x_var) : 0.0;
            const double a = seg_mean - b * x_mean;

            // RMS of residuals for this chunk (matches (residuals**2).mean())
            double rms = 0.0;
            for (int j = 0; j < sz; ++j) {
                const double r = seg[j] - (a + b * j);
                rms += r * r;
            }
            rms_acc += rms / sz;
        }

        flucts.push_back(std::sqrt(rms_acc / static_cast<double>(n_chunks)));
        valid_sizes.push_back(static_cast<double>(sz));
    }

    return {valid_sizes, flucts};
}

}  // namespace

std::pair<std::vector<double>, std::vector<double>>
dfa(const double* arr, std::size_t n, int min_w, int max_w, int n_points) {
    return dfa_impl(arr, n, min_w, max_w, n_points, nullptr);
}


// ── R/S analysis ──────────────────────────────────────────────────────────────

std::pair<std::vector<double>, std::vector<double>>
rs_analysis(const double* arr, std::size_t n, int min_w, int max_w, int n_points) {
    const auto sizes = log_sizes(min_w, max_w, n_points);
    std::vector<double> rs_vals, valid_sizes;

    for (const int sz : sizes) {
        // See dfa_impl()'s matching comment: n_chunks = n/sz can exceed
        // INT_MAX for a large series even though sz itself fits in int.
        const std::size_t sz_sz    = static_cast<std::size_t>(sz);
        const std::size_t n_chunks = n / sz_sz;
        if (n_chunks < 1) continue;

        double      rs_acc = 0.0;
        std::size_t count  = 0;

        for (std::size_t chunk = 0; chunk < n_chunks; ++chunk) {
            const double* c    = arr + chunk * sz_sz;
            double        mean = 0.0;
            for (int j = 0; j < sz; ++j) mean += c[j];
            mean /= sz;

            // Range of cumulative mean-adjusted deviations
            // +/-infinity, not 1e300. The old sentinels were a magic
            // constant chosen to be "big enough", which is a claim about the
            // caller's data rather than about arithmetic; an infinity is
            // correct for every input by construction.
            double cs = 0.0;
            double R_max = -std::numeric_limits<double>::infinity();
            double R_min =  std::numeric_limits<double>::infinity();
            // Variance (ddof=1 to match numpy chunk.std(ddof=1))
            double var = 0.0;
            for (int j = 0; j < sz; ++j) {
                cs += c[j] - mean;
                if (cs > R_max) R_max = cs;
                if (cs < R_min) R_min = cs;
                const double d = c[j] - mean;
                var += d * d;
            }
            const double R = R_max - R_min;
            const double S = (sz > 1) ? std::sqrt(var / (sz - 1)) : 0.0;

            if (S > 0.0) {
                rs_acc += R / S;
                ++count;
            }
        }

        if (count > 0) {
            rs_vals.push_back(rs_acc / static_cast<double>(count));
            valid_sizes.push_back(static_cast<double>(sz));
        }
    }

    return {valid_sizes, rs_vals};
}


// ── hurst_exponent ────────────────────────────────────────────────────────────

HurstResult hurst_exponent(
    const double*      arr,
    std::size_t        n,
    const std::string& method,
    int                min_window,
    int                max_window)
{
    const HurstResult nan_result{kNaN, "unknown", kNaN, method, n};

    // Anything other than exactly "dfa"/"rs" used to fall through the
    // if/else below straight to R/S -- silently substituting a different
    // (and, per the header's own doc comment, upward-biased-for-short-series)
    // estimator for a caller's typo'd or invalid method string, rather than
    // honoring the documented "dfa" or "rs" contract. Reject explicitly.
    if (method != "dfa" && method != "rs")
        throw std::invalid_argument(
            "hurst_exponent: method must be exactly \"dfa\" or \"rs\", got \"" +
            method + "\"");

    // min_window <= 0 would otherwise reach log10() in log_sizes() with a
    // non-positive argument (NaN, not a crash, but relying on that NaN to
    // propagate cleanly through every downstream branch is fragile) —
    // reject explicitly instead.
    if (min_window <= 0) return nan_result;

    // Auto-select max window: n/4 for DFA (less biased), n/2 for R/S.
    // Computed in size_t space (n can exceed INT_MAX for a large series)
    // and only narrowed to int -- window sizes are int throughout this
    // file's public API -- via a checked cast that fails loud instead of
    // silently wrapping if a series is so large the auto-selected window
    // itself wouldn't fit in an int.
    const std::size_t max_w_auto_sz = (method == "dfa") ? (n / 4) : (n / 2);
    const int max_w_auto = numerics::checked_narrow_to_int(
        max_w_auto_sz, "hurst_exponent: auto-selected max_window");
    const int max_w = (max_window <= 0)
        ? max_w_auto
        : std::min(max_window, max_w_auto);

    // Need at least 4 min-windows of data. Compared in size_t space (not
    // narrowing n to int first) and with min_window*4 computed in size_t
    // space too, since min_window is caller-supplied and could itself be
    // large enough for an int*int multiplication to overflow.
    if (n < static_cast<std::size_t>(min_window) * 4 || min_window >= max_w)
        return nan_result;

    std::vector<double> sizes, values;
    if (method == "dfa") {
        auto [s, v] = dfa(arr, n, min_window, max_w);
        sizes  = std::move(s);
        values = std::move(v);
    } else {
        auto [s, v] = rs_analysis(arr, n, min_window, max_w);
        sizes  = std::move(s);
        values = std::move(v);
    }

    // Need ≥ 3 points for a meaningful log-log fit
    if (sizes.size() < 3) return nan_result;

    // All fluctuations/RS values must be positive for log
    for (const double v : values)
        if (v <= 0.0) return nan_result;

    std::vector<double> log_s(sizes.size()), log_v(values.size());
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        log_s[i] = std::log(sizes[i]);
        log_v[i] = std::log(values[i]);
    }

    auto [h, r2] = ols_slope_r2(log_s, log_v);

    // std::clamp's behavior is unspecified if the value being clamped is
    // NaN (the standard requires v/lo/hi to be well-ordered by <, which NaN
    // never is) -- guard explicitly rather than relying on clamp+classify's
    // string-threshold comparisons (all false for NaN) to silently fall
    // through to a plausible-looking but wrong regime label.
    if (std::isnan(h)) return nan_result;

    h = std::clamp(h, 0.0, 1.5);

    return {h, classify(h), r2, method, n};
}

namespace {

// ── Rolling windows ──────────────────────────────────────────────────────────
//
// Every window of one rolling_hurst call has the same length, so everything
// hurst_exponent() decides from (n, min_window) alone is decided once per
// call here rather than once per window: the auto max window, the box sizes
// log_sizes yields (an unordered_set, 20 pow calls and a sort -- about 1.9 us,
// half of a 200-bar DFA window), which of them leave DFA its two chunks, and
// the log of each size. A window then does only the arithmetic on its data,
// into per-thread buffers, and returns a double instead of a HurstResult
// with two strings.
struct RollingHurstPlan {
    std::vector<int>    sizes;   // box sizes, ascending
    std::vector<double> log_s;   // std::log of each, as hurst_exponent takes it
    bool                all_nan = false;  // no window can produce a fit
};

// hurst_exponent()'s guards for a window of `win` bars with max_window auto,
// in the same order, and its size list.
RollingHurstPlan make_plan(std::size_t win, bool dfa, int min_window) {
    RollingHurstPlan plan;
    // The narrowing was checked by the caller, before the parallel region.
    const int max_w = static_cast<int>(dfa ? win / 4 : win / 2);
    if (min_window <= 0 || win < static_cast<std::size_t>(min_window) * 4 ||
        min_window >= max_w) {
        plan.all_nan = true;
        return plan;
    }
    for (const int sz : log_sizes(min_window, max_w, /*n_points=*/20)) {
        // DFA needs two chunks of a size; R/S one, which max_w = win/2
        // always leaves.
        if (win / static_cast<std::size_t>(sz) >= (dfa ? 2u : 1u))
            plan.sizes.push_back(sz);
    }
    // Fewer than 3 sizes is NaN for every window. R/S can lose a size per
    // window as well (a chunk with no spread), so it checks again below.
    if (plan.sizes.size() < 3) {
        plan.all_nan = true;
        return plan;
    }
    for (const int sz : plan.sizes) plan.log_s.push_back(std::log(static_cast<double>(sz)));
    return plan;
}

// Per-thread buffers, reused by every window the thread computes.
struct RollingHurstScratch {
    std::vector<double>        y;        // one window's integrated series
    std::vector<double>        quad_y;   // four windows' integrated series, interleaved
    std::vector<double>        values;   // fluctuation or R/S value per size, per lane
    std::vector<unsigned char> has_value;
    std::vector<double>        log_s, log_v;
};

// hurst_exponent()'s tail: every value positive, the log-log fit, the clamp.
// `values` is overwritten with its logs.
double fit_hurst(const std::vector<double>& log_s, std::vector<double>& values) {
    for (const double v : values)
        if (v <= 0.0) return kNaN;
    for (double& v : values) v = std::log(v);
    const double h = ols_slope_r2(log_s, values).first;
    // std::clamp's behaviour is unspecified for NaN; see hurst_exponent.
    if (std::isnan(h)) return kNaN;
    return std::clamp(h, 0.0, 1.5);
}

// R/S keeps a size only where some chunk had spread, so its fit runs over
// the subset of sizes that did, in size order.
double fit_hurst_subset(const RollingHurstPlan& plan, const double* values,
                        const unsigned char* has_value, RollingHurstScratch& s) {
    s.log_s.clear();
    s.log_v.clear();
    for (std::size_t i = 0; i < plan.sizes.size(); ++i) {
        if (has_value[i]) {
            s.log_s.push_back(plan.log_s[i]);
            s.log_v.push_back(values[i]);
        }
    }
    if (s.log_s.size() < 3) return kNaN;
    return fit_hurst(s.log_s, s.log_v);
}

// The negative-SSE decision for one DFA chunk.
//
// sse is mathematically the sum of squared OLS residuals for the chunk --
// guaranteed >= 0 -- but the sufficient-statistics form below (unlike
// dfa_impl's deviation-from-mean form) can drift slightly negative under
// floating-point cancellation for an ill-conditioned chunk. It is clamped to
// 0 only when the negative magnitude is negligible relative to Syy (the
// dominant raw term feeding the subtraction), numerics::is_negligible_pivot's
// pure-ratio convention; otherwise it is not noise and must surface as a real
// bug. The local `1.0e-9 * max(|Syy|, 1.0)` this replaced silently turned the
// relative test into an absolute one below unit scale (numerics.hpp explains
// why that floor is wrong).
//
// A NON-FINITE sse is passed through as data, not reported as a bug: a NaN or
// Inf bar propagates into Syy/Sy/S_jy and makes raw_sse NaN, which is neither
// >= 0 nor smaller than any tolerance, so it used to fall straight through to
// the error flag -- rolling_hurst(method="dfa") raised on a series with one
// NaN while hurst_exponent() on the same series returned
// {hurst: NaN, regime: "unknown"} and rolling_hurst(method="rs") returned NaN.
// The NaN now flows into the fit, which yields NaN.
//
// Reported through `sse_error` rather than thrown: this runs inside
// rolling_hurst_into's OpenMP region, where an escaping exception is
// undefined behaviour. The caller converts the flag back into an exception
// outside the region.
inline double checked_sse(double raw_sse, double Syy, bool& sse_error) {
    if (raw_sse >= 0.0 || !std::isfinite(raw_sse)) return raw_sse;
    if (numerics::is_negligible_pivot(raw_sse, Syy, 1.0e-9)) return 0.0;
    sse_error = true;
    return 0.0;
}

// One DFA window, in one pass per chunk.
//
// The public dfa() keeps the original three passes per chunk (mean, cross
// term, residuals). Two identities, both exact at the OLS optimum, collapse
// them to one pass accumulating Sy, Syy and S_jy:
//
//   cross = sum_j (j-x_mean)*(y_j-seg_mean) = S_jy - x_mean*Sy
//           [sum_j (j-x_mean) == 0 on the integer grid 0..sz-1]
//   SSE   = sum_j (y_j - (a+b*j))^2 = Syy - a*Sy - b*S_jy
//           [the residuals of a least-squares fit sum to 0 and are
//            orthogonal to j]
//
// and x_var takes its closed form (sz^2-1)/12, the population variance of
// 0..sz-1. This is a floating-point reassociation of dfa_impl, NOT
// bit-identical to it; tests/cpp/test_hurst.cpp holds the two together by
// tolerance, ill-conditioned inputs included.
double dfa_window(const double* arr, std::size_t n, const RollingHurstPlan& plan,
                  RollingHurstScratch& s, bool& sse_error)
{
    double mean = 0.0;
    for (std::size_t i = 0; i < n; ++i) mean += arr[i];
    mean /= static_cast<double>(n);

    std::vector<double>& y = s.y;
    y.resize(n);
    double cs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        cs  += arr[i] - mean;
        y[i] = cs;
    }

    const std::size_t m = plan.sizes.size();
    s.values.resize(m);
    for (std::size_t si = 0; si < m; ++si) {
        const int sz = plan.sizes[si];
        // n_chunks = n/sz can exceed INT_MAX for a large series even though
        // sz itself fits in int, so it stays in size_t.
        const std::size_t sz_sz    = static_cast<std::size_t>(sz);
        const std::size_t n_chunks = n / sz_sz;
        const double x_mean = (sz - 1) * 0.5;
        const double x_var  = (static_cast<double>(sz) * sz - 1.0) / 12.0;

        double rms_acc = 0.0;
        for (std::size_t chunk = 0; chunk < n_chunks; ++chunk) {
            const double* seg = y.data() + chunk * sz_sz;
            double Sy = 0.0, Syy = 0.0, S_jy = 0.0;
            for (int j = 0; j < sz; ++j) {
                const double yj = seg[j];
                Sy   += yj;
                Syy  += yj * yj;
                S_jy += j * yj;
            }
            const double seg_mean = Sy / sz;
            const double cross = S_jy - x_mean * Sy;
            const double b = (x_var > 0.0) ? cross / (sz * x_var) : 0.0;
            const double a = seg_mean - b * x_mean;
            const double raw_sse = Syy - a * Sy - b * S_jy;
            rms_acc += checked_sse(raw_sse, Syy, sse_error) / sz;
        }
        s.values[si] = std::sqrt(rms_acc / static_cast<double>(n_chunks));
    }
    return fit_hurst(plan.log_s, s.values);
}

// One R/S window, rs_analysis's arithmetic.
double rs_window(const double* arr, std::size_t n, const RollingHurstPlan& plan,
                 RollingHurstScratch& s)
{
    const std::size_t m = plan.sizes.size();
    s.values.resize(m);
    s.has_value.resize(m);
    for (std::size_t si = 0; si < m; ++si) {
        const int sz = plan.sizes[si];
        const std::size_t sz_sz    = static_cast<std::size_t>(sz);
        const std::size_t n_chunks = n / sz_sz;

        double      rs_acc = 0.0;
        std::size_t count  = 0;
        for (std::size_t chunk = 0; chunk < n_chunks; ++chunk) {
            const double* c    = arr + chunk * sz_sz;
            double        mean = 0.0;
            for (int j = 0; j < sz; ++j) mean += c[j];
            mean /= sz;

            double cs = 0.0;
            double R_max = -std::numeric_limits<double>::infinity();
            double R_min =  std::numeric_limits<double>::infinity();
            double var = 0.0;
            for (int j = 0; j < sz; ++j) {
                cs += c[j] - mean;
                if (cs > R_max) R_max = cs;
                if (cs < R_min) R_min = cs;
                const double d = c[j] - mean;
                var += d * d;
            }
            const double R = R_max - R_min;
            const double S = (sz > 1) ? std::sqrt(var / (sz - 1)) : 0.0;
            if (S > 0.0) {
                rs_acc += R / S;
                ++count;
            }
        }
        s.has_value[si] = count > 0 ? 1u : 0u;
        s.values[si] = count > 0 ? rs_acc / static_cast<double>(count) : 0.0;
    }
    return fit_hurst_subset(plan, s.values.data(), s.has_value.data(), s);
}

// ── Four adjacent windows at once ────────────────────────────────────────────
//
// With step 1, windows s..s+3 start one bar apart, so bar i of all four is
// four consecutive doubles. Each lane of a Quad below is one window, and runs
// exactly dfa_window's or rs_window's sequence of operations on it: the same
// sums in the same order from the same 0.0, the same products, quotients and
// square roots, each correctly rounded and none contracted. The results are
// therefore the same doubles a window computed alone would give.
//
// What four lanes buy is independence. A single window's Sy/Syy/S_jy (or
// mean/cs/var) are serial add chains, bound by add latency; four windows
// side by side carry four chains in a single YMM register, or two XMM
// registers on a baseline x86-64 target. Both keep the same operand order
// for min and max, including signed zero and unordered comparisons.
#ifdef SQT_HURST_AVX_QUAD
using Quad = __m256d;
inline Quad q_set1(double x) { return _mm256_set1_pd(x); }
inline Quad q_load(const double* p) { return _mm256_loadu_pd(p); }
inline void q_store(double* p, Quad a) { _mm256_storeu_pd(p, a); }
inline Quad q_add(Quad a, Quad b) { return _mm256_add_pd(a, b); }
inline Quad q_sub(Quad a, Quad b) { return _mm256_sub_pd(a, b); }
inline Quad q_mul(Quad a, Quad b) { return _mm256_mul_pd(a, b); }
inline Quad q_div(Quad a, Quad b) { return _mm256_div_pd(a, b); }
inline Quad q_sqrt(Quad a) { return _mm256_sqrt_pd(a); }
inline Quad q_raise(Quad c, Quad r) { return _mm256_max_pd(c, r); }
inline Quad q_lower(Quad c, Quad r) { return _mm256_min_pd(c, r); }
inline int q_add_ratio_where_positive(Quad& acc, Quad R, Quad S) {
    const Quad valid = _mm256_cmp_pd(S, _mm256_setzero_pd(), _CMP_GT_OQ);
    const Quad next = q_add(acc, q_div(R, S));
    acc = _mm256_blendv_pd(acc, next, valid);
    return _mm256_movemask_pd(valid);
}
#elif defined(SQT_HURST_SSE2_QUAD)
struct Quad { __m128d lo, hi; };
inline Quad q_set1(double x) { const __m128d v = _mm_set1_pd(x); return {v, v}; }
inline Quad q_load(const double* p) { return {_mm_loadu_pd(p), _mm_loadu_pd(p + 2)}; }
inline void q_store(double* p, Quad a) { _mm_storeu_pd(p, a.lo); _mm_storeu_pd(p + 2, a.hi); }
inline Quad q_add(Quad a, Quad b) { return {_mm_add_pd(a.lo, b.lo), _mm_add_pd(a.hi, b.hi)}; }
inline Quad q_sub(Quad a, Quad b) { return {_mm_sub_pd(a.lo, b.lo), _mm_sub_pd(a.hi, b.hi)}; }
inline Quad q_mul(Quad a, Quad b) { return {_mm_mul_pd(a.lo, b.lo), _mm_mul_pd(a.hi, b.hi)}; }
inline Quad q_div(Quad a, Quad b) { return {_mm_div_pd(a.lo, b.lo), _mm_div_pd(a.hi, b.hi)}; }
inline Quad q_sqrt(Quad a) { return {_mm_sqrt_pd(a.lo), _mm_sqrt_pd(a.hi)}; }
// `if (c > r) r = c`. maxpd returns its SECOND operand unless the first is
// strictly greater -- so for a NaN c, and for c == r (signed zeros too), it
// keeps r, exactly as the branch does. minpd likewise for `if (c < r) r = c`.
inline Quad q_raise(Quad c, Quad r) { return {_mm_max_pd(c.lo, r.lo), _mm_max_pd(c.hi, r.hi)}; }
inline Quad q_lower(Quad c, Quad r) { return {_mm_min_pd(c.lo, r.lo), _mm_min_pd(c.hi, r.hi)}; }
// `if (S > 0) { acc += R / S; ++count; }` per lane. The quotient is formed
// in every lane and kept only where S > 0 (a NaN S compares false, as in the
// branch); bit l of the return is lane l's condition.
inline int q_add_ratio_where_positive(Quad& acc, Quad R, Quad S) {
    const __m128d zero = _mm_setzero_pd();
    const __m128d g_lo = _mm_cmpgt_pd(S.lo, zero), g_hi = _mm_cmpgt_pd(S.hi, zero);
    const __m128d n_lo = _mm_add_pd(acc.lo, _mm_div_pd(R.lo, S.lo));
    const __m128d n_hi = _mm_add_pd(acc.hi, _mm_div_pd(R.hi, S.hi));
    acc.lo = _mm_or_pd(_mm_and_pd(g_lo, n_lo), _mm_andnot_pd(g_lo, acc.lo));
    acc.hi = _mm_or_pd(_mm_and_pd(g_hi, n_hi), _mm_andnot_pd(g_hi, acc.hi));
    return _mm_movemask_pd(g_lo) | (_mm_movemask_pd(g_hi) << 2);
}
#else
// Four named doubles rather than an array. Built for x86 with MSVC (the
// tests do, with SQT_PORTABLE_QUAD), an array member stayed in memory and ran
// 3.5x SLOWER than one window at a time; named members stay in registers and
// ran 1.1-2.7x faster than it, against 2.8-4.6x for the SSE2 lanes.
struct Quad { double a, b, c, d; };
inline Quad q_set1(double x) { return {x, x, x, x}; }
inline Quad q_load(const double* p) { return {p[0], p[1], p[2], p[3]}; }
inline void q_store(double* p, Quad x) { p[0] = x.a; p[1] = x.b; p[2] = x.c; p[3] = x.d; }
inline Quad q_add(Quad x, Quad y) { return {x.a + y.a, x.b + y.b, x.c + y.c, x.d + y.d}; }
inline Quad q_sub(Quad x, Quad y) { return {x.a - y.a, x.b - y.b, x.c - y.c, x.d - y.d}; }
inline Quad q_mul(Quad x, Quad y) { return {x.a * y.a, x.b * y.b, x.c * y.c, x.d * y.d}; }
inline Quad q_div(Quad x, Quad y) { return {x.a / y.a, x.b / y.b, x.c / y.c, x.d / y.d}; }
inline Quad q_sqrt(Quad x) {
    return {std::sqrt(x.a), std::sqrt(x.b), std::sqrt(x.c), std::sqrt(x.d)};
}
inline double raise1(double c, double r) { return (c > r) ? c : r; }
inline double lower1(double c, double r) { return (c < r) ? c : r; }
inline Quad q_raise(Quad c, Quad r) {
    return {raise1(c.a, r.a), raise1(c.b, r.b), raise1(c.c, r.c), raise1(c.d, r.d)};
}
inline Quad q_lower(Quad c, Quad r) {
    return {lower1(c.a, r.a), lower1(c.b, r.b), lower1(c.c, r.c), lower1(c.d, r.d)};
}
inline int add_ratio1(double& acc, double R, double S, int bit) {
    if (!(S > 0.0)) return 0;
    acc += R / S;
    return bit;
}
inline int q_add_ratio_where_positive(Quad& acc, Quad R, Quad S) {
    return add_ratio1(acc.a, R.a, S.a, 1) | add_ratio1(acc.b, R.b, S.b, 2) |
           add_ratio1(acc.c, R.c, S.c, 4) | add_ratio1(acc.d, R.d, S.d, 8);
}
#endif

// Nonnegative lanes require no cancellation check. Handle an exceptional
// chunk with the same error policy as the scalar window, then resume using
// the packed accumulator. No approximation or reordering across chunks.
inline Quad q_checked_sse(Quad raw, Quad syy, bool& error) {
#ifdef SQT_HURST_AVX_QUAD
    if (!_mm256_movemask_pd(_mm256_cmp_pd(raw, _mm256_setzero_pd(), _CMP_LT_OQ)))
        return raw;
#elif defined(SQT_HURST_SSE2_QUAD)
    const __m128d zero = _mm_setzero_pd();
    if (!_mm_movemask_pd(_mm_or_pd(_mm_cmplt_pd(raw.lo, zero), _mm_cmplt_pd(raw.hi, zero))))
        return raw;
#endif
    double lane[4], total[4];
    q_store(lane, raw);
    q_store(total, syy);
    for (int l = 0; l < 4; ++l)
        lane[l] = checked_sse(lane[l], total[l], error);
    return q_load(lane);
}

// dfa_window for the windows starting at arr, arr+1, arr+2 and arr+3, into
// out[0..3].
void dfa_quad(const double* arr, std::size_t n, const RollingHurstPlan& plan,
              RollingHurstScratch& s, bool& sse_error, double* out)
{
    Quad mean = q_set1(0.0);
    for (std::size_t i = 0; i < n; ++i) mean = q_add(mean, q_load(arr + i));
    mean = q_div(mean, q_set1(static_cast<double>(n)));

    // Integrated series, interleaved: lane l of bar i at quad_y[4*i + l].
    s.quad_y.resize(4 * n);
    double* const y = s.quad_y.data();
    Quad cs = q_set1(0.0);
    for (std::size_t i = 0; i < n; ++i) {
        cs = q_add(cs, q_sub(q_load(arr + i), mean));
        q_store(y + 4 * i, cs);
    }

    const std::size_t m = plan.sizes.size();
    s.values.resize(4 * m);  // lane l's value for size si at [l*m + si]
    for (std::size_t si = 0; si < m; ++si) {
        const int sz = plan.sizes[si];
        const std::size_t sz_sz    = static_cast<std::size_t>(sz);
        const std::size_t n_chunks = n / sz_sz;
        const double x_mean_d = (sz - 1) * 0.5;
        const double x_var    = (static_cast<double>(sz) * sz - 1.0) / 12.0;
        const Quad x_mean = q_set1(x_mean_d);
        const Quad sz_q   = q_set1(static_cast<double>(sz));
        const Quad den    = q_set1(sz * x_var);

        Quad rms_acc = q_set1(0.0);
        for (std::size_t chunk = 0; chunk < n_chunks; ++chunk) {
            const double* seg = y + 4 * chunk * sz_sz;
            Quad Sy = q_set1(0.0), Syy = Sy, S_jy = Sy;
            for (int j = 0; j < sz; ++j) {
                const Quad yj = q_load(seg + 4 * static_cast<std::size_t>(j));
                Sy   = q_add(Sy, yj);
                Syy  = q_add(Syy, q_mul(yj, yj));
                S_jy = q_add(S_jy, q_mul(q_set1(static_cast<double>(j)), yj));
            }
            const Quad seg_mean = q_div(Sy, sz_q);
            const Quad cross = q_sub(S_jy, q_mul(x_mean, Sy));
            const Quad b = (x_var > 0.0) ? q_div(cross, den) : q_set1(0.0);
            const Quad a = q_sub(seg_mean, q_mul(b, x_mean));
            const Quad raw = q_sub(q_sub(Syy, q_mul(a, Sy)), q_mul(b, S_jy));
            rms_acc = q_add(rms_acc, q_div(q_checked_sse(raw, Syy, sse_error), sz_q));
        }
        double rms[4];
        q_store(rms, q_sqrt(q_div(rms_acc, q_set1(static_cast<double>(n_chunks)))));
        for (int l = 0; l < 4; ++l)
            s.values[static_cast<std::size_t>(l) * m + si] = rms[l];
    }

    for (int l = 0; l < 4; ++l) {
        const double* v = s.values.data() + static_cast<std::size_t>(l) * m;
        s.log_v.assign(v, v + m);
        out[l] = fit_hurst(plan.log_s, s.log_v);
    }
}

// rs_window for the windows starting at arr, arr+1, arr+2 and arr+3, into
// out[0..3].
void rs_quad(const double* arr, std::size_t n, const RollingHurstPlan& plan,
             RollingHurstScratch& s, double* out)
{
    const std::size_t m = plan.sizes.size();
    s.values.resize(4 * m);  // lane l's value for size si at [l*m + si]
    s.has_value.resize(4 * m);
    const Quad zero = q_set1(0.0);
    const Quad neg_inf = q_set1(-std::numeric_limits<double>::infinity());
    const Quad pos_inf = q_set1(std::numeric_limits<double>::infinity());
    for (std::size_t si = 0; si < m; ++si) {
        const int sz = plan.sizes[si];
        const std::size_t sz_sz    = static_cast<std::size_t>(sz);
        const std::size_t n_chunks = n / sz_sz;
        const Quad sz_q    = q_set1(static_cast<double>(sz));
        const Quad sz_m1_q = q_set1(static_cast<double>(sz - 1));

        Quad        rs_acc   = zero;
        std::size_t count[4] = {0, 0, 0, 0};
        for (std::size_t chunk = 0; chunk < n_chunks; ++chunk) {
            const double* c = arr + chunk * sz_sz;
            Quad mean = zero;
            for (int j = 0; j < sz; ++j) mean = q_add(mean, q_load(c + j));
            mean = q_div(mean, sz_q);

            Quad cs = zero, R_max = neg_inf, R_min = pos_inf, var = zero;
            for (int j = 0; j < sz; ++j) {
                const Quad d = q_sub(q_load(c + j), mean);
                cs    = q_add(cs, d);
                R_max = q_raise(cs, R_max);
                R_min = q_lower(cs, R_min);
                var   = q_add(var, q_mul(d, d));
            }
            const Quad R = q_sub(R_max, R_min);
            const Quad S = (sz > 1) ? q_sqrt(q_div(var, sz_m1_q)) : zero;
            const int kept = q_add_ratio_where_positive(rs_acc, R, S);
            for (int l = 0; l < 4; ++l) count[l] += static_cast<std::size_t>((kept >> l) & 1);
        }
        double acc[4];
        q_store(acc, rs_acc);
        for (int l = 0; l < 4; ++l) {
            const std::size_t at = static_cast<std::size_t>(l) * m + si;
            s.has_value[at] = count[l] > 0 ? 1u : 0u;
            s.values[at] = count[l] > 0 ? acc[l] / static_cast<double>(count[l]) : 0.0;
        }
    }
    for (int l = 0; l < 4; ++l) {
        const std::size_t off = static_cast<std::size_t>(l) * m;
        out[l] = fit_hurst_subset(plan, s.values.data() + off, s.has_value.data() + off, s);
    }
}

}  // namespace

// ── rolling_hurst ─────────────────────────────────────────────────────────────

void rolling_hurst_into(
    const double* SQT_RESTRICT      arr,
    std::size_t        n,
    int                window,
    int                step,
    const std::string& method,
    int                min_window,
    double* SQT_RESTRICT            out)
{
    std::fill(out, out + n, kNaN);

    // Validate eagerly rather than relying on the loop below to catch it --
    // for a short input (n < window) that loop runs zero times, so a bad
    // method string would otherwise silently produce an all-NaN result
    // instead of raising.
    //
    // This is also one of THREE things that together keep any exception from
    // escaping the parallel region below (escaping an OpenMP structured
    // block is undefined behavior -- in practice, process termination):
    //   1. this method check, hoisted here;
    //   2. the checked_narrow_to_int pre-validation just below, which lets
    //      make_plan narrow the auto max window without a check of its own;
    //   3. checked_sse()'s negative-SSE condition, which sets a per-thread
    //      flag instead of throwing, rethrown after the region.
    // An earlier version of this comment claimed the method check alone was
    // sufficient; it was not -- (2) and (3) were both live throw sites.
    if (method != "dfa" && method != "rs")
        throw std::invalid_argument(
            "rolling_hurst: method must be exactly \"dfa\" or \"rs\", got \"" +
            method + "\"");

    // step <= 0 makes the loop below non-progressing (i += step never
    // advances, or moves backward) — an infinite native loop that hangs
    // the process rather than raising. window <= 0 is equally nonsensical
    // (the slice below would be empty or reversed). Reject both up front.
    if (step <= 0 || window <= 0) return;
    if (n == 0 || static_cast<std::size_t>(window) > n) return;

    // Precompute the window-position count so the parallel loop below can
    // use a counted, unit-stride induction variable derived from it --
    // OpenMP's canonical-for-loop form technically permits `i += step`
    // directly (a loop-invariant increment is allowed by the spec), but
    // this codebase's only prior OpenMP loop (monte_carlo.cpp) is
    // unit-stride, so there was no local precedent confirming every
    // targeted compiler accepts the strided form cleanly; a counted
    // rewrite is unambiguously canonical everywhere and was confirmed to
    // build correctly on this project's MSVC toolchain.
    //
    // Computed and iterated in size_t/long long, not int: n (and so the
    // window-position count, particularly at step==1) can exceed INT_MAX
    // for a large series -- narrowing to int here would silently wrap.
    // long long (not int) is used for the OpenMP induction variable
    // itself, matching the precedent already established in
    // backtest.cpp's batch_run_strategy: MSVC's OpenMP 2.0 canonical-for
    // form requires a signed integer induction variable, and long long
    // qualifies just as int does, while covering the full practical range.
    const std::size_t win_sz  = static_cast<std::size_t>(window);
    const std::size_t last_i  = n - 1;
    const std::size_t step_sz = static_cast<std::size_t>(step);
    // Checked, not a bare cast: `count` drives the OpenMP loop bound below, so a
    // wrapped (negative) value would silently skip every window instead of failing.
    const long long count = numerics::checked_narrow_to_ll(
        (last_i - (win_sz - 1)) / step_sz + 1, "rolling_hurst: window count");

    // Every window has the SAME length (win_sz), so the auto-max-window
    // narrowing is loop-invariant -- performed once here, where a throw is
    // safe.
    const bool dfa = (method == "dfa");
    (void)numerics::checked_narrow_to_int(
        dfa ? (win_sz / 4) : (win_sz / 2),
        "rolling_hurst: auto-selected max_window");

    // Everything a window's fit depends on besides its data, once for the
    // call. Built here, single-threaded, so an allocation failure throws
    // normally.
    const RollingHurstPlan plan = make_plan(win_sz, dfa, min_window);
    if (plan.all_nan) return;

    // With step 1, windows go four to a task (dfa_quad/rs_quad); the count%4
    // windows left over, and every window of a larger step, go one to a
    // task. Which path a window takes never changes its value -- each lane
    // repeats the single-window arithmetic exactly -- and the split depends
    // on the count alone, never on the thread count.
    const long long n_quads   = (step == 1) ? count / 4 : 0;
    const long long first_one = n_quads * 4;  // first window computed alone
    const long long n_tasks   = n_quads + (count - first_one);

    // One flag per thread, combined after the region -- a plain shared bool
    // written from several threads would be a data race even though every
    // write stores the same value.
    bool sse_error = false;
    // Same mechanism, for anything else the region can throw. The comment
    // block above lists three things that "together keep any exception from
    // escaping the parallel region", and they do cover every deliberate
    // throw -- but not std::bad_alloc. The per-thread buffers are sized in
    // the region prologue and reused, so the loop body should never
    // allocate; "should never" is exactly the standard the other three throw
    // sites were held to, and undefined behaviour is not an acceptable
    // response to running out of memory.
    bool alloc_error = false;

#ifdef _OPENMP
    // Work-based, not count-based, and capped by SQT_NUM_THREADS. The
    // reasoning -- why `if(<count> > 1)` is both too eager and too greedy,
    // with the measurements -- lives once in omp_policy.hpp's header
    // comment rather than being restated at each call site.
    // Work per task is one Hurst fit over win_sz bars, so total work is
    // count*win_sz -- not `count`, which says nothing about window size.
    const sqt::omp_policy::parallel_call omp_call(static_cast<std::size_t>(count), win_sz, method == "dfa" ? sqt::omp_policy::cost::hurst_dfa : sqt::omp_policy::cost::hurst_rs);
    #pragma omp parallel reduction(||: sse_error) reduction(||: alloc_error) if(omp_call.parallel()) num_threads(sqt::omp_policy::max_threads() > 0 ? sqt::omp_policy::max_threads() : omp_get_max_threads())
#endif
    {
        RollingHurstScratch scratch;
        // reserve() can throw, and this sits in the region prologue rather
        // than the loop body, so it needs its own guard: an escape from here
        // is the same undefined behaviour as an escape from the loop.
        try {
            const std::size_t m = plan.sizes.size();
            scratch.y.reserve(win_sz);
            if (n_quads > 0) scratch.quad_y.reserve(4 * win_sz);
            scratch.values.reserve(4 * m);
            scratch.has_value.reserve(4 * m);
            scratch.log_s.reserve(m);
            scratch.log_v.reserve(m);
        } catch (...) {
            alloc_error = true;
        }

#ifdef _OPENMP
        // guided: per-task cost is uneven here -- a four-window task costs
        // about twice a single window, and R/S drops sizes per window -- and
        // static's equal split finishes when its unluckiest thread does.
        #pragma omp for schedule(guided)
#endif
        for (long long task = 0; task < n_tasks; ++task) {
            try {
                if (task < n_quads) {
                    // Windows 4*task .. 4*task+3, ending at bars
                    // win_sz-1+4*task onward (step is 1 here).
                    const std::size_t first = static_cast<std::size_t>(task) * 4;
                    double* const dst = out + (win_sz - 1) + first;
                    if (dfa)
                        dfa_quad(arr + first, win_sz, plan, scratch, sse_error, dst);
                    else
                        rs_quad(arr + first, win_sz, plan, scratch, dst);
                } else {
                    const long long idx = first_one + (task - n_quads);
                    const std::size_t i =
                        (win_sz - 1) + static_cast<std::size_t>(idx) * step_sz;
                    const double* const w = arr + (i - win_sz + 1);
                    out[i] = dfa ? dfa_window(w, win_sz, plan, scratch, sse_error)
                                 : rs_window(w, win_sz, plan, scratch);
                }
            } catch (...) {
                alloc_error = true;
            }
        }
    }

    // Rethrown here, outside the region, with the same meaning
    // numerics::clamp_near_zero_sumsq's own throw carries: a residual sum of
    // squares this far below zero is not floating-point noise, it indicates
    // a real bug, and must surface rather than being silently clamped.
    //
    // This is now genuinely reserved for that case. It used to fire on any
    // NaN in `arr` as well, because a non-finite raw_sse satisfies neither
    // the >= 0 branch nor the tolerance branch -- so bad input data, which
    // every other kernel answers with NaN, came back here as "indicates a
    // real bug". checked_sse passes non-finite values through as data now
    // (see its own comment), leaving this flag to mean what it says.
    if (alloc_error) {
        throw std::runtime_error(
            "rolling_hurst: a worker thread failed (most likely "
            "std::bad_alloc); rethrown here, outside the parallel region, "
            "because letting it escape the structured block is undefined "
            "behaviour.");
    }
    if (sse_error) {
        throw std::runtime_error(
            "rolling_hurst: sum-of-squares went unexpectedly negative in "
            "the one-pass DFA -- larger than floating-point noise, "
            "indicates a real bug.");
    }
}

std::vector<double> rolling_hurst(
    const double*      arr,
    std::size_t        n,
    int                window,
    int                step,
    const std::string& method,
    int                min_window)
{
    std::vector<double> out(n);
    rolling_hurst_into(arr, n, window, step, method, min_window, out.data());
    return out;
}

}  // namespace sqt
