#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/cointegration.hpp"

#include "sqt/isa_dispatch.hpp"
#include "sqt/numerics.hpp"
#include "sqt/omp_policy.hpp"
#include "sqt/panel_avx2.hpp"
#include "sqt/qr.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sqt {

namespace {

constexpr double kNaN  = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf  = std::numeric_limits<double>::infinity();
constexpr double kKalmanPriorVariance = 1.0e4;


// Per-lag regression summary produced by adf_test's fit_lag lambda. Named
// (not a std::tuple) so the selection pass and the report pass read the same
// fields by name and cannot silently swap two doubles.
//
// The gauss_elim / ols_normal_eq / matrix_diag_scale trio that used to live
// here is gone: every solve in this file now goes through sqt::qr::lstsq. The
// normal equations squared the condition number of each design and needed a
// bespoke "RSS went materially negative, so the factorization broke" guard
// that a QR simply cannot trigger.
struct AdfLagFit {
    bool   ok     = false;
    double rss    = 0.0;
    int    T      = 0;   // rows actually fitted
    int    k      = 0;   // regressor count
    double t_stat = std::numeric_limits<double>::quiet_NaN();
};

// Buffers adf_test works in, owned by the caller so a pair scan can reuse
// them: batch_engle_granger keeps one per thread, and every pair of a scan
// has the same length, so after the first pair nothing is allocated.
//
// The design matrix is what this is for. At 5,000 bars and Schwert's lag it
// is 1.3 MB, past the size at which the Windows heap maps fresh pages for
// every allocation, so each pair paid about 330 page faults and a zero fill
// before writing a single column; reusing it cut adf_test by about 15% at
// 5,000 bars and 10-14% at 10,000. Below about 3,000 bars the allocation is
// served from the heap and reuse saves nothing measurable.
struct AdfScratch {
    std::vector<double>        spread;     // Engle-Granger residuals, one buffer per lane
    std::vector<double>        dy;         // first differences
    std::vector<double>        design;     // column-major T x k, selection then refit
    std::vector<double>        response;   // length T
    std::vector<double>        reflector;  // the QR's length-T buffer
    std::vector<int>           perm;
    std::vector<double>        rss;
    std::vector<unsigned char> full_rank;
};

// A buffer of at least `n` elements. Grows, never shrinks, and leaves its
// contents as they were: every caller writes each element it reads.
template <class T>
T* at_least(std::vector<T>& buf, std::size_t n) {
    if (buf.size() < n) buf.resize(n);
    return buf.data();
}


// ── MacKinnon (2010) critical values ──────────────────────────────────────────
// Response surface: cv(T) = c_inf + c1/T + c2/T² + c3/T³
// For 2-variable cointegration, constant (trend="c").
//
// These are now genuinely the 2010 coefficients. The previous set --
// (-3.9001, -10.534, -30.030) / (-3.3377, -5.967, -8.982) /
// (-3.0462, -4.069, -5.730) -- is MacKinnon (1991) Table 1, under a comment
// claiming MacKinnon (2010) Table 2, in a file whose stated goal is
// statsmodels parity. statsmodels' coint() calls mackinnoncrit(), which
// reads tau_2010s["c"][1]; transcribed here verbatim from statsmodels
// 0.14.3, including the cubic term (exactly 0.0 for N=2, kept so the
// transcription is checkable line-for-line against the source table rather
// than silently truncated).
//
// The disagreement was small but systematic, and always in the same
// direction on a given sample size -- measured against
// statsmodels.tsa.adfvalues.mackinnoncrit(N=2, regression="c"):
//
//     T      1%        5%       10%
//     50   +0.0061   +0.0004   +0.0005
//    100   +0.0009   -0.0004   -0.0003
//    250   -0.0019   -0.0010   -0.0011
//   1000   -0.0032   -0.0014   -0.0016
//
// Nothing caught it because the only assertions on these values, in both
// tests/cpp/test_cointegration.cpp and tests/cpp_bindings/, check ORDERING
// (cv_1pct < cv_5pct < cv_10pct < 0) and never a number.
//
// Sample size is nobs-1, not nobs -- see the call site.
static double mackinnon_cv(double level_pct, std::size_t n) {
    // statsmodels 0.14.3, tau_2010s["c"][N-1] with N=2, rows [1%, 5%, 10%].
    double c_inf, c1, c2, c3;
    if (level_pct <= 1.0) {
        c_inf = -3.89644; c1 = -10.9519; c2 = -33.527; c3 = 0.0;
    } else if (level_pct <= 5.0) {
        c_inf = -3.33613; c1 = -6.1101;  c2 = -6.823;  c3 = 0.0;
    } else {
        c_inf = -3.04445; c1 = -4.2412;  c2 = -2.72;   c3 = 0.0;
    }
    if (n == 0) return c_inf;  // no sample: the asymptotic value is all there is
    const double invT = 1.0 / static_cast<double>(n);
    // Horner in 1/T, matching numpy.polyval's evaluation in mackinnoncrit.
    return c_inf + invT * (c1 + invT * (c2 + invT * c3));
}


// ── MacKinnon (2010) p-value ──────────────────────────────────────────────────
// Exact regression-surface algorithm for the 2-variable cointegration
// distribution (N=2, constant, "c"), not an interpolated lookup table.
//
// This is the real MacKinnon (1994/2010) response-surface method: fit a
// cubic (or, below a "star" breakpoint, quadratic) polynomial in the test
// statistic, then map through the standard normal CDF. The coefficients
// below are the exact regression-c/N=2 values statsmodels ships in
// tsa/adfvalues.py (_tau_maxs/_tau_mins/_tau_stars/_tau_smallps/_tau_largeps)
// -- reproducing statsmodels.tsa.stattools.mackinnonp(t, regression="c", N=2)
// to machine precision (verified numerically across [-20, 2] before this
// was written; see tests/test_cpp_cointegration.py). The previous
// hand-built 13-point lookup table this replaces was off by up to 0.08 in
// the middle of the distribution -- nowhere near the ±0.01-0.02 its own
// comment claimed.
//
// Reference: MacKinnon, J.G. 2010, "Critical Values for Cointegration
// Tests", Queen's Economics Department Working Paper No. 1227.

static double mackinnon_pvalue(double adf_stat) {
    constexpr double kTauMax  = 0.92;
    constexpr double kTauMin  = -18.86;
    constexpr double kTauStar = -2.62;

    if (adf_stat > kTauMax) return 1.0;
    if (adf_stat < kTauMin) return 0.0;

    double poly;
    if (adf_stat <= kTauStar) {
        // Quadratic branch, coefficients in ascending order [c0, c1, c2]
        constexpr double c0 = 2.92, c1 = 1.5012, c2 = 0.039796;
        poly = c2 * adf_stat * adf_stat + c1 * adf_stat + c0;
    } else {
        // Cubic branch, coefficients in ascending order [c0, c1, c2, c3]
        constexpr double c0 = 2.1945, c1 = 0.64695, c2 = -0.29198, c3 = -0.042377;
        poly = ((c3 * adf_stat + c2) * adf_stat + c1) * adf_stat + c0;
    }

    // Standard normal CDF via erf (no scipy/statsmodels dependency needed).
    return 0.5 * (1.0 + std::erf(poly / std::sqrt(2.0)));
}


// The public OLS report, hedge fit and half-life all use the same
// centered arithmetic. Only the full report needs R-squared, and the
// half-life needs just the slope. Callers have at least two observations.
struct ShiftedFit {
    double slope = kNaN;
    double intercept = kNaN;
    double y_mean = kNaN;
    bool valid = false;

    double residual(double y, double x) const {
        const double predicted = intercept + slope * x;
        return y - predicted;
    }
};

inline ShiftedFit shifted_ols(const double* y, const double* x, std::size_t n) {
    // Raw-moment sums on the *unshifted* x/y suffer catastrophic
    // cancellation for a large-baseline series -- the same bug class
    // already fixed in rolling_beta_into (rolling_regression.cpp) and
    // bollinger_bands_into (indicators.cpp). ols2 is a one-shot fit (no
    // sliding window), so a single shift by the series' own first values
    // (x[0]/y[0]) suffices -- no periodic re-centering is needed the way
    // the rolling kernels require to bound drift over many windows.
    const double cx = x[0], cy = y[0];
    // The observation count, not an accumulated one. `s1 += 1.0` in the loop
    // below produced exactly this value for any n below 2^53 -- so the
    // arithmetic is bit-identical -- while spending an O(n) floating-point
    // add per bar to recompute something the caller already passed in.
    const double s1 = static_cast<double>(n);
    double sxd = 0, syd = 0, sxxd = 0, sxyd = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double xd = x[i] - cx;
        const double yd = y[i] - cy;
        sxd  += xd;
        syd  += yd;
        sxxd += xd * xd;
        sxyd += xd * yd;
    }

    // Normal equations on shifted data:
    // [n, sxd; sxd, sxxd] [b0'; b1'] = [syd; sxyd], where b1' = slope
    // (unchanged by a pure shift) and b0' = intercept + slope*cx - cy
    // (un-shifted below). Relative-epsilon singularity threshold,
    // scaled to the shifted design matrix's own magnitude -- a pure ratio with
    // no absolute floor, so the same pair of series rescaled into different
    // units gives the same answer (see numerics::is_negligible_pivot).
    // Scale reference is s1*sxxd, not sxxd alone: det = s1*sxxd - sxd^2 grows
    // with the OBSERVATION COUNT as well as the spread of x, so testing it
    // against sxxd alone made the singularity check ~n times too lenient --
    // a genuinely near-singular system passed on any long series.
    const double det = s1 * sxxd - sxd * sxd;
    if (numerics::is_negligible_pivot(det, s1 * sxxd)) return {};

    const double intercept_shifted = (syd * sxxd - sxyd * sxd) / det;
    const double slope = (s1 * sxyd - sxd * syd) / det;
    return {slope, intercept_shifted + cy - slope * cx, cy + syd / s1, true};
}

// Reuse the ADF first differences and take the lagged levels directly
// from the spread. adf_plan fills dy before any early answer for n >= 8.
static double ar1_halflife(const double* y, const double* dy, std::size_t n) {
    const double beta = shifted_ols(dy, y, n - 1).slope;
    // beta>=0.0 is false for NaN under IEEE754 (all NaN comparisons are
    // false), so a degenerate zero-variance lag series -- ols2's own
    // relative-epsilon singularity guard (numerics::is_negligible_pivot,
    // not the fixed 1e-14 threshold this comment used to name) returns
    // slope=NaN for that case -- would otherwise
    // fall through to -log(2)/NaN = NaN instead of the same "not mean-
    // reverting" +inf sentinel a non-negative beta already gets. A
    // zero-variance predictor carries no information about mean
    // reversion, so it belongs in the same bucket as beta>=0, not a
    // separate silent NaN.
    if (!(beta < 0.0)) return kInf;

    // DISCRETE AR(1), matching analysis/cointegration.py::half_life.
    // beta is b from regressing the first difference on the lagged level,
    // so phi = 1 + b and a shock halves after log(0.5)/log(phi) BARS.
    // -log(2)/b is the continuous-time limit, exact only as b -> 0, and
    // biased one way: +38.63% at phi=0.50, +11.57% at 0.80, +2.59% at 0.95.
    // Both implementations agreed to 7.11e-15 on the wrong formula.
    const double phi = 1.0 + beta;
    if (phi == 0.0) return 0.0;              // reverts within one bar
    if (std::abs(phi) >= 1.0) return kInf;   // explosive, not fast
    return std::log(0.5) / std::log(std::abs(phi));
}

}  // namespace


// ── Public: ols2 ─────────────────────────────────────────────────────────────

Ols2Result ols2(const double* y, const double* x, std::size_t n) {
    Ols2Result r;
    r.residuals.resize(n, kNaN);
    r.intercept = r.slope = r.r_squared = kNaN;

    if (n < 2) return r;

    const auto fit = shifted_ols(y, x, n);
    if (!fit.valid) return r;
    r.slope = fit.slope;
    r.intercept = fit.intercept;
    double ss_res = 0, ss_tot = 0;
    for (std::size_t i = 0; i < n; ++i) {
        r.residuals[i] = fit.residual(y[i], x[i]);
        ss_res += r.residuals[i] * r.residuals[i];
        ss_tot += (y[i] - fit.y_mean) * (y[i] - fit.y_mean);
    }
    // ss_tot == 0 (a constant response) makes R^2 a 0/0: there is no
    // variance to explain, so the fraction explained is undefined, and NaN
    // says so. 0.0 read as "the regressor explains nothing", which is a
    // measurement this data cannot make. The NumPy fallback in
    // analysis/regression.py reports NaN for a constant y as well, so
    // calculate_beta gives the same answer with or without the extension.
    //
    // A value test is not needed here the way it is in the fallback: y_mean
    // above is cy + syd/s1 with cy = y[0], and for a constant y every shifted
    // term is exactly 0, so ss_tot is exactly 0 rather than rounding residue.
    // ss_tot is a sum of squares, so `> 0` and `!= 0` select the same branch.
    r.r_squared = (ss_tot > 0) ? 1.0 - ss_res / ss_tot : kNaN;
    return r;
}


// ── Public: adf_test ─────────────────────────────────────────────────────────

namespace {

// What adf_test_with settles before its selection sweep: the lag cap, the
// first differences (into scratch.dy) and every early answer. `done` means
// `result` is the answer and there is no sweep to run.
struct AdfPlan {
    AdfResult result{kNaN, 0, kNaN};
    bool      done    = true;
    int       max_lag = 0;
    int       ntrend  = 0;
};

AdfPlan adf_plan(const double* y, std::size_t n, int max_lag, bool include_constant,
                 AdfScratch& scratch) {
    AdfPlan plan;
    AdfResult& out = plan.result;
    if (n < 4) return plan;

    // Deterministic regressor count: 1 for the constant, 0 without it. This is
    // statsmodels' `ntrend` for regression="c" / "n", and it enters the max-lag
    // cap below, so it has to be resolved before the cap is applied.
    //
    // include_constant exists because engle_granger's step 2 needs it OFF.
    // statsmodels' coint() runs adfuller(resid, regression="n") -- the
    // residuals of a cointegrating regression that already contained a
    // constant are mean-zero by construction, so fitting another intercept
    // spends a degree of freedom on a coefficient known to be zero and shifts
    // the t-statistic. This kernel always included one, which is why the
    // native and statsmodels paths of cointegration_test() disagreed on the
    // ADF statistic for essentially every input.
    const int ntrend = include_constant ? 1 : 0;

    if (max_lag < 0) {
        // Schwert (1989) rule in statsmodels' exact form: ceil(12*(n/100)^(1/4))
        // capped at n/2 - ntrend - 1. This kernel previously used floor(...)
        // capped at (n-2)/3 -- a different candidate set, so the two backends
        // searched different lags before the selection logic even ran.
        max_lag = static_cast<int>(
            std::ceil(12.0 * std::pow(static_cast<double>(n) / 100.0, 0.25)));
        // The cap is compared in long long space. `n/2` was narrowed to int
        // first, which wraps for a series longer than 2*INT_MAX bars and
        // would silently produce a NEGATIVE cap -- an early return reporting
        // "no lag solved" for a series large enough that lag selection is
        // the least of the problems, but wrong in the direction that is
        // hardest to notice.
        const long long half =
            numerics::checked_narrow_to_ll(n / 2, "adf_test: max-lag cap");
        const long long cap = half - ntrend - 1;
        max_lag = static_cast<int>(std::min<long long>(max_lag, cap));
        if (max_lag < 0) return plan;
    }

    // Pre-compute first differences
    const std::size_t nd = n - 1;
    double* const dy = at_least(scratch.dy, nd);
    for (std::size_t i = 0; i < nd; ++i) dy[i] = y[i + 1] - y[i];

    // Degenerate input: y is (numerically) constant, so every regressor in
    // every candidate lag's design matrix (y_{t-1}, and every lagged Δy)
    // has zero variance -- the per-lag solve below is rank-deficient for
    // every p, not just some, so the loop would never update best_t/best_ic
    // away from their initial NaN/+inf sentinels. This happens for real,
    // not just in theory: an Engle-Granger spread built from two perfectly
    // (or near-perfectly) collinear series is exactly y≡0. A constant
    // series is the strongest possible evidence AGAINST a unit root, not
    // "no evidence either way" -- statsmodels' adfuller()/coint() converge
    // on adf_statistic=-inf, p_value=0.0 for this exact case (verified
    // empirically here), so match that rather than surfacing NaN.
    {
        bool all_zero_diff = true;
        for (std::size_t i = 0; i < nd; ++i) {
            if (dy[i] != 0.0) { all_zero_diff = false; break; }
        }
        if (all_zero_diff) {
            out.statistic   = -kInf;
            out.optimal_lag = 0;
            out.ic_min      = -kInf;
            return plan;
        }
    }

    // Selection holds back max_lag observations; with none left, no lag
    // solves, and the answer is the NaN one.
    if (static_cast<std::size_t>(max_lag) + 1 >= n) return plan;
    plan.done    = false;
    plan.max_lag = max_lag;
    plan.ntrend  = ntrend;
    return plan;
}

// The selection sweep's shape: T rows (every candidate holds back max_lag
// observations) and k_full columns.
void adf_selection_shape(std::size_t n, const AdfPlan& plan, int& T, int& k_full) {
    const std::size_t sel_start = static_cast<std::size_t>(plan.max_lag) + 1;
    T      = numerics::checked_narrow_to_int(n - sel_start, "adf_test: regression rows");
    k_full = plan.ntrend + 1 + plan.max_lag;
}

// The selection sweep's design and response: element (row, c) at
// A[(c * T + row) * stride] and row `row` of the response at b[row * stride].
// A stride of 1 is the column-major layout qr::lstsq_nested_rss takes; 4,
// from a lane's offset, one lane of the interleaved designs
// nested_rss_quad_avx2 takes. The values are the same either way.
void fill_selection_design(const double* y, const double* dy, const AdfPlan& plan,
                           bool include_constant, int T, double* A, double* b,
                           std::size_t stride) {
    const int max_lag = plan.max_lag;
    const std::size_t sel_start = static_cast<std::size_t>(max_lag) + 1;
    const std::size_t T_sz = static_cast<std::size_t>(T);
    int c = 0;
    const auto column = [&](int col) { return A + static_cast<std::size_t>(col) * T_sz * stride; };
    if (include_constant) {
        double* col = column(c++);
        for (std::size_t row = 0; row < T_sz; ++row) col[row * stride] = 1.0;
    }
    {
        double* col = column(c++);
        for (std::size_t row = 0; row < T_sz; ++row) col[row * stride] = y[sel_start + row - 1];
    }
    for (int j = 1; j <= max_lag; ++j) {
        double* col = column(c++);
        // Δy_{t-j} = y[t-j] - y[t-j-1] = dy[t-j-1]
        for (std::size_t row = 0; row < T_sz; ++row)
            col[row * stride] = dy[sel_start + row - 1 - static_cast<std::size_t>(j)];
    }
    for (std::size_t row = 0; row < T_sz; ++row)
        b[row * stride] = dy[sel_start + row - 1];  // Δy_t
}

// Room for the k_full + 1 RSS values and rank verdicts of the sweep's
// prefixes, in scratch.rss and scratch.full_rank.
void size_selection_verdicts(int k_full, AdfScratch& scratch) {
    const std::size_t kf_sz = static_cast<std::size_t>(k_full);
    (void)at_least(scratch.rss, kf_sz + 1);
    (void)at_least(scratch.full_rank, kf_sz + 1);
}

// The selection sweep's design, column-major T x k_full, in scratch.design
// and the response in scratch.response -- COLUMN-major, matching
// qr::lstsq_nested_rss (see its layout note); each column is one contiguous
// run rather than a strided scatter.
void adf_selection_design(const double* y, std::size_t n, const AdfPlan& plan,
                          bool include_constant, AdfScratch& scratch, int& T, int& k_full) {
    adf_selection_shape(n, plan, T, k_full);
    const std::size_t T_sz = static_cast<std::size_t>(T);
    double* const A = at_least(scratch.design,
        numerics::checked_mul(T_sz, static_cast<std::size_t>(k_full),
                              "adf_test: design matrix size"));
    double* const b = at_least(scratch.response, T_sz);
    fill_selection_design(y, scratch.dy.data(), plan, include_constant, T, A, b, 1);
    size_selection_verdicts(k_full, scratch);
}

// The sweep's verdicts and the report pass, from the RSS values and rank
// verdicts the factorization of adf_selection_design's design left in
// scratch.rss and scratch.full_rank.
AdfResult adf_finish(const double* y, std::size_t n, const AdfPlan& plan, bool use_aic,
                     bool include_constant, AdfScratch& scratch) {
    AdfResult out{kNaN, 0, kNaN};
    const int ntrend = plan.ntrend;
    const int max_lag = plan.max_lag;
    const double* const dy = scratch.dy.data();

    // Column index of y_{t-1} -- the coefficient whose t-statistic IS the ADF
    // statistic. It sits after the constant when there is one.
    const int lvl_idx = ntrend;

    // Fits Δy_t = [c +] φ·y_{t-1} + Σψⱼ·Δy_{t-j} over rows t = start_t .. n-1.
    //
    // Used ONLY by the report pass now -- the selection sweep below reads
    // every candidate's RSS off a single nested factorization instead of
    // calling this once per lag. The report pass still needs the full
    // column-pivoted solve, because the reported t-statistic wants both the
    // coefficient and xtx_inv_diag from one decomposition, so this stays
    // exactly as it was.
    //
    // start_t is the whole point of the earlier refactor. The usable row count at lag
    // p is n-1-p, so a larger p is fitted on FEWER observations, and the
    // previous implementation scored every candidate on its own such sample.
    // Information criteria computed from different response vectors are not
    // comparable: log(σ²) shifts with the sample, and that shift routinely
    // exceeds the k-penalty difference the criterion is supposed to be
    // measuring. Selection now passes a COMMON start_t (every candidate holds
    // back max_lag observations) and only the winner is refitted at its own
    // start_t for the reported statistic -- statsmodels' adfuller() convention,
    // which matters because the Python fallback of cointegration_test() IS
    // statsmodels.
    auto fit_lag = [&](int p, std::size_t start_t, bool want_t) -> AdfLagFit {
        AdfLagFit f{};
        if (start_t >= n) return f;
        const std::size_t T_sz = n - start_t;
        const int k = ntrend + 1 + p;
        if (T_sz <= static_cast<std::size_t>(k)) return f;  // need df >= 1
        const int T = numerics::checked_narrow_to_int(T_sz, "adf_test: regression rows");
        const std::size_t k_sz = static_cast<std::size_t>(k);

        double* const A = at_least(scratch.design, numerics::checked_mul(T_sz, k_sz,
            "adf_test: design matrix size"));
        double* const b = at_least(scratch.response, T_sz);
        // COLUMN-major, one contiguous run per column, matching
        // qr::lstsq_colmajor. This block used to write rows -- A[row*k + c] --
        // and call the row-major qr::lstsq, which strides every one of that
        // algorithm's column sweeps by k*8 bytes. It is the same arithmetic in
        // the same order either way, so the t-statistic is unchanged to the
        // bit; only the addresses move. It matters because this is the one
        // least-squares call in the extension whose k grows with n: the
        // selection sweep above already went column-major for exactly this
        // reason, and the report pass was left behind. Measured at n=32000
        // where Schwert's rule gives max_lag=51, cost tracked the WINNING lag
        // rather than n -- 35.6ms when lag 0 won against 284.4ms when lag 50
        // did, on the same 51-candidate sweep, because the refit is a second
        // full solve at k=lag+1 and was paying seven times the sweep's rate
        // per unit of work.
        {
            int c = 0;
            if (include_constant) {
                double* col = A + static_cast<std::size_t>(c++) * T_sz;
                for (std::size_t row = 0; row < T_sz; ++row) col[row] = 1.0;
            }
            {
                double* col = A + static_cast<std::size_t>(c++) * T_sz;
                for (std::size_t row = 0; row < T_sz; ++row)
                    col[row] = y[start_t + row - 1];
            }
            for (int j = 1; j <= p; ++j) {
                double* col = A + static_cast<std::size_t>(c++) * T_sz;
                // Δy_{t-j} = y[t-j] - y[t-j-1] = dy[t-j-1]
                for (std::size_t row = 0; row < T_sz; ++row)
                    col[row] = dy[start_t + row - 1 - static_cast<std::size_t>(j)];
            }
            for (std::size_t row = 0; row < T_sz; ++row)
                b[row] = dy[start_t + row - 1];  // Δy_t
        }

        // Rank-revealing QR, not normal equations. A is overwritten with its
        // factorization, which xtx_inv_diag then reads for the standard error
        // -- coefficient and t-statistic come from ONE decomposition instead of
        // two independently-conditioned solves.
        int* const perm = at_least(scratch.perm, k_sz);
        const auto sol = qr::lstsq_colmajor(A, b, T, k, perm, scratch.reflector);
        if (!sol.full_rank) return f;

        f.ok  = true;
        f.rss = sol.rss;
        f.T   = T;
        f.k   = k;
        if (want_t) {
            if (sol.rss <= 0.0) {
                // Exact fit: residual variance is identically zero, so the
                // t-statistic diverges. Same reading as the constant-series
                // branch above -- maximal evidence against a unit root.
                f.t_stat = -kInf;
            } else {
                const double sig2 = sol.rss / static_cast<double>(sol.df());
                const double xx =
                    qr::xtx_inv_diag_colmajor(A, sol, perm, lvl_idx);
                const double se = std::sqrt(sig2 * xx);
                f.t_stat = (se > 0.0)
                    ? sol.beta[static_cast<std::size_t>(lvl_idx)] / se : kNaN;
            }
        }
        return f;
    };

    // ── Selection pass: ONE factorization for every candidate ────────────────
    //
    // This used to call fit_lag once per candidate lag, so the sweep built
    // max_lag+1 separate design matrices and ran max_lag+1 separate
    // column-pivoted QRs -- O(T*L^3) in total, with L growing as n^(1/4) via
    // Schwert's rule. That made adf_test, and therefore engle_granger, the
    // only kernel in the extension that is not linear in n. Measured before
    // this change: O(n^1.99), 246ms at n=8000, of which forcing max_lag=0
    // showed 1953x was the sweep itself.
    //
    // The candidates are NESTED and the sweep already holds all of them to a
    // common sample. fit_lag emits columns as
    //     [const?, y_{t-1}, dy_{t-1}, ..., dy_{t-p}]
    // so the lag-p design is exactly the first ntrend+1+p columns of the
    // lag-max_lag design, on identical rows. One unpivoted Householder QR of
    // the full design therefore yields every candidate's RSS at once -- see
    // qr::lstsq_nested_rss for why the identity is exact.
    //
    // The arithmetic per candidate below is unchanged; only where RSS and the
    // rank verdict come from is different.
    double best_ic  = kInf;
    int    best_lag = -1;
    const std::size_t sel_start = static_cast<std::size_t>(max_lag) + 1;

    if (sel_start < n) {
        const std::size_t T_sz   = n - sel_start;
        const int T =
            numerics::checked_narrow_to_int(T_sz, "adf_test: regression rows");
        const double* const        rss       = scratch.rss.data();
        const unsigned char* const full_rank = scratch.full_rank.data();

        const double T_d = static_cast<double>(T);
        for (int p = 0; p <= max_lag; ++p) {
            const int k = ntrend + 1 + p;
            if (T_sz <= static_cast<std::size_t>(k)) continue;  // need df >= 1
            // Rank-deficient at this p; another p may still solve. Same
            // policy as the fit_lag(...).ok check this replaces.
            if (!full_rank[static_cast<std::size_t>(k)]) continue;

            const double r   = rss[static_cast<std::size_t>(k)];
            const double k_d = static_cast<double>(k);
            double ic;
            if (r <= 0.0) {
                ic = -kInf;  // exact fit wins outright
            } else {
                // σ² = RSS/T, the MLE variance -- NOT the unbiased RSS/(T-k).
                // statsmodels' OLS.aic/.bic are log-likelihood based and the
                // likelihood uses the MLE variance; the previous RSS/(T-k) form
                // folded a df correction into a criterion that already carries its
                // own k penalty, which changes which lag wins. Both this and the
                // common sample above are needed: measured over 200 series, fixing
                // only the sample cut disagreement with statsmodels from 33% to
                // 20.5%, fixing only σ² made it slightly worse at 34.5%, and both
                // together reached exact agreement on all 200.
                const double sig2 = r / T_d;
                ic = std::log(sig2) +
                     (use_aic ? 2.0 * k_d / T_d : std::log(T_d) * k_d / T_d);
            }
            if (ic < best_ic) { best_ic = ic; best_lag = p; }
        }
    }

    if (best_lag < 0) return out;  // nothing solved at any lag: NaN is honest

    // ── Report pass: refit the winner on its own (longer) sample ─────────────
    const auto final_fit =
        fit_lag(best_lag, static_cast<std::size_t>(best_lag) + 1, /*want_t=*/true);

    out.optimal_lag = best_lag;
    out.ic_min      = best_ic;
    out.statistic   = final_fit.ok ? final_fit.t_stat : kNaN;
    return out;
}

// The rank tolerance of the selection sweep, the same in the scalar
// factorization and in the four-lane one.
constexpr double kNestedRankTol = 1e-12;

// The sweep of a planned test, one series at a time.
AdfResult adf_sweep(const double* y, std::size_t n, const AdfPlan& plan, bool use_aic,
                    bool include_constant, AdfScratch& scratch) {
    int T = 0, k_full = 0;
    adf_selection_design(y, n, plan, include_constant, scratch, T, k_full);
    qr::lstsq_nested_rss(scratch.design.data(), scratch.response.data(), T, k_full,
                         scratch.rss.data(), scratch.full_rank.data(), scratch.reflector,
                         kNestedRankTol);
    return adf_finish(y, n, plan, use_aic, include_constant, scratch);
}

AdfResult adf_test_with(const double* y, std::size_t n, int max_lag, bool use_aic,
                        bool include_constant, AdfScratch& scratch) {
    const AdfPlan plan = adf_plan(y, n, max_lag, include_constant, scratch);
    if (plan.done) return plan.result;
    return adf_sweep(y, n, plan, use_aic, include_constant, scratch);
}

}  // namespace

AdfResult adf_test(const double* y, std::size_t n, int max_lag, bool use_aic,
                   bool include_constant) {
    AdfScratch scratch;
    return adf_test_with(y, n, max_lag, use_aic, include_constant, scratch);
}


// ── Public: engle_granger ────────────────────────────────────────────────────

namespace {

// The result before any arithmetic: every number NaN (the half-life +inf)
// and n_obs the length.
CointResult coint_blank(std::size_t n) {
    CointResult r;
    r.intercept     = kNaN;
    r.hedge_ratio   = kNaN;
    r.adf_statistic = kNaN;
    r.optimal_lag   = 0;
    r.p_value       = kNaN;
    r.cv_1pct       = kNaN;
    r.cv_5pct       = kNaN;
    r.cv_10pct      = kNaN;
    r.half_life     = kInf;
    // Public struct field (int) -- checked-narrowed rather than silently
    // wrapped, so an astronomically large n fails loud instead of storing
    // a wrong (wrapped) observation count.
    r.n_obs         = numerics::checked_narrow_to_int(n, "engle_granger: n_obs");
    r.cointegrated  = false;
    return r;
}

// A batch worker owns one spread buffer per lane. Every observation
// must be overwritten even after a singular fit on a previous pair.
const double* fit_spread(CointResult& r, const double* y, const double* x,
                         std::size_t n, AdfScratch& scratch) {
    const auto fit = shifted_ols(y, x, n);
    r.intercept = fit.intercept;
    r.hedge_ratio = fit.slope;
    double* spread = at_least(scratch.spread, n);
    if (fit.valid) {
        for (std::size_t i = 0; i < n; ++i) spread[i] = fit.residual(y[i], x[i]);
    } else {
        std::fill_n(spread, n, kNaN);
    }
    return spread;
}

// Steps 3 and 4, from the ADF result on the residuals of step 1.
void coint_finish(CointResult& r, const AdfResult& adf, const AdfScratch& scratch,
                  std::size_t n) {
    r.adf_statistic = adf.statistic;
    r.optimal_lag   = adf.optimal_lag;

    // ── Step 3: MacKinnon (2010) critical values and p-value ─────────────────
    // nobs-1, not nobs. statsmodels' coint() calls
    // mackinnoncrit(..., nobs=nobs-1) with its own comment on the line --
    // "the -1 is to match egranger in Stata, I do not know why". This
    // kernel passed the full n, so even with correct coefficients it would
    // have evaluated the response surface at the wrong sample size. Both
    // halves are needed to agree with the Python fallback, which IS
    // statsmodels.
    const std::size_t cv_nobs = n - 1;  // callers return before here when n < 8
    r.cv_1pct  = mackinnon_cv(1.0,  cv_nobs);
    r.cv_5pct  = mackinnon_cv(5.0,  cv_nobs);
    r.cv_10pct = mackinnon_cv(10.0, cv_nobs);

    if (!std::isnan(adf.statistic)) {
        r.p_value     = mackinnon_pvalue(adf.statistic);
        r.cointegrated = (r.p_value < 0.05);
    }

    // ── Step 4: AR(1) half-life of the spread ────────────────────────────────
    r.half_life = ar1_halflife(scratch.spread.data(), scratch.dy.data(), n);
}

CointResult engle_granger_with(
    const double* y0, const double* y1, std::size_t n,
    int max_lag, bool use_aic, AdfScratch& scratch)
{
    CointResult r = coint_blank(n);
    if (n < 8) return r;

    // ── Step 1: OLS y0 = intercept + hedge_ratio * y1 ────────────────────────
    const double* spread = fit_spread(r, y0, y1, n, scratch);

    // ── Step 2: ADF test on the spread (OLS residuals) ───────────────────────
    // include_constant=false: statsmodels' coint() runs
    // adfuller(resid, regression="n") because a cointegrating regression's
    // residuals are mean-zero by construction. Fitting a second intercept
    // here spent a degree of freedom on a coefficient known to be zero and
    // moved the t-statistic, which is why this path and the statsmodels
    // fallback disagreed on essentially every input.
    const auto adf = adf_test_with(spread, n, max_lag, use_aic,
                                   /*include_constant=*/false, scratch);
    coint_finish(r, adf, scratch, n);
    return r;
}

// What one thread of batch_engle_granger works in: a scalar scratch per
// lane, and the four lanes' selection designs interleaved.
struct QuadScratch {
    AdfScratch          lanes[4];
    std::vector<double> design;     // 4 * T * k, A[4 * (c * T + i) + l]
    std::vector<double> response;   // 4 * T
    std::vector<double> reflector;  // two reflectors, 8 * T
};

// engle_granger_with on four pairs of one length, each to its own bits.
//
// The selection sweep is the cost of a test -- one Householder QR of a
// T x (lag cap + 1) design -- and every pair of a scan has the same T and
// cap, so the four factorizations run in the four lanes of one AVX2
// register, each lane the scalar operations in the scalar order
// (nested_rss_quad_avx2). Everything else -- the OLS, the plan, the report
// refit and the half-life -- is the scalar code per lane. A lane with an
// early answer sends its group to the scalar sweep, and so does a
// factorization reaching a reflection the scalar code would skip, which
// rebuilds each lane's own design first.
void engle_granger_quad(const double* const* y0, const double* const* y1, std::size_t n,
                        int max_lag, bool use_aic, QuadScratch& q, CointResult* out) {
    if (n < 8) {
        for (int l = 0; l < 4; ++l)
            out[l] = engle_granger_with(y0[l], y1[l], n, max_lag, use_aic, q.lanes[l]);
        return;
    }
    const double* spread[4];
    AdfPlan    plan[4];
    bool       all_sweep = true;
    for (int l = 0; l < 4; ++l) {
        out[l] = coint_blank(n);
        spread[l] = fit_spread(out[l], y0[l], y1[l], n, q.lanes[l]);
        plan[l] = adf_plan(spread[l], n, max_lag, false, q.lanes[l]);
        all_sweep = all_sweep && !plan[l].done;
    }
    AdfResult adf[4];
    if (all_sweep) {
        int T = 0, k = 0;
        adf_selection_shape(n, plan[0], T, k);
        const std::size_t T_sz = static_cast<std::size_t>(T);
        const std::size_t cells = numerics::checked_mul(T_sz, static_cast<std::size_t>(k),
                                                        "batch_engle_granger: design size");
        double* const A = at_least(q.design, numerics::checked_mul(cells, std::size_t{4},
                                                                   "batch_engle_granger: design size"));
        double* const b = at_least(q.response, 4 * T_sz);
        double* const v = at_least(q.reflector, 8 * T_sz);
        for (int l = 0; l < 4; ++l) {
            const std::size_t lane = static_cast<std::size_t>(l);
            fill_selection_design(spread[l], q.lanes[l].dy.data(), plan[l], false, T,
                                  A + lane, b + lane, 4);
            size_selection_verdicts(k, q.lanes[l]);
        }
        if (nested_rss_quad_avx2(A, b, T, k, v)) {
            const int kk = k < T ? k : T;
            for (int l = 0; l < 4; ++l) {
                double* const        rss       = q.lanes[l].rss.data();
                unsigned char* const full_rank = q.lanes[l].full_rank.data();
                for (int j = 0; j <= k; ++j) { rss[j] = kNaN; full_rank[j] = 0; }
                const std::size_t lane = static_cast<std::size_t>(l);
                qr::nested_rss_from_factor(
                    [&](int j) {
                        const std::size_t jj = static_cast<std::size_t>(j);
                        return A[4 * (jj * T_sz + jj) + lane];
                    },
                    [&](int i) { return b[4 * static_cast<std::size_t>(i) + lane]; },
                    T, kk, rss, full_rank, kNestedRankTol);
            }
            for (int l = 0; l < 4; ++l)
                adf[l] = adf_finish(spread[l], n, plan[l], use_aic, false,
                                    q.lanes[l]);
        } else {
            for (int l = 0; l < 4; ++l)
                adf[l] = adf_sweep(spread[l], n, plan[l], use_aic, false, q.lanes[l]);
        }
    } else {
        for (int l = 0; l < 4; ++l)
            adf[l] = plan[l].done ? plan[l].result
                                  : adf_sweep(spread[l], n, plan[l], use_aic,
                                              false, q.lanes[l]);
    }
    for (int l = 0; l < 4; ++l) coint_finish(out[l], adf[l], q.lanes[l], n);
}

}  // namespace

CointResult engle_granger(
    const double* y0, const double* y1, std::size_t n,
    int max_lag, bool use_aic)
{
    AdfScratch scratch;
    return engle_granger_with(y0, y1, n, max_lag, use_aic, scratch);
}

// ── Public: batch_engle_granger ──────────────────────────────────────────────

void batch_engle_granger(
    const double* prices,
    std::size_t   n_tickers,
    std::size_t   n_bars,
    const int*    pairs,
    std::size_t   n_pairs,
    int           max_lag,
    bool          use_aic,
    double*       out)
{
    if (n_pairs == 0) return;

    // ── Validate before the region, where throwing is safe ─────────────────
    // An exception escaping an OpenMP structured block is undefined
    // behaviour, so every check that can fail on the caller's arguments
    // happens here, once, single-threaded.
    if (prices == nullptr || pairs == nullptr || out == nullptr)
        throw std::invalid_argument("batch_engle_granger: null pointer argument.");
    for (std::size_t i = 0; i < n_pairs; ++i) {
        const int a = pairs[i * 2];
        const int b = pairs[i * 2 + 1];
        if (a < 0 || b < 0 ||
            static_cast<std::size_t>(a) >= n_tickers ||
            static_cast<std::size_t>(b) >= n_tickers) {
            throw std::invalid_argument(
                "batch_engle_granger: pairs row " + std::to_string(i) +
                " references a ticker outside [0, " + std::to_string(n_tickers) + ").");
        }
    }
    // engle_granger narrows n to int for its own n_obs field. Hoisted here so
    // that throw is unreachable from inside the region.
    (void)numerics::checked_narrow_to_int(n_bars, "batch_engle_granger: bars per series");

    // With AVX2, the pairs go four at a time (engle_granger_quad) and any
    // left over one at a time; a work item is one group or one pair. Every
    // pair's row is its own bits either way, so neither the grouping nor
    // the thread that takes a group changes a number.
    const std::size_t n_groups = detect_isa_features().avx2 ? n_pairs / 4 : 0;
    const std::size_t grouped  = 4 * n_groups;
    const long long n_items_ll =
        static_cast<long long>(n_groups + (n_pairs - grouped));
    bool region_error = false;

#ifdef _OPENMP
    // schedule(guided), not static. Per-pair cost is not uniform -- the
    // automatic max-lag rule and the rank-deficiency early-outs mean some
    // pairs do materially less work than others -- and static assigns equal
    // iteration COUNTS up front with no rebalancing, so the region finishes
    // when its unluckiest thread does. guided hands out shrinking chunks on
    // demand, which also absorbs unequal threads (SMT siblings, hybrid
    // P/E cores, a cgroup CPU quota, another process on the box) without
    // assuming anything about the machine.
    const sqt::omp_policy::parallel_call omp_call(
        {n_pairs, static_cast<std::size_t>(n_items_ll)}, n_bars,
        sqt::omp_policy::cost::engle_granger);
    #pragma omp parallel reduction(||: region_error) \
        if(omp_call.parallel()) \
        num_threads(omp_call.threads())
#endif
    {
        // One set of buffers per thread, reused for every item it takes.
        // Empty until the first item sizes them, inside that item's try, so
        // an allocation failure is contained like any other.
        QuadScratch scratch;
        const auto series = [&](std::size_t pair, int side) {
            return prices + static_cast<std::size_t>(pairs[pair * 2 + side]) * n_bars;
        };
        const auto write = [&](std::size_t pair, const CointResult& r) {
            double* row = out + pair * static_cast<std::size_t>(kBatchCointCols);
            row[0]  = r.intercept;
            row[1]  = r.hedge_ratio;
            row[2]  = r.adf_statistic;
            row[3]  = static_cast<double>(r.optimal_lag);
            row[4]  = r.p_value;
            row[5]  = r.cv_1pct;
            row[6]  = r.cv_5pct;
            row[7]  = r.cv_10pct;
            row[8]  = r.half_life;
            row[9]  = static_cast<double>(r.n_obs);
            row[10] = r.cointegrated ? 1.0 : 0.0;
        };
#ifdef _OPENMP
        #pragma omp for schedule(guided)
#endif
        for (long long i = 0; i < n_items_ll; ++i) {
            try {
                const std::size_t item = static_cast<std::size_t>(i);
                if (item < n_groups) {
                    const std::size_t first = 4 * item;
                    const double* y0[4];
                    const double* y1[4];
                    for (std::size_t l = 0; l < 4; ++l) {
                        y0[l] = series(first + l, 0);
                        y1[l] = series(first + l, 1);
                    }
                    CointResult r[4];
                    engle_granger_quad(y0, y1, n_bars, max_lag, use_aic, scratch, r);
                    for (std::size_t l = 0; l < 4; ++l) write(first + l, r[l]);
                } else {
                    const std::size_t pair = grouped + (item - n_groups);
                    write(pair, engle_granger_with(series(pair, 0), series(pair, 1), n_bars,
                                                   max_lag, use_aic, scratch.lanes[0]));
                }
            } catch (...) {
                // Most likely std::bad_alloc on a design matrix. Contained
                // here and rethrown outside the region.
                region_error = true;
            }
        }
    }

    if (region_error) {
        throw std::runtime_error(
            "batch_engle_granger: a worker thread failed (most likely "
            "std::bad_alloc on a per-pair design matrix); rethrown here, "
            "outside the parallel region, because letting it escape the "
            "structured block is undefined behaviour.");
    }
}


// ── Kalman filters (time-varying hedge ratio) ─────────────────────────────────
//
// Sequential predict/update recursion -- state at t depends on state at
// t-1, so this can't be vectorized in plain numpy, same shape as the
// already-ported RSI/PSAR indicators. Matches _kalman_filter_1state /
// _kalman_filter_2state in analysis/cointegration.py exactly.

void kalman_filter_1state_into(
    const double* y, const double* x, std::size_t n,
    double delta, double observation_noise,
    double* beta, double* gain, double* innovation)
{
    if (!kalman_output_size(n, delta, observation_noise)) return;
    const double vw = delta / (1.0 - delta);
    double beta_prev = 0.0;
    double p_prev = kKalmanPriorVariance;

    for (std::size_t t = 0; t < n; ++t) {
        const double r = p_prev + vw;
        const double y_hat = beta_prev * x[t];
        const double q = r * x[t] * x[t] + observation_noise;
        const double e = y[t] - y_hat;
        const double k = r * x[t] / q;

        const double beta_t = beta_prev + k * e;
        const double p_t = r - k * x[t] * r;

        beta[t] = beta_t;
        gain[t] = k;
        innovation[t] = e;

        beta_prev = beta_t;
        p_prev = p_t;
    }
}

Kalman1StateResult kalman_filter_1state(
    const double* y, const double* x, std::size_t n,
    double delta, double observation_noise)
{
    Kalman1StateResult result;
    n = kalman_output_size(n, delta, observation_noise);
    result.beta.resize(n);
    result.gain.resize(n);
    result.innovation.resize(n);
    kalman_filter_1state_into(
        y, x, n, delta, observation_noise,
        result.beta.data(), result.gain.data(), result.innovation.data());
    return result;
}

void kalman_filter_2state_into(
    const double* y, const double* x, std::size_t n,
    double delta, double observation_noise,
    double* alpha, double* beta, double* gain, double* innovation)
{
    if (!kalman_output_size(n, delta, observation_noise)) return;
    const double vw = delta / (1.0 - delta);
    double alpha_prev = 0.0;
    double beta_prev = 0.0;
    double p00 = kKalmanPriorVariance, p01 = 0.0, p11 = kKalmanPriorVariance;

    for (std::size_t t = 0; t < n; ++t) {
        const double r00 = p00 + vw;
        const double r01 = p01;
        const double r11 = p11 + vw;

        const double xt = x[t];
        const double q = r00 + 2.0 * r01 * xt + r11 * xt * xt + observation_noise;
        const double e = y[t] - (alpha_prev + beta_prev * xt);

        const double rx0 = r00 + r01 * xt;
        const double rx1 = r01 + r11 * xt;
        const double k0 = rx0 / q;
        const double k1 = rx1 / q;

        const double alpha_t = alpha_prev + k0 * e;
        const double beta_t = beta_prev + k1 * e;

        const double p00_t = r00 - k0 * rx0;
        const double p01_t = r01 - k0 * rx1;
        const double p11_t = r11 - k1 * rx1;

        alpha[t] = alpha_t;
        beta[t] = beta_t;
        gain[t] = k1;
        innovation[t] = e;

        alpha_prev = alpha_t;
        beta_prev = beta_t;
        p00 = p00_t;
        p01 = p01_t;
        p11 = p11_t;
    }
}

Kalman2StateResult kalman_filter_2state(
    const double* y, const double* x, std::size_t n,
    double delta, double observation_noise)
{
    Kalman2StateResult result;
    n = kalman_output_size(n, delta, observation_noise);
    result.alpha.resize(n);
    result.beta.resize(n);
    result.gain.resize(n);
    result.innovation.resize(n);
    kalman_filter_2state_into(
        y, x, n, delta, observation_noise,
        result.alpha.data(), result.beta.data(), result.gain.data(), result.innovation.data());
    return result;
}

}  // namespace sqt
