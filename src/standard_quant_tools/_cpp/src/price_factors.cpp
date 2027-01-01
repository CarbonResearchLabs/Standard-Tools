#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/price_factors.hpp"

#include "sqt/isa_dispatch.hpp"
#include "sqt/numerics.hpp"
#include "sqt/numpy_sum.hpp"
#include "sqt/omp_policy.hpp"
#include "sqt/panel_avx2.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sqt {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Serial cost of one unit, one row of one window of one ticker, measured
// through the library on one thread as the slope of time against units at
// 400 dates x 1-16 tickers, the default windows (63 for low volatility, 252
// for the rest), 20 us - 1 ms of work (Intel i7-13620H, MSVC /arch:AVX2,
// the AVX2 lanes): 0.59-0.72, 0.76-1.07, 0.56-0.89 and 0.15-0.21 ns, the
// low end taken. One window at a time they measured 1.1-1.8, 2.2-3.9,
// 2.0-3.7 and 1.1-1.3 ns.
constexpr omp_policy::serial_cost kLowVolatilityCost{0.6, 0.0};
constexpr omp_policy::serial_cost kBetaCost{0.8, 0.0};
constexpr omp_policy::serial_cost kResidualCost{0.6, 0.0};
constexpr omp_policy::serial_cost kHighCost{0.15, 0.0};

// numpy's where(mask, x, 0.0) without a branch: x's bits ANDed with all
// ones (kept) or zero (+0.0, numpy's 0.0). MSVC compiles a ?: on doubles in
// a loop like this one into a jump.
inline std::uint64_t keep_if(bool present) noexcept {
    return std::uint64_t{0} - static_cast<std::uint64_t>(present);
}

inline double masked(double x, std::uint64_t keep) noexcept {
    std::uint64_t b;
    std::memcpy(&b, &x, sizeof b);
    b &= keep;
    double out;
    std::memcpy(&out, &b, sizeof out);
    return out;
}

// All four factors have the same warm-up. Avoid allocating or filling
// per-ticker buffers when not even one window fits.
std::size_t window_count(std::size_t T, std::size_t N, std::size_t window, double* out) {
    if (window == 0 || T == 0 || N == 0) return 0;
    if (T < window) {
        std::fill_n(out, numerics::checked_mul(T, N, "price factors"), kNaN);
        return 0;
    }
    return T - window + 1;
}

// Runs body(column, doubles, words) for every ticker, in parallel when the
// work is worth it, each call with its own thread's scratch.
template <typename Body>
void each_ticker(std::size_t N, std::size_t units_per_ticker, omp_policy::serial_cost cost,
                 std::size_t per_doubles, std::size_t per_words, const Body& body) {
    const omp_policy::parallel_call call(N, units_per_ticker, cost);
#ifdef _OPENMP
    const int threads = call.threads();
#else
    const int threads = 1;
#endif
    // Each worker fills its column arrays and prefix counts before use.
    // Allocate before the OpenMP region so allocation failures propagate,
    // but leave first touch to the workers instead of zeroing serially.
    const auto team = static_cast<std::size_t>(threads);
    std::unique_ptr<double[]> doubles(
        new double[numerics::checked_mul(per_doubles, team, "price factor values")]);
    std::unique_ptr<std::uint64_t[]> words(
        new std::uint64_t[numerics::checked_mul(per_words, team, "price factor counts")]);
    double* const d_data = doubles.get();
    std::uint64_t* const w_data = words.get();
    const long long n_ll = static_cast<long long>(N);
#ifdef _OPENMP
    #pragma omp parallel for schedule(guided) if (call.parallel()) num_threads(threads)
#endif
    for (long long j = 0; j < n_ll; ++j) {
#ifdef _OPENMP
        const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
#else
        const std::size_t tid = 0;
#endif
        body(static_cast<std::size_t>(j), d_data + tid * per_doubles,
             w_data + tid * per_words);
    }
}

void fill_nan_head(double* col, std::size_t T, std::size_t window) {
    const std::size_t head = std::min(T, window - 1);
    for (std::size_t t = 0; t < head; ++t) col[t] = kNaN;
}

// The ticker's and the market's values where both are present (+0.0
// elsewhere), the pair masks, and the running count of pairs: count[t] is
// the number of pairs in rows 0 .. t - 1.
void pair_columns(const double* y, const double* x, std::size_t T, double* xs,
                  double* ys, std::uint64_t* keep, std::uint64_t* count) {
    count[0] = 0;
    for (std::size_t i = 0; i < T; ++i) {
        const bool both = numerics::is_finite(y[i]) && numerics::is_finite(x[i]);
        keep[i] = keep_if(both);
        xs[i] = masked(x[i], keep[i]);
        ys[i] = masked(y[i], keep[i]);
        count[i + 1] = count[i] + static_cast<std::uint64_t>(both);
    }
}

// _beta_parts over rows s .. s + window - 1: sxy / sxx about the pair
// means. Every sum is pairwise, numpy's order down a contiguous window.
void window_beta_sums(const double* xs, const double* ys, const std::uint64_t* keep,
                      std::size_t s, std::size_t window, std::uint64_t n, double& sxx,
                      double& sxy) {
    const double count = static_cast<double>(n);
    const double* wx = xs + s;
    const double* wy = ys + s;
    const std::uint64_t* wk = keep + s;
    const double mx = numpy_sum::pairwise([&](std::size_t i) { return wx[i]; }, 0, window) /
                      count;
    const double my = numpy_sum::pairwise([&](std::size_t i) { return wy[i]; }, 0, window) /
                      count;
    sxx = numpy_sum::pairwise(
        [&](std::size_t i) {
            const double dx = masked(wx[i] - mx, wk[i]);
            return dx * dx;
        },
        0, window);
    sxy = numpy_sum::pairwise(
        [&](std::size_t i) {
            const double dx = masked(wx[i] - mx, wk[i]);
            const double dy = masked(wy[i] - my, wk[i]);
            return dx * dy;
        },
        0, window);
}

// The beta from its sums: NaN unless there are 3 pairs and sxx > 0.
double beta_of(double sxx, double sxy, std::uint64_t n) {
    const double beta = sxy / sxx;
    return (n >= 3 && sxx > 0.0) ? beta : kNaN;
}

// Windows taken four at a time on the AVX2 path (panel_avx2.hpp), one per
// lane; the windows left over, and every window without AVX2, run the
// scalar code, which gives the same bits.
constexpr std::size_t kLanes = 4;

// The pair counts of windows s .. s + kLanes - 1, and the same as doubles.
void lane_counts(const std::uint64_t* count, std::size_t s, std::size_t window,
                 std::uint64_t* n, double* n_double) {
    for (std::size_t l = 0; l < kLanes; ++l) {
        n[l] = count[s + l + window] - count[s + l];
        n_double[l] = static_cast<double>(n[l]);
    }
}

// Windows of the 52-week high run side by side, each its own running
// product and peak: kHighLanes independent multiply chains instead of one,
// on AVX2 (high_lanes_avx2) or in plain code the compiler vectorizes.
constexpr std::size_t kHighLanes = 16;

void high_lanes(const double* growth, std::size_t window, double* price, double* peak) {
    for (std::size_t l = 0; l < kHighLanes; ++l) {
        price[l] = growth[l];
        peak[l] = price[l];
    }
    for (std::size_t i = 1; i < window; ++i) {
        const double* g = growth + i;
        for (std::size_t l = 0; l < kHighLanes; ++l) {
            price[l] *= g[l];
            peak[l] = std::max(peak[l], price[l]);
        }
    }
}

// The proximity from a window's last price and its peak.
double high_proximity(double price, double peak, std::uint64_t n, std::size_t need) {
    const double ratio = price / peak;
    return (n >= need && peak > 0.0) ? ratio : kNaN;
}

}  // namespace

void rolling_low_volatility(const double* returns, std::size_t T, std::size_t N,
                            std::size_t window, std::size_t need, double annualize,
                            double* out) {
    const std::size_t windows = window_count(T, N, window, out);
    if (!windows) return;
    const bool lanes = detect_isa_features().avx2;
    // sd -> the factor, NaN under `need` returns.
    const auto value = [&](double ss, std::uint64_t n) {
        const double sd = std::sqrt(ss / static_cast<double>(static_cast<long long>(n) - 1));
        return n >= need ? (-sd) * annualize : kNaN;
    };
    each_ticker(N, windows * window, kLowVolatilityCost, T, 2 * T + 1,
                [&](std::size_t j, double* clean, std::uint64_t* words) {
        const double* y = returns + j * T;
        double* col = out + j * T;
        std::uint64_t* keep = words;
        std::uint64_t* count = words + T;
        count[0] = 0;
        for (std::size_t i = 0; i < T; ++i) {
            const bool present = numerics::is_finite(y[i]);
            keep[i] = keep_if(present);
            clean[i] = masked(y[i], keep[i]);
            count[i + 1] = count[i] + static_cast<std::uint64_t>(present);
        }
        fill_nan_head(col, T, window);
        std::size_t s = 0;
        if (lanes) {
            for (; s + kLanes <= windows; s += kLanes) {
                std::uint64_t n[kLanes];
                double n_double[kLanes], ss[kLanes];
                lane_counts(count, s, window, n, n_double);
                low_volatility_quad_avx2(clean + s, keep + s, window, n_double, ss);
                for (std::size_t l = 0; l < kLanes; ++l)
                    col[s + l + window - 1] = value(ss[l], n[l]);
            }
        }
        for (; s < windows; ++s) {
            const std::uint64_t n = count[s + window] - count[s];
            const double* w = clean + s;
            const std::uint64_t* k = keep + s;
            const double mean =
                numpy_sum::pairwise([&](std::size_t i) { return w[i]; }, 0, window) /
                static_cast<double>(n);
            const double ss = numpy_sum::pairwise(
                [&](std::size_t i) {
                    const double dev = masked(w[i] - mean, k[i]);
                    return dev * dev;
                },
                0, window);
            col[s + window - 1] = value(ss, n);
        }
    });
}

void rolling_low_beta(const double* returns, const double* market, std::size_t T,
                      std::size_t N, std::size_t window, std::size_t need, double* out) {
    const std::size_t windows = window_count(T, N, window, out);
    if (!windows) return;
    const bool lanes = detect_isa_features().avx2;
    each_ticker(N, windows * window, kBetaCost, 2 * T, 2 * T + 1,
                [&](std::size_t j, double* doubles, std::uint64_t* words) {
        double* xs = doubles;
        double* ys = doubles + T;
        std::uint64_t* keep = words;
        std::uint64_t* count = words + T;
        pair_columns(returns + j * T, market, T, xs, ys, keep, count);
        double* col = out + j * T;
        fill_nan_head(col, T, window);
        std::size_t s = 0;
        if (lanes) {
            for (; s + kLanes <= windows; s += kLanes) {
                std::uint64_t n[kLanes];
                double n_double[kLanes], sxx[kLanes], sxy[kLanes];
                lane_counts(count, s, window, n, n_double);
                beta_quad_avx2(xs + s, ys + s, keep + s, window, n_double, sxx, sxy);
                for (std::size_t l = 0; l < kLanes; ++l) {
                    const double beta = beta_of(sxx[l], sxy[l], n[l]);
                    col[s + l + window - 1] = n[l] >= need ? -beta : kNaN;
                }
            }
        }
        for (; s < windows; ++s) {
            const std::uint64_t n = count[s + window] - count[s];
            double sxx, sxy;
            window_beta_sums(xs, ys, keep, s, window, n, sxx, sxy);
            const double beta = beta_of(sxx, sxy, n);
            col[s + window - 1] = n >= need ? -beta : kNaN;
        }
    });
}

void rolling_residual_momentum(const double* returns, const double* market,
                               std::size_t T, std::size_t N, std::size_t window,
                               std::size_t formation, std::size_t need_fit,
                               std::size_t need_form, bool sequential_formation,
                               double* out) {
    if (formation > window) formation = window;
    const std::size_t windows = window_count(T, N, window, out);
    if (!windows) return;
    const bool lanes = detect_isa_features().avx2;
    // The score from a window's beta and its formation sums.
    const auto value = [&](double beta, double total, double ss, std::uint64_t n,
                           std::uint64_t nf) {
        const double sd = std::sqrt(ss / static_cast<double>(static_cast<long long>(nf) - 1));
        const double score = total / sd;
        const bool ok =
            n >= need_fit && nf >= need_form && numerics::is_finite(beta) && sd > 0.0;
        return ok ? score : kNaN;
    };
    // u holds just one formation period for each active lane. The two
    // cleaned return columns are the only arrays that need a full history.
    const std::size_t width = lanes && windows >= kLanes ? kLanes : 1;
    each_ticker(N, windows * (window + formation), kResidualCost,
                2 * T + width * formation, 2 * T + 1,
                [&](std::size_t j, double* doubles, std::uint64_t* words) {
        const double* y = returns + j * T;
        double* xs = doubles;
        double* ys = doubles + T;
        double* u = doubles + 2 * T;
        std::uint64_t* keep = words;
        std::uint64_t* count = words + T;
        pair_columns(y, market, T, xs, ys, keep, count);
        double* col = out + j * T;
        fill_nan_head(col, T, window);
        std::size_t s = 0;
        if (lanes) {
            for (; s + kLanes <= windows; s += kLanes) {
                std::uint64_t n[kLanes], nf[kLanes];
                double n_double[kLanes], nf_double[kLanes], sxx[kLanes], sxy[kLanes];
                double beta[kLanes], total[kLanes], ss[kLanes];
                lane_counts(count, s, window, n, n_double);
                lane_counts(count, s, formation, nf, nf_double);
                beta_quad_avx2(xs + s, ys + s, keep + s, window, n_double, sxx, sxy);
                for (std::size_t l = 0; l < kLanes; ++l) beta[l] = beta_of(sxx[l], sxy[l], n[l]);
                residual_quad_avx2(y + s, market + s, keep + s, formation, beta, nf_double,
                                   sequential_formation, u, total, ss);
                for (std::size_t l = 0; l < kLanes; ++l)
                    col[s + l + window - 1] = value(beta[l], total[l], ss[l], n[l], nf[l]);
            }
        }
        for (; s < windows; ++s) {
            const std::uint64_t n = count[s + window] - count[s];
            const std::uint64_t nf = count[s + formation] - count[s];
            double sxx, sxy;
            window_beta_sums(xs, ys, keep, s, window, n, sxx, sxy);
            const double beta = beta_of(sxx, sxy, n);
            // u = y - beta * m on the formation rows, +0.0 where a pair is
            // missing; computed from the raw values, as numpy did.
            for (std::size_t i = 0; i < formation; ++i)
                u[i] = masked(y[s + i] - beta * market[s + i], keep[s + i]);
            const std::uint64_t* k = keep + s;
            const auto u_at = [&](std::size_t i) { return u[i]; };
            const double total = sequential_formation
                                     ? numpy_sum::sequential(u_at, formation)
                                     : numpy_sum::pairwise(u_at, 0, formation);
            const double mean = total / static_cast<double>(nf);
            const auto dev_sq = [&](std::size_t i) {
                const double dev = masked(u[i] - mean, k[i]);
                return dev * dev;
            };
            const double ss = sequential_formation
                                  ? numpy_sum::sequential(dev_sq, formation)
                                  : numpy_sum::pairwise(dev_sq, 0, formation);
            col[s + window - 1] = value(beta, total, ss, n, nf);
        }
    });
}

void rolling_high_52w_proximity(const double* returns, std::size_t T, std::size_t N,
                                std::size_t window, std::size_t need, double* out) {
    const std::size_t windows = window_count(T, N, window, out);
    if (!windows) return;
    const bool avx2 = detect_isa_features().avx2;
    each_ticker(N, windows * window, kHighCost, T, T + 1,
                [&](std::size_t j, double* growth, std::uint64_t* count) {
        const double* y = returns + j * T;
        double* col = out + j * T;
        count[0] = 0;
        std::uint64_t one_bits;
        const double one = 1.0;
        std::memcpy(&one_bits, &one, sizeof one_bits);
        for (std::size_t i = 0; i < T; ++i) {
            // 1 + r where present, 1.0 where missing.
            const bool present = numerics::is_finite(y[i]);
            const std::uint64_t keep = keep_if(present);
            double g = masked(1.0 + y[i], keep);
            std::uint64_t b;
            std::memcpy(&b, &g, sizeof b);
            b |= one_bits & ~keep;
            std::memcpy(&g, &b, sizeof g);
            growth[i] = g;
            count[i + 1] = count[i] + static_cast<std::uint64_t>(present);
        }
        fill_nan_head(col, T, window);
        // std::max(peak, price) keeps peak on a tie and when price is NaN
        // (inf * 0 after a -100% return); peak itself is never NaN. Each
        // lane is that chain, so vectorized or not the bits are the same.
        std::size_t s = 0;
        for (; s + kHighLanes <= windows; s += kHighLanes) {
            double price[kHighLanes], peak[kHighLanes];
            if (avx2)
                high_lanes_avx2(growth + s, window, price, peak);
            else
                high_lanes(growth + s, window, price, peak);
            for (std::size_t l = 0; l < kHighLanes; ++l) {
                const std::uint64_t n = count[s + l + window] - count[s + l];
                col[s + l + window - 1] = high_proximity(price[l], peak[l], n, need);
            }
        }
        for (; s < windows; ++s) {
            const double* g = growth + s;
            double price = g[0];
            double peak = price;
            for (std::size_t i = 1; i < window; ++i) {
                price *= g[i];
                peak = std::max(peak, price);
            }
            const std::uint64_t n = count[s + window] - count[s];
            col[s + window - 1] = high_proximity(price, peak, n, need);
        }
    });
}

}  // namespace sqt
