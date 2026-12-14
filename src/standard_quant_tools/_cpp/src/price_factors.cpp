#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/price_factors.hpp"

#include "sqt/numerics.hpp"
#include "sqt/numpy_sum.hpp"
#include "sqt/omp_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sqt {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Serial cost of one unit, one row of one window of one ticker, measured
// through the library on one thread at 1,500 dates x 500 tickers (Intel
// i7-13620H, MSVC /arch:AVX2): 1.7, 2.6, 2.8 and 1.4 ns.
constexpr omp_policy::serial_cost kLowVolatilityCost{1.7, 0.0};
constexpr omp_policy::serial_cost kBetaCost{2.6, 0.0};
constexpr omp_policy::serial_cost kResidualCost{2.8, 0.0};
constexpr omp_policy::serial_cost kHighCost{1.4, 0.0};

#ifdef _OPENMP
inline int thread_budget() {
    return omp_policy::max_threads() > 0 ? omp_policy::max_threads()
                                         : omp_get_max_threads();
}
#endif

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

// Per-thread scratch: `doubles` and `words` values for each thread, laid out
// before the region so nothing inside it allocates.
struct Scratch {
    std::vector<double> doubles;
    std::vector<std::uint64_t> words;
    std::size_t n_doubles;
    std::size_t n_words;

    Scratch(int threads, std::size_t per_doubles, std::size_t per_words)
        : doubles(per_doubles * static_cast<std::size_t>(threads)),
          words(per_words * static_cast<std::size_t>(threads)),
          n_doubles(per_doubles),
          n_words(per_words) {}
};

// Runs body(column, doubles, words) for every ticker, in parallel when the
// work is worth it, each call with its own thread's scratch.
template <typename Body>
void each_ticker(std::size_t N, std::size_t units_per_ticker, omp_policy::serial_cost cost,
                 std::size_t per_doubles, std::size_t per_words, const Body& body) {
    const omp_policy::parallel_call call(N, units_per_ticker, cost);
#ifdef _OPENMP
    const int threads = call.parallel() ? thread_budget() : 1;
#else
    const int threads = 1;
#endif
    Scratch scratch(threads, per_doubles, per_words);
    double* const d_data = scratch.doubles.data();
    std::uint64_t* const w_data = scratch.words.data();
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
// means, NaN unless there are 3 pairs and sxx > 0. Every sum is pairwise,
// numpy's order down a contiguous window.
double window_beta(const double* xs, const double* ys, const std::uint64_t* keep,
                   std::size_t s, std::size_t window, std::uint64_t n) {
    const double count = static_cast<double>(n);
    const double* wx = xs + s;
    const double* wy = ys + s;
    const std::uint64_t* wk = keep + s;
    const double mx = numpy_sum::pairwise([&](std::size_t i) { return wx[i]; }, 0, window) /
                      count;
    const double my = numpy_sum::pairwise([&](std::size_t i) { return wy[i]; }, 0, window) /
                      count;
    const double sxx = numpy_sum::pairwise(
        [&](std::size_t i) {
            const double dx = masked(wx[i] - mx, wk[i]);
            return dx * dx;
        },
        0, window);
    const double sxy = numpy_sum::pairwise(
        [&](std::size_t i) {
            const double dx = masked(wx[i] - mx, wk[i]);
            const double dy = masked(wy[i] - my, wk[i]);
            return dx * dy;
        },
        0, window);
    const double beta = sxy / sxx;
    return (n >= 3 && sxx > 0.0) ? beta : kNaN;
}

}  // namespace

void rolling_low_volatility(const double* returns, std::size_t T, std::size_t N,
                            std::size_t window, std::size_t need, double annualize,
                            double* out) {
    if (window == 0 || N == 0) return;
    const std::size_t windows = T >= window ? T - window + 1 : 0;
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
        for (std::size_t s = 0; s < windows; ++s) {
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
            const double sd = std::sqrt(
                ss / static_cast<double>(static_cast<long long>(n) - 1));
            col[s + window - 1] = n >= need ? (-sd) * annualize : kNaN;
        }
    });
}

void rolling_low_beta(const double* returns, const double* market, std::size_t T,
                      std::size_t N, std::size_t window, std::size_t need, double* out) {
    if (window == 0 || N == 0) return;
    const std::size_t windows = T >= window ? T - window + 1 : 0;
    each_ticker(N, windows * window, kBetaCost, 2 * T, 2 * T + 1,
                [&](std::size_t j, double* doubles, std::uint64_t* words) {
        double* xs = doubles;
        double* ys = doubles + T;
        std::uint64_t* keep = words;
        std::uint64_t* count = words + T;
        pair_columns(returns + j * T, market, T, xs, ys, keep, count);
        double* col = out + j * T;
        fill_nan_head(col, T, window);
        for (std::size_t s = 0; s < windows; ++s) {
            const std::uint64_t n = count[s + window] - count[s];
            const double beta = window_beta(xs, ys, keep, s, window, n);
            col[s + window - 1] = n >= need ? -beta : kNaN;
        }
    });
}

void rolling_residual_momentum(const double* returns, const double* market,
                               std::size_t T, std::size_t N, std::size_t window,
                               std::size_t formation, std::size_t need_fit,
                               std::size_t need_form, bool sequential_formation,
                               double* out) {
    if (window == 0 || N == 0) return;
    if (formation > window) formation = window;
    const std::size_t windows = T >= window ? T - window + 1 : 0;
    each_ticker(N, windows * (window + formation), kResidualCost, 3 * T, 2 * T + 1,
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
        for (std::size_t s = 0; s < windows; ++s) {
            const std::uint64_t n = count[s + window] - count[s];
            const std::uint64_t nf = count[s + formation] - count[s];
            const double beta = window_beta(xs, ys, keep, s, window, n);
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
            const double sd =
                std::sqrt(ss / static_cast<double>(static_cast<long long>(nf) - 1));
            const double score = total / sd;
            const bool ok = n >= need_fit && nf >= need_form &&
                            numerics::is_finite(beta) && sd > 0.0;
            col[s + window - 1] = ok ? score : kNaN;
        }
    });
}

void rolling_high_52w_proximity(const double* returns, std::size_t T, std::size_t N,
                                std::size_t window, std::size_t need, double* out) {
    if (window == 0 || N == 0) return;
    const std::size_t windows = T >= window ? T - window + 1 : 0;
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
        for (std::size_t s = 0; s < windows; ++s) {
            const double* g = growth + s;
            double price = g[0];
            double peak = price;
            for (std::size_t i = 1; i < window; ++i) {
                price *= g[i];
                peak = std::max(peak, price);
            }
            const std::uint64_t n = count[s + window] - count[s];
            const double ratio = price / peak;
            col[s + window - 1] = (n >= need && peak > 0.0) ? ratio : kNaN;
        }
    });
}

}  // namespace sqt
