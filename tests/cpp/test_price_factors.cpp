/**
 * C++ unit tests for the rolling price-factor kernels (sqt/price_factors.hpp).
 *
 * The Python-side tests hold every kernel to equity.price_factors' numpy
 * windows bit for bit on random panels with gaps. Asserted here: the head
 * of NaN before the first full window, the coverage rule, values with a
 * known answer (an exact beta, a new high, a constant series), that a
 * ticker's column does not depend on the others, and that the windows run
 * side by side (four to an AVX2 instruction, sixteen for the 52-week high)
 * give the bits of the one-window-at-a-time code, for every length of
 * window the pairwise sum treats differently and every count of windows
 * either side of a whole group.
 *
 * Run directly: build\tests\cpp\test_price_factors.exe, or via CTest.
 */

#include "sqt/price_factors.hpp"

#include "sqt/isa_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_tests_run = 0;
static int g_tests_failed = 0;

static void expect(bool condition, const char* what) {
    ++g_tests_run;
    if (!condition) {
        ++g_tests_failed;
        std::printf("  FAIL: %s\n", what);
    }
}

namespace {

const double kNaN = std::nan("");

std::vector<double> market_series(std::size_t T) {
    std::vector<double> m(T);
    for (std::size_t t = 0; t < T; ++t) m[t] = 0.01 * std::sin(0.7 * static_cast<double>(t));
    return m;
}

bool close(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

// Three tickers of noise with gaps, a late listing, a -100% day after two
// returns that overflow the running price, and a sign change of zero.
std::vector<double> gappy_panel(std::size_t T, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0004, 0.02);
    std::vector<double> r(3 * T);
    for (double& v : r) v = (rng() % 9 == 0) ? kNaN : normal(rng);
    for (std::size_t t = 0; t < T / 3; ++t) r[t] = kNaN;
    if (T > 12) {
        r[T + 3] = 1e200;
        r[T + 5] = 1e200;
        r[T + 9] = -1.0;
        r[2 * T + 4] = -0.0;
    }
    return r;
}

// The 52-week high one window at a time, as the kernel computed it before
// its windows ran side by side.
std::vector<double> high_reference(const std::vector<double>& r, std::size_t T,
                                   std::size_t N, std::size_t window, std::size_t need) {
    std::vector<double> out(T * N, kNaN);
    for (std::size_t j = 0; j < N; ++j) {
        const double* y = r.data() + j * T;
        for (std::size_t end = window - 1; end < T; ++end) {
            const std::size_t s = end + 1 - window;
            std::size_t n = 0;
            double price = 0.0, peak = 0.0;
            for (std::size_t i = 0; i < window; ++i) {
                const bool present = !std::isnan(y[s + i]);
                n += present ? 1 : 0;
                const double g = present ? 1.0 + y[s + i] : 1.0;
                price = i == 0 ? g : price * g;
                peak = i == 0 ? price : std::max(peak, price);
            }
            out[j * T + end] = (n >= need && peak > 0.0) ? price / peak : kNaN;
        }
    }
    return out;
}

}  // namespace

static void test_low_volatility() {
    std::printf("test_low_volatility\n");
    const std::size_t T = 12, window = 5;
    std::vector<double> r(T);
    for (std::size_t t = 0; t < T; ++t) r[t] = (t % 2 == 0) ? 0.01 : -0.01;
    r[9] = kNaN;
    std::vector<double> out(T);
    sqt::rolling_low_volatility(r.data(), T, 1, window, 5, 2.0, out.data());
    bool head = true;
    for (std::size_t t = 0; t + 1 < window; ++t) head = head && std::isnan(out[t]);
    expect(head, "NaN before the first full window");
    // Rows 4 .. 8: five alternating values, mean +-0.002, ddof=1.
    const double mean = 0.01 / 5.0;
    const double ss = 3 * (0.01 - mean) * (0.01 - mean) + 2 * (-0.01 - mean) * (-0.01 - mean);
    expect(close(out[4], -std::sqrt(ss / 4.0) * 2.0, 1e-15), "row 4 is -sd * annualize");
    expect(std::isnan(out[9]) && std::isnan(out[11]), "a missing return fails need = 5");
}

static void test_low_beta_exact() {
    std::printf("test_low_beta_exact\n");
    const std::size_t T = 40, window = 20;
    const std::vector<double> m = market_series(T);
    std::vector<double> r(2 * T);
    for (std::size_t t = 0; t < T; ++t) {
        r[t] = 2.0 * m[t] + 0.001;  // beta 2
        r[T + t] = -0.5 * m[t];      // beta -0.5
    }
    r[T + 25] = kNaN;
    std::vector<double> out(2 * T);
    sqt::rolling_low_beta(r.data(), m.data(), T, 2, window, 18, out.data());
    expect(std::isnan(out[window - 2]) && !std::isnan(out[window - 1]), "first full window");
    expect(close(out[T - 1], -2.0, 1e-12), "-beta of 2m + c is -2");
    expect(close(out[T + T - 1], 0.5, 1e-12), "-beta of -0.5m is 0.5, with a gap");
    // A lone column gives the same values as the same column beside another.
    std::vector<double> alone(T);
    sqt::rolling_low_beta(r.data() + T, m.data(), T, 1, window, 18, alone.data());
    bool same = true;
    for (std::size_t t = 0; t < T; ++t)
        same = same && (alone[t] == out[T + t] || (std::isnan(alone[t]) && std::isnan(out[T + t])));
    expect(same, "a column does not depend on the others");
    // A flat market has no beta.
    std::vector<double> flat(T, 0.5);  // sums of 0.5 are exact
    sqt::rolling_low_beta(r.data(), flat.data(), T, 1, window, 3, out.data());
    expect(std::isnan(out[T - 1]), "zero market variance is NaN");
}

static void test_residual_momentum() {
    std::printf("test_residual_momentum\n");
    const std::size_t T = 60, window = 30, formation = 25;
    const std::vector<double> m = market_series(T);
    std::vector<double> r(T);
    for (std::size_t t = 0; t < T; ++t)
        r[t] = 1.5 * m[t] + 0.002 + 0.001 * std::cos(1.3 * static_cast<double>(t));
    std::vector<double> seq(T), pw(T);
    sqt::rolling_residual_momentum(r.data(), m.data(), T, 1, window, formation, 24, 20, true,
                                   seq.data());
    sqt::rolling_residual_momentum(r.data(), m.data(), T, 1, window, formation, 24, 20, false,
                                   pw.data());
    expect(std::isnan(seq[window - 2]) && !std::isnan(seq[window - 1]), "first full window");
    expect(seq[T - 1] > 0.0, "a positive drift net of the market scores positive");
    expect(close(seq[T - 1], pw[T - 1], 1e-9), "the two orders agree to round-off");
    // Exactly r = beta m: zero residual spread is NaN.
    std::vector<double> pure(T);
    for (std::size_t t = 0; t < T; ++t) pure[t] = 0.5 * static_cast<double>(t % 7) - 1.0;
    std::vector<double> mk(pure);
    sqt::rolling_residual_momentum(pure.data(), mk.data(), T, 1, window, formation, 3, 2, true,
                                   seq.data());
    expect(std::isnan(seq[T - 1]), "no idiosyncratic spread is NaN");
}

static void test_high_52w() {
    std::printf("test_high_52w\n");
    const std::size_t T = 10, window = 4;
    const std::vector<double> r = {0.1, 0.1, 0.1, 0.1, -0.5, 0.0, kNaN, 0.2, -1.0, 0.1};
    std::vector<double> out(T);
    sqt::rolling_high_52w_proximity(r.data(), T, 1, window, 3, out.data());
    expect(std::isnan(out[2]), "NaN before the first full window");
    expect(out[3] == 1.0, "a new high is 1");
    expect(close(out[4], 0.5, 1e-15), "down 50% from the high");
    expect(out[7] == 1.0, "a missing return compounds as 0: 0.5, 0.5, 0.5, 0.6 is a high");
    expect(out[9] == 0.0, "a -100% return leaves a price of 0");
    std::vector<double> sparse(T, kNaN);
    sqt::rolling_high_52w_proximity(sparse.data(), T, 1, window, 1, out.data());
    expect(std::isnan(out[T - 1]), "no returns at all is NaN");
}

// Each kernel once with the CPU's own instruction set and once forced onto
// the scalar code: the same bits. Windows of 1, under 8, 8, a pairwise leaf
// of 64 and of 128, a split at 129 and 252; for each, history lengths that
// leave 1 to 21 windows, so a group of four or sixteen is whole, partial or
// absent.
static void test_windows_side_by_side_are_the_one_at_a_time_bits() {
    std::printf("test_windows_side_by_side_are_the_one_at_a_time_bits\n");
    const std::size_t windows[] = {1, 5, 8, 64, 128, 129, 252};
    bool low_vol = true, beta = true, resid = true, high = true;
    unsigned seed = 1;
    for (const std::size_t window : windows) {
        for (std::size_t extra = 1; extra <= 21; extra += 4) {
            const std::size_t T = window - 1 + extra, N = 3;
            const std::vector<double> r = gappy_panel(T, seed++);
            const std::vector<double> m = market_series(T);
            const std::size_t formation = window > 21 ? window - 21 : window;
            const std::size_t need = std::max<std::size_t>(2, window * 3 / 4);
            std::vector<double> lanes(T * N), scalar(T * N);
            for (int pass = 0; pass < 2; ++pass) {
                if (pass == 1) sqt::force_isa_features_for_testing({false, false});
                std::vector<double>& out = pass == 0 ? lanes : scalar;
                std::vector<double> v(T * N), b(T * N), seq(T * N), pw(T * N);
                sqt::rolling_low_volatility(r.data(), T, N, window, need, 15.9, v.data());
                sqt::rolling_low_beta(r.data(), m.data(), T, N, window, 3, b.data());
                sqt::rolling_residual_momentum(r.data(), m.data(), T, N, window, formation, 3,
                                               2, true, seq.data());
                sqt::rolling_residual_momentum(r.data(), m.data(), T, N, window, formation, 3,
                                               2, false, pw.data());
                out = v;
                out.insert(out.end(), b.begin(), b.end());
                out.insert(out.end(), seq.begin(), seq.end());
                out.insert(out.end(), pw.begin(), pw.end());
            }
            const std::vector<double> want = high_reference(r, T, N, window, need);
            std::vector<double> h(T * N);
            sqt::rolling_high_52w_proximity(r.data(), T, N, window, need, h.data());
            high = high && same_bits(h, want);  // still forced onto the scalar code
            sqt::reset_isa_features_override_for_testing();
            sqt::rolling_high_52w_proximity(r.data(), T, N, window, need, h.data());
            high = high && same_bits(h, want);
            const std::size_t part = T * N;
            const auto slice = [&](const std::vector<double>& x, std::size_t k) {
                return std::vector<double>(x.begin() + static_cast<std::ptrdiff_t>(k * part),
                                           x.begin() + static_cast<std::ptrdiff_t>((k + 1) * part));
            };
            low_vol = low_vol && same_bits(slice(lanes, 0), slice(scalar, 0));
            beta = beta && same_bits(slice(lanes, 1), slice(scalar, 1));
            resid = resid && same_bits(slice(lanes, 2), slice(scalar, 2)) &&
                    same_bits(slice(lanes, 3), slice(scalar, 3));
        }
    }
    expect(low_vol, "low volatility: four windows at once are the scalar bits");
    expect(beta, "low beta: four windows at once are the scalar bits");
    expect(resid, "residual momentum, both orders: four windows at once are the scalar bits");
    expect(high, "52-week high: sixteen windows at once, on either path, are the one-window "
                 "loop's bits");
}

static void test_short_histories_and_partial_simd_groups() {
    constexpr std::size_t columns = 3, window = 12;
    for (std::size_t t = window - 1; t <= window + 5; ++t) {
        const auto market = market_series(t);
        std::vector<double> values(t * columns), out(t * columns, 0.0);
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = 0.6 * market[i % t] + 0.002 * std::sin(1.3 * i);
        for (const std::size_t formation : {3u, 12u}) {
            sqt::rolling_residual_momentum(values.data(), market.data(), t, columns,
                                           window, formation, 3, 2, true, out.data());
            bool same = true;
            for (std::size_t j = 0; j < columns; ++j) {
                for (std::size_t i = 0; i < t; ++i) {
                    const double got = out[j * t + i];
                    if (i + 1 < window) {
                        same = same && std::isnan(got);
                    } else {
                        std::vector<double> reference(window);
                        const auto start = i + 1 - window;
                        sqt::rolling_residual_momentum(
                            values.data() + j * t + start, market.data() + start, window,
                            1, window, formation, 3, 2, true, reference.data());
                        same = same && reference.back() == got;
                    }
                }
            }
            expect(same, "one-window, grouped and tail residuals agree exactly");
        }
    }
}

int main() {
    test_short_histories_and_partial_simd_groups();
    test_low_volatility();
    test_low_beta_exact();
    test_residual_momentum();
    test_high_52w();
    test_windows_side_by_side_are_the_one_at_a_time_bits();
    std::printf("\n%d tests, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
