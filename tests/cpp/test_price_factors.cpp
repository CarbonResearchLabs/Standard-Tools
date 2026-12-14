/**
 * C++ unit tests for the rolling price-factor kernels (sqt/price_factors.hpp).
 *
 * The Python-side tests hold every kernel to equity.price_factors' numpy
 * windows bit for bit on random panels with gaps. Asserted here: the head
 * of NaN before the first full window, the coverage rule, values with a
 * known answer (an exact beta, a new high, a constant series), and that a
 * ticker's column does not depend on the others.
 *
 * Run directly: build\tests\cpp\test_price_factors.exe, or via CTest.
 */

#include "sqt/price_factors.hpp"

#include <cmath>
#include <cstdio>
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

int main() {
    test_low_volatility();
    test_low_beta_exact();
    test_residual_momentum();
    test_high_52w();
    std::printf("\n%d tests, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
