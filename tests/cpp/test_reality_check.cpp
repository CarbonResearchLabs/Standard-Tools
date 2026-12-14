/**
 * C++ unit tests for sqt::reality_check_draws and the numpy summation
 * orders it relies on (sqt/numpy_sum.hpp).
 *
 * The Python-side tests hold the kernel to _rc_bootstrap_means' numpy loop
 * bit for bit on random data. Asserted here: the two summation orders on
 * values chosen so that order changes the answer, a draw written out
 * longhand for several columns and for one, and the standard error.
 *
 * Run directly: build\tests\cpp\test_reality_check.exe, or via CTest.
 */

#include "sqt/numpy_sum.hpp"
#include "sqt/reality_check.hpp"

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

static void test_the_two_orders() {
    std::printf("test_the_two_orders\n");
    // 1 is lost next to 1e16 when added in sequence; pairwise, the first
    // eight are four pairs and the ninth is added to their total.
    const std::vector<double> a = {1e16, 1.0, -1e16, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0};
    const auto at = [&](std::size_t i) { return a[i]; };
    expect(sqt::numpy_sum::sequential(at, a.size()) == 2.0, "sequential: 1e16 + 1 is 1e16");
    expect(sqt::numpy_sum::pairwise(at, 0, a.size()) == 1.0,
           "pairwise: (1e16 + 1) + (-1e16 + 1) is 0, then + 1");
    expect(sqt::numpy_sum::contiguous(at, a.size()) == 1.0, "contiguous is pairwise");
    expect(sqt::numpy_sum::contiguous(at, a.size(), 0) == 1.0,
           "unbuffered contiguous is pairwise");
    // Past the buffer the orders differ. Nine values and a buffer of 4:
    // three buffers summed left to right (each under eight values), then
    // their sums added in order.
    expect(sqt::numpy_sum::contiguous(at, a.size(), 4) == 2.0,
           "buffers of 4: the first buffer loses the 1 beside 1e16 and sums to 1, then + 0 + 1");
    // Under eight values pairwise is the plain sum.
    expect(sqt::numpy_sum::pairwise(at, 0, 4) == sqt::numpy_sum::sequential(at, 4),
           "pairwise under 8 values is sequential");
    expect(std::signbit(sqt::numpy_sum::sequential(at, 0)), "an empty sum is -0.0");
}

static void test_a_draw_written_out() {
    std::printf("test_a_draw_written_out\n");
    // Three starts, two columns; a draw of three blocks (two whole and the
    // cut tail).
    const std::vector<double> block = {0.1, -0.2, 0.3, 0.05, -0.4, 0.25};
    const std::vector<double> tail = {0.01, 0.02, -0.03, 0.04, 0.05, -0.06};
    const std::vector<long long> starts = {2, 0, 1, 1, 1, 2};
    std::vector<double> draws(4), errors(4);
    const double scale = 1.25;
    sqt::reality_check_draws(block.data(), tail.data(), 3, 2, starts.data(), 2, 3, 2, 5,
                             13, scale, 0, draws.data(), errors.data());
    for (int c = 0; c < 2; ++c) {
        const double total = (block[2 * 2 + c] + block[0 * 2 + c]) + tail[1 * 2 + c];
        expect(draws[c] == (scale * total) / 13.0, "draw 0 is (scale * total) / n");
        const double m0 = block[2 * 2 + c] / 5.0;
        const double m1 = block[0 * 2 + c] / 5.0;
        const double mu = (m0 + m1) / 2.0;
        const double var = ((m0 - mu) * (m0 - mu) + (m1 - mu) * (m1 - mu)) / 1.0;
        expect(errors[c] == scale * std::sqrt((var * 5.0) / 13.0),
               "error 0 is scale * sqrt(var * block_size / n)");
    }
    const double second = (block[1 * 2 + 1] + block[1 * 2 + 1]) + tail[2 * 2 + 1];
    expect(draws[3] == (scale * second) / 13.0, "draw 1, column 1");
}

static void test_one_column_is_summed_pairwise() {
    std::printf("test_one_column_is_summed_pairwise\n");
    // Ten blocks of one column: the nine whole ones are summed pairwise,
    // so the 1s survive beside 1e16.
    const std::vector<double> block = {1e16, 1.0, -1e16, 0.0};
    const std::vector<double> tail = {0.0, 0.0, 0.0, 0.0};
    const std::vector<long long> starts = {0, 1, 2, 1, 3, 3, 3, 3, 1, 3};
    double draw = 0.0;
    sqt::reality_check_draws(block.data(), tail.data(), 4, 1, starts.data(), 1, 10, 9, 1,
                             1, 1.0, 0, &draw, nullptr);
    expect(draw == 1.0, "one column: the 1s beside 1e16 survive, as in numpy");
}

static void test_threads_do_not_change_a_bit() {
    std::printf("test_threads_do_not_change_a_bit\n");
    // Enough draws to go parallel where OpenMP is on; each draw is checked
    // against the same draw computed alone.
    const std::size_t n_starts = 50, k = 7, n_blocks = 6, n_draws = 3000;
    std::vector<double> block(n_starts * k), tail(n_starts * k);
    for (std::size_t i = 0; i < block.size(); ++i) {
        block[i] = std::sin(0.37 * static_cast<double>(i));
        tail[i] = std::cos(0.11 * static_cast<double>(i));
    }
    std::vector<long long> starts(n_draws * n_blocks);
    for (std::size_t i = 0; i < starts.size(); ++i)
        starts[i] = static_cast<long long>((i * 7919) % n_starts);
    std::vector<double> draws(n_draws * k), errors(n_draws * k);
    sqt::reality_check_draws(block.data(), tail.data(), n_starts, k, starts.data(), n_draws,
                             n_blocks, 5, 4, 23, 1.1, 0, draws.data(), errors.data());
    bool same = true;
    for (std::size_t d = 0; d < n_draws; d += 97) {
        std::vector<double> one(k), one_err(k);
        sqt::reality_check_draws(block.data(), tail.data(), n_starts, k,
                                 starts.data() + d * n_blocks, 1, n_blocks, 5, 4, 23, 1.1, 0,
                                 one.data(), one_err.data());
        for (std::size_t c = 0; c < k; ++c)
            same = same && one[c] == draws[d * k + c] && one_err[c] == errors[d * k + c];
    }
    expect(same, "a draw in a batch is the draw computed alone");
}

int main() {
    test_the_two_orders();
    test_a_draw_written_out();
    test_one_column_is_summed_pairwise();
    test_threads_do_not_change_a_bit();
    std::printf("\n%d tests, %d failed\n", g_tests_run, g_tests_failed);
    return g_tests_failed == 0 ? 0 : 1;
}
