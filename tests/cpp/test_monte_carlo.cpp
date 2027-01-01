/**
 * C++ unit tests for sqt::simulate_forward_paths (Monte Carlo moving-block
 * bootstrap kernel).
 *
 * Build (all platforms):
 *   cmake -B build -DSQT_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
 *   cmake --build build --config Release
 *
 * Run via CTest:
 *   ctest --test-dir build --config Release -V -R cpp_monte_carlo
 */

#include "sqt/monte_carlo.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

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


// ── Tests ─────────────────────────────────────────────────────────────────────

static void test_returns_correct_size() {
    std::vector<double> values(100, 0.001);
    auto result = sqt::simulate_forward_paths(
        values.data(), values.size(), 30, 200, 10, 10000.0, 1, true);
    CHECK(result.size() == 200 * 30);
}

static void test_empty_on_zero_horizon() {
    std::vector<double> values(100, 0.001);
    auto result = sqt::simulate_forward_paths(
        values.data(), values.size(), 0, 200, 10, 10000.0, 1, true);
    CHECK(result.empty());
}

static void test_empty_on_zero_simulations() {
    std::vector<double> values(100, 0.001);
    auto result = sqt::simulate_forward_paths(
        values.data(), values.size(), 30, 0, 10, 10000.0, 1, true);
    CHECK(result.empty());
}

static void test_empty_on_zero_history() {
    auto result = sqt::simulate_forward_paths(
        nullptr, 0, 30, 200, 10, 10000.0, 1, true);
    CHECK(result.empty());
}

static void test_empty_on_bad_block_size() {
    std::vector<double> values(20, 0.001);
    auto too_small = sqt::simulate_forward_paths(
        values.data(), values.size(), 30, 100, 0, 10000.0, 1, true);
    CHECK(too_small.empty());
    auto too_large = sqt::simulate_forward_paths(
        values.data(), values.size(), 30, 100, 21, 10000.0, 1, true);
    CHECK(too_large.empty());
}

static void test_empty_on_non_positive_initial_capital() {
    std::vector<double> values(20, 0.001);
    auto result = sqt::simulate_forward_paths(
        values.data(), values.size(), 30, 100, 5, 0.0, 1, true);
    CHECK(result.empty());
}

static void test_constant_returns_deterministic_compounding() {
    // Every historical bar has the same return r, so every resampled block
    // -- no matter which start index the RNG happens to draw -- is
    // identical. Every path must equal initial_capital * (1+r)^t exactly,
    // independent of the RNG.
    const double r = 0.002;
    std::vector<double> values(50, r);
    const int horizon = 25;
    const int n_sims  = 10;
    auto result = sqt::simulate_forward_paths(
        values.data(), values.size(), horizon, n_sims, 10, 10000.0, 7, true);
    CHECK(result.size() == static_cast<std::size_t>(horizon * n_sims));
    for (int i = 0; i < n_sims; ++i) {
        double expected = 10000.0;
        for (int t = 0; t < horizon; ++t) {
            expected *= (1.0 + r);
            CHECK_NEAR(result[static_cast<std::size_t>(i) * horizon + t], expected, 1e-6);
        }
    }
}

static void test_same_seed_reproducible() {
    std::vector<double> values(200);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = 0.001 * static_cast<double>((i % 7)) - 0.003;
    }
    auto r1 = sqt::simulate_forward_paths(
        values.data(), values.size(), 40, 50, 15, 10000.0, 123, true);
    auto r2 = sqt::simulate_forward_paths(
        values.data(), values.size(), 40, 50, 15, 10000.0, 123, true);
    CHECK(r1.size() == r2.size());
    bool identical = true;
    for (std::size_t i = 0; i < r1.size(); ++i) {
        if (r1[i] != r2[i]) { identical = false; break; }
    }
    CHECK(identical);
}

static void test_result_independent_of_thread_count() {
#ifdef _OPENMP
    // A per-path buffer accidentally shared across threads (a data race)
    // would make the result depend on how many threads actually ran the
    // loop. Force 1 thread vs. several for the identical seed+inputs and
    // require bit-identical output either way.
    std::vector<double> values(400);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = 0.0007 * static_cast<double>((i * 53) % 31) - 0.008;
    }

    const int previous_threads = omp_get_max_threads();
    for (int block : {1, 2, 20}) {
        // The final group has one active path. At 625 days the first
        // two block sizes also cross one or two full 312-word refills.
        constexpr int horizon = 625, n_sim = 2001;
        omp_set_num_threads(1);
        const auto serial = sqt::simulate_forward_paths(
            values.data(), values.size(), horizon, n_sim, block, 10000.0, 55, true);
        omp_set_num_threads(4);
        const auto parallel = sqt::simulate_forward_paths(
            values.data(), values.size(), horizon, n_sim, block, 10000.0, 55, true);
        const auto terminal = sqt::simulate_forward_paths_terminal(
            values.data(), values.size(), horizon, n_sim, block, 10000.0, 55, true);

        CHECK(serial.size() == static_cast<std::size_t>(n_sim) * horizon &&
              parallel.size() == serial.size() &&
              std::memcmp(serial.data(), parallel.data(), serial.size() * sizeof(double)) == 0);
        bool same = terminal.size() == n_sim &&
                    serial.size() == static_cast<std::size_t>(n_sim) * horizon;
        for (std::size_t i = 0; same && i < terminal.size(); ++i) {
            same = std::memcmp(&terminal[i], &serial[(i + 1) * horizon - 1], sizeof(double)) == 0;
        }
        CHECK(same);
    }
    omp_set_num_threads(previous_threads);
#endif
}

static void test_different_paths_diverge() {
    // With genuine return variation and multiple blocks per path, distinct
    // simulated paths within the same call should not all be identical --
    // sanity check that each path draws its own independent block starts.
    std::vector<double> values(300);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = 0.0005 * static_cast<double>((i * 37) % 23) - 0.005;
    }
    auto result = sqt::simulate_forward_paths(
        values.data(), values.size(), 60, 20, 15, 10000.0, 5, true);
    bool any_diff = false;
    for (int i = 1; i < 20 && !any_diff; ++i) {
        for (int t = 0; t < 60; ++t) {
            if (result[static_cast<std::size_t>(i) * 60 + t] != result[t]) {
                any_diff = true;
                break;
            }
        }
    }
    CHECK(any_diff);
}


// ── simulate_forward_paths_terminal ─────────────────────────────────────────

static void test_terminal_matches_full_matrix_last_column_exactly() {
    // Correctness/portability pass item 17: simulate_forward_paths_terminal
    // is identical RNG/block-bootstrap core to simulate_forward_paths,
    // writing only the terminal equity per path instead of the full
    // per-day matrix. For identical (seed, inputs), both draw from the
    // exact same RNG sequence -- this must match exactly, not just within
    // a tolerance.
    std::vector<double> values(300);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = 0.0005 * static_cast<double>((i * 37) % 23) - 0.005;
    }
    const int horizon = 60, n_sim = 25, block = 15;
    auto full = sqt::simulate_forward_paths(
        values.data(), values.size(), horizon, n_sim, block, 10000.0, 5, true);
    auto terminal = sqt::simulate_forward_paths_terminal(
        values.data(), values.size(), horizon, n_sim, block, 10000.0, 5, true);

    CHECK(full.size() == static_cast<std::size_t>(horizon) * n_sim);
    CHECK(terminal.size() == static_cast<std::size_t>(n_sim));
    for (int i = 0; i < n_sim; ++i) {
        const double last_col = full[static_cast<std::size_t>(i) * horizon + (horizon - 1)];
        CHECK(terminal[static_cast<std::size_t>(i)] == last_col);  // exact
    }
}

static void test_terminal_empty_on_invalid_input() {
    std::vector<double> values(100, 0.001);
    CHECK(sqt::simulate_forward_paths_terminal(
              values.data(), values.size(), 0, 10, 5, 10000.0, 1, true)
              .empty());
    CHECK(sqt::simulate_forward_paths_terminal(
              values.data(), values.size(), 10, 10, 5, 0.0, 1, true)
              .empty());
}

// ── The generator is std::mt19937_64 ───────────────────────────────────────

// The kernel as it reads with the standard engine: each path's own seed,
// a fresh std::mt19937_64 seeded with it, and the same distribution. The
// kernels seed their own engine as the stream reaches each word and seed
// several paths at once; neither may change a drawn start.
static std::vector<double> paths_with_std_engine(const std::vector<double>& values,
                                                 int horizon, int n_sim, int block,
                                                 double capital, std::uint64_t seed) {
    std::vector<double> out(static_cast<std::size_t>(horizon) * n_sim);
    std::uniform_int_distribution<std::size_t> dist(0, values.size() - block);
    for (int i = 0; i < n_sim; ++i) {
        std::uint64_t state =
            seed ^ (static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 1);
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        std::mt19937_64 gen(z ^ (z >> 31));
        dist.reset();
        double equity = capital;
        double* row = out.data() + static_cast<std::size_t>(i) * horizon;
        int t = 0;
        while (t < horizon) {
            const std::size_t start = dist(gen);
            for (int k = 0; k < block && t < horizon; ++k, ++t) {
                equity *= (1.0 + values[start + k]);
                row[t] = equity;
            }
        }
    }
    return out;
}

static void test_the_draws_are_the_standard_engines() {
    std::vector<double> values(400);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = 0.0004 * static_cast<double>((i * 61) % 29) - 0.005;
    // Cross the 156-word twist split and both 312-word refill boundaries.
    // Include partial final blocks and groups of fewer than four paths.
    for (int block : {1, 2, 5, 20, 63, 400}) {
        for (int horizon : {1, 21, 155, 156, 157, 252, 311, 312, 313, 623, 624, 625, 700}) {
            for (int n_sim : {1, 3, 4, 5, 8, 31}) {
                const auto want =
                    paths_with_std_engine(values, horizon, n_sim, block, 1e4, 977);
                const auto full = sqt::simulate_forward_paths(
                    values.data(), values.size(), horizon, n_sim, block, 1e4, 977, true);
                const auto terminal = sqt::simulate_forward_paths_terminal(
                    values.data(), values.size(), horizon, n_sim, block, 1e4, 977, true);
                CHECK(full.size() == want.size() &&
                      std::memcmp(full.data(), want.data(), want.size() * sizeof(double)) == 0);
                bool same_terminal = terminal.size() == static_cast<std::size_t>(n_sim);
                for (int i = 0; same_terminal && i < n_sim; ++i) {
                    const double last =
                        want[static_cast<std::size_t>(i) * horizon + (horizon - 1)];
                    same_terminal = std::memcmp(&terminal[static_cast<std::size_t>(i)], &last,
                                                sizeof(double)) == 0;
                }
                CHECK(same_terminal);
            }
        }
    }
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main() {
    test_returns_correct_size();
    test_empty_on_zero_horizon();
    test_empty_on_zero_simulations();
    test_empty_on_zero_history();
    test_empty_on_bad_block_size();
    test_empty_on_non_positive_initial_capital();
    test_constant_returns_deterministic_compounding();
    test_same_seed_reproducible();
    test_result_independent_of_thread_count();
    test_different_paths_diverge();
    test_terminal_matches_full_matrix_last_column_exactly();
    test_terminal_empty_on_invalid_input();
    test_the_draws_are_the_standard_engines();

    std::printf("\n%d / %d tests passed.\n",
                g_tests_run - g_tests_failed, g_tests_run);
    return g_tests_failed > 0 ? 1 : 0;
}
