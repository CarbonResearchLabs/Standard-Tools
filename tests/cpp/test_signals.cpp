/**
 * C++ unit tests for sqt::donchian_state_machine and
 * sqt::vwap_reversion_state_machine.
 *
 * Build (all platforms):
 *   cmake -B build -DSQT_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
 *   cmake --build build --config Release
 *
 * Run via CTest:
 *   ctest --test-dir build --config Release -V -R cpp_signals
 */

#include "sqt/signal_state_machines.hpp"
#include "sqt/isa_dispatch.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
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

static const double kNaN = std::numeric_limits<double>::quiet_NaN();


// ── Tests: donchian_state_machine ───────────────────────────────────────────────

static void test_donchian_empty_input() {
    auto result = sqt::donchian_state_machine(nullptr, nullptr, nullptr, 0);
    CHECK(result.empty());
}

static void test_donchian_enters_long_on_breakout() {
    std::vector<double> close     = {100.0, 101.0, 103.0};
    std::vector<double> entry_max = {100.5, 100.5, 100.5};
    std::vector<double> exit_min  = {90.0,  90.0,  90.0};
    auto result = sqt::donchian_state_machine(
        close.data(), entry_max.data(), exit_min.data(), 3);
    CHECK(result[0] == 0.0);
    CHECK(result[1] == 1.0);
    CHECK(result[2] == 1.0);
}

static void test_donchian_exits_on_breakdown() {
    std::vector<double> close     = {100.0, 101.0, 89.0};
    std::vector<double> entry_max = {100.5, 100.5, 100.5};
    std::vector<double> exit_min  = {90.0,  90.0,  90.0};
    auto result = sqt::donchian_state_machine(
        close.data(), entry_max.data(), exit_min.data(), 3);
    CHECK(result[0] == 0.0);
    CHECK(result[1] == 1.0);
    CHECK(result[2] == 0.0);
}

static void test_donchian_nan_warmup_outputs_zero() {
    std::vector<double> close     = {100.0, 100.0, 100.0};
    std::vector<double> entry_max = {kNaN,  kNaN,  102.0};
    std::vector<double> exit_min  = {kNaN,  kNaN,  98.0};
    auto result = sqt::donchian_state_machine(
        close.data(), entry_max.data(), exit_min.data(), 3);
    CHECK(result[0] == 0.0);
    CHECK(result[1] == 0.0);
}

static void test_donchian_nan_does_not_update_state() {
    // Position opens on bar 1, then bar 2 has NaN exit_min (should NOT
    // close the position or alter state), bar 3 sees a real breakdown.
    std::vector<double> close     = {100.0, 101.0, 95.0,  89.0};
    std::vector<double> entry_max = {100.5, 100.5, 100.5, 100.5};
    std::vector<double> exit_min  = {90.0,  90.0,  kNaN,  90.0};
    auto result = sqt::donchian_state_machine(
        close.data(), entry_max.data(), exit_min.data(), 4);
    CHECK(result[0] == 0.0);
    CHECK(result[1] == 1.0);
    CHECK(result[2] == 1.0);  // NaN bar: state untouched (in_pos still true),
                              // output carries it rather than hardcoding 0.0
    CHECK(result[3] == 0.0);  // still in_pos=true carried from bar 1, exits now
}

static void test_donchian_flat_channel_requires_a_breakout() {
    const double closes[] = {100.0, 100.0, 101.0, 100.0, 100.0};
    const double upper[]  = {100.0, 100.0, 100.0, 101.0, 100.0};
    const double lower[]  = {100.0, 100.0, 100.0, 100.0, 100.0};
    const auto result = sqt::donchian_state_machine(closes, upper, lower, 5);
    for (std::size_t i = 0; i < 5; ++i)
        CHECK(result[i] == (i == 2 ? 1.0 : 0.0));
}

static void test_donchian_stays_flat_without_breakout() {
    std::vector<double> close     = {100.0, 100.2, 100.1};
    std::vector<double> entry_max = {101.0, 101.0, 101.0};
    std::vector<double> exit_min  = {90.0,  90.0,  90.0};
    auto result = sqt::donchian_state_machine(
        close.data(), entry_max.data(), exit_min.data(), 3);
    CHECK(result[0] == 0.0);
    CHECK(result[1] == 0.0);
    CHECK(result[2] == 0.0);
}


// ── Tests: vwap_reversion_state_machine ─────────────────────────────────────────

static void test_vwap_zero_threshold_requires_a_drop() {
    const double close[] = {100.0, 100.0, 99.0, 100.0, 100.0};
    const double vwap[]  = {100.0, 100.0, 100.0, 100.0, 100.0};
    const auto result = sqt::vwap_reversion_state_machine(close, vwap, 0.0, 5);
    for (std::size_t i = 0; i < 5; ++i)
        CHECK(result[i] == (i == 2 ? 1.0 : 0.0));
}

static void test_vwap_empty_input() {
    auto result = sqt::vwap_reversion_state_machine(nullptr, nullptr, 0.02, 0);
    CHECK(result.empty());
}

static void test_vwap_enters_long_on_drop_below_threshold() {
    std::vector<double> close = {100.0, 97.0, 99.0};
    std::vector<double> vwap  = {100.0, 100.0, 100.0};
    auto result = sqt::vwap_reversion_state_machine(close.data(), vwap.data(), 0.02, 3);
    CHECK(result[0] == 0.0);
    CHECK(result[1] == 1.0);
    CHECK(result[2] == 1.0);
}

static void test_vwap_exits_on_recovery() {
    std::vector<double> close = {100.0, 97.0, 100.5};
    std::vector<double> vwap  = {100.0, 100.0, 100.0};
    auto result = sqt::vwap_reversion_state_machine(close.data(), vwap.data(), 0.02, 3);
    CHECK(result[0] == 0.0);
    CHECK(result[1] == 1.0);
    CHECK(result[2] == 0.0);
}

static void test_vwap_nan_warmup_outputs_zero() {
    // No position has ever opened yet, so in_pos is (and stays) false --
    // carrying the state through these NaN bars coincidentally still
    // produces 0.0, same as it always did.
    std::vector<double> close = {100.0, 100.0, 100.0};
    std::vector<double> vwap  = {kNaN,  kNaN,  100.0};
    auto result = sqt::vwap_reversion_state_machine(close.data(), vwap.data(), 0.02, 3);
    CHECK(result[0] == 0.0);
    CHECK(result[1] == 0.0);
}

static void test_vwap_nan_does_not_update_state() {
    // Position opens on bar 1 (close drops >=2% below vwap), then bar 2 has
    // NaN vwap (should NOT close the position or alter state and must
    // carry the held position through, not hardcode 0.0), bar 3 sees a
    // real recovery back to vwap that closes it.
    std::vector<double> close = {100.0, 97.0, 96.0, 100.0};
    std::vector<double> vwap  = {100.0, 100.0, kNaN, 100.0};
    auto result = sqt::vwap_reversion_state_machine(close.data(), vwap.data(), 0.02, 4);
    CHECK(result[0] == 0.0);
    CHECK(result[1] == 1.0);
    CHECK(result[2] == 1.0);  // NaN bar: state untouched (in_pos still true),
                              // output carries it rather than hardcoding 0.0
    CHECK(result[3] == 0.0);  // still in_pos=true carried from bar 1, exits now
}

static void test_vwap_stays_flat_without_sufficient_drop() {
    std::vector<double> close = {100.0, 99.0, 98.5};
    std::vector<double> vwap  = {100.0, 100.0, 100.0};
    auto result = sqt::vwap_reversion_state_machine(close.data(), vwap.data(), 0.02, 3);
    CHECK(result[0] == 0.0);
    CHECK(result[1] == 0.0);
    CHECK(result[2] == 0.0);
}


// ── Main ──────────────────────────────────────────────────────────────────────

// ── Both machines against the plain if/else reading of their rules ─────────
//
// Exercise every sequence of four transitions and a trailing bar, with
// either state coming from the previous group. Offsets deliberately avoid
// any assumption of 32-byte alignment. A hold has a missing low band in
// Donchian, which must suppress even an otherwise valid entry.
static void test_every_transition_across_group_boundaries() {
    for (int initial : {0, 1}) {
        for (unsigned pattern = 0; pattern < 243; ++pattern) {  // 3^5
            double price[10]{}, high[10]{}, low[10]{}, mean[10]{}, expected[10]{};
            unsigned code = pattern;
            bool held = false;
            for (int i = 1; i <= 9; ++i) {
                const unsigned action = i < 5 ? (initial ? 1u : 2u) : code % 3;
                if (i >= 5) code /= 3;
                // Entry, hold, and exit use the same close on both machines.
                // The exit is a tie at a flat channel and at zero threshold.
                price[i] = action == 2 ? 100.0 : 99.0;
                high[i]  = price[i];
                low[i]   = action == 0 ? kNaN : (action == 1 ? 98.0 : 100.0);
                mean[i]  = action == 0 ? kNaN : 100.0;
                if (action) held = action == 1;
                expected[i] = held ? 1.0 : 0.0;
            }
            double donch[11]{}, vw[11]{};
            donch[0] = vw[0] = donch[10] = vw[10] = -1.0;
            sqt::donchian_state_machine_into(price + 1, high + 1, low + 1, 9, donch + 1);
            sqt::vwap_reversion_state_machine_into(price + 1, mean + 1, 0.0, 9, vw + 1);
            CHECK(donch[0] == -1.0 && donch[10] == -1.0);
            CHECK(vw[0] == -1.0 && vw[10] == -1.0);
            for (int i = 1; i <= 9; ++i) {
                CHECK(donch[i] == expected[i] && !std::signbit(donch[i]));
                CHECK(vw[i] == expected[i] && !std::signbit(vw[i]));
            }
        }
    }
}

// Also compare the simple rules over random bars with NaN warm-ups,
// missing bands and closes, and exact ties on both bands.
static double lcg_uniform(unsigned long long& state) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state >> 11) / 9007199254740992.0;  // [0, 1)
}

static void test_machines_match_the_if_else_rules() {
    unsigned long long state = 4321;
    for (const std::size_t n : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 17u, 1000u}) {
        std::vector<double> close(n), hi(n), lo(n), vwap(n);
        for (std::size_t i = 0; i < n; ++i) {
            close[i] = 100.0 + std::floor(lcg_uniform(state) * 8.0);
            hi[i]    = 100.0 + std::floor(lcg_uniform(state) * 8.0);  // ties with close
            lo[i]    = 100.0 + std::floor(lcg_uniform(state) * 8.0);
            vwap[i]  = 100.0 + std::floor(lcg_uniform(state) * 8.0);
            if (i < 3 || lcg_uniform(state) < 0.05) { hi[i] = kNaN; vwap[i] = kNaN; }
            if (lcg_uniform(state) < 0.05) lo[i] = kNaN;
            if (lcg_uniform(state) < 0.03) close[i] = kNaN;
        }
        const auto donch = sqt::donchian_state_machine(close.data(), hi.data(), lo.data(), n);
        const auto vw    = sqt::vwap_reversion_state_machine(close.data(), vwap.data(), 0.01, n);
        bool long_d = false, long_v = false;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isnan(hi[i]) && !std::isnan(lo[i])) {
                if (close[i] <= lo[i]) long_d = false;
                else if (close[i] >= hi[i]) long_d = true;
            }
            if (!std::isnan(vwap[i])) {
                if (!long_v && close[i] <= vwap[i] * (1.0 - 0.01)) long_v = true;
                else if (long_v && close[i] >= vwap[i]) long_v = false;
            }
            CHECK(donch[i] == (long_d ? 1.0 : 0.0));
            CHECK(vw[i] == (long_v ? 1.0 : 0.0));
        }
    }
}

int main() {
    test_donchian_empty_input();
    test_donchian_enters_long_on_breakout();
    test_donchian_exits_on_breakdown();
    test_donchian_nan_warmup_outputs_zero();
    test_donchian_nan_does_not_update_state();
    test_donchian_stays_flat_without_breakout();
    test_donchian_flat_channel_requires_a_breakout();

    test_vwap_empty_input();
    test_vwap_zero_threshold_requires_a_drop();
    test_vwap_enters_long_on_drop_below_threshold();
    test_vwap_exits_on_recovery();
    test_vwap_nan_warmup_outputs_zero();
    test_vwap_nan_does_not_update_state();
    test_vwap_stays_flat_without_sufficient_drop();

    test_every_transition_across_group_boundaries();
    test_machines_match_the_if_else_rules();
    // Repeat the same transition and tail checks on the scalar path,
    // including on a host where the portable build auto-selects AVX2.
    sqt::force_isa_features_for_testing({false, false});
    test_every_transition_across_group_boundaries();
    test_machines_match_the_if_else_rules();
    sqt::reset_isa_features_override_for_testing();

    std::printf("\n%d / %d tests passed.\n",
                g_tests_run - g_tests_failed, g_tests_run);
    return g_tests_failed > 0 ? 1 : 0;
}
