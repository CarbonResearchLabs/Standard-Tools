#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/monte_carlo.hpp"

#include "sqt/numerics.hpp"
#include "sqt/omp_policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sqt {

namespace {

// splitmix64 (Vigna) — cheap, well-distributed mixing function used to
// derive an independent RNG seed per simulated path from a single base
// seed, so paths need no shared mutable state and can run in parallel
// (the OpenMP follow-on work) with no locking.
std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Path i's own seed, from the base seed and its index alone -- independent
// of every other path's RNG state, so no shared mutable RNG state and no
// locking is needed across threads regardless of which thread ends up
// running path i.
std::uint64_t path_seed(std::uint64_t base_seed, int i) {
    std::uint64_t mix_state = base_seed ^ (static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 1);
    return splitmix64(mix_state);
}

// A path needs ceil(horizon / block_size) draws, plus any draws repeated
// by the distribution. Twist the expected prefix in bulk. For k < 156,
// draw i only needs seed words i, i + 1 and i + 156, so we can seed
// 156 + k words and twist k. If a rejection consumes that prefix early,
// finish the block on demand. Later blocks always use the full state.
//
// The value stream is the standard engine's, and the distribution only
// ever calls operator(), min() and max(), so every standard library's
// uniform_int_distribution draws the same starts from it as from
// std::mt19937_64 (tests/cpp/test_monte_carlo.cpp holds the kernels to
// one built on std::mt19937_64).
class Mt19937_64OnDemand {
public:
    using result_type = std::uint64_t;
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return ~result_type{0}; }

    static constexpr int kWords = 312;
    static constexpr int kShift = 156;

    // Seeds four engines to word `words` side by side: four independent
    // multiply chains in one loop, where one engine's seeding is a single
    // dependent chain. Each engine's words are its own seed's, so seeding
    // them together changes no value. Four named chains, not an array
    // indexed in an inner loop: MSVC interchanged that pair of loops back
    // into one chain at a time.
    static void seed_four(Mt19937_64OnDemand* engines, const std::uint64_t* seeds,
                          int words) {
        std::uint64_t p0 = seeds[0], p1 = seeds[1], p2 = seeds[2], p3 = seeds[3];
        for (int j = 0; j < 4; ++j) engines[j].words_[0] = seeds[j];
        std::uint64_t* w0 = engines[0].words_;
        std::uint64_t* w1 = engines[1].words_;
        std::uint64_t* w2 = engines[2].words_;
        std::uint64_t* w3 = engines[3].words_;
        for (int w = 1; w < words; ++w) {
#if defined(__clang__) && defined(__x86_64__) && defined(__AVX2__) && !defined(__AVX512DQ__)
            // AVX2 has no packed 64-bit multiply. Clang's SLP pass otherwise
            // replaces four independent imul chains with three vpmuludq,
            // shifts, adds and lane extracts per iteration. This empty
            // constraint keeps the recurrence in general-purpose registers.
            // A loop vectorization pragma alone does not control SLP.
            __asm__("" : "+r"(p0), "+r"(p1), "+r"(p2), "+r"(p3));
#endif
            p0 = seed_word(p0, w);
            p1 = seed_word(p1, w);
            p2 = seed_word(p2, w);
            p3 = seed_word(p3, w);
            w0[w] = p0;
            w1[w] = p1;
            w2[w] = p2;
            w3[w] = p3;
        }
        for (int j = 0; j < 4; ++j) {
            engines[j].ready_ = words == kWords ? kWords : words - kShift;
            engines[j].twist_from(0);
            engines[j].next_ = 0;
        }
    }

    result_type operator()() {
        if (next_ == ready_) refill();
        return temper(words_[next_++]);
    }

private:
    // The standard's seeding recurrence: word i from word i - 1.
    static std::uint64_t seed_word(std::uint64_t prev, int i) {
        return 6364136223846793005ULL * (prev ^ (prev >> 62)) + static_cast<std::uint64_t>(i);
    }

    static std::uint64_t temper(std::uint64_t y) {
        y ^= (y >> 29) & 0x5555555555555555ULL;
        y ^= (y << 17) & 0x71D67FFFEDA60000ULL;
        y ^= (y << 37) & 0xFFF7EEE000000000ULL;
        return y ^ (y >> 43);
    }

    static std::uint64_t join(std::uint64_t current, std::uint64_t next) {
        const std::uint64_t y = (current & 0xFFFFFFFF80000000ULL) |
                                (next & 0x7FFFFFFFULL);
        return (y >> 1) ^ ((y & 1ULL) ? 0xB5026F5AA96619E9ULL : 0ULL);
    }

    // The second half reads the already twisted first half. Splitting
    // at the wrap removes both per-word modulo operations and gives the
    // compiler contiguous ranges to vectorize. The final word reads the
    // already twisted word zero.
    void twist_from(int start) {
        const int stop = std::min(kShift, ready_);
        for (int i = start; i < stop; ++i)
            words_[i] = words_[i + kShift] ^ join(words_[i], words_[i + 1]);
        if (ready_ == kWords) {
            for (int i = kShift; i < kWords - 1; ++i)
                words_[i] = words_[i - kShift] ^ join(words_[i], words_[i + 1]);
            words_[kWords - 1] = words_[kShift - 1] ^ join(words_[kWords - 1], words_[0]);
        }
    }

    void refill() {
        if (ready_ < kWords) {
            // Only [0, ready_) was twisted. The last seeded word is
            // still intact at ready_ + kShift - 1. Resume at next_.
            for (int i = ready_ + kShift; i < kWords; ++i)
                words_[i] = seed_word(words_[i - 1], i);
            ready_ = kWords;
        } else {
            next_ = 0;
        }
        twist_from(next_);
    }

    std::uint64_t words_[kWords];
    int next_;
    int ready_;
};

// Paths are seeded this many at a time (Mt19937_64OnDemand::seed_four).
constexpr int kSeedLanes = 4;

// Words a path's first `draws` values read: value i reads up to word
// i + 156. A draw the distribution rejects and repeats seeds the rest on
// demand.
int words_for_draws(std::size_t horizon, std::size_t block) {
    const std::size_t draws = (horizon + block - 1) / block;
    const std::size_t words = draws + Mt19937_64OnDemand::kShift;
    return words < static_cast<std::size_t>(Mt19937_64OnDemand::kWords)
               ? static_cast<int>(words)
               : Mt19937_64OnDemand::kWords;
}

// Seeds the engines of paths first .. first + kSeedLanes - 1, those below
// n_simulations; the others' engines are seeded too but never read.
void seed_paths(Mt19937_64OnDemand* engines, std::uint64_t base_seed, int first,
                int n_simulations, int words) {
    std::uint64_t seeds[kSeedLanes] = {};
    for (int j = 0; j < kSeedLanes && j < n_simulations - first; ++j)
        seeds[j] = path_seed(base_seed, first + j);
    Mt19937_64OnDemand::seed_four(engines, seeds, words);
}

template <bool terminal>
bool forward_paths_impl(
    const double* SQT_RESTRICT values,
    std::size_t   hist_n,
    int           horizon_days,
    int           n_simulations,
    int           block_size,
    double        initial_capital,
    unsigned long long seed,
    bool          has_seed,
    double* SQT_RESTRICT       out)
{
    if (horizon_days <= 0 || n_simulations <= 0) return false;

    if (hist_n == 0 || block_size <= 0 ||
        static_cast<std::size_t>(block_size) > hist_n ||
        !(initial_capital > 0.0) || !std::isfinite(initial_capital)) {
        return false;  // caller must not trust `out`'s contents
    }

    const std::size_t block = static_cast<std::size_t>(block_size);
    const std::size_t horizon = static_cast<std::size_t>(horizon_days);
    const std::size_t max_start = hist_n - block;

    std::uint64_t base_seed = has_seed
        ? static_cast<std::uint64_t>(seed)
        : static_cast<std::uint64_t>(
              std::chrono::steady_clock::now().time_since_epoch().count());
    const int n_groups = (n_simulations - 1) / kSeedLanes + 1;
    const int seed_words = words_for_draws(horizon, block);

    // Each thread keeps kSeedLanes engines and one distribution, and takes
    // the paths kSeedLanes at a time: their engines are seeded together
    // (seed_paths), then each path runs as it always has. A path's values
    // depend only on its own seed, so which paths share a group or a thread
    // changes nothing. Both output modes compound in the original order;
    // terminal mode compiles out the daily stores.
#ifdef _OPENMP
    // Work-based, not count-based, and capped by SQT_NUM_THREADS. The
    // reasoning -- why `if(<count> > 1)` is both too eager and too greedy,
    // with the measurements -- lives once in omp_policy.hpp's header
    // comment rather than being restated at each call site.
    const sqt::omp_policy::parallel_call omp_call(
        static_cast<std::size_t>(n_simulations), horizon,
        terminal ? sqt::omp_policy::cost::bootstrap_terminal
                 : sqt::omp_policy::cost::bootstrap_paths);
    #pragma omp parallel if(omp_call.parallel()) num_threads(sqt::omp_policy::max_threads() > 0 ? sqt::omp_policy::max_threads() : omp_get_max_threads())
#endif
    {
        Mt19937_64OnDemand gens[kSeedLanes];
        std::uniform_int_distribution<std::size_t> dist(0, max_start);

#ifdef _OPENMP
        #pragma omp for schedule(guided)
#endif
        for (int group = 0; group < n_groups; ++group) {
            const int first = group * kSeedLanes;
            seed_paths(gens, base_seed, first, n_simulations, seed_words);
            for (int j = 0; j < kSeedLanes && j < n_simulations - first; ++j) {
                const int i = first + j;
                // A distribution may carry state. Reset it on each path
                // so the path depends only on its own seed and inputs.
                dist.reset();

                double equity = initial_capital;
                double* row = out + static_cast<std::size_t>(i) * (terminal ? 1 : horizon);
                if (block == 1) {
                    for (std::size_t t = 0; t < horizon; ++t) {
                        equity *= (1.0 + values[dist(gens[j])]);
                        if constexpr (!terminal) row[t] = equity;
                    }
                } else {
                    // Clip the last block once, keeping the daily loop
                    // free of a second bounds check.
                    for (std::size_t t = 0; t < horizon;) {
                        const double* sample = values + dist(gens[j]);
                        const std::size_t count = std::min(block, horizon - t);
                        for (std::size_t k = 0; k < count; ++k) {
                            equity *= (1.0 + sample[k]);
                            if constexpr (!terminal) row[t + k] = equity;
                        }
                        t += count;
                    }
                }
                if constexpr (terminal) *row = equity;
            }
        }
    }

    return true;
}

}  // namespace

bool simulate_forward_paths_into(
    const double* SQT_RESTRICT values,
    std::size_t   hist_n,
    int           horizon_days,
    int           n_simulations,
    int           block_size,
    double        initial_capital,
    unsigned long long seed,
    bool          has_seed,
    double* SQT_RESTRICT       out)
{
    return forward_paths_impl<false>(values, hist_n, horizon_days, n_simulations, block_size,
                                     initial_capital, seed, has_seed, out);
}

std::vector<double> simulate_forward_paths(
    const double* values,
    std::size_t   hist_n,
    int           horizon_days,
    int           n_simulations,
    int           block_size,
    double        initial_capital,
    unsigned long long seed,
    bool          has_seed)
{
    if (horizon_days <= 0 || n_simulations <= 0) return {};

    const std::size_t out_size = numerics::checked_mul(
        static_cast<std::size_t>(n_simulations),
        static_cast<std::size_t>(horizon_days),
        "simulate_forward_paths: output size");
    std::vector<double> result(out_size, 0.0);

    const bool ok = simulate_forward_paths_into(
        values, hist_n, horizon_days, n_simulations, block_size,
        initial_capital, seed, has_seed, result.data());
    if (!ok) return {};  // empty — signals "invalid input" to the caller

    return result;
}

// ── Terminal-only variant ─────────────────────────────────────────────────
//
// Keep only each path's final equity. A full matrix of one million
// 252-day paths would occupy about 2 GB.
bool simulate_forward_paths_terminal_into(
    const double* SQT_RESTRICT values,
    std::size_t   hist_n,
    int           horizon_days,
    int           n_simulations,
    int           block_size,
    double        initial_capital,
    unsigned long long seed,
    bool          has_seed,
    double* SQT_RESTRICT       out_terminal)
{
    return forward_paths_impl<true>(values, hist_n, horizon_days, n_simulations, block_size,
                                    initial_capital, seed, has_seed, out_terminal);
}

std::vector<double> simulate_forward_paths_terminal(
    const double* values,
    std::size_t   hist_n,
    int           horizon_days,
    int           n_simulations,
    int           block_size,
    double        initial_capital,
    unsigned long long seed,
    bool          has_seed)
{
    if (horizon_days <= 0 || n_simulations <= 0) return {};

    std::vector<double> result(static_cast<std::size_t>(n_simulations), 0.0);

    const bool ok = simulate_forward_paths_terminal_into(
        values, hist_n, horizon_days, n_simulations, block_size,
        initial_capital, seed, has_seed, result.data());
    if (!ok) return {};

    return result;
}

}  // namespace sqt
