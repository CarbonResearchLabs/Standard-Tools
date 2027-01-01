#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/reality_check.hpp"

#include "sqt/numerics.hpp"
#include "sqt/numpy_sum.hpp"
#include "sqt/omp_policy.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sqt {
namespace {

// The serial cost of one unit, one block of one column added once: 0.31-0.45
// ns (the k lanes vectorize), plus about 300 ns a draw whatever its size,
// measured as time per call on one thread at 5-500 columns and 2,000-4,000
// draws (Intel i7-13620H, MSVC /arch:AVX2).
constexpr omp_policy::serial_cost kDrawCost{0.3, 300.0};

// One draw of k > 1 columns: whole rows added one after another, numpy's
// order for a sum over the blocks axis of a (draws, blocks, k) gather.
void draw_rows(const double* block_sums, const double* tail_sums,
               const double* block_means, std::size_t k, const long long* s,
               std::size_t n_blocks, std::size_t whole, double block_size,
               double n, double scale, double* draw, double* error,
               double* scratch) {
    double* total = scratch;
    const double* first = block_sums + static_cast<std::size_t>(s[0]) * k;
    for (std::size_t c = 0; c < k; ++c) total[c] = first[c];
    for (std::size_t j = 1; j + 1 < n_blocks; ++j) {
        const double* row = block_sums + static_cast<std::size_t>(s[j]) * k;
        for (std::size_t c = 0; c < k; ++c) total[c] += row[c];
    }
    const double* tail = tail_sums + static_cast<std::size_t>(s[n_blocks - 1]) * k;
    for (std::size_t c = 0; c < k; ++c) draw[c] = (scale * (total[c] + tail[c])) / n;
    if (error == nullptr) return;

    double* mu = scratch;  // the totals are written out; reuse the space
    double* ss = scratch + k;
    const double* m0 = block_means + static_cast<std::size_t>(s[0]) * k;
    for (std::size_t c = 0; c < k; ++c) mu[c] = m0[c];
    for (std::size_t j = 1; j < whole; ++j) {
        const double* row = block_means + static_cast<std::size_t>(s[j]) * k;
        for (std::size_t c = 0; c < k; ++c) mu[c] += row[c];
    }
    const double w = static_cast<double>(whole);
    for (std::size_t c = 0; c < k; ++c) mu[c] = mu[c] / w;
    for (std::size_t c = 0; c < k; ++c) {
        const double d = m0[c] - mu[c];
        ss[c] = d * d;
    }
    for (std::size_t j = 1; j < whole; ++j) {
        const double* row = block_means + static_cast<std::size_t>(s[j]) * k;
        for (std::size_t c = 0; c < k; ++c) {
            const double d = row[c] - mu[c];
            ss[c] += d * d;
        }
    }
    const double dof = static_cast<double>(whole - 1);
    for (std::size_t c = 0; c < k; ++c)
        error[c] = scale * std::sqrt(((ss[c] / dof) * block_size) / n);
}

// One draw of a single column: the blocks are contiguous in numpy's gather,
// so its sums are pairwise.
void draw_single(const double* block_sums, const double* tail_sums,
                 const double* block_means, const long long* s,
                 std::size_t n_blocks, std::size_t whole, double block_size,
                 double n, double scale, std::size_t sum_buffer, double* draw,
                 double* error) {
    const double total = numpy_sum::contiguous(
        [&](std::size_t j) { return block_sums[s[j]]; }, n_blocks - 1, sum_buffer);
    *draw = (scale * (total + tail_sums[s[n_blocks - 1]])) / n;
    if (error == nullptr) return;
    const double mu =
        numpy_sum::contiguous([&](std::size_t j) { return block_means[s[j]]; }, whole,
                              sum_buffer) /
        static_cast<double>(whole);
    const double ss = numpy_sum::contiguous(
        [&](std::size_t j) {
            const double d = block_means[s[j]] - mu;
            return d * d;
        },
        whole, sum_buffer);
    *error = scale * std::sqrt(((ss / static_cast<double>(whole - 1)) * block_size) / n);
}

}  // namespace

void reality_check_draws(const double* block_sums,
                         const double* tail_sums,
                         std::size_t n_starts,
                         std::size_t k,
                         const long long* starts,
                         std::size_t n_draws,
                         std::size_t n_blocks,
                         std::size_t whole,
                         std::size_t block_size,
                         std::size_t n,
                         double scale,
                         std::size_t sum_buffer,
                         double* draws,
                         double* errors) {
    if (n_draws == 0 || k == 0) return;
    const double bsize = static_cast<double>(block_size);
    const double count = static_cast<double>(n);

    // block_sums[s] / block_size, the per-block means numpy divides out of
    // the gather: the same division, done once per start.
    std::unique_ptr<double[]> means;
    if (errors != nullptr) {
        const auto cells = numerics::checked_mul(n_starts, k, "reality check means");
        means.reset(new double[cells]);
        for (std::size_t i = 0; i < cells; ++i) means[i] = block_sums[i] / bsize;
    }
    const double* block_means = means.get();

    const std::size_t units = n_blocks * k + (errors != nullptr ? 2 * whole * k : 0);
    const omp_policy::parallel_call call(n_draws, units, kDrawCost);
#ifdef _OPENMP
    const int threads = call.threads();
#else
    const int threads = 1;
#endif
    // Only studentized draws need the second row for squared deviations.
    // draw_rows overwrites each scratch row before accumulating into it.
    const auto per_thread = k == 1 ? 0 : numerics::checked_mul(
        k, errors ? 2 : 1, "reality check scratch");
    std::unique_ptr<double[]> scratch;
    if (per_thread)
        scratch.reset(new double[numerics::checked_mul(
            per_thread, static_cast<std::size_t>(threads), "reality check workers")]);
    double* const scratch_data = scratch.get();
    const long long n_draws_ll = static_cast<long long>(n_draws);

#ifdef _OPENMP
    #pragma omp parallel for schedule(guided) if (call.parallel()) num_threads(threads)
#endif
    for (long long d = 0; d < n_draws_ll; ++d) {
#ifdef _OPENMP
        const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
#else
        const std::size_t tid = 0;
#endif
        const std::size_t row = static_cast<std::size_t>(d);
        const long long* s = starts + row * n_blocks;
        double* error = errors != nullptr ? errors + row * k : nullptr;
        if (k == 1) {
            draw_single(block_sums, tail_sums, block_means, s, n_blocks, whole, bsize,
                        count, scale, sum_buffer, draws + row, error);
        } else {
            draw_rows(block_sums, tail_sums, block_means, k, s, n_blocks, whole, bsize,
                      count, scale, draws + row * k, error,
                      scratch_data + tid * per_thread);
        }
    }
}

}  // namespace sqt
