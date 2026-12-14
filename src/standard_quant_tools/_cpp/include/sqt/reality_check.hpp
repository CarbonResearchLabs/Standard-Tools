#pragma once

#include <cstddef>
#include <cstdint>

namespace sqt {

/**
 * The draw loop of the reality check's block bootstrap
 * (backtesting.overfitting._rc_bootstrap_means): each draw's mean of every
 * column from precomputed block sums, and with `errors` each draw's own
 * standard error of that mean, exactly as the numpy expressions form them.
 *
 * The generator stays in Python: `starts` holds the block starts numpy's
 * generator drew, one row per draw, so a seeded p-value is the same with or
 * without this kernel.
 *
 * THE SAME ARITHMETIC. For draw d, column c, with s_j = starts[d, j] and
 * nb = n_blocks:
 *
 *     total     = SUM_{j < nb - 1} block_sums[s_j, c]  +  tail_sums[s_nb-1, c]
 *     draw      = (scale * total) / n
 *
 * and, when `errors` is given, over the `whole` full blocks,
 *
 *     m_j       = block_sums[s_j, c] / block_size
 *     mu        = SUM_j m_j / whole
 *     var       = SUM_j (m_j - mu) * (m_j - mu) / (whole - 1)
 *     error     = scale * sqrt((var * block_size) / n)
 *
 * SUM is numpy's order for the (draws, blocks, k) gather it replaces: with
 * k > 1 the blocks are added one after another (numpy adds whole rows of k
 * into the output), with k = 1 the blocks of a draw are contiguous and
 * numpy sums them pairwise (see numpy_sum.hpp). So every double is the
 * numpy loop's to the bit.
 *
 * THREADS. Each draw is computed by one thread from its own inputs and
 * written to its own row, so the result is the same bits on any number of
 * threads (OpenMP over draws, gated by omp_policy).
 *
 * @param block_sums  (n_starts, k), row-major: the sum of the block_size
 *                    rows from each start.
 * @param tail_sums   (n_starts, k), row-major: the sum of the cut last
 *                    block's rows from each start.
 * @param starts      (n_draws, n_blocks), row-major, each in [0, n_starts).
 *                    The caller checks the range.
 * @param whole       Full blocks used for the error, 2 <= whole <= n_blocks.
 * @param draws       Output (n_draws, k), row-major.
 * @param errors      Output (n_draws, k), row-major, or null for none.
 *
 * Throws std::bad_alloc when its scratch cannot be allocated.
 */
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
                         double* errors);

}  // namespace sqt
