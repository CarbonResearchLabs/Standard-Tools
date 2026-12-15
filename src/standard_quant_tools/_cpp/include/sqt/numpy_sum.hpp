#pragma once

#include <cstddef>

namespace sqt {
namespace numpy_sum {

/**
 * The two orders in which numpy's `np.add.reduce` adds float64 values, so a
 * kernel can reproduce a numpy sum to the bit.
 *
 * WHICH ORDER numpy uses depends on the memory layout, not on the call:
 *
 *   - CONTIGUOUS: when the reduced axis is the one numpy's iterator walks
 *     innermost (a 1-D array, a column of a Fortran-ordered panel, an (n, 1)
 *     array), the inner loop is `pairwise` below.
 *   - ACROSS ROWS: when the reduced axis is an outer one (axis 0 of a
 *     C-ordered (n, k) panel with k > 1), numpy adds whole rows into the
 *     output one after another, so each column's sum is `sequential`.
 *
 * Both start from -0.0, which is the same as starting from the first value
 * (`-0.0 + x` is x for every x, +0.0 included), and is what numpy's own
 * short base case does.
 */

/**
 * numpy's pairwise_sum: under 8 values a plain left-to-right sum; up to 128
 * eight running accumulators seeded with the first eight values, combined
 * as ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)), then the remainder
 * added one at a time; above 128 the two halves, split at n / 2 rounded
 * down to a multiple of 8, each summed the same way.
 *
 * `value_at(i)` supplies the i-th term, so a sum of products or of masked
 * values needs no buffer.
 *
 * `V` is the type summed, double unless the caller says otherwise. A type of
 * several lanes (constructible from -0.0, with + and +=, each lane adding as
 * a double does) runs the same tree in every lane at once: several sums of
 * the same length, each in numpy's order.
 */
template <typename V = double, typename F>
V pairwise(const F& value_at, std::size_t begin, std::size_t n) {
    if (n < 8) {
        V res = V(-0.0);
        for (std::size_t i = 0; i < n; ++i) res += value_at(begin + i);
        return res;
    }
    if (n <= 128) {
        V r[8];
        for (std::size_t j = 0; j < 8; ++j) r[j] = value_at(begin + j);
        std::size_t i = 8;
        const std::size_t whole = n - (n % 8);
        for (; i < whole; i += 8) {
            for (std::size_t j = 0; j < 8; ++j) r[j] += value_at(begin + i + j);
        }
        V res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += value_at(begin + i);
        return res;
    }
    std::size_t half = n / 2;
    half -= half % 8;
    return pairwise<V>(value_at, begin, half) + pairwise<V>(value_at, begin + half, n - half);
}

/**
 * A whole contiguous reduction as numpy runs it, which depends on the numpy.
 * numpy 2.0 reads the values in buffers of `buffer` (8,192), sums each
 * buffer `pairwise` and adds the buffers' sums in order; numpy 2.5 sums the
 * whole run `pairwise` in one call, which is `buffer` = 0. The caller says
 * which: the Python side probes the numpy it runs on (see
 * `overfitting._numpy_sum_buffer`). At 8,192 values or fewer the two agree.
 */
template <typename F>
double contiguous(const F& value_at, std::size_t n, std::size_t buffer = 8192) {
    if (buffer == 0 || n <= buffer) return -0.0 + pairwise(value_at, 0, n);
    double res = -0.0;
    for (std::size_t begin = 0; begin < n; begin += buffer) {
        const std::size_t len = (n - begin < buffer) ? n - begin : buffer;
        res += pairwise(value_at, begin, len);
    }
    return res;
}

/**
 * A left-to-right sum, numpy's order across the rows of a C-ordered panel.
 * `V` as for `pairwise`.
 */
template <typename V = double, typename F>
V sequential(const F& value_at, std::size_t n) {
    V res = V(-0.0);
    for (std::size_t i = 0; i < n; ++i) res += value_at(i);
    return res;
}

}  // namespace numpy_sum
}  // namespace sqt
