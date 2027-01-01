#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/correlation.hpp"

#include "sqt/isa_dispatch.hpp"
#include "sqt/numerics.hpp"
#include "sqt/omp_policy.hpp"
#include "sqt/panel_avx2.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <new>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sqt {
namespace {

// Complete columns handled together: pass 1 writes a block's values to one
// cache line of each row of D and E instead of one line per column, and
// advances that many independent Welford recursions at once (each one is a
// chain of dependent adds); pass 2 sums the pairs of two blocks as tiles of
// kTileRows x kColumnBlock. Neither changes any operation inside a pair.
constexpr std::size_t kColumnBlock = 8;
constexpr std::size_t kTileRows = 4;
// Rows of D and E a tile sums before its sums go back to memory: one
// block's chunk of E is 16 KB, so the chunk of every block a pass reads
// stays in cache while each tile's sums stay in registers.
constexpr std::size_t kRowChunk = 256;

inline double element(const double* values, std::ptrdiff_t row_stride,
                      std::ptrdiff_t col_stride, std::size_t i, std::size_t k) {
    return values[static_cast<std::ptrdiff_t>(i) * row_stride +
                  static_cast<std::ptrdiff_t>(k) * col_stride];
}

// pandas' cell, from a pair's three sums: NaN below min_periods, otherwise
// covxy / sqrt(ssqdmx * ssqdmy), and NaN when that divisor is 0 (a NaN
// divisor is not 0, so it gives covxy / NaN, as in pandas).
inline double finish(double covxy, double ssqdmx, double ssqdmy, long long nobs,
                     long long min_periods) {
    if (nobs < min_periods) return std::numeric_limits<double>::quiet_NaN();
    const double divisor = std::sqrt(ssqdmx * ssqdmy);
    if (divisor != 0.0) return covxy / divisor;
    return std::numeric_limits<double>::quiet_NaN();
}

// pandas' loop for one pair, as written in pandas/_libs/algos.pyx, over the
// rows where both values are finite. x is the column with the larger index.
double nancorr_pair(const double* values, std::ptrdiff_t row_stride,
                    std::ptrdiff_t col_stride, std::size_t n_rows, std::size_t x,
                    std::size_t y, long long min_periods) {
    long long nobs = 0;
    double meanx = 0.0, meany = 0.0, ssqdmx = 0.0, ssqdmy = 0.0, covxy = 0.0;
    for (std::size_t i = 0; i < n_rows; ++i) {
        const double vx = element(values, row_stride, col_stride, i, x);
        const double vy = element(values, row_stride, col_stride, i, y);
        if (!(numerics::is_finite(vx) && numerics::is_finite(vy))) continue;
        nobs += 1;
        const double dx = vx - meanx;
        const double dy = vy - meany;
        // `meanx += 1. / nobs * dx`: the reciprocal, then the product.
        const double inv = 1.0 / static_cast<double>(nobs);
        meanx += inv * dx;
        meany += inv * dy;
        const double rx = vx - meanx;
        ssqdmx += rx * dx;
        ssqdmy += (vy - meany) * dy;
        covxy += rx * dy;
    }
    return finish(covxy, ssqdmx, ssqdmy, nobs, min_periods);
}

// One tile of pair sums: c[8 * q + j] += d[8 * i + q] * e[8 * i + j] over
// `rows` rows of a packed block (8 doubles a row), in row order, a product
// then a sum. correlation_tile_avx2 is the same with each c row in two
// registers.
inline void correlation_tile(const double* d, const double* e, std::size_t rows,
                             double* c) {
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t q = 0; q < kTileRows; ++q) {
            const double dq = d[kColumnBlock * i + q];
            for (std::size_t j = 0; j < kColumnBlock; ++j)
                c[kColumnBlock * q + j] += dq * e[kColumnBlock * i + j];
        }
    }
}

}  // namespace

void pearson_correlation_into(const double* values,
                              std::size_t total_rows,
                              std::size_t n_cols,
                              std::ptrdiff_t row_stride,
                              std::ptrdiff_t col_stride,
                              long long min_periods,
                              double* out) {
    if (n_cols == 0) return;
    const char* fn = "pearson_correlation";
    const long long n_cols_ll = numerics::checked_narrow_to_ll(n_cols, fn);
    const long long input_rows = numerics::checked_narrow_to_ll(total_rows, fn);
    if (input_rows < 2 || input_rows < min_periods) {
        std::fill_n(out, numerics::checked_mul(n_cols, n_cols, fn),
                    std::numeric_limits<double>::quiet_NaN());
        return;
    }

    // Which columns are finite on every row. A pair of two such columns sees
    // every row, which is what lets its Welford sequences be shared.
    std::vector<std::size_t> complete;
    std::vector<unsigned char> is_complete(n_cols, 0);
    complete.reserve(n_cols);
    for (std::size_t k = 0; k < n_cols; ++k) {
        bool finite = true;
        for (std::size_t i = 0; i < total_rows && finite; ++i)
            finite = numerics::is_finite(element(values, row_stride, col_stride, i, k));
        if (finite) {
            is_complete[k] = 1;
            complete.push_back(k);
        }
    }
    // Whole-market gaps (e.g. the first return) leave no complete columns.
    // Intersect the finite columns of the nonempty rows. These columns all
    // see exactly the same sequence, even if some other ticker misses a
    // print. Keep indices in input order for pandas' asymmetric recurrence.
    // A mixed row with data only in a previously dropped column still counts.
    std::vector<std::size_t> retained;
    const auto shared_rows = [&]() {
        for (std::size_t k = 0; k < n_cols; ++k) complete.push_back(k);
        for (std::size_t i = 0; i < total_rows; ++i) {
            const auto present = [&](std::size_t k) {
                return numerics::is_finite(element(values, row_stride, col_stride, i, k));
            };
            std::size_t first = 0;
            while (first < n_cols && !present(first)) ++first;
            if (first == n_cols) continue;
            retained.push_back(i);
            const auto end = std::remove_if(complete.begin(), complete.end(),
                [&](std::size_t k) { return !present(k); });
            complete.erase(end, complete.end());
            if (complete.size() < kColumnBlock) {
                // No later row can add a column back. Skip packing when
                // even the first block would be partial.
                return false;
            }
        }
        return true;
    };

    const auto run_blocked = [&](std::size_t n_rows) {
        const long long nobs_complete = static_cast<long long>(n_rows);
        if (nobs_complete < 2 || nobs_complete < min_periods) {
            std::fill_n(out, numerics::checked_mul(n_cols, n_cols, fn),
                        std::numeric_limits<double>::quiet_NaN());
            return;
        }
        const std::size_t kc = complete.size();

        // D[i, a] = v - mean after row i's update and E[i, a] = v - mean
        // before it, for complete column a, packed by blocks of columns:
        // block k's row i is the 8 doubles at (k * n_rows + i) * 8, +0.0
        // past the last column. acc holds the lower triangle of the pair
        // sums, row a contiguous.
        const std::size_t n_blocks = (kc + kColumnBlock - 1) / kColumnBlock;
        const std::size_t panel = numerics::checked_mul(
            numerics::checked_mul(n_blocks, n_rows, fn), kColumnBlock, fn);
        std::vector<double> D(panel), E(panel), ssq(kc, 0.0);
        std::vector<double> acc(numerics::checked_mul(kc, kc, fn), 0.0);
        double* const d_data = D.data();
        double* const e_data = E.data();
        double* const ssq_data = ssq.data();
        double* const acc_data = acc.data();
        const std::size_t* const complete_data = complete.data();
        const std::size_t* const row_indices = retained.empty() ? nullptr : retained.data();
        const long long n_blocks_ll = numerics::checked_narrow_to_ll(n_blocks, fn);

        // Pass 1: each complete column's Welford recursion, once. Every row
        // is complete, so nobs on row i is i + 1 in every column, and its
        // reciprocal is computed once per row -- the same division of the
        // same operands pandas performs per pair.
        {  // Release the column team before counting the pair phase.
            const omp_policy::parallel_call columns_call(
                n_blocks, n_rows * kColumnBlock, omp_policy::cost::correlation_columns);
#ifdef _OPENMP
            #pragma omp parallel for schedule(guided) \
                if (columns_call.parallel()) \
                num_threads(columns_call.threads())
#endif
            for (long long blk = 0; blk < n_blocks_ll; ++blk) {
                const std::size_t a0 = static_cast<std::size_t>(blk) * kColumnBlock;
                const std::size_t width = std::min(kColumnBlock, kc - a0);
                double mean[kColumnBlock];
                double sum_sq[kColumnBlock];
                std::ptrdiff_t offset[kColumnBlock];
                for (std::size_t j = 0; j < width; ++j) {
                    mean[j] = 0.0;
                    sum_sq[j] = 0.0;
                    offset[j] = static_cast<std::ptrdiff_t>(complete_data[a0 + j]) * col_stride;
                }
                for (std::size_t i = 0; i < n_rows; ++i) {
                    const double inv = 1.0 / static_cast<double>(i + 1);
                    const std::size_t src = row_indices ? row_indices[i] : i;
                    const double* row = values + static_cast<std::ptrdiff_t>(src) * row_stride;
                    double* d_row = d_data + (a0 * n_rows + i * kColumnBlock);
                    double* e_row = e_data + (a0 * n_rows + i * kColumnBlock);
                    for (std::size_t j = 0; j < width; ++j) {
                        const double v = row[offset[j]];
                        const double before = v - mean[j];
                        e_row[j] = before;
                        mean[j] += inv * before;
                        const double after = v - mean[j];
                        d_row[j] = after;
                        sum_sq[j] += after * before;
                    }
                }
                for (std::size_t j = 0; j < width; ++j) ssq_data[a0 + j] = sum_sq[j];
            }
        }

        // Pass 2: covxy for every complete pair (a, b <= a), summed over the
        // rows in order. The rows go in chunks; within a chunk, each tile of
        // 4 columns a against a block of 8 columns b adds the chunk's rows
        // to its 32 sums in registers, then writes them back, so a sum takes
        // its rows in order chunk after chunk. A tile's other columns
        // (b > a, or past the last) are computed and dropped. The triangle's
        // rows grow with a, so the widest blocks go first and are handed out
        // one at a time; the answer does not depend on which thread takes
        // which block.
        const bool avx2 = detect_isa_features().avx2;
        const omp_policy::parallel_call pairs_call(
            n_blocks, n_rows * kc * kColumnBlock / 2, omp_policy::cost::correlation_pairs);
#ifdef _OPENMP
        #pragma omp parallel if (pairs_call.parallel()) num_threads(pairs_call.threads())
#endif
        for (std::size_t i0 = 0; i0 < n_rows; i0 += kRowChunk) {
            const std::size_t rows = std::min(kRowChunk, n_rows - i0);
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (long long t = 0; t < n_blocks_ll; ++t) {
                const std::size_t blk = n_blocks - 1 - static_cast<std::size_t>(t);
                const double* d_block = d_data + (blk * n_rows + i0) * kColumnBlock;
                for (std::size_t bb = 0; bb <= blk; ++bb) {
                    const double* e_block = e_data + (bb * n_rows + i0) * kColumnBlock;
                    const std::size_t b0 = bb * kColumnBlock;
                    for (std::size_t q0 = 0; q0 < kColumnBlock; q0 += kTileRows) {
                        const std::size_t a0 = blk * kColumnBlock + q0;
                        if (a0 >= kc) break;
                        double c[kTileRows * kColumnBlock];
                        for (std::size_t q = 0; q < kTileRows; ++q) {
                            const std::size_t a = a0 + q;
                            for (std::size_t j = 0; j < kColumnBlock; ++j) {
                                const std::size_t b = b0 + j;
                                c[kColumnBlock * q + j] =
                                    (a < kc && b <= a) ? acc_data[a * kc + b] : 0.0;
                            }
                        }
                        if (avx2)
                            correlation_tile_avx2(d_block + q0, e_block, rows, c);
                        else
                            correlation_tile(d_block + q0, e_block, rows, c);
                        for (std::size_t q = 0; q < kTileRows && a0 + q < kc; ++q) {
                            const std::size_t a = a0 + q;
                            for (std::size_t j = 0; j < kColumnBlock && b0 + j <= a; ++j)
                                acc_data[a * kc + b0 + j] = c[kColumnBlock * q + j];
                        }
                    }
                }
            }
        }

        // Pass 3: the cells. ssqdmx is x's (the larger index), as in pandas.
        for (std::size_t a = 0; a < kc; ++a) {
            const std::size_t x = complete_data[a];
            for (std::size_t b = 0; b <= a; ++b) {
                const std::size_t y = complete_data[b];
                const double r = finish(acc_data[a * kc + b], ssq_data[a], ssq_data[b],
                                        nobs_complete, min_periods);
                out[x * n_cols + y] = r;
                out[y * n_cols + x] = r;
            }
        }
    };

    if (!complete.empty()) {
        run_blocked(total_rows);
    } else if (n_cols >= kColumnBlock) {
        try {
            if (shared_rows()) {
                run_blocked(retained.size());
                for (std::size_t k : complete) is_complete[k] = 1;
            } else {
                complete.clear();
            }
        } catch (const std::bad_alloc&) {
            // Shared gaps used to need no packing buffers. Keep the same
            // pairwise calculation available under memory pressure.
            complete.clear();
        }
        std::vector<std::size_t>().swap(retained);
    }

    // All remaining pairs use pandas' loop over their own complete rows.
    if (complete.size() < n_cols) {
        const unsigned char* const complete_flag = is_complete.data();
        // The extra call and four sets of state only pay on longer panels.
        // The vector counters are exact integer doubles through 2^53.
        const bool quads = n_cols >= 8 && total_rows >= 32 &&
                           input_rows <= (1LL << 53) && detect_isa_features().avx2;
        const omp_policy::parallel_call gapped_call(
            n_cols, total_rows * n_cols / 2, omp_policy::cost::correlation_gapped_pairs);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) \
            if (gapped_call.parallel()) \
            num_threads(gapped_call.threads())
#endif
        for (long long xl = 0; xl < n_cols_ll; ++xl) {
            const auto x = static_cast<std::size_t>(xl);
            for (std::size_t y = 0; y <= x; ++y) {
                if (complete_flag[x] && complete_flag[y]) continue;
                // Four adjacent pairs, all in the lower triangle and none
                // already covered by the blocked loop. Leave tails and
                // isolated gaps between complete pairs to nancorr_pair.
                if (quads && x - y >= 3 &&
                    (!complete_flag[x] ||
                     !(complete_flag[y + 1] || complete_flag[y + 2] || complete_flag[y + 3]))) {
                    CorrelationQuad q;
                    correlation_gapped_avx2(
                        values + static_cast<std::ptrdiff_t>(x) * col_stride,
                        values + static_cast<std::ptrdiff_t>(y) * col_stride,
                        total_rows, row_stride, col_stride, q);
                    for (std::size_t lane = 0; lane < 4; ++lane) {
                        const double r = finish(q.xy[lane], q.xx[lane], q.yy[lane],
                                                static_cast<long long>(q.count[lane]),
                                                min_periods);
                        out[x * n_cols + y + lane] = r;
                        out[(y + lane) * n_cols + x] = r;
                    }
                    y += 3;
                    continue;
                }
                const double r =
                    nancorr_pair(values, row_stride, col_stride, total_rows, x, y, min_periods);
                out[x * n_cols + y] = r;
                out[y * n_cols + x] = r;
            }
        }
    }
}

}  // namespace sqt
