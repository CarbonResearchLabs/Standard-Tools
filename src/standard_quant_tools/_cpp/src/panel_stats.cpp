#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/panel_stats.hpp"

#include "sqt/numerics.hpp"
#include "sqt/numpy_sum.hpp"
#include "sqt/omp_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sqt {
namespace {

/**
 * pandas' linear-interpolated quantile over the first `n` values of an
 * UNORDERED buffer. The buffer is partially reordered in place.
 *
 * `Series.quantile(q)` places the result at h = (n-1)*q and interpolates
 * between the two neighbouring order statistics. Rounding h to an index --
 * which is what a bare nth_element gives -- disagrees with pandas on almost
 * every column that is not exactly (n-1)*q integral, so the interpolation
 * is the point of this helper rather than a refinement of it.
 *
 * Nothing about the buffer's order may be assumed on entry. The same buffer
 * serves the q_low call and then the q_high call, so what the second call
 * sees is the first call's partition, which orders only the neighbourhood
 * of ITS pivot. q == 1 used to read slot n-1 directly on the strength of a
 * parameter name that said the buffer was sorted: the answer was whatever
 * element the partition had left there, not the maximum -- wrong on most
 * columns of more than 32 values, the size below which the standard
 * library's nth_element insertion-sorts and so hid it.
 */
double interpolated_quantile(std::vector<double>& scratch,
                             std::size_t n,
                             double q) {
    if (n == 0) return std::nan("");
    if (n == 1) return scratch[0];

    const double h = static_cast<double>(n - 1) * q;
    double lower_pos = std::floor(h);
    const double frac = h - lower_pos;
    auto lower_index = static_cast<std::size_t>(lower_pos);
    if (lower_index >= n - 1) {
        // Only q == 1 reaches here (floor((n-1)*q) < n-1 for every q < 1),
        // and its answer is the maximum, found by a scan rather than read
        // from a slot nothing has ordered. On finite data that is exactly
        // pandas' quantile(1.0). An infinity never reaches this kernel from
        // Python: the binding and fit_preprocessing refuse one, because
        // this answered +inf where pandas 2.x answers NaN (its
        // interpolation forms inf - inf), and neither is a usable bound.
        return *std::max_element(scratch.begin(),
                                 scratch.begin() + static_cast<std::ptrdiff_t>(n));
    }

    // Only the two order statistics that bracket h are needed, so a full
    // sort is wasted work: two nth_element passes are O(n) each. The second
    // searches only the tail the first left above the pivot, which is where
    // the upper neighbour must be.
    std::nth_element(scratch.begin(),
                     scratch.begin() + static_cast<std::ptrdiff_t>(lower_index),
                     scratch.begin() + static_cast<std::ptrdiff_t>(n));
    const double low_value = scratch[lower_index];
    if (frac == 0.0) return low_value;

    const double high_value =
        *std::min_element(scratch.begin() +
                              static_cast<std::ptrdiff_t>(lower_index + 1),
                          scratch.begin() + static_cast<std::ptrdiff_t>(n));
    return low_value + frac * (high_value - low_value);
}


}  // namespace

bool fit_preprocess_stats(const double* values,
                          std::size_t n_rows,
                          std::size_t n_cols,
                          PanelLayout layout,
                          double q_low,
                          double q_high,
                          PreprocessStats out,
                          bool* infinite_columns) {
    if (n_cols == 0) return true;
    // A zero-row panel still has columns, and each of them is "entirely
    // missing" rather than absent -- so the outputs must be filled with the
    // all-NaN rule, not left at whatever the caller allocated. Returning
    // early on a null pointer got this wrong: an empty std::vector's data()
    // is null, so a legitimate (0, n_cols) panel silently kept uninitialized
    // stats and the caller then divided by them.
    const bool readable = (values != nullptr) && n_rows > 0;

    // A per-column failure flag rather than an exception: an exception
    // escaping an OpenMP structured block is undefined behaviour, and this
    // file is compiled with OpenMP on. Same containment the other parallel
    // kernels here use.
    bool alloc_error = false;

    const sqt::omp_policy::parallel_call omp_call(n_cols, n_rows,
                                                  sqt::omp_policy::cost::fit_preprocess);
    #pragma omp parallel for schedule(guided) reduction(|| : alloc_error) \
        if (omp_call.parallel()) \
        num_threads(sqt::omp_policy::max_threads() > 0 \
                        ? sqt::omp_policy::max_threads() : omp_get_max_threads())
    for (std::ptrdiff_t col = 0; col < static_cast<std::ptrdiff_t>(n_cols); ++col) {
        const auto c = static_cast<std::size_t>(col);

        // Gather the column into a contiguous, thread-local buffer, in row
        // order. nth_element needs to permute it anyway, and it must not
        // touch the caller's data. Copying once and working contiguously
        // beats striding through the original twice. A column-major panel
        // (a DataFrame's own layout) makes the gather itself contiguous; a
        // row-major one reads every cache line of the panel per column.
        std::vector<double> scratch;
        try {
            scratch.resize(n_rows);
        } catch (const std::bad_alloc&) {
            alloc_error = true;
            continue;
        }

        std::size_t finite_count = 0;
        bool infinite = false;
        if (readable) {
            const double* column = values + layout.at(0, c);
            for (std::size_t row = 0; row < n_rows; ++row) {
                const double v = column[static_cast<std::ptrdiff_t>(row) * layout.row];
                // NaN is skipped, matching Series.quantile/std. Infinities
                // are NOT: pandas treats only NaN as missing, so an inf is a
                // real (if pathological) order statistic and sorts as one
                // here. The Python binding refuses a panel holding one,
                // from the flag below, so that case is a C++ caller's.
                infinite |= numerics::is_inf(v);
                if (!numerics::is_nan(v)) scratch[finite_count++] = v;
            }
        }
        if (infinite_columns != nullptr) infinite_columns[c] = infinite;

        if (finite_count == 0) {
            out.lo[c] = std::nan("");
            out.hi[c] = std::nan("");
            out.mean[c] = std::nan("");
            // std=1.0 keeps the caller's division defined; fit_preprocessing
            // makes the same substitution in Python.
            out.stdev[c] = 1.0;
            continue;
        }

        const double lo = interpolated_quantile(scratch, finite_count, q_low);
        const double hi = interpolated_quantile(scratch, finite_count, q_high);
        out.lo[c] = lo;
        out.hi[c] = hi;

        // Mean and ddof=1 standard deviation of the CLIPPED column. Two
        // passes rather than one from sum and sum-of-squares: on
        // return-scale data the one-pass form differences two nearly equal
        // large numbers and loses most of its significant digits, the same
        // trap the cross-sectional IC had to avoid. Both passes sum
        // pairwise, which is what numpy does and therefore what agreeing
        // with pandas requires.
        const double* buffer = scratch.data();
        const double mean =
            numpy_sum::pairwise(
                [&](std::size_t i) {
                    return std::min(std::max(buffer[i], lo), hi);
                },
                0, finite_count) /
            static_cast<double>(finite_count);
        out.mean[c] = mean;

        if (finite_count < 2) {
            out.stdev[c] = 1.0;
            continue;
        }
        const double sum_sq = numpy_sum::pairwise(
            [&](std::size_t i) {
                const double d = std::min(std::max(buffer[i], lo), hi) - mean;
                return d * d;
            },
            0, finite_count);
        const double variance = sum_sq / static_cast<double>(finite_count - 1);
        const double stdev = std::sqrt(variance);
        // A constant column has no dispersion to divide by. 1.0 leaves it at
        // its centered value (zero) rather than producing inf or NaN, which
        // is what fit_preprocessing does.
        out.stdev[c] = (stdev > 0.0 && std::isfinite(stdev)) ? stdev : 1.0;
    }

    return !alloc_error;
}

void apply_preprocess_stats(const double* values,
                            std::size_t n_rows,
                            std::size_t n_cols,
                            PanelLayout layout,
                            const PreprocessStats& stats,
                            double* out,
                            PanelLayout out_layout) {
    if (values == nullptr || out == nullptr || n_cols == 0) return;

    const sqt::omp_policy::parallel_call omp_call(n_rows, n_cols,
                                                  sqt::omp_policy::cost::apply_preprocess);

    // NaN passes through untouched: Series.clip leaves missing values
    // missing rather than pinning them to a bound.
    //
    // numerics::is_nan, not std::isnan: under MSVC the latter is a call into
    // the CRT DLL for every value, and that call -- not the static schedule,
    // nor memory -- was a quarter to a third of this loop's serial time
    // (1.3-1.5x faster without it, measured; numerics.hpp has why).
    if (layout.row == 1 && out_layout.row == 1) {
        // Both column-major, a DataFrame's layout: each column is one
        // contiguous run with its four parameters in registers. Parallel
        // over (column, block of rows) so a panel of few columns still
        // spreads across the threads; every value is computed on its own,
        // so the split cannot change a bit. The block is long enough to
        // stream and short enough that ten columns of 630,000 rows make
        // hundreds of tasks. schedule(static) for the reason given below:
        // every task is the same work, and the loop is bandwidth bound.
        constexpr std::size_t kBlock = 8192;
        const std::size_t blocks = (n_rows + kBlock - 1) / kBlock;
        const auto tasks = static_cast<std::ptrdiff_t>(blocks * n_cols);
        #pragma omp parallel for schedule(static) \
            if (omp_call.parallel()) \
            num_threads(sqt::omp_policy::max_threads() > 0 \
                            ? sqt::omp_policy::max_threads() : omp_get_max_threads())
        for (std::ptrdiff_t task = 0; task < tasks; ++task) {
            const std::size_t c = static_cast<std::size_t>(task) / blocks;
            const std::size_t begin = (static_cast<std::size_t>(task) % blocks) * kBlock;
            const std::size_t end = std::min(begin + kBlock, n_rows);
            const double lo = stats.lo[c];
            const double hi = stats.hi[c];
            const double mean = stats.mean[c];
            const double stdev = stats.stdev[c];
            const double* src = values + layout.at(0, c);
            double* dst = out + out_layout.at(0, c);
            for (std::size_t r = begin; r < end; ++r) {
                const double v = src[r];
                const double z = (std::min(std::max(v, lo), hi) - mean) / stdev;
                dst[r] = numerics::is_nan(v) ? v : z;
            }
        }
        return;
    }

    // Any other layout: parallel over ROW BLOCKS, with the inner loop over
    // columns. Row-major means the inner loop walks contiguous memory, and the four per-column
    // parameter arrays are small enough to stay in L1 for the whole sweep --
    // so each row costs one streaming read, one streaming write, and no
    // cache pressure from the parameters.
    //
    // schedule(static), against this codebase's guided default, and the
    // exception is earned rather than assumed. omp_policy's case for guided
    // rests on work per iteration varying; here it provably does not --
    // every row is the same n_cols operations, and the only branch is a NaN
    // check whose cost does not depend on the answer. What this loop IS, is
    // memory-bandwidth bound, and guided's shrinking, non-contiguous chunks
    // work against the hardware prefetcher exactly when sequential
    // streaming is the only thing that matters. Measured at 504,000 x 8,
    // static was the better of the two at every thread count above one.
    //
    // Scaling flattens near the physical core count (19.2 ms at one thread,
    // ~6-7 ms from eight upward) because the memory system, not the ALUs,
    // is the limit. That is a property of the kernel on any machine and
    // needs no thread cap tuned to this one; the point-to-point wobble
    // beyond that is measurement noise on a workstation with other work on
    // it, not a scheduling defect worth engineering against.
    #pragma omp parallel for schedule(static) \
        if (omp_call.parallel()) \
        num_threads(sqt::omp_policy::max_threads() > 0 \
                        ? sqt::omp_policy::max_threads() : omp_get_max_threads())
    for (std::ptrdiff_t row = 0; row < static_cast<std::ptrdiff_t>(n_rows); ++row) {
        const double* src = values + row * layout.row;
        double* dst = out + row * out_layout.row;
        for (std::size_t c = 0; c < n_cols; ++c) {
            const auto ci = static_cast<std::ptrdiff_t>(c);
            const double v = src[ci * layout.col];
            if (numerics::is_nan(v)) {
                dst[ci * out_layout.col] = v;
                continue;
            }
            const double clipped = std::min(std::max(v, stats.lo[c]), stats.hi[c]);
            dst[ci * out_layout.col] = (clipped - stats.mean[c]) / stats.stdev[c];
        }
    }
}


namespace {

/**
 * Bucket rows by date in O(n_rows), replacing the caller's argsort.
 *
 * The Python path sorted the whole panel by date code (O(n log n)) and then
 * gathered both columns through the permutation. A counting sort does the
 * same job in one counting pass and one scatter pass, and it is stable, so
 * rows keep their original relative order inside a date -- which matters
 * because a tie-break that depended on the sort would otherwise differ from
 * the reference implementation.
 *
 * `keep(i)` decides whether row i participates; excluded rows land nowhere,
 * so the buckets contain exactly the usable rows.
 */
template <typename Keep>
bool bucket_by_date(const long long* date_codes,
                    std::size_t n_rows,
                    std::size_t n_dates,
                    const Keep& keep,
                    std::vector<std::size_t>& offsets,
                    std::vector<std::size_t>& counts,
                    std::vector<std::size_t>& order) {
    try {
        offsets.assign(n_dates + 1, 0);
        counts.assign(n_dates, 0);
    } catch (const std::bad_alloc&) {
        return false;
    }

    // Date-major input with no exclusions already has the required
    // stable order. Count runs up to the first inversion or missing pair.
    // In the interleaved case resume the usual counting pass immediately.
    std::size_t i = 0;
    std::size_t previous = 0;
    while (i < n_rows) {
        const long long code = date_codes[i];
        const auto d = static_cast<std::size_t>(code);
        if (code < 0 || d >= n_dates || d < previous || !keep(i)) break;
        const std::size_t start = i++;
        while (i < n_rows && date_codes[i] == code && keep(i)) ++i;
        counts[d] = i - start;
        previous = d;
    }
    const bool identity = i == n_rows;
    for (; i < n_rows; ++i) {
        const long long code = date_codes[i];
        if (code >= 0 && static_cast<std::size_t>(code) < n_dates && keep(i))
            ++counts[static_cast<std::size_t>(code)];
    }
    std::size_t running = 0;
    for (std::size_t d = 0; d < n_dates; ++d) {
        offsets[d] = running;
        running += counts[d];
    }
    offsets[n_dates] = running;

    order.clear();
    if (identity) return true;
    try {
        order.resize(running);
    } catch (const std::bad_alloc&) {
        return false;
    }
    // Reuse counts as scatter cursors, then recover lengths from offsets.
    std::copy_n(offsets.begin(), n_dates, counts.begin());
    for (std::size_t row = 0; row < n_rows; ++row) {
        const long long code = date_codes[row];
        if (code >= 0 && static_cast<std::size_t>(code) < n_dates && keep(row))
            order[counts[static_cast<std::size_t>(code)]++] = row;
    }
    for (std::size_t d = 0; d < n_dates; ++d)
        counts[d] = offsets[d + 1] - offsets[d];
    return true;
}

inline std::size_t row_at(const std::vector<std::size_t>& order, std::size_t i) {
    return order.empty() ? i : order[i];
}

/**
 * NaN into every row of an (n_rows, n_cols) output whose date code
 * bucket_by_date dropped.
 *
 * The per-row kernels write only the rows they bucketed, so without this a
 * dropped row came back as uninitialised memory -- different garbage on
 * every call. NaN is the missing-value marker these kernels already use for
 * a value they cannot place. Called only when `bucketed < n_rows`, so the
 * valid path pays one comparison.
 */
void fill_rows_outside_dates(const long long* date_codes,
                             std::size_t n_rows,
                             std::size_t n_cols,
                             std::size_t n_dates,
                             std::size_t bucketed,
                             double* out,
                             PanelLayout out_layout) {
    if (bucketed >= n_rows) return;
    for (std::size_t i = 0; i < n_rows; ++i) {
        const long long code = date_codes[i];
        if (code < 0 || static_cast<std::size_t>(code) >= n_dates) {
            for (std::size_t c = 0; c < n_cols; ++c)
                out[out_layout.at(i, c)] = std::numeric_limits<double>::quiet_NaN();
        }
    }
}

/**
 * A double's bits as an unsigned key in the same order as the value: flip
 * every bit of a negative, set the sign bit of anything else. -0.0 and +0.0
 * get two adjacent keys with nothing between them, so they still meet as one
 * tie group where the ranking compares the values themselves. NaN has no
 * place in the order and never reaches a ranking: every caller drops it.
 */
inline std::uint64_t order_key(double x) noexcept {
    std::uint64_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    return (bits >> 63) ? ~bits : (bits | 0x8000000000000000ULL);
}

struct KeyedIndex {
    std::uint64_t key;
    std::size_t index;
};

/** Buffers one thread reuses across the segments it ranks. */
struct RankScratch {
    std::vector<std::size_t> order;
    std::vector<KeyedIndex> keyed, spare;
};

/**
 * Below this many values a comparison sort is faster than the radix sort,
 * whose eight 256-bucket histograms cost the same whatever the segment's
 * size (measured: 2.2x slower at 128 values, even at 192, 1.25x faster at
 * 224 and 2x at 500).
 */
constexpr std::size_t kRadixSortMin = 256;

/**
 * Sort `idx[0, count)` by values[idx[i]], ascending.
 *
 * From kRadixSortMin values on, an LSD radix sort over the order keys, one
 * byte a pass, skipping a pass whose byte is the same for every value: no
 * comparisons and nothing to mispredict, against the comparison sort's
 * n log n branches that go either way on unordered data -- 2x on 500 values
 * and 2.7x on 5,000, measured. A byte a pass rather than 11 bits: a
 * histogram of 2,048 buckets cost more to clear and scan than the passes it
 * saved, 1.3-1.9x slower at 192-500 values. Which of two equal values comes
 * first is all the two sorts can disagree on, and a tie group's rank is the
 * mean of its ordinals whatever its order inside, so the ranks are the same.
 *
 * The comparison sort stays below the cutoff, for a segment too long for
 * the 32-bit bucket counts, and if the key buffers cannot be had.
 */
void sort_by_value(const double* values, std::size_t* idx, std::size_t count,
                   std::vector<KeyedIndex>& keyed, std::vector<KeyedIndex>& spare) {
    const auto by_value = [values](std::size_t a, std::size_t b) {
        return values[a] < values[b];
    };
    if (count < kRadixSortMin ||
        count > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        std::sort(idx, idx + count, by_value);
        return;
    }
    try {
        keyed.resize(count);
        spare.resize(count);
    } catch (const std::bad_alloc&) {
        std::sort(idx, idx + count, by_value);
        return;
    }

    constexpr int kPasses = 8;
    constexpr std::size_t kBuckets = 256;
    std::uint32_t histogram[kPasses][kBuckets] = {};
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t key = order_key(values[idx[i]]);
        keyed[i] = {key, idx[i]};
        for (int p = 0; p < kPasses; ++p) ++histogram[p][(key >> (8 * p)) & 0xFF];
    }
    KeyedIndex* src = keyed.data();
    KeyedIndex* dst = spare.data();
    for (int p = 0; p < kPasses; ++p) {
        std::uint32_t* bucket = histogram[p];
        const int shift = 8 * p;
        if (bucket[(src[0].key >> shift) & 0xFF] == count) continue;
        std::uint32_t running = 0;
        for (std::size_t b = 0; b < kBuckets; ++b) {
            const std::uint32_t c = bucket[b];
            bucket[b] = running;
            running += c;
        }
        for (std::size_t i = 0; i < count; ++i) {
            dst[bucket[(src[i].key >> shift) & 0xFF]++] = src[i];
        }
        std::swap(src, dst);
    }
    for (std::size_t i = 0; i < count; ++i) idx[i] = src[i].index;
}

template <typename Index>
void write_ranks(const double* values, std::size_t n, double* out, Index index) {
    std::size_t i = 0;
    while (i < n) {
        std::size_t j = i + 1;
        while (j < n && values[index(j)] == values[index(i)]) ++j;
        // Ordinals are 1-based; the mean of i+1 .. j is (i + j + 1) / 2.
        const double mean_rank =
            (static_cast<double>(i) + static_cast<double>(j) + 1.0) * 0.5;
        for (std::size_t k = i; k < j; ++k) out[index(k)] = mean_rank;
        i = j;
    }
}

/**
 * Average ranks over one contiguous block, matching Series.rank()'s default.
 *
 * Ties take the MEAN of the ordinals they span. Getting this wrong does not
 * fail loudly -- it produces a correlation that is quietly a little
 * different from pandas' -- which is why it is factored out and tested
 * directly rather than inlined twice.
 *
 * `rank_scratch` is the caller's per-thread buffers, reused across dates
 * so a 2,000-date panel does not allocate 2,000 times.
 */
void average_ranks(const double* values,
                   std::size_t n,
                   RankScratch& rank_scratch,
                   double* out,
                   bool allow_parallel_sort = false) {
    // Constant indicators, already-ranked features and ordered labels
    // need no sort. Random data generally exits the check in a few steps.
    if (n == 0) return;
    if (std::is_sorted(values, values + n)) {
        write_ranks(values, n, out, [](std::size_t i) { return i; });
        return;
    }
    if (std::is_sorted(values, values + n, [](double a, double b) { return a > b; })) {
        write_ranks(values, n, out, [n](std::size_t i) { return n - 1 - i; });
        return;
    }
    std::vector<std::size_t>& scratch = rank_scratch.order;
    scratch.resize(n);
    for (std::size_t i = 0; i < n; ++i) scratch[i] = i;

    // The POOLED correlation is one enormous segment, so the per-date
    // parallelism that carries the cross-sectional case does nothing for it
    // and the whole cost is this one sort. Splitting it into per-thread
    // runs and merging them recovers the parallelism; measured on 2,000,000
    // rows the single-threaded version was barely faster than numpy's,
    // which is not a reason to have written a kernel.
    //
    // Only for a segment big enough to pay for the merges. Every date in a
    // cross-sectional call is far below this, so they take the plain sort
    // and never enter the parallel region -- which matters, because this is
    // itself called from inside a parallel loop there.
    constexpr std::size_t kParallelSortMin = 50000;
#ifdef _OPENMP
    // Pooled correlations ranked from several threads at once share the
    // cores (omp_policy.hpp): each sort takes an equal part of the threads
    // among the calls in a parallel region. The run count follows the share;
    // the ranks do not depend on it.
    const sqt::omp_policy::parallel_call omp_call(allow_parallel_sort &&
                                                  n >= kParallelSortMin);
    const int configured = sqt::omp_policy::shared_threads();
    const int usable = configured > 0 ? configured : omp_get_max_threads();
    if (omp_call.parallel() && usable > 1) {
        const auto chunks = static_cast<std::size_t>(usable);
        std::vector<std::size_t> bounds(chunks + 1);
        for (std::size_t c = 0; c <= chunks; ++c) {
            bounds[c] = n * c / chunks;
        }
        #pragma omp parallel for schedule(static) num_threads(usable)
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(chunks); ++c) {
            const auto i = static_cast<std::size_t>(c);
            std::vector<KeyedIndex> keyed, spare;
            sort_by_value(values, scratch.data() + bounds[i], bounds[i + 1] - bounds[i],
                          keyed, spare);
        }
        // Pairwise merge, halving the run count each round. The rounds are
        // sequential but each round's merges are independent.
        const auto by_value = [values](std::size_t a, std::size_t b) {
            return values[a] < values[b];
        };
        for (std::size_t width = 1; width < chunks; width *= 2) {
            const std::size_t stride = width * 2;
            const auto pairs =
                static_cast<std::ptrdiff_t>((chunks + stride - 1) / stride);
            #pragma omp parallel for schedule(static) num_threads(usable)
            for (std::ptrdiff_t pair = 0; pair < pairs; ++pair) {
                const std::size_t left = static_cast<std::size_t>(pair) * stride;
                const std::size_t mid = left + width;
                if (mid >= chunks) continue;
                const std::size_t right = std::min(left + stride, chunks);
                std::inplace_merge(
                    scratch.begin() + static_cast<std::ptrdiff_t>(bounds[left]),
                    scratch.begin() + static_cast<std::ptrdiff_t>(bounds[mid]),
                    scratch.begin() + static_cast<std::ptrdiff_t>(bounds[right]),
                    by_value);
            }
        }
    } else {
        sort_by_value(values, scratch.data(), n, rank_scratch.keyed, rank_scratch.spare);
    }
#else
    (void)allow_parallel_sort;
    sort_by_value(values, scratch.data(), n, rank_scratch.keyed, rank_scratch.spare);
#endif
    write_ranks(values, n, out, [&](std::size_t i) { return scratch[i]; });
}

/** Whether any value in the block differs from the first. */
bool block_varies(const double* x, std::size_t n) {
    for (std::size_t i = 1; i < n; ++i) {
        if (x[i] != x[0]) return true;
    }
    return false;
}

/** cov / sqrt(var_x * var_y), with an undefined or non-finite answer as 0.0. */
double finish_correlation(double cov, double var_x, double var_y) {
    const double denom = std::sqrt(var_x * var_y);
    if (!(denom > 0.0)) return 0.0;  // constant cross-section: undefined -> 0.0
    const double r = cov / denom;
    return std::isfinite(r) ? r : 0.0;
}

/**
 * Pearson correlation of two equal-length blocks, centered form.
 *
 * The n*Sxy - Sx*Sy shortcut differences two nearly equal large numbers on
 * return-scale data and loses most of its significant digits; this is the
 * same two-pass form numpy's corrcoef uses, and the reason the Python
 * implementation was written that way too.
 */
double centered_correlation(const double* x, const double* y, std::size_t n) {
    if (n < 2) return 0.0;
    // A constant side is decided from the values, not from the variance:
    // the mean of a constant block is not exactly that constant when 1/n is
    // inexact (n = 49, 107, ...), which left a variance near 1e-33 and a
    // correlation of rounding residue where the contract is 0.0.
    if (!(block_varies(x, n) && block_varies(y, n))) return 0.0;
    const double inv_n = 1.0 / static_cast<double>(n);
    const double mean_x = numpy_sum::pairwise([x](std::size_t i) { return x[i]; }, 0, n) * inv_n;
    const double mean_y = numpy_sum::pairwise([y](std::size_t i) { return y[i]; }, 0, n) * inv_n;

    const double cov = numpy_sum::pairwise(
        [&](std::size_t i) { return (x[i] - mean_x) * (y[i] - mean_y); }, 0, n);
    const double var_x = numpy_sum::pairwise(
        [&](std::size_t i) { const double d = x[i] - mean_x; return d * d; }, 0, n);
    const double var_y = numpy_sum::pairwise(
        [&](std::size_t i) { const double d = y[i] - mean_y; return d * d; }, 0, n);
    return finish_correlation(cov, var_x, var_y);
}

/**
 * centered_correlation with the x side's work already done: `dx` holds
 * x[i] - mean_x, the same subtraction centered_correlation makes, and
 * `var_x` its pairwise sum of squares. The caller has checked that both
 * sides vary. The same operations in the same order, so the same bits.
 */
double correlation_with_centered(const double* dx, double var_x, const double* y,
                                 std::size_t n) {
    const double inv_n = 1.0 / static_cast<double>(n);
    const double mean_y = numpy_sum::pairwise([y](std::size_t i) { return y[i]; }, 0, n) * inv_n;
    const double cov = numpy_sum::pairwise(
        [&](std::size_t i) { return dx[i] * (y[i] - mean_y); }, 0, n);
    const double var_y = numpy_sum::pairwise(
        [&](std::size_t i) { const double d = y[i] - mean_y; return d * d; }, 0, n);
    return finish_correlation(cov, var_x, var_y);
}

}  // namespace

bool cross_sectional_correlation(const double* y_true,
                                 const double* y_pred,
                                 const long long* date_codes,
                                 std::size_t n_rows,
                                 std::size_t n_dates,
                                 bool spearman,
                                 double* out_ic) {
    if (out_ic == nullptr || n_dates == 0) return true;
    for (std::size_t d = 0; d < n_dates; ++d) out_ic[d] = 0.0;
    if (n_rows == 0 || y_true == nullptr || y_pred == nullptr ||
        date_codes == nullptr)
        return true;

    // Drop NaN PAIRS, which is what Series.corr does before it correlates
    // and, for spearman, before it ranks. An infinity is kept: pandas treats
    // only NaN as missing.
    const auto keep = [y_true, y_pred](std::size_t i) {
        return !numerics::is_nan(y_true[i]) && !numerics::is_nan(y_pred[i]);
    };

    std::vector<std::size_t> offsets, counts, order;
    if (!bucket_by_date(date_codes, n_rows, n_dates, keep, offsets, counts, order))
        return false;

    bool alloc_error = false;
    // The pooled case (one segment) gets its parallelism from inside the
    // ranking sort instead of from this loop, and the two must not be
    // nested: OpenMP disables nested regions by default, so entering a
    // one-iteration parallel region here would silently serialize the sort
    // that was supposed to be parallel. Hence the explicit n_dates > 1.
    const bool parallel_over_dates =
        n_dates > 1 &&
        sqt::omp_policy::worth_parallel(
            n_dates, n_rows / n_dates,
            spearman ? sqt::omp_policy::cost::cross_section_spearman
                     : sqt::omp_policy::cost::cross_section_pearson);
    const bool parallel_within_segment = (n_dates == 1);

    const sqt::omp_policy::parallel_call omp_call(parallel_over_dates);
    // One scratch set per worker, reused across dates. The ordered
    // Pearson case reads directly from its inputs without a gather.
    std::vector<double> xs, ys, rx, ry;
    RankScratch rank_scratch;
    #pragma omp parallel for schedule(guided) private(xs, ys, rx, ry, rank_scratch) reduction(|| : alloc_error) \
        if (parallel_over_dates) \
        num_threads(sqt::omp_policy::max_threads() > 0 \
                        ? sqt::omp_policy::max_threads() : omp_get_max_threads())
    for (std::ptrdiff_t date = 0; date < static_cast<std::ptrdiff_t>(n_dates); ++date) {
        const auto d = static_cast<std::size_t>(date);
        const std::size_t n = counts[d];
        if (n < 2) continue;  // undefined; already 0.0

        const std::size_t base = offsets[d];
        const double* x = y_true + base;
        const double* y = y_pred + base;
        try {
            if (!order.empty()) {
                xs.resize(n);
                ys.resize(n);
                for (std::size_t i = 0; i < n; ++i) {
                    const std::size_t row = order[base + i];
                    xs[i] = y_true[row];
                    ys[i] = y_pred[row];
                }
                x = xs.data();
                y = ys.data();
            }
            if (spearman) {
                rx.resize(n);
                ry.resize(n);
                average_ranks(x, n, rank_scratch, rx.data(), parallel_within_segment);
                average_ranks(y, n, rank_scratch, ry.data(), parallel_within_segment);
                x = rx.data();
                y = ry.data();
            }
            out_ic[d] = centered_correlation(x, y, n);
        } catch (const std::bad_alloc&) {
            alloc_error = true;
        }
    }

    return !alloc_error;
}

namespace {

struct DateMoments {
    double mean;
    double stdev;  // Zero denotes no usable dispersion.

    double score(double raw, double clip_sigma) const noexcept {
        double z = stdev ? (raw - mean) / stdev : 0.0;
        if (!numerics::is_finite(z)) return 0.0;
        if (clip_sigma > 0.0) z = std::min(std::max(z, -clip_sigma), clip_sigma);
        return z;
    }
};

}  // namespace

bool standardize_by_date(const double* values,
                         std::size_t n_rows,
                         std::size_t n_cols,
                         PanelLayout layout,
                         const long long* date_codes,
                         std::size_t n_dates,
                         double clip_sigma,
                         double* out,
                         PanelLayout out_layout) {
    if (out == nullptr || n_cols == 0) return true;
    if (n_rows == 0 || values == nullptr || date_codes == nullptr) return true;

    // Every row participates in the bucketing here -- unlike the correlation,
    // where a NaN pair is dropped outright. A row with a NaN in one column
    // still has usable values in the others, so missingness is handled per
    // column inside the date rather than per row.
    const auto keep_all = [](std::size_t) { return true; };
    std::vector<std::size_t> offsets, counts, order;
    if (!bucket_by_date(date_codes, n_rows, n_dates, keep_all, offsets, counts,
                        order))
        return false;
    fill_rows_outside_dates(date_codes, n_rows, n_cols, n_dates,
                            offsets[n_dates], out, out_layout);

    // On large interleaved panels a scatter at the end of each date
    // repeatedly evicts the same output cache lines. Keep up to 1 MiB
    // of moments and write in physical order instead. Small, grouped
    // and very wide panels finish each group directly in its scratch.
    const bool stream = !order.empty() && n_rows >= 32768 &&
                        offsets[n_dates] == n_rows && n_dates <= 65536 / n_cols;
    std::vector<DateMoments> moments;
    if (stream) {
        try {
            moments.resize(n_dates * n_cols);
        } catch (const std::bad_alloc&) {
            return false;
        }
    }
    bool alloc_error = false;

    const sqt::omp_policy::parallel_call omp_call(
        n_dates, (n_rows / (n_dates ? n_dates : 1)) * n_cols,
        sqt::omp_policy::cost::standardize_by_date);
    std::vector<double> column;
    std::vector<std::ptrdiff_t> targets;
    #pragma omp parallel for schedule(guided) private(column, targets) reduction(|| : alloc_error) \
        if (omp_call.parallel()) \
        num_threads(sqt::omp_policy::max_threads() > 0 \
                        ? sqt::omp_policy::max_threads() : omp_get_max_threads())
    for (std::ptrdiff_t date = 0; date < static_cast<std::ptrdiff_t>(n_dates); ++date) {
        const auto d = static_cast<std::size_t>(date);
        const std::size_t n = counts[d];
        if (n == 0) continue;
        const std::size_t base = offsets[d];

        try {
            column.resize(n);
            if (!stream) targets.resize(n);
        } catch (const std::bad_alloc&) {
            alloc_error = true;
            continue;
        }

        for (std::size_t c = 0; c < n_cols; ++c) {
            // NaN IS SKIPPED BY THE MOMENTS, which is what panel_stats.hpp
            // has always promised. It used to be propagated instead, to
            // match a wart on the Python side: one NaN poisoned the date's
            // mean and the non-finite sweep then wrote 0.0 for EVERY entity
            // in that date -- reporting each present name as sitting exactly
            // at the cross-sectional mean, the one fabricated observation
            // the header says must not happen.
            //
            // That was deliberate, and its stated justification was "in
            // practice it never fires: alignment drops NaN rows before the
            // panel reaches the engine." `load_external_panel` retired that
            // premise -- an externally computed panel keeps its warm-up
            // NaNs -- so the wart became reachable. Changed on the Python
            // side first, then here, with the tests, as that note asked.
            //
            // Only the finite values are compacted into `column`, so the
            // pairwise summation still sees a dense run and keeps agreeing
            // with pandas in the last bits.
            std::size_t n_valid = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t row = row_at(order, base + i);
                const double v = values[layout.at(row, c)];
                if (numerics::is_nan(v)) {
                    if (!stream) out[out_layout.at(row, c)] = v;
                } else {
                    if (!stream) targets[n_valid] = out_layout.at(row, c);
                    column[n_valid++] = v;
                }
            }
            const double* buffer = column.data();

            const double mean =
                n_valid ? numpy_sum::pairwise([buffer](std::size_t i) { return buffer[i]; },
                                       0, n_valid) /
                              static_cast<double>(n_valid)
                        : std::numeric_limits<double>::quiet_NaN();
            // max(n-1, 1) rather than n-1, matching the Python's
            // np.maximum(n_valid - 1.0, 1.0): a single usable entity divides
            // by one instead of zero, and is then caught by the std > 0 test.
            const double denom = static_cast<double>(n_valid > 1 ? n_valid - 1 : 1);
            const double sum_sq = numpy_sum::pairwise(
                [buffer, mean](std::size_t i) {
                    const double delta = buffer[i] - mean;
                    return delta * delta;
                },
                0, n_valid);
            const double stdev = std::sqrt(sum_sq / denom);
            // No dispersion means every PRESENT entity sits exactly at the
            // mean, so its standardized value is 0.0 by definition -- not
            // NaN, which would drop the whole date downstream.
            const DateMoments fit{
                mean, (stdev > 0.0 && numerics::is_finite(stdev)) ? stdev : 0.0};
            if (stream) {
                moments[d * n_cols + c] = fit;
            } else {
                for (std::size_t i = 0; i < n_valid; ++i)
                    out[targets[i]] = fit.score(buffer[i], clip_sigma);
            }
        }
    }

    if (stream && !alloc_error) {
        constexpr std::size_t block = 4096;
        const auto blocks = static_cast<std::ptrdiff_t>((n_rows - 1) / block + 1);
        #pragma omp parallel for schedule(static) if (omp_call.parallel()) \
            num_threads(sqt::omp_policy::max_threads() > 0 \
                            ? sqt::omp_policy::max_threads() : omp_get_max_threads())
        for (std::ptrdiff_t b = 0; b < blocks; ++b) {
            const std::size_t start = static_cast<std::size_t>(b) * block;
            const std::size_t stop = std::min(start + block, n_rows);
            const auto apply = [&](std::size_t row, std::size_t c) {
                const auto d = static_cast<std::size_t>(date_codes[row]);
                const double x = values[layout.at(row, c)];
                out[out_layout.at(row, c)] = numerics::is_nan(x)
                    ? x : moments[d * n_cols + c].score(x, clip_sigma);
            };
            if (out_layout.row == 1) {
                for (std::size_t c = 0; c < n_cols; ++c)
                    for (std::size_t row = start; row < stop; ++row) apply(row, c);
            } else {
                for (std::size_t row = start; row < stop; ++row)
                    for (std::size_t c = 0; c < n_cols; ++c) apply(row, c);
            }
        }
    }
    return !alloc_error;
}


bool rank_by_date(const double* values,
                  std::size_t n_rows,
                  std::size_t n_cols,
                  PanelLayout layout,
                  const long long* date_codes,
                  std::size_t n_dates,
                  double* out,
                  PanelLayout out_layout,
                  double* valid_counts) {
    if (out == nullptr || n_cols == 0) return true;
    if (n_rows == 0 || values == nullptr || date_codes == nullptr) return true;

    // Every row is bucketed; missingness is handled per column inside the
    // date, because a row with a NaN in one model's column still carries a
    // usable prediction in another's.
    const auto keep_all = [](std::size_t) { return true; };
    std::vector<std::size_t> offsets, counts, order;
    if (!bucket_by_date(date_codes, n_rows, n_dates, keep_all, offsets, counts,
                        order))
        return false;
    fill_rows_outside_dates(date_codes, n_rows, n_cols, n_dates,
                            offsets[n_dates], out, out_layout);
    if (valid_counts)
        fill_rows_outside_dates(date_codes, n_rows, n_cols, n_dates,
                                offsets[n_dates], valid_counts, out_layout);

    bool alloc_error = false;

    const sqt::omp_policy::parallel_call omp_call(
        n_dates, (n_rows / (n_dates ? n_dates : 1)) * n_cols,
        sqt::omp_policy::cost::rank_by_date);
    std::vector<double> column, ranks;
    std::vector<std::size_t> rows;
    RankScratch scratch;
    #pragma omp parallel for schedule(guided) private(column, ranks, rows, scratch) reduction(|| : alloc_error) \
        if (omp_call.parallel()) \
        num_threads(sqt::omp_policy::max_threads() > 0 \
                        ? sqt::omp_policy::max_threads() : omp_get_max_threads())
    for (std::ptrdiff_t date = 0; date < static_cast<std::ptrdiff_t>(n_dates); ++date) {
        const auto d = static_cast<std::size_t>(date);
        const std::size_t n = counts[d];
        if (n == 0) continue;
        const std::size_t base = offsets[d];

        try {
            column.resize(n);
            ranks.resize(n);
            rows.resize(n);
        } catch (const std::bad_alloc&) {
            alloc_error = true;
            continue;
        }

        for (std::size_t c = 0; c < n_cols; ++c) {
            // Compact the values that exist, remembering where each came
            // from, so the ranking sees a dense run and the absent rows can
            // be written back as NaN.
            std::size_t n_valid = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t row = row_at(order, base + i);
                const double v = values[layout.at(row, c)];
                if (!numerics::is_nan(v)) {
                    column[n_valid] = v;
                    rows[n_valid] = row;
                    ++n_valid;
                } else {
                    out[out_layout.at(row, c)] = std::numeric_limits<double>::quiet_NaN();
                }
            }
            if (valid_counts) {
                for (std::size_t i = 0; i < n; ++i)
                    valid_counts[out_layout.at(row_at(order, base + i), c)] =
                        static_cast<double>(n_valid);
            }
            if (n_valid == 0) continue;
            // The per-date segments are small, so the parallel sort inside
            // average_ranks is not wanted here -- this loop is already the
            // parallel region.
            try {
                average_ranks(column.data(), n_valid, scratch, ranks.data(), false);
            } catch (const std::bad_alloc&) {
                alloc_error = true;
                break;
            }
            for (std::size_t i = 0; i < n_valid; ++i) {
                out[out_layout.at(rows[i], c)] = ranks[i];
            }
        }
    }

    return !alloc_error;
}


namespace {

/**
 * splitmix64. Small, fast, and -- the point here -- identical on every
 * platform, so a seed reproduces a run anywhere this builds. `std::shuffle`
 * with a library distribution would not: the distribution's consumption of
 * the engine is implementation-defined.
 */
inline std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/**
 * Unbiased index in [0, bound), by rejection.
 *
 * `r % bound` alone is biased whenever bound does not divide 2^64: the low
 * residues get one extra representative each. Discarding the first
 * `2^64 mod bound` outputs removes exactly that surplus. A Fisher-Yates
 * built on a biased index does not produce a uniform permutation, and the
 * whole point of this kernel is the shape of a null distribution.
 */
inline std::uint64_t bounded(std::uint64_t& state, std::uint64_t bound) {
    if (bound <= 1) return 0;
    std::uint64_t r = splitmix64(state);
    // The threshold, 2^64 mod bound, is below bound, so an r of at least
    // bound is accepted without it: the same outputs accepted from the same
    // states, and the threshold's 64-bit division is made only on the rare
    // draw below bound (about bound in 2^64).
    if (r < bound) {
        const std::uint64_t threshold = (~bound + 1ULL) % bound;
        while (r < threshold) r = splitmix64(state);
    }
    return r % bound;
}

}  // namespace

bool permutation_null_ic(const double* target,
                         const double* values,
                         const long long* date_codes,
                         std::size_t n_rows,
                         std::size_t n_dates,
                         std::size_t n_permutations,
                         unsigned long long seed,
                         bool spearman,
                         double* out_null) {
    if (out_null == nullptr || n_permutations == 0) return true;
    for (std::size_t p = 0; p < n_permutations; ++p) {
        out_null[p] = std::numeric_limits<double>::quiet_NaN();
    }
    if (n_rows == 0 || target == nullptr || values == nullptr ||
        date_codes == nullptr)
        return true;

    const auto keep_all = [](std::size_t) { return true; };
    std::vector<std::size_t> offsets, counts, order;
    if (!bucket_by_date(date_codes, n_rows, n_dates, keep_all, offsets, counts,
                        order))
        return false;

    // Per-date blocks, built ONCE: the target side never changes, and the
    // value side is only ever permuted, so for spearman both are ranked
    // here and never again. The target's half of each correlation is done
    // here too -- its deviations from its mean and their sum of squares --
    // as is the check that both sides vary, which a permutation cannot
    // change; a draw then sums three passes over its shuffled block instead
    // of five and a scan.
    std::vector<std::vector<double>> date_centered, date_value;
    std::vector<double> date_var;
    std::vector<char> date_varies;
    try {
        date_centered.reserve(n_dates);
        date_value.reserve(n_dates);
        date_var.assign(n_dates, 0.0);
        date_varies.assign(n_dates, 0);
    } catch (const std::bad_alloc&) {
        return false;
    }

    std::vector<double> rx, ry;
    RankScratch scratch;
    for (std::size_t d = 0; d < n_dates; ++d) {
        const std::size_t n = counts[d];
        const std::size_t base = offsets[d];
        std::vector<double> tgt, val;
        // A date carrying fewer than two ROWS is not emitted at all, which
        // is the rule cross_sectional_ic applies before it looks at any
        // value. Kept identical so this reports the same dates.
        if (n >= 2) {
            try {
                tgt.reserve(n);
                val.reserve(n);
            } catch (const std::bad_alloc&) {
                return false;
            }
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t row = row_at(order, base + i);
                const double a = target[row];
                const double b = values[row];
                if (numerics::is_finite(a) && numerics::is_finite(b)) {
                    tgt.push_back(a);
                    val.push_back(b);
                }
            }
            const std::size_t m = tgt.size();
            if (spearman && m >= 2) {
                try {
                    rx.resize(m);
                    ry.resize(m);
                    average_ranks(tgt.data(), m, scratch, rx.data(), false);
                    average_ranks(val.data(), m, scratch, ry.data(), false);
                    tgt.swap(rx);
                    val.swap(ry);
                } catch (const std::bad_alloc&) {
                    return false;
                }
            }
            if (m >= 2 && block_varies(tgt.data(), m) && block_varies(val.data(), m)) {
                date_varies[d] = 1;
                const double* x = tgt.data();
                const double mean_x =
                    numpy_sum::pairwise([x](std::size_t i) { return x[i]; }, 0, m) *
                    (1.0 / static_cast<double>(m));
                for (std::size_t i = 0; i < m; ++i) tgt[i] = tgt[i] - mean_x;
                date_var[d] = numpy_sum::pairwise(
                    [x](std::size_t i) { return x[i] * x[i]; }, 0, m);
            }
        }
        try {
            date_centered.push_back(std::move(tgt));
            date_value.push_back(std::move(val));
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    bool alloc_error = false;
    // guided, the codebase default: every draw is the same work, but the
    // threads running them are not the same speed, and static's equal split
    // finished with its slowest thread (guided is 1.1-1.8x faster at 12-16
    // threads, measured, and even at 6).
    const sqt::omp_policy::parallel_call omp_call(n_permutations, n_rows,
                                                  sqt::omp_policy::cost::permutation_null);
    std::vector<double> shuffled;
    #pragma omp parallel for schedule(guided) private(shuffled) reduction(|| : alloc_error) \
        if (omp_call.parallel()) \
        num_threads(sqt::omp_policy::max_threads() > 0 \
                        ? sqt::omp_policy::max_threads() : omp_get_max_threads())
    for (std::ptrdiff_t perm = 0; perm < static_cast<std::ptrdiff_t>(n_permutations);
         ++perm) {
        // Each draw seeds from the run seed and its own index, so the result
        // does not depend on how the draws were scheduled across threads.
        std::uint64_t state = seed ^ (0x9E3779B97F4A7C15ULL *
                                      (static_cast<std::uint64_t>(perm) + 1));
        double total = 0.0;
        std::size_t emitted = 0;
        for (std::size_t d = 0; d < n_dates; ++d) {
            if (counts[d] < 2) continue;
            const std::vector<double>& val = date_value[d];
            const std::size_t m = val.size();
            double ic = 0.0;
            if (m >= 2) {
                try {
                    shuffled.assign(val.begin(), val.end());
                } catch (const std::bad_alloc&) {
                    alloc_error = true;
                    continue;
                }
                for (std::size_t i = m - 1; i > 0; --i) {
                    const std::uint64_t j = bounded(state, static_cast<std::uint64_t>(i) + 1);
                    std::swap(shuffled[i], shuffled[static_cast<std::size_t>(j)]);
                }
                // A side that does not vary gives 0.0, as centered_correlation
                // does -- after the shuffle, which the later dates' draws
                // depend on.
                if (date_varies[d]) {
                    ic = correlation_with_centered(date_centered[d].data(), date_var[d],
                                                   shuffled.data(), m);
                }
            }
            if (std::isfinite(ic)) {
                total += ic;
                ++emitted;
            }
        }
        out_null[static_cast<std::size_t>(perm)] =
            emitted ? total / static_cast<double>(emitted)
                    : std::numeric_limits<double>::quiet_NaN();
    }

    return !alloc_error;
}


bool label_uniqueness(const long long* dates,
                      const long long* label_end,
                      const long long* entity_codes,
                      std::size_t n_rows,
                      std::size_t n_entities,
                      double* out_weights) {
    if (out_weights == nullptr) return true;
    for (std::size_t i = 0; i < n_rows; ++i) out_weights[i] = 1.0;
    if (n_rows == 0 || n_entities == 0 || dates == nullptr ||
        label_end == nullptr || entity_codes == nullptr)
        return true;

    const auto keep_all = [](std::size_t) { return true; };
    std::vector<std::size_t> offsets, counts, order;
    if (!bucket_by_date(entity_codes, n_rows, n_entities, keep_all, offsets,
                        counts, order))
        return false;

    bool alloc_error = false;

    const sqt::omp_policy::parallel_call omp_call(n_entities, n_rows / n_entities,
                                                  sqt::omp_policy::cost::label_uniqueness);
    #pragma omp parallel for schedule(guided) reduction(|| : alloc_error) \
        if (omp_call.parallel()) \
        num_threads(sqt::omp_policy::max_threads() > 0 \
                        ? sqt::omp_policy::max_threads() : omp_get_max_threads())
    for (std::ptrdiff_t entity = 0;
         entity < static_cast<std::ptrdiff_t>(n_entities); ++entity) {
        const auto e = static_cast<std::size_t>(entity);
        const std::size_t n = counts[e];
        if (n == 0) continue;
        const std::size_t base = offsets[e];

        std::vector<std::size_t> rows;
        std::vector<long long> axis;
        std::vector<std::pair<long long, std::size_t>> keyed;
        std::vector<std::size_t> end_positions;
        std::vector<double> delta, cumulative;
        try {
            rows.resize(n);
            for (std::size_t i = 0; i < n; ++i)
                rows[i] = row_at(order, base + i);
            axis.resize(n);
            end_positions.resize(n);
            keyed.resize(n);
            delta.assign(n + 1, 0.0);
            cumulative.resize(n + 1);
        } catch (const std::bad_alloc&) {
            alloc_error = true;
            continue;
        }

        // Sort this entity's rows by its OWN date axis. Positions are then
        // bar indices for this entity specifically, which is the whole
        // reason label ends are carried as timestamps rather than integer
        // offsets: with entities on different calendars, t+horizon of one
        // entity's bars is not t+horizon of the global panel's dates.
        //
        // Rows on the same date keep their row order, as the fallback's
        // stable argsort keeps them: a tied row's position decides which
        // bars its label spans, so an order left to the sort gave a
        // 3,900-row panel with repeated (entity, date) rows weights up to
        // 1.5 (mean 1) off the fallback's. Sorting (date, row) pairs breaks
        // a tie on the row index, which is the stable order, and sorts them
        // as values, so a comparison reads two adjacent pairs rather than
        // two dates scattered over the panel (one thread: 0.89-0.94x the
        // previous kernel's time on 31,680 and 500,000 rows).
        //
        // An entity whose rows already run in date order -- every panel in
        // (date, entity) order, which is how the engine hands them over --
        // is in that order already, so it is checked in one pass and not
        // sorted: the same permutation, without the n log n.
        for (std::size_t i = 0; i < n; ++i) keyed[i] = {dates[rows[i]], rows[i]};
        if (!std::is_sorted(keyed.begin(), keyed.end()))
            std::sort(keyed.begin(), keyed.end());
        for (std::size_t i = 0; i < n; ++i) {
            axis[i] = keyed[i].first;
            rows[i] = keyed[i].second;
        }

        // Concurrency by difference array: +1 where a label starts, -1 just
        // past where it ends, then a running sum. O(n) for what would
        // otherwise be an O(n * horizon) sweep over every label's span.
        //
        // A label's last bar is the last axis position at or before its end:
        // upper_bound on the axis, less one. upper_bound is monotone in its
        // key, and label ends rise with the dates in nearly every panel, so
        // the answer is searched for forward from the previous label's: a
        // few steps along the axis, then a binary search of the rest only if
        // the steps did not reach it. An end below the previous one searches
        // the part of the axis before the previous answer. Either way it is
        // the same position the search of the whole axis finds, so the same
        // weights; two binary searches a row over the whole axis, which
        // mispredict about half their branches, were nearly all of this
        // kernel's time (4.4x faster on one thread at 2,520 dates x 500
        // entities, measured). Each position is kept for the weights below,
        // which need it again.
        constexpr std::size_t kForwardSteps = 16;
        std::size_t previous_upper = 0;
        long long previous_end = std::numeric_limits<long long>::min();
        for (std::size_t i = 0; i < n; ++i) {
            const long long end = label_end[rows[i]];
            std::size_t end_pos = i;
            // NaT marks a label that never resolves (the final `horizon`
            // rows). numpy stores it as INT64_MIN; such a row spans only
            // itself rather than being dropped, matching the Python.
            if (end != std::numeric_limits<long long>::min()) {
                std::size_t upper;
                if (end >= previous_end) {
                    upper = previous_upper;
                    const std::size_t stop = std::min(n, upper + kForwardSteps);
                    while (upper < stop && axis[upper] <= end) ++upper;
                    if (upper == stop && upper < n && axis[upper] <= end) {
                        upper = static_cast<std::size_t>(
                            std::upper_bound(axis.begin() + static_cast<std::ptrdiff_t>(upper),
                                             axis.end(), end) -
                            axis.begin());
                    }
                } else {
                    upper = static_cast<std::size_t>(
                        std::upper_bound(axis.begin(),
                                         axis.begin() +
                                             static_cast<std::ptrdiff_t>(previous_upper),
                                         end) -
                        axis.begin());
                }
                previous_upper = upper;
                previous_end = end;
                if (upper > 0 && upper - 1 > end_pos) end_pos = upper - 1;
            }
            end_positions[i] = end_pos;
            delta[i] += 1.0;
            delta[end_pos + 1] -= 1.0;
        }

        double running = 0.0;
        cumulative[0] = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            running += delta[i];
            // A bar covered by no label cannot lie inside any label's span,
            // so the guard only protects the division, never a real value.
            cumulative[i + 1] = cumulative[i] + 1.0 / std::max(running, 1.0);
        }

        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t end_pos = end_positions[i];
            const double span = static_cast<double>(end_pos - i + 1);
            out_weights[rows[i]] =
                (cumulative[end_pos + 1] - cumulative[i]) / span;
        }
    }

    if (alloc_error) return false;

    // Normalized to mean 1 over EVERY row, so switching weighting on does
    // not also rescale the effective regularization strength. Summed
    // pairwise for the same reason the other kernels are: this has to agree
    // with numpy's mean.
    const double* weights = out_weights;
    const double total =
        numpy_sum::pairwise([weights](std::size_t i) { return weights[i]; }, 0, n_rows);
    const double mean = total / static_cast<double>(n_rows);
    if (mean > 0.0) {
        for (std::size_t i = 0; i < n_rows; ++i) out_weights[i] /= mean;
    }
    return true;
}

}  // namespace sqt
