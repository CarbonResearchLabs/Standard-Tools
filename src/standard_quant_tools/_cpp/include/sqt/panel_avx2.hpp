#pragma once

#include "sqt/platform.hpp"

#include <cstddef>
#include <cstdint>

namespace sqt {

// AVX2 bodies of the price-factor windows and the Pearson pair sums, in
// their own translation unit (panel_avx2.cpp) compiled with AVX2 codegen
// whatever SQT_NATIVE_ARCH says, as rolling_beta_avx2.cpp is. Unlike that
// kernel, every function here gives the bits of the scalar code it stands
// in for: each lane runs one sum's operations in the scalar order, so the
// lanes change how many sums advance per instruction, never an operation
// inside one. Callers check detect_isa_features().avx2 first (calling these
// on a CPU without AVX2 is an illegal instruction) and otherwise run the
// scalar code. SQT_NOINLINE keeps link-time optimization from inlining an
// AVX2 body into a caller compiled without AVX2; see rolling_beta_avx2.hpp.
//
// The window functions take four adjacent windows of one length at once:
// lane l is the window starting at element l of the pointers passed, so
// window s + l of the caller's column. Every window has the same length, so
// numpy's pairwise tree is the same in each lane and only the data differs.
// n, nf and beta hold each lane's pair count (as a double) or slope.

// rolling_low_volatility's two sums: the mean of the window (sum / n) and
// the masked squared deviations from it, into ss[4].
SQT_NOINLINE void low_volatility_quad_avx2(const double* clean, const std::uint64_t* keep,
                                           std::size_t window, const double* n,
                                           double* ss);

// The beta window's sums: the two means, then sxx and sxy about them, into
// sxx[4] and sxy[4].
SQT_NOINLINE void beta_quad_avx2(const double* xs, const double* ys,
                                 const std::uint64_t* keep, std::size_t window,
                                 const double* n, double* sxx, double* sxy);

// Residual momentum's formation sums for four windows with slopes beta[4]:
// u = y - beta * m on the formation rows (+0.0 where a pair is missing),
// written to u[4 * i + l], then its total and the masked squared deviations
// about total / nf, summed pairwise or, when sequential, left to right.
SQT_NOINLINE void residual_quad_avx2(const double* y, const double* market,
                                     const std::uint64_t* keep, std::size_t formation,
                                     const double* beta, const double* nf, bool sequential,
                                     double* u, double* total, double* ss);

// Sixteen windows of the 52-week high: lane l compounds growth[l + i] over
// i < window from price = peak = growth[l], keeping the running peak as
// std::max(peak, price) does (peak on a tie or a NaN price), into price[16]
// and peak[16].
SQT_NOINLINE void high_lanes_avx2(const double* growth, std::size_t window, double* price,
                                  double* peak);

// One 4 x 8 tile of the Pearson pair sums: c[8 * q + j] += d[8 * i + q] *
// e[8 * i + j] for each of `rows` rows i in order, a product then a sum, as
// correlation.cpp's scalar tile does.
SQT_NOINLINE void correlation_tile_avx2(const double* d, const double* e, std::size_t rows,
                                        double* c);

// Pair x with four adjacent columns y..y+3. Each lane skips just its
// own non-finite rows, using the same strides as pearson_correlation_into.
struct CorrelationQuad {
    double xy[4], xx[4], yy[4], count[4];
};
SQT_NOINLINE void correlation_gapped_avx2(const double* x, const double* y,
                                          std::size_t rows, std::ptrdiff_t row_stride,
                                          std::ptrdiff_t col_stride, CorrelationQuad& out);

// Four of qr::lstsq_nested_rss's factorizations at once, lane l being the
// design of one series: A is k columns of T rows, A[4 * (c * T + i) + l],
// b the responses, b[4 * i + l], and v room for two reflectors, 8 * T. Each
// lane runs the scalar equilibration and Householder reflections in the
// scalar order, so its R and reflected response are the scalar ones, and
// the caller reads the rank and RSS off them with
// qr::nested_rss_from_factor. Returns false, leaving A and b part-way, as
// soon as a lane reaches a reflection the scalar code would skip (a zero
// column below the diagonal, or a zero or NaN norm): the caller then
// rebuilds each lane's design and factors it with the scalar code.
SQT_NOINLINE bool nested_rss_quad_avx2(double* A, double* b, int T, int k, double* v);

}  // namespace sqt
