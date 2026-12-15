#pragma once

#include <cstddef>

namespace sqt {

/**
 * The rolling windows of equity.price_factors that numpy cannot vectorize
 * without changing a bit: low volatility, low beta, residual momentum and
 * the proximity to the 52-week high. Each value at row t reads the window
 * of rows t - window + 1 .. t of one ticker (and of the market), so the
 * tickers are independent and run in parallel; rows before the first full
 * window are NaN.
 *
 * THE SAME ARITHMETIC. The Python computed each window as numpy
 * expressions on a slice of a Fortran-ordered panel (pandas' to_numpy
 * always returns one), so each ticker's window is contiguous and every
 * numpy sum over it is pairwise; the kernels sum in that order
 * (numpy_sum::pairwise), mask with +0.0 exactly where numpy's where() did,
 * and divide, subtract and multiply in the expressions' order. The one sum
 * that is not over a contiguous window is residual momentum's: its
 * residuals were a C-ordered (formation, tickers) array, summed row after
 * row (`sequential_formation`) unless there is a single ticker, when they
 * are contiguous too. So every double is the numpy loop's to the bit.
 *
 * WINDOWS SIDE BY SIDE. Every window has the same length, so every
 * window's pairwise sum has the same tree; with AVX2 (panel_avx2.hpp) four
 * adjacent windows run at once, one per lane, each lane doing its own
 * window's operations in the scalar order, and the 52-week high runs sixteen
 * running products at once. The lanes change how many windows advance per
 * instruction, not any operation inside one, so the bits are the same with
 * or without AVX2.
 *
 * Layout: `returns` is column-major (ticker j's series at returns + j * T),
 * `market` has T values, and `out` is column-major like `returns`. NaN is
 * missing; the caller has refused infinite values.
 *
 * THREADS. One ticker per task, each written to its own column, so the
 * result is the same bits on any number of threads (OpenMP gated by
 * omp_policy).
 *
 * Each throws std::bad_alloc when its per-thread scratch (a few T-long
 * buffers) cannot be allocated.
 */

/**
 * -std(r, ddof=1) x annualize over each window, NaN where fewer than `need`
 * returns are present (the caller passes need >= 2).
 */
void rolling_low_volatility(const double* returns, std::size_t T, std::size_t N,
                            std::size_t window, std::size_t need, double annualize,
                            double* out);

/**
 * -beta, beta = sxy / sxx of the ticker on the market over the rows where
 * both are present; NaN where fewer than `need` pairs are present, fewer
 * than 3, or sxx is not positive.
 */
void rolling_low_beta(const double* returns, const double* market, std::size_t T,
                      std::size_t N, std::size_t window, std::size_t need, double* out);

/**
 * sum(u) / std(u, ddof=1) of u = r - beta m over the first `formation` rows
 * of each window, beta fitted over the whole window; NaN unless at least
 * `need_fit` pairs fit the beta, `need_form` pairs are in the formation,
 * beta is finite and the standard deviation is positive.
 */
void rolling_residual_momentum(const double* returns, const double* market,
                               std::size_t T, std::size_t N, std::size_t window,
                               std::size_t formation, std::size_t need_fit,
                               std::size_t need_form, bool sequential_formation,
                               double* out);

/**
 * P_last / max(P) of P = cumprod(1 + r) within each window (a missing
 * return compounds as 0); NaN where fewer than `need` returns are present
 * or the peak is not positive.
 */
void rolling_high_52w_proximity(const double* returns, std::size_t T, std::size_t N,
                                std::size_t window, std::size_t need, double* out);

}  // namespace sqt
