#pragma once

#include <cstddef>
#include <cstdint>

namespace sqt {

/// Interpolate a ragged chain in forward log-moneyness and total variance.
/// Slice i occupies [offsets[i], offsets[i+1]). Each slice and both time
/// axes are strictly increasing. Unsupported cells are quiet NaNs.
///
/// observed and requested are row-major matrices of width n_x with one
/// row per expiry and target respectively. calendar holds four values per
/// adjacent expiry pair: checked knots, decreasing knots, minimum change
/// in total variance and the log-moneyness at that minimum. The union of
/// the two knot sets includes every extremum of their linear difference
/// inside the common support.
void option_surface_grid(
    const double* log_strikes, const double* variance, std::size_t n_quotes,
    const std::int64_t* offsets, const double* days, std::size_t n_expiries,
    const double* targets, std::size_t n_targets, const double* x, std::size_t n_x,
    double* observed, double* requested, double* calendar);

}  // namespace sqt
