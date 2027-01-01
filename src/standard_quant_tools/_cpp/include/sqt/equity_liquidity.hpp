#pragma once

#include <array>
#include <cstddef>

namespace sqt {

// Column-major (sessions, securities). Missing observations are NaN. Every
// output has the same shape as the input. The seven totals are in order:
// traded notional, scaled Amihud, observations, adjacent returns, positive
// notional returns, zero-volume observations and zero returns.
using LiquidityOutputs = std::array<double*, 7>;

void rolling_equity_liquidity(const double* close, const double* volume,
                              std::size_t rows, std::size_t columns,
                              std::size_t window, const LiquidityOutputs& output);

}  // namespace sqt
