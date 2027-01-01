#include "sqt/fp_contract.hpp"
#include "sqt/equity_liquidity.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace sqt {
namespace {

using Totals = std::array<double, 7>;

// Read a return only from adjacent observed sessions. A zero-volume day
// contributes zero to ADV and still reveals a potentially stale close.
inline void include_bar(Totals& totals, const double* prices, const double* volumes,
                        std::size_t row) {
    const double price = prices[row];
    const double shares = volumes[row];
    if (std::isnan(price) || std::isnan(shares)) return;
    const double dollars = price * shares;
    totals[0] += dollars;
    totals[2] += 1.0;
    if (shares == 0.0) totals[5] += 1.0;
    if (row == 0 || std::isnan(prices[row - 1]) || std::isnan(volumes[row - 1]))
        return;

    const double change = std::abs(price / prices[row - 1] - 1.0);
    if (!std::isfinite(change))
        throw std::invalid_argument("equity liquidity return overflow");
    totals[3] += 1.0;
    if (change == 0.0) totals[6] += 1.0;
    if (dollars > 0.0) {
        totals[1] += (change / dollars) * 1e6;
        totals[4] += 1.0;
    }
}

}  // namespace

void rolling_equity_liquidity(const double* close, const double* volume,
                              std::size_t rows, std::size_t columns,
                              std::size_t window, const LiquidityOutputs& output) {
    if (window < 2)
        throw std::invalid_argument("equity liquidity window must be at least 2");
    if (rows == 0 || columns == 0) return;
    const std::size_t width = std::min(rows, window);
    for (std::size_t column = 0; column < columns; ++column) {
        const std::size_t offset = column * rows;
        const double* prices = close + offset;
        const double* volumes = volume + offset;

        // A trailing window is a prefix of its own block plus the suffix
        // of the preceding block. No subtraction of an expired large print
        // from small recent volumes. The NumPy path uses the same order.
        for (std::size_t start = 0; start < rows;) {
            const std::size_t length = std::min(width, rows - start);
            Totals prefix{};
            for (std::size_t j = 0; j < length; ++j) {
                const std::size_t row = start + j;
                const double price = prices[row];
                const double shares = volumes[row];
                if ((!std::isnan(price) && (!std::isfinite(price) || price <= 0.0)) ||
                    (!std::isnan(shares) && (!std::isfinite(shares) || shares < 0.0)))
                    throw std::invalid_argument(
                        "equity liquidity requires positive closes and nonnegative volume");
                if (shares > 0.0 && price * shares == 0.0)
                    throw std::invalid_argument("equity liquidity notional underflow");
                include_bar(prefix, prices, volumes, row);
                for (std::size_t k = 0; k < prefix.size(); ++k)
                    output[k][offset + row] = prefix[k];
            }
            if (!std::isfinite(prefix[0]) || !std::isfinite(prefix[1]))
                throw std::invalid_argument("equity liquidity rolling sum overflow");

            if (start > 0) {
                Totals suffix{};
                for (std::size_t j = width - 1; j > 0; --j) {
                    include_bar(suffix, prices, volumes, start - width + j);
                    if (j > length) continue;
                    const std::size_t pos = offset + start + j - 1;
                    for (std::size_t k = 0; k < suffix.size(); ++k)
                        output[k][pos] += suffix[k];
                    if (!std::isfinite(output[0][pos]) || !std::isfinite(output[1][pos]))
                        throw std::invalid_argument("equity liquidity rolling sum overflow");
                }
            }
            start += length;
        }
    }
}

}  // namespace sqt
