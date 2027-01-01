#include "sqt/fp_contract.hpp"
#include "sqt/equity_liquidity.hpp"
#include "sqt/numerics.hpp"
#include "sqt/omp_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sqt {
namespace {

using Totals = std::array<double, 7>;

// Read a return only from adjacent observed sessions. A zero-volume day
// contributes zero to ADV and still reveals a potentially stale close.
inline bool include_bar(Totals& totals, const double* prices, const double* volumes,
                        std::size_t row) noexcept {
    const double price = prices[row];
    const double shares = volumes[row];
    if (numerics::is_nan(price) || numerics::is_nan(shares)) return true;
    const double dollars = price * shares;
    totals[0] += dollars;
    totals[2] += 1.0;
    if (shares == 0.0) totals[5] += 1.0;
    if (row == 0 || numerics::is_nan(prices[row - 1]) || numerics::is_nan(volumes[row - 1]))
        return true;

    const double change = std::abs(price / prices[row - 1] - 1.0);
    if (!numerics::is_finite(change)) return false;
    totals[3] += 1.0;
    if (change == 0.0) totals[6] += 1.0;
    if (dollars > 0.0) {
        totals[1] += (change / dollars) * 1e6;
        totals[4] += 1.0;
    }
    return true;
}

// Report errors outside the parallel region in original column order.
const char* liquidity_column(const double* close, const double* volume,
                             std::size_t rows, std::size_t column, std::size_t width,
                             const LiquidityOutputs& output) noexcept {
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
            if ((!numerics::is_nan(price) && (!numerics::is_finite(price) || price <= 0.0)) ||
                (!numerics::is_nan(shares) && (!numerics::is_finite(shares) || shares < 0.0)))
                return "equity liquidity requires positive closes and nonnegative volume";
            if (shares > 0.0 && price * shares == 0.0)
                return "equity liquidity notional underflow";
            if (!include_bar(prefix, prices, volumes, row))
                return "equity liquidity return overflow";
            for (std::size_t k = 0; k < prefix.size(); ++k)
                output[k][offset + row] = prefix[k];
        }
        if (!numerics::is_finite(prefix[0]) || !numerics::is_finite(prefix[1]))
            return "equity liquidity rolling sum overflow";

        if (start > 0) {
            Totals suffix{};
            for (std::size_t j = width - 1; j > 0; --j) {
                // The prefix pass already validated this bar.
                include_bar(suffix, prices, volumes, start - width + j);
                if (j > length) continue;
                const std::size_t pos = offset + start + j - 1;
                for (std::size_t k = 0; k < suffix.size(); ++k)
                    output[k][pos] += suffix[k];
                if (!numerics::is_finite(output[0][pos]) || !numerics::is_finite(output[1][pos]))
                    return "equity liquidity rolling sum overflow";
            }
        }
        start += length;
    }
    return nullptr;
}

}  // namespace

void rolling_equity_liquidity(const double* close, const double* volume,
                              std::size_t rows, std::size_t columns,
                              std::size_t window, const LiquidityOutputs& output) {
    if (window < 2)
        throw std::invalid_argument("equity liquidity window must be at least 2");
    if (rows == 0 || columns == 0) return;
    const std::size_t width = std::min(rows, window);
#ifdef _OPENMP
    const omp_policy::parallel_call call(columns, rows, {14.0, 0.0});
    if (call.parallel()) {
        const int configured = omp_policy::max_threads();
        const int limit = configured > 0 ? configured : omp_get_max_threads();
        const int threads = static_cast<int>(std::min<std::size_t>(columns, limit));
        std::vector<const char*> errors(columns);
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(columns); ++c) {
            const auto column = static_cast<std::size_t>(c);
            errors[column] = liquidity_column(close, volume, rows, column, width, output);
        }
        for (const char* error : errors)
            if (error) throw std::invalid_argument(error);
        return;
    }
#endif
    for (std::size_t c = 0; c < columns; ++c) {
        if (const char* error = liquidity_column(close, volume, rows, c, width, output))
            throw std::invalid_argument(error);
    }
}

}  // namespace sqt
