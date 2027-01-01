#include "sqt/equity_liquidity.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    constexpr std::size_t rows = 19, cols = 7, window = 5, size = rows * cols;
    const double missing = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> close(size), volume(size);
    std::array<std::vector<double>, 7> storage;
    sqt::LiquidityOutputs out{};
    for (std::size_t k = 0; k < out.size(); ++k) {
        storage[k].assign(size, missing);
        out[k] = storage[k].data();
    }
    for (std::size_t i = 0; i < size; ++i) {
        close[i] = i % 23 == 0 ? missing : 100.0 + (i / 2) % 17;
        volume[i] = i % 13 == 0 ? missing : static_cast<double>(i % 8);
    }
    auto run = [&] {
        sqt::rolling_equity_liquidity(close.data(), volume.data(), rows, cols, window, out);
    };
    run();
    std::size_t checks = 0;
    // Reference each window independently, including returns on its first
    // session. An adjacent close never crosses a security boundary.
    for (std::size_t i = 0; i < size; ++i) {
        std::array<double, 7> expected{};
        const std::size_t row = i % rows;
        const auto start = row < window ? i - row : i + 1 - window;
        for (std::size_t j = start; j <= i; ++j) {
            if (std::isnan(close[j]) || std::isnan(volume[j])) continue;
            const double dollars = volume[j] * close[j];
            expected[0] += dollars;
            expected[2]++;
            if (volume[j] == 0.0) expected[5]++;
            if (j % rows == 0 || std::isnan(close[j - 1]) || std::isnan(volume[j - 1]))
                continue;
            expected[3]++;
            if (close[j] == close[j - 1]) expected[6]++;
            if (dollars > 0.0) {
                expected[1] += std::abs(close[j] / close[j - 1] - 1.0) * 1e6 / dollars;
                expected[4]++;
            }
        }
        for (std::size_t k = 0; k < out.size(); ++k) {
            const double tol = k == 1 ? 1e-12 * (1.0 + expected[k]) : 0.0;
            if (!(std::abs(out[k][i] - expected[k]) <= tol)) {
                std::fprintf(stderr, "mismatch at cell %zu, field %zu\n", i, k);
                return 1;
            }
            ++checks;
        }
    }
    // Even if another worker finishes first, report the earliest bad column.
    volume[2 * rows - 1] = -1.0;
    close[4 * rows] = volume[4 * rows] = std::numeric_limits<double>::min();
    try {
        run();
        return 1;
    } catch (const std::invalid_argument& e) {
        if (std::string(e.what()).find("nonnegative volume") == std::string::npos)
            return 1;
        ++checks;
    }
    std::printf("%zu checks, 0 failed\n", checks);
    return 0;
}
