#include "sqt/fp_contract.hpp"
#include "sqt/option_surface.hpp"
#include "sqt/numerics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sqt {
namespace {

constexpr double kMissing = std::numeric_limits<double>::quiet_NaN();
constexpr double kTolerance = 1e-12;

void increasing(const double* axis, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if (!numerics::is_finite(axis[i]) || (i && !(axis[i] > axis[i - 1])))
            throw std::invalid_argument("option_surface_grid: axes must be finite and strictly increasing");
    }
}

// Log(K/F) computed from the strike can miss the original target by a few
// ulps. Snap only at this numerical tolerance. Never extend a wing.
double at_lower_bound(const double* x, const double* y, std::size_t n,
                      double point, std::size_t i) {
    if (i < n && std::abs(x[i] - point) <= kTolerance) return y[i];
    if (i && std::abs(x[i - 1] - point) <= kTolerance) return y[i - 1];
    if (!i || i == n) return kMissing;
    const double weight = (point - x[i - 1]) / (x[i] - x[i - 1]);
    return y[i - 1] + weight * (y[i] - y[i - 1]);
}

void check_calendar(const double* x, const double* y, std::size_t a,
                    std::size_t b, std::size_t c, double* result) {
    std::size_t i = a;
    std::size_t j = b;
    double checked = 0.0, decreasing = 0.0, minimum = kMissing, at = kMissing;
    while (i < b || j < c) {
        const double point = (j == c || (i < b && x[i] <= x[j])) ? x[i] : x[j];
        // Each cursor already points at the first strike >= point. Evaluate
        // before advancing so exact ties and near-coincident knots use the
        // same snapping policy as a standalone search.
        // At least one knot is exact. It wins the snap test even if
        // the preceding knot also lies within the tolerance.
        const double near = i < b && point == x[i]
            ? y[i++] : at_lower_bound(x + a, y + a, b - a, point, i - a);
        const double far = j < c && point == x[j]
            ? y[j++] : at_lower_bound(x + b, y + b, c - b, point, j - b);
        if (!numerics::is_finite(near) || !numerics::is_finite(far)) continue;
        const double change = far - near;
        if (checked == 0.0 || change < minimum) {
            minimum = change;
            at = point;
        }
        checked += 1.0;
        if (change < -kTolerance) decreasing += 1.0;
    }
    result[0] = checked;
    result[1] = decreasing;
    result[2] = minimum;
    result[3] = at;
}
}  // namespace

void option_surface_grid(
    const double* log_strikes, const double* variance, std::size_t n_quotes,
    const std::int64_t* offsets, const double* days, std::size_t n_expiries,
    const double* targets, std::size_t n_targets, const double* x, std::size_t n_x,
    double* observed, double* requested, double* calendar) {
    if (!n_quotes || !n_expiries || !n_x || !n_targets || offsets[0] != 0 ||
        offsets[n_expiries] != static_cast<std::int64_t>(n_quotes))
        throw std::invalid_argument("option_surface_grid: expected nonempty slices covering all quotes");
    increasing(days, n_expiries);
    increasing(targets, n_targets);
    increasing(x, n_x);
    if (days[0] <= 0 || targets[0] <= 0)
        throw std::invalid_argument("option_surface_grid: maturity must be positive");
    for (std::size_t i = 0; i < n_quotes; ++i) {
        if (!numerics::is_finite(variance[i]) || variance[i] <= 0.0)
            throw std::invalid_argument("option_surface_grid: variance must be positive and finite");
    }
    for (std::size_t i = 0; i < n_expiries; ++i) {
        if (offsets[i + 1] <= offsets[i] ||
            offsets[i + 1] > static_cast<std::int64_t>(n_quotes))
            throw std::invalid_argument("option_surface_grid: offsets must delimit nonempty slices");
        const auto a = static_cast<std::size_t>(offsets[i]);
        const auto b = static_cast<std::size_t>(offsets[i + 1]);
        increasing(log_strikes + a, b - a);
        // Both axes increase. The first knot at or above the previous
        // target is a lower bound on the next search position. Each knot
        // is passed at most once, including on a densely sampled grid.
        auto cursor = a;
        for (std::size_t j = 0; j < n_x; ++j) {
            while (cursor < b && log_strikes[cursor] < x[j]) ++cursor;
            observed[i * n_x + j] = at_lower_bound(
                log_strikes + a, variance + a, b - a, x[j], cursor - a);
        }
        if (i) check_calendar(log_strikes, variance, static_cast<std::size_t>(offsets[i - 1]),
                              a, b, calendar + (i - 1) * 4);
    }
    std::size_t upper = 0;
    for (std::size_t i = 0; i < n_targets; ++i) {
        while (upper < n_expiries && days[upper] < targets[i]) ++upper;
        auto* row = requested + i * n_x;
        if (upper < n_expiries && days[upper] == targets[i]) {
            std::copy_n(observed + upper * n_x, n_x, row);
        } else if (!upper || upper == n_expiries) {
            std::fill_n(row, n_x, kMissing);
        } else {
            const double weight = (targets[i] - days[upper - 1]) / (days[upper] - days[upper - 1]);
            for (std::size_t j = 0; j < n_x; ++j) {
                const double lower = observed[(upper - 1) * n_x + j];
                const double higher = observed[upper * n_x + j];
                row[j] = lower + weight * (higher - lower);
            }
        }
    }
}
}  // namespace sqt
