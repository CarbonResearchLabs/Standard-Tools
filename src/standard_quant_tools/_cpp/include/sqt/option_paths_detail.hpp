#pragma once

#include "sqt/platform.hpp"

#include <cmath>
#include <cstddef>

namespace sqt::detail {

// Local linkage keeps ISA-specific code behind the dispatch boundary.
static inline bool write_extrema(double a, double b, double u, double v, double w, double x,
                   double* out) noexcept {
    // Extrema cover every finite log price. A NaN in the walk can
    // evade min/max, but propagates to the terminal prices.
    if (!(u >= -600. && v <= 600. && w >= -600. && x <= 600. &&
          a == a && b == b)) return false;
    out[0] = std::exp(a);
    out[3] = std::exp(b);
    out[1] = std::exp(u);
    out[2] = std::exp(v);
    out[4] = std::exp(w);
    out[5] = std::exp(x);
    return true;
}

// One complete group after the CPU and OS check in option_path_pairs.
SQT_NOINLINE bool barrier_four(const double* z, const double* drift, const double* scale,
                               std::size_t steps, double* out) noexcept;

}  // namespace sqt::detail
