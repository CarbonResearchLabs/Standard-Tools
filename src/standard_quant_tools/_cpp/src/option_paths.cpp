#include "sqt/fp_contract.hpp"
#include "sqt/option_paths.hpp"
#include "sqt/isa_dispatch.hpp"
#include "sqt/option_paths_detail.hpp"
#include "sqt/omp_policy.hpp"
#include "sqt/numerics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sqt {
namespace {

template <bool Average>
bool path_pair(const double* z, const double* drift, const double* scale,
               std::size_t steps, double* out) noexcept {
    double walk = 0., a = 0., b = 0.;
    double u = 0., v = 0., w = 0., x = 0.;
    double forward = 0., reverse = 0.;
    for (std::size_t j = 0; j < steps; ++j) {
        walk += scale[j] * z[j];
        a = drift[j] + walk;
        b = drift[j] - walk;
        if constexpr (Average) {
            if (!(std::abs(a) <= 600. && std::abs(b) <= 600.)) return false;
            forward = std::exp(a);
            reverse = std::exp(b);
            u += forward;
            v += a;
            w += reverse;
            x += b;
        } else {
            // Monotonicity lets us take extrema in log space and exponentiate once.
            u = std::min(u, a);
            v = std::max(v, a);
            w = std::min(w, b);
            x = std::max(x, b);
        }
    }
    if constexpr (Average) {
        const double n = static_cast<double>(steps);
        out[0] = forward;
        out[3] = reverse;
        out[1] = u / n;
        out[2] = std::exp(v / n);
        out[4] = w / n;
        out[5] = std::exp(x / n);
    } else {
        return detail::write_extrema(a, b, u, v, w, x, out);
    }
    return true;
}

}  // namespace

void option_path_pairs(const double* shocks, const double* drift, const double* scale,
                       std::size_t pairs, std::size_t steps, bool averages, double* out) {
    if (!pairs || !steps || !shocks || !drift || !scale || !out ||
        steps > 4096 || pairs > 1000000 || pairs > 16000000 / steps)
        throw std::invalid_argument("option_path_pairs: unsupported dimensions");
    for (std::size_t j = 0; j < steps; ++j) {
        if (!numerics::is_finite(drift[j]) || !numerics::is_finite(scale[j]) || scale[j] < 0.)
            throw std::invalid_argument("option_path_pairs: invalid drift or diffusion");
    }
    // No RNG or floating-point reduction across threads. Report failures
    // after the parallel region, never throw across an OpenMP boundary.
    // Each packed task consumes four pairs. The remaining zero to three
    // pairs use the same scalar path as a single-row request.
    // Short paths spend most of their time in the six exponentials.
    const bool batch = !averages && pairs >= 4 && steps >= 8 && detect_isa_features().avx2;
    const std::size_t packed = batch ? pairs / 4 : 0;
    const auto tasks = static_cast<std::ptrdiff_t>(pairs - 3 * packed);
    const omp_policy::serial_cost cost{averages ? 8.0 : (packed ? 0.6 : 1.5), 30.0};
    const omp_policy::parallel_call call(pairs, steps, cost);
    int invalid = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:invalid) if(call.parallel()) \
        num_threads(omp_policy::max_threads() > 0 ? omp_policy::max_threads() : omp_get_max_threads())
#endif
    for (std::ptrdiff_t k = 0; k < tasks; ++k) {
        const auto task = static_cast<std::size_t>(k);
        if (task < packed) {
            const auto first = 4 * task;
            if (!detail::barrier_four(shocks + first * steps, drift, scale, steps, out + 6 * first))
                invalid |= 1;
            continue;
        }
        const auto i = task + 3 * packed;
        const double* z = shocks + i * steps;
        const bool ok = averages
            ? path_pair<true>(z, drift, scale, steps, out + 6 * i)
            : path_pair<false>(z, drift, scale, steps, out + 6 * i);
        if (!ok) invalid |= 1;
    }
    if (invalid)
        throw std::invalid_argument("option_path_pairs: invalid or extreme simulated log price");
}
}  // namespace sqt
