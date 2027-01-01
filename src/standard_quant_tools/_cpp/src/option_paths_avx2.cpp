#include "sqt/fp_contract.hpp"
#include "sqt/option_paths_detail.hpp"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>

namespace sqt::detail {

SQT_NOINLINE bool barrier_four(const double* z, const double* drift, const double* scale,
                               std::size_t steps, double* out) noexcept {
    // Independent paths occupy the four lanes. Advance one observation at
    // a time to preserve the exact order of every scalar walk.
    __m256d walk = _mm256_setzero_pd();
    __m256d u = walk, v = walk, w = walk, x = walk;
    __m256d a = walk, b = walk;
    for (std::size_t j = 0; j < steps; ++j) {
        const auto shocks = _mm256_set_pd(z[3 * steps + j], z[2 * steps + j],
                                           z[steps + j], z[j]);
        walk = _mm256_add_pd(walk, _mm256_mul_pd(_mm256_set1_pd(scale[j]), shocks));
        const auto mean = _mm256_set1_pd(drift[j]);
        a = _mm256_add_pd(mean, walk);
        b = _mm256_sub_pd(mean, walk);
        // min/max keep the second operand on equality or an unordered
        // comparison. Match std::min(previous, current), even on a tie.
        u = _mm256_min_pd(a, u);
        v = _mm256_max_pd(a, v);
        w = _mm256_min_pd(b, w);
        x = _mm256_max_pd(b, x);
    }
    double af[4], bf[4], uf[4], vf[4], wf[4], xf[4];
    _mm256_storeu_pd(af, a);
    _mm256_storeu_pd(bf, b);
    _mm256_storeu_pd(uf, u);
    _mm256_storeu_pd(vf, v);
    _mm256_storeu_pd(wf, w);
    _mm256_storeu_pd(xf, x);
    for (std::size_t i = 0; i < 4; ++i)
        if (!write_extrema(af[i], bf[i], uf[i], vf[i], wf[i], xf[i], out + 6 * i))
            return false;
    return true;
}

}  // namespace sqt::detail
#else
// Unreachable on processors without AVX2.
namespace sqt::detail {
SQT_NOINLINE bool barrier_four(const double*, const double*, const double*,
                               std::size_t, double*) noexcept { return false; }
}  // namespace sqt::detail
#endif
