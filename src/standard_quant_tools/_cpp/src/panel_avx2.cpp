// AVX2 bodies of the price-factor windows and the Pearson pair sums; see
// panel_avx2.hpp for what each computes and why the bits are the scalar
// code's. This unit is compiled with AVX2 codegen on x86/x64 whatever
// SQT_NATIVE_ARCH says (CMakeLists.txt), and reached only after
// detect_isa_features() has found AVX2, as rolling_beta_avx2.cpp is.
//
// Nothing here is fused: every lane does a product, then a sum, the
// scalar code's two roundings (fp_contract.hpp, and no FMA intrinsic). A
// missing value is masked with an AND of its all-ones or all-zeros word,
// the scalar `masked`'s operation on four lanes.
//
// The lambdas passed to numpy_sum's templates are local to this unit, so
// every instantiation compiled with AVX2 here is a distinct function that no
// unit compiled without AVX2 can share through the linker.

#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/panel_avx2.hpp"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    #define SQT_PANEL_AVX2_REAL 1
    #include "sqt/numpy_sum.hpp"
    #include <immintrin.h>
#else
    #define SQT_PANEL_AVX2_REAL 0
    #include <cstdlib>
#endif

namespace sqt {

#if SQT_PANEL_AVX2_REAL

namespace {

// Four doubles summed lane by lane, the value type numpy_sum's trees run on.
struct Lanes4 {
    __m256d v;
    Lanes4() = default;
    explicit Lanes4(double x) : v(_mm256_set1_pd(x)) {}
    Lanes4(__m256d x) : v(x) {}  // NOLINT: implicit, so a term can return a __m256d
};

inline Lanes4 operator+(Lanes4 a, Lanes4 b) { return _mm256_add_pd(a.v, b.v); }

inline Lanes4& operator+=(Lanes4& a, Lanes4 b) {
    a.v = _mm256_add_pd(a.v, b.v);
    return a;
}

// Four adjacent keep words as a mask of doubles.
inline __m256d keep_mask(const std::uint64_t* keep) {
    return _mm256_castsi256_pd(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(keep)));
}

// masked(x - mean, keep): the deviation, +0.0 where the value is missing.
inline __m256d masked_dev(const double* x, __m256d mean, const std::uint64_t* keep) {
    return _mm256_and_pd(_mm256_sub_pd(_mm256_loadu_pd(x), mean), keep_mask(keep));
}

}  // namespace

SQT_NOINLINE void low_volatility_quad_avx2(const double* clean, const std::uint64_t* keep,
                                           std::size_t window, const double* n,
                                           double* ss) {
    const Lanes4 sum = numpy_sum::pairwise<Lanes4>(
        [&](std::size_t i) { return Lanes4(_mm256_loadu_pd(clean + i)); }, 0, window);
    const __m256d mean = _mm256_div_pd(sum.v, _mm256_loadu_pd(n));
    const Lanes4 sq = numpy_sum::pairwise<Lanes4>(
        [&](std::size_t i) {
            const __m256d dev = masked_dev(clean + i, mean, keep + i);
            return Lanes4(_mm256_mul_pd(dev, dev));
        },
        0, window);
    _mm256_storeu_pd(ss, sq.v);
}

SQT_NOINLINE void beta_quad_avx2(const double* xs, const double* ys,
                                 const std::uint64_t* keep, std::size_t window,
                                 const double* n, double* sxx, double* sxy) {
    const __m256d count = _mm256_loadu_pd(n);
    const Lanes4 sum_x = numpy_sum::pairwise<Lanes4>(
        [&](std::size_t i) { return Lanes4(_mm256_loadu_pd(xs + i)); }, 0, window);
    const Lanes4 sum_y = numpy_sum::pairwise<Lanes4>(
        [&](std::size_t i) { return Lanes4(_mm256_loadu_pd(ys + i)); }, 0, window);
    const __m256d mx = _mm256_div_pd(sum_x.v, count);
    const __m256d my = _mm256_div_pd(sum_y.v, count);
    const Lanes4 xx = numpy_sum::pairwise<Lanes4>(
        [&](std::size_t i) {
            const __m256d dx = masked_dev(xs + i, mx, keep + i);
            return Lanes4(_mm256_mul_pd(dx, dx));
        },
        0, window);
    const Lanes4 xy = numpy_sum::pairwise<Lanes4>(
        [&](std::size_t i) {
            const __m256d dx = masked_dev(xs + i, mx, keep + i);
            const __m256d dy = masked_dev(ys + i, my, keep + i);
            return Lanes4(_mm256_mul_pd(dx, dy));
        },
        0, window);
    _mm256_storeu_pd(sxx, xx.v);
    _mm256_storeu_pd(sxy, xy.v);
}

SQT_NOINLINE void residual_quad_avx2(const double* y, const double* market,
                                     const std::uint64_t* keep, std::size_t formation,
                                     const double* beta, const double* nf, bool sequential,
                                     double* u, double* total, double* ss) {
    const __m256d slope = _mm256_loadu_pd(beta);
    for (std::size_t i = 0; i < formation; ++i) {
        const __m256d fitted = _mm256_mul_pd(slope, _mm256_loadu_pd(market + i));
        const __m256d resid = _mm256_sub_pd(_mm256_loadu_pd(y + i), fitted);
        _mm256_storeu_pd(u + 4 * i, _mm256_and_pd(resid, keep_mask(keep + i)));
    }
    const auto u_at = [&](std::size_t i) { return Lanes4(_mm256_loadu_pd(u + 4 * i)); };
    const Lanes4 sum = sequential ? numpy_sum::sequential<Lanes4>(u_at, formation)
                                  : numpy_sum::pairwise<Lanes4>(u_at, 0, formation);
    const __m256d mean = _mm256_div_pd(sum.v, _mm256_loadu_pd(nf));
    const auto dev_sq = [&](std::size_t i) {
        const __m256d dev = _mm256_and_pd(_mm256_sub_pd(_mm256_loadu_pd(u + 4 * i), mean),
                                          keep_mask(keep + i));
        return Lanes4(_mm256_mul_pd(dev, dev));
    };
    const Lanes4 sq = sequential ? numpy_sum::sequential<Lanes4>(dev_sq, formation)
                                 : numpy_sum::pairwise<Lanes4>(dev_sq, 0, formation);
    _mm256_storeu_pd(total, sum.v);
    _mm256_storeu_pd(ss, sq.v);
}

SQT_NOINLINE void high_lanes_avx2(const double* growth, std::size_t window, double* price,
                                  double* peak) {
    // maxpd(price, peak) is price > peak ? price : peak, std::max(peak,
    // price) to the bit: peak on a tie, and peak when price is NaN.
    __m256d p[4], h[4];
    for (int k = 0; k < 4; ++k) {
        p[k] = _mm256_loadu_pd(growth + 4 * k);
        h[k] = p[k];
    }
    for (std::size_t i = 1; i < window; ++i) {
        for (int k = 0; k < 4; ++k) {
            p[k] = _mm256_mul_pd(p[k], _mm256_loadu_pd(growth + i + 4 * k));
            h[k] = _mm256_max_pd(p[k], h[k]);
        }
    }
    for (int k = 0; k < 4; ++k) {
        _mm256_storeu_pd(price + 4 * k, p[k]);
        _mm256_storeu_pd(peak + 4 * k, h[k]);
    }
}

SQT_NOINLINE void correlation_tile_avx2(const double* d, const double* e, std::size_t rows,
                                        double* c) {
    __m256d acc[4][2];
    for (int q = 0; q < 4; ++q) {
        acc[q][0] = _mm256_loadu_pd(c + 8 * q);
        acc[q][1] = _mm256_loadu_pd(c + 8 * q + 4);
    }
    for (std::size_t i = 0; i < rows; ++i) {
        const double* d_row = d + 8 * i;
        const __m256d e0 = _mm256_loadu_pd(e + 8 * i);
        const __m256d e1 = _mm256_loadu_pd(e + 8 * i + 4);
        for (int q = 0; q < 4; ++q) {
            const __m256d dq = _mm256_broadcast_sd(d_row + q);
            acc[q][0] = _mm256_add_pd(acc[q][0], _mm256_mul_pd(dq, e0));
            acc[q][1] = _mm256_add_pd(acc[q][1], _mm256_mul_pd(dq, e1));
        }
    }
    for (int q = 0; q < 4; ++q) {
        _mm256_storeu_pd(c + 8 * q, acc[q][0]);
        _mm256_storeu_pd(c + 8 * q + 4, acc[q][1]);
    }
}

#else

// Unreachable: detect_isa_features().avx2 is false on every architecture
// but x86/x64, so no caller gets here. The definitions exist to link.
SQT_NOINLINE void low_volatility_quad_avx2(const double*, const std::uint64_t*, std::size_t,
                                           const double*, double*) {
    std::abort();
}
SQT_NOINLINE void beta_quad_avx2(const double*, const double*, const std::uint64_t*,
                                 std::size_t, const double*, double*, double*) {
    std::abort();
}
SQT_NOINLINE void residual_quad_avx2(const double*, const double*, const std::uint64_t*,
                                     std::size_t, const double*, const double*, bool,
                                     double*, double*, double*) {
    std::abort();
}
SQT_NOINLINE void high_lanes_avx2(const double*, std::size_t, double*, double*) {
    std::abort();
}
SQT_NOINLINE void correlation_tile_avx2(const double*, const double*, std::size_t, double*) {
    std::abort();
}

#endif

}  // namespace sqt
