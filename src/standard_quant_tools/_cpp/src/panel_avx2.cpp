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
    #include "sqt/numerics.hpp"
    #include "sqt/numpy_sum.hpp"
    #include <immintrin.h>
    #include <limits>
    #include <utility>
    #include <vector>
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

namespace {

// One pair per lane, using correlation.cpp's nancorr_pair recurrence.
struct PairState {
    __m256d mx, my, xx, yy, xy, count;

    SQT_FORCEINLINE void advance(__m256d vx, __m256d vy) {
        const auto one = _mm256_set1_pd(1.0);
        count = _mm256_add_pd(count, one);
        const auto inv = _mm256_div_pd(one, count);
        const auto dx = _mm256_sub_pd(vx, mx);
        const auto dy = _mm256_sub_pd(vy, my);
        mx = _mm256_add_pd(mx, _mm256_mul_pd(inv, dx));
        my = _mm256_add_pd(my, _mm256_mul_pd(inv, dy));
        const auto rx = _mm256_sub_pd(vx, mx);
        xx = _mm256_add_pd(xx, _mm256_mul_pd(rx, dx));
        yy = _mm256_add_pd(yy, _mm256_mul_pd(_mm256_sub_pd(vy, my), dy));
        xy = _mm256_add_pd(xy, _mm256_mul_pd(rx, dy));
    }
};

}  // namespace

SQT_NOINLINE void correlation_gapped_avx2(const double* x, const double* y,
                                          std::size_t rows, std::ptrdiff_t row_stride,
                                          std::ptrdiff_t col_stride, CorrelationQuad& out) {
    const auto exponent = _mm256_set1_epi64x(0x7ff0000000000000LL);
    PairState s{};
    for (std::size_t i = 0; i < rows; ++i) {
        const std::ptrdiff_t pos = static_cast<std::ptrdiff_t>(i) * row_stride;
        if (!numerics::is_finite(x[pos])) continue;
        const auto vx = _mm256_set1_pd(x[pos]);
        const double* row = y + pos;
        const auto vy = col_stride == 1
            ? _mm256_loadu_pd(row)
            : _mm256_set_pd(row[3 * col_stride], row[2 * col_stride], row[col_stride], row[0]);
        const auto bits = _mm256_and_si256(_mm256_castpd_si256(vy), exponent);
        const auto missing = _mm256_castsi256_pd(_mm256_cmpeq_epi64(bits, exponent));
        const int mask = _mm256_movemask_pd(missing);
        if (mask == 0) {
            s.advance(vx, vy);
        } else if (mask != 15) {
            // Use zero values and means for skipped lanes to avoid spurious
            // overflow. Keep their original state, including signed zeros.
            auto t = s;
            t.mx = _mm256_andnot_pd(missing, s.mx);
            t.my = _mm256_andnot_pd(missing, s.my);
            t.advance(_mm256_andnot_pd(missing, vx), _mm256_andnot_pd(missing, vy));
            s.mx = _mm256_blendv_pd(t.mx, s.mx, missing);
            s.my = _mm256_blendv_pd(t.my, s.my, missing);
            s.xx = _mm256_blendv_pd(t.xx, s.xx, missing);
            s.yy = _mm256_blendv_pd(t.yy, s.yy, missing);
            s.xy = _mm256_blendv_pd(t.xy, s.xy, missing);
            s.count = _mm256_blendv_pd(t.count, s.count, missing);
        }
    }
    _mm256_storeu_pd(out.xx, s.xx);
    _mm256_storeu_pd(out.yy, s.yy);
    _mm256_storeu_pd(out.xy, s.xy);
    _mm256_storeu_pd(out.count, s.count);
}

namespace {

inline __m256d load4(const double* p, std::size_t i) { return _mm256_loadu_pd(p + 4 * i); }
inline void store4(double* p, std::size_t i, __m256d x) { _mm256_storeu_pd(p + 4 * i, x); }

inline bool all_positive(__m256d x) {
    return _mm256_movemask_pd(_mm256_cmp_pd(x, _mm256_setzero_pd(), _CMP_GT_OQ)) == 0xF;
}

// Reflection j's scale for a column whose dot with v_j is `dot`: the scalar
// code's 2.0 * dot / vtv, a product and then a quotient.
inline __m256d scale_of(__m256d dot, __m256d vtv) {
    return _mm256_div_pd(_mm256_mul_pd(_mm256_set1_pd(2.0), dot), vtv);
}

// x -= s v over rows lo..hi-1.
inline void reflect(double* x, const double* v, __m256d s, std::size_t lo, std::size_t hi) {
    for (std::size_t i = lo; i < hi; ++i)
        store4(x, i, _mm256_sub_pd(load4(x, i), _mm256_mul_pd(s, load4(v, i))));
}

// The reflector of column x at step j, from x as reflections 0..j-1 left
// it: alpha = (x_j > 0) ? -|x| : |x| over rows j..hi-1, v_j = x_j - alpha
// and v_i = x_i below, v'v summed from row j down, and v's dot with x
// itself, the first of the step's dots. `normx` is |x| squared, summed
// from row j down. False when |x| or v'v is not positive in every lane --
// the scalar code skips that reflection.
inline bool form_reflector(const double* x, std::size_t j, std::size_t hi, __m256d normx,
                           double* v, __m256d& vtv, __m256d& dot) {
    normx = _mm256_sqrt_pd(normx);
    if (!all_positive(normx)) return false;
    const __m256d zero = _mm256_setzero_pd();
    const __m256d xj = load4(x, j);
    const __m256d alpha = _mm256_blendv_pd(normx, _mm256_xor_pd(normx, _mm256_set1_pd(-0.0)),
                                           _mm256_cmp_pd(xj, zero, _CMP_GT_OQ));
    const __m256d vj = _mm256_sub_pd(xj, alpha);
    store4(v, j, vj);
    __m256d norm = _mm256_mul_pd(vj, vj);
    __m256d d = _mm256_mul_pd(vj, xj);
    norm = _mm256_add_pd(zero, norm);
    d = _mm256_add_pd(zero, d);
    for (std::size_t i = j + 1; i < hi; ++i) {
        const __m256d xi = load4(x, i);
        store4(v, i, xi);
        norm = _mm256_add_pd(norm, _mm256_mul_pd(xi, xi));
        d = _mm256_add_pd(d, _mm256_mul_pd(xi, xi));
    }
    vtv = norm;
    dot = d;
    return all_positive(vtv);
}

// G columns' dots with v over rows lo..hi-1, each from 0.0 in row order.
template <int G>
void dots(double* const* x, const double* v, std::size_t lo, std::size_t hi, __m256d* out) {
    __m256d acc[G];
    for (int q = 0; q < G; ++q) acc[q] = _mm256_setzero_pd();
    for (std::size_t i = lo; i < hi; ++i) {
        const __m256d vi = load4(v, i);
        for (int q = 0; q < G; ++q) acc[q] = _mm256_add_pd(acc[q], _mm256_mul_pd(vi, load4(x[q], i)));
    }
    for (int q = 0; q < G; ++q) out[q] = acc[q];
}

// G columns of one pass that finishes reflection j and starts j + 1: each
// x -= s v_j over rows j..hi-1, and the new value's product with v_{j+1}
// summed from row j + 1 down, from 0.0 -- the dot reflection j + 1 opens
// with, of the same values in the same order as a pass of its own.
template <int G>
void reflect_then_dot(double* const* x, const __m256d* s, const double* vj, const double* vn,
                      std::size_t j, std::size_t hi, __m256d* out) {
    __m256d acc[G];
    for (int q = 0; q < G; ++q) {
        acc[q] = _mm256_setzero_pd();
        store4(x[q], j, _mm256_sub_pd(load4(x[q], j), _mm256_mul_pd(s[q], load4(vj, j))));
    }
    for (std::size_t i = j + 1; i < hi; ++i) {
        const __m256d vi = load4(vj, i);
        const __m256d ni = load4(vn, i);
        for (int q = 0; q < G; ++q) {
            const __m256d xi = _mm256_sub_pd(load4(x[q], i), _mm256_mul_pd(s[q], vi));
            store4(x[q], i, xi);
            acc[q] = _mm256_add_pd(acc[q], _mm256_mul_pd(ni, xi));
        }
    }
    for (int q = 0; q < G; ++q) out[q] = acc[q];
}

// Columns first..last-1 of the factor, in groups of eight, four, two and
// one, through `body(group pointers, first column, group size)`.
template <class Body>
void in_groups(int first, int last, double* const* columns, const Body& body) {
    int c = first;
    while (c < last) {
        const int left = last - c;
        const int g = left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
        body(columns + c, c, g);
        c += g;
    }
}

}  // namespace

// The scalar code (qr::lstsq_nested_rss) runs each reflection j as one pass
// of dots over columns j..k and then one pass of updates. Here the update
// of reflection j and the dots of reflection j + 1 share a pass: column
// j + 1 is updated first and its reflector formed from it, and every later
// column is then updated and dotted with that reflector row by row. Each
// column still receives reflections 0, 1, ... in order, each dot is still
// summed from 0.0 down the rows of the updated column, and nothing else
// reads a column between the two, so every lane's numbers are the scalar
// ones; the columns are read from memory half as often.
SQT_NOINLINE bool nested_rss_quad_avx2(double* A, double* b, int T, int k, double* v) {
    const std::size_t rows = static_cast<std::size_t>(T);
    const auto column = [&](int c) -> double* {
        return c < k ? A + 4 * static_cast<std::size_t>(c) * rows : b;
    };
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d inf = _mm256_set1_pd(std::numeric_limits<double>::infinity());

    // Equilibration: each column over its norm, where that norm is positive
    // and finite; a lane whose norm is not keeps its column as it is.
    for (int c = 0; c < k; ++c) {
        double* x = column(c);
        __m256d sumsq = zero;
        for (std::size_t i = 0; i < rows; ++i) {
            const __m256d a = load4(x, i);
            sumsq = _mm256_add_pd(sumsq, _mm256_mul_pd(a, a));
        }
        const __m256d nrm = _mm256_sqrt_pd(sumsq);
        const __m256d ok =
            _mm256_and_pd(_mm256_cmp_pd(nrm, zero, _CMP_GT_OQ), _mm256_cmp_pd(nrm, inf, _CMP_LT_OQ));
        if (_mm256_movemask_pd(ok) == 0) continue;
        const __m256d inv = _mm256_div_pd(one, nrm);
        for (std::size_t i = 0; i < rows; ++i) {
            const __m256d a = load4(x, i);
            store4(x, i, _mm256_blendv_pd(a, _mm256_mul_pd(a, inv), ok));
        }
    }

    const int kk = k < T ? k : T;
    const int cend = k + 1;  // the response is column k
    // Column pointers, each column's dot with the current reflector and the
    // scale of its reflection.
    std::vector<double*> col_ptr(static_cast<std::size_t>(cend));
    for (int c = 0; c < cend; ++c) col_ptr[static_cast<std::size_t>(c)] = column(c);
    double* const* const cols = col_ptr.data();
    std::vector<__m256d> lane_sums(2 * static_cast<std::size_t>(cend));
    __m256d* const dot = lane_sums.data();
    __m256d* const scale = dot + cend;

    double* vj = v;
    double* vn = v + 4 * rows;
    __m256d vtv;
    {
        __m256d normx = zero;
        for (std::size_t i = 0; i < rows; ++i) {
            const __m256d a = load4(cols[0], i);
            normx = _mm256_add_pd(normx, _mm256_mul_pd(a, a));
        }
        if (!form_reflector(cols[0], 0, rows, normx, vj, vtv, dot[0])) return false;
        in_groups(1, cend, cols, [&](double* const* x, int c, int g) {
            switch (g) {
                case 8: dots<8>(x, vj, 0, rows, dot + c); break;
                case 4: dots<4>(x, vj, 0, rows, dot + c); break;
                case 2: dots<2>(x, vj, 0, rows, dot + c); break;
                default: dots<1>(x, vj, 0, rows, dot + c); break;
            }
        });
    }

    for (int j = 0; j < kk; ++j) {
        const std::size_t jj = static_cast<std::size_t>(j);
        // Reflection j's scale for every column it reaches, before reflection
        // j + 1's dots replace the dots it is computed from.
        __m256d* const s = scale;
        for (int c = j; c < cend; ++c) s[c] = scale_of(dot[c], vtv);
        // Column j takes its own reflection and is done.
        reflect(cols[j], vj, s[j], jj, rows);
        if (j + 1 >= kk) {
            for (int c = j + 1; c < cend; ++c) reflect(cols[c], vj, s[c], jj, rows);
            break;
        }
        // Column j + 1: reflection j, then the next reflector from it.
        {
            double* x = cols[j + 1];
            store4(x, jj, _mm256_sub_pd(load4(x, jj), _mm256_mul_pd(s[j + 1], load4(vj, jj))));
            __m256d normx = zero;
            for (std::size_t i = jj + 1; i < rows; ++i) {
                const __m256d xi =
                    _mm256_sub_pd(load4(x, i), _mm256_mul_pd(s[j + 1], load4(vj, i)));
                store4(x, i, xi);
                normx = _mm256_add_pd(normx, _mm256_mul_pd(xi, xi));
            }
            if (!form_reflector(x, jj + 1, rows, normx, vn, vtv, dot[j + 1])) return false;
        }
        // Every later column: reflection j, and reflection j + 1's dot.
        in_groups(j + 2, cend, cols, [&](double* const* x, int c, int g) {
            switch (g) {
                case 8: reflect_then_dot<8>(x, s + c, vj, vn, jj, rows, dot + c); break;
                case 4: reflect_then_dot<4>(x, s + c, vj, vn, jj, rows, dot + c); break;
                case 2: reflect_then_dot<2>(x, s + c, vj, vn, jj, rows, dot + c); break;
                default: reflect_then_dot<1>(x, s + c, vj, vn, jj, rows, dot + c); break;
            }
        });
        std::swap(vj, vn);
    }
    return true;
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
SQT_NOINLINE void correlation_gapped_avx2(const double*, const double*, std::size_t,
                                          std::ptrdiff_t, std::ptrdiff_t, CorrelationQuad&) {
    std::abort();
}
SQT_NOINLINE bool nested_rss_quad_avx2(double*, double*, int, int, double*) {
    std::abort();
}

#endif

}  // namespace sqt
