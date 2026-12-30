#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

// ── Shared rank-revealing least-squares backend ──────────────────────────────
//
// Householder QR with column pivoting, replacing the normal-equations solves
// (X'X b = X'y via Gaussian elimination or Cholesky) that the kernels used to
// carry independently.
//
// Why this exists, rather than each kernel keeping its own solve:
//
//   1. CONDITIONING. Forming X'X squares the condition number of X. A design
//      that a QR handles to full double precision can be numerically singular
//      by the time it reaches a Cholesky factorization -- which is not
//      hypothetical: rolling_factor_loadings returned all-NaN for factor
//      values around 1e-6 while the NumPy fallback returned correct
//      coefficients from the same inputs, purely because the Cholesky pivot
//      test compared every factor column against the ONE largest diagonal of
//      X'X (the intercept column's, equal to the window length) instead of
//      against each column's own magnitude. Column-pivoted QR ranks columns by
//      their own remaining norm, so a small-magnitude but perfectly
//      well-conditioned column is no longer rejected because a large-magnitude
//      column sits next to it.
//
//   2. ONE RANK POLICY. Every caller gets the same `rank`, computed the same
//      way, so "is this system rank-deficient?" has a single answer across
//      rolling factor loadings, cointegration OLS and the ADF regressions,
//      instead of three ad-hoc thresholds that disagreed with each other and
//      with the NumPy fallback.
//
//   3. RSS WITHOUT CANCELLATION. rss falls out of the transformed response as
//      a sum of squares of its own tail, so it is non-negative by
//      construction. The old RSS = y'y - beta'X'y form is a difference of two
//      large nearly-equal quantities and could land materially negative on an
//      ill-conditioned design -- which cointegration.cpp had to detect and
//      special-case precisely because it happens in practice.
//
// Sizes here are small (k is the regressor count: <= ~20 for an ADF
// regression, <= ~10 for factor loadings). The one specialization is
// lstsq_small below, for the sliding factor-loadings solve: the same
// arithmetic at a compile-time column count, run once per bar.
namespace sqt::qr {

struct LstsqResult {
    std::vector<double> beta;  // length k, ORIGINAL column order; all-NaN when rank < k
    // Residual sum of squares, >= 0 by construction. NaN when rank < k: the
    // tail of Q'b past column k is the correct RSS only for a full-rank
    // solve, and for a rank-deficient one it silently OMITS the components
    // in [rank, k) that no column of R can reach -- an underestimate that
    // looks like an ordinary number. Nothing reads it in that state today
    // (every caller checks full_rank first), which is precisely why a wrong
    // value here would have gone unnoticed by the next caller that doesn't.
    double rss  = 0.0;
    int    rank = 0;           // numerical rank of X
    int    nobs = 0;           // rows T
    int    ncoef = 0;          // columns k
    bool   full_rank = false;  // rank == k

    // 2-norm each column was divided by before factorizing (see the
    // equilibration note in lstsq). Length k, ORIGINAL column order. Needed to
    // convert anything read off the factorization -- xtx_inv_diag does this --
    // back into the caller's units.
    std::vector<double> col_scale;

    // Residual degrees of freedom for an unbiased variance estimate.
    int df() const { return nobs - ncoef; }
};

// Least squares via Householder QR with column pivoting.
//
// @param A       T x k design matrix, ROW-MAJOR. Overwritten with the
//                factorization: its leading k x k upper triangle becomes R, in
//                PIVOTED column order.
// @param b       Length-T response. Overwritten with Q'b.
// @param T, k    Dimensions. Requires T >= k >= 1.
// @param perm    Scratch of length k; on return perm[j] is the ORIGINAL column
//                index that ended up in pivoted position j.
// @param rel_tol Rank tolerance RELATIVE to the largest |R_ii|. Deliberately no
//                absolute floor: a uniformly rescaled problem must produce a
//                uniformly rescaled answer, so the test is a pure ratio. A
//                max(scale, 1.0) style floor silently turns this into an
//                absolute test for data below unit magnitude and rejects
//                perfectly well-conditioned small-scale systems.
//
// Returns beta in ORIGINAL column order (un-pivoted). When the design is
// rank-deficient, beta is all-NaN and full_rank is false: callers decide what a
// rank-deficient window means for them rather than silently receiving one
// arbitrary member of an infinite solution set.
//
// The `scratch` overload lets a rolling loop hoist the length-T reflector
// buffer out of the per-window call, so sliding a window over a long series
// does not allocate once per bar.
// `Layout` selects how `A` is stored and NOTHING else. Every loop below
// visits the same elements in the same order and performs the same
// arithmetic on them whichever is chosen, so the two instantiations are
// bit-identical by construction: only the addresses differ, and with them
// the cache behaviour.
//
// That matters because this is a column algorithm. Equilibration, the
// reflector norms and the trailing-column updates all sweep `i` down a
// fixed `j`. Row-major storage strides those loops by k*8 bytes, so by k=47
// every element lands on its own cache line. Measured on `adf_test`'s
// report pass -- the one caller whose k grows with n -- row-major cost
// 0.099-0.118 ms per lag^2 against the column-major nested sweep's 0.0138
// per k^2 on the same machine for the same order of work: a factor of about
// seven, all of it layout.
//
// Row-major stays the default so every existing caller is untouched; a
// caller that can build its design column-major asks for ColMajor.
enum class Layout { RowMajor, ColMajor };

template <Layout LAY>
inline LstsqResult lstsq_as(double* A, double* b, int T, int k, int* perm,
                            std::vector<double>& scratch, double rel_tol = 1e-12)
{
    LstsqResult res;
    res.nobs  = T;
    res.ncoef = k;
    res.beta.assign(static_cast<std::size_t>(k < 0 ? 0 : k),
                    std::numeric_limits<double>::quiet_NaN());
    if (k < 1 || T < k) return res;

    const std::size_t k_sz = static_cast<std::size_t>(k);
    const std::size_t T_sz = static_cast<std::size_t>(T);
    auto at = [A, k_sz, T_sz](int i, int j) -> double& {
        if constexpr (LAY == Layout::ColMajor) {
            return A[static_cast<std::size_t>(j) * T_sz + static_cast<std::size_t>(i)];
        } else {
            return A[static_cast<std::size_t>(i) * k_sz + static_cast<std::size_t>(j)];
        }
    };
    (void)k_sz; (void)T_sz;

    for (int j = 0; j < k; ++j) perm[j] = j;
    scratch.resize(static_cast<std::size_t>(T));
    std::vector<double>& v = scratch;

    // ── Column equilibration ────────────────────────────────────────────
    // Each column is scaled to unit 2-norm before the factorization, and the
    // coefficients are scaled back at the end.
    //
    // Without this the rank test -- necessarily a ratio against the largest
    // |R_ii| -- cannot tell "these two columns are collinear" apart from
    // "these two columns are measured in units 1e13 apart". A design of
    // [intercept, factors*1e13] is perfectly well conditioned, but its
    // intercept column's R_ii is 1e13 times smaller than the factor columns',
    // so an un-equilibrated test declares it rank-deficient and returns NaN
    // where NumPy reports rank 4/4 and a correct answer. Equilibrating makes
    // the rank decision unit-free, which is the only thing it should ever have
    // depended on.
    //
    // Note this is the SAME class of bug, in the opposite direction, as the
    // Cholesky pivot test this file replaced: that one judged small columns
    // against a large one and rejected them; this one would have judged a
    // small column against large ones and rejected it.
    res.col_scale.assign(k_sz, 1.0);
    for (int j = 0; j < k; ++j) {
        double nrm = 0.0;
        for (int i = 0; i < T; ++i) { const double a = at(i, j); nrm += a * a; }
        nrm = std::sqrt(nrm);
        // An exactly-zero column has no scale to normalize by; leave it at 1.0
        // and let the rank test below reject it, which it will.
        if (nrm > 0.0 && std::isfinite(nrm)) {
            res.col_scale[static_cast<std::size_t>(j)] = nrm;
            const double inv = 1.0 / nrm;
            for (int i = 0; i < T; ++i) at(i, j) *= inv;
        }
    }

    for (int j = 0; j < k; ++j) {
        // ── Column pivoting ─────────────────────────────────────────────
        // Remaining column norms are recomputed rather than downdated.
        // Downdating is the usual optimization, but it loses accuracy exactly
        // on the ill-conditioned designs this factorization exists to handle,
        // and k is small enough that the extra work is irrelevant next to
        // getting the rank decision right.
        //
        // Four columns' sums share one pass over the rows: each is still its
        // own sum from 0.0 over i = j..T-1 in order, so every one is the same
        // double, but four independent add chains run at once where one ran
        // at a time.
        int    piv  = j;
        double best = -1.0;
        const auto consider = [&best, &piv](int c, double s) {
            if (s > best) { best = s; piv = c; }
        };
        int cand = j;
        for (; cand + 4 <= k; cand += 4) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int i = j; i < T; ++i) {
                const double a0 = at(i, cand), a1 = at(i, cand + 1);
                const double a2 = at(i, cand + 2), a3 = at(i, cand + 3);
                s0 += a0 * a0;
                s1 += a1 * a1;
                s2 += a2 * a2;
                s3 += a3 * a3;
            }
            consider(cand, s0);
            consider(cand + 1, s1);
            consider(cand + 2, s2);
            consider(cand + 3, s3);
        }
        for (; cand < k; ++cand) {
            double s = 0.0;
            for (int i = j; i < T; ++i) { const double a = at(i, cand); s += a * a; }
            consider(cand, s);
        }
        if (piv != j) {
            for (int i = 0; i < T; ++i) std::swap(at(i, j), at(i, piv));
            std::swap(perm[j], perm[piv]);
        }

        // ── Householder reflector for the sub-column A[j.., j] ───────────
        // The squared norm of A[j.., j] is `best`: after the swap, column j
        // holds the pivot's values, and summing them again over the same rows
        // in the same order gives the same double. `best` stays -1 only when
        // every sum was NaN, and the column's own sum is NaN then too; either
        // way the column is skipped.
        if (!(best > 0.0)) continue;  // exactly-zero column: R_jj stays 0
        const double normx = std::sqrt(best);

        const double ajj = at(j, j);
        // Sign chosen away from ajj so v[j] is formed by addition, not by
        // subtracting two nearly-equal numbers.
        const double alpha = (ajj > 0.0) ? -normx : normx;

        v[static_cast<std::size_t>(j)] = ajj - alpha;
        for (int i = j + 1; i < T; ++i) v[static_cast<std::size_t>(i)] = at(i, j);

        double vtv = 0.0;
        for (int i = j; i < T; ++i) {
            const double vi = v[static_cast<std::size_t>(i)];
            vtv += vi * vi;
        }
        if (!(vtv > 0.0)) continue;

        for (int c = j; c < k; ++c) {
            double s = 0.0;
            for (int i = j; i < T; ++i) s += v[static_cast<std::size_t>(i)] * at(i, c);
            s = 2.0 * s / vtv;
            for (int i = j; i < T; ++i) at(i, c) -= s * v[static_cast<std::size_t>(i)];
        }
        double sb = 0.0;
        for (int i = j; i < T; ++i)
            sb += v[static_cast<std::size_t>(i)] * b[static_cast<std::size_t>(i)];
        sb = 2.0 * sb / vtv;
        for (int i = j; i < T; ++i)
            b[static_cast<std::size_t>(i)] -= sb * v[static_cast<std::size_t>(i)];
    }

    // ── Rank from the R diagonal ────────────────────────────────────────
    // Column pivoting orders |R_ii| non-increasingly, so R[0][0] is the
    // largest and the test is a pure ratio against it.
    double rmax = 0.0;
    for (int j = 0; j < k; ++j) rmax = std::max(rmax, std::abs(at(j, j)));
    const double rtol = rel_tol * rmax;
    int rank = 0;
    for (int j = 0; j < k; ++j) {
        if (std::abs(at(j, j)) > rtol) ++rank;
        else break;  // pivoting guarantees the tail is the small end
    }
    res.rank      = rank;
    res.full_rank = (rank == k);

    // ── RSS from the transformed response's tail ────────────────────────
    // The components of Q'b that no column of R can reach. Non-negative by
    // construction: no cancellation, no clamping, no "went unexpectedly
    // negative" branch needed.
    //
    // Valid ONLY at full rank -- see LstsqResult::rss. Below full rank the
    // sum from k omits the [rank, k) components, so it understates the true
    // residual; report NaN rather than a plausible smaller number.
    if (!res.full_rank) {
        res.rss = std::numeric_limits<double>::quiet_NaN();
        return res;  // beta stays all-NaN
    }
    double rss = 0.0;
    for (int i = k; i < T; ++i) {
        const double bi = b[static_cast<std::size_t>(i)];
        rss += bi * bi;
    }
    res.rss = rss;

    // ── Back-substitution, then un-pivot ────────────────────────────────
    std::vector<double> x(k_sz);
    for (int i = k - 1; i >= 0; --i) {
        double s = b[static_cast<std::size_t>(i)];
        for (int j = i + 1; j < k; ++j) s -= at(i, j) * x[static_cast<std::size_t>(j)];
        x[static_cast<std::size_t>(i)] = s / at(i, i);
    }
    // Un-pivot AND un-equilibrate: solving with column j scaled by 1/s_j
    // returns a coefficient scaled by s_j, so divide it back out.
    for (int j = 0; j < k; ++j) {
        const std::size_t orig = static_cast<std::size_t>(perm[j]);
        res.beta[orig] = x[static_cast<std::size_t>(j)] / res.col_scale[orig];
    }

    return res;
}

// Row-major: the default, and what every caller but `adf_test`'s report pass
// passes. Kept as its own name so the existing call sites do not change.
inline LstsqResult lstsq(double* A, double* b, int T, int k, int* perm,
                         std::vector<double>& scratch, double rel_tol = 1e-12)
{
    return lstsq_as<Layout::RowMajor>(A, b, T, k, perm, scratch, rel_tol);
}

// Column-major: identical arithmetic, unit-stride inner loops.
inline LstsqResult lstsq_colmajor(double* A, double* b, int T, int k, int* perm,
                                  std::vector<double>& scratch,
                                  double rel_tol = 1e-12)
{
    return lstsq_as<Layout::ColMajor>(A, b, T, k, perm, scratch, rel_tol);
}

// Allocating convenience forms, for one-shot solves where the extra length-T
// buffer is not worth threading through the call site.
inline LstsqResult lstsq(double* A, double* b, int T, int k, int* perm,
                         double rel_tol = 1e-12)
{
    std::vector<double> scratch;
    return lstsq_as<Layout::RowMajor>(A, b, T, k, perm, scratch, rel_tol);
}

inline LstsqResult lstsq_colmajor(double* A, double* b, int T, int k, int* perm,
                                  double rel_tol = 1e-12)
{
    std::vector<double> scratch;
    return lstsq_as<Layout::ColMajor>(A, b, T, k, perm, scratch, rel_tol);
}

// ── Fixed column count: the same solve with its reductions fused ────────────
//
// lstsq_as above runs every reduction as its own loop: the k equilibration
// norms, then at step j the pivot norms of the k-j remaining columns, normx,
// vtv, one dot product per trailing column and v.b. Each is a chain of
// dependent adds, so a design of a few columns and a few hundred rows is
// bound by add latency, not by arithmetic -- about 37 chains of ~250 adds
// a window at k = 4.
//
// lstsq_small<K> computes the SAME sums in fewer passes over the rows. Every
// sum still starts from 0.0, adds the same terms in ascending row order and
// rounds after each add; it only shares its pass with other sums that do not
// depend on it, so the chains run side by side and every bit of the answer
// is lstsq's:
//
//   - the k equilibration norms are summed in one pass;
//   - at step j, vtv, each trailing column's v.a and v.b are summed in one
//     pass;
//   - step j+1's pivot norms -- sums of squares over rows >= j+1 of the
//     columns step j has just updated -- are summed while step j updates
//     them, from the values it writes, in the same row order;
//   - normx, which lstsq sums again over the winning column, is that
//     column's pivot norm: the same sum of the same values.
//
// When a step changes nothing (a zero column or vtv of zero, where lstsq
// `continue`s), the next step's pivot norms are summed afresh, as lstsq does.
// The column count is a template parameter so every loop over columns has
// constant bounds and the per-column accumulators stay in registers; with a
// runtime k the compiler keeps them in memory and the fused passes measured
// no faster than lstsq. One step is one instantiation of lstsq_small_step.
//
// It returns only what a rolling caller reads: whether the design is full
// rank and, if it is, beta in ORIGINAL column order (left untouched when it
// is not). No RSS, no column scales, no allocation. Row-major A, T >= K.
// Any change to lstsq_as's arithmetic has to be made here too;
// tests/cpp/test_rolling_regression.cpp holds the two to the same bits.
namespace detail {

template <int K, int J>
inline void lstsq_small_step(double* A, double* b, int T, int* perm,
                             double* v, double* colsq, bool have_sq)
{
    auto row = [A](int i) -> double* {
        return A + static_cast<std::size_t>(i) * static_cast<std::size_t>(K);
    };

    if (!have_sq) {
        double cs[K];
        for (int c = J; c < K; ++c) cs[c] = 0.0;
        for (int i = J; i < T; ++i) {
            const double* r = row(i);
            for (int c = J; c < K; ++c) { const double a = r[c]; cs[c] += a * a; }
        }
        for (int c = J; c < K; ++c) colsq[c] = cs[c];
    }

    int    piv  = J;
    double best = -1.0;
    for (int c = J; c < K; ++c) {
        if (colsq[c] > best) { best = colsq[c]; piv = c; }
    }
    if (piv != J) {
        for (int i = 0; i < T; ++i) std::swap(row(i)[J], row(i)[piv]);
        std::swap(perm[J], perm[piv]);
        std::swap(colsq[J], colsq[piv]);
    }

    bool next_sq = false;
    const double normx = std::sqrt(colsq[J]);
    if (normx > 0.0) {
        const double ajj   = row(J)[J];
        const double alpha = (ajj > 0.0) ? -normx : normx;
        const double vj    = ajj - alpha;

        // Row J opens every chain: 0.0 + term, as lstsq's `s = 0.0; s += ...`.
        double dot[K];
        double vtv = 0.0 + vj * vj;
        double sb  = 0.0 + vj * b[J];
        {
            const double* r = row(J);
            for (int c = J; c < K; ++c) dot[c] = 0.0 + vj * r[c];
        }
        v[J] = vj;
        for (int i = J + 1; i < T; ++i) {
            const double* r  = row(i);
            const double  vi = r[J];
            v[i] = vi;
            vtv += vi * vi;
            for (int c = J; c < K; ++c) dot[c] += vi * r[c];
            sb += vi * b[i];
        }

        if (vtv > 0.0) {
            double f[K];
            for (int c = J; c < K; ++c) f[c] = 2.0 * dot[c] / vtv;
            const double fb = 2.0 * sb / vtv;

            double cs[K];
            for (int c = J + 1; c < K; ++c) cs[c] = 0.0;
            {
                double* r = row(J);
                for (int c = J; c < K; ++c) r[c] -= f[c] * vj;
                b[J] -= fb * vj;
            }
            for (int i = J + 1; i < T; ++i) {
                double*      r  = row(i);
                const double vi = v[i];
                for (int c = J; c < K; ++c) r[c] -= f[c] * vi;
                for (int c = J + 1; c < K; ++c) { const double a = r[c]; cs[c] += a * a; }
                b[i] -= fb * vi;
            }
            for (int c = J + 1; c < K; ++c) colsq[c] = cs[c];
            next_sq = true;
        }
    }

    if constexpr (J + 1 < K)
        lstsq_small_step<K, J + 1>(A, b, T, perm, v, colsq, next_sq);
}

}  // namespace detail

// @param v     Scratch of length T (the reflector).
// @param beta  Length K; written only when the design is full rank.
// @return      Whether the design is full rank (lstsq's `full_rank`).
template <int K>
inline bool lstsq_small(double* A, double* b, int T, int* perm, double* v,
                        double* beta, double rel_tol = 1e-12)
{
    static_assert(K >= 1, "lstsq_small: at least one column");
    if (T < K) return false;
    auto at = [A](int i, int j) -> double& {
        return A[static_cast<std::size_t>(i) * static_cast<std::size_t>(K) + static_cast<std::size_t>(j)];
    };

    for (int j = 0; j < K; ++j) perm[j] = j;

    // Equilibration, every column's norm in one pass. A column lstsq leaves
    // unscaled (norm zero or not finite) is multiplied by 1.0 here, which
    // returns the same bits for signed zeros, infinities and quiet NaN; only
    // a signalling NaN is quieted, and lstsq quiets it at its first use in a
    // sum, so no output differs.
    double nrm[K], scale[K], inv[K];
    for (int j = 0; j < K; ++j) nrm[j] = 0.0;
    for (int i = 0; i < T; ++i) {
        const double* r = A + static_cast<std::size_t>(i) * static_cast<std::size_t>(K);
        for (int j = 0; j < K; ++j) { const double a = r[j]; nrm[j] += a * a; }
    }
    for (int j = 0; j < K; ++j) {
        const double s = std::sqrt(nrm[j]);
        if (s > 0.0 && std::isfinite(s)) { scale[j] = s; inv[j] = 1.0 / s; }
        else                             { scale[j] = 1.0; inv[j] = 1.0; }
    }
    for (int i = 0; i < T; ++i) {
        double* r = A + static_cast<std::size_t>(i) * static_cast<std::size_t>(K);
        for (int j = 0; j < K; ++j) r[j] *= inv[j];
    }

    double colsq[K];
    detail::lstsq_small_step<K, 0>(A, b, T, perm, v, colsq, false);

    // Rank and back-substitution exactly as lstsq_as.
    double rmax = 0.0;
    for (int j = 0; j < K; ++j) rmax = std::max(rmax, std::abs(at(j, j)));
    const double rtol = rel_tol * rmax;
    int rank = 0;
    for (int j = 0; j < K; ++j) {
        if (std::abs(at(j, j)) > rtol) ++rank;
        else break;
    }
    if (rank != K) return false;

    double x[K];
    for (int i = K - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < K; ++j) s -= at(i, j) * x[j];
        x[i] = s / at(i, i);
    }
    for (int j = 0; j < K; ++j) {
        const int orig = perm[j];
        beta[orig] = x[j] / scale[orig];
    }
    return true;
}

// ── Nested-model RSS from ONE factorization ─────────────────────────────────
//
// When model j is exactly the first j columns of model k on the SAME rows --
// which is what a lag-selection sweep produces -- every model's residual sum
// of squares can be read off one factorization of the largest design:
//
//     RSS(j) = sum_{i >= j} (Q'b)_i^2
//
// The identity is exact, not an approximation. Householder reflection number
// m acts only on rows m..T-1, so applying reflections j+1..k leaves the tail
// sum from index j untouched: the value that sum has after the FULL
// factorization is the value it had after j reflections, which is by
// definition the residual of the first-j-columns model.
//
// This replaces k separate factorizations costing O(T*k^3) in total with one
// costing O(T*k^2). For adf_test's lag sweep, where k grows as n^(1/4) via
// Schwert's rule, that is the difference between O(n^1.75) and O(n^1.25) --
// measured before the change, `engle_granger` was O(n^1.99) and 1953x of its
// cost at n=8000 was this sweep.
//
// PIVOTING IS DELIBERATELY ABSENT. Column pivoting reorders columns, which
// destroys the nesting the identity depends on; a pivoted factorization of
// the full design says nothing about any prefix of it. The consequence is
// that the R diagonal is no longer ordered, so the rank test cannot stop at
// the first small entry the way lstsq's does -- see below.
//
// LAYOUT: A is COLUMN-MAJOR here, unlike lstsq above. That is not gratuitous
// inconsistency -- a Householder factorization walks one column at a time, and
// with row-major storage each such walk strides by k*8 bytes. At k=27 that is
// 216 bytes, so every element access pulls a fresh 64-byte cache line and uses
// 8 bytes of it. Measured before the change: cost per flop nearly tripled
// (0.99 -> 2.69 ms/Mflop) as the design grew from 2.4 MB to 9.4 MB, and
// batch_engle_granger stopped scaling past ~6 threads no matter how much
// compute each pair was given -- both symptoms of streaming 8x more memory
// than the arithmetic needs. Column-major makes every inner loop unit-stride.
//
// @param A     T x k design, COLUMN-MAJOR (A[j*T + i] is row i, column j).
//              Overwritten with the factorization.
// @param b     Length-T response. Overwritten with Q'b.
// @param out_rss        Length k+1. out_rss[j] = RSS of the first-j-columns
//                       model; NaN where j exceeds min(k, T).
// @param out_full_rank  Length k+1. Whether that prefix is full rank.
// @param scratch        Length-T reflector buffer, resized here; a caller that
//                       solves many designs passes the same one each time.
// @param rel_tol        Rank tolerance relative to the largest |R_ii|, same
//                       pure-ratio convention as lstsq.
//
// SUMS FOUR AT A TIME. Each column's sums -- its equilibration norm, its dot
// with the reflector -- is one chain of dependent adds, and one chain at a
// time runs at the latency of an add. Every loop below that sums columns does
// four of them in one pass over the rows instead: each is still its own sum
// from 0.0 over the same rows in the same order, so it is the same double,
// and none depends on another -- reflecting column c changes neither v nor
// any other column. The reflector's own v'v rides in the first pass. The
// result is bit-identical to one column at a time; measured on adf_test's
// design (T about 1,973, k = 27) the factorization ran 1.6-1.9x faster.
//
// The rank and RSS of every prefix, read off a factorization whose first kk
// reflections have run: diag(j) is R_jj and resp(i) row i of the reflected
// response, so a caller holding the factor in another layout -- four
// designs interleaved, as batch_engle_granger's lanes are -- reads the same
// numbers in the same order. Writes out_full_rank[0..kk] and out_rss[0..kk].
template <class Diag, class Resp>
inline void nested_rss_from_factor(const Diag& diag, const Resp& resp, int T, int kk,
                                   double* out_rss, unsigned char* out_full_rank,
                                   double rel_tol)
{
    // ── Rank, per prefix ────────────────────────────────────────────────
    // Unpivoted, so |R_ii| is NOT ordered and lstsq's "break at the first
    // small entry" shortcut does not apply. Prefix j is full rank iff EVERY
    // |R_ii| with i < j clears the tolerance, which is a running conjunction.
    double rmax = 0.0;
    for (int j = 0; j < kk; ++j) rmax = std::max(rmax, std::abs(diag(j)));
    const double rtol = rel_tol * rmax;
    bool prefix_ok = true;
    out_full_rank[0] = 1;  // the empty model is trivially full rank
    for (int j = 0; j < kk; ++j) {
        if (!(std::abs(diag(j)) > rtol)) prefix_ok = false;
        out_full_rank[j + 1] = prefix_ok ? 1u : 0u;
    }

    // ── RSS, per prefix ─────────────────────────────────────────────────
    // Accumulated from the tail forward so every value is a sum of squares
    // of a suffix: non-negative by construction, no cancellation.
    double acc = 0.0;
    for (int i = T - 1; i >= kk; --i) {
        const double bi = resp(i);
        acc += bi * bi;
    }
    out_rss[kk] = acc;
    for (int j = kk - 1; j >= 0; --j) {
        const double bj = resp(j);
        acc += bj * bj;
        out_rss[j] = acc;
    }
}

inline void lstsq_nested_rss(double* A, double* b, int T, int k,
                             double* out_rss, unsigned char* out_full_rank,
                             std::vector<double>& scratch, double rel_tol = 1e-12)
{
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    for (int j = 0; j <= (k < 0 ? 0 : k); ++j) { out_rss[j] = kNaN; out_full_rank[j] = 0; }
    if (k < 1 || T < 1) return;

    const std::size_t T_sz = static_cast<std::size_t>(T);
    auto at = [A, T_sz](int i, int j) -> double& {
        return A[static_cast<std::size_t>(j) * T_sz + static_cast<std::size_t>(i)];
    };
    // Unit-stride handle on column j, for the inner loops below.
    auto col = [A, T_sz](int j) -> double* {
        return A + static_cast<std::size_t>(j) * T_sz;
    };

    // Column equilibration, for the same reason lstsq does it: the rank test
    // is a ratio against the largest |R_ii|, and without equilibration it
    // cannot tell "these columns are collinear" from "these columns are
    // measured in units 1e13 apart".
    //
    // RSS is invariant under it. Scaling a column by 1/s scales that
    // coefficient by s and leaves the fitted values -- and therefore the
    // residual -- untouched, so the equilibration affects the rank decision
    // only, which is exactly what it is here for.
    const auto equilibrate = [T](double* cj, double sumsq) {
        const double nrm = std::sqrt(sumsq);
        if (nrm > 0.0 && std::isfinite(nrm)) {
            const double inv = 1.0 / nrm;
            for (int i = 0; i < T; ++i) cj[i] *= inv;
        }
    };
    {
        int j = 0;
        for (; j + 4 <= k; j += 4) {
            double* c0 = col(j);
            double* c1 = col(j + 1);
            double* c2 = col(j + 2);
            double* c3 = col(j + 3);
            double n0 = 0.0, n1 = 0.0, n2 = 0.0, n3 = 0.0;
            for (int i = 0; i < T; ++i) {
                const double a0 = c0[i], a1 = c1[i], a2 = c2[i], a3 = c3[i];
                n0 += a0 * a0;
                n1 += a1 * a1;
                n2 += a2 * a2;
                n3 += a3 * a3;
            }
            equilibrate(c0, n0);
            equilibrate(c1, n1);
            equilibrate(c2, n2);
            equilibrate(c3, n3);
        }
        for (; j < k; ++j) {
            double* cj = col(j);
            double nrm = 0.0;
            for (int i = 0; i < T; ++i) { const double a = cj[i]; nrm += a * a; }
            equilibrate(cj, nrm);
        }
    }

    // Only min(k, T) reflections exist. A caller sweeping nested models can
    // legitimately ask about prefixes shorter than T while the full design is
    // over-parameterized, so this is a supported case, not an error.
    const int kk = (k < T) ? k : T;

    scratch.resize(T_sz);
    double* const v = scratch.data();
    // Column c of the trailing block, with b as column k: the reflection
    // treats them alike.
    const auto target = [&col, b, k](int c) -> double* { return c < k ? col(c) : b; };
    for (int j = 0; j < kk; ++j) {
        double* cj = col(j);
        double normx = 0.0;
        for (int i = j; i < T; ++i) { const double a = cj[i]; normx += a * a; }
        normx = std::sqrt(normx);
        if (!(normx > 0.0)) continue;  // exactly-zero column: R_jj stays 0

        const double ajj = cj[j];
        // Sign away from ajj, so v[j] is formed by addition rather than by
        // subtracting two nearly-equal numbers.
        const double alpha = (ajj > 0.0) ? -normx : normx;

        v[j] = ajj - alpha;
        for (int i = j + 1; i < T; ++i) v[i] = cj[i];

        // Reflect columns j..k-1 and then b: x -= (2 v'x / v'v) v. Every
        // loop is unit-stride in the column it touches, which is the whole
        // point of the layout.
        double vtv = 0.0;
        const auto reflect = [v, j, T, &vtv](double* x, double dot) {
            const double s = 2.0 * dot / vtv;
            for (int i = j; i < T; ++i) x[i] -= s * v[i];
        };
        const int cend = k + 1;
        int c = j;
        if (cend - c >= 4) {
            double* p0 = target(c);
            double* p1 = target(c + 1);
            double* p2 = target(c + 2);
            double* p3 = target(c + 3);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int i = j; i < T; ++i) {
                const double vi = v[i];
                vtv += vi * vi;
                s0 += vi * p0[i];
                s1 += vi * p1[i];
                s2 += vi * p2[i];
                s3 += vi * p3[i];
            }
            if (!(vtv > 0.0)) continue;
            reflect(p0, s0);
            reflect(p1, s1);
            reflect(p2, s2);
            reflect(p3, s3);
            c += 4;
        } else {
            for (int i = j; i < T; ++i) { const double vi = v[i]; vtv += vi * vi; }
            if (!(vtv > 0.0)) continue;
        }
        for (; c + 4 <= cend; c += 4) {
            double* p0 = target(c);
            double* p1 = target(c + 1);
            double* p2 = target(c + 2);
            double* p3 = target(c + 3);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int i = j; i < T; ++i) {
                const double vi = v[i];
                s0 += vi * p0[i];
                s1 += vi * p1[i];
                s2 += vi * p2[i];
                s3 += vi * p3[i];
            }
            reflect(p0, s0);
            reflect(p1, s1);
            reflect(p2, s2);
            reflect(p3, s3);
        }
        for (; c < cend; ++c) {
            double* p = target(c);
            double s = 0.0;
            for (int i = j; i < T; ++i) s += v[i] * p[i];
            reflect(p, s);
        }
    }

    nested_rss_from_factor([&at](int j) { return at(j, j); },
                           [b](int i) { return b[static_cast<std::size_t>(i)]; },
                           T, kk, out_rss, out_full_rank, rel_tol);
}

// Allocating convenience form, for a one-shot factorization.
inline void lstsq_nested_rss(double* A, double* b, int T, int k,
                             double* out_rss, unsigned char* out_full_rank,
                             double rel_tol = 1e-12)
{
    std::vector<double> scratch;
    lstsq_nested_rss(A, b, T, k, out_rss, out_full_rank, scratch, rel_tol);
}

// Diagonal entry `idx` (in ORIGINAL column order) of (X'X)^{-1}, read off the
// same factorization lstsq just produced -- so a t-statistic and its
// coefficient always come from ONE decomposition rather than from a second,
// independently-conditioned solve.
//
// X P = Q R  =>  X'X = P R'R P'  =>  (X'X)^{-1} = P R^{-1} R^{-T} P', whose
// entry at pivoted position j is the squared norm of row j of R^{-1}.
//
// The factorization is of the EQUILIBRATED design, so the result is scaled
// back by the column norms lstsq recorded -- (X'X)^{-1} = D (Xs'Xs)^{-1} D with
// D = diag(1/s_j), so entry j picks up a 1/s_j^2.
//
// @param A     The factorized matrix lstsq wrote (leading k x k triangle = R).
// @param res   That same call's result, for its rank and column scales.
// Reads the same factorization `lstsq_as` wrote, so it takes the same
// `Layout`. R lives in the leading k x k block either way; only the stride
// to reach (i, j) changes, and the arithmetic below is untouched.
template <Layout LAY>
inline double xtx_inv_diag_as(const double* A, const LstsqResult& res,
                              const int* perm, int idx)
{
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    const int k = res.ncoef;
    if (k < 1 || res.rank != k || idx < 0 || idx >= k) return kNaN;
    const std::size_t k_sz = static_cast<std::size_t>(k);
    const std::size_t T_sz = static_cast<std::size_t>(res.nobs);
    auto at = [A, k_sz, T_sz](int i, int j) -> double {
        if constexpr (LAY == Layout::ColMajor) {
            return A[static_cast<std::size_t>(j) * T_sz + static_cast<std::size_t>(i)];
        } else {
            return A[static_cast<std::size_t>(i) * k_sz + static_cast<std::size_t>(j)];
        }
    };
    (void)k_sz; (void)T_sz;

    // Where did original column `idx` end up after pivoting?
    int pos = -1;
    for (int j = 0; j < k; ++j) if (perm[j] == idx) { pos = j; break; }
    if (pos < 0) return kNaN;

    // Row `pos` of R^{-1}. R^{-1} is upper triangular, so only columns >= pos
    // are nonzero.
    std::vector<double> row(k_sz, 0.0);
    row[static_cast<std::size_t>(pos)] = 1.0 / at(pos, pos);
    for (int j = pos + 1; j < k; ++j) {
        double s = 0.0;
        for (int l = pos; l < j; ++l) s += row[static_cast<std::size_t>(l)] * at(l, j);
        row[static_cast<std::size_t>(j)] = -s / at(j, j);
    }

    double s = 0.0;
    for (int j = pos; j < k; ++j) {
        const double rj = row[static_cast<std::size_t>(j)];
        s += rj * rj;
    }
    const double sc = res.col_scale[static_cast<std::size_t>(idx)];
    return s / (sc * sc);
}

inline double xtx_inv_diag(const double* A, const LstsqResult& res,
                           const int* perm, int idx)
{
    return xtx_inv_diag_as<Layout::RowMajor>(A, res, perm, idx);
}

inline double xtx_inv_diag_colmajor(const double* A, const LstsqResult& res,
                                    const int* perm, int idx)
{
    return xtx_inv_diag_as<Layout::ColMajor>(A, res, perm, idx);
}

}  // namespace sqt::qr
