#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/garch_fit.hpp"

#include "sqt/garch.hpp"
#include "sqt/numerics.hpp"
#include "sqt/omp_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sqt {

namespace {

constexpr double kMinSigma2 = 1e-12;
constexpr double kPi        = 3.14159265358979323846;
constexpr double kPenalty   = 1.0e6;

// Sufficient decrease along the projection arc, as a fraction of the
// decrease the first-order model predicts.
constexpr double kArmijo = 1e-4;
// Halvings of the step before the line search gives up: 2^-60 of a Newton
// step is far below the rounding of any parameter.
constexpr int kMaxHalvings = 60;
// Upper limit of the epsilon in the epsilon-active set.
constexpr double kActiveEps = 1e-6;
// Shifts tried on an indefinite Hessian, each ten times the last.
constexpr int kMaxShifts = 40;

struct Point {
    double x[3];
    double f;
    double g[3];
    double h[9];
};

bool evaluate(const double* resid_sq, std::size_t n, Point& p) {
    p.f = garch11_neg_loglik_grad_hess(resid_sq, n, p.x[0], p.x[1], p.x[2], p.g, p.h);
    return numerics::is_finite(p.f) && numerics::is_finite(p.g[0]) &&
           numerics::is_finite(p.g[1]) && numerics::is_finite(p.g[2]);
}

double project(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

// In-place Cholesky factor of the k x k row-major matrix `a` (k <= 3); the
// lower triangle holds L on success. False when `a` is not positive definite.
bool cholesky(double* a, int k) {
    for (int j = 0; j < k; ++j) {
        double d = a[j * k + j];
        for (int m = 0; m < j; ++m) d -= a[j * k + m] * a[j * k + m];
        if (!(d > 0.0) || !numerics::is_finite(d)) return false;
        const double ljj = std::sqrt(d);
        a[j * k + j] = ljj;
        for (int i = j + 1; i < k; ++i) {
            double s = a[i * k + j];
            for (int m = 0; m < j; ++m) s -= a[i * k + m] * a[j * k + m];
            a[i * k + j] = s / ljj;
        }
    }
    return true;
}

// Solves L L^T y = b in place for the factor cholesky() left in `l`.
void cholesky_solve(const double* l, int k, double* b) {
    for (int i = 0; i < k; ++i) {
        double s = b[i];
        for (int m = 0; m < i; ++m) s -= l[i * k + m] * b[m];
        b[i] = s / l[i * k + i];
    }
    for (int i = k - 1; i >= 0; --i) {
        double s = b[i];
        for (int m = i + 1; m < k; ++m) s -= l[m * k + i] * b[m];
        b[i] = s / l[i * k + i];
    }
}

struct StartResult {
    Point            point;
    Garch11FitStatus status = Garch11FitStatus::line_search;
    Garch11FitStop   stop   = Garch11FitStop::none;
    int              nit    = 0;
    int              nfev   = 0;
};

// Projected Newton from `start`, which has been evaluated and lies in the
// box, for at most `maxiter` iterations.
StartResult newton_from(
    const double* resid_sq, std::size_t n, const Point& start,
    const double lower[3], const double upper[3],
    double ftol, double gtol, int maxiter)
{
    StartResult out;
    Point& cur = out.point;
    cur = start;

    for (;;) {
        // The projected gradient: a component pushing out of the box at a
        // bound is zero, since the parameter cannot move that way.
        double pg_max = 0.0;
        for (int i = 0; i < 3; ++i) {
            const double gi = cur.g[i];
            const bool blocked = (cur.x[i] <= lower[i] && gi > 0.0) ||
                                 (cur.x[i] >= upper[i] && gi < 0.0);
            const double a = blocked ? 0.0 : std::abs(gi);
            if (a > pg_max) pg_max = a;
        }
        if (pg_max <= gtol) {
            out.status = Garch11FitStatus::converged;
            out.stop   = Garch11FitStop::gradient;
            return out;
        }
        if (out.nit >= maxiter) {
            out.status = Garch11FitStatus::iteration_limit;
            return out;
        }

        // Epsilon-active set.
        double w2 = 0.0;
        for (int i = 0; i < 3; ++i) {
            const double d = cur.x[i] - project(cur.x[i] - cur.g[i], lower[i], upper[i]);
            w2 += d * d;
        }
        const double w   = std::sqrt(w2);
        const double eps = (w < kActiveEps) ? w : kActiveEps;
        bool active[3];
        int  free_idx[3];
        int  k = 0;
        for (int i = 0; i < 3; ++i) {
            active[i] = (cur.x[i] <= lower[i] + eps && cur.g[i] > 0.0) ||
                        (cur.x[i] >= upper[i] - eps && cur.g[i] < 0.0);
            if (!active[i]) free_idx[k++] = i;
        }

        double diag_scale = 0.0;
        for (int i = 0; i < 3; ++i) {
            const double a = std::abs(cur.h[i * 4]);
            if (a > diag_scale) diag_scale = a;
        }
        if (!(diag_scale > 0.0)) diag_scale = 1.0;

        // Newton step on the free block, shifted toward the gradient until
        // the reduced Hessian factors.
        double d[3] = {0.0, 0.0, 0.0};
        bool   exact_newton = true;
        if (k > 0) {
            double red[9];
            double shift = 0.0;
            bool   factored = false;
            for (int attempt = 0; attempt <= kMaxShifts; ++attempt) {
                for (int r = 0; r < k; ++r)
                    for (int c = 0; c < k; ++c)
                        red[r * k + c] = cur.h[free_idx[r] * 3 + free_idx[c]];
                for (int r = 0; r < k; ++r) red[r * k + r] += shift;
                if (cholesky(red, k)) {
                    factored = true;
                    break;
                }
                shift = (shift > 0.0) ? shift * 10.0 : 1e-8 * diag_scale;
                exact_newton = false;
            }
            double rhs[3];
            for (int r = 0; r < k; ++r) rhs[r] = -cur.g[free_idx[r]];
            if (factored) {
                cholesky_solve(red, k, rhs);
            } else {
                for (int r = 0; r < k; ++r) rhs[r] /= diag_scale;
            }
            for (int r = 0; r < k; ++r) d[free_idx[r]] = rhs[r];
        }
        for (int i = 0; i < 3; ++i) {
            if (!active[i]) continue;
            const double hii = cur.h[i * 4];
            d[i] = -cur.g[i] / ((hii > 0.0) ? hii : diag_scale);
        }

        // With the free block's Hessian positive definite and every active
        // parameter already on its bound, half the Newton decrement on the
        // free block, -g_F.d_F / 2, is what the quadratic model says is left
        // to gain. Below ftol relative to f, the remaining reduction is
        // under what rounding of f lets a line search verify.
        bool pinned = true;
        for (int i = 0; i < 3; ++i)
            if (active[i] && cur.x[i] != lower[i] && cur.x[i] != upper[i]) pinned = false;
        if (exact_newton && pinned) {
            double decrement = 0.0;
            for (int i = 0; i < 3; ++i)
                if (!active[i]) decrement -= cur.g[i] * d[i];
            double scale = std::abs(cur.f);
            if (scale < 1.0) scale = 1.0;
            if (0.5 * decrement <= ftol * scale) {
                out.status = Garch11FitStatus::converged;
                out.stop   = Garch11FitStop::rel_reduction;
                return out;
            }
        }

        // Armijo backtracking along the projection arc x(t) = P(x + t d).
        Point trial;
        bool  accepted = false;
        int   halvings = 0;
        double t = 1.0;
        for (; halvings <= kMaxHalvings; ++halvings, t *= 0.5) {
            bool moved = false;
            for (int i = 0; i < 3; ++i) {
                trial.x[i] = project(cur.x[i] + t * d[i], lower[i], upper[i]);
                if (trial.x[i] != cur.x[i]) moved = true;
            }
            if (!moved) break;
            double predicted = 0.0;
            for (int i = 0; i < 3; ++i) {
                if (active[i])
                    predicted += cur.g[i] * (cur.x[i] - trial.x[i]);
                else
                    predicted -= t * cur.g[i] * d[i];
            }
            ++out.nfev;
            if (evaluate(resid_sq, n, trial) && cur.f - trial.f >= kArmijo * predicted &&
                trial.f < cur.f)
            {
                accepted = true;
                break;
            }
        }
        if (!accepted) {
            out.status = Garch11FitStatus::line_search;
            return out;
        }
        ++out.nit;

        double denom = std::abs(cur.f);
        if (std::abs(trial.f) > denom) denom = std::abs(trial.f);
        if (denom < 1.0) denom = 1.0;
        const double rel = (cur.f - trial.f) / denom;
        cur = trial;
        if (exact_newton && halvings == 0 && rel <= ftol) {
            out.status = Garch11FitStatus::converged;
            out.stop   = Garch11FitStop::rel_reduction;
            return out;
        }
    }
}

// ── L-BFGS-B, version 3.0, for three parameters ────────────────────────────
//
// Byrd, Lu, Nocedal and Zhu (1995) with the subspace step of Morales and
// Nocedal (2011): the algorithm of scipy.optimize's L-BFGS-B, step for
// step, so a fit from the same start follows the same path to the same
// local optimum. With three parameters the limited-memory matrix is held
// dense -- theta * I updated by the stored (s, y) pairs, oldest first,
// which is the matrix the compact representation stands for -- and the
// generalized Cauchy point and the subspace minimization are computed from
// it directly. The path is SciPy's to rounding, not to the bit: measured
// on GARCH-shaped samples, the optima agree to about 1e-8 in the parameters.

// Bound codes, as L-BFGS-B's nbd: 0 none, 1 lower only, 2 both, 3 upper only.
struct Box {
    double l[3];
    double u[3];
    int    nbd[3];
};

constexpr int    kMemory   = 10;    // SciPy's maxcor default
constexpr int    kMaxLs    = 20;    // SciPy's maxls default
constexpr double kEpsMch   = std::numeric_limits<double>::epsilon();
constexpr double kLsFtol   = 1e-3;  // dcsrch's sufficient decrease
constexpr double kLsGtol   = 0.9;   // dcsrch's curvature condition
constexpr double kLsXtol   = 0.1;
constexpr double kBigStep  = 1e10;

struct Memory {
    double s[kMemory][3];
    double y[kMemory][3];
    int    col   = 0;
    int    head  = 0;
    double theta = 1.0;

    void reset() {
        col   = 0;
        head  = 0;
        theta = 1.0;
    }

    void push(const double sv[3], const double yv[3], double th) {
        int slot;
        if (col < kMemory) {
            slot = (head + col) % kMemory;
            ++col;
        } else {
            slot = head;
            head = (head + 1) % kMemory;
        }
        for (int i = 0; i < 3; ++i) {
            s[slot][i] = sv[i];
            y[slot][i] = yv[i];
        }
        theta = th;
    }

    // B = theta * I, then a BFGS update by each stored pair, oldest first.
    void dense(double b[9]) const {
        for (int i = 0; i < 9; ++i) b[i] = 0.0;
        b[0] = b[4] = b[8] = theta;
        for (int k = 0; k < col; ++k) {
            const int     slot = (head + k) % kMemory;
            const double* sv   = s[slot];
            const double* yv   = y[slot];
            double bs[3];
            for (int i = 0; i < 3; ++i)
                bs[i] = b[i * 3] * sv[0] + b[i * 3 + 1] * sv[1] + b[i * 3 + 2] * sv[2];
            const double sbs = sv[0] * bs[0] + sv[1] * bs[1] + sv[2] * bs[2];
            const double ys  = yv[0] * sv[0] + yv[1] * sv[1] + yv[2] * sv[2];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    b[i * 3 + j] += yv[i] * yv[j] / ys - bs[i] * bs[j] / sbs;
        }
    }
};

double dot3(const double a[3], const double b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

void matvec3(const double m[9], const double v[3], double out[3]) {
    for (int i = 0; i < 3; ++i)
        out[i] = m[i * 3] * v[0] + m[i * 3 + 1] * v[1] + m[i * 3 + 2] * v[2];
}

// The infinity norm of the projected gradient, as L-BFGS-B's projgr.
double projected_gradient_norm(const Box& box, const double x[3], const double g[3]) {
    double norm = 0.0;
    for (int i = 0; i < 3; ++i) {
        double gi = g[i];
        if (box.nbd[i] != 0) {
            if (gi < 0.0) {
                if (box.nbd[i] >= 2) {
                    const double lim = x[i] - box.u[i];
                    if (lim > gi) gi = lim;
                }
            } else {
                if (box.nbd[i] <= 2) {
                    const double lim = x[i] - box.l[i];
                    if (lim < gi) gi = lim;
                }
            }
        }
        const double a = std::abs(gi);
        if (a > norm) norm = a;
    }
    return norm;
}

// The generalized Cauchy point: the first local minimizer of the quadratic
// model f + g'(z - x) + (z - x)'B(z - x)/2 along the projected steepest
// descent path P(x - t g). `iwhere` follows L-BFGS-B: 0 free with both or
// one bound, -1 unbounded, -3 free with a zero gradient, 1 at its lower
// bound, 2 at its upper.
void cauchy_point(const Box& box, const double x[3], const double g[3], const double b[9],
                  double xcp[3], int iwhere[3])
{
    double d[3];
    double tbreak[3];
    int    order[3];
    int    nbreak = 0;
    bool   bounded = true;
    for (int i = 0; i < 3; ++i) {
        const double neggi = -g[i];
        double tl = 0.0, tu = 0.0;
        if (iwhere[i] != 3 && iwhere[i] != -1) {
            if (box.nbd[i] <= 2) tl = x[i] - box.l[i];
            if (box.nbd[i] >= 2) tu = box.u[i] - x[i];
            const bool at_lower = box.nbd[i] <= 2 && tl <= 0.0;
            const bool at_upper = box.nbd[i] >= 2 && tu <= 0.0;
            iwhere[i] = 0;
            if (at_lower) {
                if (neggi <= 0.0) iwhere[i] = 1;
            } else if (at_upper) {
                if (neggi >= 0.0) iwhere[i] = 2;
            } else {
                if (std::abs(neggi) <= 0.0) iwhere[i] = -3;
            }
        }
        if (iwhere[i] != 0 && iwhere[i] != -1) {
            d[i] = 0.0;
        } else {
            d[i] = neggi;
            if (box.nbd[i] <= 2 && box.nbd[i] != 0 && neggi < 0.0) {
                tbreak[i] = tl / (-neggi);
                order[nbreak++] = i;
            } else if (box.nbd[i] >= 2 && neggi > 0.0) {
                tbreak[i] = tu / neggi;
                order[nbreak++] = i;
            } else if (std::abs(neggi) > 0.0) {
                bounded = false;
            }
        }
    }
    for (int i = 0; i < 3; ++i) xcp[i] = x[i];
    if (d[0] == 0.0 && d[1] == 0.0 && d[2] == 0.0) return;

    // Breakpoints in increasing order (insertion sort; ties keep index order).
    for (int a = 1; a < nbreak; ++a) {
        const int key = order[a];
        int       c   = a - 1;
        while (c >= 0 && tbreak[order[c]] > tbreak[key]) {
            order[c + 1] = order[c];
            --c;
        }
        order[c + 1] = key;
    }

    // z is the model's displacement from x at the start of each segment.
    double z[3] = {0.0, 0.0, 0.0};
    double bd[3];
    matvec3(b, d, bd);
    double f1 = -dot3(d, d);
    double f2 = dot3(d, bd);
    const double f2_org = f2;
    double dtm  = -f1 / f2;
    double tsum = 0.0;
    double tj   = 0.0;
    for (int k = 0; k < nbreak; ++k) {
        const int    ibp = order[k];
        const double tj0 = tj;
        tj = tbreak[ibp];
        const double dt = tj - tj0;
        if (dtm < dt) break;
        tsum += dt;
        const double dibp = d[ibp];
        d[ibp] = 0.0;
        double zibp;
        if (dibp > 0.0) {
            zibp     = box.u[ibp] - x[ibp];
            xcp[ibp] = box.u[ibp];
            iwhere[ibp] = 2;
        } else {
            zibp     = box.l[ibp] - x[ibp];
            xcp[ibp] = box.l[ibp];
            iwhere[ibp] = 1;
        }
        const int nleft = nbreak - k - 1;
        if (nleft == 0 && nbreak == 3) {
            // Every parameter is on a bound: xcp is complete.
            return;
        }
        // The model's slope and curvature on the next segment.
        for (int i = 0; i < 3; ++i) z[i] = (d[i] != 0.0) ? tsum * d[i] : z[i];
        z[ibp] = zibp;
        matvec3(b, d, bd);
        f1 = -dot3(d, d) + dot3(z, bd);
        f2 = dot3(d, bd);
        if (f2 < kEpsMch * f2_org) f2 = kEpsMch * f2_org;
        if (nleft > 0) {
            dtm = -f1 / f2;
        } else if (bounded) {
            dtm = 0.0;
        } else {
            dtm = -f1 / f2;
        }
        if (nleft == 0) break;
    }
    if (dtm <= 0.0) dtm = 0.0;
    tsum += dtm;
    for (int i = 0; i < 3; ++i) xcp[i] += tsum * d[i];
}

// Minimizes the model over the parameters free at the Cauchy point and
// moves `z` (the Cauchy point on entry) toward that minimizer, as
// L-BFGS-B 3.0's subsm: the projected Newton point when it is a descent
// direction from x, otherwise the Newton step truncated at the first bound.
// False when the free block of B does not factor.
bool subspace_step(const Box& box, const double x[3], const double g[3], const double b[9],
                   const int iwhere[3], double z[3])
{
    int idx[3];
    int k = 0;
    for (int i = 0; i < 3; ++i)
        if (iwhere[i] <= 0) idx[k++] = i;
    if (k == 0) return true;

    // Reduced gradient of the model at z: -(g + B(z - x)) on the free set.
    double dz[3], bdz[3];
    for (int i = 0; i < 3; ++i) dz[i] = z[i] - x[i];
    matvec3(b, dz, bdz);
    double rhs[3];
    double red[9];
    for (int r = 0; r < k; ++r) {
        rhs[r] = -(g[idx[r]] + bdz[idx[r]]);
        for (int c = 0; c < k; ++c) red[r * k + c] = b[idx[r] * 3 + idx[c]];
    }
    if (!cholesky(red, k)) return false;
    cholesky_solve(red, k, rhs);  // rhs is now the Newton step on the free set

    double xp[3] = {z[0], z[1], z[2]};
    bool hit = false;
    for (int r = 0; r < k; ++r) {
        const int    i  = idx[r];
        const double xk = z[i] + rhs[r];
        if (box.nbd[i] == 1) {
            z[i] = (xk < box.l[i]) ? box.l[i] : xk;
            if (z[i] == box.l[i]) hit = true;
        } else if (box.nbd[i] == 2) {
            double v = (xk < box.l[i]) ? box.l[i] : xk;
            v = (v > box.u[i]) ? box.u[i] : v;
            z[i] = v;
            if (z[i] == box.l[i] || z[i] == box.u[i]) hit = true;
        } else if (box.nbd[i] == 3) {
            z[i] = (xk > box.u[i]) ? box.u[i] : xk;
            if (z[i] == box.u[i]) hit = true;
        } else {
            z[i] = xk;
        }
    }
    if (!hit) return true;

    double slope = 0.0;
    for (int i = 0; i < 3; ++i) slope += (z[i] - x[i]) * g[i];
    if (slope <= 0.0) return true;

    // The projected point is not downhill from x: step from the Cauchy
    // point along the Newton direction only as far as the first bound.
    for (int i = 0; i < 3; ++i) z[i] = xp[i];
    double alpha = 1.0;
    double temp1 = alpha;
    int    ibd   = -1;
    for (int r = 0; r < k; ++r) {
        const int    i  = idx[r];
        const double dk = rhs[r];
        if (box.nbd[i] != 0) {
            if (dk < 0.0 && box.nbd[i] <= 2) {
                const double temp2 = box.l[i] - z[i];
                if (temp2 >= 0.0)
                    temp1 = 0.0;
                else if (dk * alpha < temp2)
                    temp1 = temp2 / dk;
            } else if (dk > 0.0 && box.nbd[i] >= 2) {
                const double temp2 = box.u[i] - z[i];
                if (temp2 <= 0.0)
                    temp1 = 0.0;
                else if (dk * alpha > temp2)
                    temp1 = temp2 / dk;
            }
            if (temp1 < alpha) {
                alpha = temp1;
                ibd   = r;
            }
        }
    }
    if (alpha < 1.0 && ibd >= 0) {
        const double dk = rhs[ibd];
        const int    i  = idx[ibd];
        if (dk > 0.0) {
            z[i] = box.u[i];
            rhs[ibd] = 0.0;
        } else if (dk < 0.0) {
            z[i] = box.l[i];
            rhs[ibd] = 0.0;
        }
    }
    for (int r = 0; r < k; ++r) z[idx[r]] += alpha * rhs[r];
    return true;
}

// MINPACK-2's dcstep: the safeguarded cubic/quadratic step of the
// More-Thuente line search, updating the interval of uncertainty.
void dcstep(double& stx, double& fx, double& dx, double& sty, double& fy, double& dy,
            double& stp, double fp, double dp, bool& brackt, double stpmin, double stpmax)
{
    const double sgnd = dp * (dx / std::abs(dx));
    double stpf;
    if (fp > fx) {
        const double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        double s = std::abs(theta);
        if (std::abs(dx) > s) s = std::abs(dx);
        if (std::abs(dp) > s) s = std::abs(dp);
        double gamma = s * std::sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s));
        if (stp < stx) gamma = -gamma;
        const double p = (gamma - dx) + theta;
        const double q = ((gamma - dx) + gamma) + dp;
        const double r = p / q;
        const double stpc = stx + r * (stp - stx);
        const double stpq = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2.0) * (stp - stx);
        if (std::abs(stpc - stx) < std::abs(stpq - stx))
            stpf = stpc;
        else
            stpf = stpc + (stpq - stpc) / 2.0;
        brackt = true;
    } else if (sgnd < 0.0) {
        const double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        double s = std::abs(theta);
        if (std::abs(dx) > s) s = std::abs(dx);
        if (std::abs(dp) > s) s = std::abs(dp);
        double gamma = s * std::sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s));
        if (stp > stx) gamma = -gamma;
        const double p = (gamma - dp) + theta;
        const double q = ((gamma - dp) + gamma) + dx;
        const double r = p / q;
        const double stpc = stp + r * (stx - stp);
        const double stpq = stp + (dp / (dp - dx)) * (stx - stp);
        if (std::abs(stpc - stp) > std::abs(stpq - stp))
            stpf = stpc;
        else
            stpf = stpq;
        brackt = true;
    } else if (std::abs(dp) < std::abs(dx)) {
        const double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        double s = std::abs(theta);
        if (std::abs(dx) > s) s = std::abs(dx);
        if (std::abs(dp) > s) s = std::abs(dp);
        double disc = (theta / s) * (theta / s) - (dx / s) * (dp / s);
        if (disc < 0.0) disc = 0.0;
        double gamma = s * std::sqrt(disc);
        if (stp > stx) gamma = -gamma;
        const double p = (gamma - dp) + theta;
        const double q = (gamma + (dx - dp)) + gamma;
        const double r = p / q;
        double stpc;
        if (r < 0.0 && gamma != 0.0)
            stpc = stp + r * (stx - stp);
        else if (stp > stx)
            stpc = stpmax;
        else
            stpc = stpmin;
        const double stpq = stp + (dp / (dp - dx)) * (stx - stp);
        if (brackt) {
            if (std::abs(stpc - stp) < std::abs(stpq - stp))
                stpf = stpc;
            else
                stpf = stpq;
            const double lim = stp + 0.66 * (sty - stp);
            if (stp > stx) {
                if (lim < stpf) stpf = lim;
            } else {
                if (lim > stpf) stpf = lim;
            }
        } else {
            if (std::abs(stpc - stp) > std::abs(stpq - stp))
                stpf = stpc;
            else
                stpf = stpq;
            if (stpf > stpmax) stpf = stpmax;
            if (stpf < stpmin) stpf = stpmin;
        }
    } else {
        if (brackt) {
            const double theta = 3.0 * (fp - fy) / (sty - stp) + dy + dp;
            double s = std::abs(theta);
            if (std::abs(dy) > s) s = std::abs(dy);
            if (std::abs(dp) > s) s = std::abs(dp);
            double gamma = s * std::sqrt((theta / s) * (theta / s) - (dy / s) * (dp / s));
            if (stp > sty) gamma = -gamma;
            const double p = (gamma - dp) + theta;
            const double q = ((gamma - dp) + gamma) + dy;
            const double r = p / q;
            stpf = stp + r * (sty - stp);
        } else if (stp > stx) {
            stpf = stpmax;
        } else {
            stpf = stpmin;
        }
    }

    if (fp > fx) {
        sty = stp;
        fy  = fp;
        dy  = dp;
    } else {
        if (sgnd < 0.0) {
            sty = stx;
            fy  = fx;
            dy  = dx;
        }
        stx = stp;
        fx  = fp;
        dx  = dp;
    }
    stp = stpf;
}

// MINPACK-2's dcsrch: a line search for a step satisfying the strong Wolfe
// conditions. start() takes the initial step; each next() takes f and its
// directional derivative at the current step and either asks for another
// evaluation (returns true, stp updated) or stops (false).
struct LineSearch {
    double stp = 0.0;
    bool   brackt = false;
    int    stage  = 1;
    double ginit = 0.0, gtest = 0.0, finit = 0.0;
    double width = 0.0, width1 = 0.0;
    double stx = 0.0, fx = 0.0, gx = 0.0;
    double sty = 0.0, fy = 0.0, gy = 0.0;
    double stmin = 0.0, stmax = 0.0;
    double stpmin = 0.0, stpmax = 0.0;

    void start(double f, double g, double step, double step_max) {
        stp    = step;
        stpmin = 0.0;
        stpmax = step_max;
        brackt = false;
        stage  = 1;
        finit  = f;
        ginit  = g;
        gtest  = kLsFtol * ginit;
        width  = stpmax - stpmin;
        width1 = width / 0.5;
        stx = 0.0;
        fx  = finit;
        gx  = ginit;
        sty = 0.0;
        fy  = finit;
        gy  = ginit;
        stmin = 0.0;
        stmax = stp + 4.0 * stp;
    }

    bool next(double f, double g) {
        const double ftest = finit + stp * gtest;
        if (stage == 1 && f <= ftest && g >= 0.0) stage = 2;

        bool stop = false;
        if (brackt && (stp <= stmin || stp >= stmax)) stop = true;
        if (brackt && stmax - stmin <= kLsXtol * stmax) stop = true;
        if (stp == stpmax && f <= ftest && g <= gtest) stop = true;
        if (stp == stpmin && (f > ftest || g >= gtest)) stop = true;
        if (f <= ftest && std::abs(g) <= kLsGtol * (-ginit)) stop = true;
        if (stop) return false;

        if (stage == 1 && f <= fx && f > ftest) {
            const double fm  = f - stp * gtest;
            double       fxm = fx - stx * gtest;
            double       fym = fy - sty * gtest;
            const double gm  = g - gtest;
            double       gxm = gx - gtest;
            double       gym = gy - gtest;
            dcstep(stx, fxm, gxm, sty, fym, gym, stp, fm, gm, brackt, stmin, stmax);
            fx = fxm + stx * gtest;
            fy = fym + sty * gtest;
            gx = gxm + gtest;
            gy = gym + gtest;
        } else {
            dcstep(stx, fx, gx, sty, fy, gy, stp, f, g, brackt, stmin, stmax);
        }

        if (brackt) {
            if (std::abs(sty - stx) >= 0.66 * width1) stp = stx + 0.5 * (sty - stx);
            width1 = width;
            width  = std::abs(sty - stx);
        }
        if (brackt) {
            stmin = (stx < sty) ? stx : sty;
            stmax = (stx > sty) ? stx : sty;
        } else {
            stmin = stp + 1.1 * (stp - stx);
            stmax = stp + 4.0 * (stp - stx);
        }
        if (stp < stpmin) stp = stpmin;
        if (stp > stpmax) stp = stpmax;
        if ((brackt && (stp <= stmin || stp >= stmax)) ||
            (brackt && stmax - stmin <= kLsXtol * stmax))
            stp = stx;
        return true;
    }
};

enum class LbfgsbStop { gradient, rel_reduction, iteration_limit, abnormal };

struct LbfgsbResult {
    double     x[3];
    double     f;
    double     g[3];
    LbfgsbStop stop = LbfgsbStop::abnormal;
    int        nit  = 0;
    int        nfev = 0;
};

bool evaluate_fg(const double* resid_sq, std::size_t n, const double x[3], double& f,
                 double g[3]) {
    f = garch11_neg_loglik_grad(resid_sq, n, x[0], x[1], x[2], true, g);
    return numerics::is_finite(f) && numerics::is_finite(g[0]) &&
           numerics::is_finite(g[1]) && numerics::is_finite(g[2]);
}

LbfgsbResult lbfgsb_from(const double* resid_sq, std::size_t n, const double x0[3],
                         const Box& box, double ftol, double gtol, int maxiter)
{
    LbfgsbResult out;
    double* x = out.x;
    double* g = out.g;
    double& f = out.f;
    int iwhere[3];
    for (int i = 0; i < 3; ++i) {
        double v = x0[i];
        if (box.nbd[i] > 0 && box.nbd[i] <= 2 && v < box.l[i]) v = box.l[i];
        if (box.nbd[i] >= 2 && v > box.u[i]) v = box.u[i];
        x[i] = v;
        iwhere[i] = (box.nbd[i] == 0) ? -1 : 0;
    }
    bool boxed = true;
    for (int i = 0; i < 3; ++i)
        if (box.nbd[i] != 2) boxed = false;

    ++out.nfev;
    if (!evaluate_fg(resid_sq, n, x, f, g)) return out;
    if (projected_gradient_norm(box, x, g) <= gtol) {
        out.stop = LbfgsbStop::gradient;
        return out;
    }

    Memory mem;
    int    iter = 0;  // L-BFGS-B's own count, which a failed line search also advances
    for (;;) {
        double b[9];
        mem.dense(b);
        double z[3];
        cauchy_point(box, x, g, b, z, iwhere);
        if (mem.col > 0 && !subspace_step(box, x, g, b, iwhere, z)) {
            mem.reset();
            continue;
        }

        double d[3];
        for (int i = 0; i < 3; ++i) d[i] = z[i] - x[i];

        // lnsrlb: the largest feasible step and the first trial step.
        const double dnorm = std::sqrt(dot3(d, d));
        double stpmx = kBigStep;
        if (iter == 0) {
            stpmx = 1.0;
        } else {
            for (int i = 0; i < 3; ++i) {
                const double a1 = d[i];
                if (box.nbd[i] == 0) continue;
                if (a1 < 0.0 && box.nbd[i] <= 2) {
                    const double a2 = box.l[i] - x[i];
                    if (a2 >= 0.0)
                        stpmx = 0.0;
                    else if (a1 * stpmx < a2)
                        stpmx = a2 / a1;
                } else if (a1 > 0.0 && box.nbd[i] >= 2) {
                    const double a2 = box.u[i] - x[i];
                    if (a2 <= 0.0)
                        stpmx = 0.0;
                    else if (a1 * stpmx > a2)
                        stpmx = a2 / a1;
                }
            }
        }
        double stp = 1.0;
        if (iter == 0 && !boxed) stp = (1.0 / dnorm < stpmx) ? 1.0 / dnorm : stpmx;

        double t[3] = {x[0], x[1], x[2]};
        double r[3] = {g[0], g[1], g[2]};
        const double fold   = f;
        const double gdold  = dot3(g, d);
        bool         failed = !(gdold < 0.0);
        double       gd     = gdold;
        if (!failed) {
            LineSearch ls;
            ls.start(f, gdold, stp, stpmx);
            int ifun = 0;
            for (;;) {
                // Evaluate at the current trial step.
                ++ifun;
                if (ifun - 1 >= kMaxLs) {
                    failed = true;
                    break;
                }
                stp = ls.stp;
                if (stp == 1.0) {
                    for (int i = 0; i < 3; ++i) x[i] = z[i];
                } else {
                    for (int i = 0; i < 3; ++i) x[i] = stp * d[i] + t[i];
                }
                ++out.nfev;
                if (!evaluate_fg(resid_sq, n, x, f, g)) {
                    // A step into a region the objective cannot be computed
                    // in is treated as no decrease there.
                    f = std::numeric_limits<double>::infinity();
                    for (int i = 0; i < 3; ++i) g[i] = 0.0;
                }
                gd = dot3(g, d);
                if (!ls.next(f, gd)) break;
            }
            if (!numerics::is_finite(f)) failed = true;
        }
        if (failed) {
            for (int i = 0; i < 3; ++i) {
                x[i] = t[i];
                g[i] = r[i];
            }
            f = fold;
            if (mem.col == 0) {
                out.stop = LbfgsbStop::abnormal;
                return out;
            }
            mem.reset();
            continue;
        }

        ++iter;
        ++out.nit;
        if (out.nit >= maxiter) {
            out.stop = LbfgsbStop::iteration_limit;
            return out;
        }
        if (projected_gradient_norm(box, x, g) <= gtol) {
            out.stop = LbfgsbStop::gradient;
            return out;
        }
        double ddum = std::abs(fold);
        if (std::abs(f) > ddum) ddum = std::abs(f);
        if (ddum < 1.0) ddum = 1.0;
        if (fold - f <= ftol * ddum) {
            out.stop = LbfgsbStop::rel_reduction;
            return out;
        }

        // The update: s = stp * d, y = g - r.
        double yv[3], sv[3];
        for (int i = 0; i < 3; ++i) yv[i] = g[i] - r[i];
        const double rr = dot3(yv, yv);
        double dr, dd;
        if (stp == 1.0) {
            dr = gd - gdold;
            dd = -gdold;
            for (int i = 0; i < 3; ++i) sv[i] = d[i];
        } else {
            dr = (gd - gdold) * stp;
            for (int i = 0; i < 3; ++i) sv[i] = stp * d[i];
            dd = -gdold * stp;
        }
        if (dr <= kEpsMch * dd) continue;  // skip the update
        mem.push(sv, yv, rr / dr);
    }
}

}  // namespace

double garch11_neg_loglik_grad_hess(
    const double* resid_sq,
    std::size_t   n,
    double        omega,
    double        alpha,
    double        beta,
    double        grad[3],
    double        hess[9])
{
    for (int i = 0; i < 3; ++i) grad[i] = 0.0;
    for (int i = 0; i < 9; ++i) hess[i] = 0.0;
    if (n == 0) return 0.0;

    const double log_2pi = std::log(2.0 * kPi);

    const double mean = std::accumulate(resid_sq, resid_sq + n, 0.0) / static_cast<double>(n);
    double sigma2_prev = (mean < kMinSigma2) ? kMinSigma2 : mean;
    // First derivatives of sigma2 in (omega, alpha, beta), and the second
    // derivatives that involve beta -- the others are identically zero.
    double g_omega = 0.0, g_alpha = 0.0, g_beta = 0.0;
    double h_ob = 0.0, h_ab = 0.0, h_bb = 0.0;

    double nll = 0.0, grad_omega = 0.0, grad_alpha = 0.0, grad_beta = 0.0;
    double H_oo = 0.0, H_oa = 0.0, H_ob = 0.0, H_aa = 0.0, H_ab = 0.0, H_bb = 0.0;

    for (std::size_t t = 0; t < n; ++t) {
        if (t > 0) {
            const double raw_s2 = omega + alpha * resid_sq[t - 1] + beta * sigma2_prev;
            if (raw_s2 < kMinSigma2) {
                g_omega = 0.0;
                g_alpha = 0.0;
                g_beta  = 0.0;
                h_ob = 0.0;
                h_ab = 0.0;
                h_bb = 0.0;
                sigma2_prev = kMinSigma2;
            } else {
                // Second derivatives first: they read the previous step's
                // first derivatives.
                h_ob = beta * h_ob + g_omega;
                h_ab = beta * h_ab + g_alpha;
                h_bb = beta * h_bb + 2.0 * g_beta;
                const double new_g_omega = 1.0 + beta * g_omega;
                const double new_g_alpha = resid_sq[t - 1] + beta * g_alpha;
                const double new_g_beta  = sigma2_prev + beta * g_beta;
                g_omega = new_g_omega;
                g_alpha = new_g_alpha;
                g_beta  = new_g_beta;
                sigma2_prev = raw_s2;
            }
        }
        const double inv_s2 = 1.0 / sigma2_prev;
        nll += log_2pi + std::log(sigma2_prev) + resid_sq[t] * inv_s2;
        // The cost log(s) + r/s: first derivative 1/s - r/s^2, second
        // 2r/s^3 - 1/s^2.
        const double dcost  = inv_s2 - resid_sq[t] * inv_s2 * inv_s2;
        const double d2cost = 2.0 * resid_sq[t] * inv_s2 * inv_s2 * inv_s2 - inv_s2 * inv_s2;
        grad_omega += dcost * g_omega;
        grad_alpha += dcost * g_alpha;
        grad_beta  += dcost * g_beta;
        H_oo += d2cost * g_omega * g_omega;
        H_oa += d2cost * g_omega * g_alpha;
        H_ob += d2cost * g_omega * g_beta + dcost * h_ob;
        H_aa += d2cost * g_alpha * g_alpha;
        H_ab += d2cost * g_alpha * g_beta + dcost * h_ab;
        H_bb += d2cost * g_beta * g_beta + dcost * h_bb;
    }

    nll *= 0.5;
    grad_omega *= 0.5;
    grad_alpha *= 0.5;
    grad_beta  *= 0.5;
    H_oo *= 0.5;
    H_oa *= 0.5;
    H_ob *= 0.5;
    H_aa *= 0.5;
    H_ab *= 0.5;
    H_bb *= 0.5;

    const double persistence = alpha + beta;
    if (persistence >= 1.0) {
        const double d = persistence - 1.0;
        nll += kPenalty * d * d;
        const double dpenalty = 2.0 * kPenalty * d;
        grad_alpha += dpenalty;
        grad_beta  += dpenalty;
        H_aa += 2.0 * kPenalty;
        H_ab += 2.0 * kPenalty;
        H_bb += 2.0 * kPenalty;
    }

    grad[0] = grad_omega;
    grad[1] = grad_alpha;
    grad[2] = grad_beta;
    hess[0] = H_oo; hess[1] = H_oa; hess[2] = H_ob;
    hess[3] = H_oa; hess[4] = H_aa; hess[5] = H_ab;
    hess[6] = H_ob; hess[7] = H_ab; hess[8] = H_bb;
    return nll;
}

namespace {

// One start's fit and the evaluations it took.
struct StartFit {
    StartResult result;
    int         nfev = 0;
};

StartFit fit_from_start(const double* resid_sq, std::size_t n, const double x0[3],
                        const Box& box, const double lower[3], const double upper[3],
                        double ftol, double gtol, int maxiter)
{
    // L-BFGS-B from the start, then Newton from where it stopped: the
    // first takes the path SciPy's takes, so it ends at the optimum
    // SciPy's ends at; the second converges there to rounding.
    StartFit out;
    const LbfgsbResult lb = lbfgsb_from(resid_sq, n, x0, box, ftol, gtol, maxiter);
    out.nfev += lb.nfev;
    StartResult& r = out.result;
    r.nit = lb.nit;
    for (int i = 0; i < 3; ++i) r.point.x[i] = lb.x[i];
    if (lb.stop == LbfgsbStop::iteration_limit) {
        r.point.f = lb.f;
        for (int i = 0; i < 3; ++i) r.point.g[i] = lb.g[i];
        r.status = Garch11FitStatus::iteration_limit;
    } else {
        ++out.nfev;
        if (!evaluate(resid_sq, n, r.point)) {
            // Nothing to polish from: the objective is not finite here.
            r.status = Garch11FitStatus::line_search;
        } else {
            const StartResult polish = newton_from(
                resid_sq, n, r.point, lower, upper, ftol, gtol, maxiter - lb.nit);
            out.nfev += polish.nfev;
            r.point = polish.point;
            r.nit += polish.nit;
            if (polish.status == Garch11FitStatus::converged) {
                r.status = Garch11FitStatus::converged;
                r.stop   = polish.stop;
            } else if (lb.stop == LbfgsbStop::gradient ||
                       lb.stop == LbfgsbStop::rel_reduction) {
                r.status = Garch11FitStatus::converged;
                r.stop   = (lb.stop == LbfgsbStop::gradient)
                               ? Garch11FitStop::gradient
                               : Garch11FitStop::rel_reduction;
            } else {
                r.status = polish.status;
            }
        }
    }
    return out;
}

}  // namespace

Garch11FitResult garch11_fit(
    const double* resid_sq,
    std::size_t   n,
    const double* starts,
    std::size_t   n_starts,
    const double  lower[3],
    const double  upper[3],
    double        ftol,
    double        gtol,
    int           maxiter)
{
    // Preserve the empty search result (start = -1, no evaluations).
    // OpenMP requires a positive num_threads even for a serialized region.
    if (n_starts == 0) return {};

    Box box;
    for (int i = 0; i < 3; ++i) {
        box.l[i] = lower[i];
        box.u[i] = upper[i];
        const bool has_l = numerics::is_finite(lower[i]);
        const bool has_u = numerics::is_finite(upper[i]);
        box.nbd[i] = has_l ? (has_u ? 2 : 1) : (has_u ? 3 : 0);
    }

    // The starts share nothing they write -- each reads resid_sq and keeps
    // its state on its own stack -- so they run concurrently, one start a
    // task, and the best is chosen afterwards in start order, as a serial
    // loop would choose it. A start's fit is the same doubles on any
    // thread. dynamic, 1 rather than guided: there are only as many tasks
    // as starts, and their lengths differ.
    std::vector<StartFit> fits(n_starts);
#ifdef _OPENMP
    const sqt::omp_policy::parallel_call omp_call(n_starts, n, sqt::omp_policy::cost::garch_fit);
    const int team = static_cast<int>(std::min<std::size_t>(
        n_starts, static_cast<std::size_t>(sqt::omp_policy::max_threads() > 0
                                               ? sqt::omp_policy::max_threads()
                                               : omp_get_max_threads())));
    #pragma omp parallel for schedule(dynamic, 1) if(omp_call.parallel()) num_threads(team)
#endif
    for (std::ptrdiff_t s = 0; s < static_cast<std::ptrdiff_t>(n_starts); ++s) {
        const auto k = static_cast<std::size_t>(s);
        fits[k] = fit_from_start(resid_sq, n, starts + 3 * k, box, lower, upper, ftol,
                                 gtol, maxiter);
    }

    Garch11FitResult best;
    bool have = false;
    for (std::size_t s = 0; s < n_starts; ++s) {
        best.nfev += fits[s].nfev;
        const StartResult& r = fits[s].result;
        // Strictly lower wins, so the earlier start keeps a tie; a start
        // whose objective is not finite never wins over one whose is.
        const bool better = !have || r.point.f < best.fun ||
                            (!numerics::is_finite(best.fun) && numerics::is_finite(r.point.f));
        if (better) {
            have = true;
            for (int i = 0; i < 3; ++i) {
                best.x[i]    = r.point.x[i];
                best.grad[i] = r.point.g[i];
            }
            best.fun    = r.point.f;
            best.status = r.status;
            best.stop   = r.stop;
            best.nit    = r.nit;
            best.start  = static_cast<int>(s);
        }
    }
    return best;
}

}  // namespace sqt
