#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/indicators.hpp"

#include "sqt/numerics.hpp"
#include "sqt/omp_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sqt {

namespace {
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// `keep ? x : 0.0`, without a branch. The result is x's own bits or all-zero
// bits, and all-zero bits are +0.0, the literal the ternary returns, so the
// two agree bit for bit (x = -0.0 and +/-inf included). See the note on the
// Wilder loops below for why the ternary is not written as one.
inline double zero_unless(bool keep, double x) noexcept {
    std::uint64_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    bits &= std::uint64_t{0} - static_cast<std::uint64_t>(keep);
    double r;
    std::memcpy(&r, &bits, sizeof r);
    return r;
}

// std::max(a, b) for doubles, by value: `(a < b) ? b : a`, the same
// expression, so ties and signed zeros resolve as std::max resolves them.
// std::max returns a reference, and nesting it made MSVC store both operands
// to the stack and read the larger back through a pointer on every bar.
inline double max_of(double a, double b) noexcept { return (a < b) ? b : a; }

// std::min(a, b) for doubles, by value: `(b < a) ? b : a`, std::min's own
// expression, for the reason max_of exists. MSVC compiles it to minsd.
inline double min_of(double a, double b) noexcept { return (b < a) ? b : a; }

// Wilder's true range against the previous present close. max_of nests left
// to right, so it returns the first of the largest, as std::max({...}) did.
inline double true_range(double high, double low, double prev_close) noexcept {
    return max_of(max_of(high - low, std::abs(high - prev_close)),
                  std::abs(low - prev_close));
}
}  // namespace

// ── Missing bars in the Wilder recursions ─────────────────────────────────────
//
// RSI, Wilder's ATR and ADX are recursions: every value carries the whole
// history before it. A bar whose inputs are not finite is a MISSING bar, and
// the recursion SKIPS it -- the state is carried across unchanged, the output
// at the missing bar is NaN, and the next present bar is measured against the
// last present one. The result is exactly the indicator of the series with the
// missing bars dropped, reported back at the bars that remain.
//
// The alternatives are both worse. Letting the NaN into the state poisons
// every later value (one NaN in RSI's seed window used to leave the rest of
// the series NaN), and reading it as a zero change fabricates a flat bar (the
// forward pass used to do exactly that, so the answer depended on WHERE the
// gap fell). A windowed indicator can report NaN for the windows holding the
// gap and resume after it; a recursion has no window to wait out.
//
// +/-inf is folded in with NaN here because an infinity entering a Wilder
// state is unrecoverable (inf - inf is NaN on the next smoothing step). The
// library's own entry points refuse an infinity before it gets here; this is
// what a direct kernel caller sees. The Python fallback kernels
// (momentum._rsi_numba, trend._adx_numba, volatility._wilder_atr_kernel)
// implement the same rule, operation for operation.
//
// Three things in these per-bar loops are spelled for MSVC, and none of
// them changes a result bit (CHANGELOG, 2026-10-01). Spelled the obvious
// way, MSVC made wilder_atr_into and adx_into 3 to 4 times slower than the
// same recursions compiled by Numba, and rsi_into up to 1.3 times. In order
// of what each cost:
//
//   * The true range is true_range() above, not std::max({a, b, c}). MSVC's
//     STL sends the initializer-list overload to its vectorised max_element
//     routine, out of line, whose scalar loop branches on every comparison:
//     which of the three candidates is largest changes from bar to bar, so
//     those branches are mispredicted, on top of the call and three doubles
//     stored and read back through memory. This was most of the gap in
//     wilder_atr_into and adx_into. Both spellings return the first of the
//     largest, and a true range is never NaN (it is only computed for a bar
//     whose inputs are all finite).
//   * A select between a price move and zero is written so that MSVC emits
//     no branch: `x > 0.0 ? x : 0.0`, which it compiles to maxsd, or
//     zero_unless() above where the condition involves another value. MSVC
//     compiles `c ? x : 0.0` on doubles to a conditional jump, and on a
//     random walk that jump goes each way about half the time, so it is
//     mispredicted on about every other bar (ADX's directional moves, the
//     RSI loss).
//   * The present-bar test is numerics::is_finite, not std::isfinite, which
//     MSVC compiles to a call into the CRT DLL (see numerics.hpp). About a
//     tenth of the time in wilder_atr_into and adx_into, more of it in
//     rsi_into, which has nothing else per bar to spend it on.


// ── RSI ───────────────────────────────────────────────────────────────────────
//
// Wilder's smoothing: SMA seed over the first `period` changes, then
// exponential smoothing with alpha = 1/period. A change is measured between
// consecutive PRESENT bars (see the note above). Matches the Numba reference
// exactly, including where the gaps fall.

void rsi_into(const double* SQT_RESTRICT prices, std::size_t n, int period,
              double* SQT_RESTRICT out) {
    std::fill(out, out + n, kNaN);

    // period <= 0 would divide by zero below and never reach a seed. Reject
    // up front rather than relying on downstream arithmetic to stay sane.
    if (period <= 0) return;
    // Fewer than period + 1 bars cannot hold period + 1 present ones.
    if (n <= static_cast<std::size_t>(period)) return;

    const auto to_rsi = [](double gain, double loss) -> double {
        if (loss == 0.0) return 100.0;
        const double rs = gain / loss;
        return 100.0 - (100.0 / (1.0 + rs));
    };

    const std::size_t period_sz = static_cast<std::size_t>(period);
    double avg_gain = 0.0, avg_loss = 0.0;
    double prev = 0.0;
    bool have_prev = false;
    std::size_t n_changes = 0;  // changes folded into the averages so far

    for (std::size_t i = 0; i < n; ++i) {
        const double price = prices[i];
        if (!numerics::is_finite(price)) continue;  // a missing bar: state unchanged
        if (!have_prev) {
            prev = price;
            have_prev = true;
            continue;
        }
        const double change = price - prev;
        prev = price;
        // Adding the zero half of the split keeps the seed bit-identical to
        // the former `if (change > 0) gain += change; else loss -= change;`
        // (x + 0.0 == x, and x - c == x + (-c) exactly in IEEE 754).
        // `fall > 0.0 ? fall : 0.0` is `change < 0.0 ? -change : 0.0` for
        // every change that is not NaN, and a change between two finite
        // prices never is; written this way it is a maxsd, not a branch.
        const double fall = -change;
        const double gain = (change > 0.0) ? change : 0.0;
        const double loss = (fall > 0.0) ? fall : 0.0;
        ++n_changes;

        if (n_changes <= period_sz) {
            // Seed: simple mean of the first `period` gains/losses.
            avg_gain += gain;
            avg_loss += loss;
            if (n_changes < period_sz) continue;
            avg_gain /= period;
            avg_loss /= period;
        } else {
            // Wilder's forward pass.
            avg_gain = (avg_gain * (period - 1) + gain) / period;
            avg_loss = (avg_loss * (period - 1) + loss) / period;
        }
        out[i] = to_rsi(avg_gain, avg_loss);
    }
}

std::vector<double> rsi(const double* prices, std::size_t n, int period) {
    std::vector<double> result(n);
    rsi_into(prices, n, period, result.data());
    return result;
}


// ── ADX ───────────────────────────────────────────────────────────────────────
//
// Wilder's Average Directional Index.  Flat row-major output: (DI+, DI-, ADX).
// Matches _adx_numba in trend.py exactly. A bar is missing when its high, low
// or close is not finite, and the recursions skip it (see the note above
// rsi_into): DM and TR are measured against the last PRESENT bar.

void adx_into(
    const double* SQT_RESTRICT high,
    const double* SQT_RESTRICT low,
    const double* SQT_RESTRICT close,
    std::size_t   n,
    int           period,
    double* SQT_RESTRICT       out)
{
    // 3 columns per bar: DI+, DI-, ADX
    std::fill(out, out + 3 * n, kNaN);

    // period <= 0 would index out[period*3+...] with a negative/zero
    // value and divide by `period` in the Wilder smoothing below.
    if (period <= 0) return;
    if (n < 2 || n <= static_cast<std::size_t>(period)) return;

    // Single fused O(1)-auxiliary-memory pass -- no dm_plus/dm_minus/tr/
    // dx_vals arrays (previously 4 full n-sized buffers beyond the output).
    // Wilder's smoothing only ever needs the immediately-previous smoothed
    // sum (atr_s/dmp_s/dmm_s below) plus the CURRENT bar's raw TR/DM
    // value, which is computable inline from high[i]/high[i-1]/low[i]/
    // low[i-1]/close[i-1] with no lookback array; DI/DX's own seed window
    // (Steps 2 and 4 below) only ever needs a running sum of the values
    // seen so far, not the individual values themselves. This performs the
    // exact same sequence of `+=`/smoothing operations in the exact same
    // i=1..n-1 order as the original 4-pass version -- floating-point
    // addition isn't associative, so preserving the *order* of operations
    // (not just the set of values summed) is what makes this bit-identical
    // to the original, not merely numerically close (pinned by an exact-
    // equality regression test in tests/cpp/test_indicators.cpp).
    double atr_s = 0.0, dmp_s = 0.0, dmm_s = 0.0;  // Steps 1-3's Wilder sums
    double dx_seed_sum = 0.0;                       // Step 4's ADX seed accumulator
    double adx_val = 0.0;

    const auto di_p_val = [&]() { return (atr_s != 0.0) ? 100.0 * dmp_s / atr_s : 0.0; };
    const auto di_m_val = [&]() { return (atr_s != 0.0) ? 100.0 * dmm_s / atr_s : 0.0; };

    // Needs `period` DX values to initialise ADX -> starts at the
    // (2*period-1)-th present bar. Computed in size_t space -- 2*period could
    // overflow int for an extreme (if unrealistic) period near INT_MAX/2.
    const std::size_t adx_start = static_cast<std::size_t>(period) * 2 - 1;
    const std::size_t period_sz = static_cast<std::size_t>(period);

    // `j` is the bar's position among the PRESENT bars, which is what every
    // warm-up threshold below counts; `i` is where its output is written.
    // On a series with no missing bar j == i throughout, and the sequence of
    // operations is the one this loop always performed.
    std::size_t j = 0;
    bool have_prev = false;
    double prev_high = 0.0, prev_low = 0.0, prev_close = 0.0;

    for (std::size_t i = 0; i < n; ++i) {
        // `&`, not `&&`: three independent tests and one branch.
        if (!(numerics::is_finite(high[i]) & numerics::is_finite(low[i]) &
              numerics::is_finite(close[i]))) {
            continue;  // a missing bar: every Wilder state carried across
        }
        if (!have_prev) {
            prev_high  = high[i];
            prev_low   = low[i];
            prev_close = close[i];
            have_prev  = true;
            continue;
        }
        ++j;

        const double up_move   = high[i] - prev_high;
        const double down_move = prev_low - low[i];
        const double dm_plus_i  = zero_unless((up_move > down_move) & (up_move > 0.0),
                                              up_move);
        const double dm_minus_i = zero_unless((down_move > up_move) & (down_move > 0.0),
                                              down_move);
        const double tr_i = true_range(high[i], low[i], prev_close);
        prev_high  = high[i];
        prev_low   = low[i];
        prev_close = close[i];

        if (j <= period_sz) {
            // Step 2: Wilder's seed sums.
            atr_s += tr_i;
            dmp_s += dm_plus_i;
            dmm_s += dm_minus_i;
        } else {
            // Step 3: Wilder's smooth forward.
            atr_s = atr_s - (atr_s / period) + tr_i;
            dmp_s = dmp_s - (dmp_s / period) + dm_plus_i;
            dmm_s = dmm_s - (dmm_s / period) + dm_minus_i;
        }

        if (j < period_sz) continue;  // DI/DX undefined before the `period`-th move

        const double di_p = di_p_val();
        const double di_m = di_m_val();
        out[i * 3 + 0] = di_p;
        out[i * 3 + 1] = di_m;

        const double di_sum = di_p + di_m;
        const double dx_i = (di_sum != 0.0) ? 100.0 * std::abs(di_p - di_m) / di_sum : 0.0;

        // Step 4: ADX = Wilder's smooth of DX.
        if (j <= adx_start) {
            dx_seed_sum += dx_i;
            if (j == adx_start) {
                adx_val = dx_seed_sum / period;
                out[i * 3 + 2] = adx_val;
            }
        } else {
            adx_val = (adx_val * (period - 1) + dx_i) / period;
            out[i * 3 + 2] = adx_val;
        }
    }
}

std::vector<double> adx(
    const double* high,
    const double* low,
    const double* close,
    std::size_t   n,
    int           period)
{
    std::vector<double> result(3 * n);
    adx_into(high, low, close, n, period, result.data());
    return result;
}


// ── Parabolic SAR ─────────────────────────────────────────────────────────────
//
// State machine with SAR-clamp rules identical to _psar_numba in trend.py.
// Flat row-major output: (SAR, Trend) per bar.
//
// A bar is missing when its high or low is not finite, and the state machine
// skips it the way the Wilder recursions do (see the note above rsi_into):
// SAR and Trend are NaN at the missing bar, and the SAR, the extreme point,
// the acceleration factor and the trend are carried across it unchanged. The
// "two prior lows" (highs, when falling) that cap the SAR are those of the
// two previous PRESENT bars, and the bootstrap is at the first present bar.
// The result is exactly the SAR of the series with the missing bars dropped,
// reported back at the bars that remain.
//
// Three things in the loop are spelled for MSVC, none of them changing a
// result bit (CHANGELOG, 2026-10-04). Spelled as the reference is, this
// kernel ran at 0.82-0.92x of the Numba fallback from 20k to 2M bars;
// respelled, at 1.1-1.45x:
//
//   * The new-extreme update has no branch. `if (high > ep) { ep = high;
//     af = min(af + step, af_max); }` became a conditional jump, and whether
//     a bar makes a new extreme changes from bar to bar, so it was
//     mispredicted often; LLVM turns the same lines in the Numba kernel into
//     selects. Here ep is max_of(ep, high) (min_of when falling), the same
//     comparison, and af adds zero_unless(new extreme, step) before the cap:
//     without a new extreme that is af + 0.0 capped at af_max, which is af
//     itself, because af is positive and never above af_max.
//   * The two prior lows are combined before the SAR meets them:
//     min_of(sar, min_of(low1, low2)) in place of min_of(min_of(sar, low1),
//     low2). Both return the first of the smallest of (sar, low1, low2), so
//     the bits are the same (a +0.0/-0.0 tie included), and the SAR's chain
//     from one bar to the next is one minimum shorter. Before the second
//     present bar the older low is +inf, which never wins a minimum, as the
//     reference's `i >= 2` test skips it; the highs mirror this with -inf.
//   * There is no separate pass filling the output with NaN: every bar is
//     written once, in the loop.

void parabolic_sar_into(
    const double* SQT_RESTRICT high,
    const double* SQT_RESTRICT low,
    std::size_t   n,
    double        af_start,
    double        af_step,
    double        af_max,
    double* SQT_RESTRICT       out)
{
    // 2 columns per bar: SAR, Trend

    // Not a crash risk (af_* only feed floating-point arithmetic below, no
    // indexing) but a nonsensical combination (e.g. af_max < af_start, a
    // negative acceleration factor) silently produces a numerically
    // meaningless SAR series rather than an obviously-wrong one — reject
    // up front, same convention as the period<=0 guards elsewhere in this
    // file.
    if (!std::isfinite(af_start) || !std::isfinite(af_step) || !std::isfinite(af_max) ||
        af_start <= 0.0 || af_step < 0.0 || af_max <= 0.0 || af_max < af_start) {
        std::fill(out, out + 2 * n, kNaN);
        return;
    }

    // Missing bars before the first present one.
    std::size_t i = 0;
    for (; i < n; ++i) {
        if (numerics::is_finite(high[i]) & numerics::is_finite(low[i])) break;
        out[i * 2 + 0] = kNaN;
        out[i * 2 + 1] = kNaN;
    }
    if (i == n) return;

    // Bootstrap at the first present bar: rising, the SAR at its low and the
    // extreme point at its high.
    double sar       = low[i];
    double ep        = high[i];
    double af        = af_start;
    bool   is_rising = true;
    out[i * 2 + 0] = sar;
    out[i * 2 + 1] = 1.0;

    // Lows and highs of the last two present bars, newest first.
    constexpr double kInf = std::numeric_limits<double>::infinity();
    double low1 = low[i], low2 = kInf;
    double high1 = high[i], high2 = -kInf;

    for (++i; i < n; ++i) {
        // `&`, not `&&`: two independent tests and one branch.
        if (!(numerics::is_finite(high[i]) & numerics::is_finite(low[i]))) {
            out[i * 2 + 0] = kNaN;  // a missing bar: the state is carried across
            out[i * 2 + 1] = kNaN;
            continue;
        }
        const double h = high[i];
        const double l = low[i];
        const double prev_sar = sar;

        if (is_rising) {
            // SAR must stay below the two prior lows
            sar = min_of(prev_sar + af * (ep - prev_sar), min_of(low1, low2));

            const bool new_extreme = h > ep;
            ep = max_of(ep, h);
            af = min_of(af + zero_unless(new_extreme, af_step), af_max);

            if (l < sar) {
                // Bearish reversal
                is_rising = false;
                sar = ep;
                ep  = l;
                af  = af_start;
            }
        } else {
            // SAR must stay above the two prior highs
            sar = max_of(prev_sar - af * (prev_sar - ep), max_of(high1, high2));

            const bool new_extreme = l < ep;
            ep = min_of(ep, l);
            af = min_of(af + zero_unless(new_extreme, af_step), af_max);

            if (h > sar) {
                // Bullish reversal
                is_rising = true;
                sar = ep;
                ep  = h;
                af  = af_start;
            }
        }

        out[i * 2 + 0] = sar;
        out[i * 2 + 1] = is_rising ? 1.0 : -1.0;
        low2  = low1;
        low1  = l;
        high2 = high1;
        high1 = h;
    }
}

std::vector<double> parabolic_sar(
    const double* high,
    const double* low,
    std::size_t   n,
    double        af_start,
    double        af_step,
    double        af_max)
{
    std::vector<double> result(2 * n);
    parabolic_sar_into(high, low, n, af_start, af_step, af_max, result.data());
    return result;
}


// ── Wilder's ATR ──────────────────────────────────────────────────────────────
//
// Identical smoothing to RSI and ADX: SMA seed for the first `period` bars,
// then alpha=1/period.  Not the same as a simple rolling mean of TR. A bar
// is missing when its high, low or close is not finite, and the recursion
// skips it (see the note above rsi_into): TR is measured against the last
// PRESENT close, and the first present bar's TR is its own high - low.

void wilder_atr_into(
    const double* SQT_RESTRICT high,
    const double* SQT_RESTRICT low,
    const double* SQT_RESTRICT close,
    std::size_t   n,
    int           period,
    double* SQT_RESTRICT       out)
{
    std::fill(out, out + n, kNaN);

    // period <= 0 would divide by zero and never reach a seed.
    if (period <= 0) return;
    if (n < static_cast<std::size_t>(period)) return;

    // ── True range, computed inline (no O(n) tr[] buffer) ─────────────────────
    // TR depends only on this bar's high/low and the previous present close,
    // so it is computable on demand with O(1) auxiliary memory, exactly like
    // adx_into's fused single-pass design above.
    const std::size_t period_sz = static_cast<std::size_t>(period);
    double atr_val = 0.0;
    double prev_close = 0.0;
    bool have_prev = false;
    std::size_t n_tr = 0;  // true ranges folded in so far

    for (std::size_t i = 0; i < n; ++i) {
        // `&`, not `&&`: three independent tests and one branch.
        if (!(numerics::is_finite(high[i]) & numerics::is_finite(low[i]) &
              numerics::is_finite(close[i]))) {
            continue;  // a missing bar: the average is carried across
        }
        const double tr_i = have_prev
            ? true_range(high[i], low[i], prev_close)
            : (high[i] - low[i]);
        prev_close = close[i];
        have_prev = true;
        ++n_tr;

        if (n_tr <= period_sz) {
            // ── Seed: SMA of the first `period` TR values ─────────────────
            atr_val += tr_i;
            if (n_tr < period_sz) continue;
            atr_val /= period;
        } else {
            // ── Wilder's forward smoothing ────────────────────────────────
            atr_val = (atr_val * (period - 1) + tr_i) / period;
        }
        out[i] = atr_val;
    }
}

std::vector<double> wilder_atr(
    const double* high,
    const double* low,
    const double* close,
    std::size_t   n,
    int           period)
{
    std::vector<double> result(n);
    wilder_atr_into(high, low, close, n, period, result.data());
    return result;
}

// ── Bollinger Bands ───────────────────────────────────────────────────────────
//
// Fused sliding-window mean + sample std (ddof=1) in one pass.
// Maintains incremental Sx (sum) and Sxx (sum of squares) so both statistics
// are computed without re-iterating the window.

void bollinger_bands_into(
    const double* SQT_RESTRICT prices,
    std::size_t   n,
    int           period,
    double        num_std,
    double* SQT_RESTRICT       out)
{
    std::fill(out, out + 3 * n, kNaN);
    // period < 2 checked first (before period is ever cast to size_t
    // below) since a negative period would otherwise wrap to a huge
    // unsigned value in the second comparison.
    if (period < 2 || n < static_cast<std::size_t>(period)) return;

    const double W   = static_cast<double>(period);
    const double dof = W - 1.0;  // ddof=1, matching pandas .std()

    // Raw-moment sums (Sx, Sxx of the *unshifted* prices) suffer
    // catastrophic cancellation for a large-baseline series: e.g. a
    // ~1e9-level price with genuine variance ~0.35 previously produced
    // var = -215.58 here (verified by hand), clamped to std=0 -- Bollinger
    // bands collapsing to a flat moving average, silently. Shifting by a
    // per-window reference `c` close to the window's own values before
    // accumulating keeps Sx'/Sxx' near the *variation* magnitude, not the
    // baseline-squared magnitude, which is what actually causes the
    // cancellation -- same fix class as the shifted-data / two-pass
    // algorithm, kept compatible with this function's O(1)-per-bar sliding
    // update by periodically re-deriving both the shift and the sums from
    // scratch (same "periodic full recompute" idiom rolling_regression.cpp's
    // rolling_factor_loadings already uses to bound floating-point drift).
    double c = 0.0, Sx = 0.0, Sxx = 0.0;
    std::size_t since_refresh = 0;

    // ── Non-finite bars ───────────────────────────────────────────────────
    // A NaN/Inf price is a MISSING observation, and the window it falls in
    // has no mean or standard deviation -- pandas' rolling(min_periods=
    // period) reports NaN for exactly those windows, and so does this
    // kernel (`nan_in_window`).
    //
    // Inf is folded in with NaN here, as it is in every kernel in this
    // file: an Inf entering these sums is unrecoverable, because the
    // sliding update subtracts it back out as inf - inf = NaN, so an Inf bar
    // would corrupt every later window exactly the way a NaN does. pandas
    // reports an Inf mean and a NaN standard deviation for such a window;
    // this reports NaN for all three bands, which is the same information
    // without a middle band a caller could plot. The library's entry points
    // refuse an infinity before it reaches this kernel.
    //
    // A period below 2 is refused by those entry points too: the sample
    // standard deviation of one bar is 0/0, so there are no bands to report,
    // and this kernel's all-NaN answer for it is what a direct caller sees.
    //
    // The second variable is the one that is easy to miss. An O(1) sliding
    // sum cannot un-add a NaN: `Sx += (prices[i]-c) - (prices[old]-c)`
    // leaves Sx as NaN forever once a NaN has entered it, because
    // NaN - NaN is NaN, not 0. So the sums stayed poisoned for up to
    // `period` further bars after the bad bar had already left the window
    // -- until the periodic refresh happened to fire -- and the kernel
    // reported NaN for a stretch of windows containing no bad data at all.
    // `sums_polluted` records that a non-finite value was ever ADDED to the
    // running sums, so the moment the window is clean again the sums are
    // rebuilt from scratch rather than waiting on the refresh cadence.
    std::size_t nan_in_window = 0;
    bool        sums_polluted = false;

    // ── Finite outliers ───────────────────────────────────────────────────
    // `sums_polluted` covers a value the sums cannot subtract back out. A
    // large FINITE print is subtracted out, but it takes the low-order bits
    // with it: while it is in the window Sxx is of order print^2, and after
    // `Sxx -= d*d` removes it the remainder carries an absolute error of
    // order eps * print^2. Measured, one 1e8 print among ~100 +/- 0.01
    // prices left the band width wrong by up to 327x for the rest of the
    // refresh cycle, and a 1e12 print drove the variance so negative that
    // clamp_near_zero_sumsq threw -- which the Python wrapper caught and
    // silently answered from pandas instead. The digits lost are
    // log10(peak / current) of Sxx, so the sums are rebuilt whenever Sxx
    // falls more than kShrink below its peak since the last rebuild (a
    // negative Sxx from cancellation trips the same test). Clean data never
    // moves Sxx four decades inside one window, so this costs nothing there.
    constexpr double kShrink = 1e4;
    double peak_Sxx = 0.0;

    auto recompute_window = [&](std::size_t start) {
        const std::size_t end = start + static_cast<std::size_t>(period);
        Sx = 0.0;
        Sxx = 0.0;
        nan_in_window = 0;
        for (std::size_t j = start; j < end; ++j) {
            if (!numerics::is_finite(prices[j])) ++nan_in_window;
        }
        // The reference point must itself be finite or it poisons every
        // shifted value in the window; fall back to 0.0 only when the
        // window is unevaluable anyway. It is the NEWEST price of the
        // window: that bar is the last to leave, on exactly the slide the
        // next periodic refresh fires, so the reference is always a price
        // inside the current window. The oldest price, used before, left one
        // slide after the refresh -- and when it was a large print, every
        // later window was shifted by the print's magnitude until the next
        // refresh, which is the cancellation the shift exists to prevent.
        c = numerics::is_finite(prices[end - 1]) ? prices[end - 1] : 0.0;
        for (std::size_t j = start; j < end; ++j) {
            const double d = prices[j] - c;
            Sx += d;
            Sxx += d * d;
        }
        since_refresh = 0;
        sums_polluted = (nan_in_window > 0);
        peak_Sxx = Sxx;
    };

    auto write_bands = [&](std::size_t i) {
        const std::size_t o = i * 3;
        // A window holding a missing observation has no bands to report.
        // Returning NaN here (rather than letting the arithmetic below
        // produce it) also keeps the sums' own pollution state from
        // leaking into the output for windows that are already clean.
        if (nan_in_window > 0) {
            out[o]     = kNaN;
            out[o + 1] = kNaN;
            out[o + 2] = kNaN;
            return;
        }
        const double mean = c + Sx / W;
        const double raw_var = (Sxx - Sx * Sx / W) / dof;
        // A variance is a sum of squares over dof -- mathematically >= 0, but
        // it can drift slightly negative under cancellation. The previous
        // `(var > 0.0) ? sqrt(var) : 0.0` clamped ANY negative value to zero,
        // collapsing the bands onto the moving average with no signal -- the
        // exact silent failure the shift-by-reference-point centering above
        // was introduced to prevent, left undetectable if it ever recurred.
        // clamp_near_zero_sumsq clamps genuine noise and throws on anything
        // larger, so a real regression surfaces instead of hiding. (It
        // passes NaN/Inf straight through rather than throwing -- but this
        // lambda has already returned above for any window containing one,
        // so that path is unreachable from here.)
        //
        // The helper returns a non-negative value unchanged whatever its
        // scale, so the scale's division is only paid when raw_var is
        // negative or NaN; every result and every throw is the same.
        const double var = (raw_var >= 0.0)
            ? raw_var
            : numerics::clamp_near_zero_sumsq(raw_var, Sxx / dof,
                                              "indicators::bollinger_bands");
        const double std  = (var > 0.0) ? std::sqrt(var) : 0.0;
        const double bw   = num_std * std;
        out[o]     = mean + bw;  // upper
        out[o + 1] = mean;       // middle
        out[o + 2] = mean - bw;  // lower
    };

    // Seed first window
    recompute_window(0);
    write_bands(static_cast<std::size_t>(period) - 1);

    // Slide. size_t throughout (not int): i-period could exceed INT_MAX
    // for a large series, silently wrapping under int arithmetic.
    const std::size_t period_sz = static_cast<std::size_t>(period);
    for (std::size_t i = period_sz; i < n; ++i) {
        const std::size_t old = i - period_sz;
        if (!numerics::is_finite(prices[old])) --nan_in_window;
        if (!numerics::is_finite(prices[i])) { ++nan_in_window; sums_polluted = true; }
        Sx  += (prices[i] - c) - (prices[old] - c);
        Sxx += (prices[i] - c) * (prices[i] - c) - (prices[old] - c) * (prices[old] - c);
        ++since_refresh;
        // NaN compares false, so a polluted Sxx never becomes the peak or
        // trips the shrink test; sums_polluted covers that case.
        if (Sxx > peak_Sxx) peak_Sxx = Sxx;

        // Second condition: the window just became clean but the sums still
        // carry a NaN/Inf that no subtraction can remove -- rebuild now
        // instead of reporting NaN until the refresh cadence catches up.
        // Third: a large finite print has left and taken Sxx's low-order
        // digits with it (see kShrink above).
        if (since_refresh >= period_sz ||
            (nan_in_window == 0 &&
             (sums_polluted || peak_Sxx > kShrink * Sxx))) {
            recompute_window(old + 1);
        }

        write_bands(i);
    }
}

std::vector<double> bollinger_bands(
    const double* prices,
    std::size_t   n,
    int           period,
    double        num_std)
{
    std::vector<double> result(3 * n);
    bollinger_bands_into(prices, n, period, num_std, result.data());
    return result;
}


// ── Stochastic Oscillator ─────────────────────────────────────────────────────

void stochastic_oscillator_into(
    const double* SQT_RESTRICT high,
    const double* SQT_RESTRICT low,
    const double* SQT_RESTRICT close,
    std::size_t   n,
    int           k_period,
    int           d_period,
    double* SQT_RESTRICT       out)
{
    std::fill(out, out + 2 * n, kNaN);
    // k_period < 1 checked first (before it's cast to size_t) since a
    // negative k_period would otherwise wrap to a huge unsigned value.
    if (k_period < 1 || n < static_cast<std::size_t>(k_period)) return;

    // d_period <= 0 would make the %D pass's `out[(i - d_period + 1) * 2]`
    // read out of bounds (i - d_period + 1 >= i + 1 for d_period <= 0) and
    // `Sk / d_period` divide by zero for d_period == 0 — reject up front,
    // same convention as the k_period guard just above.
    if (d_period <= 0) return;

    // Compute %K for each bar from k_period-1 onward, straight into out[2i]
    // (already NaN wherever %K is unevaluable); the %D pass reads it back
    // from there.
    //
    // ── Missing observations ─────────────────────────────────────────────
    // `nan_in_window` slides a count of the bars whose high or low is
    // missing, and a window holding one reports NaN -- matching pandas'
    // rolling(min_periods=k), where a window containing a missing
    // observation yields NaN rather than a number computed from whichever
    // observations happen to be present. A NaN can never be a window
    // extreme: the monotonic deques this kernel used to keep were wrecked by
    // one (every comparison against NaN is false, so it was never popped and
    // blocked the eviction of every stale index behind it), and on a rising
    // series with one NaN high and k_period=5 %K -- bounded 0..100 by
    // construction -- came back as 125, 166.67 and 250. +/-inf counts as
    // missing too: an infinite %K in %D's running sum left every later %D
    // NaN (inf - inf). The library's entry points refuse an infinity before
    // it gets here, as bollinger_bands_into's note explains for its own
    // sums; this is what a direct kernel caller sees, and it is the same
    // answer a NaN at that bar gives.
    //
    // ── Sliding extremes in blocks of k_period (van Herk / Gil-Werman) ───
    // Cut the series into blocks of k_period bars. A window of k_period bars
    // is either one whole block or the tail of one block and the head of
    // the next, so its max is max(suffix max of the earlier block from the
    // window's start, prefix max of the later block up to its end). Each
    // bar costs one compare for its prefix, one for its suffix and one to
    // join them, whatever k_period is, with no branch on the data. Measured
    // against the monotonic deques this replaces, from Python: 2.2-3.9x
    // faster at k_period 5-64 (14 is the default) on 2,520 and 200,000
    // bars.
    //
    // The answer is the deques' bit for bit. Over a clean window every value
    // is finite, and finite doubles that compare equal have equal bits
    // except +0.0 and -0.0, so the extreme's value cannot differ, only a
    // zero's sign. The deques kept the NEWEST of tied extremes at their
    // front, so a zero low is re-read from the newest zero in the window --
    // rare, and a select cannot settle it: compilers lower
    // `(lo >= x) ? x : lo` to a min instruction that returns the older
    // operand on a tie (MSVC at /fp:precise does). A zero high needs no such
    // look: it reaches %K only through hi - lo with lo <= hi, where its sign
    // either vanishes (lo below zero) or leaves a zero range and a %K of
    // 0.0. A missing value enters the blocks as -inf for a max and +inf for
    // a min, the identity of each; only windows the count already reports
    // as NaN ever span it.
    const long long n_ll        = static_cast<long long>(n);
    const long long k_period_ll = k_period;
    const std::size_t k_sz      = static_cast<std::size_t>(k_period);
    constexpr double kInf = std::numeric_limits<double>::infinity();

    auto bar_missing = [&](std::size_t j) {
        return !numerics::is_finite(high[j]) || !numerics::is_finite(low[j]);
    };
    auto newest_zero = [](const double* x, std::size_t first, std::size_t last) {
        std::size_t j = last;
        while (j > first && x[j] != 0.0) --j;
        return x[j];
    };

    // The previous block's suffix extremes: suffix[2r] is the max of high
    // and suffix[2r + 1] the min of low from its bar r to its end.
    std::vector<double> suffix(numerics::checked_mul(
        k_sz, std::size_t{2}, "stochastic_oscillator: block buffer"));
    long long nan_in_window = 0;

    for (std::size_t b0 = 0; b0 < n; b0 += k_sz) {
        const std::size_t b1 = std::min(n, b0 + k_sz);
        double pre_hi = -kInf, pre_lo = kInf;
        for (std::size_t i = b0; i < b1; ++i) {
            // long long, not size_t: window_start is negative for the first
            // k_period - 1 bars.
            const long long window_start = static_cast<long long>(i) - k_period_ll + 1;
            if (window_start >= 1 && bar_missing(static_cast<std::size_t>(window_start - 1)))
                --nan_in_window;
            const double h = high[i], l = low[i];
            const bool high_ok = numerics::is_finite(h), low_ok = numerics::is_finite(l);
            if (!high_ok || !low_ok) ++nan_in_window;
            const double hv = high_ok ? h : -kInf;
            const double lv = low_ok ? l : kInf;
            pre_hi = (pre_hi < hv) ? hv : pre_hi;
            pre_lo = (lv < pre_lo) ? lv : pre_lo;

            // A missing CLOSE leaves this bar's %K unevaluable even over a
            // clean window -- including a flat one, which would otherwise
            // report 0.0 for a bar whose close was never observed. The close
            // is read at this bar only, so it does not blank the windows
            // after it.
            if (window_start < 0 || nan_in_window != 0 || !numerics::is_finite(close[i]))
                continue;
            const std::size_t ws = static_cast<std::size_t>(window_start);
            double hi = pre_hi, lo = pre_lo;
            if (ws < b0) {  // the window starts in the previous block
                const std::size_t r = ws - (b0 - k_sz);
                const double sh = suffix[2 * r], sl = suffix[2 * r + 1];
                hi = (hi < sh) ? sh : hi;
                lo = (sl < lo) ? sl : lo;
            }
            if (lo == 0.0) lo = newest_zero(low, ws, i);
            const double rng = hi - lo;
            out[i * 2] = (rng > 0.0) ? 100.0 * (close[i] - lo) / rng : 0.0;
        }

        // This block's suffix extremes, for the windows that end in the next.
        double suf_hi = -kInf, suf_lo = kInf;
        for (std::size_t i = b1; i-- > b0;) {
            const double h = high[i], l = low[i];
            const double hv = numerics::is_finite(h) ? h : -kInf;
            const double lv = numerics::is_finite(l) ? l : kInf;
            suf_hi = (suf_hi < hv) ? hv : suf_hi;
            suf_lo = (lv < suf_lo) ? lv : suf_lo;
            suffix[2 * (i - b0)]     = suf_hi;
            suffix[2 * (i - b0) + 1] = suf_lo;
        }
    }

    // Compute %D = SMA(%K, d_period) into out[2i + 1].
    //
    // `nan_k` is the same problem the sliding sums in bollinger_bands_into
    // have, in a second place: a NaN %K added to the running sum can never
    // be subtracted back out (NaN - NaN is NaN), so one unevaluable window
    // used to poison every %D for the rest of the series. Missing values
    // are counted instead of summed, which both keeps Sk finite and gives
    // %D the same rolling(min_periods=d_period) semantics %K now has. For
    // an all-finite series the adds and subtracts happen in the identical
    // order as before, so this is bit-for-bit unchanged on clean data.
    double    Sk     = 0.0;
    long long count  = 0;
    long long nan_k  = 0;
    const long long d_period_ll = d_period;
    for (long long i = k_period_ll - 1; i < n_ll; ++i) {
        const std::size_t i_sz = static_cast<std::size_t>(i);
        const double k_in = out[i_sz * 2];  // %K

        // isfinite, not isnan: a %K that overflowed to +/-inf could no more
        // be subtracted back out of Sk than a NaN could.
        if (!numerics::is_finite(k_in)) ++nan_k; else Sk += k_in;
        ++count;
        if (count >= d_period_ll) {
            out[i_sz * 2 + 1] = (nan_k == 0) ? Sk / d_period : kNaN;  // %D
            const double k_out = out[static_cast<std::size_t>(i - d_period_ll + 1) * 2];
            if (!numerics::is_finite(k_out)) --nan_k; else Sk -= k_out;
        }
    }
}

std::vector<double> stochastic_oscillator(
    const double* high,
    const double* low,
    const double* close,
    std::size_t   n,
    int           k_period,
    int           d_period)
{
    std::vector<double> result(2 * n);
    stochastic_oscillator_into(high, low, close, n, k_period, d_period, result.data());
    return result;
}


// ── Fused technical indicators ─────────────────────────────────────────────

void technical_indicators_panel(
    const double* high,
    const double* low,
    const double* close,
    std::size_t   n_tickers,
    std::size_t   n_bars,
    const TechnicalIndicatorsConfig& config,
    const TechnicalIndicatorsPanelOut& out)
{
    if (n_tickers == 0 || n_bars == 0) return;
    if (high == nullptr || low == nullptr || close == nullptr)
        throw std::invalid_argument("technical_indicators_panel: null input panel.");

    // Every check that can fail happens here, before the region -- an
    // exception escaping an OpenMP structured block is undefined behaviour.
    auto need = [](bool requested, const double* buf, const char* name) {
        if (requested && buf == nullptr)
            throw std::invalid_argument(
                std::string("technical_indicators_panel: ") + name +
                " was requested but its output buffer is null.");
    };
    need(config.compute_rsi,        out.rsi,        "rsi");
    need(config.compute_adx,        out.adx,        "adx");
    need(config.compute_atr,        out.atr,        "atr");
    need(config.compute_bollinger,  out.bollinger,  "bollinger");
    need(config.compute_stochastic, out.stochastic, "stochastic");

    // Total work is tickers x bars x however many indicators were asked for;
    // one indicator over a handful of short series is not worth a region.
    const std::size_t n_indicators =
        static_cast<std::size_t>(config.compute_rsi) +
        static_cast<std::size_t>(config.compute_adx) +
        static_cast<std::size_t>(config.compute_atr) +
        static_cast<std::size_t>(config.compute_bollinger) +
        static_cast<std::size_t>(config.compute_stochastic);
    if (n_indicators == 0) return;

    const long long n_tickers_ll = static_cast<long long>(n_tickers);
    bool region_error = false;

#ifdef _OPENMP
    // schedule(guided) rather than static: per-ticker cost is uniform here,
    // but the THREADS are not necessarily -- SMT siblings, hybrid P/E cores,
    // a cgroup CPU quota or another process on the box all make an equal
    // split of iterations finish at unequal times. guided rebalances on
    // demand without assuming anything about the machine.
    //
    // A unit costs the mean of the requested indicators' costs per bar,
    // which differ threefold (RSI against Bollinger Bands).
    namespace cost = sqt::omp_policy::cost;
    const double unit_ns =
        ((config.compute_rsi ? cost::rsi_bar : 0.0) +
         (config.compute_adx ? cost::adx_bar : 0.0) +
         (config.compute_atr ? cost::atr_bar : 0.0) +
         (config.compute_bollinger ? cost::bollinger_bar : 0.0) +
         (config.compute_stochastic ? cost::stochastic_bar : 0.0)) /
        static_cast<double>(n_indicators);
    const sqt::omp_policy::parallel_call omp_call(
        n_tickers, n_bars * n_indicators, sqt::omp_policy::serial_cost{unit_ns, 0.0});
    #pragma omp parallel for schedule(guided) reduction(||: region_error) \
        if(omp_call.parallel()) \
        num_threads(sqt::omp_policy::max_threads() > 0 \
                    ? sqt::omp_policy::max_threads() : omp_get_max_threads())
#endif
    for (long long t = 0; t < n_tickers_ll; ++t) {
        try {
            const std::size_t ti = static_cast<std::size_t>(t);
            const std::size_t off = ti * n_bars;
            const double* h = high + off;
            const double* l = low + off;
            const double* c = close + off;

            // Each row goes through the same *_into kernel the single-series
            // path uses -- no second implementation of any indicator.
            if (config.compute_rsi)
                rsi_into(c, n_bars, config.rsi_period, out.rsi + off);
            if (config.compute_adx)
                adx_into(h, l, c, n_bars, config.adx_period, out.adx + off * 3);
            if (config.compute_atr)
                wilder_atr_into(h, l, c, n_bars, config.atr_period, out.atr + off);
            if (config.compute_bollinger)
                bollinger_bands_into(c, n_bars, config.bollinger_period,
                                      config.bollinger_num_std, out.bollinger + off * 3);
            if (config.compute_stochastic)
                stochastic_oscillator_into(h, l, c, n_bars, config.stoch_k_period,
                                            config.stoch_d_period, out.stochastic + off * 2);
        } catch (...) {
            region_error = true;
        }
    }

    if (region_error) {
        throw std::runtime_error(
            "technical_indicators_panel: a worker thread failed (most likely "
            "std::bad_alloc); rethrown here, outside the parallel region, "
            "because letting it escape the structured block is undefined "
            "behaviour.");
    }
}


TechnicalIndicatorsResult technical_indicators(
    const double* high,
    const double* low,
    const double* close,
    std::size_t   n,
    const TechnicalIndicatorsConfig& config)
{
    TechnicalIndicatorsResult r;

    if (config.compute_rsi) {
        r.rsi.resize(n);
        rsi_into(close, n, config.rsi_period, r.rsi.data());
    }
    if (config.compute_adx) {
        r.adx.resize(3 * n);
        adx_into(high, low, close, n, config.adx_period, r.adx.data());
    }
    if (config.compute_atr) {
        r.atr.resize(n);
        wilder_atr_into(high, low, close, n, config.atr_period, r.atr.data());
    }
    if (config.compute_bollinger) {
        r.bollinger.resize(3 * n);
        bollinger_bands_into(close, n, config.bollinger_period,
                              config.bollinger_num_std, r.bollinger.data());
    }
    if (config.compute_stochastic) {
        r.stochastic.resize(2 * n);
        stochastic_oscillator_into(high, low, close, n, config.stoch_k_period,
                                    config.stoch_d_period, r.stochastic.data());
    }

    return r;
}

}  // namespace sqt
