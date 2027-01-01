#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/backtest.hpp"
#include "sqt/omp_policy.hpp"

#include "sqt/numerics.hpp"
#include "sqt/platform.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sqt {

namespace {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    // Sharpe on a zero-dispersion series is undefined, not zero --
    // see the note at its computation below.
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    // kPPY is gone: the annualization factor is now a parameter, because a
    // hard-coded 252 silently annualized hourly and minute bars as though
    // they were trading days.

    // A ratio whose denominator is empty (no downside, no drawdown). A
    // positive numerator over nothing is +inf, the documented "never lost"
    // reading. Zero over nothing is undefined -- a series that never moved
    // has no Sortino and no Calmar -- and is NaN, the convention the Sharpe
    // already follows. Both used to be +inf, so in a ranked grid a
    // parameter set that never traded sorted above every real strategy
    // under Sortino or Calmar. metrics/risk_metrics.py applies the same rule.
    inline double undefined_ratio(double numerator) {
        return (numerator > 0.0) ? kInf : kNaN;
    }

    // ── Trade-log position accounting: each lot is its share of the curve ───
    //
    // A "trade" is one LOT: from the bar exposure leaves zero until the bar
    // it returns to zero. Same-sign resizes and partial reductions happen
    // inside a lot. That definition is shared with engine.py's
    // _build_trade_log, and so is the rest of this note.
    //
    // A lot's return is the growth of the equity curve over the lot's bars:
    // the equity when the lot ends divided by the equity when it began. The
    // trade log therefore compounds exactly as the curve does, from the same
    // legs and the same costs charged the same way, and the product of
    // (1 + return) over the lots IS the curve's total growth -- flat bars
    // contribute a factor of exactly 1. The previous form priced each lot
    // fill-to-fill and charged its costs as a simple fraction of notional,
    // which agreed with the curve only to first order: the log overstated
    // cumulative P&L by 0.07-0.15 points over five years of daily bars at
    // 15 bps, and a lot sized other than 1 differed even at zero cost,
    // because a constant fraction of equity compounds differently from a
    // fixed number of units. See the CHANGELOG entry of 2026-09-28.
    //
    // The one bar two lots share is a FLIP, where one event closes a lot and
    // opens the opposite one. The curve charges that bar once, as a fraction
    // of the equity the bar started with: gross factor minus both costs. The
    // closing lot ends once it has earned the part of the bar it still held
    // (nothing under a close fill, whose exit is at the previous close; the
    // overnight leg under a two-leg fill, which it held to the open) and paid
    // its exit cost:
    //     split = equity_before * (held_leg - closing_qty * cost)
    // and the opening lot begins at `split` and ends the bar at the curve's
    // own equity_after. Both factors come from the curve's arithmetic, so the
    // two lots multiply back to the bar exactly.
    //
    // A zero or negative starting equity (an account that is already gone)
    // has no growth to measure, and its lot reports a total loss.
    struct PositionState {
        double size         = 0.0;  // signed net units held (0 = flat)
        double start_equity = 0.0;  // equity at which the open lot began
    };

    struct TradeCompletion {
        bool   completed  = false;
        double return_pct = 0.0;
    };

    inline double lot_return_pct(double start_equity, double end_equity) {
        return (start_equity > 0.0) ? (end_equity / start_equity - 1.0) * 100.0
                                    : -100.0;
    }

    // Applies bar i's position change (exec_i vs prev_exec) to `st`, given
    // the equity before and after that bar and the factor the position held
    // INTO the bar earns before any change (`held_leg`, see held_leg_at).
    // Returns a completed lot's return_pct only when this event fully closes
    // the current lot -- a same-sign resize or a partial reduce never
    // completes a trade by itself.
    TradeCompletion apply_position_event(
        PositionState& st, double exec_i, double prev_exec,
        double equity_before, double equity_after, double held_leg,
        double cost_per_unit)
    {
        const double pdiff = exec_i - prev_exec;
        TradeCompletion result;
        if (pdiff == 0.0) return result;

        bool   closed    = false;
        double new_start = equity_before;
        if (st.size != 0.0 && (pdiff > 0.0) != (st.size > 0.0)) {
            // Opposite sign: reduce, fully close, or close-then-flip.
            const double pos_sign    = (st.size > 0.0) ? 1.0 : -1.0;
            const double closing_qty = std::min(std::abs(pdiff), std::abs(st.size));
            st.size -= closing_qty * pos_sign;

            if (st.size == 0.0) {
                // A plain close ends at the bar's own equity; a flip ends at
                // the split point, where the new lot begins (see above).
                const double end = (exec_i == 0.0)
                    ? equity_after
                    : equity_before * (held_leg - closing_qty * cost_per_unit);
                result.completed  = true;
                result.return_pct = lot_return_pct(st.start_equity, end);
                st = PositionState{};
                closed = true;
                new_start = end;
            }
        } else if (st.size != 0.0) {
            // Same sign: a resize/add. The lot lives on.
            st.size += pdiff;
            return result;
        }

        if (st.size == 0.0 && exec_i != 0.0) {
            // Opening a fresh lot -- either from flat, where it begins at
            // the bar's starting equity, or on a flip, where it begins at
            // the split point.
            st.size         = exec_i;
            st.start_equity = closed ? new_start : equity_before;
        }
        return result;
    }

    // The per-bar rates StrategyFinancing describes, each annual rate over
    // periods_per_year. Python computes the same three quotients. Under a
    // financing spec the three come per bar from Python's arrays instead,
    // and the benchmark replaces rf / periods_per_year in the excess.
    struct PerBarFinancing {
        double cash = 0.0, debit = 0.0, borrow = 0.0;
        const double* cash_at   = nullptr;
        const double* debit_at  = nullptr;
        const double* borrow_at = nullptr;
        const double* bench_at  = nullptr;
        double rf_per_period    = 0.0;
        bool   on   = false;

        double cash_of(std::size_t i) const { return cash_at ? cash_at[i] : cash; }
        double debit_of(std::size_t i) const { return debit_at ? debit_at[i] : debit; }
        double borrow_of(std::size_t i) const {
            return borrow_at ? borrow_at[i] : borrow;
        }
    };

    inline PerBarFinancing per_bar_financing(const StrategyFinancing& f,
                                             double periods_per_year,
                                             double risk_free_rate) {
        PerBarFinancing out;
        out.on        = f.active();
        out.cash      = f.cash_rate / periods_per_year;
        out.debit     = f.financing_rate / periods_per_year;
        out.borrow    = (f.borrow_fee_bps / 10'000.0) / periods_per_year;
        out.cash_at   = f.cash_per_bar;
        out.debit_at  = f.debit_per_bar;
        out.borrow_at = f.borrow_per_bar;
        out.bench_at  = f.benchmark_per_bar;
        out.rf_per_period = risk_free_rate / periods_per_year;
        return out;
    }

    // The terms of each bar that are the same for every test of a call.
    // The price quotients: under a close fill the bar's return,
    // (close[i] - close[i-1]) / close[i-1]; under a two-leg fill its
    // overnight leg, from the previous close to the fill, and its intraday
    // leg, from the fill to the close. And the rate the excess subtracts,
    // the benchmark after bar zero. Formed once per call and read by every test of a
    // batch, where each test used to divide the quotients again in both
    // passes of the summary and once more at each position event: 2 of the
    // 3 divisions per bar of a test under a close fill, 4 of the 5 under a
    // two-leg fill. Each is the same expression on the same operands it
    // always was, so every return is the same bits. Built before any
    // parallel region, where an allocation that throws is safe.
    class BarTerms {
    public:
        BarTerms(const double* prices, const double* ref_prices, std::size_t n,
                 const PerBarFinancing& fin)
            // Every cell is assigned below. Value-initializing the whole
            // workspace would write up to three extra arrays per call.
            : buf_(new double[numerics::checked_mul(
                  ref_prices == nullptr ? 2 : 3, n, "backtest: bar terms")])
        {
            if (n == 0) return;
            double* rate = buf_.get();
            rate[0] = 0.0;
            if (fin.bench_at)
                std::copy_n(fin.bench_at + 1, n - 1, rate + 1);
            else
                std::fill_n(rate + 1, n - 1, fin.rf_per_period);
            excess = rate;
            double* lead = rate + n;
            lead[0] = 0.0;
            if (ref_prices == nullptr) {
                for (std::size_t i = 1; i < n; ++i) {
                    const double prev_close = prices[i - 1];
                    lead[i] = (prev_close != 0.0)
                        ? (prices[i] - prev_close) / prev_close : 0.0;
                }
                first = lead;
                return;
            }
            double* second = lead + n;
            second[0] = 0.0;
            for (std::size_t i = 1; i < n; ++i) {
                const double prev_close = prices[i - 1];
                const double fill       = ref_prices[i];
                lead[i]   = (prev_close != 0.0) ? (fill - prev_close) / prev_close : 0.0;
                second[i] = (fill != 0.0) ? (prices[i] - fill) / fill : 0.0;
            }
            first    = lead;
            intraday = second;
        }
        BarTerms(const BarTerms&) = delete;
        BarTerms& operator=(const BarTerms&) = delete;

        bool two_leg() const { return intraday != nullptr; }

        // The bar's return under a close fill, its overnight leg under a
        // two-leg fill. A full strategy can overwrite a consumed leg.
        double* first          = nullptr;
        // The intraday leg, under a two-leg fill only.
        const double* intraday = nullptr;
        // Rate subtracted for each bar. Nothing accrues over bar zero.
        const double* excess   = nullptr;

    private:
        std::unique_ptr<double[]> buf_;
    };

    // The per-bar helpers below take the fill (kTwoLeg) and whether any
    // financing accrues (kFinanced) as template arguments, the shared terms
    // as plain pointers and the position before the bar (prev_exec:
    // signals[i-2], nothing before bar 1) from the caller, which carries it.
    // The summary's hot loops then compile with none of those tests in
    // them. Written generically, MSVC kept every test and the financing's
    // rate selects on every bar of every test, and spilled the variance
    // sums to the stack, which cost more than the divisions the shared
    // quotients had removed.

    // The factor the position held INTO bar i earns before that bar's
    // change: nothing under a close fill (a change transacts at the previous
    // close, so the old position is gone before the bar's return), the
    // overnight leg under a two-leg fill. The same expression
    // gross_return_at compounds, so the split is the curve's own arithmetic.
    template <bool kTwoLeg>
    SQT_FORCEINLINE double held_leg_at(
        const double* first,
        double        prev_exec,
        std::size_t   i)
    {
        if constexpr (!kTwoLeg) {
            (void)first; (void)prev_exec; (void)i;
            return 1.0;
        } else {
            return 1.0 + prev_exec * first[i];
        }
    }

    // The gross (pre-cost) strategy return for bar i.
    template <bool kTwoLeg>
    SQT_FORCEINLINE double gross_return_at(
        const double* first,
        const double* intraday,
        double        prev_exec,
        double        exec_i,
        std::size_t   i)
    {
        if constexpr (!kTwoLeg) {
            (void)intraday; (void)prev_exec;
            return exec_i * first[i];
        } else {
            // Two-leg decomposition -- see run_strategy's ref_prices docs.
            // The two legs COMPOUND: the account carries yesterday's
            // position to the fill, then today's position from the fill to
            // the close, and the second leg is earned on the equity the
            // first one left. They used to be added, which drops the
            // product term; over five years of daily bars that put the
            // equity curve 0.2-0.5 points below the fill-to-fill trade log
            // at zero cost, with the curve as the approximate side. A
            // position held through the bar now earns exactly
            // close[i] / close[i-1] - 1, as it does under the close fill.
            return (1.0 + prev_exec * first[i]) * (1.0 + exec_i * intraday[i]) - 1.0;
        }
    }

    // What bar i's cash earned, its leverage cost and its short paid, as a
    // fraction of the equity the bar started with: on the position held at
    // the previous close (signals[i-1] under a close fill, which transacts
    // there; signals[i-2] under a two-leg fill, whose change lands at bar
    // i's open). engine.py's Python path is the same two selects.
    template <bool kTwoLeg>
    SQT_FORCEINLINE double financing_at(
        double        prev_exec,
        double        exec_i,
        std::size_t   i,
        const PerBarFinancing& f)
    {
        const double held = kTwoLeg ? prev_exec : exec_i;
        const double cash_frac = 1.0 - held;
        const double interest  = (cash_frac > 0.0) ? cash_frac * f.cash_of(i)
                                                   : cash_frac * f.debit_of(i);
        const double borrow    = (held < 0.0) ? (-held) * f.borrow_of(i) : 0.0;
        return interest - borrow;
    }

    // The strategy return of bar i >= 1, net of its trading cost and with
    // its financing, for exec_i = signals[i-1] after prev_exec. Shared by
    // run_strategy and both passes of the summary, so they cannot drift:
    // pass 1 accumulates the mean and pass 2 recomputes the same value for
    // the variance, and a divergence between them would produce a
    // self-inconsistent Sharpe rather than an error.
    template <bool kTwoLeg, bool kFinanced>
    SQT_FORCEINLINE double strat_ret_at(
        const double* first,
        const double* intraday,
        double        prev_exec,
        double        exec_i,
        std::size_t   i,
        double        cost_per_unit,
        const PerBarFinancing& fin)
    {
        const double tcost = std::abs(exec_i - prev_exec) * cost_per_unit;
        double r = gross_return_at<kTwoLeg>(first, intraday, prev_exec, exec_i, i) - tcost;
        if constexpr (kFinanced) r += financing_at<kTwoLeg>(prev_exec, exec_i, i, fin);
        else (void)fin;
        return r;
    }

    // Calls f(two_leg, financed) with each flag as a std::bool_constant, so
    // f can instantiate its kernel for the call's fill and financing: the
    // one place the four specializations are chosen.
    template <class F>
    decltype(auto) dispatch_fill(bool two_leg, bool financed, F&& f)
    {
        using Yes = std::true_type;
        using No  = std::false_type;
        if (two_leg) return financed ? f(Yes{}, Yes{}) : f(Yes{}, No{});
        return financed ? f(No{}, Yes{}) : f(No{}, No{});
    }

    // Running maximum drawdown: the minimum over bars of
    // (equity - peak) / peak, peak the running maximum, counted while the
    // peak is positive. The quotient is formed only at a new trough since
    // the last peak. With the peak fixed and positive, (equity - peak) /
    // peak rounds monotonically in equity, so the lowest bar under a peak
    // gives that peak's deepest drawdown and every other bar's quotient
    // could not lower it: the same minimum, bit for bit, for one division
    // per new trough instead of one per bar. A NaN equity compares false
    // both ways and never moved the minimum before either.
    struct RunningDrawdown {
        double peak, trough, mdd = 0.0;
        explicit RunningDrawdown(double start) : peak(start), trough(start) {}
        void add(double equity) {
            if (equity > peak) {
                peak   = equity;
                trough = equity;
            } else if (equity < trough) {
                trough = equity;
                if (peak > 0.0) {
                    const double dd = (equity - peak) / peak;
                    if (dd < mdd) mdd = dd;
                }
            }
        }
    };

    // Running range of the returns after bar 0, for the one case financing
    // creates that the zero-rate kernel never met: a book that sits in cash
    // earns exactly the cash rate on every bar, so its only dispersion is
    // bar 0's placeholder 0.0 and its Sharpe would be 0 / (rate / sqrt(n)).
    // It has no risk to divide by, so it is NaN, the convention
    // risk_metrics.has_no_dispersion states (the same relative 1e-12 test).
    struct ReturnRange {
        double lo = kInf, hi = -kInf;
        void add(double x) { if (x < lo) lo = x; if (x > hi) hi = x; }
        bool flat(std::size_t n) const {
            if (n < 3) return false;
            const double scale = std::max(std::abs(lo), std::abs(hi));
            return scale > 0.0 && (hi - lo) <= scale * 1e-12;
        }
    };

    // A lot still open at the last bar ends at the final equity: marked to
    // the final close, with no exit cost, because no exit event occurred and
    // the curve never deducted one.
    TradeCompletion flush_open_lot(const PositionState& st, double final_equity) {
        TradeCompletion result;
        if (st.size == 0.0) return result;
        result.completed  = true;
        result.return_pct = lot_return_pct(st.start_equity, final_equity);
        return result;
    }

    // Gross profit over gross loss, with a trade of exactly 0.0 counted on
    // the loss side as always. No losing trade and a positive gross profit
    // is +inf, the documented "never lost" reading; no gross profit AND no
    // gross loss -- every trade returned exactly zero -- is 0/0, undefined,
    // and NaN like every other 0/0 ratio here (undefined_ratio). It was
    // +inf, which ranked a do-nothing set of trades first under
    // sort_by="profit_factor".
    inline double profit_factor_of(double gross_win, double gross_loss) {
        return (gross_loss > 0.0) ? gross_win / gross_loss
                                  : undefined_ratio(gross_win);
    }
}

// Single strategies, summaries and parameter grids share two passes.
// The first compounds equity, tracks drawdown, accounts for closed trades
// and accumulates raw and excess returns. Only the full result stores the
// running equity. It reuses the consumed first-leg storage for the second
// pass over returns. Batches share those legs across tests and recompute
// returns for dispersion. Neither needs a vector of completed trades.
//
// The batch kernels run pass 2 for two tests in one walk over the bars
// (summary_of_two). Each test's two sums keep their own order, so each
// test's bits are its own; the four independent add chains overlap in the
// core where one test's two left it waiting on add latency. With the
// shared bar terms and the drawdown divided only at a new trough, a batch
// of 2,000 tests over 252-5,000 bars measured 1.4-1.5x faster on one
// thread under a close fill and 1.4-1.6x under a two-leg fill, the
// fused crossover grid 1.25-1.3x (MSVC, one pinned core).

namespace {
    // What every test of a call reads besides its own signals.
    struct SummaryInputs {
        const double*   first;     // BarTerms::first
        const double*   intraday;  // BarTerms::intraday
        const double*   excess;    // BarTerms::excess
        std::size_t     n;
        double          initial_capital;
        double          cost_per_unit;
        double          periods_per_year;
        PerBarFinancing fin;
    };

    // What pass 1 leaves for pass 2 and the result.
    struct SummaryPass1 {
        double      equity;
        double      mdd;
        double      sum_r;
        double      sum_excess;
        ReturnRange after_bar0;
        long long   num_trades;
        long long   n_wins;
        double      gross_win, gross_loss, sum_tr;
    };

    // A compile-time switch keeps the curve store out of the batch kernels.
    template <bool kTwoLeg, bool kFinanced, bool kCurve = false>
    SummaryPass1 summary_pass1(const SummaryInputs& in, const double* signals,
                               double* curve = nullptr, double* returns = nullptr)
    {
        // Locals, so the loop holds them in registers across the
        // position-event call.
        const double* const   first         = in.first;
        const double* const   intraday      = in.intraday;
        const double* const   excess        = in.excess;
        const PerBarFinancing fin           = in.fin;
        const double          cost_per_unit = in.cost_per_unit;
        const std::size_t     n             = in.n;

        PositionState pos;
        double prev_exec = 0.0;

        // long long (not int): num_trades is bounded by n and accumulated
        // one increment at a time, so it can't itself exceed n -- kept wide
        // here and only checked-narrowed to the public
        // BacktestResult::num_trades (int) field at the end, rather than
        // risking silent int-overflow during accumulation for a
        // pathologically trade-dense huge series.
        long long num_trades = 0;
        long long n_wins     = 0;
        double gross_win  = 0.0, gross_loss = 0.0, sum_tr = 0.0;

        double equity = in.initial_capital;
        RunningDrawdown drawdown(in.initial_capital);
        double sum_r  = 0.0;
        double sum_excess = 0.0;  // Zero return and accrual on bar zero.
        ReturnRange after_bar0;

        auto fold_trade = [&](double tr) {
            ++num_trades;
            sum_tr += tr;
            if (tr > 0.0) { ++n_wins; gross_win += tr; }
            else gross_loss += std::abs(tr);
        };

        for (std::size_t i = 1; i < n; ++i) {
            const double exec_i = signals[i - 1];
            const double strat_ret_i = strat_ret_at<kTwoLeg, kFinanced>(
                first, intraday, prev_exec, exec_i, i, cost_per_unit, fin);

            const double equity_before = equity;
            equity *= (1.0 + strat_ret_i);
            if constexpr (kCurve) curve[i] = equity;
            drawdown.add(equity);

            sum_r += strat_ret_i;
            sum_excess += strat_ret_i - excess[i];
            if constexpr (kFinanced) after_bar0.add(strat_ret_i);

            if (exec_i - prev_exec != 0.0) {
                const auto tc = apply_position_event(
                    pos, exec_i, prev_exec, equity_before, equity,
                    held_leg_at<kTwoLeg>(first, prev_exec, i), cost_per_unit);
                if (tc.completed) fold_trade(tc.return_pct);
            }

            // The first leg of this bar has now had its last use, including
            // the lot event. A single full run owns it and can reuse its
            // storage. A batch keeps the leg immutable for other signals.
            if constexpr (kCurve) returns[i] = strat_ret_i;
            prev_exec = exec_i;
        }

        // Flush a lot still open at the last bar.
        const auto final_tc = flush_open_lot(pos, equity);
        if (final_tc.completed) fold_trade(final_tc.return_pct);

        return SummaryPass1{equity, drawdown.mdd, sum_r, sum_excess, after_bar0,
                            num_trades, n_wins, gross_win, gross_loss, sum_tr};
    }

    // Pass 2 measures sample variance and downside deviation. Include
    // bar zero's placeholder return in the variance. Its excess is zero
    // because no time elapsed, so it contributes no downside.
    struct Dispersion {
        double sum_sq;
        double down_sq_sum;
    };

    inline Dispersion dispersion_seed(double mean_r)
    {
        return Dispersion{mean_r * mean_r, 0.0};
    }

    template <bool kTwoLeg, bool kFinanced, bool kCached>
    Dispersion summary_pass2(const SummaryInputs& in, const double* signals,
                             double mean_r)
    {
        const double* const   first         = in.first;
        const double* const   intraday      = in.intraday;
        const double* const   excess        = in.excess;
        const PerBarFinancing fin           = in.fin;
        const double          cost_per_unit = in.cost_per_unit;
        const Dispersion seed = dispersion_seed(mean_r);
        double sum_sq = seed.sum_sq, down_sq_sum = seed.down_sq_sum;
        double prev_exec = 0.0;
        for (std::size_t i = 1; i < in.n; ++i) {
            double r;
            if constexpr (kCached) {
                r = first[i];
            } else {
                const double exec_i = signals[i - 1];
                r = strat_ret_at<kTwoLeg, kFinanced>(
                    first, intraday, prev_exec, exec_i, i, cost_per_unit, fin);
                prev_exec = exec_i;
            }
            const double d = r - mean_r;
            sum_sq += d * d;
            const double down_d = std::min(r - excess[i], 0.0);
            down_sq_sum += down_d * down_d;
        }
        return Dispersion{sum_sq, down_sq_sum};
    }

    // Pass 2 of two tests in one walk over the bars: four independent add
    // chains, each in its own test's order, so each test's sums are the
    // bits summary_pass2 gives it alone.
    template <bool kTwoLeg, bool kFinanced>
    void summary_pass2_two(const SummaryInputs& in,
                           const double* signals_a, double mean_a, Dispersion& out_a,
                           const double* signals_b, double mean_b, Dispersion& out_b)
    {
        const double* const   first         = in.first;
        const double* const   intraday      = in.intraday;
        const double* const   excess        = in.excess;
        const PerBarFinancing fin           = in.fin;
        const double          cost_per_unit = in.cost_per_unit;
        const Dispersion seed_a = dispersion_seed(mean_a);
        const Dispersion seed_b = dispersion_seed(mean_b);
        double sq_a = seed_a.sum_sq, down_a = seed_a.down_sq_sum;
        double sq_b = seed_b.sum_sq, down_b = seed_b.down_sq_sum;
        double prev_a = 0.0, prev_b = 0.0;
        for (std::size_t i = 1; i < in.n; ++i) {
            const double exec_a = signals_a[i - 1];
            const double exec_b = signals_b[i - 1];
            const double r_a = strat_ret_at<kTwoLeg, kFinanced>(
                first, intraday, prev_a, exec_a, i, cost_per_unit, fin);
            const double r_b = strat_ret_at<kTwoLeg, kFinanced>(
                first, intraday, prev_b, exec_b, i, cost_per_unit, fin);
            const double d_a = r_a - mean_a;
            const double d_b = r_b - mean_b;
            sq_a += d_a * d_a;
            sq_b += d_b * d_b;
            const double down_d_a = std::min(r_a - excess[i], 0.0);
            const double down_d_b = std::min(r_b - excess[i], 0.0);
            down_a += down_d_a * down_d_a;
            down_b += down_d_b * down_d_b;
            prev_a = exec_a;
            prev_b = exec_b;
        }
        out_a = Dispersion{sq_a, down_a};
        out_b = Dispersion{sq_b, down_b};
    }

    // A strategy without trades leaves both trade averages undefined.
    BacktestResult empty_summary(double initial_capital)
    {
        BacktestResult r{};
        r.final_equity         = initial_capital;
        r.total_return         = 0.0;
        r.annualized_vol       = 0.0;
        r.sharpe_ratio         = 0.0;
        r.sortino_ratio        = kNaN;
        r.max_drawdown         = 0.0;
        r.calmar_ratio         = kNaN;
        r.num_trades           = 0;
        r.win_rate             = kNaN;
        r.profit_factor        = kNaN;
        r.avg_trade_return_pct = kNaN;
        return r;
    }

    BacktestResult summary_result(const SummaryInputs& in, const SummaryPass1& p1,
                                  const Dispersion& disp)
    {
        BacktestResult r = empty_summary(in.initial_capital);
        const double initial_capital  = in.initial_capital;
        const double periods_per_year = in.periods_per_year;
        // n (size_t) used directly below rather than narrowed to int -- n
        // can exceed INT_MAX for a large series.
        const std::size_t n   = in.n;
        const double      n_d = static_cast<double>(n);
        const double      mdd = p1.mdd;

        r.final_equity = p1.equity;
        r.total_return = (r.final_equity - initial_capital) / initial_capital;
        r.max_drawdown = mdd;

        if (n > 1 && initial_capital > 0.0) {
            const double abs_mdd = std::abs(mdd);
            // N level observations span N-1 return INTERVALS, not N. Python
            // was corrected to (len-1)/periods_per_year; this kernel still
            // divided by n, so the two backends disagreed about the same
            // backtest -- measured at 4.01% relative divergence on a 21-bar
            // series, 1.79% at 63 and 0.51% at 252. Negligible on long
            // histories, material on the short windows a walk-forward fold
            // actually uses.
            const double elapsed_years =
                static_cast<double>(n - 1) / periods_per_year;
            double ann_ret;
            if (r.final_equity <= 0.0) {
                // A wiped-out position has no real compound growth rate:
                // (final/initial) <= 0 raised to a fractional power is NaN.
                // Python reports -1.0 (total loss, -100%/yr) and computes
                // Calmar from it; this branch used to be skipped entirely,
                // leaving calmar_ratio at its 0.0 default -- so the same
                // wiped-out backtest scored 0.0 natively (reads as
                // "neutral") against -1.0 in Python.
                ann_ret = -1.0;
            } else {
                ann_ret = std::pow(r.final_equity / initial_capital,
                                   1.0 / elapsed_years) - 1.0;
            }
            r.calmar_ratio =
                (abs_mdd > 0.0) ? ann_ret / abs_mdd : undefined_ratio(ann_ret);
        }

        const double mean_excess = p1.sum_excess / n_d;
        const double sample_std =
            (n > 1) ? std::sqrt(disp.sum_sq / (n_d - 1.0)) : 0.0;
        r.annualized_vol = sample_std * std::sqrt(periods_per_year);
        // NaN, NOT 0.0, when there is no dispersion -- matching
        // metrics/risk_metrics.py::sharpe_ratio, whose comment states the
        // reason: "zero would read as 'no edge', which is a measurement. It
        // is undefined." The divergence was not cosmetic. In backtest_grid a
        // no-trade combination scored 0.0 natively and sorted ABOVE
        // genuinely losing combinations, where in Python it sorts to the
        // bottom as NaN -- so the two backends ranked the same grid
        // differently. The identical bug class was found and fixed for
        // CALMAR in this file and missed here.
        r.sharpe_ratio   = (sample_std > 0.0)
            ? (mean_excess / sample_std) * std::sqrt(periods_per_year) : kNaN;
        if (in.fin.on && p1.after_bar0.flat(n)) r.sharpe_ratio = kNaN;

        const double down_dev =
            std::sqrt(disp.down_sq_sum / n_d) * std::sqrt(periods_per_year);
        r.sortino_ratio = (down_dev > 0.0)
            ? (mean_excess * periods_per_year) / down_dev
            : undefined_ratio(mean_excess);

        // ── Trade statistics ─────────────────────────────────────────────
        r.num_trades = numerics::checked_narrow_to_int(
            static_cast<std::size_t>(p1.num_trades), "run_strategy_summary: num_trades");
        if (r.num_trades > 0) {
            r.win_rate           = static_cast<double>(p1.n_wins) / r.num_trades;
            r.profit_factor      = profit_factor_of(p1.gross_win, p1.gross_loss);
            r.avg_trade_return_pct = p1.sum_tr / r.num_trades;
        }
        return r;
    }

    template <bool kCurve = false>
    BacktestResult summary_of(const SummaryInputs& in, const double* signals,
                              double* returns = nullptr, double* curve = nullptr)
    {
        if (in.n == 0) return empty_summary(in.initial_capital);
        return dispatch_fill(in.intraday != nullptr, in.fin.on,
                             [&](auto two_leg, auto financed) {
            constexpr bool kTwoLeg   = decltype(two_leg)::value;
            constexpr bool kFinanced = decltype(financed)::value;
            if constexpr (kCurve) curve[0] = in.initial_capital;
            const SummaryPass1 p1 = summary_pass1<kTwoLeg, kFinanced, kCurve>(
                in, signals, curve, returns);
            const Dispersion disp = summary_pass2<kTwoLeg, kFinanced, kCurve>(
                in, signals, p1.sum_r / static_cast<double>(in.n));
            return summary_result(in, p1, disp);
        });
    }

    // Two tests, pass 2 in one walk over the bars: see the note above
    // SummaryInputs.
    void summary_of_two(const SummaryInputs& in, const double* signals_a,
                        const double* signals_b, BacktestResult& out_a,
                        BacktestResult& out_b)
    {
        if (in.n == 0) {
            out_a = out_b = empty_summary(in.initial_capital);
            return;
        }
        dispatch_fill(in.intraday != nullptr, in.fin.on,
                      [&](auto two_leg, auto financed) {
            constexpr bool kTwoLeg   = decltype(two_leg)::value;
            constexpr bool kFinanced = decltype(financed)::value;
            const double n_d = static_cast<double>(in.n);
            const SummaryPass1 p1_a = summary_pass1<kTwoLeg, kFinanced>(in, signals_a);
            const SummaryPass1 p1_b = summary_pass1<kTwoLeg, kFinanced>(in, signals_b);
            Dispersion disp_a, disp_b;
            summary_pass2_two<kTwoLeg, kFinanced>(in, signals_a, p1_a.sum_r / n_d, disp_a,
                                                  signals_b, p1_b.sum_r / n_d, disp_b);
            out_a = summary_result(in, p1_a, disp_a);
            out_b = summary_result(in, p1_b, disp_b);
        });
    }
}

template <bool kCurve>
static BacktestResult single_strategy(
    const double* prices,
    const double* signals,
    std::size_t   n,
    double initial_capital,
    double commission_pct,
    double slippage_pct,
    double periods_per_year,
    const double* ref_prices,
    double risk_free_rate,
    const StrategyFinancing& financing,
    double* curve = nullptr)
{
    if (n == 0) return empty_summary(initial_capital);
    const PerBarFinancing fin =
        per_bar_financing(financing, periods_per_year, risk_free_rate);
    BarTerms terms(prices, ref_prices, n, fin);
    const SummaryInputs in{terms.first, terms.intraday, terms.excess, n,
                           initial_capital, commission_pct + slippage_pct,
                           periods_per_year, fin};
    if constexpr (kCurve) {
        // For C++ callers, allocate only after BarTerms validates the workspace.
        std::vector<double> owned;
        if (!curve) {
            owned.resize(n);
            curve = owned.data();
        }
        auto result = summary_of<true>(in, signals, terms.first, curve);
        result.equity_curve.swap(owned);
        return result;
    } else {
        return summary_of(in, signals);
    }
}

BacktestResult run_strategy_into(
    const double* prices,
    const double* signals,
    std::size_t   n,
    double initial_capital,
    double commission_pct,
    double slippage_pct,
    double periods_per_year,
    const double* ref_prices,
    double risk_free_rate,
    const StrategyFinancing& financing,
    double* equity)
{
    if (n && !equity)
        throw std::invalid_argument("run_strategy_into: missing equity buffer");
    return single_strategy<true>(prices, signals, n, initial_capital, commission_pct,
        slippage_pct, periods_per_year, ref_prices, risk_free_rate, financing, equity);
}

BacktestResult run_strategy(
    const double* prices,
    const double* signals,
    std::size_t   n,
    double initial_capital,
    double commission_pct,
    double slippage_pct,
    double periods_per_year,
    const double* ref_prices,
    double risk_free_rate,
    const StrategyFinancing& financing)
{
    return single_strategy<true>(prices, signals, n, initial_capital, commission_pct,
        slippage_pct, periods_per_year, ref_prices, risk_free_rate, financing);
}

BacktestResult run_strategy_summary(
    const double* prices,
    const double* signals,
    std::size_t   n,
    double initial_capital,
    double commission_pct,
    double slippage_pct,
    double periods_per_year,
    const double* ref_prices,
    double risk_free_rate,
    const StrategyFinancing& financing)
{
    return single_strategy<false>(prices, signals, n, initial_capital, commission_pct,
        slippage_pct, periods_per_year, ref_prices, risk_free_rate, financing);
}

// ── run_portfolio_simulation ─────────────────────────────────────────────────
//
// A faithful port of backtest/portfolio_engine.py's per-bar loop, restricted
// to its own vectorized fast path (see backtest.hpp for why). Every formula
// below is the Python one, in the same order, so the two agree bit for bit:
// the arithmetic per bar is unchanged and only where the running state lives
// is different -- scalars and a dense shares vector here, Python floats and
// NumPy calls there.

std::size_t run_portfolio_simulation(
    const double* close,
    const double* exec_prices,
    const double* weights,
    const long long* rebal_bars,
    const double* day_gaps,
    std::size_t   n_bars,
    std::size_t   n_tickers,
    std::size_t   n_rebal,
    const PortfolioCosts& costs,
    double* out_equity,
    double* out_cash,
    double* out_gross,
    double* out_net,
    double* out_rebal,
    double* out_peak_position,
    PortfolioSimError* err,
    const double* dollar_volume,
    const double* volatility,
    PortfolioFinancing* out_financing,
    const PortfolioRates* rates,
    double* out_borrow_by_asset)
{
    if (err) *err = PortfolioSimError{};
    if (out_peak_position) *out_peak_position = 0.0;
    // The borrow each ticker paid, accumulated here whether or not the
    // caller asked for it, so the arithmetic never depends on the request.
    std::vector<double> borrow_by_asset(n_tickers, 0.0);
    struct BorrowOut {
        double* dst;
        const std::vector<double>& src;
        ~BorrowOut() { if (dst) std::copy(src.begin(), src.end(), dst); }
    } borrow_out{out_borrow_by_asset, borrow_by_asset};
    // Totals accumulate here and are copied out on every return path, so an
    // early stop still reports what accrued up to it.
    PortfolioFinancing fin_totals{};
    struct FinancingOut {
        PortfolioFinancing* dst;
        const PortfolioFinancing& src;
        ~FinancingOut() { if (dst) *dst = src; }
    } fin_out{out_financing, fin_totals};
    // Every output element is defined on every return path. The loop below
    // writes a bar only once it is marked and a rebalance row only once it
    // executes, so an early stop left every later bar -- and a next_open
    // trigger on the last bar left its rebalance row -- as whatever the
    // caller's buffer held. From Python that was numpy's recycled memory:
    // measured, a failing run returned the PREVIOUS run's equity curve in
    // its tail. NaN is what "this bar was never reached" reads as. O(n_bars)
    // against a loop that is O(n_bars * n_tickers).
    if (out_rebal) std::fill_n(out_rebal, n_rebal * 3, kNaN);
    if (out_equity) std::fill_n(out_equity, n_bars, kNaN);
    if (out_cash) std::fill_n(out_cash, n_bars, kNaN);
    if (out_gross) std::fill_n(out_gross, n_bars, kNaN);
    if (out_net) std::fill_n(out_net, n_bars, kNaN);
    if (n_bars == 0) return 0;

    // Two rates, selected per order by the sign of delta. The spread is
    // crossed whichever way the trade goes, so slippage is in both.
    const double buy_cost_rate  = costs.commission_pct + costs.slippage_pct;
    const double sell_cost_rate = costs.sell_commission_pct + costs.slippage_pct;

    // Whether this configuration is one the Python engine would have run
    // through its SCALAR loop. It matters beyond which costs apply: the
    // scalar path subtracts cash per ticker while the vectorized path
    // accumulates and subtracts twice, and floating-point addition is not
    // associative, so matching the wrong one puts the two engines a few
    // ULPs apart on every bar. This kernel therefore mirrors whichever
    // branch the Python would have taken.
    const bool per_share  = costs.commission_model == kCommissionPerShare;
    const bool adv_capped = costs.max_adv_participation > 0.0;
    const bool needs_volume = adv_capped || costs.use_impact_model;
    const bool scalar_mode  = per_share || needs_volume;
    double cash = costs.initial_capital;
    std::vector<double> shares(n_tickers, 0.0);
    // Short membership changes only at fills. Keep the indices in ticker
    // order so cash and fee sums have exactly their original ordering.
    std::vector<std::size_t> shorts;
    std::size_t n_short = 0;
    double marked_net = 0.0;
    double marked_gross = 0.0;
    bool marked = false;

    std::size_t next_rebal = 0;   // index into rebal_bars / weights
    std::size_t n_executed = 0;
    double      peak_position = 0.0;

    // For kFillNextOpen a rebalance decided at bar b executes at bar b+1.
    bool        pending        = false;
    std::size_t pending_row    = 0;

    auto fail = [&](int status, std::size_t bar, int ticker, double value) {
        if (err) *err = PortfolioSimError{status, bar, ticker, value};
    };

    // Applies one rebalance row at `bar`, executing at exec_prices[bar].
    // Returns false (and fills `err`) if the account cannot continue.
    auto apply_rebalance = [&](std::size_t row, std::size_t bar,
                               std::size_t trigger_bar) -> bool {
        const double* px = exec_prices + bar * n_tickers;
        const double* w  = weights + row * n_tickers;

        double equity_now = cash;
        for (std::size_t i = 0; i < n_tickers; ++i) equity_now += shares[i] * px[i];

        double turnover_notional = 0.0;
        double cash_delta = 0.0;   // accumulated separately, then applied once,
                                   // matching the Python's two np.sum() calls
        double cost_total = 0.0;
        for (std::size_t i = 0; i < n_tickers; ++i) {
            const double price = px[i];
            const bool bad = !numerics::is_finite(price) || price <= 0.0;
            if (bad && std::abs(w[i]) > 1e-12) {
                // A zero target needs no valid price to size -- there is
                // nothing to buy -- so only a nonzero weight is an error.
                fail(kPortfolioBadExecPrice, bar, static_cast<int>(i), price);
                return false;
            }
            const double target = bad ? 0.0 : equity_now * w[i] / price;
            const double delta  = target - shares[i];
            // Zero-size trade: an unchanged target costs nothing and
            // generates no turnover. Same 1e-9 rule as the Python.
            if (std::abs(delta) > 1e-9) {
                const double notional = std::abs(delta) * price;
                turnover_notional += notional;

                if (!scalar_mode) {
                    cash_delta += delta * price;
                    // delta < 0 is a sale: reducing a long and extending a
                    // short both pay the sell rate. Same rule as the Python,
                    // which selects on the same sign.
                    cost_total += notional
                                * (delta < 0.0 ? sell_cost_rate : buy_cost_rate);
                    shares[i] = target;
                    continue;
                }

                // ── the scalar path, in the Python's own order ───────────
                // Commission and spread are separate products rather than
                // one combined rate, because the Python's scalar branch adds
                // `commission + spread + impact` and n*c + n*s is not n*(c+s)
                // in floating point.
                const std::size_t src = trigger_bar * n_tickers + i;

                if (needs_volume) {
                    const double adv = dollar_volume[src];
                    if (!numerics::is_finite(adv) || adv <= 0.0) {
                        fail(kPortfolioBadDollarVolume, bar,
                             static_cast<int>(i), adv);
                        return false;
                    }
                    // Checked before the cost is priced, and before cash
                    // moves, because the Python raises here and a kernel
                    // that charged the trade first would leave the account
                    // in a state the Python never reaches.
                    if (adv_capped) {
                        const double participation = notional / adv;
                        if (participation >
                            costs.max_adv_participation + 1e-9) {
                            fail(kPortfolioAdvBreach, bar,
                                 static_cast<int>(i), participation);
                            return false;
                        }
                    }
                }

                double cost;
                if (per_share) {
                    // A per-ORDER floor. The zero-size trade was already
                    // skipped above, so the floor cannot be charged to a
                    // ticker that is not trading.
                    cost = std::max(std::abs(delta) * costs.per_share_rate,
                                    costs.min_commission);
                } else {
                    cost = notional
                         * (delta < 0.0 ? costs.sell_commission_pct
                                        : costs.commission_pct);
                }
                cost += notional * costs.slippage_pct;

                if (costs.use_impact_model) {
                    const double vol = volatility[src];
                    if (!numerics::is_finite(vol) || vol < 0.0) {
                        fail(kPortfolioBadVolatility, bar,
                             static_cast<int>(i), vol);
                        return false;
                    }
                    const double adv = dollar_volume[src];
                    // sqrt_impact_bps multiplies by 1e4 and impact_cost
                    // divides it straight back out; neither survives here.
                    cost += notional * costs.impact_coefficient * vol
                          * std::sqrt(notional / adv);
                }

                // Per ticker, in the Python scalar loop's order.
                cash -= delta * price;
                cash -= cost;
            }
            shares[i] = target;
        }
        if (!scalar_mode) {
            cash -= cash_delta;
            cash -= cost_total;
        }

        // The three post-trade invariants all interrogate the signed market
        // value of each position, so it is formed once.
        double equity_after = cash;
        double gross_after  = 0.0;
        double max_abs_pos  = 0.0;
        double net_after    = 0.0;
        std::size_t n_pos   = 0;
        n_short = 0;
        for (std::size_t i = 0; i < n_tickers; ++i) {
            const double v = shares[i] * px[i];
            net_after += v;
            n_pos += std::abs(shares[i]) > 1e-9;
            if (!shorts.empty()) {
                // At most i previous entries can have been short. Store
                // speculatively to avoid a branch on every long/short sign.
                shorts[n_short] = i;
                n_short += shares[i] < 0.0;
            }
            equity_after += v;
            const double av = std::abs(v);
            gross_after += av;
            if (av > max_abs_pos) max_abs_pos = av;
        }

        if (equity_after <= 0.0) {
            fail(kPortfolioInsolventAtRebalance, bar, -1, equity_after);
            return false;
        }

        // Compared against equity_now (the actual sizing basis), not
        // equity_after: costs shrink equity_after below equity_now on every
        // trade, which would push the reported ratio over a boundary limit
        // with no sizing bug involved.
        if (equity_now > 0.0) {
            const double realized_gross = gross_after / equity_now;
            if (realized_gross > costs.max_gross_leverage + 1e-9) {
                fail(kPortfolioLeverageBreach, bar, -1, realized_gross);
                return false;
            }
            const double realized_max_pos =
                (n_tickers > 0) ? (max_abs_pos / equity_now) : 0.0;
            if (realized_max_pos > costs.max_position_pct + 1e-9) {
                fail(kPortfolioPositionBreach, bar, -1, realized_max_pos);
                return false;
            }
        }

        if (out_rebal) {
            double* r = out_rebal + n_executed * 3;
            r[0] = (equity_after > 0.0) ? turnover_notional / equity_after : 0.0;
            r[1] = (equity_after > 0.0) ? gross_after / equity_after : 0.0;
            r[2] = static_cast<double>(n_pos);
        }
        // Only reuse marks when the execution and closing arrays are
        // identical. A fill at a different price must still mark to close.
        // net_after starts at zero, unlike equity_after which starts at cash.
        if (close == exec_prices) {
            marked = true;
            marked_gross = gross_after;
            marked_net = net_after;
            if (max_abs_pos > peak_position) peak_position = max_abs_pos;
        }
        ++n_executed;
        return true;
    };

    const bool segregated = costs.segregated_short_proceeds;
    // Each bar's rates and each ticker's borrow fee: the arrays a financing
    // spec resolved to when given, the scalar terms otherwise. The scalar
    // shorthand handed in as arrays is the scalar on every element, so the
    // two read the same doubles.
    const double* credit_rates = rates ? rates->credit : nullptr;
    const double* debit_rates  = rates ? rates->debit : nullptr;
    const double* rebate_rates = rates ? rates->rebate : nullptr;
    const double* borrow_rates = rates ? rates->borrow_bps : nullptr;
    auto credit_at = [&](std::size_t bar) {
        return credit_rates ? credit_rates[bar] : costs.cash_rate;
    };
    auto debit_at = [&](std::size_t bar) {
        return debit_rates ? debit_rates[bar] : costs.margin_interest_rate;
    };
    auto rebate_at = [&](std::size_t bar) {
        return rebate_rates ? rebate_rates[bar] : costs.short_rebate_rate;
    };
    auto borrow_at = [&](std::size_t i) {
        return borrow_rates ? borrow_rates[i] : costs.borrow_fee_bps;
    };
    // One fee for the whole book is charged on its summed notional, as it
    // always was; fees that differ are charged ticker by ticker.
    bool any_borrow = false;
    bool uniform_borrow = true;
    const double first_bps = (n_tickers > 0) ? borrow_at(0) : 0.0;
    for (std::size_t i = 0; i < n_tickers; ++i) {
        const double bps = borrow_at(i);
        if (bps > 0.0) any_borrow = true;
        if (bps != first_bps) uniform_borrow = false;
    }
    if (any_borrow || segregated) shorts.resize(n_tickers);
    bool any_rate = false;
    for (std::size_t bar = 0; bar < n_bars && !any_rate; ++bar)
        any_rate = credit_at(bar) != 0.0 || debit_at(bar) != 0.0 ||
                   rebate_at(bar) != 0.0;
    // Whether any balance accrues anything. With every rate at zero and the
    // proceeds in cash the block below never runs, which is what keeps a
    // zero-rate run bit for bit what it always was.
    const bool financing = any_borrow || any_rate || segregated;
    const double basis = costs.day_basis;

    for (std::size_t bar = 0; bar < n_bars; ++bar) {
        const double* cp = close + bar * n_tickers;
        marked = false;

        // ── Financing, on the position carried INTO this bar ──────────────
        // Before today's rebalance changes it, and on the actual elapsed
        // calendar days, so a weekend gap accrues three days rather than one.
        // Not on bar 0, where the account opens with nothing carried in (the
        // block always came to zero there). The Python loop's expressions,
        // in its order.
        if (financing && bar > 0) {
            const double days = day_gaps[bar];
            double short_value = 0.0;
            if (any_borrow || segregated) {
                // The fee is LINEAR in notional, so summing the short book
                // first and scaling once is the same quantity as scaling
                // each short separately.
                for (std::size_t j = 0; j < n_short; ++j) {
                    const std::size_t i = shorts[j];
                    short_value += std::abs(shares[i] * cp[i]);
                }
            }
            // What earns or pays interest: all of the cash, or under
            // segregated proceeds the cash less the short book the lender
            // is holding.
            const double free_cash = segregated ? cash - short_value : cash;
            double charged = 0.0;
            if (free_cash < 0.0)
                charged = std::abs(free_cash) * debit_at(bar) * (days / basis);
            double daily_cost = charged;
            double borrow = 0.0;
            if (any_borrow && short_value > 0.0) {
                // Each short's own fee, for the per-ticker totals and, when
                // the fees differ, for the charge itself.
                double per_ticker = 0.0;
                for (std::size_t j = 0; j < n_short; ++j) {
                    const std::size_t i = shorts[j];
                    const double fee = std::abs(shares[i] * cp[i]) *
                                       (borrow_at(i) / 10'000.0) * (days / basis);
                    borrow_by_asset[i] += fee;
                    per_ticker += fee;
                }
                borrow = uniform_borrow
                    ? short_value * (first_bps / 10'000.0) * (days / basis)
                    : per_ticker;
                daily_cost += borrow;
            }
            cash -= daily_cost;
            double credited = 0.0;
            const double credit_rate = credit_at(bar);
            if (credit_rate != 0.0 && free_cash > 0.0) {
                credited = free_cash * credit_rate * (days / basis);
                cash += credited;
            }
            double rebate = 0.0;
            const double rebate_rate = rebate_at(bar);
            if (segregated && rebate_rate != 0.0 && short_value > 0.0) {
                rebate = short_value * rebate_rate * (days / basis);
                cash += rebate;
            }
            if (free_cash < 0.0)
                fin_totals.debit_balance_years += std::abs(free_cash) * (days / basis);
            fin_totals.interest_charged  += charged;
            fin_totals.borrow_charged    += borrow;
            fin_totals.interest_credited += credited;
            fin_totals.rebate_credited   += rebate;
        }

        // ── Deferred next_open execution from the previous bar ────────────
        if (costs.fill == kFillNextOpen && pending) {
            // Filled at `bar`, decided at the bar before it.
            if (!apply_rebalance(pending_row, bar, bar - 1)) return n_executed;
            pending = false;
        }

        // ── A rebalance triggering at this bar ────────────────────────────
        while (next_rebal < n_rebal &&
               rebal_bars[next_rebal] < static_cast<long long>(bar)) {
            ++next_rebal;  // a trigger before the first bar cannot execute
        }
        if (next_rebal < n_rebal &&
            rebal_bars[next_rebal] == static_cast<long long>(bar)) {
            if (costs.fill == kFillNextOpen) {
                // Defer to the following bar's Open. A trigger on the LAST
                // bar never executes, which is what the Python does too.
                pending = true;
                pending_row = next_rebal;
            } else {
                if (!apply_rebalance(next_rebal, bar, bar)) return n_executed;
            }
            ++next_rebal;
        }

        // ── Mark to Close ─────────────────────────────────────────────────
        double position_value = 0.0;
        double gross = 0.0;
        if (marked) {
            position_value = marked_net;
            gross = marked_gross;
        } else {
            for (std::size_t i = 0; i < n_tickers; ++i) {
                const double v = shares[i] * cp[i];
                position_value += v;
                const double av = std::abs(v);
                gross += av;
                if (av > peak_position) peak_position = av;
            }
        }
        const double equity = cash + position_value;

        // A position that drifts to zero equity purely from price moves is
        // just as meaningless to keep marking as one that goes insolvent AT
        // a rebalance -- same fail-fast rationale.
        if (equity <= 0.0) {
            out_equity[bar] = equity;
            out_cash[bar]   = cash;
            out_gross[bar]  = gross;
            out_net[bar]    = position_value;
            if (out_peak_position) *out_peak_position = peak_position;
            fail(kPortfolioInsolventAtBar, bar, -1, equity);
            return n_executed;
        }

        if (out_peak_position) *out_peak_position = peak_position;
        out_equity[bar] = equity;
        out_cash[bar]   = cash;
        out_gross[bar]  = gross;
        out_net[bar]    = position_value;
    }

    return n_executed;
}


// ── batch_run_strategy ────────────────────────────────────────────────────────
//
// Each test index t is fully independent: its summary is a pure function of
// its own (signals_flat + t*n) slice and the bar terms every test
// shares, which are formed once before the region and only read inside it.
// No shared mutable state and no RNG -- unlike simulate_forward_paths_into
// (monte_carlo.cpp), no per-thread setup is needed before the loop, so the
// simpler combined `#pragma omp parallel for` form is correct here (that
// file's nested `#pragma omp parallel { ... #pragma omp for ... }` form
// exists specifically to declare a thread-local RNG once per thread, which
// this loop has no equivalent need for). The loop runs over PAIRS of tests,
// t = 2p and 2p+1, the last one alone when the count is odd: pass 2 of the
// two runs in one walk (summary_of_two), each test's sums in its own order,
// so which tests share a walk -- and so the thread count -- never reaches a
// result. `results` must be pre-sized via resize() and written through
// indexed assignment -- reserve()+push_back() is not thread-safe across
// concurrent writers.
std::vector<BacktestResult> batch_backtest_crossover(
    const double* prices,
    const double* indicators,
    std::size_t   n,
    std::size_t   n_unique,
    const int*    pair_idx,
    std::size_t   num_combos,
    double initial_capital,
    double commission_pct,
    double slippage_pct,
    double periods_per_year,
    const double* ref_prices,
    double risk_free_rate,
    const StrategyFinancing& financing)
{
    std::vector<BacktestResult> results(num_combos);
    if (n == 0 || num_combos == 0) return results;

    // ── Everything that can throw happens HERE, before the region ──────────
    //
    // batch_run_strategy hoists exactly this check with a comment explaining
    // why: run_strategy_summary calls numerics::checked_narrow_to_int, which
    // throws, and an exception escaping an OpenMP structured block is
    // undefined behaviour (in practice, process termination). This function
    // calls the same kernel from its own parallel region and did not hoist
    // anything -- the precedent was set and then not followed.
    (void)numerics::checked_narrow_to_int(n, "batch_backtest_crossover: bars per test");

    // Row indices are validated here too, rather than skipped inside the
    // loop. The old in-loop `continue` left that combination's result
    // default-constructed, which is NOT a neutral result: every real result
    // reports sortino_ratio and profit_factor as +inf when there is no
    // downside and no losing trade, while a value-initialised BacktestResult
    // reports 0.0 for both. A silently zeroed row is indistinguishable from
    // a genuinely flat strategy. An out-of-range row is a caller error, so
    // it is now named as one, before any thread has started.
    for (std::size_t i = 0; i < num_combos; ++i) {
        const int fast_row = pair_idx[i * 2];
        const int slow_row = pair_idx[i * 2 + 1];
        if (fast_row < 0 || slow_row < 0 ||
            static_cast<std::size_t>(fast_row) >= n_unique ||
            static_cast<std::size_t>(slow_row) >= n_unique) {
            throw std::invalid_argument(
                "batch_backtest_crossover: pair_idx row " + std::to_string(i) +
                " references an indicator row outside [0, " +
                std::to_string(n_unique) + ").");
        }
    }

    // The bar terms every combination reads, formed here where an
    // allocation that throws is still safe.
    const PerBarFinancing fin =
        per_bar_financing(financing, periods_per_year, risk_free_rate);
    const BarTerms terms(prices, ref_prices, n, fin);
    const SummaryInputs in{terms.first, terms.intraday, terms.excess, n,
                           initial_capital, commission_pct + slippage_pct,
                           periods_per_year, fin};

    // Combination ti's signal into `signal`.
    auto build_signal = [&](std::size_t ti, double* signal) {
        const double* fast =
            indicators + static_cast<std::size_t>(pair_idx[ti * 2]) * n;
        const double* slow =
            indicators + static_cast<std::size_t>(pair_idx[ti * 2 + 1]) * n;
        for (std::size_t i = 0; i < n; ++i) {
            // A NaN on either side (warm-up) makes the comparison false,
            // which is exactly what the pandas `fast > slow` produces.
            signal[i] = (fast[i] > slow[i]) ? 1.0 : 0.0;
        }
    };
    // Combinations 2p and 2p+1 (2p alone when it is the last), with
    // `signals` holding room for two.
    auto run_pair = [&](std::size_t p, double* signals) {
        const std::size_t ta = 2 * p;
        build_signal(ta, signals);
        if (ta + 1 < num_combos) {
            build_signal(ta + 1, signals + n);
            summary_of_two(in, signals, signals + n, results[ta], results[ta + 1]);
        } else {
            results[ta] = summary_of(in, signals);
        }
    };

    const std::size_t num_pairs    = (num_combos + 1) / 2;
    const long long   num_pairs_ll = static_cast<long long>(num_pairs);

    // Each pair of combinations is independent, and each thread needs
    // exactly one two-signal buffer for the whole run -- allocated ONCE per
    // thread rather than per pair.
    //
    // That allocation is still INSIDE the structured block, which the
    // previous comment here claimed to have avoided ("a per-iteration
    // allocation inside an OpenMP region is [...] a correctness hazard,
    // since a std::bad_alloc escaping a structured block is undefined") --
    // moving it from the loop body to the region prologue changed when it
    // happens, not whether an escape is possible. With `n` up to 100,000
    // bars this is a real ~1.6 MB allocation per thread, so the flag below
    // makes the guarantee true instead of merely asserted: nothing
    // propagates out of the region, and the failure is rethrown outside it.
    bool region_error = false;
#ifdef _OPENMP
    const sqt::omp_policy::parallel_call omp_call(num_pairs, 2 * n, sqt::omp_policy::cost::batch_backtest_crossover);
#pragma omp parallel reduction(||: region_error) \
    if(omp_call.parallel()) \
    num_threads(omp_call.threads())
    {
        std::vector<double> signals;
        try {
            signals.assign(2 * n, 0.0);
        } catch (...) {
            region_error = true;
        }
#pragma omp for schedule(guided)
        for (long long p = 0; p < num_pairs_ll; ++p) {
            if (region_error) continue;  // this thread's buffer never allocated
            try {
                run_pair(static_cast<std::size_t>(p), signals.data());
            } catch (...) {
                region_error = true;
            }
        }
    }
#else
    std::vector<double> signals(2 * n, 0.0);
    for (long long p = 0; p < num_pairs_ll; ++p)
        run_pair(static_cast<std::size_t>(p), signals.data());
#endif
    if (region_error) {
        throw std::runtime_error(
            "batch_backtest_crossover: a worker thread failed (most likely "
            "std::bad_alloc on its per-thread signal buffer); rethrown here, "
            "outside the parallel region, because letting it escape the "
            "structured block is undefined behaviour.");
    }
    return results;
}

std::vector<BacktestResult> batch_run_strategy(
    const double* prices,
    const double* signals_flat,
    std::size_t   n,
    std::size_t   num_tests,
    double initial_capital,
    double commission_pct,
    double slippage_pct,
    double periods_per_year,
    const double* ref_prices,
    double risk_free_rate,
    const StrategyFinancing& financing)
{
    std::vector<BacktestResult> results(num_tests);

    // run_strategy_summary() calls numerics::checked_narrow_to_int(), which
    // THROWS on overflow -- and it is invoked from inside the parallel region
    // below. An exception that escapes an OpenMP structured block is
    // undefined behavior (the spec requires it to be caught by the same
    // thread inside the same region); in practice it terminates the process.
    // num_trades is bounded by n, so validating n here -- once, before the
    // region, where a throw is safe -- makes that inner narrowing
    // unreachable rather than merely unlikely.
    (void)numerics::checked_narrow_to_int(n, "batch_run_strategy: bars per test");

    // The bar terms every test reads, formed here for the same
    // reason: an allocation that throws is safe outside the region.
    const PerBarFinancing fin =
        per_bar_financing(financing, periods_per_year, risk_free_rate);
    const BarTerms terms(prices, ref_prices, n, fin);
    const SummaryInputs in{terms.first, terms.intraday, terms.excess, n,
                           initial_capital, commission_pct + slippage_pct,
                           periods_per_year, fin};

    // Tests 2p and 2p+1, the last alone when the count is odd (see the
    // note above batch_backtest_crossover). Signed loop variable: MSVC's
    // OpenMP 2.0 canonical-for-loop form requires a signed integer
    // induction variable, not std::size_t.
    const std::size_t num_pairs    = (num_tests + 1) / 2;
    const long long   num_pairs_ll = static_cast<long long>(num_pairs);

#ifdef _OPENMP
    // Work-based, not count-based: two tiny backtests cost more in thread
    // startup than they save, and this library often runs inside something
    // already parallel. See sqt::omp_policy.
    const sqt::omp_policy::parallel_call omp_call(num_pairs, 2 * n, sqt::omp_policy::cost::batch_run_strategy);
    #pragma omp parallel for schedule(guided) \
        if(omp_call.parallel()) \
        num_threads(omp_call.threads())
#endif
    for (long long p = 0; p < num_pairs_ll; ++p) {
        const std::size_t ta = 2 * static_cast<std::size_t>(p);
        const double* signals_a = signals_flat + ta * n;
        if (ta + 1 < num_tests) {
            summary_of_two(in, signals_a, signals_a + n, results[ta], results[ta + 1]);
        } else {
            results[ta] = summary_of(in, signals_a);
        }
    }
    return results;
}

}  // namespace sqt
