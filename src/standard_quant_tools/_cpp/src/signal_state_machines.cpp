#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/signal_state_machines.hpp"

#include "sqt/numerics.hpp"

namespace sqt {

void donchian_state_machine_into(
    const double* SQT_RESTRICT close,
    const double* SQT_RESTRICT entry_max,
    const double* SQT_RESTRICT exit_min,
    std::size_t   n,
    double* SQT_RESTRICT       out)
{
    // Branch-free: a bar whose bands are NaN (warmup) carries the position
    // held, otherwise a flat book enters on the breakout and a long one
    // leaves on the exit band. Written as masks rather than if/else and
    // std::isnan because MSVC compiled those to a jump that goes either way
    // from bar to bar and a call into the C runtime per bar, which left
    // this loop at a third of numba's speed (Documentation/16_performance.md,
    // the fourth and fifth findings).
    //
    // The state is an unsigned and the step is in_pos = k ^ (in_pos & m),
    // with k and m taken from the bar's own compares: one AND and one XOR
    // on the carried chain instead of a run of setcc on bools, which ran the
    // loop 1.5x faster. On a valid bar k = enter and m = enter ^ stay, so a
    // flat book takes enter and a long one takes stay; on a warmup bar k = 0
    // and m = 1, so the position carries.
    unsigned in_pos = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const unsigned valid = static_cast<unsigned>(
            !(numerics::is_nan(entry_max[i]) | numerics::is_nan(exit_min[i])));
        const unsigned stay  = static_cast<unsigned>(!(close[i] <= exit_min[i]));
        // At a flat channel's common boundary only the exit may fire.
        const unsigned enter = static_cast<unsigned>(close[i] >= entry_max[i]) & stay;
        in_pos = (enter & valid) ^ (in_pos & ((enter ^ stay) | (valid ^ 1u)));
        out[i] = static_cast<double>(in_pos);
    }
}

std::vector<double> donchian_state_machine(
    const double* close,
    const double* entry_max,
    const double* exit_min,
    std::size_t   n)
{
    std::vector<double> values(n, 0.0);
    donchian_state_machine_into(close, entry_max, exit_min, n, values.data());
    return values;
}

void vwap_reversion_state_machine_into(
    const double* SQT_RESTRICT close,
    const double* SQT_RESTRICT vwap,
    double        entry_threshold,
    std::size_t   n,
    double* SQT_RESTRICT       out)
{
    // Branch-free, with the two-operation step, for the reasons the
    // Donchian loop above gives.
    unsigned in_pos = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const unsigned valid = static_cast<unsigned>(!numerics::is_nan(vwap[i]));
        const unsigned stay  = static_cast<unsigned>(!(close[i] >= vwap[i]));
        const unsigned enter = static_cast<unsigned>(close[i] <= vwap[i] * (1.0 - entry_threshold)) & stay;
        in_pos = (enter & valid) ^ (in_pos & ((enter ^ stay) | (valid ^ 1u)));
        out[i] = static_cast<double>(in_pos);
    }
}

std::vector<double> vwap_reversion_state_machine(
    const double* close,
    const double* vwap,
    double        entry_threshold,
    std::size_t   n)
{
    std::vector<double> values(n, 0.0);
    vwap_reversion_state_machine_into(close, vwap, entry_threshold, n, values.data());
    return values;
}

}  // namespace sqt
