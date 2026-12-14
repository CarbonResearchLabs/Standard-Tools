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
    bool in_pos = false;
    for (std::size_t i = 0; i < n; ++i) {
        const bool valid = !(numerics::is_nan(entry_max[i]) | numerics::is_nan(exit_min[i]));
        const bool enter = close[i] >= entry_max[i];
        const bool leave = close[i] <= exit_min[i];
        const bool next  = (in_pos & !leave) | (!in_pos & enter);
        in_pos = (valid & next) | (!valid & in_pos);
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
    // Branch-free for the reason the Donchian loop above is.
    bool in_pos = false;
    for (std::size_t i = 0; i < n; ++i) {
        const bool valid = !numerics::is_nan(vwap[i]);
        const bool enter = close[i] <= vwap[i] * (1.0 - entry_threshold);
        const bool leave = close[i] >= vwap[i];
        const bool next  = (in_pos & !leave) | (!in_pos & enter);
        in_pos = (valid & next) | (!valid & in_pos);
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
