#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/signal_state_machines.hpp"

#include "sqt/numerics.hpp"
#include "sqt/isa_dispatch.hpp"

namespace sqt {

void donchian_state_machine_into(
    const double* SQT_RESTRICT close,
    const double* SQT_RESTRICT entry_max,
    const double* SQT_RESTRICT exit_min,
    std::size_t   n,
    double* SQT_RESTRICT       out)
{
    unsigned in_pos = 0;
    std::size_t i = 0;
    if (n >= 4 && detect_isa_features().avx2) {
        i = n - n % 4;
        in_pos = detail::donchian_avx2(close, entry_max, exit_min, i, out);
    }
    // Either missing band suppresses both transitions. Applying the exit
    // last also keeps a flat channel's common boundary from opening a trade.
    for (; i < n; ++i) {
        const unsigned valid = static_cast<unsigned>(!numerics::is_nan(entry_max[i])) &
                               static_cast<unsigned>(!numerics::is_nan(exit_min[i]));
        const unsigned enter = static_cast<unsigned>(close[i] >= entry_max[i]) & valid;
        const unsigned exit  = static_cast<unsigned>(close[i] <= exit_min[i]) & valid;
        in_pos = (in_pos | enter) & (exit ^ 1u);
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
    unsigned in_pos = 0;
    std::size_t i = 0;
    // A NaN in price or VWAP already makes both comparisons false.
    const double scale = 1.0 - entry_threshold;
    if (n >= 4 && detect_isa_features().avx2) {
        i = n - n % 4;
        in_pos = detail::vwap_avx2(close, vwap, scale, i, out);
    }
    for (; i < n; ++i) {
        const unsigned enter = static_cast<unsigned>(close[i] <= vwap[i] * scale);
        const unsigned stay  = static_cast<unsigned>(!(close[i] >= vwap[i]));
        in_pos = (in_pos | enter) & stay;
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
