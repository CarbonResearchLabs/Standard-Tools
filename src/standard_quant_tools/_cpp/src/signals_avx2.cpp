#include "sqt/fp_contract.hpp"
#include "sqt/signal_state_machines.hpp"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace sqt::detail {

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
namespace {

// Four transitions in chronological order, with bar zero in the low bit.
// Adding "stay" and "enter" computes all four positions as carry bits.
// A hold (1+0) propagates the incoming bit, an entry (1+1) always sets
// the next bit, and an exit (0+0) always clears it. Masking entry with
// stay gives an exit priority when both comparisons are true.
inline unsigned write_positions(__m256d entry, __m256d exit, unsigned in_pos, double* out)
{
    const unsigned stay  = 15u ^ static_cast<unsigned>(_mm256_movemask_pd(exit));
    const unsigned enter = stay & static_cast<unsigned>(_mm256_movemask_pd(entry));
    const unsigned sum   = stay + enter + in_pos;

    // A sum bit is the XOR of its two operands and its incoming carry.
    // Recover carries 1..4, then expand to exactly +0.0 or 1.0 per lane.
    const auto carries = _mm256_set1_epi64x(sum ^ stay ^ enter);
    const auto bits = _mm256_and_si256(carries, _mm256_set_epi64x(16, 8, 4, 2));
    const auto mask = _mm256_cmpgt_epi64(bits, _mm256_setzero_si256());
    _mm256_storeu_pd(out, _mm256_and_pd(_mm256_castsi256_pd(mask), _mm256_set1_pd(1.0)));
    return sum >> 4;
}

}  // namespace

SQT_NOINLINE unsigned donchian_avx2(
    const double* close, const double* entry_max, const double* exit_min,
    std::size_t n, double* SQT_RESTRICT out)
{
    unsigned in_pos = 0;
    for (std::size_t i = 0; i < n; i += 4) {
        const auto price = _mm256_loadu_pd(close + i);
        const auto high  = _mm256_loadu_pd(entry_max + i);
        const auto low   = _mm256_loadu_pd(exit_min + i);
        const auto valid = _mm256_cmp_pd(high, low, _CMP_ORD_Q);
        const auto enter = _mm256_and_pd(valid, _mm256_cmp_pd(price, high, _CMP_GE_OQ));
        const auto exit  = _mm256_and_pd(valid, _mm256_cmp_pd(price, low, _CMP_LE_OQ));
        in_pos = write_positions(enter, exit, in_pos, out + i);
    }
    return in_pos;
}

SQT_NOINLINE unsigned vwap_avx2(
    const double* close, const double* vwap, double scale,
    std::size_t n, double* SQT_RESTRICT out)
{
    unsigned in_pos = 0;
    const auto factor = _mm256_set1_pd(scale);
    for (std::size_t i = 0; i < n; i += 4) {
        const auto price = _mm256_loadu_pd(close + i);
        const auto mean  = _mm256_loadu_pd(vwap + i);
        const auto enter = _mm256_cmp_pd(price, _mm256_mul_pd(mean, factor), _CMP_LE_OQ);
        const auto exit  = _mm256_cmp_pd(price, mean, _CMP_GE_OQ);
        in_pos = write_positions(enter, exit, in_pos, out + i);
    }
    return in_pos;
}

#else
// The non-x86 dispatcher never calls these functions.
SQT_NOINLINE unsigned donchian_avx2(
    const double*, const double*, const double*, std::size_t, double*) { return 0; }
SQT_NOINLINE unsigned vwap_avx2(
    const double*, const double*, double, std::size_t, double*) { return 0; }
#endif

}  // namespace sqt::detail
