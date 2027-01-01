#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/isa_dispatch.hpp"

#include <atomic>

// ISA detection only makes sense (and only compiles) on x86/x64 -- CPUID
// and XGETBV are x86-specific instructions. On any other architecture
// (ARM/Apple Silicon, etc.) this whole detection path collapses to
// "AVX2 unavailable," which is correct: rolling_beta_avx2.cpp's own
// translation unit compiles to a portable non-AVX2 stub on non-x86 (see
// that file), so nothing there actually depends on this detection running.
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    #define SQT_ARCH_X86 1
    #include <intrin.h>
    #include <immintrin.h>  // _xgetbv
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    #define SQT_ARCH_X86 1
    #include <cpuid.h>
#else
    #define SQT_ARCH_X86 0
#endif

namespace sqt {

namespace {

#if SQT_ARCH_X86 && !defined(_MSC_VER)
// Portable XGETBV via inline asm. Avoids requiring this whole translation
// unit be compiled with -mxsave just to call the _xgetbv intrinsic from
// <immintrin.h> -- this file must otherwise stay free of any -m*/ISA
// compile flags, since it's the code that decides whether it's safe to use
// ISA-specific code elsewhere (rolling_beta_avx2.cpp).
unsigned long long xgetbv0() {
    unsigned int eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<unsigned long long>(edx) << 32) | eax;
}
#endif

IsaFeatures detect_isa_features_real() {
#if SQT_ARCH_X86
    unsigned leaf1_ecx = 0, leaf7_ebx = 0;
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    const int max_leaf = regs[0];
    if (max_leaf >= 1) {
        __cpuid(regs, 1);
        leaf1_ecx = static_cast<unsigned>(regs[2]);
    }
    if (max_leaf >= 7) {
        __cpuidex(regs, 7, 0);
        leaf7_ebx = static_cast<unsigned>(regs[1]);
    }
    return detail::decode_x86_isa(leaf1_ecx, leaf7_ebx, [] { return _xgetbv(0); });
#else
    unsigned int eax, ebx, ecx, edx;
    unsigned int max_leaf = __get_cpuid_max(0, nullptr);
    if (max_leaf >= 1 && __get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        leaf1_ecx = ecx;
    }
    if (max_leaf >= 7 && __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        leaf7_ebx = ebx;
    }
    return detail::decode_x86_isa(leaf1_ecx, leaf7_ebx, xgetbv0);
#endif
#else
    return {false, false};
#endif
}

// A single atomic mask avoids mixing bits from separate overrides.
// Relaxed ordering suffices because the mask publishes no other data.
constexpr unsigned kAvx2 = 1u;
constexpr unsigned kFma = 2u;
constexpr unsigned kAll = kAvx2 | kFma;
std::atomic<unsigned> g_allowed{kAll};

}  // namespace

IsaFeatures detect_isa_features() {
    static const IsaFeatures real = detect_isa_features_real();
    const unsigned mask = g_allowed.load(std::memory_order_relaxed);
    return {real.avx2 && mask == kAll, real.fma && (mask & kFma) != 0};
}

void force_isa_features_for_testing(IsaFeatures f) {
    g_allowed.store((f.avx2 ? kAvx2 : 0u) | (f.fma ? kFma : 0u),
                    std::memory_order_relaxed);
}

void reset_isa_features_override_for_testing() {
    g_allowed.store(kAll, std::memory_order_relaxed);
}

}  // namespace sqt
