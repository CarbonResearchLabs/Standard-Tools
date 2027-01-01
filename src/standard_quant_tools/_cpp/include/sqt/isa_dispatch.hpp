#pragma once

namespace sqt {

// Lazily-detected CPU feature flags, used to select between a portable
// scalar kernel and an ISA-specific one at runtime -- so a single wheel/
// build can safely use AVX2 where the actual runtime CPU supports it,
// without baking in an assumption about the build machine's own CPU the
// way the opt-in SQT_NATIVE_ARCH compile flag does.
struct IsaFeatures {
    bool avx2;  // Usable AVX2 + FMA, required by rolling_beta_reduce_avx2.
    bool fma;
};

namespace detail {

// Keep CPUID decoding independent of the native probes so a test can
// reproduce inconsistent feature masks from a virtual machine. Read XCR0
// only when the CPU and OS both advertise XSAVE and the CPU supports AVX.
template <class ReadXcr0>
inline IsaFeatures decode_x86_isa(unsigned leaf1_ecx, unsigned leaf7_ebx,
                                  ReadXcr0 read_xcr0) {
    constexpr unsigned required = (1u << 26) | (1u << 27) | (1u << 28);
    if ((leaf1_ecx & required) != required) return {false, false};
    // Both SSE (bit 1) and YMM (bit 2) must survive context switches.
    if ((read_xcr0() & 0x6ULL) != 0x6ULL) return {false, false};
    const bool fma = (leaf1_ecx & (1u << 12)) != 0;
    const bool avx2 = (leaf7_ebx & (1u << 5)) != 0;
    return {avx2 && fma, fma};
}

}  // namespace detail

// Thread-safe (C++11 magic static), computed once on first call via CPUID
// (plus an OSXSAVE/XGETBV check that the OS has actually enabled AVX
// register-state saving -- CPUID alone can report hardware support even
// when it hasn't). Always returns {false, false} on non-x86 architectures
// (ARM/Apple Silicon, etc.), where CPUID/XGETBV don't exist. Returned by
// value (not by reference) since the struct is two bools -- trivially
// cheap to copy, and by-value avoids ever exposing a reference into
// mutable override state shared across threads.
// Real detection cannot be exercised on a non-AVX2 machine in this
// project's own CI/dev environment -- see force_isa_features_for_testing()
// below for the only practical way to test the scalar-fallback path here.
IsaFeatures detect_isa_features();

// Process-wide test mask. An override can disable features, never enable
// instructions the processor or OS does not support. Published atomically
// as one state so concurrent readers see a coherent dispatch decision.
void force_isa_features_for_testing(IsaFeatures f);

// Restores real CPUID-based detection after a force_isa_features_for_testing()
// call -- test cleanup.
void reset_isa_features_override_for_testing();

}  // namespace sqt
