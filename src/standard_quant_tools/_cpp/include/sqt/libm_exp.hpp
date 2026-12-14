#pragma once

#include <cstddef>

namespace sqt {

/**
 * out[i] = exp(x[i]) by the C library's own `exp`, one value at a time.
 *
 * This is the function Python's `math.exp` calls, so every value is
 * `math.exp`'s to the bit on the platform the extension was built for.
 * numpy's `np.exp` is not: on x86 machines with AVX-512 it runs its own
 * SIMD routine, which differs from the C library's in the last bit on some
 * inputs. A path that compounds one factor per step carries that bit into
 * every later value, and seeded results would then differ by machine.
 *
 * The loop is kept scalar on purpose. MSVC can replace a loop of `exp`
 * calls with its vector math library, whose results are not the C
 * runtime's either.
 */
void libm_exp_into(const double* x, std::size_t n, double* out);

}  // namespace sqt
