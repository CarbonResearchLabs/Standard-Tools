#include "sqt/fp_contract.hpp"  // first: no contraction in this unit
#include "sqt/libm_exp.hpp"

#include <cmath>

namespace sqt {

void libm_exp_into(const double* x, std::size_t n, double* out) {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0; i < n; ++i) out[i] = std::exp(x[i]);
}

}  // namespace sqt
