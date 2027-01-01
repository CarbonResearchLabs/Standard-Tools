#pragma once
#include <cstddef>

namespace sqt {
// Each row is a vector of independent standard normals. drift is cumulative
// log drift at the observation dates, scale is the per-interval diffusion.
// Produce adjacent (+z,-z) rows of dimension 3. Prices are relative to spot.
// For averages: terminal, arithmetic and geometric average (exclude t=0).
// For extrema: terminal, minimum and maximum (include t=0).
void option_path_pairs(const double* shocks, const double* drift, const double* scale,
                       std::size_t pairs, std::size_t steps, bool averages, double* out);
}  // namespace sqt
