#pragma once

#include <cstddef>

namespace rinexpy_native {

// Two contiguous rows of hydrostatic and wet factors for one station.
// Each triple provides the continued fraction coefficients at this epoch.
void troposphere_mapping(
    const double* elevation_deg, std::size_t n, double altitude_m,
    double ah, double bh, double ch, double aw, double bw, double cw,
    double* output);

}  // namespace rinexpy_native
