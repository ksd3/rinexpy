#pragma once

#include <cstddef>

namespace rinexpy_native {

// Classical slant formula for one station's pressure and wet term.
void saastamoinen_slant(
    const double* elevation_deg, std::size_t n, double zenith_hpa, double* output);

// Two contiguous rows of hydrostatic and wet factors for one station.
// Each triple provides the continued fraction coefficients at this epoch.
void troposphere_mapping(
    const double* elevation_deg, std::size_t n, double altitude_m,
    double ah, double bh, double ch, double aw, double bw, double cw,
    double* output);

}  // namespace rinexpy_native
