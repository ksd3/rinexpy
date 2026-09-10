#pragma once

#include <cstddef>
#include <cstdint>

namespace rinexpy_native {

// Ground antenna pattern values are millimetres on an azimuth-by-zenith
// grid. A null noazi disables fallback for missing azimuths.
void receiver_pcv(
    const double* azimuth, const double* elevation, std::size_t n,
    const double* zen_axis, std::size_t width, const double* az_axis,
    std::size_t height, const double* grid, const double* noazi, double* result);

// All coordinates are ECEF metres. An empty previous-cycle array
// disables wind-up, a null index leaves the centre-of-mass orbit intact.
void ppp_antenna_effects(
    const double* position, const double* receiver, const double* sun,
    const double* rx_x, const double* rx_y, const double* previous,
    const std::int32_t* index, const double* offsets, const double* angle,
    const double* variations, std::size_t n, std::size_t width,
    double* corrected, double* pcv, double* cycles);

}  // namespace rinexpy_native
