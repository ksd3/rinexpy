#pragma once

#include <array>
#include <cstddef>

namespace rinexpy_native {

// One receiver, epoch and GPS broadcast model. All angles are degrees,
// sow is GPS seconds of week and delays are in L1 code metres.
void klobuchar_epoch(
    const std::array<double, 4>& alpha, const std::array<double, 4>& beta,
    double latitude, double longitude, const double* azimuth, const double* elevation,
    double sow, std::size_t n, double* delays);

}  // namespace rinexpy_native
