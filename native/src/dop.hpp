#pragma once

#include <cstddef>

namespace rinexpy_native {

// Inputs are [epochs, satellites, 3] positions, one or more receiver
// triples and their ECEF-to-ENU rotation matrices. Output is [epochs, 5]
// GDOP, PDOP, HDOP, VDOP and TDOP. False requests a block SVD instead.
bool dop_qr(const double* positions, const double* receivers, const double* rotations,
            std::size_t epochs, std::size_t satellites, bool fixed, double min_up,
            double* output);

}  // namespace rinexpy_native
