#pragma once

#include <cstddef>

namespace rinexpy_native {

// All satellite vectors are n x 3 in ECEF metres and derivatives per
// second. A null delay selects the supplied receiver clock for all links.
void ppp_transmit_positions(
    const double* receiver, const double* position, const double* velocity,
    const double* acceleration, const double* delay, double receiver_clock,
    std::size_t n, double* output, double* relativity);

}  // namespace rinexpy_native
