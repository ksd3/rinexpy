#pragma once

#include <cstddef>

namespace rinexpy_native {

struct PrefitLimits {
    double lowest_phase, highest_phase, max_code_change;
};

// Rotate n transmit ECEF positions to their receive frame using geometric
// signal travel time. A moving receiver supplies one XYZ per position.
void receive_frame(
    const double* transmit, const double* receiver, std::size_t n,
    bool moving, double* output);

// Convert a row of XYZ points per receiver between ECEF positions and
// ENU displacements, with one ECEF-to-ENU rotation per receiver.
void rotate_enu(
    const double* positions, const double* receivers, const double* rotations,
    std::size_t frames, std::size_t width, bool inverse, double* output);

// Project ECEF lines of sight into a common ENU frame. Output rows are
// azimuth and elevation in degrees and optionally antenna offset in m.
void receiver_geometry(
    const double* receiver, const double* positions, const double* rotation,
    const double* offset_enu, std::size_t n, double* output);

// Rows of output are masked code, masked phase, inferred code clocks
// and inferred continuous-phase clocks, all in metres. A null tracking
// array marks an outage. A null wet mapping disables the ZWD state.
PrefitLimits ppp_prefit(
    const double* receiver, const double* orbit, const double* target,
    const double* elevation, double min_elevation, const double* clocks,
    const double* tropo, const double* wet, double zwd, const double* code,
    const double* phase, const double* ambiguities, const bool* tracking,
    const bool* start, double prior, std::size_t n, double* output);

// All satellite vectors are n x 3 in ECEF metres and derivatives per
// second. A null delay selects the supplied receiver clock for all links.
void ppp_transmit_positions(
    const double* receiver, const double* position, const double* velocity,
    const double* acceleration, const double* delay, double receiver_clock,
    std::size_t n, double* output, double* relativity);

}  // namespace rinexpy_native
