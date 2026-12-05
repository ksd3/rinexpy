#include "ppp_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace rinexpy_native {

namespace {
constexpr double C = 299792458.0;
constexpr double OMEGA = 7.2921151467e-5;

inline double range(const double* point, const double* receiver) {
    const double x = point[0] - receiver[0];
    const double y = point[1] - receiver[1];
    const double z = point[2] - receiver[2];
    return std::sqrt(x * x + y * y + z * z);
}

inline double finite_coordinate(double value) {
    return std::isfinite(value) ? value : std::numeric_limits<double>::quiet_NaN();
}
}  // namespace

void receive_frame(
        const double* transmit, const double* receiver, std::size_t n,
        bool moving, double* output) {
    constexpr double factor = OMEGA / C;
    for (std::size_t i = 0; i < n; ++i) {
        const auto* sat = transmit + 3*i;
        const auto* rx = moving ? receiver + 3*i : receiver;
        const double distance = range(sat, rx);
        // First-order range correction before computing the final
        // rotation. No satellite or receiver clock enters the angle.
        const double angle = factor * (distance + factor * (sat[0]*rx[1] - sat[1]*rx[0]));
        const double c = std::cos(angle), s = std::sin(angle);
        output[3*i]   = c*sat[0] + s*sat[1];
        output[3*i+1] = c*sat[1] - s*sat[0];
        output[3*i+2] = sat[2];
    }
}

void rotate_enu(
        const double* positions, const double* receivers, const double* rotations,
        std::size_t frames, std::size_t width, bool inverse, double* output) {
    for (std::size_t i = 0; i < frames; ++i) {
        const double* receiver = receivers + 3*i;
        const double* r = rotations + 9*i;
        const double* input = positions + 3*i*width;
        double* row = output + 3*i*width;
        if (inverse) {
            for (std::size_t j = 0; j < 3*width; j += 3) {
                const double e = finite_coordinate(input[j]);
                const double n = finite_coordinate(input[j+1]);
                const double u = finite_coordinate(input[j+2]);
                row[j]   = receiver[0] + (r[0]*e + r[3]*n + r[6]*u);
                row[j+1] = receiver[1] + (r[1]*e + r[4]*n + r[7]*u);
                row[j+2] = receiver[2] + (r[2]*e + r[5]*n + r[8]*u);
            }
        } else {
            for (std::size_t j = 0; j < 3*width; j += 3) {
                // Preserve short baselines by subtracting the origin first.
                const double x = finite_coordinate(input[j] - receiver[0]);
                const double y = finite_coordinate(input[j+1] - receiver[1]);
                const double z = finite_coordinate(input[j+2] - receiver[2]);
                row[j]   = r[0]*x + r[1]*y + r[2]*z;
                row[j+1] = r[3]*x + r[4]*y + r[5]*z;
                row[j+2] = r[6]*x + r[7]*y + r[8]*z;
            }
        }
    }
}

void receiver_geometry(
        const double* receiver, const double* positions, const double* rotation,
        const double* offset_enu, std::size_t n, double* output) {
    constexpr double degrees = 57.2957795130823208768;
    for (std::size_t j = 0; j < n; ++j) {
        const double x = positions[3*j] - receiver[0];
        const double y = positions[3*j+1] - receiver[1];
        const double z = positions[3*j+2] - receiver[2];
        const double east = rotation[0]*x + rotation[1]*y + rotation[2]*z;
        const double north = rotation[3]*x + rotation[4]*y + rotation[5]*z;
        const double up = rotation[6]*x + rotation[7]*y + rotation[8]*z;
        const double horizontal = std::hypot(east, north);
        const double az = std::atan2(east, north) * degrees;
        output[j] = az < 0.0 ? az + 360.0 : az;
        output[n+j] = std::atan2(up, horizontal) * degrees;
        if (offset_enu) {
            const double length = std::hypot(horizontal, up);
            const double projection =
                east*offset_enu[0] + north*offset_enu[1] + up*offset_enu[2];
            // Zero length has the former azimuth=elevation=0 convention.
            output[2*n+j] = length == 0.0 ? offset_enu[1] : projection / length;
        }
    }
}

PrefitLimits ppp_prefit(
        const double* receiver, const double* orbit, const double* target,
        const double* elevation, double min_elevation, const double* clocks,
        const double* tropo, const double* wet, double zwd, const double* code,
        const double* phase, const double* ambiguities, const bool* tracking,
        const bool* start, double prior, std::size_t n, double* output) {
    constexpr double missing = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    PrefitLimits limits{inf, -inf, 0};
    for (std::size_t j = 0; j < n; ++j) {
        const auto* xyz = orbit + 3 * j;
        if (!std::isfinite(elevation[j]) || elevation[j] < min_elevation ||
            !std::isfinite(clocks[j]) || !std::isfinite(tropo[j]) ||
            !std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2]) ||
            (xyz[0] == 0 && xyz[1] == 0 && xyz[2] == 0)) {
            output[j] = output[n+j] = output[2*n+j] = output[3*n+j] = missing;
            continue;
        }
        output[j] = code[j];
        output[n+j] = phase[j];
        // Mask against the original orbit but compute ranges after the
        // phase centre and site displacement corrections.
        double correction = C * clocks[j] - range(target + 3*j, receiver) - tropo[j];
        if (wet) correction -= wet[j] * zwd;
        const double cc = code[j] + correction;
        const double pc = tracking && tracking[j] && !start[j]
            ? phase[j] + correction - ambiguities[j] : missing;
        output[2*n+j] = cc;
        output[3*n+j] = pc;
        // NaNs fail both comparisons and leave these bounds unchanged.
        limits.lowest_phase = std::min(limits.lowest_phase, pc);
        limits.highest_phase = std::max(limits.highest_phase, pc);
        limits.max_code_change = std::max(limits.max_code_change, std::abs(cc - prior));
    }
    return limits;
}

void ppp_transmit_positions(
        const double* receiver, const double* position, const double* velocity,
        const double* acceleration, const double* delay, double receiver_clock,
        std::size_t n, double* output, double* relativity) {
    // The first iteration starts from the measured emission time when
    // available. The median across links protects against isolated bad
    // ranges, and provides a clock for links with only phase observations.
    std::vector<double> offsets;
    if (delay) offsets.reserve(n);
    for (int step = 0; step < 3; ++step) {
        if (step == 1 && !offsets.empty()) {
            std::sort(offsets.begin(), offsets.end());
            const auto m = offsets.size();
            receiver_clock = (offsets[(m - 1) / 2] + offsets[m / 2]) * 0.5;
        }
        for (std::size_t j = 0; j < n; ++j) {
            const std::size_t i = 3 * j;
            const double dt = range((step == 0 ? position : output) + i, receiver) / C;
            const double delta = step == 0 && delay && std::abs(delay[j] - dt) < 0.5
                ? delay[j] : dt + receiver_clock;
            double tx[3], rv = 0;
            for (std::size_t axis = 0; axis < 3; ++axis) {
                const auto k = i + axis;
                tx[axis] = position[k] - delta * (velocity[k] - 0.5 * delta * acceleration[k]);
                if (step == 2) rv += tx[axis] * (velocity[k] - delta * acceleration[k]);
            }
            // Rotate only over the physical propagation interval.
            const double cosine = std::cos(OMEGA * dt), sine = std::sin(OMEGA * dt);
            output[i] = cosine * tx[0] + sine * tx[1];
            output[i + 1] = cosine * tx[1] - sine * tx[0];
            output[i + 2] = tx[2];
            if (step == 0 && delay) {
                const double offset = delay[j] - range(output + i, receiver) / C;
                if (std::abs(offset) < 0.5) offsets.push_back(offset);
            }
            if (step == 2) relativity[j] = (-2.0 / (C * C)) * rv;
        }
    }
}

}  // namespace rinexpy_native
