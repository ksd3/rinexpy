#include "ppp_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace rinexpy_native {

namespace {
constexpr double C = 299792458.0;
constexpr double OMEGA = 7.2921151467e-5;

inline double flight(const double* point, const double* receiver) {
    const double x = point[0] - receiver[0];
    const double y = point[1] - receiver[1];
    const double z = point[2] - receiver[2];
    return std::sqrt(x * x + y * y + z * z) / C;
}
}  // namespace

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
            const double dt = flight((step == 0 ? position : output) + i, receiver);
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
                const double offset = delay[j] - flight(output + i, receiver);
                if (std::abs(offset) < 0.5) offsets.push_back(offset);
            }
            if (step == 2) relativity[j] = (-2.0 / (C * C)) * rv;
        }
    }
}

}  // namespace rinexpy_native
