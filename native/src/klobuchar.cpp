#include "klobuchar.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace rinexpy_native {
namespace {

inline double polynomial(const std::array<double, 4>& p, double x) {
    return p[0] + x * (p[1] + x * (p[2] + x * p[3]));
}

}  // namespace

void klobuchar_epoch(
        const std::array<double, 4>& alpha, const std::array<double, 4>& beta,
        double latitude, double longitude, const double* azimuth, const double* elevation,
        double sow, std::size_t n, double* delays) {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double pi = 3.14159265358979323846;
    if (!(std::abs(latitude) <= 90 && std::isfinite(longitude) && std::isfinite(sow))) {
        std::fill_n(delays, n, nan);
        return;
    }
    // IS-GPS-200 Figure 20-4. Receiver and ionospheric coordinates are
    // semicircles. The local clock is periodic over one solar day.
    const double lat = latitude / 180, lon = longitude / 180;
    for (std::size_t i = 0; i < n; ++i) {
        if (!(elevation[i] >= 0.0 && elevation[i] <= 90 && std::isfinite(azimuth[i]))) {
            delays[i] = nan;
            continue;
        }
        const double el = elevation[i] / 180;
        const double az = azimuth[i] * (pi / 180);
        const double psi = 0.0137 / (el + 0.11) - 0.022;
        const double phi = std::clamp(lat + psi * std::cos(az), -0.416, 0.416);
        const double lam = lon + psi * std::sin(az) / std::cos(phi * pi);
        const double mag = phi + 0.064 * std::cos((lam - 1.617) * pi);
        double local = std::fmod(43200.0 * lam + sow, 86400.0);
        if (local < 0) local += 86400.0;
        const double amp = polynomial(alpha, mag);
        const double period = std::max(72000.0, polynomial(beta, mag));
        const double phase = 2 * pi * (local - 50400.0) / period;
        double delay = 5e-9;
        if (std::abs(phase) < 1.57 && amp > 0) {
            const double square = phase * phase;
            delay += amp * (1 + square * (-0.5 + square / 24.0));
        }
        const double x = 0.53 - el;
        delays[i] = 299792458.0 * (1 + 16 * x * x * x) * delay;
    }
}

}  // namespace rinexpy_native
