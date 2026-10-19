#include "ppp_antenna.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace rinexpy_native {
namespace {
using Vec = std::array<double, 3>;
constexpr double PI = 3.14159265358979323846;
constexpr double MISSING = std::numeric_limits<double>::quiet_NaN();

inline Vec xyz(const double* p) { return {p[0], p[1], p[2]}; }

inline Vec operator*(double scale, const Vec& v) {
    return {scale * v[0], scale * v[1], scale * v[2]};
}

inline Vec operator+(const Vec& a, const Vec& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

inline Vec operator-(const Vec& a, const Vec& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

inline double dot(const Vec& a, const Vec& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline Vec cross(const Vec& a, const Vec& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

inline Vec unit(const Vec& v, double minimum = 0.0) {
    const double length = std::sqrt(dot(v, v));
    if (!(length > minimum)) return {MISSING, MISSING, MISSING};
    return {v[0]/length, v[1]/length, v[2]/length};
}

// ANTEX NOAZI rows clamp at the two extremes of the common nadir grid.
inline double interpolate(double cosine, const double* angle, const double* row,
                          std::size_t width) {
    if (!std::isfinite(cosine)) return MISSING;
    const double degrees = std::acos(std::clamp(cosine, -1.0, 1.0)) * (180.0 / PI);
    const auto end = angle + width;
    const auto upper = std::lower_bound(angle, end, degrees);
    if (upper == angle) return row[0];
    if (upper == end) return row[width - 1];
    const auto j = upper - angle;
    const double w = (degrees - angle[j - 1]) / (angle[j] - angle[j - 1]);
    return row[j - 1] * (1 - w) + row[j] * w;
}

inline double wind_up(const Vec& sx, const Vec& sy, const Vec& rx, const Vec& ry,
                      const Vec& los, double previous) {
    // Additive Wu correction, with the direction pointing to the satellite.
    const auto k = unit(los);
    const auto projected = sx - dot(k, sx) * k;
    auto transmitter = projected + cross(k, sy);
    if (dot(transmitter, transmitter) < 1e-28) transmitter = projected;
    const auto receiver = rx - dot(k, rx) * k - cross(k, ry);
    const double x = dot(transmitter, receiver);
    const double y = dot(k, cross(transmitter, receiver));
    if ((x == 0 && y == 0) || !std::isfinite(x) || !std::isfinite(y)) return previous;
    const double phase = std::atan2(y, x) / (2 * PI);
    return phase + std::nearbyint(previous - phase);
}

struct Bracket {
    std::size_t lo, hi;
    double weight;
};

inline Bracket bracket(const double* axis, std::size_t size, double point) {
    if (point <= axis[0] || size == 1) return {0, 0, 0.0};
    if (point >= axis[size-1]) return {size-1, size-1, 0.0};
    const auto upper = std::lower_bound(axis, axis + size, point);
    const auto hi = static_cast<std::size_t>(upper - axis);
    if (*upper == point) return {hi, hi, 0.0};
    const double w = (point - axis[hi-1]) / (axis[hi] - axis[hi-1]);
    return {hi-1, hi, w};
}

inline double blend(const double* row, const Bracket& z) {
    if (z.lo == z.hi) return row[z.lo];
    return row[z.lo] * (1 - z.weight) + row[z.hi] * z.weight;
}
}  // namespace

void receiver_pcv(
        const double* azimuth, const double* elevation, std::size_t n,
        const double* zen_axis, std::size_t width, const double* az_axis,
        std::size_t height, const double* grid, const double* noazi, double* result) {
    for (std::size_t i = 0; i < n; ++i) {
        const double zenith = 90.0 - elevation[i];
        if (!std::isfinite(zenith)) {
            result[i] = MISSING;
            continue;
        }
        if (zenith < 0 || zenith > 90) {
            result[i] = 0;
            continue;
        }
        const Bracket z = bracket(zen_axis, width, zenith);
        double mm = 0;
        if (height && std::isfinite(azimuth[i])) {
            double direction = std::fmod(azimuth[i], 360.0);
            if (direction < 0) direction += 360.0;
            const Bracket a = bracket(az_axis, height, direction);
            mm = blend(grid + a.lo * width, z);
            if (a.lo != a.hi) {
                mm = mm * (1 - a.weight) + blend(grid + a.hi * width, z) * a.weight;
            }
        } else if (noazi) {
            mm = blend(noazi, z);
        }
        result[i] = mm * 1e-3;
    }
}

void ppp_antenna_effects(
        const double* position, const double* receiver, const double* sun,
        const double* rx_x, const double* rx_y, const double* previous,
        const std::int32_t* index, const double* offsets, const double* angle,
        const double* variations, std::size_t n, std::size_t width,
        double* corrected, double* pcv, double* cycles) {
    const Vec station = xyz(receiver), light = xyz(sun);
    for (std::size_t i = 0; i < n; ++i) {
        const Vec orbit = xyz(position + 3*i);
        const Vec z = unit(-1.0 * orbit);
        const Vec y = unit(cross(z, light), 1e-14);
        const Vec x = cross(y, z);
        Vec target = orbit;
        if (index) {
            const auto row = static_cast<std::size_t>(index[i]);
            const auto offset = xyz(offsets + 3*row);
            // Purely radial offsets stay defined at a yaw singularity.
            Vec correction = offset[2] * z;
            if (offset[0] != 0 || offset[1] != 0) {
                correction = offset[0] * x + offset[1] * y + correction;
            }
            target = orbit + correction;
            const Vec toward = station - orbit;
            const double range = std::sqrt(dot(toward, toward));
            pcv[i] = range > 0 ? interpolate(dot(z, toward) / range, angle,
                                             variations + width*row, width) : MISSING;
        }
        std::copy(target.begin(), target.end(), corrected + 3*i);
        if (previous) {
            cycles[i] = wind_up(x, y, xyz(rx_x), xyz(rx_y), target - station, previous[i]);
        }
    }
}
}  // namespace rinexpy_native
