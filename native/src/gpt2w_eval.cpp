// GPT2w per-corner reductions from Böhm et al. (2015), doi:10.1007/s10291-014-0403-7.
#include "gpt2w_eval.hpp"

#include <cmath>

namespace rinexpy_native {

void gpt2w_surface(const double* const* cells, double wy, double wx, double days,
                   double height, bool seasonal, bool legacy, double* out) noexcept {
    // All eight fields in all four cells share this phase.
    constexpr double tau = 6.283185307179586;
    const double theta = (days / 365.25) * tau;
    const double c1 = seasonal ? std::cos(theta) : 0.0;
    const double s1 = seasonal ? std::sin(theta) : 0.0;
    const double c2 = seasonal ? std::cos(2 * theta) : 0.0;
    const double s2 = seasonal ? std::sin(2 * theta) : 0.0;
    const auto harmonic = [=](const double* a) {
        return a[0] + a[1] * c1 + a[2] * s1 + a[3] * c2 + a[4] * s2;
    };

    // Legacy custom grids already use hPa, kg/kg, K/m and unscaled VMF1
    // coefficients. The official file uses Pa, g/kg, K/km and 10^3 a.
    const double scale = legacy ? 1.0 : 0.001;
    double corner[4][9];
    for (int i = 0; i < 4; ++i) {
        const auto* cell = cells[i];
        const auto* met = cell + (legacy ? 2 : 0);
        const auto* geoid = cell + (legacy ? 0 : 20);
        const auto* vmf = cell + (legacy ? 32 : 22);
        const double p = harmonic(met) * (legacy ? 1.0 : 0.01);
        const double t = harmonic(met + 5);
        const double q = harmonic(met + 10) * scale;
        const double lapse = harmonic(met + 15) * scale;
        const double decrease = harmonic(cell + (legacy ? 27 : 32));
        const double dh = height - geoid[0] - geoid[1];
        const double tv = t * (1.0 + 0.6077 * q);
        const double ratio = std::exp(-(9.80665 * 0.028965) / (8.3143 * tv) * dh);
        const double vapor = q * p / (0.622 + 0.378 * q);
        auto* row = corner[i];
        row[0] = p * ratio;
        row[1] = t + lapse * dh;
        row[2] = vapor * std::pow(ratio, decrease + 1.0);
        row[3] = harmonic(vmf) * scale;
        row[4] = harmonic(vmf + 5) * scale;
        row[5] = lapse;
        row[6] = geoid[0];
        row[7] = harmonic(cell + (legacy ? 22 : 37));
        row[8] = decrease;
    }

    // Pressure and humidity vary nonlinearly with local terrain height.
    // Interpolate only after bringing each sample to the station.
    for (int i = 0; i < 9; ++i) {
        const double a = corner[0][i] * (1.0 - wx) + corner[1][i] * wx;
        const double b = corner[2][i] * (1.0 - wx) + corner[3][i] * wx;
        out[i] = a * (1.0 - wy) + b * wy;
    }
}

}  // namespace rinexpy_native
