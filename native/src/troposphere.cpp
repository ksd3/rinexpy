#include "troposphere.hpp"

#include <cmath>
#include <limits>

namespace rinexpy_native {
namespace {

struct Fraction {
    double a, b, c;
    double numerator = 1 + a / (1 + b / (1 + c));

    double operator()(double sine) const {
        return numerator / (sine + a / (sine + b / (sine + c)));
    }
};

}  // namespace

void troposphere_mapping(
        const double* elevation_deg, std::size_t n, double altitude_m,
        double ah, double bh, double ch, double aw, double bw, double cw,
        double* output) {
    constexpr double radians = 3.14159265358979323846 / 180.0;
    const Fraction hydro{ah, bh, ch}, wet{aw, bw, cw};
    // Niell's height correction also applies to gridded VMF1 coefficients.
    const Fraction height{2.53e-5, 5.49e-3, 1.14e-3};
    const double km = altitude_m / 1000.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (elevation_deg[i] <= 0.0) {
            output[i] = output[n+i] = std::numeric_limits<double>::infinity();
            continue;
        }
        const double sine = std::sin(radians * elevation_deg[i]);
        output[i] = hydro(sine) + (1 / sine - height(sine)) * km;
        output[n+i] = wet(sine);
    }
}

}  // namespace rinexpy_native
