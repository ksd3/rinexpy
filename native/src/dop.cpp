#include "dop.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace rinexpy_native {
namespace {

// Compact the usable rows directly into column-major storage. Every
// retained direction has one east, north, up and receiver-clock term.
std::size_t geometry(const double* sv, const double* rx, const double* rotation,
                     std::size_t satellites, double min_up, double* columns[]) {
    std::size_t count = 0;
    for (std::size_t j = 0; j < satellites; ++j) {
        const double* xyz = sv + 3*j;
        if (xyz[0] == 0 && xyz[1] == 0 && xyz[2] == 0) continue;
        double x = xyz[0] - rx[0], y = xyz[1] - rx[1], z = xyz[2] - rx[2];
        const double length = std::hypot(std::hypot(x, y), z);
        if (!(length > 0.0) || !std::isfinite(length)) continue;
        x /= length;
        y /= length;
        z /= length;
        const double up = rotation[6]*x + rotation[7]*y + rotation[8]*z;
        if (!(up >= min_up)) continue;
        columns[0][count] = rotation[0]*x + rotation[1]*y + rotation[2]*z;
        columns[1][count] = rotation[3]*x + rotation[4]*y + rotation[5]*z;
        columns[2][count] = up;
        columns[3][count] = 1.0;
        ++count;
    }
    return count;
}

// Householder QR with column pivoting. Recompute the four short column
// norms to avoid subtracting nearly equal residual sums of squares.
// Defer marginal rank decisions to the singular-value implementation.
bool factor(double* columns[], std::size_t count, int* order) {
    const double threshold = 2.0 * count * std::numeric_limits<double>::epsilon();
    for (int k = 0; k < 4; ++k) {
        int pivot = k;
        double best = 0.0;
        for (int j = k; j < 4; ++j) {
            const double* column = columns[j];
            double norm2 = 0.0;
            for (std::size_t i = k; i < count; ++i) norm2 += column[i] * column[i];
            if (norm2 > best) {
                best = norm2;
                pivot = j;
            }
        }
        if (!(best > threshold)) return false;
        std::swap(columns[k], columns[pivot]);
        std::swap(order[k], order[pivot]);
        double* v = columns[k];
        const double diagonal = -std::copysign(std::sqrt(best), v[k]);
        v[k] -= diagonal;
        // The reflection is I + v v^T / (diagonal * v[k]).
        const double denominator = diagonal * v[k];
        for (int j = k + 1; j < 4; ++j) {
            double* column = columns[j];
            double product = 0.0;
            for (std::size_t i = k; i < count; ++i) product += v[i] * column[i];
            const double scale = product / denominator;
            for (std::size_t i = k; i < count; ++i) column[i] += scale * v[i];
        }
        v[k] = diagonal;
    }
    return true;
}

void dilution(double* columns[], const int* order, double* output) {
    // Accumulate row norms of R^-1 by solving one identity column at a
    // time. Undo the column permutation before forming local DOP values.
    double values[4]{};
    for (int j = 0; j < 4; ++j) {
        double solution[4]{};
        for (int i = j; i >= 0; --i) {
            double entry = i == j ? 1.0 : 0.0;
            for (int k = i + 1; k <= j; ++k) entry -= columns[k][i] * solution[k];
            solution[i] = entry / columns[i][i];
            values[order[i]] += solution[i] * solution[i];
        }
    }
    const double horizontal = values[0] + values[1];
    const double position = horizontal + values[2];
    output[0] = std::sqrt(position + values[3]);
    output[1] = std::sqrt(position);
    output[2] = std::sqrt(horizontal);
    output[3] = std::sqrt(values[2]);
    output[4] = std::sqrt(values[3]);
}

}  // namespace

bool dop_qr(const double* positions, const double* receivers, const double* rotations,
            std::size_t epochs, std::size_t satellites, bool fixed, double min_up,
            double* output) {
    constexpr double missing = std::numeric_limits<double>::quiet_NaN();
    if (epochs == 0) return true;
    if (satellites < 4) {
        std::fill_n(output, 5 * epochs, missing);
        return true;
    }
    std::vector<double> storage(4 * satellites);
    for (std::size_t i = 0; i < epochs; ++i) {
        const auto station = fixed ? 0 : i;
        double* columns[4];
        for (int j = 0; j < 4; ++j) columns[j] = storage.data() + j * satellites;
        const auto count = geometry(positions + 3 * satellites * i, receivers + 3 * station,
                                    rotations + 9 * station, satellites, min_up, columns);
        if (count < 4) {
            std::fill_n(output + 5 * i, 5, missing);
            continue;
        }
        int order[4] = {0, 1, 2, 3};
        if (!factor(columns, count, order)) return false;
        dilution(columns, order, output + 5 * i);
    }
    return true;
}

}  // namespace rinexpy_native
