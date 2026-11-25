// Lagrange SP3 interpolation kernel implementation.

#include "lagrange_sp3.hpp"

#include <algorithm>
#include <array>

namespace rinexpy_native {

namespace {

// Integer differences keep ns precision on modern absolute timestamps.
// Taking the magnitude in unsigned arithmetic also works across 1970.
inline double tick_delta(std::int64_t a, std::int64_t b) noexcept {
    const auto x = static_cast<std::uint64_t>(a);
    const auto y = static_cast<std::uint64_t>(b);
    return a >= b ? static_cast<double>(x - y) : -static_cast<double>(y - x);
}

// With up to 16 nodes, products of 15 integer differences are safe in
// double even for (2^64 - 1) ns differences. Larger orders retain the
// ratio-by-ratio method to avoid forming very large intermediate products.
constexpr std::size_t max_factored = 16;
using Scratch = std::array<double, max_factored>;

void denominators(const std::int64_t* times, std::size_t span, Scratch& inverse) noexcept {
    for (std::size_t i = 0; i < span; ++i) {
        double product = 1.0;
        for (std::size_t j = 0; j < span; ++j) {
            if (i != j) product *= tick_delta(times[i], times[j]);
        }
        inverse[i] = 1.0 / product;
    }
}

void basis(const std::int64_t* times, std::size_t span, std::int64_t q,
           const Scratch& inverse, Scratch& weights) noexcept {
    // Product over j != i is the product before i times the product after i.
    // This is linear per query after computing the per-window denominators.
    Scratch gap;
    for (std::size_t i = 0; i < span; ++i) gap[i] = tick_delta(q, times[i]);
    weights[0] = 1.0;
    for (std::size_t i = 1; i < span; ++i) weights[i] = weights[i - 1] * gap[i - 1];
    double after = 1.0;
    for (std::size_t i = span - 1; i > 0; --i) {
        weights[i] = weights[i] * after * inverse[i];
        after *= gap[i];
    }
    weights[0] = after * inverse[0];
}

double ratio_weight(const std::int64_t* times, std::size_t span,
                    std::size_t i, std::int64_t q) noexcept {
    double weight = 1.0;
    for (std::size_t j = 0; j < span; ++j) {
        if (i != j) weight *= tick_delta(q, times[j]) / tick_delta(times[i], times[j]);
    }
    return weight;
}

}  // namespace

void interpolate_sp3_lagrange(const std::int64_t* src_t,
                              const double* pos,
                              std::size_t n_src,
                              std::size_t n_sv,
                              const std::int64_t* query,
                              std::size_t n_q,
                              std::size_t span,
                              double* out) noexcept {
    span = std::min(span, n_src);
    const std::size_t stride = n_sv * 3;
    if (!span || !n_sv) {
        std::fill_n(out, n_q * stride, 0.0);
        return;
    }

    Scratch inverse, weights;
    std::size_t previous = n_src;
    for (std::size_t qi = 0; qi < n_q; ++qi) {
        const std::int64_t q = query[qi];
        double* row = out + qi * stride;
        const auto it = std::lower_bound(src_t, src_t + n_src, q);
        const std::size_t idx = static_cast<std::size_t>(it - src_t);
        if (idx < n_src && *it == q) {
            // Avoid 0 * NaN when neighbouring positions are missing.
            std::copy_n(pos + idx * stride, stride, row);
            continue;
        }
        const std::size_t lo = std::min(idx > span / 2 ? idx - span / 2 : 0, n_src - span);
        const std::int64_t* times = src_t + lo;
        if (span <= max_factored) {
            if (lo != previous) {
                denominators(times, span, inverse);
                previous = lo;
            }
            basis(times, span, q, inverse, weights);
        }

        const double* first = pos + lo * stride;
        if (n_sv == 1 && span <= max_factored) {
            // Transmit times differ by satellite. These calls usually
            // process one satellite over many thousands of epochs.
            double x = 0, y = 0, z = 0;
            for (std::size_t i = 0; i < span; ++i) {
                x += weights[i] * first[3 * i];
                y += weights[i] * first[3 * i + 1];
                z += weights[i] * first[3 * i + 2];
            }
            row[0] = x;
            row[1] = y;
            row[2] = z;
            continue;
        }
        if (span == 11 && n_sv >= 4) {
            // The default order allows compilers to unroll the inner
            // product and vectorize over neighbouring XYZ components.
            for (std::size_t k = 0; k < stride; ++k) {
                double sum = 0.0;
                for (std::size_t i = 0; i < 11; ++i) sum += weights[i] * first[i * stride + k];
                row[k] = sum;
            }
            continue;
        }
        std::fill_n(row, stride, 0.0);
        for (std::size_t i = 0; i < span; ++i) {
            const double w = span <= max_factored ? weights[i] : ratio_weight(times, span, i, q);
            const double* node = first + i * stride;
            for (std::size_t k = 0; k < stride; ++k) row[k] += w * node[k];
        }
    }
}

}  // namespace rinexpy_native
