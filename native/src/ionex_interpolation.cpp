// Bilinear spatial and linear temporal interpolation (IONEX 1.0, eqs. 2-3).
#include "ionex_interpolation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rinexpy_native {
namespace {

using Index = std::ptrdiff_t;
using Stamp = std::int64_t;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();
constexpr double ns_per_degree = 86400e9 / 360;

struct Bracket {
    Index low, high;
    double weight;
};

inline double span(double high, double low) noexcept { return high - low; }

// Subtract before converting to double so epochs one nanosecond apart
// remain distinct even far from 1970. The arguments are ordered, making
// an unsigned difference correct even if a span crosses the signed limit.
inline double span(Stamp high, Stamp low) noexcept {
    return static_cast<double>(static_cast<std::uint64_t>(high) -
                               static_cast<std::uint64_t>(low));
}

template <class T>
struct Axis {
    IonexSeries<T> values;
    Index last;
    T start, end;
    double scale;

    explicit Axis(IonexSeries<T> series)
        : values(series), last(series.size - 1) {
        if (last < 0) {
            throw std::invalid_argument("IONEX axes must be nonempty");
        }
        start = values[0];
        end = values[last];
        if (!std::isfinite(start) || !std::isfinite(end)) {
            throw std::invalid_argument("IONEX coordinates must be finite");
        }
        for (Index i = 1; i <= last; ++i) {
            if (!(values[i] > values[i - 1])) {
                throw std::invalid_argument("IONEX axes must increase strictly");
            }
        }
        scale = last ? static_cast<double>(last) / span(end, start) : 0.;
    }

    bool locate(T x, Bracket& result) const noexcept {
        if (!(start <= x && x <= end)) return false;
        if (x == end) {
            result = {last, last, 0.};
            return true;
        }

        // Most IONEX axes are uniform. Estimate a cell in constant time,
        // then check its actual bounds. Binary search covers missing epochs,
        // irregular subsets and roundoff near a grid node.
        const double position = span(x, start) * scale;
        Index low = position >= 0. && position < last ? static_cast<Index>(position) : 0;
        if (x < values[low] || x > values[low + 1]) {
            low = 0;
            Index high = last;
            while (high - low > 1) {
                const Index mid = low + (high - low) / 2;
                if (values[mid] <= x) low = mid;
                else high = mid;
            }
        }
        const T left = values[low], right = values[low + 1];
        // A missing neighbor must never contaminate an exact node.
        if (x == left) result = {low, low, 0.};
        else if (x == right) result = {low + 1, low + 1, 0.};
        else result = {low, low + 1, span(x, left) / span(right, left)};
        return true;
    }
};

bool locate_longitude(const Axis<double>& axis, double x, bool seam, Bracket& col) noexcept {
    if (x < axis.start || x > axis.end) {
        x = std::fmod(x - axis.start, 360.);
        if (x < 0.) x += 360.;
        x += axis.start;
        if (seam && x > axis.end && x <= axis.start + 360.) {
            col = {axis.last, 0, (x - axis.end) / (axis.start - axis.end + 360.)};
            return true;
        }
    }
    return axis.locate(x, col);
}

double bilinear(const IonexGrid& grid, Index epoch, Bracket row, Bracket col) noexcept {
    const double* map = grid.data + epoch * grid.time_stride;
    auto sample = [&](Index latitude) {
        const double* line = map + latitude * grid.lat_stride;
        const double first = line[col.low * grid.lon_stride];
        if (col.low == col.high) return first;
        return first * (1. - col.weight) + line[col.high * grid.lon_stride] * col.weight;
    };
    const double first = sample(row.low);
    if (row.low == row.high) return first;
    return first * (1. - row.weight) + sample(row.high) * row.weight;
}

}  // namespace

void interpolate_ionex_kernel(
    IonexSeries<Stamp> times, IonexSeries<double> lat, IonexSeries<double> lon,
    IonexGrid grid, IonexSeries<Stamp> stamps,
    IonexSeries<double> latitude, IonexSeries<double> longitude,
    double max_gap_ns, bool seam, bool rotate, double* out) {
    const Axis<Stamp> epochs(times);
    const Axis<double> rows(lat), columns(lon);
    if (epochs.start == std::numeric_limits<Stamp>::min() || !(max_gap_ns > 0.)) {
        throw std::invalid_argument("invalid IONEX start time or gap limit");
    }
    if (seam && (columns.last == 0 || columns.end - columns.start >= 360.)) {
        throw std::invalid_argument("invalid IONEX seam");
    }

    for (Index i = 0; i < stamps.size; ++i) {
        out[i] = missing;
        const Stamp t = stamps[i];
        const double x = longitude[i];
        Bracket time, row, col;
        if (!epochs.locate(t, time) || !rows.locate(latitude[i], row) || !std::isfinite(x))
            continue;
        if (time.low == time.high) {
            if (locate_longitude(columns, x, seam, col))
                out[i] = bilinear(grid, time.low, row, col);
            continue;
        }
        const Stamp before = times[time.low], after = times[time.high];
        if (span(after, before) > max_gap_ns) continue;
        const double x0 = rotate ? x + span(t, before) / ns_per_degree : x;
        if (!locate_longitude(columns, x0, seam, col)) continue;
        const double first = bilinear(grid, time.low, row, col);
        if (rotate && !locate_longitude(columns, x - span(after, t) / ns_per_degree, seam, col))
            continue;
        const double second = bilinear(grid, time.high, row, col);
        out[i] = first * (1. - time.weight) + second * time.weight;
    }
}

void interpolate_ionex_sites_kernel(
    IonexSeries<Stamp> times, const double* table, std::size_t n_sites,
    IonexSeries<Stamp> stamps, double max_gap_ns, double* out) {
    const Axis<Stamp> epochs(times);
    if (epochs.start == std::numeric_limits<Stamp>::min() || !(max_gap_ns > 0.)) {
        throw std::invalid_argument("invalid IONEX start time or gap limit");
    }
    for (Index i = 0; i < stamps.size; ++i, out += n_sites) {
        Bracket t;
        if (!epochs.locate(stamps[i], t) || span(times[t.high], times[t.low]) > max_gap_ns) {
            std::fill_n(out, n_sites, missing);
            continue;
        }
        const double* first = table + t.low * n_sites;
        if (t.low == t.high) {
            std::copy_n(first, n_sites, out);
            continue;
        }
        const double* second = table + t.high * n_sites;
        for (std::size_t j = 0; j < n_sites; ++j) {
            out[j] = first[j] * (1. - t.weight) + second[j] * t.weight;
        }
    }
}

}  // namespace rinexpy_native
