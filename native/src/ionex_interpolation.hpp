// One bounded block of broadcast IONEX queries. All strides are signed
// counts of elements, including reversed grids and scalar broadcasts.
#pragma once

#include <cstddef>
#include <cstdint>

namespace rinexpy_native {

template <typename T>
struct IonexSeries {
    const T* data;
    std::ptrdiff_t stride;
    std::ptrdiff_t size;

    T operator[](std::ptrdiff_t i) const noexcept { return data[i * stride]; }
};

struct IonexGrid {
    const double* data;
    std::ptrdiff_t time_stride;
    std::ptrdiff_t lat_stride;
    std::ptrdiff_t lon_stride;
};

void interpolate_ionex_kernel(
    IonexSeries<std::int64_t> times, IonexSeries<double> lat, IonexSeries<double> lon,
    IonexGrid grid, IonexSeries<std::int64_t> stamps,
    IonexSeries<double> latitude, IonexSeries<double> longitude,
    double max_gap_ns, bool seam, bool rotate, double* out);

// Rows of table are map epochs. Columns are already spatially sampled
// sites. The output has one contiguous site row per query epoch.
void interpolate_ionex_sites_kernel(
    IonexSeries<std::int64_t> times, const double* table, std::size_t n_sites,
    IonexSeries<std::int64_t> stamps, double max_gap_ns, double* out);

}  // namespace rinexpy_native
