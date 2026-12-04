// nanobind glue: expose the C++ OBS3 decoder to Python.
//
// Observation kernels match the NumPy and optional numba backends.

#include "bit_cursor.hpp"
#include "crc24q.hpp"
#include "crinex_diff.hpp"
#include "crinex_sv_decoder.hpp"
#include "decode_clk.hpp"
#include "decode_obs_batch.hpp"
#include "decode_sp3.hpp"
#include "dop.hpp"
#include "klobuchar.hpp"
#include "format_obs_rows.hpp"
#include "pack_obs3.hpp"
#include "gpt2w_eval.hpp"
#include "hatch_filter.hpp"
#include "ionex_interpolation.hpp"
#include "kalman_update.hpp"
#include "lagrange_sp3.hpp"
#include "lambda_ils.hpp"
#include "msm_decode.hpp"
#include "msm_tracks.hpp"
#include "nav_subframes.hpp"
#include "ppp_antenna.hpp"
#include "ppp_geometry.hpp"
#include "spp_solve.hpp"
#include "ssr_apply.hpp"
#include "text_diff.hpp"
#include "troposphere.hpp"

#include <nanobind/stl/string.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;

namespace {

// `flat` buffer parameter type: any 1-D contiguous uint8 numpy array.
using BytesArray = nb::ndarray<const std::uint8_t,
                               nb::ndim<1>,
                               nb::c_contig,
                               nb::device::cpu>;

using ByteRows = nb::ndarray<const std::uint8_t, nb::ndim<2>, nb::device::cpu>;

std::size_t field_stride(const ByteRows& fields, std::size_t width, std::size_t outputs) {
    const auto n = fields.shape(0);
    const auto stride = fields.stride(0);
    constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max();
    if (fields.shape(1) != width || (n && fields.stride(1) != 1) ||
        (n > 1 && stride < static_cast<std::ptrdiff_t>(width))) {
        throw std::invalid_argument(
            "expected non-overlapping rows of " + std::to_string(width) + " contiguous bytes");
    }
    if (n > limit / (outputs * sizeof(double)) ||
        (n > 1 && static_cast<std::size_t>(stride) > (limit - width) / (n - 1))) {
        throw std::invalid_argument("field array too large");
    }
    return n > 1 ? static_cast<std::size_t>(stride) : width;
}

nb::ndarray<nb::numpy, bool, nb::ndim<1>, nb::device::cpu>
scan_clk_rows_py(ByteRows rows, std::size_t start) {
    const auto n = rows.shape(0);
    const auto width = rows.shape(1);
    if ((start != 8 && start != 13) || width < start + 52 ||
        width > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
        throw std::invalid_argument("invalid CLK row width or epoch column");
    }
    const auto stride = field_stride(rows, width, 1);
    std::unique_ptr<bool[]> satellite(new bool[n ? n : 1]);
    bool valid;
    {
        nb::gil_scoped_release release;
        valid = rinexpy_native::scan_clk_rows(
            rows.data(), n, width, stride, start, satellite.get());
    }
    if (!valid) {
        throw std::invalid_argument("irregular CLK rows");
    }
    nb::capsule owner(satellite.get(), [](void* p) noexcept {
        delete[] static_cast<bool*>(p);
    });
    const std::size_t shape[1] = {n};
    return nb::ndarray<nb::numpy, bool, nb::ndim<1>, nb::device::cpu>(
        satellite.release(), 1, shape, owner);
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::device::cpu>
decode_clk_fields_py(ByteRows fields) {
    const auto n = fields.shape(0);
    const auto stride = field_stride(fields, 19, 1);
    std::unique_ptr<double[]> output(new double[n ? n : 1]);
    {
        nb::gil_scoped_release release;
        rinexpy_native::decode_clk_fields(fields.data(), n, stride, output.get());
    }
    nb::capsule owner(output.get(), [](void* p) noexcept {
        delete[] static_cast<double*>(p);
    });
    const std::size_t shape[1] = {n};
    return nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::device::cpu>(
        output.release(), 1, shape, owner);
}

nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::device::cpu>
decode_sp3_fields_py(ByteRows fields) {
    const auto n = fields.shape(0);
    const auto stride = field_stride(fields, 56, 4);
    std::unique_ptr<double[]> output(new double[n ? n * 4 : 1]);
    bool valid;
    {
        nb::gil_scoped_release release;
        valid = rinexpy_native::decode_sp3_fields(fields.data(), n, stride, output.get());
    }
    if (!valid) {
        throw std::invalid_argument("expected four F14.6 SP3 fields");
    }
    nb::capsule owner(output.get(), [](void* p) noexcept {
        delete[] static_cast<double*>(p);
    });
    const std::size_t shape[2] = {n, 4};
    return nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::device::cpu>(
        output.release(), 2, shape, owner);
}

template <bool Indicators>
nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::device::cpu>
decode_obs_batch_py(BytesArray flat, std::size_t n_lines, std::size_t n_obs) {
    // Check with division before multiplying dimensions. A caller can
    // supply arbitrary sizes independently of the actual byte buffer.
    constexpr std::size_t fields = Indicators ? 3 : 1;
    constexpr auto max_size = std::numeric_limits<std::ptrdiff_t>::max();
    if (n_lines > max_size || n_obs > max_size / sizeof(double) / fields ||
        (n_lines && n_obs > flat.size() / rinexpy_native::CELL_WIDTH / n_lines)) {
        throw std::invalid_argument(
            "flat buffer too small for n_lines * n_obs * 16 cells");
    }

    const std::size_t cols = n_obs * fields;
    if (cols && n_lines > max_size / sizeof(double) / cols) {
        throw std::invalid_argument("observation output too large");
    }
    std::size_t shape[2] = {n_lines, cols};
    double* data = new double[n_lines * cols];
    {
        nb::gil_scoped_release release;
        if constexpr (Indicators) {
            rinexpy_native::decode_obs_batch(flat.data(), n_lines, n_obs, data);
        } else {
            rinexpy_native::decode_obs_values(flat.data(), n_lines, n_obs, data);
        }
    }

    // Build the ndarray with a deleter capsule so numpy frees it later.
    nb::capsule owner(data, [](void* p) noexcept {
        delete[] static_cast<double*>(p);
    });
    return nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::device::cpu>(
        data, 2, shape, owner);
}

}  // namespace

namespace {

nb::tuple pack_obs3_rows_py(
    nb::bytes block,
    nb::ndarray<const std::int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> epochs,
    const std::vector<rinexpy_native::Obs3Layout>& layouts) {
    if (epochs.shape(1) != 3 ||
        reinterpret_cast<std::uintptr_t>(epochs.data()) % alignof(std::int64_t)) {
        throw std::invalid_argument("expected aligned epoch, byte offset, count triples");
    }
    const char* text = block.c_str();
    const auto length = block.size();
    std::vector<std::size_t> truncated;
    std::vector<rinexpy_native::PackedObs3> packed;
    {
        nb::gil_scoped_release release;
        packed = rinexpy_native::pack_obs3_rows(
            text, length, epochs.data(), epochs.shape(0), layouts, truncated);
    }
    nb::list groups;
    for (const auto& group : packed) {
        groups.append(nb::make_tuple(
            group.satellites,
            nb::bytes(group.positions.data(), group.positions.size() * sizeof(std::int64_t)),
            nb::bytes(group.cells.data(), group.cells.size())));
    }
    return nb::make_tuple(groups, truncated);
}

std::string format_obs_rows_py(
    nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> values,
    nb::ndarray<const std::uint8_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> flags) {
    const auto rows = values.shape(0), cols = values.shape(1);
    constexpr auto max_cells = std::numeric_limits<std::ptrdiff_t>::max() /
                               rinexpy_native::CELL_WIDTH;
    if (cols && rows > max_cells / cols)
        throw std::invalid_argument("observation output too large");
    if (reinterpret_cast<std::uintptr_t>(values.data()) % alignof(double))
        throw std::invalid_argument("observation values must be aligned");
    const std::uint8_t* indicators = nullptr;
    if (flags.is_valid()) {
        if (flags.shape(0) != rows || flags.shape(1) != cols || flags.shape(2) != 2)
            throw std::invalid_argument("indicator shape must match observations plus two digits");
        indicators = flags.data();
    }
    nb::gil_scoped_release release;
    return rinexpy_native::format_obs_rows(values.data(), indicators, rows * cols);
}

// Accumulating unsigned words preserves the low eight bits, even for a
// maximum-density payload where the unbounded prefix sum exceeds 32 bits.
nb::tuple ubx_checksum_py(nb::bytes data) {
    const auto* ptr = reinterpret_cast<const std::uint8_t*>(data.c_str());
    const auto size = data.size();
    std::uint32_t a = 0, b = 0;
    for (std::size_t i = 0; i < size; ++i) {
        a += ptr[i];
        b += a;
    }
    return nb::make_tuple(a & 255u, b & 255u);
}

// CRC-24Q wrapper: accepts a Python `bytes` and returns the 24-bit
// checksum as a Python int. Matches rinexpy.rtcm3.crc24q.
std::uint32_t crc24q_py(nb::bytes data) {
    const auto* ptr = reinterpret_cast<const std::uint8_t*>(data.c_str());
    return rinexpy_native::crc24q(ptr, data.size());
}

// Helper: build a nanobind-owned 1-D / 2-D float64 / int64 ndarray
// over a fresh heap allocation, with a deleter capsule so Python owns it.
template <typename T>
nb::ndarray<nb::numpy, T, nb::device::cpu>
make_owned_1d(const std::vector<T>& v) {
    T* data = new T[v.size()];
    if (!v.empty()) std::memcpy(data, v.data(), v.size() * sizeof(T));
    std::size_t shape[1] = { v.size() };
    nb::capsule owner(data, [](void* p) noexcept {
        delete[] static_cast<T*>(p);
    });
    return nb::ndarray<nb::numpy, T, nb::device::cpu>(data, 1, shape, owner);
}

template <typename T>
nb::ndarray<nb::numpy, T, nb::device::cpu>
make_owned_2d(const std::vector<T>& v, std::size_t rows, std::size_t cols) {
    T* data = new T[v.size()];
    if (!v.empty()) std::memcpy(data, v.data(), v.size() * sizeof(T));
    std::size_t shape[2] = { rows, cols };
    nb::capsule owner(data, [](void* p) noexcept {
        delete[] static_cast<T*>(p);
    });
    return nb::ndarray<nb::numpy, T, nb::device::cpu>(data, 2, shape, owner);
}

// LAMBDA ILS wrapper. Returns (candidates int64 (k, n), sq_errors
// float64 (k,), L (n, n), nodes_visited, aborted_reason). aborted_reason: 0 OK,
// 1 max_nodes, 2 max_seconds. The Python lambda_ar layer translates
// that into ILSAborted.
nb::tuple lambda_ils_py(
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> a_float,
        nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> Q,
        std::size_t n_cands,
        std::uint64_t max_nodes,
        double max_seconds) {
    const std::size_t n = a_float.size();
    if (Q.shape(0) != n || Q.shape(1) != n) {
        throw std::invalid_argument(
            "lambda_ils: Q must be square (n, n) matching a_float length");
    }
    rinexpy_native::IlsResult res;
    {
        nb::gil_scoped_release release;
        res = rinexpy_native::integer_least_squares(
            a_float.data(), Q.data(), n, n_cands, max_nodes, max_seconds);
    }

    auto cands_arr = make_owned_2d<std::int64_t>(
        res.candidates, res.n_returned, n);
    auto sq_arr = make_owned_1d<double>(res.sq_errors);
    auto L_arr = make_owned_2d<double>(res.L_factor, n, n);

    return nb::make_tuple(cands_arr, sq_arr, L_arr,
                          static_cast<std::uint64_t>(res.nodes_visited),
                          res.aborted_reason);
}

// Batched Lagrange SP3 interpolation. Returns a fresh (n_q, n_sv, 3)
// float64 ndarray. The src_t / query arrays are int64 ns since epoch
// (matching how the Python wrapper converts datetime64[ns]).
nb::ndarray<nb::numpy, double, nb::ndim<3>, nb::device::cpu>
interpolate_sp3_py(
        nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> src_t,
        nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu> pos,
        nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> query,
        std::size_t span) {
    const std::size_t n_src = src_t.size();
    const std::size_t n_sv = pos.shape(1);
    if (pos.shape(0) != n_src || pos.shape(2) != 3) {
        throw std::invalid_argument(
            "pos must be (n_src, n_sv, 3) and match src_t length");
    }
    const std::size_t n_q = query.size();
    const std::size_t row_stride = n_sv * 3;
    double* data = new double[n_q * row_stride];
    rinexpy_native::interpolate_sp3_lagrange(
        src_t.data(), pos.data(), n_src, n_sv,
        query.data(), n_q, span, data);
    std::size_t shape[3] = { n_q, n_sv, 3 };
    nb::capsule owner(data, [](void* p) noexcept {
        delete[] static_cast<double*>(p);
    });
    return nb::ndarray<nb::numpy, double, nb::ndim<3>, nb::device::cpu>(
        data, 3, shape, owner);
}

// Full MSM1 through MSM7 frame decoder. Returns a Python dict with the
// header scalars plus several typed ndarrays:
//
//   - sv_indices       int32 (n_sv,)
//   - signal_indices   int32 (n_sig,)
//   - cell_mask        uint8 (n_sv * n_sig,)
//   - rough_range_ms   float64 (n_sv,)
//   - extended_info    int32 (n_sv,)
//   - rough_doppler    int32 (n_sv,)        raw signed-14-bit value
//   - obs_sv_k         int32 (n_present,)   index into sv_indices
//   - obs_sig_k        int32 (n_present,)   index into signal_indices
//   - pseudorange_m    float64 (n_present,)
//   - phase_m          float64 (n_present,)
//   - lock_time        int32 (n_present,)
//   - half_cycle_ambiguity int32 (n_present,)
//   - cnr_dbhz         float64 (n_present,)
//   - doppler_mps      float64 (n_present,) NaN for MSM4 cells
//   - payload_truncated bool
//
// The Python wrapper assembles the public dict-of-list-of-dicts shape
// from these arrays so existing callers (test_rtcm3_real, NTRIP
// streamers, real-time PPP) don't have to change.
nb::dict msm_header(const rinexpy_native::MsmResult& r) {
    nb::dict d;
    d["station_id"] = r.station_id;
    d["tow_ms"] = r.tow_ms;
    d["sync"] = r.sync;
    d["iod"] = r.iod;
    d["smoothing_indicator"] = r.smoothing_indicator;
    d["smoothing_interval"] = r.smoothing_interval;
    d["sv_mask"] = r.sv_mask;
    d["signal_mask"] = r.signal_mask;
    d["n_sv"] = r.n_sv;
    d["n_sig"] = r.n_sig;

    return d;
}

// A stream consumer wants Python records, not 14 short-lived NumPy columns
// plus a trip back through individual array scalars for each observation.
nb::dict decode_msm_message_py(nb::bytes body, int msg_id) {
    const int system = msg_id / 10 - 107;
    const int kind = msg_id % 10;
    if (system < 0 || system > 6 || kind < 1 || kind > 7) {
        throw std::invalid_argument("expected RTCM3 MSM message identifier");
    }
    const auto r = rinexpy_native::decode_msm(
        reinterpret_cast<const std::uint8_t*>(body.c_str()), body.size(), kind);
    nb::dict out = msm_header(r);
    out["msg_id"] = msg_id;
    out["sv_indices"] = r.sv_indices;
    out["signal_indices"] = r.signal_indices;
    if (kind <= 3) out["range_modulo_ms"] = 1;
    if (r.payload_truncated) {
        out["payload_truncated"] = true;
        return out;
    }
    out["cell_mask"] = r.cell_mask;

    // Reuse the same key objects and satellite labels for the whole frame.
    const nb::str sv("sv"), rough("rough_range_ms"), ext("extended_info");
    const nb::str rough_dop("rough_doppler_mps"), signal("signal_index");
    const nb::str pr("pseudorange_m"), phase("phase_m"), lock("lock_time");
    const nb::str half("half_cycle_ambiguity"), cnr("cnr_dbhz"), dop("doppler_mps");
    const nb::str rate("phase_range_rate_mps");
    std::vector<nb::str> labels;
    labels.reserve(r.n_sv);
    nb::list satellites, cells;
    for (int i = 0; i < r.n_sv; ++i) {
        const int number = r.sv_indices[i] + 1;
        const char label[] = {"GRESJCI"[system], static_cast<char>('0' + number / 10),
                              static_cast<char>('0' + number % 10), '\0'};
        labels.emplace_back(label);
        nb::dict sat;
        sat[sv] = labels.back();
        sat[rough] = r.rough_range_ms[i];
        sat[ext] = r.extended_info[i];
        sat[rough_dop] = r.rough_doppler[i];
        satellites.append(sat);
    }
    for (std::size_t i = 0; i < r.obs_sv_k.size(); ++i) {
        nb::dict cell;
        cell[sv] = labels[r.obs_sv_k[i]];
        cell[signal] = r.signal_indices[r.obs_sig_k[i]];
        cell[pr] = r.pseudorange_m[i];
        cell[phase] = r.phase_m[i];
        cell[lock] = r.lock_time[i];
        cell[half] = r.half_cycle_ambiguity[i];
        cell[cnr] = r.cnr_dbhz[i];
        cell[dop] = r.doppler_mps[i];
        cell[rate] = r.phase_range_rate_mps[i];
        cells.append(cell);
    }
    out["satellites"] = satellites;
    out["observations"] = cells;
    return out;
}

nb::dict decode_msm_py(nb::bytes body, int msm_kind) {
    if (msm_kind < 1 || msm_kind > 7) {
        throw std::invalid_argument("msm_kind must be in [1, 7]");
    }
    const auto* ptr = reinterpret_cast<const std::uint8_t*>(body.c_str());
    const std::size_t n = body.size();
    rinexpy_native::MsmResult r = rinexpy_native::decode_msm(
        ptr, n, msm_kind);

    nb::dict d = msm_header(r);
    d["payload_truncated"] = r.payload_truncated;

    // Convert vector<int> -> int32 ndarray.
    auto i32 = [](const std::vector<int>& v) {
        std::int32_t* data = new std::int32_t[v.size() ? v.size() : 1];
        for (std::size_t i = 0; i < v.size(); ++i) {
            data[i] = static_cast<std::int32_t>(v[i]);
        }
        std::size_t shape[1] = { v.size() };
        nb::capsule owner(data, [](void* p) noexcept {
            delete[] static_cast<std::int32_t*>(p);
        });
        return nb::ndarray<nb::numpy, std::int32_t, nb::device::cpu>(
            data, 1, shape, owner);
    };
    auto u8 = [](const std::vector<std::uint8_t>& v) {
        std::uint8_t* data = new std::uint8_t[v.size() ? v.size() : 1];
        std::memcpy(data, v.data(), v.size());
        std::size_t shape[1] = { v.size() };
        nb::capsule owner(data, [](void* p) noexcept {
            delete[] static_cast<std::uint8_t*>(p);
        });
        return nb::ndarray<nb::numpy, std::uint8_t, nb::device::cpu>(
            data, 1, shape, owner);
    };
    auto f64 = [](const std::vector<double>& v) {
        return make_owned_1d<double>(v);
    };

    d["sv_indices"] = i32(r.sv_indices);
    d["signal_indices"] = i32(r.signal_indices);
    d["cell_mask"] = u8(r.cell_mask);
    d["rough_range_ms"] = f64(r.rough_range_ms);
    d["extended_info"] = i32(r.extended_info);
    d["rough_doppler"] = i32(r.rough_doppler);
    d["obs_sv_k"] = i32(r.obs_sv_k);
    d["obs_sig_k"] = i32(r.obs_sig_k);
    d["pseudorange_m"] = f64(r.pseudorange_m);
    d["phase_m"] = f64(r.phase_m);
    d["lock_time"] = i32(r.lock_time);
    d["half_cycle_ambiguity"] = i32(r.half_cycle_ambiguity);
    d["cnr_dbhz"] = f64(r.cnr_dbhz);
    d["doppler_mps"] = f64(r.doppler_mps);
    d["phase_range_rate_mps"] = f64(r.phase_range_rate_mps);

    return d;
}

// Generic Joseph-form scalar EKF update with sparse H. `x` and `P`
// are modified in place. The caller passes the H sparsity pattern
// (indices + values) plus the precomputed innovation.
void kalman_scalar_update_py(
        nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu> x,
        nb::ndarray<double, nb::ndim<2>, nb::c_contig, nb::device::cpu> P,
        nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig,
                    nb::device::cpu> h_indices,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> h_values,
        double innovation, double r) {
    const std::size_t n = x.size();
    if (P.shape(0) != n || P.shape(1) != n) {
        throw std::invalid_argument("P must be (n, n) matching x size");
    }
    if (h_indices.size() != h_values.size()) {
        throw std::invalid_argument("h_indices and h_values must match length");
    }
    if (h_indices.size() < 1 || h_indices.size() > 32) {
        throw std::invalid_argument("h sparsity hn must be in [1, 32]");
    }
    const int hn = static_cast<int>(h_indices.size());
    if (!std::isfinite(innovation) || !std::isfinite(r) || r < 0.0) {
        throw std::invalid_argument("need a finite innovation and non-negative finite variance");
    }
    for (int a = 0; a < hn; ++a) {
        const int idx = h_indices.data()[a];
        if (idx < 0 || static_cast<std::size_t>(idx) >= n) {
            throw std::invalid_argument("h_index out of range");
        }
        if (!std::isfinite(h_values.data()[a])) {
            throw std::invalid_argument("observation coefficients must be finite");
        }
    }
    rinexpy_native::kalman_scalar_update_sparse(
        x.data(), P.data(), n,
        h_indices.data(), h_values.data(), hn,
        innovation, r);
}

nb::tuple ppp_antenna_effects_py(
        nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> position,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> receiver,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> sun,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> rx_x,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> rx_y,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> previous,
        nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> index,
        nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> offsets,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> angle,
        nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> variations) {
    const auto n = position.shape(0);
    if (position.shape(1) != 3 || receiver.size() != 3 || sun.size() != 3 ||
        (previous.size() && (previous.size() != n || rx_x.size() != 3 || rx_y.size() != 3))) {
        throw std::invalid_argument("antenna geometry needs aligned XYZ and previous cycles");
    }
    if (index.size()) {
        if (index.size() != n || !angle.size() || offsets.shape(1) != 3 ||
            offsets.shape(0) != variations.shape(0) || variations.shape(1) != angle.size()) {
            throw std::invalid_argument("antenna calibration dimensions do not match");
        }
        for (std::size_t j = 0; j < angle.size(); ++j) {
            if (!std::isfinite(angle(j)) || (j && angle(j) <= angle(j - 1))) {
                throw std::invalid_argument("nadir angles must be finite and increasing");
            }
        }
        for (std::size_t j = 0; j < n; ++j) {
            if (index(j) < 0 || static_cast<std::size_t>(index(j)) >= offsets.shape(0)) {
                throw std::invalid_argument("antenna calibration index out of range");
            }
        }
    }
    std::vector<double> target(position.size()), pcv(index.size()), cycles(previous.size());
    // Keep the GIL for this small epoch to keep the checked lookup indices
    // unchanged until use, and avoid a thread transition on each sample.
    rinexpy_native::ppp_antenna_effects(
        position.data(), receiver.data(), sun.data(), rx_x.data(), rx_y.data(),
        previous.size() ? previous.data() : nullptr, index.size() ? index.data() : nullptr,
        offsets.data(), angle.data(), variations.data(), n, angle.size(),
        target.data(), pcv.data(), cycles.data());
    return nb::make_tuple(make_owned_2d(target, n, 3), make_owned_1d(pcv), make_owned_1d(cycles));
}

using PppVector = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using PppMatrix = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using GeometryBlock = nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using PppFlags = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

nb::object dop_qr_py(
        GeometryBlock positions, PppMatrix receivers, GeometryBlock rotations, double min_up) {
    const auto epochs = positions.shape(0), satellites = positions.shape(1);
    const auto stations = receivers.shape(0);
    constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double);
    if (positions.shape(2) != 3 || receivers.shape(1) != 3 ||
        (stations != 1 && stations != epochs) || rotations.shape(0) != stations ||
        rotations.shape(1) != 3 || rotations.shape(2) != 3 ||
        epochs > limit / 9 || satellites > limit / 4 ||
        (epochs && satellites > limit / 3 / epochs)) {
        throw std::invalid_argument("expected DOP position and receiver-frame blocks");
    }
    if (std::isnan(min_up) || min_up > 1.0)
        throw std::invalid_argument("invalid DOP elevation threshold");
    for (const auto* data : {positions.data(), receivers.data(), rotations.data()}) {
        if (reinterpret_cast<std::uintptr_t>(data) % alignof(double))
            throw std::invalid_argument("DOP arrays require aligned doubles");
    }
    std::vector<double> values(5 * epochs);
    const auto compute = [&] {
        return rinexpy_native::dop_qr(
            positions.data(), receivers.data(), rotations.data(), epochs, satellites,
            stations == 1, min_up, values.data());
    };
    bool success;
    if (epochs * satellites >= 1024) {
        nb::gil_scoped_release release;
        success = compute();
    } else {
        success = compute();
    }
    if (!success) return nb::none();
    return nb::cast(make_owned_2d(values, epochs, 5));
}

auto klobuchar_epoch_py(
        std::array<double, 4> alpha, std::array<double, 4> beta, double lat, double lon,
        PppVector azimuth, PppVector elevation, double sow) {
    const auto n = azimuth.size();
    if (n != elevation.size() ||
        n > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double))
        throw std::invalid_argument("expected equal-length Klobuchar angle vectors");
    for (const auto* data : {azimuth.data(), elevation.data()}) {
        if (reinterpret_cast<std::uintptr_t>(data) % alignof(double))
            throw std::invalid_argument("Klobuchar angles require aligned doubles");
    }
    for (std::size_t i = 0; i < alpha.size(); ++i) {
        if (!std::isfinite(alpha[i]) || !std::isfinite(beta[i]))
            throw std::invalid_argument("Klobuchar coefficients must be finite");
    }
    std::vector<double> delays(n);
    rinexpy_native::klobuchar_epoch(
        alpha, beta, lat, lon, azimuth.data(), elevation.data(), sow, n, delays.data());
    return make_owned_1d(delays);
}

auto receive_frame_py(
        PppMatrix positions,
        nb::ndarray<const double, nb::c_contig, nb::device::cpu> receiver) {
    const auto n = positions.shape(0);
    const bool fixed = receiver.ndim() == 1 && receiver.shape(0) == 3;
    const bool moving = receiver.ndim() == 2 && receiver.shape(0) == n &&
                        receiver.shape(1) == 3;
    if (positions.shape(1) != 3 || (!fixed && !moving) ||
        n > std::numeric_limits<std::ptrdiff_t>::max() / (3 * sizeof(double)))
        throw std::invalid_argument("expected (n, 3) positions and a (3,) or (n, 3) receiver");
    for (const auto* data : {receiver.data(), positions.data()}) {
        if (reinterpret_cast<std::uintptr_t>(data) % alignof(double))
            throw std::invalid_argument("receive frame arrays require aligned doubles");
    }
    std::unique_ptr<double[]> result(new double[n ? n*3 : 1]);
    const auto compute = [&] {
        rinexpy_native::receive_frame(positions.data(), receiver.data(), n, moving, result.get());
    };
    if (n >= 1024) {
        nb::gil_scoped_release release;
        compute();
    } else {
        compute();
    }
    nb::capsule owner(result.get(), [](void* p) noexcept {
        delete[] static_cast<double*>(p);
    });
    const std::size_t shape[2] = {n, 3};
    return nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::device::cpu>(
        result.release(), 2, shape, owner);
}

auto rotate_enu_py(
        GeometryBlock positions, PppMatrix receivers, GeometryBlock rotations, bool inverse) {
    const auto frames = positions.shape(0), width = positions.shape(1);
    constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double);
    if (positions.shape(2) != 3 || receivers.shape(0) != frames || receivers.shape(1) != 3 ||
        rotations.shape(0) != frames || rotations.shape(1) != 3 || rotations.shape(2) != 3 ||
        frames > limit / 9 || width > limit / 3 || (frames && width > limit / 3 / frames)) {
        throw std::invalid_argument("expected matching XYZ positions, receivers and ENU frames");
    }
    for (const auto* data : {positions.data(), receivers.data(), rotations.data()}) {
        if (reinterpret_cast<std::uintptr_t>(data) % alignof(double))
            throw std::invalid_argument("ENU arrays require aligned doubles");
    }
    const auto n = frames * width;
    std::unique_ptr<double[]> result(new double[n ? 3*n : 1]);
    const auto compute = [&] {
        rinexpy_native::rotate_enu(
            positions.data(), receivers.data(), rotations.data(), frames, width,
            inverse, result.get());
    };
    if (n >= 1024) {
        nb::gil_scoped_release release;
        compute();
    } else if (n) {
        compute();
    }
    nb::capsule owner(result.get(), [](void* p) noexcept {
        delete[] static_cast<double*>(p);
    });
    const std::size_t shape[3] = {frames, width, 3};
    return nb::ndarray<nb::numpy, double, nb::ndim<3>, nb::device::cpu>(
        result.release(), 3, shape, owner);
}

auto receiver_geometry_py(
        PppVector receiver, PppMatrix positions, PppMatrix rotation, PppVector offset) {
    const auto n = positions.shape(0);
    if (receiver.size() != 3 || positions.shape(1) != 3 ||
        rotation.shape(0) != 3 || rotation.shape(1) != 3 ||
        (offset.size() && offset.size() != 3) ||
        n > std::numeric_limits<std::ptrdiff_t>::max() / (3 * sizeof(double))) {
        throw std::invalid_argument("expected XYZ coordinates, 3x3 rotation and optional ENU offset");
    }
    for (const auto* data : {receiver.data(), positions.data(), rotation.data(), offset.data()}) {
        if (reinterpret_cast<std::uintptr_t>(data) % alignof(double))
            throw std::invalid_argument("receiver geometry requires aligned doubles");
    }
    const std::size_t rows = offset.size() ? 3 : 2;
    std::unique_ptr<double[]> result(new double[n ? rows*n : 1]);
    const auto compute = [&] {
        rinexpy_native::receiver_geometry(
            receiver.data(), positions.data(), rotation.data(),
            offset.size() ? offset.data() : nullptr, n, result.get());
    };
    if (n >= 1024) {
        nb::gil_scoped_release release;
        compute();
    } else {
        compute();
    }
    nb::capsule owner(result.get(), [](void* p) noexcept {
        delete[] static_cast<double*>(p);
    });
    const std::size_t shape[2] = {rows, n};
    return nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::device::cpu>(
        result.release(), 2, shape, owner);
}

auto saastamoinen_slant_py(PppVector elevation, double zenith_hpa) {
    const auto n = elevation.size();
    if (reinterpret_cast<std::uintptr_t>(elevation.data()) % alignof(double) ||
        n > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double)) {
        throw std::invalid_argument("expected aligned, addressable elevation array");
    }
    std::unique_ptr<double[]> result(new double[n ? n : 1]);
    const auto compute = [&] {
        rinexpy_native::saastamoinen_slant(elevation.data(), n, zenith_hpa, result.get());
    };
    if (n >= 1024) {
        nb::gil_scoped_release release;
        compute();
    } else {
        compute();
    }
    nb::capsule owner(result.get(), [](void* p) noexcept {
        delete[] static_cast<double*>(p);
    });
    const std::size_t shape[1] = {n};
    return nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::device::cpu>(
        result.release(), 1, shape, owner);
}

auto troposphere_mapping_py(
        PppVector elevation, double altitude, double ah, double bh, double ch,
        double aw, double bw, double cw) {
    const auto n = elevation.size();
    if (reinterpret_cast<std::uintptr_t>(elevation.data()) % alignof(double) ||
        n > std::numeric_limits<std::ptrdiff_t>::max() / (2 * sizeof(double))) {
        throw std::invalid_argument("expected aligned, addressable elevation array");
    }
    std::vector<double> result(2*n);
    rinexpy_native::troposphere_mapping(
        elevation.data(), n, altitude, ah, bh, ch, aw, bw, cw, result.data());
    return make_owned_2d(result, 2, n);
}

auto receiver_pcv_py(PppVector azimuth, PppVector elevation,
                     PppVector zen_axis, PppVector az_axis,
                     PppMatrix grid, PppVector noazi) {
    const auto n = elevation.size(), width = zen_axis.size(), height = az_axis.size();
    if (azimuth.size() != n || !width || (noazi.size() && noazi.size() != width) ||
        (height && (grid.shape(0) != height || grid.shape(1) != width)) ||
        (!height && grid.size())) {
        throw std::invalid_argument("inconsistent receiver antenna grid or query dimensions");
    }
    for (const auto* data : {azimuth.data(), elevation.data(), zen_axis.data(),
                             az_axis.data(), grid.data(), noazi.data()}) {
        if (reinterpret_cast<std::uintptr_t>(data) % alignof(double)) {
            throw std::invalid_argument("receiver antenna arrays require aligned doubles");
        }
    }
    for (const auto& axis : {zen_axis, az_axis}) {
        for (std::size_t j = 0; j < axis.size(); ++j) {
            if (!std::isfinite(axis(j)) || (j && axis(j) <= axis(j-1))) {
                throw std::invalid_argument("antenna angles must be finite and increasing");
            }
        }
    }
    std::vector<double> result(n);
    rinexpy_native::receiver_pcv(
        azimuth.data(), elevation.data(), n, zen_axis.data(), width,
        az_axis.data(), height, grid.data(), noazi.size() ? noazi.data() : nullptr,
        result.data());
    return make_owned_1d(result);
}

nb::tuple ppp_prefit_py(
        PppVector receiver, PppMatrix orbit, PppMatrix target, PppVector elevation,
        double min_elevation, PppVector clocks, PppVector tropo, PppVector wet,
        double zwd, PppVector code, PppVector phase, PppVector ambiguities,
        PppFlags tracking, PppFlags start, double prior) {
    const auto n = code.size();
    if (receiver.size() != 3 || orbit.shape(0) != n || orbit.shape(1) != 3 ||
        target.shape(0) != n || target.shape(1) != 3 || elevation.size() != n ||
        clocks.size() != n || tropo.size() != n || (wet.size() && wet.size() != n) ||
        phase.size() != n || ambiguities.size() != n || start.size() != n ||
        (tracking.size() && tracking.size() != n) ||
        n > std::numeric_limits<std::ptrdiff_t>::max() / (4 * sizeof(double))) {
        throw std::invalid_argument("expected receiver XYZ and aligned PPP epoch arrays");
    }
    for (const auto* data : {receiver.data(), orbit.data(), target.data(), elevation.data(),
                             clocks.data(), tropo.data(), wet.data(), code.data(),
                             phase.data(), ambiguities.data()}) {
        if (reinterpret_cast<std::uintptr_t>(data) % alignof(double)) {
            throw std::invalid_argument("PPP epoch arrays require aligned doubles");
        }
    }
    std::vector<double> output(4*n);
    const auto limits = rinexpy_native::ppp_prefit(
        receiver.data(), orbit.data(), target.data(), elevation.data(), min_elevation,
        clocks.data(), tropo.data(), wet.size() ? wet.data() : nullptr, zwd,
        code.data(), phase.data(), ambiguities.data(),
        tracking.size() ? tracking.data() : nullptr, start.data(), prior, n, output.data());
    return nb::make_tuple(make_owned_2d(output, 4, n), limits.lowest_phase,
                          limits.highest_phase, limits.max_code_change);
}

nb::tuple ppp_transmit_positions_py(
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> receiver,
        nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> position,
        nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> velocity,
        nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> acceleration,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> delay,
        double receiver_clock) {
    const auto n = position.shape(0);
    if (receiver.size() != 3 || position.shape(1) != 3 ||
        velocity.shape(0) != n || acceleration.shape(0) != n ||
        velocity.shape(1) != 3 || acceleration.shape(1) != 3 ||
        (delay.size() != 0 && delay.size() != n)) {
        throw std::invalid_argument("expected receiver XYZ and aligned satellite vectors and delays");
    }
    std::vector<double> xyz(position.size()), rel(n);
    {
        nb::gil_scoped_release release;
        rinexpy_native::ppp_transmit_positions(
            receiver.data(), position.data(), velocity.data(), acceleration.data(),
            delay.size() ? delay.data() : nullptr, receiver_clock, n, xyz.data(), rel.data());
    }
    return nb::make_tuple(make_owned_2d(xyz, n, 3), make_owned_1d(rel));
}

auto kalman_correct_observations_py(
        PppMatrix sv, PppVector clocks, PppVector code, PppVector phase,
        PppVector tropo, PppVector wet) {
    const auto n = sv.shape(0);
    if (sv.shape(1) != 3 || clocks.size() != n || code.size() != n || phase.size() != n ||
        (tropo.size() && tropo.size() != n) || (wet.size() && wet.size() != n) ||
        n > std::numeric_limits<std::ptrdiff_t>::max() / (3 * sizeof(double))) {
        throw std::invalid_argument("expected one position, clock and channel per satellite");
    }
    for (const auto* data : {sv.data(), clocks.data(), code.data(), phase.data(),
                             tropo.data(), wet.data()}) {
        if (reinterpret_cast<std::uintptr_t>(data) % alignof(double))
            throw std::invalid_argument("Kalman observations require aligned doubles");
    }
    std::vector<double> output(2*n);
    rinexpy_native::kalman_correct_observations(
        sv.data(), clocks.data(), code.data(), phase.data(),
        tropo.size() ? tropo.data() : nullptr, wet.size() ? wet.data() : nullptr,
        n, output.data());
    return make_owned_2d(output, 2, n);
}

void kalman_epoch_update_py(
        nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu> x,
        nb::ndarray<double, nb::ndim<2>, nb::c_contig, nb::device::cpu> P,
        nb::ndarray<bool, nb::ndim<1>, nb::c_contig, nb::device::cpu> initialized,
        nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> sv,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> code,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> phase,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> wet,
        nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> isb,
        double code_var, double phase_var) {
    const std::size_t n = x.size();
    const std::size_t count = sv.shape(0);
    if (n > std::numeric_limits<int>::max() || P.shape(0) != n || P.shape(1) != n ||
        n < count || n - count < 4) {
        throw std::invalid_argument("incompatible state, covariance or satellite count");
    }
    if (sv.shape(1) != 3 || initialized.size() != count || code.size() != count ||
        phase.size() != count) {
        throw std::invalid_argument("expected one position, code, phase and flag per satellite");
    }
    const std::size_t base = n - count;
    if ((base == 4 && wet.size() != 0) || (base > 4 && wet.size() != count) ||
        (base <= 5 && isb.size() != 0) || (base > 5 && isb.size() != count)) {
        throw std::invalid_argument("wet mapping and bias indices must match the state layout");
    }
    for (std::size_t j = 0; j < isb.size(); ++j) {
        const int idx = isb.data()[j];
        if (idx != -1 && (idx < 5 || static_cast<std::size_t>(idx) >= base)) {
            throw std::invalid_argument("inter-system bias index out of range");
        }
    }
    if (!std::isfinite(code_var) || !std::isfinite(phase_var) ||
        code_var < 0.0 || phase_var < 0.0) {
        throw std::invalid_argument("measurement variance must be finite and non-negative");
    }
    nb::gil_scoped_release release;
    rinexpy_native::kalman_epoch_update(
        x.data(), P.data(), n, initialized.data(), sv.data(), code.data(), phase.data(),
        wet.size() ? wet.data() : nullptr, isb.size() ? isb.data() : nullptr,
        count, code_var, phase_var);
}

// CRINEX channel state (k-th order integer-differencing
// reconstructor). Bound as a tiny stateful Python class so the
// Python-side format parser can keep one instance per (SV, obs-type)
// channel and push deltas through it as they arrive.
struct CrinexChannelPy {
    rinexpy_native::CrinexChannelState state;

    void reset(int order) {
        if (order < 0 || order > rinexpy_native::CrinexChannelState::MAX_ORDER) {
            throw std::invalid_argument(
                "order must be in [0, 7]");
        }
        rinexpy_native::crinex_channel_reset(&state, order);
    }

    std::int64_t step(std::int64_t delta) {
        return rinexpy_native::crinex_channel_step(&state, delta);
    }
};

// Index the four corners without packing a separate buffer per station.
nb::tuple gpt2w_surface_py(
    nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu> grid,
    std::size_t i0, std::size_t i1, std::size_t j0, std::size_t j1,
    double wy, double wx, double days, double height, bool seasonal, bool legacy) {
    const auto rows = grid.shape(0), cols = grid.shape(1), fields = grid.shape(2);
    constexpr auto max_size = std::numeric_limits<std::ptrdiff_t>::max();
    if ((fields != 42 && fields != 44) || i0 >= rows || i1 >= rows ||
        j0 >= cols || j1 >= cols || rows > max_size / sizeof(double) / fields / cols ||
        reinterpret_cast<std::uintptr_t>(grid.data()) % alignof(double)) {
        throw std::invalid_argument("invalid GPT2w grid or corner indices");
    }
    if (!(0 <= wy && wy <= 1 && 0 <= wx && wx <= 1) ||
        !std::isfinite(days) || !std::isfinite(height)) {
        throw std::invalid_argument("invalid GPT2w weights, epoch or height");
    }
    const auto cell = [&](std::size_t i, std::size_t j) {
        return grid.data() + (i * cols + j) * fields;
    };
    const double* cells[] = {cell(i0, j0), cell(i0, j1), cell(i1, j0), cell(i1, j1)};
    double out[9];
    rinexpy_native::gpt2w_surface(cells, wy, wx, days, height, seasonal, legacy, out);
    return nb::make_tuple(out[0], out[1], out[2], out[3], out[4], out[5],
                          out[6], out[7], out[8]);
}

// Keep the historical flat geoid-first input and seven-element output.
nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::device::cpu>
gpt2w_eval_cell_py(
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> cells,
    double w_lat, double w_lon, double doy, double altitude_m) {
    if (cells.size() != 4 * 44 ||
        reinterpret_cast<std::uintptr_t>(cells.data()) % alignof(double)) {
        throw std::invalid_argument(
            "cells must be the flat 4 corners x 44 columns (176 floats)");
    }
    const auto* data = cells.data();
    const double* corners[] = {data, data + 44, data + 88, data + 132};
    double values[9];
    rinexpy_native::gpt2w_surface(
        corners, w_lat, w_lon, doy - 1, altitude_m, true, true, values);
    double* out = new double[7];
    std::memcpy(out, values, sizeof(double) * 7);
    std::size_t shape[1] = { 7 };
    nb::capsule owner(out, [](void* p) noexcept {
        delete[] static_cast<double*>(p);
    });
    return nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::device::cpu>(
        out, 1, shape, owner);
}

// Hatch (carrier-smoothed code) filter. Pass an empty `slips` array
// to disable slip-reset behaviour. Returns a fresh (n,) float64 ndarray.
nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::device::cpu>
hatch_filter_py(
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> pr,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> phi,
    nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> slips,
    int window) {
    const std::size_t n = pr.size();
    if (phi.size() != n) {
        throw std::invalid_argument("pr and phi must match shape");
    }
    if (window < 1) {
        throw std::invalid_argument("window must be >= 1");
    }
    const std::uint8_t* slips_ptr = nullptr;
    if (slips.size() > 0) {
        if (slips.size() != n) {
            throw std::invalid_argument("slips length must equal pr length");
        }
        slips_ptr = slips.data();
    }
    double* out = new double[n ? n : 1];
    rinexpy_native::hatch_filter_kernel(
        pr.data(), phi.data(), slips_ptr, n, window, out);
    std::size_t shape[1] = { n };
    nb::capsule owner(out, [](void* p) noexcept {
        delete[] static_cast<double*>(p);
    });
    return nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::device::cpu>(
        out, 1, shape, owner);
}

// Read-only IONEX views preserve transposed maps and broadcast dimensions.
template <typename T>
using IonexVector = nb::ndarray<const T, nb::ndim<1>, nb::device::cpu>;

template <typename Array>
void check_ionex_view(const Array& array) {
    constexpr auto max_offset = std::numeric_limits<std::ptrdiff_t>::max() / 8;
    if (reinterpret_cast<std::uintptr_t>(array.data()) % 8) {
        throw std::invalid_argument("IONEX arrays must be aligned");
    }
    auto remaining = max_offset;
    for (std::size_t i = 0; i < array.ndim(); ++i) {
        const auto size = array.shape(i);
        if (size > max_offset) throw std::invalid_argument("IONEX array too large");
        if (size < 2) continue;
        const auto count = static_cast<std::ptrdiff_t>(size - 1);
        const auto stride = array.stride(i);
        if (stride > remaining / count || stride < -(remaining / count)) {
            throw std::invalid_argument("IONEX array stride too large");
        }
        remaining -= std::abs(stride) * count;
    }
}

template <typename T>
rinexpy_native::IonexSeries<T> ionex_view(const IonexVector<T>& a) {
    check_ionex_view(a);
    return {a.data(), static_cast<std::ptrdiff_t>(a.stride(0)),
            static_cast<std::ptrdiff_t>(a.size())};
}

nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::device::cpu>
interpolate_ionex_py(
    IonexVector<std::int64_t> times, IonexVector<double> lat, IonexVector<double> lon,
    nb::ndarray<const double, nb::ndim<3>, nb::device::cpu> values,
    IonexVector<std::int64_t> stamps, IonexVector<double> latitude,
    IonexVector<double> longitude, double max_gap_ns, bool seam, bool rotate) {
    if (values.shape(0) != times.size() || values.shape(1) != lat.size() ||
        values.shape(2) != lon.size()) {
        throw std::invalid_argument("IONEX grid shape must match time, latitude and longitude");
    }
    const std::size_t n = stamps.size();
    if (latitude.size() != n || longitude.size() != n) {
        throw std::invalid_argument("IONEX query vectors must have matching lengths");
    }
    check_ionex_view(values);
    const rinexpy_native::IonexGrid grid{
        values.data(), static_cast<std::ptrdiff_t>(values.stride(0)),
        static_cast<std::ptrdiff_t>(values.stride(1)),
        static_cast<std::ptrdiff_t>(values.stride(2))};
    const auto epochs = ionex_view(times), query = ionex_view(stamps);
    const auto rows = ionex_view(lat), cols = ionex_view(lon);
    const auto y = ionex_view(latitude), x = ionex_view(longitude);
    double* out = new double[n ? n : 1];
    nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    {
        nb::gil_scoped_release release;
        rinexpy_native::interpolate_ionex_kernel(
            epochs, rows, cols, grid, query, y, x, max_gap_ns, seam, rotate, out);
    }
    return nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::device::cpu>(
        out, 1, &n, owner);
}

nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::device::cpu>
interpolate_ionex_sites_py(
    IonexVector<std::int64_t> times,
    nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> table,
    IonexVector<std::int64_t> stamps, double max_gap_ns) {
    const std::size_t sites = table.shape(1);
    if (!times.size() || !sites || table.shape(0) != times.size()) {
        throw std::invalid_argument("expected one nonempty site row per IONEX epoch");
    }
    check_ionex_view(table);
    const auto epochs = ionex_view(times), query = ionex_view(stamps);
    constexpr auto max_size = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double);
    if (stamps.size() > max_size / sites) {
        throw std::invalid_argument("IONEX site output too large");
    }
    const std::size_t shape[2] = {stamps.size(), sites};
    const std::size_t count = shape[0] * sites;
    double* out = new double[count ? count : 1];
    nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    {
        nb::gil_scoped_release release;
        rinexpy_native::interpolate_ionex_sites_kernel(
            epochs, table.data(), sites, query, max_gap_ns, out);
    }
    return nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::device::cpu>(
        out, 2, shape, owner);
}

// Iterative SPP LSQ solver. Returns (position3, clock_bias, n_iter,
// converged, residuals_ndarray).
nb::tuple spp_solve_py(
    nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> sv_ecef,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> pseudorange,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> init_xyz,
    double tol, int max_iter) {
    if (sv_ecef.shape(1) != 3) {
        throw std::invalid_argument("sv_ecef must be (n_sv, 3)");
    }
    const std::size_t n_sv = sv_ecef.shape(0);
    if (pseudorange.size() != n_sv) {
        throw std::invalid_argument(
            "pseudorange length must equal sv_ecef row count");
    }
    if (init_xyz.size() != 3) {
        throw std::invalid_argument("init_xyz must be length 3");
    }
    double* residuals = new double[n_sv ? n_sv : 1];
    auto res = rinexpy_native::spp_solve_iterative(
        sv_ecef.data(), pseudorange.data(), n_sv,
        init_xyz.data(), tol, max_iter, residuals);

    std::size_t shape[1] = { n_sv };
    nb::capsule owner(residuals, [](void* p) noexcept {
        delete[] static_cast<double*>(p);
    });
    auto residuals_arr = nb::ndarray<nb::numpy, double, nb::ndim<1>,
                                     nb::device::cpu>(
        residuals, 1, shape, owner);
    return nb::make_tuple(res.x, res.y, res.z, res.clock_bias_s,
                          res.n_iter, res.converged, residuals_arr);
}

// SSR orbit correction in RAC frame -> ECEF. Returns a fresh (3,)
// ndarray so the caller doesn't have to pre-allocate.
nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::device::cpu>
apply_ssr_orbit_correction_py(
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> r_in,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> v_in,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> rac0,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> racdot,
        double elapsed_s) {
    if (r_in.size() != 3 || v_in.size() != 3 || rac0.size() != 3 || racdot.size() != 3) {
        throw std::invalid_argument(
            "r_in, v_in, rac0, racdot must each be length 3");
    }
    double* out = new double[3];
    rinexpy_native::apply_ssr_orbit_correction(
        r_in.data(), v_in.data(), rac0.data(), racdot.data(),
        elapsed_s, out);
    std::size_t shape[1] = { 3 };
    nb::capsule owner(out, [](void* p) noexcept {
        delete[] static_cast<double*>(p);
    });
    return nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::device::cpu>(
        out, 1, shape, owner);
}

// SSR clock correction. Scalar in, scalar out.
double apply_ssr_clock_correction_py(double broadcast_clock_s,
                                     double c0, double c1, double c2,
                                     double elapsed_s) {
    return rinexpy_native::apply_ssr_clock_correction(
        broadcast_clock_s, c0, c1, c2, elapsed_s);
}

// GPS LNAV subframe decoder. Accepts the 10 30-bit words as a
// 40-byte little-endian bytes object (struct.pack('<10I', *words))
// — cheaper than np.asarray for the small fixed-length input.
nb::dict decode_lnav_subframe_py(nb::bytes words_bytes, int expected_id) {
    if (words_bytes.size() < 40) {
        throw std::invalid_argument(
            "LNAV subframe needs 10 little-endian uint32 (40 bytes)");
    }
    std::uint32_t words[10];
    std::memcpy(words, words_bytes.c_str(), 40);
    rinexpy_native::LnavSubframe r = rinexpy_native::decode_lnav_subframe(
        words, expected_id);
    nb::dict d;
    d["subframe_id"] = r.subframe_id;
    d["tow_count"] = r.tow_count;
    if (expected_id == 1) {
        d["week"] = r.week;
        d["ca_or_p_on_l2"] = r.ca_or_p_on_l2;
        d["URA"] = r.ura;
        d["SV_health"] = r.sv_health;
        d["IODC"] = r.iodc;
        d["L2_P_data_flag"] = r.l2_p_data_flag;
        d["T_GD_s"] = r.tgd_s;
        d["t_oc_s"] = r.toc_s;
        d["a_f0_s"] = r.af0_s;
        d["a_f1_s_per_s"] = r.af1_s_per_s;
        d["a_f2_s_per_s2"] = r.af2_s_per_s2;
    } else if (expected_id == 2) {
        d["IODE"] = r.iode2;
        d["C_rs_m"] = r.crs_m;
        d["delta_n_rad_s"] = r.delta_n_rad_s;
        d["M_0_rad"] = r.m0_rad;
        d["C_uc_rad"] = r.cuc_rad;
        d["e"] = r.e_;
        d["C_us_rad"] = r.cus_rad;
        d["sqrt_A_root_m"] = r.sqrt_a_root_m;
        d["t_oe_s"] = r.toe_s;
        d["fit_interval_flag"] = r.fit_interval_flag;
        d["AODO"] = r.aodo;
    } else {
        d["C_ic_rad"] = r.cic_rad;
        d["Omega_0_rad"] = r.omega0_rad;
        d["C_is_rad"] = r.cis_rad;
        d["i_0_rad"] = r.i0_rad;
        d["C_rc_m"] = r.crc_m;
        d["omega_rad"] = r.omega_rad;
        d["Omega_dot_rad_s"] = r.omega_dot_rad_s;
        d["IODE"] = r.iode3;
        d["IDOT_rad_s"] = r.idot_rad_s;
    }
    return d;
}

// BeiDou D1 subframe 1.
nb::dict decode_beidou_d1_sf1_py(nb::bytes words_bytes) {
    if (words_bytes.size() < 40) {
        throw std::invalid_argument(
            "BeiDou D1 subframe needs 10 little-endian uint32 (40 bytes)");
    }
    std::uint32_t words[10];
    std::memcpy(words, words_bytes.c_str(), 40);
    rinexpy_native::BeidouD1Sf1 r = rinexpy_native::decode_beidou_d1_sf1(
        words);
    nb::dict d;
    d["subframe_id"] = r.subframe_id;
    d["satH1"] = r.sat_h1;
    d["AODC"] = r.aodc;
    d["URAI"] = r.urai;
    d["week"] = r.week;
    d["t_oc_s"] = r.toc_s;
    d["TGD1_s"] = r.tgd1_s;
    d["TGD2_s"] = r.tgd2_s;
    d["iono_alpha"] = nb::make_tuple(r.alpha0, r.alpha1, r.alpha2, r.alpha3);
    d["iono_beta"] = nb::make_tuple(r.beta0, r.beta1, r.beta2, r.beta3);
    d["a0_s"] = r.a0_s;
    d["a1_s_per_s"] = r.a1_s_per_s;
    d["a2_s_per_s2"] = r.a2_s_per_s2;
    d["AODE"] = r.aode;
    return d;
}

// BeiDou D2 page 1.
nb::dict decode_beidou_d2_page1_py(nb::bytes words_bytes) {
    if (words_bytes.size() < 40) {
        throw std::invalid_argument(
            "BeiDou D2 page needs 10 little-endian uint32 (40 bytes)");
    }
    std::uint32_t words[10];
    std::memcpy(words, words_bytes.c_str(), 40);
    rinexpy_native::BeidouD2P1 r = rinexpy_native::decode_beidou_d2_page1(
        words);
    nb::dict d;
    d["page_num"] = r.page;
    d["subframe_id"] = r.subframe_id;
    d["satH1"] = r.sat_h1;
    d["AODC"] = r.aodc;
    d["URAI"] = r.urai;
    d["week"] = r.week;
    d["t_oc_s"] = r.toc_s;
    d["TGD1_s"] = r.tgd1_s;
    d["TGD2_s"] = r.tgd2_s;
    d["a0_s"] = r.a0_s;
    d["a1_s_per_s"] = r.a1_s_per_s;
    d["a2_s_per_s2"] = r.a2_s_per_s2;
    d["AODE"] = r.aode;
    return d;
}

// MSB-first bit extraction. Numerical contract identical to
// rinexpy.rtcm3._bits: unsigned by default, sign-extend when
// is_signed=True. n_bits must be in [0, 64]. Returns a Python int so
// the unsigned-64-bit value range is representable losslessly.
nb::object read_bits_py(nb::bytes data, std::size_t start_bit,
                        unsigned n_bits, bool is_signed) {
    if (n_bits > 64) {
        throw std::invalid_argument("n_bits must be <= 64");
    }
    const auto* ptr = reinterpret_cast<const std::uint8_t*>(data.c_str());
    const std::size_t n = data.size();
    if (is_signed) {
        const std::int64_t s = rinexpy_native::read_bits_signed(
            ptr, n, start_bit, n_bits);
        return nb::int_(s);
    }
    const std::uint64_t u = rinexpy_native::read_bits(
        ptr, n, start_bit, n_bits);
    return nb::int_(u);
}

}  // namespace

NB_MODULE(_ext, m) {
    m.doc() = "Internal C++ acceleration for rinexpy.obs3 and rinexpy.rtcm3.";

    m.def(
        "decode_obs_batch",
        &decode_obs_batch_py<true>,
        nb::arg("flat"),
        nb::arg("n_lines"),
        nb::arg("n_obs"),
        "Decode N concatenated SV observation lines into a (N, n_obs*3) "
        "float64 array.\n\n"
        "Drop-in replacement for rinexpy._jit.decode_obs_batch with the "
        "same numerical contract: each cell is (value, LLI, SSI); empty "
        "cells become NaN.");

    m.def(
        "decode_obs_values",
        &decode_obs_batch_py<false>,
        nb::arg("flat"),
        nb::arg("n_lines"),
        nb::arg("n_obs"),
        "Decode fixed-width observation values into a (N, n_obs) float64 array.");

    m.def(
        "scan_clk_rows",
        &scan_clk_rows_py,
        nb::arg("rows").noconvert(),
        nb::arg("start"),
        "Validate fixed CLK rows and return a boolean AS mask. Each uint8 row must "
        "include its newline. The zero-based epoch column is 8 or 13.");

    m.def(
        "decode_clk_fields",
        &decode_clk_fields_py,
        nb::arg("fields").noconvert(),
        "Decode E19.12 clock fields in a uint8 array of shape (N, 19). Return NaN for "
        "nonstandard fields or exponents outside -10 through +34 for portable parsing.");

    m.def(
        "decode_sp3_fields",
        &decode_sp3_fields_py,
        nb::arg("fields").noconvert(),
        "Decode rows of four F14.6 orbit fields from a uint8 array of shape (N, 56).");

    m.def(
        "pack_obs3_rows",
        &pack_obs3_rows_py,
        nb::arg("block"), nb::arg("epochs").noconvert(), nb::arg("layouts"),
        "Select and pack plain observation rows at validated epoch offsets.");

    m.def(
        "format_obs_rows",
        &format_obs_rows_py,
        nb::arg("values").noconvert(),
        nb::arg("flags").noconvert().none() = nb::none(),
        "Pack a float64 (row, signal) block as F14.3 with optional ASCII indicator pairs.");

    m.def(
        "ubx_checksum",
        &ubx_checksum_py,
        nb::arg("data"),
        "UBX Fletcher checksum of the message class through the end of the payload.");

    m.def(
        "crc24q",
        &crc24q_py,
        nb::arg("data"),
        "RTCM3 CRC-24Q over `data`. Polynomial 0x1864CFB, init 0, no\n"
        "reflection, no final XOR. Returns the 24-bit checksum.");

    m.def(
        "read_bits",
        &read_bits_py,
        nb::arg("data"),
        nb::arg("start_bit"),
        nb::arg("n_bits"),
        nb::arg("is_signed") = false,
        "MSB-first bit extraction. Reads `n_bits` (<=64) from `data` at\n"
        "bit offset `start_bit`. When `is_signed=True`, sign-extends.\n"
        "Bit-identical to rinexpy.rtcm3._bits.");

    m.def(
        "lambda_ils",
        &lambda_ils_py,
        nb::arg("a_float"),
        nb::arg("Q"),
        nb::arg("n_cands"),
        nb::arg("max_nodes"),
        nb::arg("max_seconds"),
        "LAMBDA branch-and-bound integer least squares. Returns\n"
        "(candidates int64 (k,n), sq_errors float64 (k,), L (n,n), nodes,\n"
        "aborted_reason in {0,1,2}).");
    // Leave the old symbol available for direct native callers.
    m.attr("lambda_ils_reduced") = m.attr("lambda_ils");

    m.def(
        "decode_msm",
        &decode_msm_py,
        nb::arg("body"),
        nb::arg("msm_kind"),
        "Decode an RTCM3 MSM1 through MSM7 frame\n"
        "body. Returns a dict of header scalars plus several typed\n"
        "ndarrays (sv_indices, signal_indices, cell_mask, the per-SV\n"
        "block, and parallel arrays of per-cell observations).");
    // Distinguish the corrected compact and no-rate layouts on older wheels.
    m.attr("decode_msm_standard") = m.attr("decode_msm");
    using Tracks = rinexpy_native::MsmTracks;
    nb::class_<Tracks>(m, "_MsmTracks")
        .def(nb::init<std::string, bool>())
        .def("stage", [](Tracks& tracks, int id, nb::bytes body) {
            const auto& frame = tracks.stage(
                reinterpret_cast<const std::uint8_t*>(body.c_str()), body.size(), id);
            nb::dict result;
            result["station_id"] = frame.station_id;
            result["tow_ms"] = frame.tow_ms;
            if (frame.payload_truncated) {
                result["payload_truncated"] = true;
            } else if (id == 1085 || id == 1087) {
                nb::list channels;
                for (int i = 0; i < frame.n_sv; ++i) {
                    channels.append(nb::make_tuple(frame.sv_indices[i], frame.extended_info[i] - 7));
                }
                result["channels"] = channels;
            }
            return result;
        })
        .def("append", &Tracks::append)
        .def("take", [](Tracks& tracks) {
            nb::list result;
            auto rows = tracks.take();
            // Release each track as it is transferred to Python.
            while (!rows.empty()) {
                auto node = rows.extract(rows.begin());
                const int key = node.key();
                const auto& data = node.mapped();
                result.append(nb::make_tuple(key / 2048, (key / 32) % 64, key % 32 + 1,
                    nb::bytes(data.data(), data.size() * sizeof(Tracks::Row))));
            }
            return result;
        });
    m.def("decode_msm_message", &decode_msm_message_py, nb::arg("body"), nb::arg("msg_id"),
          "Decode an RTCM3 multi-signal payload directly into Python records.");

    m.def(
        "interpolate_sp3_lagrange",
        &interpolate_sp3_py,
        nb::arg("src_t"),
        nb::arg("pos"),
        nb::arg("query"),
        nb::arg("span"),
        "Batched order-(span-1) Lagrange interpolation for SP3-style\n"
        "satellite positions. Returns a fresh (n_q, n_sv, 3) float64\n"
        "ndarray. src_t / query are int64 ns since epoch; pos is\n"
        "(n_src, n_sv, 3) row-major float64.");

    m.def(
        "decode_lnav_subframe",
        &decode_lnav_subframe_py,
        nb::arg("words"),
        nb::arg("expected_id"),
        "Decode a GPS LNAV subframe (id 1, 2, or 3). `words` is the 10\n"
        "raw 30-bit ints; the kernel strips parity internally. Returns\n"
        "the same dict shape rinexpy.gps_lnav emits.");

    m.def(
        "decode_beidou_d1_sf1",
        &decode_beidou_d1_sf1_py,
        nb::arg("words"),
        "Decode a BeiDou D1 subframe 1 (clock + ionosphere).");

    m.def(
        "decode_beidou_d2_page1",
        &decode_beidou_d2_page1_py,
        nb::arg("words"),
        "Decode a BeiDou D2 page 1 (clock parameters, GEO 500 bps).");

    m.def(
        "ppp_antenna_effects", &ppp_antenna_effects_py,
        nb::arg("position"), nb::arg("receiver"), nb::arg("sun"),
        nb::arg("rx_x"), nb::arg("rx_y"), nb::arg("previous"), nb::arg("index"),
        nb::arg("offsets"), nb::arg("angle"), nb::arg("variations"),
        "Correct satellite phase centres and compute wind-up, sharing nominal yaw axes.");

    m.def(
        "saastamoinen_slant", &saastamoinen_slant_py,
        nb::arg("elevation"), nb::arg("zenith_hpa"),
        "Evaluate classical slant delays for a station's pressure and wet term in hPa.");

    m.def(
        "troposphere_mapping", &troposphere_mapping_py,
        nb::arg("elevation"), nb::arg("altitude"), nb::arg("ah"), nb::arg("bh"),
        nb::arg("ch"), nb::arg("aw"), nb::arg("bw"), nb::arg("cw"),
        "Evaluate Niell or gridded VMF1 mapping factors at elevations in degrees.");

    m.def(
        "receiver_pcv", &receiver_pcv_py,
        nb::arg("azimuth"), nb::arg("elevation"), nb::arg("zen_axis"),
        nb::arg("az_axis"), nb::arg("grid"), nb::arg("noazi"),
        "Interpolate a receiver ANTEX pattern for angular queries in degrees, returning metres.");

    m.def(
        "dop_qr", &dop_qr_py,
        nb::arg("positions"), nb::arg("receivers"), nb::arg("rotations"), nb::arg("min_up"),
        "Compute local dilution of precision, or request an SVD for ill-conditioned blocks.");

    m.def(
        "klobuchar_epoch", &klobuchar_epoch_py,
        nb::arg("alpha"), nb::arg("beta"), nb::arg("latitude"), nb::arg("longitude"),
        nb::arg("azimuth"), nb::arg("elevation"), nb::arg("sow"),
        "Return GPS L1 code delays in metres for one station epoch.");

    m.def(
        "receive_frame", &receive_frame_py, nb::arg("positions"), nb::arg("receiver"),
        "Rotate ECEF transmit positions to a fixed or moving receiver's frame in metres.");

    m.def(
        "rotate_enu", &rotate_enu_py,
        nb::arg("positions"), nb::arg("receivers"), nb::arg("rotations"), nb::arg("inverse"),
        "Convert blocks between ECEF positions and local ENU displacements in metres.");

    m.def(
        "receiver_geometry", &receiver_geometry_py,
        nb::arg("receiver"), nb::arg("positions"), nb::arg("rotation"), nb::arg("offset"),
        "Return azimuth, elevation and optionally the projected antenna offset.");

    m.def(
        "ppp_prefit", &ppp_prefit_py,
        nb::arg("receiver"), nb::arg("orbit"), nb::arg("target"), nb::arg("elevation"),
        nb::arg("min_elevation"), nb::arg("clocks"), nb::arg("tropo"), nb::arg("wet"),
        nb::arg("zwd"), nb::arg("code"), nb::arg("phase"), nb::arg("ambiguities"),
        nb::arg("tracking"), nb::arg("start"), nb::arg("prior"),
        "Return masked PPP observations, clock estimates and screening bounds in metres.");

    m.def(
        "ppp_transmit_positions", &ppp_transmit_positions_py,
        nb::arg("receiver"), nb::arg("position"), nb::arg("velocity"),
        nb::arg("acceleration"), nb::arg("delay"), nb::arg("receiver_clock"),
        "Return transmit positions rotated to reception ECEF and satellite relativity in seconds.");

    m.def(
        "kalman_correct_observations", &kalman_correct_observations_py,
        nb::arg("sv"), nb::arg("clocks"), nb::arg("code"), nb::arg("phase"),
        nb::arg("tropo"), nb::arg("wet"),
        "Return corrected code and phase in metres, masking unavailable geometry.");

    m.def(
        "kalman_epoch_update",
        &kalman_epoch_update_py,
        nb::arg("x").noconvert(), nb::arg("P").noconvert(),
        nb::arg("initialized").noconvert(), nb::arg("sv"),
        nb::arg("code"), nb::arg("phase"), nb::arg("wet"),
        nb::arg("isb").noconvert(), nb::arg("code_var"), nb::arg("phase_var"),
        "Update the PPP state, covariance and carrier initialization flags in place.");

    m.def(
        "kalman_scalar_update_sparse",
        &kalman_scalar_update_py,
        nb::arg("x").noconvert(), nb::arg("P").noconvert(),
        nb::arg("h_indices").noconvert(), nb::arg("h_values"),
        nb::arg("innovation"), nb::arg("r"),
        "Joseph-form scalar EKF update with sparse H. Modifies x and P\n"
        "in place. h_indices/h_values describe the nonzero entries of\n"
        "the measurement row; the caller pre-computes the innovation.\n"
        "Runs in O(n^2) instead of the dense O(n^3) numpy version.");

    m.def(
        "hatch_filter",
        &hatch_filter_py,
        nb::arg("pr"), nb::arg("phi"),
        nb::arg("slips"), nb::arg("window"),
        "Carrier-smoothed code (Hatch filter) over one per-SV time\n"
        "series. `slips` can be None or a uint8 (n,) array.");

    m.def(
        "interpolate_ionex",
        &interpolate_ionex_py,
        nb::arg("times").noconvert(), nb::arg("lat").noconvert(), nb::arg("lon").noconvert(),
        nb::arg("values").noconvert(), nb::arg("stamps").noconvert(),
        nb::arg("latitude").noconvert(), nb::arg("longitude").noconvert(),
        nb::arg("max_gap_ns"), nb::arg("seam"), nb::arg("rotate"),
        "Interpolate one block of IONEX queries on increasing axes. Times are UTC ns.");

    m.def(
        "interpolate_ionex_sites",
        &interpolate_ionex_sites_py,
        nb::arg("times").noconvert(), nb::arg("table").noconvert(),
        nb::arg("stamps").noconvert(), nb::arg("max_gap_ns"),
        "Interpolate sampled IONEX site rows in time. Times are UTC ns.");

    nb::class_<rinexpy_native::CrinexSVDecoder>(m, "CrinexSVDecoder",
        "Fused per-SV CRINEX data-line decoder. Construct with a 3-char\n"
        "PRN, n_obs (the number of obs types for the SV), and a\n"
        "`flags_are_absolute` flag (False for CRINEX 3 = positional\n"
        "TextDiff on LLI/SSI; True for CRINEX 1 = clear flags on missing\n"
        "observations). Call .decode_line(crx_line) per epoch to get the\n"
        "raw n_obs * 16-char obs string.")
        .def(nb::init<std::string, std::size_t, bool>(),
             nb::arg("sv_label"), nb::arg("n_obs"),
             nb::arg("flags_are_absolute") = false)
        .def("decode_line", &rinexpy_native::CrinexSVDecoder::decode_line,
             nb::arg("crx_line"))
        .def("decode_record", &rinexpy_native::CrinexSVDecoder::decode_record,
             nb::arg("crx_line"), "Decode a complete RINEX 3 line with its PRN and newline.")
        .def("decode_values", [](rinexpy_native::CrinexSVDecoder& self, const std::string& line,
                                 bool indicators) {
            const auto& row = self.decode_values(line, indicators);
            return nb::bytes(row.data(), row.size() * sizeof(double));
        }, nb::arg("crx_line"), nb::arg("indicators") = false,
             "Return native float64 bytes for values or (value, LLI, SSI) triples. Gaps are NaN.")
        .def("advance", &rinexpy_native::CrinexSVDecoder::advance,
             nb::arg("crx_line"), "Consume a skipped observation, preserving difference state.")
        .def_prop_ro("sv_label", &rinexpy_native::CrinexSVDecoder::sv_label)
        .attr("validated_fields") = true;
    m.attr("CrinexSVDecoder").attr("blank_indicators") = true;

    nb::class_<rinexpy_native::TextDiffState>(m, "TextDiffState",
        "CRINEX TextDiff state: position-wise character-delta encoder.\n"
        "Use reset() before the first line of each text field; subsequent\n"
        "step(input) returns the reconstructed absolute text.")
        .def(nb::init<>())
        .def("reset", &rinexpy_native::TextDiffState::reset)
        .def("step", &rinexpy_native::TextDiffState::step, nb::arg("delta"),
             "Apply one TextDiff input line; return reconstructed line.");

    nb::class_<CrinexChannelPy>(m, "CrinexChannel",
        "Per-channel CRINEX k-th order integer-differencing\n"
        "reconstructor (Hatanaka 2008 §3). Pair one instance per\n"
        "(SV, observation-type) channel with the Python-side format\n"
        "parser.")
        .def(nb::init<>())
        .def("reset", &CrinexChannelPy::reset, nb::arg("order"),
             "Reset the accumulator buffer to a fresh k-th order chain.")
        .def("step", &CrinexChannelPy::step, nb::arg("delta"),
             "Push one transmitted delta through the chain and return\n"
             "the reconstructed absolute integer value at this epoch.");

    m.def(
        "spp_solve",
        &spp_solve_py,
        nb::arg("sv_ecef"), nb::arg("pseudorange"),
        nb::arg("init_xyz"), nb::arg("tol"), nb::arg("max_iter"),
        "Iterative single-point-positioning least-squares solver.\n"
        "Returns (x, y, z, clock_bias_s, n_iter, converged_flag,\n"
        "postfit_residuals_ndarray).");
    // Older wheels returned residuals from before the final clock update.
    m.attr("spp_solve_postfit") = m.attr("spp_solve");

    m.def(
        "apply_ssr_orbit_correction",
        &apply_ssr_orbit_correction_py,
        nb::arg("r_in"), nb::arg("v_in"),
        nb::arg("rac0"), nb::arg("racdot"),
        nb::arg("elapsed_s"),
        "Apply an SSR orbit correction (RAC frame at the SSR epoch +\n"
        "linear rate) to a broadcast ECEF position. Returns a fresh\n"
        "(3,) float64 ndarray.");

    m.def(
        "gpt2w_surface", &gpt2w_surface_py, nb::arg("grid").noconvert(),
        nb::arg("i0"), nb::arg("i1"), nb::arg("j0"), nb::arg("j1"),
        nb::arg("wy"), nb::arg("wx"), nb::arg("days"), nb::arg("height"),
        nb::arg("seasonal"), nb::arg("legacy") = false,
        "Evaluate nine GPT2w fields for an ellipsoidal height in metres.\n"
        "Supply days since MJD 51544.5 and the surrounding cell indices.");

    m.def(
        "gpt2w_eval_cell",
        &gpt2w_eval_cell_py,
        nb::arg("cells"),
        nb::arg("w_lat"), nb::arg("w_lon"),
        nb::arg("doy"), nb::arg("altitude_m"),
        "Legacy geoid-first GPT2w, day of year and ellipsoidal height.\n"
        "Takes a flat 4-corner x 44-column buffer and returns 7 fields\n"
        "(pressure, temperature, e, a_h, a_w, T_lapse, undulation).");

    m.def(
        "apply_ssr_clock_correction",
        &apply_ssr_clock_correction_py,
        nb::arg("broadcast_clock_s"),
        nb::arg("c0"), nb::arg("c1"), nb::arg("c2"),
        nb::arg("elapsed_s"),
        "Apply an SSR clock-polynomial correction to a broadcast clock\n"
        "bias. Returns the precise clock bias in seconds.");
    m.attr("apply_ssr_clock_bias") = m.attr("apply_ssr_clock_correction");
}
