// Accumulate full-range MSM observations without allocating Python
// dictionaries for each signal. The caller resolves calendar time,
// applies station and epoch selection, and checks GLONASS assignments.
#pragma once

#include "msm_decode.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rinexpy_native {

class MsmTracks {
public:
    // Status per constellation (GRESJCI order), then per DF395 bit.
    // 0 = unknown, 1 = excluded by selection, 2 = keep.
    explicit MsmTracks(std::string status, bool strict) :
        status_(std::move(status)), strict_(strict) {
        if (status_.size() != 7 * 32 || status_.find_first_not_of("012") != std::string::npos) {
            throw std::invalid_argument("expected 7 x 32 MSM signal selection entries");
        }
    }

    // Staging allows time or station filters to discard a frame simply
    // by advancing to the next one. Only append() commits measurements.
    const MsmResult& stage(const std::uint8_t* body, std::size_t size, int id) {
        ready_ = false;
        system_ = id / 10 - 107;
        kind_ = id % 10;
        if (system_ < 0 || system_ > 6 || kind_ < 4 || kind_ > 7) {
            throw std::invalid_argument("expected MSM4 through MSM7");
        }
        frame_ = decode_msm(body, size, kind_);
        ready_ = !frame_.payload_truncated;
        return frame_;
    }

    int append(std::int64_t ms) {
        if (!ready_) throw std::invalid_argument("no complete MSM frame staged");
        ready_ = false;
        const auto& r = frame_;
        int skipped = 0;
        for (std::size_t i = 0; i < r.obs_sv_k.size(); ++i) {
            const int sv = r.sv_indices[r.obs_sv_k[i]];
            const int sig = r.signal_indices[r.obs_sig_k[i]];
            const char status = status_[system_ * 32 + sig];
            if (status == '0' || (system_ == 3 && sv >= 39)) {
                if (strict_) {
                    const auto label = std::string(1, "GRESJCI"[system_]) +
                        (sv < 9 ? "0" : "") + std::to_string(sv + 1);
                    throw std::invalid_argument("unsupported RTCM signal " +
                        std::to_string(sig + 1) + " for " + label);
                }
                ++skipped;
                continue;
            }
            if (status == '1') continue;
            int lock = r.lock_time[i];
            if (kind_ >= 6) {
                if (strict_ && lock > 704) {
                    throw std::invalid_argument("reserved phase lock indicator " +
                                                std::to_string(lock));
                }
                lock = lock > 704 ? -1 : lock + 16;
            }
            auto& track = tracks_[(system_ * 64 + sv) * 32 + sig];
            track.push_back({static_cast<double>(ms), r.pseudorange_m[i], r.phase_m[i],
                             r.phase_range_rate_mps[i], r.cnr_dbhz[i], static_cast<double>(lock),
                             static_cast<double>(r.half_cycle_ambiguity[i])});
        }
        return skipped;
    }

    using Row = std::array<double, 7>;
    static_assert(sizeof(Row) == 7 * 8, "MSM tracks require packed float64 rows");
    using TrackMap = std::unordered_map<int, std::vector<Row>>;
    TrackMap take() { return std::exchange(tracks_, TrackMap{}); }

private:
    std::string status_;
    bool strict_;
    bool ready_ = false;
    int system_ = 0, kind_ = 0;
    MsmResult frame_;
    TrackMap tracks_;
};

}  // namespace rinexpy_native
