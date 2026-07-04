// k-th order integer differencing kernel for the CRINEX (Hatanaka)
// compression format.
//
// Reference: Hatanaka, Y. (2008), "A Compression Format and Tools for
// GNSS Observation Data", Bulletin of the Geographical Survey
// Institute, 55, 21-30. Section 3.
//
// For each numeric channel (per-SV, per-observation-type), the CRINEX
// encoder transmits the k-th order forward differences of the integer
// representation of the value. The decoder maintains k accumulators
// and reconstructs the value at each epoch.
//
// This kernel is the per-channel reconstruction primitive. Building
// a full CRINEX -> RINEX decoder on top of it requires the format-
// parsing glue (per-epoch SV lists, init markers, LLI/SSI RLE) that
// the reference `crx2rnx` tool handles; that glue is intentionally
// kept in Python where iterating on edge cases is cheaper.

#pragma once

#include <cstddef>
#include <cstdint>

namespace rinexpy_native {

// One state per observation channel. sums[i] holds the previous i-th
// difference, with sums[0] the previous absolute measurement.
struct CrinexChannelState {
    static constexpr int MAX_ORDER = 7;
    std::int64_t sums[MAX_ORDER] = {};
    int order = 0;
    int active = 0;
};

// Reset on an explicit order prefix.
void crinex_channel_reset(CrinexChannelState* state, int order) noexcept;

// The first value is absolute. Each subsequent input increases the
// difference order by one until order k. Restore the lower differences
// from highest to lowest in place (Hatanaka 2008, Appendix 1, Eq. 3).
// For order zero the input is already the reconstructed measurement.
inline std::int64_t crinex_channel_step(CrinexChannelState* state,
                                         std::int64_t delta) noexcept {
    if (state->active < state->order) ++state->active;
    for (int i = state->active - 1; i >= 0; --i) {
        delta += state->sums[i];
        state->sums[i] = delta;
    }
    return delta;
}

}  // namespace rinexpy_native
