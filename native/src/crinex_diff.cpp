// CRINEX difference-series initialization.

#include "crinex_diff.hpp"

#include <algorithm>

namespace rinexpy_native {

void crinex_channel_reset(CrinexChannelState* state, int order) noexcept {
    *state = {};
    state->order = std::clamp(order, 0, CrinexChannelState::MAX_ORDER);
}

}  // namespace rinexpy_native
