// Gather selected satellite rows from a bounded chunk of ordinary RINEX
// 3/4 text. Python owns header semantics and epoch filtering.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace rinexpy_native {

using Obs3Layout = std::pair<std::string, std::vector<int>>;

struct PackedObs3 {
    std::vector<std::string> satellites;
    std::vector<std::int64_t> positions;  // interleaved epoch and local satellite index
    std::string cells;
};

std::vector<PackedObs3> pack_obs3_rows(
    const char* text, std::size_t length,
    const std::int64_t* epochs, std::size_t n_epochs,
    const std::vector<Obs3Layout>& layouts,
    std::vector<std::size_t>& truncated);

}  // namespace rinexpy_native
