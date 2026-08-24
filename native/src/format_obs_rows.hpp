// Concatenate F14.3 observation fields and optional ASCII indicator pairs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace rinexpy_native {

std::string format_obs_rows(const double* values, const std::uint8_t* flags,
                            std::size_t cells);

}  // namespace rinexpy_native
