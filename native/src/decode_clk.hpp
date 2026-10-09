#pragma once

#include <cstddef>
#include <cstdint>

namespace rinexpy_native {

// Decode canonical E19.12 fields. A NaN asks the caller to parse an
// uncommon exponent or a nonstandard field through its portable path.
void decode_clk_fields(const std::uint8_t* first, std::size_t rows,
                       std::size_t stride, double* out) noexcept;

}  // namespace rinexpy_native
