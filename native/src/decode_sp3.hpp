#pragma once

#include <cstddef>
#include <cstdint>

namespace rinexpy_native {

// Four F14.6 numbers occupy 56 bytes in either a P or V record.
// The caller validates the stride and allocates rows * 4 doubles.
// Return false if a row needs the more permissive Python reader.
bool decode_sp3_fields(const std::uint8_t* first, std::size_t rows,
                       std::size_t stride, double* out) noexcept;

}  // namespace rinexpy_native
