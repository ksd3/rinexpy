// Fixed-width RINEX 2/3/4 measurements. Integer arithmetic is exact for
// all 14-digit fields until the final conversion to double.

#include "decode_obs_batch.hpp"

#include <cstring>
#include <limits>

namespace rinexpy_native {

namespace {

constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

inline bool is_space(std::uint8_t c) noexcept {
    return c == ' ' || c == '\t';
}

// Tolerate nonstandard precision, integer fields, and trailing spaces.
// Never silently parse a prefix of a damaged measurement.
double parse_decimal(const std::uint8_t* buf) noexcept {
    std::size_t i = 0;
    while (i < FIELD_WIDTH && is_space(buf[i])) ++i;
    if (i == FIELD_WIDTH) return NaN;

    const bool negative = buf[i] == '-';
    if (negative || buf[i] == '+') ++i;

    std::uint64_t magnitude = 0;
    std::uint64_t scale = 1;
    bool point = false;
    bool digit = false;
    for (; i < FIELD_WIDTH; ++i) {
        const auto c = buf[i];
        if (c >= '0' && c <= '9') {
            digit = true;
            magnitude = magnitude * 10 + (c - '0');
            if (point) scale *= 10;
        } else if (c == '.' && !point) {
            point = true;
        } else {
            break;
        }
    }
    while (i < FIELD_WIDTH && is_space(buf[i])) ++i;
    if (!digit || i != FIELD_WIDTH) return NaN;
    const double value = static_cast<double>(magnitude) / static_cast<double>(scale);
    return negative ? -value : value;
}

inline double parse_fixed_float(const std::uint8_t* cell) noexcept {
    // RINEX F14.3: decimal point at byte 10, then exactly three digits.
    // Empty measurements are common on mixed-signal receivers.
    if (cell[10] != '.') {
        if (std::memcmp(cell, "              ", FIELD_WIDTH) == 0) return NaN;
        return parse_decimal(cell);
    }

    const unsigned a = cell[11] - '0';
    const unsigned b = cell[12] - '0';
    const unsigned c = cell[13] - '0';
    if (a > 9 || b > 9 || c > 9) return parse_decimal(cell);

    std::size_t i = 0;
    while (cell[i] == ' ') ++i;
    const bool negative = cell[i] == '-';
    if (negative || cell[i] == '+') ++i;
    std::uint64_t integer = 0;
    for (; i < 10; ++i) {
        const unsigned digit = cell[i] - '0';
        if (digit > 9) return parse_decimal(cell);
        integer = integer * 10 + digit;
    }
    const auto magnitude = integer * 1000 + a * 100 + b * 10 + c;
    const double value = static_cast<double>(magnitude) / 1000.0;
    return negative ? -value : value;
}

inline double parse_indicator(std::uint8_t c) noexcept {
    return c >= '0' && c <= '9' ? c - '0' : NaN;
}

}  // namespace

void decode_one_cell(const std::uint8_t* buf,
                     std::size_t start,
                     double* out_row,
                     std::size_t col) noexcept {
    const auto* cell = buf + start;
    out_row[col * 3] = parse_fixed_float(cell);
    out_row[col * 3 + 1] = parse_indicator(cell[FIELD_WIDTH]);
    out_row[col * 3 + 2] = parse_indicator(cell[FIELD_WIDTH + 1]);
}

void decode_obs_batch(const std::uint8_t* flat,
                      std::size_t n_lines,
                      std::size_t n_obs,
                      double* out) noexcept {
    const std::size_t count = n_lines * n_obs;
    for (std::size_t i = 0; i < count; ++i) {
        decode_one_cell(flat, i * CELL_WIDTH, out, i);
    }
}

void decode_obs_values(const std::uint8_t* flat,
                       std::size_t n_lines,
                       std::size_t n_obs,
                       double* out) noexcept {
    const std::size_t count = n_lines * n_obs;
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = parse_fixed_float(flat + i * CELL_WIDTH);
    }
}

}  // namespace rinexpy_native
