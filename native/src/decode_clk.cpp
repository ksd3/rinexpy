#include "decode_clk.hpp"

#include <array>
#include <cstring>
#include <limits>

namespace rinexpy_native {
namespace {

constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

// 10^22 is the largest consecutive power whose odd factor (5^22)
// fits exactly in the 53-bit binary64 significand.
constexpr auto powers = [] {
    std::array<double, 23> values{};
    values[0] = 1.0;
    for (std::size_t i = 1; i < values.size(); ++i) values[i] = values[i - 1] * 10;
    return values;
}();

inline unsigned four_digits(const std::uint8_t* p) noexcept {
    const unsigned a = p[0] - '0', b = p[1] - '0';
    const unsigned c = p[2] - '0', d = p[3] - '0';
    if (a > 9 || b > 9 || c > 9 || d > 9) return 10000;
    return (10 * a + b) * 100 + 10 * c + d;
}

inline double parse_clock(const std::uint8_t* p) noexcept {
    // [ -+]d.ddddddddddddE[+-]dd. Read bytes independently so there
    // are no alignment requirements or reads beyond the last field.
    const bool negative = p[0] == '-';
    if ((!negative && p[0] != ' ' && p[0] != '+') || p[2] != '.' ||
        (p[15] != 'E' && p[15] != 'D' && p[15] != 'e' && p[15] != 'd') ||
        (p[16] != '+' && p[16] != '-')) {
        return NaN;
    }
    const unsigned leading = p[1] - '0';
    const unsigned tens = p[17] - '0', ones = p[18] - '0';
    const auto a = four_digits(p + 3);
    const auto b = four_digits(p + 7);
    const auto c = four_digits(p + 11);
    if (leading > 9 || tens > 9 || ones > 9 || a > 9999 || b > 9999 || c > 9999) {
        return NaN;
    }

    const int exponent = static_cast<int>(10 * tens + ones);
    const int scale = (p[16] == '-' ? -exponent : exponent) - 12;
    if (scale < -22 || scale > 22) return NaN;
    // All 13 digits form an exactly representable integer. A single
    // multiplication or division rounds the decimal directly to double.
    const auto digits = ((leading * 10000ULL + a) * 10000 + b) * 10000 + c;
    const double magnitude = static_cast<double>(digits);
    const double value = scale < 0 ? magnitude / powers[-scale] : magnitude * powers[scale];
    return negative ? -value : value;
}

}  // namespace

void decode_clk_fields(const std::uint8_t* first, std::size_t rows,
                       std::size_t stride, double* out) noexcept {
    for (std::size_t i = 0; i < rows; ++i) out[i] = parse_clock(first + i * stride);
}

bool scan_clk_rows(const std::uint8_t* first, std::size_t rows, std::size_t width,
                   std::size_t stride, std::size_t start, bool* satellite) noexcept {
    for (std::size_t i = 0; i < rows; ++i) {
        const auto* row = first + i * stride;
        // Every newline must be at the declared boundary. Equal total
        // lengths alone cannot prove that the rows are aligned.
        if (row[width - 1] != '\n' || std::memchr(row, '\n', width - 1) ||
            row[2] != ' ' || row[3] <= ' ' || row[start - 1] != ' ') {
            return false;
        }
        const bool is_sat = row[0] == 'A' && row[1] == 'S';
        if (is_sat) {
            if (row[4] <= ' ' || row[5] <= ' ' ||
                std::memcmp(row + 6, "       ", start - 6)) {
                return false;
            }
        } else if (row[1] != 'R' || (row[0] != 'A' && row[0] != 'C' && row[0] != 'D')) {
            return false;
        }
        // Two blanks, value count, three blanks, E19.12 bias, separator.
        // Counts above two require the continuation-aware parser.
        const auto* count = row + start + 26;
        if (count[0] != ' ' || count[1] != ' ' || (count[2] != '1' && count[2] != '2') ||
            std::memcmp(count + 3, "   ", 3) || count[25] > ' ') {
            return false;
        }
        satellite[i] = is_sat;
    }
    return true;
}

}  // namespace rinexpy_native
