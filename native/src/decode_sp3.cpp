// Exact decimal conversion for the four numeric SP3 P and V fields.
#include "decode_sp3.hpp"

#include <cstring>
#include <limits>

namespace rinexpy_native {
namespace {

inline bool parse_sp3_number(const std::uint8_t* field, double& result) noexcept {
    if (field[7] != '.') {
        // The sparse reader pads absent PRNs with a NUL-padded "nan".
        // Explicit blanks can also occur at the end of truncated products.
        static constexpr char missing[14] = "nan";
        static constexpr char empty[14] = {};
        if (std::memcmp(field, missing, 14) && std::memcmp(field, empty, 14) &&
            std::memcmp(field, "              ", 14)) {
            return false;
        }
        result = std::numeric_limits<double>::quiet_NaN();
        return true;
    }

    unsigned i = 0;
    while (i < 7 && field[i] == ' ') ++i;
    const bool negative = field[i] == '-';
    if (negative || field[i] == '+') ++i;
    if (i == 7) return false;

    std::int64_t whole = 0;
    for (; i < 7; ++i) {
        const unsigned digit = field[i] - '0';
        if (digit > 9) return false;
        whole = whole * 10 + digit;
    }

    // Decode the fixed-size fraction in parallel decimal pairs. Reading
    // individual bytes is valid for every row alignment and never touches
    // the byte after the last field of the last record.
    const unsigned a = field[8] - '0', b = field[9] - '0';
    const unsigned c = field[10] - '0', d = field[11] - '0';
    const unsigned e = field[12] - '0', f = field[13] - '0';
    if (a > 9 || b > 9 || c > 9 || d > 9 || e > 9 || f > 9) return false;
    const auto fraction = (10 * a + b) * 10000 + (10 * c + d) * 100 + 10 * e + f;

    // At most 13 decimal digits, so the integer is exact in a double.
    // A single division also preserves the rounding of the portable path.
    const auto value = static_cast<double>(whole * 1000000 + fraction) / 1000000.0;
    result = negative ? -value : value;
    return true;
}

}  // namespace

bool decode_sp3_fields(const std::uint8_t* first, std::size_t rows,
                       std::size_t stride, double* out) noexcept {
    for (std::size_t i = 0; i < rows; ++i) {
        const auto* row = first + i * stride;
        for (unsigned j = 0; j < 4; ++j) {
            if (!parse_sp3_number(row + j * 14, out[i * 4 + j])) return false;
        }
    }
    return true;
}

}  // namespace rinexpy_native
