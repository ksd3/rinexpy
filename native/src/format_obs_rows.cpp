#include "format_obs_rows.hpp"
#include "decode_obs_batch.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace rinexpy_native {
namespace {

using Word = std::uint64_t;
static_assert(sizeof(double) == sizeof(Word) && std::numeric_limits<double>::is_iec559,
              "Observation formatting requires IEEE 754 binary64");

// Multiplying by 1000.0 can round a value to a halfway point even when
// the original double falls just below it. Compute the exact product as
// an integer times a power of two before rounding once, ties to even.
Word thousandths(Word bits) {
    const unsigned exponent = static_cast<unsigned>((bits >> 52) & 0x7ff);
    if (exponent > 1023 + 33) {  // 2^34 already exceeds F14.3
        throw std::invalid_argument("measurement exceeds RINEX field width");
    }
    // A normal value is mantissa * 2^(exponent - 1023 - 52).
    // 1000 = 125 * 2^3, and a 53-bit mantissa times 125 fits in 60 bits.
    const unsigned shift = 1023 + 52 - 3 - exponent;
    if (shift > 60) return 0;  // includes subnormal numbers and signed zero
    constexpr Word leading_bit = Word{1} << 52;
    const Word numerator = ((bits & (leading_bit - 1)) | leading_bit) * 125;
    const Word whole = numerator >> shift;
    const Word half = Word{1} << (shift - 1);
    const Word remainder = numerator & (2 * half - 1);
    return whole + (remainder > half || (remainder == half && (whole & 1)));
}

constexpr auto decimal_pairs() {
    std::array<char, 200> pairs{};
    for (unsigned i = 0; i < 100; ++i) {
        pairs[2 * i] = static_cast<char>('0' + i / 10);
        pairs[2 * i + 1] = static_cast<char>('0' + i % 10);
    }
    return pairs;
}

// The decimal point is always at index 10. Write digits right to left
// into a space-filled field, preserving a minus sign even for -0.000.
void write_number(double value, char* out) {
    Word bits;
    std::memcpy(&bits, &value, sizeof bits);
    const bool negative = (bits >> 63) != 0;
    const Word rounded = thousandths(bits);
    if (rounded >= (negative ? 1'000'000'000'000ULL : 10'000'000'000'000ULL)) {
        throw std::invalid_argument("measurement exceeds RINEX field width");
    }
    static constexpr auto pairs = decimal_pairs();
    const Word fraction = rounded % 1000;
    out[10] = '.';
    out[11] = static_cast<char>('0' + fraction / 100);
    std::memcpy(out + 12, &pairs[2 * (fraction % 100)], 2);
    Word integer = rounded / 1000;
    char* cursor = out + 10;
    while (integer >= 100) {
        cursor -= 2;
        std::memcpy(cursor, &pairs[2 * (integer % 100)], 2);
        integer /= 100;
    }
    if (integer >= 10) {
        cursor -= 2;
        std::memcpy(cursor, &pairs[2 * integer], 2);
    } else {
        *--cursor = static_cast<char>('0' + integer);
    }
    if (negative) *--cursor = '-';
}

}  // namespace

std::string format_obs_rows(const double* values, const std::uint8_t* flags,
                            std::size_t cells) {
    std::string result(CELL_WIDTH * cells, ' ');
    for (std::size_t i = 0; i < cells; ++i) {
        char* out = result.data() + i * CELL_WIDTH;
        if (!std::isnan(values[i])) write_number(values[i], out);
        if (flags) {
            for (unsigned j = 0; j < 2; ++j) {
                const auto digit = flags[2 * i + j];
                if (digit != ' ' && (digit < '0' || digit > '9')) {
                    throw std::invalid_argument("indicators must be ASCII digits or spaces");
                }
                out[FIELD_WIDTH + j] = static_cast<char>(digit);
            }
        }
    }
    return result;
}

}  // namespace rinexpy_native
