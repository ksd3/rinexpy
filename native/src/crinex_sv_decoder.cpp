// Fused per-SV CRINEX data-line decoder implementation.

#include "crinex_sv_decoder.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace rinexpy_native {

namespace {

constexpr double MISSING = std::numeric_limits<double>::quiet_NaN();

inline double indicator(char c) noexcept {
    return (c >= '0' && c <= '9') ? static_cast<double>(c - '0') : MISSING;
}

// Distinguish EOF from a legal empty observation record ("\n").
inline void check_record(const std::string& line) {
    if (line.empty()) throw std::invalid_argument("truncated CRINEX observation");
    if (line.size() > 32768) throw std::invalid_argument("overlong CRINEX observation");
}

// A scaled F14.3 measurement is below 10^13. Even a seventh-order
// difference is below 2^7 * 10^13, so sixteen digits suffice. Check
// before multiplying to keep the entire reconstruction within int64.
inline std::int64_t parse_int(const char* begin, const char* end) {
    std::int64_t sign = 1;
    if (begin != end && *begin == '-') { sign = -1; ++begin; }
    else if (begin != end && *begin == '+') { ++begin; }
    if (begin == end) {
        throw std::invalid_argument("missing CRINEX observation integer");
    }
    std::int64_t v = 0;
    for (; begin != end; ++begin) {
        const char c = *begin;
        if (c < '0' || c > '9' || v >= 1000000000000000LL) {
            throw std::invalid_argument("invalid CRINEX observation integer");
        }
        v = v * 10 + (c - '0');
    }
    return sign * v;
}

// Format `int_value` (= value_m * 1000) into a 14-char RINEX 3 F14.3
// field. The record is already space-padded. Matches the hatanaka
// reference: when |value| < 1, the leading "0" is omitted ("0.192"
// becomes ".192", "-0.192" becomes "-.192").
void format_f14_3(std::int64_t v, char* out) noexcept {
    const auto magnitude = static_cast<std::uint64_t>(v < 0 ? -v : v);
    const auto frac = static_cast<unsigned>(magnitude % 1000);
    out[10] = '.';
    out[11] = static_cast<char>('0' + frac / 100);
    out[12] = static_cast<char>('0' + (frac / 10) % 10);
    out[13] = static_cast<char>('0' + frac % 10);
    int pos = 10;
    for (auto whole = magnitude / 1000; whole; whole /= 10) {
        out[--pos] = static_cast<char>('0' + whole % 10);
    }
    if (v < 0) out[--pos] = '-';
}

}  // namespace

CrinexSVDecoder::CrinexSVDecoder(std::string sv_label, std::size_t n_obs,
                                 bool flags_are_absolute)
    : sv_(std::move(sv_label)),
      n_obs_(n_obs),
      flags_absolute_(flags_are_absolute),
      channels_(n_obs),
      filled_(n_obs, 0),
      flags_(2 * n_obs, ' ') {}

std::string CrinexSVDecoder::decode_line(const std::string& line) {
    // Output buffer: n_obs * 16. Caller prepends a 3-char PRN for
    // RINEX 3 output, or wraps the buffer into 80-char (5-obs) lines
    // for RINEX 2 output. No rstrip; trailing-space trimming is
    // version-specific.
    std::string out(n_obs_ * 16, ' ');
    decode_fields<Output::Text>(line, out.data());
    return out;
}

std::string CrinexSVDecoder::decode_record(const std::string& line) {
    check_record(line);
    std::string out(sv_.size() + n_obs_ * 16 + 1, ' ');
    sv_.copy(out.data(), sv_.size());
    decode_fields<Output::Text>(line, out.data() + sv_.size());
    std::size_t len = out.size() - 1;
    while (len > sv_.size() && out[len - 1] == ' ') --len;
    out[len] = '\n';
    out.resize(len + 1);
    return out;
}

const std::vector<double>& CrinexSVDecoder::decode_values(const std::string& line,
                                                          bool indicators) {
    check_record(line);
    values_.resize(n_obs_ * (indicators ? 3 : 1));
    if (indicators) decode_fields<Output::Triples>(line);
    else decode_fields<Output::Values>(line);
    return values_;
}

void CrinexSVDecoder::advance(const std::string& line) {
    check_record(line);
    decode_fields<Output::Skip>(line);
}

template<CrinexSVDecoder::Output output>
void CrinexSVDecoder::decode_fields(const std::string& line, char* text) {
    constexpr bool numeric = output == Output::Values || output == Output::Triples;
    constexpr std::size_t stride = output == Output::Triples ? 3 : 1;
    const char* p = line.data();
    const char* end = p + line.size();
    while (end != p && (end[-1] == '\n' || end[-1] == '\r')) --end;

    for (std::size_t i = 0; i < n_obs_; ++i) {
        // Find next space (or end).
        const char* sp = p;
        while (sp < end && *sp != ' ') ++sp;
        if (sp == p) {
            // A missing channel requires a fresh k& prefix before
            // reuse, so defer clearing its history until that reset.
            filled_[i] = 0;
            if constexpr (numeric) values_[i * stride] = MISSING;
        } else {
            // A blank ends this observation's differential series. A
            // returning channel must supply its order and initial value.
            if ((sp - p) >= 2 && p[1] == '&') {
                const int order = p[0] - '0';
                if (order < 0 || order > CrinexChannelState::MAX_ORDER) {
                    throw std::invalid_argument("unsupported CRINEX difference order");
                }
                crinex_channel_reset(&channels_[i], order);
                filled_[i] = 0;
                p += 2;
            } else if (!filled_[i]) {
                throw std::invalid_argument("uninitialized CRINEX observation");
            }
            const auto delta = parse_int(p, sp);
            const auto value = crinex_channel_step(&channels_[i], delta);
            if (value <= -1000000000000LL || value >= 10000000000000LL) {
                filled_[i] = 0;
                throw std::invalid_argument("CRINEX observation exceeds F14.3 width");
            }
            if constexpr (output == Output::Text) format_f14_3(value, &text[i * 16]);
            if constexpr (numeric) values_[i * stride] = static_cast<double>(value) / 1000.0;
            filled_[i] = 1;
        }
        // Advance p past the space (if any).
        p = (sp < end) ? sp + 1 : end;
    }

    // Whatever remains is the LLI/SSI text.
    //
    // CRINEX 3: positional TextDiff against the previous epoch
    //   (' ' = keep prev, '&' = the new char is space, others = override).
    //
    // CRINEX 1 uses the same character differences, but a missing
    // observation implicitly clears the two flags of that channel.
    // CRINEX 3 transmits explicit '&' for a flag returning to blank.
    const auto length = static_cast<std::size_t>(end - p);
    for (std::size_t k = 0; k < length && k < flags_.size(); ++k) {
        if (p[k] != ' ') flags_[k] = p[k] == '&' ? ' ' : p[k];
    }
    // Keep the flag history for later epochs even when skipping rows.
    // CRINEX 1 clears that history on a gap. Neither format reports
    // flags on an absent observation.
    if constexpr (output == Output::Values || output == Output::Skip) {
        if (!flags_absolute_) return;
    }
    for (std::size_t i = 0; i < n_obs_; ++i) {
        if (!filled_[i]) {
            if (flags_absolute_) flags_[2 * i] = flags_[2 * i + 1] = ' ';
            if constexpr (output == Output::Triples) {
                values_[3 * i + 1] = values_[3 * i + 2] = MISSING;
            }
        } else if constexpr (output == Output::Text) {
            text[i * 16 + 14] = flags_[2 * i];
            text[i * 16 + 15] = flags_[2 * i + 1];
        } else if constexpr (output == Output::Triples) {
            values_[3 * i + 1] = indicator(flags_[2 * i]);
            values_[3 * i + 2] = indicator(flags_[2 * i + 1]);
        }
    }
}

}  // namespace rinexpy_native
