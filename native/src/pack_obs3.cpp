#include "pack_obs3.hpp"
#include "decode_obs_batch.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace rinexpy_native {
namespace {

// A single RINEX 3 epoch may declare up to 999 satellites and as
// many fields per satellite. Larger inputs are divided into blocks.
constexpr std::size_t max_cells = 1 << 20;

void pack(const std::vector<std::string_view>& rows, const std::vector<int>& fields,
          std::string& output) {
    if (rows.empty() || fields.empty()) return;
    const std::size_t width = fields.size() * CELL_WIDTH;
    const std::size_t start = fields.front() * CELL_WIDTH;
    const bool contiguous = fields.back() - fields.front() + 1 == static_cast<int>(fields.size());
    output.assign(width * rows.size(), ' ');
    char* dest = output.data();
    for (const auto row : rows) {
        if (contiguous) {
            if (row.size() > start)
                std::memcpy(dest, row.data() + start, std::min(width, row.size() - start));
        } else {
            for (std::size_t j = 0; j < fields.size(); ++j) {
                const std::size_t offset = fields[j] * CELL_WIDTH;
                if (offset >= row.size()) break;
                std::memcpy(dest + j * CELL_WIDTH, row.data() + offset,
                            std::min(CELL_WIDTH, row.size() - offset));
            }
        }
        dest += width;
    }
}

}  // namespace

std::vector<PackedObs3> pack_obs3_rows(
    const char* text, std::size_t length,
    const std::int64_t* epochs, std::size_t n_epochs,
    const std::vector<Obs3Layout>& layouts,
    std::vector<std::size_t>& truncated) {
    std::array<int, 256> index;
    index.fill(-1);
    std::size_t width = 1;
    for (std::size_t i = 0; i < layouts.size(); ++i) {
        const auto& [system, fields] = layouts[i];
        if (system.size() != 1 || index[static_cast<unsigned char>(system[0])] >= 0)
            throw std::invalid_argument("expected distinct one-letter observation systems");
        index[static_cast<unsigned char>(system[0])] = static_cast<int>(i);
        int last = -1;
        for (int field : fields) {
            if (field <= last || field >= 999)
                throw std::invalid_argument("observation indices must increase within 0..998");
            last = field;
        }
        width = std::max(width, fields.size());
    }

    std::vector<PackedObs3> result(layouts.size());
    std::vector<std::vector<std::string_view>> rows(layouts.size());
    std::unordered_map<unsigned, std::int64_t> satellites;
    std::size_t remaining = max_cells / width;
    for (std::size_t i = 0; i < n_epochs; ++i) {
        const auto epoch = epochs[3 * i], offset = epochs[3 * i + 1], count = epochs[3 * i + 2];
        if (epoch < 0 || offset < 0 || static_cast<std::uint64_t>(offset) > length ||
            count < 0 || count > 999 || static_cast<std::size_t>(count) > remaining) {
            throw std::invalid_argument("invalid observation block offset or satellite count");
        }
        remaining -= static_cast<std::size_t>(count);
        const char* next = text + offset;
        const char* end = text + length;
        for (int j = 0; j < count; ++j) {
            if (next == end || *next == '>') {
                truncated.push_back(i);
                break;
            }
            const char* line = next;
            const auto newline = static_cast<const char*>(std::memchr(line, '\n', end - line));
            next = newline ? newline + 1 : end;
            const int slot = index[static_cast<unsigned char>(line[0])];
            if (slot < 0 || next - line < 3) continue;
            auto& group = result[slot];
            const unsigned a = line[1] == ' ' ? '0' : static_cast<unsigned char>(line[1]);
            const unsigned b = line[2] == ' ' ? '0' : static_cast<unsigned char>(line[2]);
            if (a > 127 || b > 127) throw std::invalid_argument("invalid satellite label");
            const unsigned key = (static_cast<unsigned>(slot) << 16) | (a << 8) | b;
            const auto [it, added] = satellites.try_emplace(key, group.satellites.size());
            if (added)
                group.satellites.push_back({line[0], static_cast<char>(a), static_cast<char>(b)});
            if (layouts[slot].second.empty()) continue;
            group.positions.push_back(epoch);
            group.positions.push_back(it->second);
            const auto length = std::max<std::ptrdiff_t>(0, (newline ? newline : end) - line - 3);
            rows[slot].emplace_back(line + 3, static_cast<std::size_t>(length));
        }
    }
    for (std::size_t i = 0; i < layouts.size(); ++i)
        pack(rows[i], layouts[i].second, result[i].cells);
    return result;
}

}  // namespace rinexpy_native
