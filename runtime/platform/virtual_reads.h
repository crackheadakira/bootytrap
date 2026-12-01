// Reads of any file at offsets from kBase (1 TiB) up, where no real file reaches, are served from buffers the runtime
// registers before the game runs (platform/rpf_replace.h). The DirectStorage shim asks here first.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include "core/log.h"

namespace bootytrap::virtual_reads {

constexpr uint64_t kBase = 1ull << 40;
constexpr uint64_t kStride = 1ull << 32;

struct Range {
    uint64_t start = 0;
    std::vector<uint8_t> bytes;
    std::string name;
    std::atomic<bool> read{false};
};

// Append-only, and only before the game's first instruction, so readers need no lock
inline std::deque<Range>& ranges() {
    static std::deque<Range> list;
    return list;
}

inline uint64_t add(std::vector<uint8_t> bytes, std::string name) {
    Range& r = ranges().emplace_back();
    r.start = kBase + (ranges().size() - 1) * kStride;
    r.bytes = std::move(bytes);
    r.name = std::move(name);
    return r.start;
}

enum class Result { NotVirtual, Ok, Unmapped, Fault };

// [offset, offset + size) through `move`; zeros past the range's bytes, up to the next range
template <class Move>
Result read(uint64_t offset, void* destination, uint32_t size, Move move) {
    if (offset < kBase) return Result::NotVirtual;
    const uint64_t index = (offset - kBase) / kStride;
    if (index >= ranges().size() || (offset - kBase) % kStride + size > kStride) {
        BT_WARN("virtual-read", "0x%llx + 0x%x is outside every registered range\n",
                static_cast<unsigned long long>(offset), size);
        return Result::Unmapped;
    }
    Range& r = ranges()[index];
    const uint64_t at = offset - r.start;
    std::vector<uint8_t> out(size, 0);
    if (at < r.bytes.size())
        std::memcpy(out.data(), r.bytes.data() + at, std::min<uint64_t>(size, r.bytes.size() - at));
    if (!r.read.exchange(true))
        BT_INFO("virtual-read", "first read of %s: 0x%llx + 0x%x\n", r.name.c_str(),
                static_cast<unsigned long long>(at), size);
    return move(destination, out.data(), size) ? Result::Ok : Result::Fault;
}

}  // namespace bootytrap::virtual_reads
