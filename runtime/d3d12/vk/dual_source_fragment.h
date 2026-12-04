#pragma once
// Dual-source blending (a PSO whose render target 0 blends with SRC1_COLOR / SRC1_ALPHA): the console's pixel shader
// exports the second source to MRT1, which the translator declares as an output at Location 1. Vulkan takes the
// second source from Location 0, Index 1; an output at Location 1 goes to a render target the pipeline does not have,
// and the blend reads an undefined second source (0 on RADV: dst * 0 erased what was behind the GTA VI ped alpha
// layers, a dark shape in the ped's outline). dual_source_patch_fragment moves that output to Location 0, Index 1.
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bootytrap {

// The words with the Location 1 output moved to Location 0, Index 1; empty when there is nothing to move (no
// Location 1 output, or it already has an Index).
inline std::vector<std::uint32_t> dual_source_patch_fragment(const std::vector<std::uint32_t>& words) {
    constexpr std::uint32_t kDecorate = 71, kVariable = 59, kOutput = 3, kLocation = 30, kIndex = 32;
    if (words.size() < 5 || words[0] != 0x07230203) return {};
    std::unordered_set<std::uint32_t> outputs, indexed;
    std::unordered_map<std::uint32_t, std::size_t> location_one;  // id -> word offset of its Location literal
    for (std::size_t i = 5; i < words.size();) {
        const std::uint32_t count = words[i] >> 16, op = words[i] & 0xffff;
        if (!count || i + count > words.size()) return {};
        if (op == kVariable && count >= 4 && words[i + 3] == kOutput) outputs.insert(words[i + 2]);
        if (op == kDecorate && count >= 3) {
            if (words[i + 2] == kLocation && count >= 4 && words[i + 3] == 1) location_one[words[i + 1]] = i + 3;
            if (words[i + 2] == kIndex) indexed.insert(words[i + 1]);
        }
        i += count;
    }
    for (const auto& [id, at] : location_one) {
        if (!outputs.count(id) || indexed.count(id)) continue;
        std::vector<std::uint32_t> out(words.begin(), words.begin() + std::ptrdiff_t(at + 1));
        out[at] = 0;
        out.insert(out.end(), {(4u << 16) | kDecorate, id, kIndex, 1u});
        out.insert(out.end(), words.begin() + std::ptrdiff_t(at + 1), words.end());
        return out;
    }
    return {};
}

}  // namespace bootytrap
