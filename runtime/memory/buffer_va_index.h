#pragma once

// Which registered buffer a console VA falls in (VulkanContext::buffer_at, for vertex and index views and
// WriteBufferImmediate). Ranges are kept ordered by their first VA, so a lookup is a binary search instead of a scan of
// every registered resource. No Vulkan or Windows dependency; not thread-safe (VulkanContext guards it with
// resource_mutex_, like the bindings themselves).
//
// D3D12 lets placed buffers alias, so ranges may overlap. A lookup names the bytes it needs, [va, va + bytes), and
// returns, among the ranges that hold va, the one that starts closest below it (the larger ID on a tie) that also
// holds all of those bytes; when none does, the closest one that holds va. So a view that starts in a small placed
// buffer and runs past its end resolves to a larger buffer that aliases the same memory and holds all of it, instead
// of being cut at the small one's end (found in review of #2823). The walk goes down from the nearest start and stops
// once no range can still reach the VA, or, with a fallback found, once no range can still hold all the bytes; both
// are bounded by `longest_`. Without overlaps the first range it looks at is the answer, or none is.
// Ranges are grouped in size classes (see Class), so a lookup's walk is bounded per class by that class's longest
// range rather than by the longest range indexed anywhere.

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <utility>

namespace bootytrap {

template<typename Id>
class BufferVaIndex {
public:
    // Registers [va, va + size). A null VA or an empty range is not indexed (no lookup can land in it).
    void insert(std::uint64_t va, std::uint64_t size, Id id) {
        if (!va || !size) return;
        // The same (va, id) again: its new size replaces the old one, which may be in another class
        if (const auto known = sizes_by_key_.find({va, id}); known != sizes_by_key_.end()) {
            classes_[class_of(known->second)].erase(va, id, known->second);
            if (classes_[class_of(known->second)].ranges.empty()) used_ &= ~(1u << class_of(known->second));
            known->second = size;
        } else {
            sizes_by_key_.emplace(std::pair{va, id}, size);
        }
        classes_[class_of(size)].insert(va, size, id);
        used_ |= 1u << class_of(size);
    }

    // Forgets what insert(va, size, id) registered; nothing when it was not indexed.
    void erase(std::uint64_t va, Id id) {
        const auto known = sizes_by_key_.find({va, id});
        if (known == sizes_by_key_.end()) return;
        const unsigned c = class_of(known->second);
        classes_[c].erase(va, id, known->second);
        if (classes_[c].ranges.empty()) used_ &= ~(1u << c);
        sizes_by_key_.erase(known);
    }

    struct Hit {
        Id id;
        std::uint64_t start;  // the range's first VA
        std::uint64_t size;
    };

    // The range that holds `va`, preferring one that holds [va, va + bytes) (bytes 0 counts as 1); false when none
    // holds va. Among ranges that qualify, the one starting closest below va wins, the larger ID on a tie.
    bool find(std::uint64_t va, Hit& out, std::uint64_t bytes = 1) const {
        if (!bytes) bytes = 1;
        bool have_full = false, have_any = false;
        Hit full{}, any{};
        const auto closer = [](const Hit& a, const Hit& b) {
            return a.start != b.start ? a.start > b.start : a.id > b.id;
        };
        for (std::uint32_t used = used_; used;) {
            const unsigned c = unsigned(__builtin_ctz(used));
            used &= used - 1;
            Hit f{}, a{};
            bool hf = false, ha = false;
            classes_[c].find(va, bytes, f, hf, a, ha);
            if (hf && (!have_full || closer(f, full))) full = f, have_full = true;
            if (ha && (!have_any || closer(a, any))) any = a, have_any = true;
        }
        if (have_full) {
            out = full;
            return true;
        }
        if (have_any) out = any;
        return have_any;
    }

    std::size_t size() const { return sizes_by_key_.size(); }
    std::uint64_t longest() const {
        for (int c = kClasses - 1; c >= 0; --c)
            if (used_ >> c & 1) return classes_[c].longest;
        return 0;
    }

private:
    static constexpr Id max_id() { return ~Id(0); }

    // Ranges grouped by size, a factor of 4 per class: a class's walk stops once a range starting that low could not
    // reach the VA even at the class's largest size, so it visits only ranges of about the VA's own scale. One class
    // for everything let a few GiB-sized buffers (title heaps) stretch every lookup over thousands of small buffers
    // below the VA (sp650: 4.5 ms a frame in find on the submit thread).
    static constexpr int kClasses = 32;
    static unsigned class_of(std::uint64_t size) { return unsigned(63 - __builtin_clzll(size)) / 2; }

    struct Class {
        std::map<std::pair<std::uint64_t, Id>, std::uint64_t> ranges;  // (first VA, id) -> bytes
        std::multiset<std::uint64_t> sizes;
        std::uint64_t longest = 0;

        void insert(std::uint64_t va, std::uint64_t size, Id id) {
            ranges[{va, id}] = size;
            sizes.insert(size);
            longest = *sizes.rbegin();
        }
        void erase(std::uint64_t va, Id id, std::uint64_t size) {
            ranges.erase({va, id});
            if (const auto it = sizes.find(size); it != sizes.end()) sizes.erase(it);
            longest = sizes.empty() ? 0 : *sizes.rbegin();
        }
        // The closest range here that holds all the bytes (full) and the closest that holds va (any)
        void find(std::uint64_t va, std::uint64_t bytes, Hit& full, bool& has_full, Hit& any, bool& has_any) const {
            auto it = ranges.upper_bound({va, max_id()});
            while (it != ranges.begin()) {
                --it;
                const std::uint64_t start = it->first.first;
                const std::uint64_t offset = va - start;
                if (offset >= longest) break;
                if (has_any && bytes > longest - offset) break;
                if (offset >= it->second) continue;
                if (!has_any) any = {it->first.second, start, it->second}, has_any = true;
                if (bytes <= it->second - offset) {
                    full = {it->first.second, start, it->second};
                    has_full = true;
                    return;
                }
            }
        }
    };

    Class classes_[kClasses];
    std::uint32_t used_ = 0;  // classes holding any range
    std::map<std::pair<std::uint64_t, Id>, std::uint64_t> sizes_by_key_;  // (first VA, id) -> bytes, every range
};

} // namespace bootytrap
