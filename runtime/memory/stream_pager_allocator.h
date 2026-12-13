#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace rt::memory {

// Address allocation for the streaming pager. The caller serializes access and owns the slab backing.
// Retired storage remains unavailable until collect confirms that storage and GPU users have finished.
class StreamPagerAllocator {
public:
    static constexpr std::size_t page_bytes = 64u << 10;
    static constexpr std::size_t slot_bytes = 4u << 10;
    static constexpr std::size_t big_threshold = 61442;
    enum class Domain : std::uint8_t { cpu, gpu };

    struct Allocation {
        std::size_t address;
        std::size_t bytes;
        std::uint64_t id;
    };

    StreamPagerAllocator(std::size_t base, std::size_t bytes) : base_(base), pages_(bytes / page_bytes) {
        for (std::size_t at = 0; at < pages_;) {
            const auto count = std::bit_floor(pages_ - at);
            free_[std::countr_zero(count)].insert(at);
            at += count;
        }
    }

    std::optional<Allocation> allocate(std::size_t bytes, Domain domain) {
        if (bytes > pages_ * page_bytes) return std::nullopt;
        if (bytes >= big_threshold) {
            const auto pages = ceil_div(bytes, page_bytes);
            const auto order = std::bit_width(pages - 1);
            const auto page = take_pages(order);
            if (!page) return std::nullopt;
            committed_ += pages * page_bytes;
            return add(page_address(*page), bytes, pages * page_bytes, order, domain);
        }

        const auto count = std::max<std::size_t>(1, ceil_div(bytes, slot_bytes));
        const auto mask = bits(count);
        for (auto& [page, slot_page] : small_) {
            if (slot_page.domain != domain) continue;
            for (std::size_t slot = 0; slot + count <= slots_per_page; ++slot) {
                const auto used = std::uint16_t(mask << slot);
                if (slot_page.used & used) continue;
                slot_page.used |= used;
                return add(page_address(page) + slot * slot_bytes, bytes, count * slot_bytes, small_order, domain);
            }
        }
        const auto page = take_pages(0);
        if (!page) return std::nullopt;
        small_.emplace(*page, Small{mask, domain});
        committed_ += page_bytes;
        return add(page_address(*page), bytes, count * slot_bytes, small_order, domain);
    }

    bool release(Allocation allocation, std::uint64_t ticket) {
        const auto live = find(allocation);
        if (live == live_.end()) return false;
        retired_.push_back({live->second, ticket});
        live_.erase(live);
        return true;
    }

    // Keep the first n 4 KiB slots. The title only trims small allocations or single-page blocks.
    std::optional<Allocation> trim(Allocation allocation, std::size_t n, std::uint64_t ticket) {
        const auto live = find(allocation);
        if (live == live_.end() || n == 0 || n > slots_per_page) return std::nullopt;
        auto& current = live->second;
        const auto keep = n * slot_bytes;
        if (current.span <= keep) return current.allocation;
        if (current.order != small_order) {
            if (current.order != 0) return std::nullopt;
            small_.emplace(page_of(current.allocation.address), Small{bits(slots_per_page), current.domain});
            current.order = small_order;
        }
        auto tail = current;
        tail.allocation.address += keep;
        tail.span -= keep;
        retired_.push_back({tail, ticket});
        current.span = keep;
        current.allocation.bytes = std::min(current.allocation.bytes, keep);
        return current.allocation;
    }

    bool release_range(std::size_t address, std::size_t bytes, std::uint64_t ticket) {
        if (bytes > pages_ * page_bytes) return false;
        const auto alignment = bytes >= big_threshold ? page_bytes : slot_bytes;
        const auto span = std::max<std::size_t>(1, ceil_div(bytes, alignment)) * alignment;
        if (address < base_ || (address - base_) % alignment || span > pages_ * page_bytes) return false;
        auto found = live_.upper_bound(address);
        if (found == live_.begin()) return false;
        --found;
        const auto block = found->second;
        const auto prefix = address - block.allocation.address;
        if (prefix >= block.span || span > block.span - prefix) return false;
        if (!prefix && span == block.span) return release(block.allocation, ticket);
        if (block.order != small_order && block.order != 0) return false;

        // The title can release individual slots cut from an earlier single-page allocation.
        if (block.order == 0)
            small_.emplace(page_of(address), Small{bits(slots_per_page), block.domain});
        live_.erase(found);
        if (prefix) add(block.allocation.address, prefix, prefix, small_order, block.domain);
        const auto suffix = block.span - prefix - span;
        if (suffix) add(address + span, suffix, suffix, small_order, block.domain);
        retired_.push_back({{{address, bytes, 0}, span, small_order, block.domain}, ticket});
        return true;
    }

    bool trim_range(std::size_t address, std::size_t n, std::uint64_t ticket) {
        const auto found = live_.find(address);
        return found != live_.end() && trim(found->second.allocation, n, ticket).has_value();
    }

    template<class InUse>
    void collect(std::uint64_t completed_ticket, InUse&& in_use) {
        std::erase_if(retired_, [&](const Retired& r) {
            const auto& block = r.block;
            if (r.ticket > completed_ticket || in_use(block.allocation.address, block.span)) return false;
            const auto page = page_of(block.allocation.address);
            if (block.order != small_order) {
                put_pages(page, block.order);
                committed_ -= block.span;
                return true;
            }
            const auto offset = ((block.allocation.address - base_) % page_bytes) / slot_bytes;
            const auto slot_page = small_.find(page);
            slot_page->second.used &= std::uint16_t(~(bits(block.span / slot_bytes) << offset));
            if (!slot_page->second.used) {
                small_.erase(slot_page);
                put_pages(page, 0);
                committed_ -= page_bytes;
            }
            return true;
        });
    }

    std::size_t committed_bytes() const { return committed_; }
    std::size_t retired_count() const { return retired_.size(); }
    std::size_t retired_bytes() const {
        std::size_t n = 0;
        for (const auto& r : retired_) n += r.block.span;
        return n;
    }

private:
    static constexpr auto slots_per_page = page_bytes / slot_bytes;
    static constexpr auto small_order = std::numeric_limits<std::size_t>::max();

    struct Small { std::uint16_t used; Domain domain; };
    struct Block { Allocation allocation; std::size_t span, order; Domain domain; };
    struct Retired { Block block; std::uint64_t ticket; };

    static std::size_t ceil_div(std::size_t n, std::size_t d) { return n / d + (n % d != 0); }
    static std::uint16_t bits(std::size_t n) { return std::uint16_t((1u << n) - 1); }
    std::size_t page_address(std::size_t page) const { return base_ + page * page_bytes; }
    std::size_t page_of(std::size_t address) const { return (address - base_) / page_bytes; }

    Allocation add(std::size_t address, std::size_t bytes, std::size_t span, std::size_t order, Domain domain) {
        Allocation allocation{address, bytes, ++next_id_};
        live_.emplace(address, Block{allocation, span, order, domain});
        return allocation;
    }

    auto find(Allocation allocation) -> std::map<std::size_t, Block>::iterator {
        const auto it = live_.find(allocation.address);
        if (it != live_.end() && it->second.allocation.id == allocation.id &&
            it->second.allocation.bytes == allocation.bytes)
            return it;
        return live_.end();
    }

    std::optional<std::size_t> take_pages(std::size_t order) {
        std::size_t best = pages_;
        std::size_t source = order;
        for (auto i = order; i < free_.size(); ++i)
            if (!free_[i].empty() && *free_[i].begin() < best) {
                best = *free_[i].begin();
                source = i;
            }
        if (best == pages_) return std::nullopt;
        free_[source].erase(best);
        while (source > order) {
            --source;
            free_[source].insert(best + (std::size_t{1} << source));
        }
        return best;
    }

    void put_pages(std::size_t page, std::size_t order) {
        while (order + 1 < free_.size()) {
            const auto buddy = page ^ (std::size_t{1} << order);
            if (!free_[order].erase(buddy)) break;
            page = std::min(page, buddy);
            ++order;
        }
        free_[order].insert(page);
    }

    std::size_t base_, pages_, committed_ = 0;
    std::uint64_t next_id_ = 0;
    std::array<std::set<std::size_t>, std::numeric_limits<std::size_t>::digits> free_;
    std::map<std::size_t, Small> small_;
    std::map<std::size_t, Block> live_;
    std::vector<Retired> retired_;
};

}  // namespace rt::memory
