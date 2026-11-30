#pragma once

// One owner for "what is at this console VA" and "read it": the CPU side (title memory, placed descriptor heaps)
// and the GPU side (window binds, the arena). Every answer names the Source it read. memory/ stays Vulkan-free: the
// D3D12 layer registers a VaResolver when its device has an arena (set_va_resolver); without one every answer is
// Source::none.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace rt::memory {

enum class Source : std::uint8_t {
    none,
    title_cpu,           // the title's process memory at the VA
    title_slab,          // title memory in a GPU memory slab, bound at its own VA
    placed_heap_title,   // a placed descriptor heap's title bytes (PlacedHeap::cpu)
    placed_heap_shadow,  // a placed descriptor heap's shadow: the layer's writes only
    window_slot,         // a window slot holding a copy of a title page
    section_view,        // a physical-page section's view
    arena,               // the arena's mapped bytes at the VA
    layer_resource,      // a layer resource's own memory
    gpu_snapshot,        // a GPU copy taken at submit
    zeros,               // nothing there: the GPU reads 0
};

inline const char* source_name(Source source) {
    switch (source) {
    case Source::none: return "none";
    case Source::title_cpu: return "title_cpu";
    case Source::title_slab: return "title_slab";
    case Source::placed_heap_title: return "placed_heap_title";
    case Source::placed_heap_shadow: return "placed_heap_shadow";
    case Source::window_slot: return "window_slot";
    case Source::section_view: return "section_view";
    case Source::arena: return "arena";
    case Source::layer_resource: return "layer_resource";
    case Source::gpu_snapshot: return "gpu_snapshot";
    case Source::zeros: return "zeros";
    }
    return "?";
}

// `bytes` read into the caller's buffer from its start; `complete`: all it asked for
struct ReadResult {
    Source source = Source::none;
    std::size_t bytes = 0;
    bool complete = false;
};

// In the order classify asks: the first that holds answers
enum class VaKind : std::uint8_t {
    mirror,               // a title mirror's range (base, size)
    title_arena_page,     // a title page copied into the arena
    title_arena_refused,  // a title page the arena could not take
    layer_buffer,         // a layer buffer (resource, base, size)
    window_slab,
    window_bound,         // a copied window slot
    window_cpu_page,      // a title CPU page bound
    window_mapped,        // mapped, not bound yet
    window_unbound,
    unbacked_title,       // committed title memory past the window
    unbacked,
};

struct VaInfo {
    std::uint64_t va = 0;
    VaKind kind = VaKind::unbacked;
    Source gpu = Source::none;  // what the GPU reads there
    std::uint64_t base = 0, size = 0;
    std::uint64_t resource = 0;

    std::string describe() const {
        char text[192];
        const char* fixed = nullptr;
        switch (kind) {
        case VaKind::mirror:
            std::snprintf(text, sizeof(text), "mirror 0x%llx+0x%llx", (unsigned long long)base,
                          (unsigned long long)(va - base));
            break;
        case VaKind::layer_buffer:
            std::snprintf(text, sizeof(text), "layer buffer %p +0x%llx of 0x%llx", reinterpret_cast<void*>(resource),
                          (unsigned long long)(va - base), (unsigned long long)size);
            break;
        case VaKind::title_arena_page: fixed = "title page copied into the arena"; break;
        case VaKind::title_arena_refused: fixed = "title page the arena could not take"; break;
        case VaKind::window_slab: fixed = "GPU window: title slab page"; break;
        case VaKind::window_bound: fixed = "GPU window: title page bound (copied slot)"; break;
        case VaKind::window_cpu_page: fixed = "GPU window: title CPU page bound"; break;
        case VaKind::window_mapped: fixed = "GPU window: title page mapped, not bound yet"; break;
        case VaKind::window_unbound: fixed = "GPU window: nothing bound"; break;
        case VaKind::unbacked_title: fixed = "UNBACKED (title memory the GPU never sees)"; break;
        case VaKind::unbacked: fixed = "UNBACKED (not even title memory)"; break;
        }
        return std::string(fixed ? fixed : text) + " [gpu: " + source_name(gpu) + "]";
    }
};

enum class TableSide : std::uint8_t;
struct PlacedHeapRange;

// The D3D12 layer's answers (d3d12/vk/diag.cpp, descriptors.cpp)
struct VaResolver {
    VaInfo (*classify)(std::uint64_t va, std::uint64_t size);
    ReadResult (*read_title)(std::uint64_t va, void* out, std::size_t n);
    ReadResult (*read_gpu)(std::uint64_t va, void* out, std::size_t n);
    bool (*title_readable)(std::uint64_t va, std::uint64_t n);
    ReadResult (*read_table)(std::uint64_t table_va, void* out, std::size_t n, TableSide side, PlacedHeapRange* heap);
};

inline std::atomic<const VaResolver*> g_va_resolver{nullptr};
inline void set_va_resolver(const VaResolver* resolver) { g_va_resolver.store(resolver, std::memory_order_release); }
inline const VaResolver* va_resolver() { return g_va_resolver.load(std::memory_order_acquire); }

inline VaInfo classify(std::uint64_t va, std::uint64_t size) {
    if (const VaResolver* r = va_resolver()) return r->classify(va, size);
    VaInfo info;
    info.va = va;
    return info;
}
// The title's bytes: a placed descriptor heap's title memory where one covers the range, else the process memory,
// all of it or nothing
inline ReadResult read_title(std::uint64_t va, void* out, std::size_t n) {
    const VaResolver* r = va_resolver();
    return r ? r->read_title(va, out, n) : ReadResult{};
}
// The arena's bytes at the VA, window binds ignored; nothing where the arena is not backed
inline ReadResult read_gpu(std::uint64_t va, void* out, std::size_t n) {
    const VaResolver* r = va_resolver();
    return r ? r->read_gpu(va, out, n) : ReadResult{};
}
// Every byte of [va, va + n) committed and readable, as copy_readable decides it
inline bool title_readable(std::uint64_t va, std::uint64_t n) {
    const VaResolver* r = va_resolver();
    return r && r->title_readable(va, n);
}

}  // namespace rt::memory
