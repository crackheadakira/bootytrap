// The diagnostic run's game-flow probes (diag/diag_log.h): every call the title makes into Bink2Scarlett.dll, every
// method it calls on an object xgameruntime's QueryApiImpl hands out, and the files it opens. All of it is off unless
// BOOTYTRAP_DIAG_DIR is set.
//
// The Bink probe forwards six integer arguments, the runtime proxy eight, and log after the call returns, so nothing between the caller and
// the callee touches the floating-point argument registers. A callee that takes more than six arguments still reads
// its seventh and later ones from the caller's stack, which the thunk's frame hides: none of the imported Bink
// functions or the runtime methods seen so far takes that many.

#include "os/vm.h"
#include "diag/diag_log.h"
#include "core/switches.h"

#include "os/win32_types.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdarg>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include "os/clock.h"
#include "os/text.h"
#include "os/process.h"

namespace bootytrap::diag {
namespace {

// The title's functions and these wrappers in their place: the Win64 convention (RT_CALLBACK; natively ms_abi)
using Fn6 = std::uint64_t(RT_CALLBACK*)(std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                       std::uint64_t);

// The rate limit: the first 24 calls of a function, then every 1000th.
bool worth_logging(std::atomic<std::uint64_t>& count) {
    const std::uint64_t n = count.fetch_add(1, std::memory_order_relaxed) + 1;
    return n <= 24 || n % 1000 == 0;
}

// ---- Bink ----

constexpr int kBinkMax = 96;
struct BinkImport {
    const char* name = nullptr;
    Fn6 real = nullptr;
    std::atomic<std::uint64_t> calls{0};
};
BinkImport g_bink[kBinkMax];

template <int I>
std::uint64_t RT_CALLBACK bink_thunk(std::uint64_t a1, std::uint64_t a2, std::uint64_t a3, std::uint64_t a4,
                                     std::uint64_t a5, std::uint64_t a6) {
    BinkImport& b = g_bink[I];
    const std::uint64_t r = b.real(a1, a2, a3, a4, a5, a6);
    if (worth_logging(b.calls)) {
        std::string extra;
        // BinkOpenWithOptions(name, options, flags): the movie's name.
        if (std::strcmp(b.name, "BinkOpenWithOptions") == 0 && a1) extra = std::string(" name=\"") +
                                                                             reinterpret_cast<const char*>(a1) + "\"";
        log("BINK %s(0x%llx, 0x%llx, 0x%llx, 0x%llx) -> 0x%llx [call %llu, thread %lu]%s", b.name, a1, a2, a3, a4, r,
            static_cast<unsigned long long>(b.calls.load()), static_cast<unsigned long>(rt::os::thread_id()),
            extra.c_str());
    }
    return r;
}

template <int... I>
constexpr std::array<Fn6, sizeof...(I)> bink_thunks(std::integer_sequence<int, I...>) {
    return {&bink_thunk<I>...};
}
constexpr auto kBinkThunks = bink_thunks(std::make_integer_sequence<int, kBinkMax>{});

// ---- xgameruntime ----

constexpr int kApiSlots = 128;
struct ApiProxy {
    const void* const* vtable;
    void* inner;
    std::string name;
    std::atomic<std::uint64_t> calls[kApiSlots]{};
};

template <int S>
std::uint64_t RT_CALLBACK api_thunk(ApiProxy* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                                    std::uint64_t a4,
                                    std::uint64_t a5, std::uint64_t a6, std::uint64_t a7, std::uint64_t a8) {
    using Fn = std::uint64_t(RT_CALLBACK*)(void*, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                           std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t);
    const auto real = reinterpret_cast<Fn>((*static_cast<void* const* const*>(self->inner))[S]);
    const std::uint64_t r = real(self->inner, a1, a2, a3, a4, a5, a6, a7, a8);
    if (S > 2 && worth_logging(self->calls[S]))
        log("API %s slot %d(0x%llx, 0x%llx, 0x%llx, 0x%llx) -> 0x%llx", self->name.c_str(), S, a1, a2, a3, a4,
            r & 0xffffffffull);
    return r;
}

template <int... S>
constexpr std::array<const void*, sizeof...(S)> api_thunks(std::integer_sequence<int, S...>) {
    return {reinterpret_cast<const void*>(&api_thunk<S>)...};
}
const auto kApiThunks = api_thunks(std::make_integer_sequence<int, kApiSlots>{});

std::mutex g_proxies_mutex;
std::unordered_map<void*, ApiProxy*> g_proxies;

}  // namespace

void install_bink_hooks(std::uint8_t* base) {
    if (!on() || !base) return;
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress) return;
    int hooked = 0;
    for (auto* d = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(base + dir.VirtualAddress); d->Name; ++d) {
        if (!rt::os::iequals(reinterpret_cast<const char*>(base + d->Name), "Bink2Scarlett.dll")) continue;
        const auto* names = reinterpret_cast<const IMAGE_THUNK_DATA64*>(base + (d->OriginalFirstThunk ? d->OriginalFirstThunk
                                                                                                       : d->FirstThunk));
        auto* iat = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + d->FirstThunk);
        for (; names->u1.AddressOfData && hooked < kBinkMax; ++names, ++iat) {
            if (IMAGE_SNAP_BY_ORDINAL64(names->u1.Ordinal)) continue;
            const auto* by_name = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData);
            g_bink[hooked].name = reinterpret_cast<const char*>(by_name->Name);
            g_bink[hooked].real = reinterpret_cast<Fn6>(iat->u1.Function);
            const auto thunk = reinterpret_cast<ULONGLONG>(kBinkThunks[hooked]);
            rt::os::vm::patch_code(&iat->u1.Function, &thunk, sizeof(thunk));
            ++hooked;
        }
    }
    log("BINK %d imports hooked", hooked);
}


namespace {
// The D3D12 inputs as the builder reads them (D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS)
struct BvhInputs {
    std::uint32_t type, flags, num_descs, layout;
    std::uint64_t descs;
};
struct BvhPrebuild {
    std::uint64_t result, scratch, update;
};
// D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC (0x30); the batched DESC2 starts the same and is 0x50
struct BvhBuildDesc {
    std::uint64_t dest;
    BvhInputs inputs;
    std::uint64_t source, scratch;
};
using PrebuildFn = void(RT_CALLBACK*)(void* self, const BvhInputs*, const void* stream, BvhPrebuild* out);
using BuildFn = void(RT_CALLBACK*)(void* self, void* list, std::uint32_t n, const std::uint8_t* descs);
using RehydrateFn = long(RT_CALLBACK*)(void* self, void* list, std::uint32_t n, const BvhBuildDesc* descs,
                             const std::uint64_t* headers);
PrebuildFn g_real_prebuild = nullptr;
BuildFn g_real_build = nullptr;
RehydrateFn g_real_rehydrate = nullptr;

struct BvhWrite {
    void* list;
    std::uint64_t lo, hi;
    const char* what;  // "build dest", "build scratch"
    std::uint64_t when_ms;
    std::uint32_t entry;
};
std::mutex g_bvh_mutex;
std::unordered_map<std::uint64_t, BvhPrebuild> g_prebuild_by_descs;  // keyed by the inputs' pGeometryDescs
std::deque<BvhWrite> g_bvh_writes;
std::uint64_t g_bvh_rehydrates = 0, g_bvh_overlaps = 0, g_bvh_unsized = 0;

std::uint64_t now_ms() { return rt::os::tick_ms(); }

void bvh_log(const char* format, ...) {
    char text[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(text, sizeof(text), format, args);
    va_end(args);
    std::fprintf(stderr, "[rt] bvh overlap: %s\n", text);
}

void RT_CALLBACK bvh_prebuild(void* self, const BvhInputs* in, const void* stream, BvhPrebuild* out) {
    g_real_prebuild(self, in, stream, out);
    if (!in || !out) return;
    std::lock_guard lock(g_bvh_mutex);
    if (g_prebuild_by_descs.size() > 200000) g_prebuild_by_descs.clear();
    g_prebuild_by_descs[in->descs] = *out;
}

void RT_CALLBACK bvh_build(void* self, void* list, std::uint32_t n, const std::uint8_t* descs) {
    {
        std::lock_guard lock(g_bvh_mutex);
        const std::uint64_t t = now_ms();
        for (std::uint32_t i = 0; i < n; ++i) {
            const auto* d = reinterpret_cast<const BvhBuildDesc*>(descs + std::size_t(i) * 0x50);
            const auto it = g_prebuild_by_descs.find(d->inputs.descs);
            const std::uint64_t result = it != g_prebuild_by_descs.end() ? it->second.result : 0;
            const std::uint64_t scratch = it != g_prebuild_by_descs.end()
                                              ? ((d->inputs.flags & 0x20) ? it->second.update : it->second.scratch)
                                              : 0;
            if (!result) ++g_bvh_unsized;
            g_bvh_writes.push_back({list, d->dest, d->dest + (result ? result : 0x10000), "build dest", t, i});
            if (d->scratch)
                g_bvh_writes.push_back({list, d->scratch, d->scratch + (scratch ? scratch : 0x10000), "build scratch", t, i});
        }
        while (g_bvh_writes.size() > 65536) g_bvh_writes.pop_front();
    }
    g_real_build(self, list, n, descs);
}

long RT_CALLBACK bvh_rehydrate(void* self, void* list, std::uint32_t n, const BvhBuildDesc* descs,
                               const std::uint64_t* headers) {
    {
        std::lock_guard lock(g_bvh_mutex);
        const std::uint64_t t = now_ms();
        for (std::uint32_t i = 0; i < n; ++i) {
            const BvhBuildDesc& d = descs[i];
            ++g_bvh_rehydrates;
            const auto it = g_prebuild_by_descs.find(d.inputs.descs);
            const std::uint64_t size = it != g_prebuild_by_descs.end() && it->second.result ? it->second.result : 0x10000;
            const std::uint64_t lo = d.source, hi = d.source + size;
            if (g_bvh_rehydrates <= 16)
                bvh_log("BVH rehydrate entry %u: source 0x%llx dest 0x%llx (%s) size 0x%llx%s, %u geometries, flags 0x%x",
                    i, (unsigned long long)d.source, (unsigned long long)d.dest,
                    d.source == d.dest ? "in place" : "separate", (unsigned long long)size,
                    it != g_prebuild_by_descs.end() ? "" : " (no prebuild seen: 64 KiB assumed)", d.inputs.num_descs,
                    d.inputs.flags);
            for (const BvhWrite& w : g_bvh_writes) {
                if (w.list != list || t - w.when_ms > 1000 || w.hi <= lo || hi <= w.lo) continue;
                if (++g_bvh_overlaps <= 64)
                    bvh_log("BVH OVERLAP: rehydrate entry %u source [0x%llx, 0x%llx) overlaps %s of build entry %u "
                        "[0x%llx, 0x%llx), recorded on the same list %llu ms earlier",
                        i, (unsigned long long)lo, (unsigned long long)hi, w.what, w.entry, (unsigned long long)w.lo,
                        (unsigned long long)w.hi, (unsigned long long)(t - w.when_ms));
            }
            for (std::uint32_t j = 0; j < n; ++j) {
                if (j == i || descs[j].dest == d.source) continue;
                const std::uint64_t dlo = descs[j].dest, dhi = descs[j].dest + size;
                if (dlo < hi && lo < dhi && ++g_bvh_overlaps <= 64)
                    bvh_log("BVH OVERLAP: rehydrate entry %u source 0x%llx within entry %u's dest 0x%llx (same batch)", i,
                        (unsigned long long)d.source, j, (unsigned long long)descs[j].dest);
            }
        }
        if ((g_bvh_rehydrates & (g_bvh_rehydrates - 1)) == 0)
            bvh_log("BVH rehydrates so far %llu, overlaps %llu, build entries without a prebuild size %llu",
                (unsigned long long)g_bvh_rehydrates, (unsigned long long)g_bvh_overlaps,
                (unsigned long long)g_bvh_unsized);
    }
    return g_real_rehydrate(self, list, n, descs, headers);
}
}  // namespace

void install_bvh_overlap_hooks(std::uint8_t* base) {
    if (!sw::get(sw::BVH_OVERLAP) || !base) return;
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress) return;
    int hooked = 0;
    for (auto* d = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(base + dir.VirtualAddress); d->Name; ++d) {
        if (!rt::os::iequals(reinterpret_cast<const char*>(base + d->Name), "XboxBvhBuilder.dll")) continue;
        const auto* names = reinterpret_cast<const IMAGE_THUNK_DATA64*>(base + (d->OriginalFirstThunk ? d->OriginalFirstThunk
                                                                                                       : d->FirstThunk));
        auto* iat = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + d->FirstThunk);
        for (; names->u1.AddressOfData; ++names, ++iat) {
            if (IMAGE_SNAP_BY_ORDINAL64(names->u1.Ordinal)) continue;
            const char* name =
                reinterpret_cast<const char*>(reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData)->Name);
            void* wrapper = nullptr;
            if (std::strncmp(name, "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder", 62) == 0) {
                g_real_prebuild = reinterpret_cast<PrebuildFn>(iat->u1.Function);
                wrapper = reinterpret_cast<void*>(&bvh_prebuild);
            } else if (std::strncmp(name, "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder", 60) == 0) {
                g_real_build = reinterpret_cast<BuildFn>(iat->u1.Function);
                wrapper = reinterpret_cast<void*>(&bvh_build);
            } else if (std::strncmp(name, "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder", 64) == 0) {
                g_real_rehydrate = reinterpret_cast<RehydrateFn>(iat->u1.Function);
                wrapper = reinterpret_cast<void*>(&bvh_rehydrate);
            }
            if (!wrapper) continue;
            const auto to = reinterpret_cast<ULONGLONG>(wrapper);
            rt::os::vm::patch_code(&iat->u1.Function, &to, sizeof(to));
            ++hooked;
        }
    }
    std::fprintf(stderr, "[rt] bvh overlap: %d XboxBvhBuilder imports wrapped\n", hooked);
}

void* wrap_api(const GUID& class_id, void* inner) {
    if (!on() || !inner) return inner;
    std::lock_guard lock(g_proxies_mutex);
    if (const auto it = g_proxies.find(inner); it != g_proxies.end()) return it->second;
    auto* p = new ApiProxy{kApiThunks.data(), inner, {}};
    char name[48];
    std::snprintf(name, sizeof(name), "{%08lx-%04x-%04x}", static_cast<unsigned long>(class_id.Data1),
                  class_id.Data2, class_id.Data3);
    p->name = name;
    g_proxies.emplace(inner, p);
    log("API object %s at %p", name, inner);
    return p;
}

void note_file(const char* api, const rt::os::wchar* path, unsigned long error, const void* caller) {
    if (!on() || !path) return;
    static std::atomic<int> left{6000};
    if (left.fetch_sub(1, std::memory_order_relaxed) <= 0) return;
    char utf8[512];
    rt::os::utf8_into(path, utf8, sizeof(utf8));
    if (error) log("FILE %s %s -> error %lu (caller %p)", api, utf8, error, caller);
    else log("FILE %s %s (caller %p)", api, utf8, caller);
}

void note_open(const rt::os::wchar* path, const void* caller) {
    if (!on() || !path) return;
    static std::atomic<int> left{4000};
    if (left.fetch_sub(1, std::memory_order_relaxed) <= 0) return;
    char utf8[512];
    rt::os::utf8_into(path, utf8, sizeof(utf8));
    log("OPEN %s (caller %p)", utf8, caller);
}

}  // namespace bootytrap::diag
