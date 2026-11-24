// The diagnostic run's game-flow probes (src/diag_log.h): every call the title makes into Bink2Scarlett.dll, every
// method it calls on an object xgameruntime's QueryApiImpl hands out, and the files it opens. All of it is off unless
// BOOTYTRAP_DIAG_DIR is set.
//
// The Bink probe forwards six integer arguments, the runtime proxy eight, and log after the call returns, so nothing between the caller and
// the callee touches the floating-point argument registers. A callee that takes more than six arguments still reads
// its seventh and later ones from the caller's stack, which the thunk's frame hides: none of the imported Bink
// functions or the runtime methods seen so far takes that many.

#include "diag_log.h"

#include <windows.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace bootytrap::diag {
namespace {

using Fn6 = std::uint64_t (*)(std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t);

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
std::uint64_t bink_thunk(std::uint64_t a1, std::uint64_t a2, std::uint64_t a3, std::uint64_t a4, std::uint64_t a5,
                         std::uint64_t a6) {
    BinkImport& b = g_bink[I];
    const std::uint64_t r = b.real(a1, a2, a3, a4, a5, a6);
    if (worth_logging(b.calls)) {
        std::string extra;
        // BinkOpenWithOptions(name, options, flags): the movie's name.
        if (std::strcmp(b.name, "BinkOpenWithOptions") == 0 && a1) extra = std::string(" name=\"") +
                                                                             reinterpret_cast<const char*>(a1) + "\"";
        log("BINK %s(0x%llx, 0x%llx, 0x%llx, 0x%llx) -> 0x%llx [call %llu, thread %lu]%s", b.name, a1, a2, a3, a4, r,
            static_cast<unsigned long long>(b.calls.load()), GetCurrentThreadId(), extra.c_str());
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
std::uint64_t api_thunk(ApiProxy* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3, std::uint64_t a4,
                        std::uint64_t a5, std::uint64_t a6, std::uint64_t a7, std::uint64_t a8) {
    using Fn = std::uint64_t (*)(void*, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                 std::uint64_t, std::uint64_t, std::uint64_t);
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
        if (_stricmp(reinterpret_cast<const char*>(base + d->Name), "Bink2Scarlett.dll") != 0) continue;
        const auto* names = reinterpret_cast<const IMAGE_THUNK_DATA64*>(base + (d->OriginalFirstThunk ? d->OriginalFirstThunk
                                                                                                       : d->FirstThunk));
        auto* iat = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + d->FirstThunk);
        for (; names->u1.AddressOfData && hooked < kBinkMax; ++names, ++iat) {
            if (IMAGE_SNAP_BY_ORDINAL64(names->u1.Ordinal)) continue;
            const auto* by_name = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData);
            g_bink[hooked].name = reinterpret_cast<const char*>(by_name->Name);
            g_bink[hooked].real = reinterpret_cast<Fn6>(iat->u1.Function);
            DWORD old = 0;
            VirtualProtect(&iat->u1.Function, 8, PAGE_READWRITE, &old);
            iat->u1.Function = reinterpret_cast<ULONGLONG>(kBinkThunks[hooked]);
            VirtualProtect(&iat->u1.Function, 8, old, &old);
            ++hooked;
        }
    }
    log("BINK %d imports hooked", hooked);
}

void* wrap_api(const GUID& class_id, void* inner) {
    if (!on() || !inner) return inner;
    std::lock_guard lock(g_proxies_mutex);
    if (const auto it = g_proxies.find(inner); it != g_proxies.end()) return it->second;
    auto* p = new ApiProxy{kApiThunks.data(), inner, {}};
    char name[48];
    std::snprintf(name, sizeof(name), "{%08lx-%04x-%04x}", class_id.Data1, class_id.Data2, class_id.Data3);
    p->name = name;
    g_proxies.emplace(inner, p);
    log("API object %s at %p", name, inner);
    return p;
}

void note_file(const char* api, const wchar_t* path, unsigned long error, const void* caller) {
    if (!on() || !path) return;
    static std::atomic<int> left{6000};
    if (left.fetch_sub(1, std::memory_order_relaxed) <= 0) return;
    char utf8[512];
    WideCharToMultiByte(CP_UTF8, 0, path, -1, utf8, sizeof(utf8), nullptr, nullptr);
    utf8[sizeof(utf8) - 1] = 0;
    if (error) log("FILE %s %s -> error %lu (caller %p)", api, utf8, error, caller);
    else log("FILE %s %s (caller %p)", api, utf8, caller);
}

void note_open(const wchar_t* path, const void* caller) {
    if (!on() || !path) return;
    static std::atomic<int> left{4000};
    if (left.fetch_sub(1, std::memory_order_relaxed) <= 0) return;
    char utf8[512];
    WideCharToMultiByte(CP_UTF8, 0, path, -1, utf8, sizeof(utf8), nullptr, nullptr);
    utf8[sizeof(utf8) - 1] = 0;
    log("OPEN %s (caller %p)", utf8, caller);
}

}  // namespace bootytrap::diag
