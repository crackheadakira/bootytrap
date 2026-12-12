// bootytrap, native Linux: larp-loader (runtime/host, Rust) maps and runs the title; this side drives it.
//
//   bootytrap --run <exe> [--game-dir DIR] [--cache DIR] [--execute] [--return-zero]
//   bootytrap --self-test-os
//   bootytrap --self-test-slabs
//
// Without --execute it maps the executable and the DLLs it ships, binds every import (Bootytrap's shims first, then
// larp-win32-linux, then the title's DLLs) and prints what is missing: the list the native port works through.
// --execute then runs the entry point; a call to a missing import stops the run with its name, or returns 0 with
// --return-zero. The shims join the native build as they are ported (docs/native_linux.md, step 6); the registry
// (core/shims.cpp) is asked first for every import. --self-test-os checks the native os/ backends (larp's memory
// calls, fault::guarded's recovery, the unwinder) without the game.
#include <algorithm>
#include <atomic>
#include <vector>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#include "core/shims.h"
#include "core/switches.h"
#include "d3d12/com/d3d12_com_object.h"
#include "d3d12/com/root_signature.h"
#include "d3d12/xs/d3d12_xs_rootsig.h"
#include "core/process_shim.h"
#include "core/title_device.h"
#include "core/title_hooks.h"
#include "os/process.h"
#include "os/win32_host.h"
#include "d3d12/com/d3d12_com.h"
#include "memory/xmem_gpu.h"
#include "os/native/larp.h"
#include "os/text.h"
#include "platform/file_system.h"
#include "os/file.h"
#include "os/io_ring.h"
#include "os/clock.h"
#include "os/fault.h"
#include <mimalloc.h>
#include "os/vm.h"

extern "C" {
using ShimFind = const void* (*)(const char* dll, const char* name);
void bt_host_set_shims(ShimFind find);
void bt_host_install_signals();
std::uint64_t bt_host_load(const char* exe, const char* game_dir, const char* cache_dir);
std::int64_t bt_host_bind(std::int32_t trap);
std::int64_t bt_host_run();
void* bt_host_win32(const char* dll, const char* name);  // runtime/host (also os/native/larp.h)
void bt_audio_set_win32(void* (*lookup)(const char*, const char*));  // runtime/audio
const void* bt_host_export(const char* name);
}

namespace {

// The host's callback: the registry's address for `dll!name` (`dll` comes lower-case), or null.
const void* find_shim(const char* dll, const char* name) { return rt::shims::find(dll, name); }

// A descriptor heap with only what the struct-return check below needs: GetDesc and the two handles, the D3D12
// methods the title calls with MSVC's struct-return convention (RT_STRUCT_METHOD, d3d12_com_object.h).
class TestHeap final : public ID3D12DescriptorHeap {
public:
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void** out) override { return *out = nullptr, E_NOINTERFACE; }
    ULONG STDMETHODCALLTYPE AddRef() override { return 1; }
    ULONG STDMETHODCALLTYPE Release() override { return 1; }
    HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, UINT*, void*) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, UINT, const void*) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID, const IUnknown*) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE SetName(LPCWSTR) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE GetDevice(REFIID, void**) override { return E_NOTIMPL; }
    RT_STRUCT_METHOD(D3D12_DESCRIPTOR_HEAP_DESC, GetDesc, (), ()) {
        return {D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 2048, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 1};
    }
    RT_STRUCT_METHOD(D3D12_CPU_DESCRIPTOR_HANDLE, GetCPUDescriptorHandleForHeapStart, (), ()) { return {0x1234}; }
    RT_STRUCT_METHOD(D3D12_GPU_DESCRIPTOR_HANDLE, GetGPUDescriptorHandleForHeapStart, (), ()) { return {0x5678}; }
};

int self_test_os() {
    namespace vm = rt::os::vm;
    namespace fault = rt::os::fault;
    bt_host_install_signals();
    int failed = 0;
    const auto check = [&](const char* what, bool ok) {
        std::printf("[self-test] %-60s %s\n", what, ok ? "ok" : "FAILED");
        failed += !ok;
    };
    check("page size 4 KiB, granularity 64 KiB", vm::page_size() == 4096 && vm::granularity() == 65536);
    auto* p = static_cast<volatile std::uint8_t*>(vm::allocate(nullptr, 1 << 16, vm::kReadWrite));
    check("allocate 64 KiB read-write", p != nullptr);
    if (!p) return 1;
    p[0] = 1;
    vm::Protect old;
    check("protect read-only, old protection read-write",
          vm::protect(const_cast<std::uint8_t*>(p), 4096, vm::kRead, &old) && old == vm::kReadWrite);
    const auto region = vm::query(const_cast<std::uint8_t*>(p));
    check("query: committed, read-only, its own allocation",
          region && region->state == vm::State::committed && region->protect == vm::kRead &&
              region->allocation_base == reinterpret_cast<std::uintptr_t>(p));
    check("guarded write to the read-only page returns false", !fault::guarded([&] { p[0] = 2; }));
    check("the page still holds the old byte", p[0] == 1);
    check("guarded null read returns false",
          !fault::guarded([] { (void)*static_cast<volatile int*>(nullptr); }, fault::Catch::any));
    int value = 0;
    check("guarded code without a fault returns true and runs", fault::guarded([&] { value = 7; }) && value == 7);
    check("nested guards: the inner one catches", fault::guarded([&] {
        value = fault::guarded([] { (void)*static_cast<volatile int*>(nullptr); }) ? 1 : 2;
    }) && value == 2);
    char buffer[8];
    check("fault::copy from unmapped memory returns false",
          !fault::copy(buffer, reinterpret_cast<const void*>(0x10), sizeof(buffer)));
    check("release", vm::release(const_cast<std::uint8_t*>(p)));
    check("memory status reports physical memory", vm::memory_status().total_physical > 0);
    check("placeholders available", vm::has_placeholders());
    const vm::Section section = vm::create_section(1 << 16);
    void* ph = vm::reserve_placeholder(nullptr, 2 << 16);
    check("placeholder of 128 KiB and a 64 KiB section", section && ph);
    if (section && ph) {
        check("split the placeholder", vm::split_placeholder(ph, 1 << 16));
        auto* view = static_cast<std::uint8_t*>(vm::map_into_placeholder(section, 0, ph, 1 << 16));
        check("map the section into it", view == ph);
        if (view == ph) {
            view[100] = 42;
            auto* other = static_cast<std::uint8_t*>(vm::map_view(section, 0, 0));
            check("a second view sees the same byte", other && other[100] == 42);
            if (other) vm::unmap_view(other);
            check("unmap back to a placeholder", vm::unmap_to_placeholder(ph));
        }
    }
    void* frames[8];
    check("stack capture", rt::os::unwind::capture(0, frames, 8) > 0);
    {
        // A struct-returning method called as the MSVC-compiled title calls it: through its vtable slot, `this` in
        // RCX and the return pointer in RDX (8 bytes included). Natively, by value, clang swapped the two (step6c9g2)
        TestHeap heap;
        void** const vtable = *reinterpret_cast<void***>(&heap);
        using DescFn = D3D12_DESCRIPTOR_HEAP_DESC*(__attribute__((ms_abi))*)(void*, D3D12_DESCRIPTOR_HEAP_DESC*);
        using CpuFn = D3D12_CPU_DESCRIPTOR_HANDLE*(__attribute__((ms_abi))*)(void*, D3D12_CPU_DESCRIPTOR_HANDLE*);
        D3D12_DESCRIPTOR_HEAP_DESC desc{};
        D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
        const auto* got = reinterpret_cast<DescFn>(vtable[8])(&heap, &desc);  // slot 8 GetDesc, 9 the CPU handle
        reinterpret_cast<CpuFn>(vtable[9])(&heap, &cpu);
        check("struct returns in MSVC's order: GetDesc fills the caller's buffer",
              got == &desc && desc.NumDescriptors == 2048 && *reinterpret_cast<void***>(&heap) == vtable);
        check("  an 8-byte one too (GetCPUDescriptorHandleForHeapStart)", cpu.ptr == 0x1234);
        check("  and the by-value form the runtime calls", heap.GetDesc().NumDescriptors == 2048);
    }
    {
        // The runtime's objects on mimalloc, apart from the title's XMemAlloc blocks on glibc's heap
        auto* object = new int(7);
        check("operator new is mimalloc's (core/runtime_allocator.cpp)", mi_is_in_heap_region(object));
        delete object;
    }

    // DirectStorage's reads: a Reader at offsets, io_uring, and the case lookup GAME: paths go through
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "bootytrap-self-test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir / "Data" / "Sub", ec);
    std::vector<std::uint8_t> bytes(1 << 20);
    for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = std::uint8_t(i * 7 + (i >> 9));
    check("write a 1 MiB file", rt::os::write_file_durable(dir / "Data" / "Sub" / "Archive.RPF", bytes.data(),
                                                           bytes.size()));
    rt::os::Reader reader;
    check("Reader opens it and knows its size",
          reader.open(dir / "Data" / "Sub" / "Archive.RPF", true) && reader.size() == bytes.size());
    std::vector<std::uint8_t> got(4096);
    const auto r = reader.read_at(12345, got.data(), std::uint32_t(got.size()));
    check("Reader reads at an offset",
          r.status == rt::os::Reader::Status::ok && r.bytes == got.size() &&
              std::equal(got.begin(), got.end(), bytes.begin() + 12345));
    check("Reader at the end reads nothing",
          reader.read_at(bytes.size(), got.data(), 16).status == rt::os::Reader::Status::end_of_file);
    if (rt::os::io_ring::start(64)) {
        constexpr int kReads = 200;
        std::vector<std::vector<std::uint8_t>> out(kReads, std::vector<std::uint8_t>(5000));
        std::atomic<int> left{kReads}, right{0};
        for (int i = 0; i < kReads; ++i) {
            const std::uint64_t at = std::uint64_t(i) * 5003 % (bytes.size() - 5000);
            rt::os::io_ring::read(reader, at, out[i].data(), 5000, i % 4 - 1, [&, i, at](std::int64_t n) {
                if (n == 5000 && std::equal(out[i].begin(), out[i].end(), bytes.begin() + std::ptrdiff_t(at))) ++right;
                --left;
            });
        }
        for (int spins = 0; left.load() && spins < 5000; ++spins) rt::os::sleep_ms(1);
        check("io_uring: 200 reads at once, all whole and right", right.load() == kReads);
        std::atomic<std::int64_t> fault_result{1};
        rt::os::io_ring::read(reader, 0, reinterpret_cast<void*>(0x10), 4096, 0,
                              [&](std::int64_t n) { fault_result = n; });
        for (int spins = 0; fault_result.load() == 1 && spins < 5000; ++spins) rt::os::sleep_ms(1);
        check("io_uring: a read into an unmapped page fails (EFAULT), not the process", fault_result.load() < 0);
    } else {
        std::printf("[self-test] io_uring unavailable on this kernel: skipped\n");
    }
    check("case lookup finds data/sub/archive.rpf as Data/Sub/Archive.RPF",
          rt::os::existing_case(dir, "data/sub/archive.rpf", true) == dir / "Data" / "Sub" / "Archive.RPF");
    check("case lookup keeps a missing tail as given",
          rt::os::existing_case(dir, "DATA/new/File.txt", false) == dir / "Data" / "new" / "File.txt");
    reader.close();
    std::filesystem::remove_all(dir, ec);

    // The root-signature serializer (natively the only one) against the RTS0 parser the Vulkan device reads with
    D3D12_DESCRIPTOR_RANGE1 ranges[2] = {
        {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 8, 3, 1, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC, 0},
        {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 0, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
         D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND}};
    D3D12_ROOT_PARAMETER1 params[3] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants = {2, 0, 5};
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable = {2, ranges};
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[2].Descriptor = {7, 2, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
    D3D12_STATIC_SAMPLER_DESC1 sampler{};
    sampler.Filter = D3D12_FILTER_ANISOTROPIC;
    sampler.MaxAnisotropy = 16;
    sampler.MaxLOD = 1000.0f;
    sampler.ShaderRegister = 4;
    sampler.Flags = D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES;
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc{};
    desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_2;
    desc.Desc_1_2 = {3, params, 1, &sampler, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
    std::vector<std::uint8_t> blob;
    const bool serialized = rt::d3d12_xs::serialize_root_signature(desc, blob);
    const rt::rootsig::DecodeResult parsed = rt::rootsig::parse_rts0(blob.data(), blob.size());
    const auto& sig = parsed.sig;
    check("root signature 1.2: serialized and parsed back", serialized && parsed.ok);
    check("  parameters, ranges and the sampler come back as written",
          parsed.ok && sig.params.size() == 3 && sig.params[0].num_values == 5 && sig.params[1].ranges.size() == 2 &&
              sig.params[1].ranges[0].num_descriptors == 8 && sig.params[1].ranges[0].register_space == 1 &&
              sig.params[1].ranges[1].offset_in_table == D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND &&
              sig.params[2].descriptor_register == 7 && sig.params[2].descriptor_space == 2 &&
              sig.static_samplers.size() == 1 && sig.static_samplers[0].max_anisotropy == 16 &&
              sig.static_samplers[0].flags == D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES &&
              sig.flags == D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT);
    std::uint32_t hash[4];
    rt::d3d12_xs::dxbc_checksum(blob.data(), blob.size(), hash);
    check("  the container's checksum is its contents'",
          blob.size() > 20 && std::memcmp(blob.data() + 4, hash, 16) == 0);
    {
        // Patching code outside larp's region table (the title's images): the page keeps its execute right
        void* const page = ::mmap(nullptr, 4096, PROT_READ | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        const std::uint8_t ret = 0xc3;
        vm::Protect old;
        check("a foreign read-execute page reports read-execute as its old protection",
              page != MAP_FAILED && vm::protect(page, 4096, vm::kReadWrite, &old) && old == vm::kReadExecute &&
                  vm::protect(page, 4096, old));
        bool executable = false;
        if (page != MAP_FAILED && vm::patch_code(page, &ret, 1))
            if (std::FILE* f = std::fopen("/proc/self/maps", "r")) {
                char line[512];
                const auto at = reinterpret_cast<unsigned long long>(page);
                while (std::fgets(line, sizeof line, f)) {
                    unsigned long long b = 0, e = 0;
                    char perms[5] = {};
                    if (std::sscanf(line, "%llx-%llx %4s", &b, &e, perms) == 3 && at >= b && at < e)
                        executable = perms[2] == 'x';
                }
                std::fclose(f);
            }
        check("  patch_code leaves it executable", executable);
        if (page != MAP_FAILED) ::munmap(page, 4096);
    }
    {
        // What diag/wait_census.cpp's shims of the title's sync imports pass the calls on to: larp's own, every run
        bool all = true;
        for (const char* name : {"WaitForSingleObject", "WaitForSingleObjectEx", "WaitForMultipleObjects", "Sleep",
                                 "SetEvent", "ReleaseSemaphore", "EnterCriticalSection", "TryEnterCriticalSection",
                                 "AcquireSRWLockExclusive", "TryAcquireSRWLockExclusive"})
            all &= rt::os::host::proc("kernel32.dll", name) != nullptr;
        check("the title's sync imports resolve for the census shims", all);
        check("  msvcp140's _Mtx_lock and _Mtx_trylock", rt::os::host::proc("msvcp140.dll", "_Mtx_lock") &&
                                                         rt::os::host::proc("msvcp140.dll", "_Mtx_trylock"));
    }
    {
        // Address-less reservations lowest first, as Wine places them (os/native/vm_low.cpp): title memory must land in
        // the GPU window (console VA 0 to 76 GiB); top-down ones stay where Linux puts them
        void* const low = vm::reserve(nullptr, 1 << 20);
        void* const high = vm::reserve(nullptr, 1 << 20, {.top_down = true});
        check("address-less reservations lowest first (in the GPU window)",
              low && reinterpret_cast<std::uintptr_t>(low) < (std::uintptr_t(76) << 30));
        check("  top-down ones high", high && reinterpret_cast<std::uintptr_t>(high) > (std::uintptr_t(1) << 40));
        if (low) vm::release(low);
        if (high) vm::release(high);
    }
    std::printf("[self-test] %s\n", failed ? "FAILED" : "all ok");
    return failed ? 1 : 0;
}

// --self-test-slabs: the title memory slabs natively, on the GPU device but without submitting work. One run of slab
// pages mapped at two reserved addresses (the title's CPU aliases of one physical page), written through one and read
// through the other; larp's VirtualQuery sees each alias committed, and reserved again after its unmap.
int self_test_slabs() {
    namespace vm = rt::os::vm;
    int failed = 0;
    const auto check = [&](const char* what, bool ok) {
        std::printf("[self-test] %-60s %s\n", what, ok ? "ok" : "FAILED");
        failed += !ok;
    };
    rt::title_device::make_before_entry();
    const rt::xmem::TitleSlabs slabs = rt::d3d12::title_slab_api();
    check("slabs ready on the device (dma-buf export)", slabs.allocate != nullptr);
    const auto layer = vm::query(reinterpret_cast<void*>(0xdfc00000));
    check("the arena's layer range held before the title runs",
          layer && layer->state == vm::State::reserved && layer->allocation_base == 0xdfc00000);
    if (!slabs.allocate) return 1;
    for (const auto placement : {rt::xmem::SlabPlacement::gtt, rt::xmem::SlabPlacement::vram}) {
        const bool gtt = placement == rt::xmem::SlabPlacement::gtt;
        constexpr std::size_t kBytes = 4 << 20;
        rt::xmem::SlabRun run;
        const bool got = slabs.allocate(placement, kBytes, run);
        check(gtt ? "GTT: a run of 4 MiB" : "VRAM: a run of 4 MiB", got);
        if (!got) continue;
        auto* a = static_cast<std::uint8_t*>(vm::reserve(nullptr, kBytes));
        auto* b = static_cast<std::uint8_t*>(vm::reserve(nullptr, kBytes));
        const bool mapped = a && b && slabs.map(run, a) && slabs.map(run, b);
        check("  mapped at two reserved addresses", mapped);
        if (mapped) {
            const auto committed = [](void* at) {
                const auto r = vm::query(at);
                return r && r->state == vm::State::committed;
            };
            check("  both committed for larp's VirtualQuery", committed(a) && committed(b + kBytes - 1));
            for (std::size_t i = 0; i < kBytes; i += 4096) a[i] = std::uint8_t(i >> 12);
            bool same = true;
            for (std::size_t i = 0; i < kBytes; i += 4096) same &= b[i] == std::uint8_t(i >> 12);
            b[kBytes - 1] = 0x5a;
            check("  written through one, read through the other", same && a[kBytes - 1] == 0x5a);
            const bool unmapped = slabs.unmap(run.memory, a, kBytes) && slabs.unmap(run.memory, b, kBytes);
            const auto r = vm::query(a);
            check("  unmapped: reserved again", unmapped && r && r->state == vm::State::reserved);
        }
        if (a) vm::release(a);
        if (b) vm::release(b);
        slabs.free(run);
    }
    std::printf("[self-test] %s\n", failed ? "FAILED" : "all ok");
    return failed ? 1 : 0;
}

int usage() {
    std::fprintf(stderr, "usage: bootytrap --run <exe> [--game-dir DIR] [--overlay DIR] [--cache DIR] [--execute] "
                         "[--return-zero]\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path exe, game_dir, overlay_dir, cache_dir;
    bool execute = false, trap = true;
    if (argc == 2 && std::string(argv[1]) == "--self-test-os") return self_test_os();
    if (argc == 2 && std::string(argv[1]) == "--self-test-slabs") return self_test_slabs();
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--run" && i + 1 < argc) exe = argv[++i];
        else if (a == "--game-dir" && i + 1 < argc) game_dir = argv[++i];
        else if (a == "--overlay" && i + 1 < argc) overlay_dir = argv[++i];
        else if (a == "--cache" && i + 1 < argc) cache_dir = argv[++i];
        else if (a == "--execute") execute = true;
        else if (a == "--return-zero") trap = false;
        else return usage();
    }
    if (exe.empty()) return usage();
    if (game_dir.empty()) game_dir = exe.parent_path();
    game_dir = std::filesystem::absolute(game_dir);
    // GAME: reads come from the game folder, writes go to the overlay (platform/file_system.h), as under Wine
    overlay_dir = overlay_dir.empty() ? game_dir / "overlay" : std::filesystem::absolute(overlay_dir);
    rt::fs::configure(game_dir, overlay_dir);
    // The title's argv and GetCommandLine (core/process.cpp): its own name, then BOOTYTRAP_GAME_ARGS
    std::vector<rt::os::wstring> title_args;
    {
        const std::string args = bootytrap::sw::get(bootytrap::sw::GAME_ARGS);
        std::size_t at = 0;
        while (at < args.size()) {
            const std::size_t end = std::min(args.find(' ', at), args.size());
            if (end > at) {
                title_args.push_back(rt::os::wide(args.substr(at, end - at)));
                BT_INFO("process", "title argument: %s\n", args.substr(at, end - at).c_str());
            }
            at = end + 1;
        }
    }
    rt::process::set_command_line(rt::os::wide(exe.filename().string()), title_args);
    if (cache_dir.empty()) cache_dir = std::filesystem::temp_directory_path() / "bootytrap-native";

    rt::title_device::connect_title_memory();
    bt_host_set_shims(&find_shim);
    bt_audio_set_win32(&bt_host_win32);  // XApu's result events are larp's, which the title waits on
    const std::uint64_t image_base = bt_host_load(exe.c_str(), game_dir.c_str(), cache_dir.c_str());
    if (!image_base) return 1;
    rt::os::larp::note_images_mapped();
    rt::os::larp::note_images_mapped();
    const std::int64_t missing = bt_host_bind(trap ? 1 : 0);
    if (missing < 0) return 1;
    std::printf("[native] %lld imports served by nobody\n", static_cast<long long>(missing));
    if (!execute) {
        std::printf("[native] not executing (pass --execute to start the title)\n");
        return 0;
    }
    // Natively the Vulkan-backed device is the only D3D12 there is: made before the entry point, as under Wine with
    // BOOTYTRAP_D3D12=vulkan, and the title's descriptor heaps placed through its XMemAlloc hook.
    // The runtime's hooks in the title's code, before any of it runs (core/title_hooks.h), as main.cpp installs them
    {
        auto* const base = reinterpret_cast<std::uint8_t*>(image_base);
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
        if (!rt::title_hooks::install(base, nt->OptionalHeader.SizeOfImage)) return 1;
    }
    rt::title_device::place_heaps_through(static_cast<void* const*>(bt_host_export("__XMemAllocationHooks__")),
                                          exe.filename().c_str());
    rt::title_device::make_before_entry();
    std::fflush(stdout);
    const std::int64_t code = bt_host_run();
    std::printf("[native] the title returned %lld\n", static_cast<long long>(code));
    rt::title_hooks::report();
    // Not `return`: static destructors would run while title and runtime threads still use those objects
    rt::os::exit_process(code < 0 ? 1u : static_cast<unsigned>(code));
}
