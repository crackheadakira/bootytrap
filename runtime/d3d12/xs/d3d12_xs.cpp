// Xbox Series D3D12 imports forwarded to the Windows D3D12 exports.
// The SDK types describe the Windows side. The measured guest ABI differs in the root-signature flag word: Xbox
// sets bits in the high byte (observed 0x03000000) and the PC serializer rejects them, so descriptors are copied
// with that byte cleared before forwarding. On a host that serializes only up to 1.1 (Windows 10's built-in
// d3d12.dll), version 1.2 descriptions are rewritten as 1.1 when no static sampler uses 1.2's flags.
// D3D12XboxCreateDevice returns an Xbox-ABI proxy (d3d12_xs_device.h) over the PC device; only the measured slots
// are overridden, the rest follow the PC vtable.
#include "os/win32_types.h"
#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <new>
#include <vector>

#ifdef BOOTYTRAP_VULKAN_DEVICE
#include "d3d12/com/d3d12_com.h"
#endif
#include "d3d12/com/d3d12_trace.h"
#include "d3d12/xs/d3d12_xs_device.h"
#include "d3d12/xs/d3d12_xs_rootsig.h"
#include "core/shims.h"
#include "core/log.h"
#include "core/switches.h"
#include "d3d12/com/blob.h"

namespace {

// The host's own d3d12.dll (BOOTYTRAP_D3D12=host, under Wine). Natively there is none: the Vulkan layer is the only
// backend, so every host export reads as missing.
FARPROC host(const char* name) {
#if defined(_WIN32)
    static HMODULE d3d12 = LoadLibraryExA("d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    FARPROC p = d3d12 ? GetProcAddress(d3d12, name) : nullptr;
#else
    FARPROC p = nullptr;
#endif
    if (!p) BT_INFO("d3d12_xs", "host d3d12.dll has no %s\n", name);
    return p;
}

using SerializeFn = decltype(&::D3D12SerializeVersionedRootSignature);
using DeserializerFn = decltype(&::D3D12CreateRootSignatureDeserializer);
using LegacySerializeFn = decltype(&::D3D12SerializeRootSignature);
using CreateDeviceFn = decltype(&::D3D12CreateDevice);

// Asked once: does the host serializer take version 1.2 at all? An empty 1.2 description is valid everywhere 1.2 is
// supported; Windows 10's built-in d3d12.dll rejects it with E_INVALIDARG.
bool host_serializes_1_2(SerializeFn fn) {
    static const bool supported = [fn] {
        D3D12_VERSIONED_ROOT_SIGNATURE_DESC empty{};
        empty.Version = D3D_ROOT_SIGNATURE_VERSION_1_2;
        ID3DBlob* blob = nullptr;
        ID3DBlob* error = nullptr;
        const HRESULT hr = fn(&empty, &blob, &error);
        if (blob) blob->Release();
        if (error) error->Release();
        return SUCCEEDED(hr);
    }();
    return supported;
}

// Bootytrap's own serializer (d3d12_xs_rootsig.h): what the title gets where there is no host d3d12.dll (natively),
// and what BOOTYTRAP_ROOTSIG_CHECK compares with the host's under Wine.
HRESULT serialize_ours(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC& desc, ID3DBlob** blob, ID3DBlob** error) {
    if (error) *error = nullptr;
    if (!blob) return E_INVALIDARG;
    *blob = nullptr;
    std::vector<uint8_t> bytes;
    if (!rt::d3d12_xs::serialize_root_signature(desc, bytes)) return E_INVALIDARG;
    *blob = new (std::nothrow) rt::d3d12::Blob(std::move(bytes));
    return *blob ? S_OK : E_OUTOFMEMORY;
}

// BOOTYTRAP_ROOTSIG_CHECK: the host serialized `desc` into `host_blob` (with `hr`); ours must give the same bytes.
void check_against_host(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC& desc, HRESULT hr, ID3DBlob* const* host_blob) {
    static const bool on = bootytrap::sw::get(bootytrap::sw::ROOTSIG_CHECK);
    if (!on) return;
    static std::atomic<unsigned> same{0}, differ{0};
    std::vector<uint8_t> ours;
    const bool ours_ok = rt::d3d12_xs::serialize_root_signature(desc, ours);
    const auto* host_bytes = SUCCEEDED(hr) && host_blob && *host_blob
                                 ? static_cast<const uint8_t*>((*host_blob)->GetBufferPointer())
                                 : nullptr;
    const size_t host_size = host_bytes ? (*host_blob)->GetBufferSize() : 0;
    if (ours_ok == (host_bytes != nullptr) &&
        (!ours_ok || (ours.size() == host_size && std::memcmp(ours.data(), host_bytes, host_size) == 0))) {
        const unsigned n = ++same;
        if (n == 1 || (n & (n - 1)) == 0)
            BT_INFO("rootsig check", "%u root signature(s) serialized identically to the host's (%u differed)\n", n,
                    differ.load());
        return;
    }
    if (++differ > 16) return;
    size_t at = 0;
    while (at < ours.size() && at < host_size && ours[at] == host_bytes[at]) ++at;
    const auto dword = [](const uint8_t* p, size_t size, size_t off) -> unsigned {
        if (!p || off + 4 > size) return 0xFFFFFFFFu;
        uint32_t v;
        std::memcpy(&v, p + off, 4);
        return v;
    };
    const size_t d = at & ~size_t(3);
    BT_WARN("rootsig check", "version %d, %u parameters: ours %s %zu bytes, the host's (hr 0x%08lx) %zu bytes; first "
            "difference at byte %zu (dword ours 0x%08x, host 0x%08x)\n",
            static_cast<int>(desc.Version), unsigned(desc.Desc_1_1.NumParameters), ours_ok ? "ok," : "refused,",
            ours.size(), static_cast<unsigned long>(hr), host_size, at, dword(ours.data(), ours.size(), d),
            dword(host_bytes, host_size, d));
}

HRESULT WINAPI serialize_root_signature(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* desc,
                                        ID3DBlob** blob, ID3DBlob** error) {
    static auto fn = reinterpret_cast<SerializeFn>(host("D3D12SerializeVersionedRootSignature"));
    if (!desc) return fn ? fn(desc, blob, error) : E_INVALIDARG;

    D3D12_VERSIONED_ROOT_SIGNATURE_DESC cleared{};
    if (!rt::d3d12_xs::copy_versioned_root_signature_desc_clear_xbox_flags(*desc, cleared)) {
        BT_INFO("d3d12_xs", "D3D12SerializeVersionedRootSignature: unknown descriptor version %d; "
                     "forwarding unchanged (Xbox flags not cleared)\n",
                     static_cast<int>(desc->Version));
        return fn ? fn(desc, blob, error) : E_INVALIDARG;
    }
    if (!fn) return serialize_ours(cleared, blob, error);
    if (cleared.Version == D3D_ROOT_SIGNATURE_VERSION_1_2 && !host_serializes_1_2(fn)) {
        // Windows 10's d3d12.dll stops at 1.1 (d3d12_xs_rootsig.h). Rewrite as 1.1 when nothing is lost.
        std::vector<D3D12_STATIC_SAMPLER_DESC> samplers;
        D3D12_VERSIONED_ROOT_SIGNATURE_DESC v11{};
        if (!rt::d3d12_xs::downgrade_root_signature_1_2_to_1_1(cleared, samplers, v11)) {
            BT_INFO("d3d12_xs", "D3D12SerializeVersionedRootSignature: version 1.2 with static sampler flags, "
                         "and the host d3d12.dll serializes only up to 1.1; refused\n");
            if (blob) *blob = nullptr;
            if (error) *error = nullptr;
            return E_INVALIDARG;
        }
        BT_INFO_FIRST(1, "d3d12_xs", "the host d3d12.dll serializes root signatures only up to 1.1; version 1.2 "
                              "descriptions without static sampler flags are serialized as 1.1\n");
        const HRESULT hr = fn(&v11, blob, error);
        check_against_host(v11, hr, blob);
        return hr;
    }
    const HRESULT hr = fn(&cleared, blob, error);
    check_against_host(cleared, hr, blob);
    return hr;
}

// The package DLLs import the versioned serializer; the legacy entry point is kept because it is trivial to forward
// with the same flag fix and the test uses it.
HRESULT WINAPI serialize_root_signature_legacy(const D3D12_ROOT_SIGNATURE_DESC* desc,
                                               D3D_ROOT_SIGNATURE_VERSION version, ID3DBlob** blob,
                                               ID3DBlob** error) {
    static auto fn = reinterpret_cast<LegacySerializeFn>(host("D3D12SerializeRootSignature"));
    if (!desc) return fn ? fn(desc, version, blob, error) : E_INVALIDARG;

    D3D12_ROOT_SIGNATURE_DESC cleared{};
    rt::d3d12_xs::copy_root_signature_desc_clear_xbox_flags(*desc, cleared);
    if (!fn) {
        if (version != D3D_ROOT_SIGNATURE_VERSION_1_0) return E_INVALIDARG;  // the legacy entry point is 1.0 only
        D3D12_VERSIONED_ROOT_SIGNATURE_DESC versioned{};
        versioned.Version = D3D_ROOT_SIGNATURE_VERSION_1_0;
        versioned.Desc_1_0 = cleared;
        return serialize_ours(versioned, blob, error);
    }
    return fn(&cleared, version, blob, error);
}

HRESULT WINAPI create_root_signature_deserializer(const void* data, SIZE_T size, REFIID iid, void** out) {
    static auto fn = reinterpret_cast<DeserializerFn>(host("D3D12CreateRootSignatureDeserializer"));
    BT_INFO_FIRST(1, "d3d12_xs", "the title creates a root signature deserializer%s\n",
                  fn ? "" : " (not served without a host d3d12.dll yet: E_NOTIMPL)");
    if (!fn) return E_NOTIMPL;

    // The host deserializer rejects a blob whose RTS0 flags carry the Xbox high
    // byte, so forward a copy with that byte cleared when present (the same fix
    // the serializer applies to descriptors).
    std::vector<uint8_t> cleared;
    if (rt::d3d12_xs::copy_rts0_blob_clear_xbox_flags(data, static_cast<size_t>(size), cleared)) {
        return fn(cleared.data(), cleared.size(), iid, out);
    }
    return fn(data, size, iid, out);
}

// Measured shape: D3D12XboxCreateDevice(adapter, params, riid, out), where params is a 24-word block that is only
// logged and not used to create the device. The struct's total size is unknown, so the log reads 24 x 32-bit words
// (96 bytes) and no more. The PC D3D12CreateDevice needs a minimum feature level instead, so 12_0 is used as the
// least restrictive floor; higher feature levels are still exposed by the created device.
HRESULT WINAPI D3D12XboxCreateDevice(IUnknown* adapter, const void* params, const IID* riid, void** out) {
    constexpr auto method = "D3D12XboxCreateDevice";
    using rt::d3d12_trace::result;
    if (!out) return result(method, E_POINTER);
    *out = nullptr;
    if (!riid) return result(method, E_POINTER);

    const bool tracing = rt::d3d12_trace::enabled();
    if (!tracing)
        BT_INFO("d3d12_xs", "D3D12XboxCreateDevice adapter=%p params=%p riid=%08lx-%04x-%04x\n",
                     adapter, params, static_cast<unsigned long>(riid->Data1), riid->Data2, riid->Data3);
    // The 24 words are the title's device parameters (docs/boot.md, question 1). Unlike the pointers above they are the
    // same on every run, so they are printed with --trace-d3d12 as well, and one traced run shows them.
    if (params) {
        const uint32_t* words = static_cast<const uint32_t*>(params);
        char line[24 * 11 + 1];
        line[0] = '\0';
        size_t used = 0;
        for (int i = 0; i < 24 && used < sizeof(line); ++i) {
            int n = std::snprintf(line + used, sizeof(line) - used, "%s%08x", i ? " " : "",
                                  static_cast<unsigned>(words[i]));
            if (n < 0) break;
            used += static_cast<size_t>(n);
        }
        BT_INFO("d3d12_xs", "D3D12XboxCreateDevice params[24] =%s\n", line);
    } else {
        BT_INFO("d3d12_xs", "D3D12XboxCreateDevice params = null\n");
    }

    BT_INFO_FIRST(1, "d3d12_xs", "D3D12XboxCreateDevice: wrapping the PC ID3D12Device in the Xbox-ABI proxy "
                          "(slot 62 -> CreateComputePipelineState, slot 76 -> CreateCommittedResource).\n");

#ifdef BOOTYTRAP_VULKAN_DEVICE
    // Under Wine, BOOTYTRAP_D3D12=vulkan puts the Vulkan-backed device behind the same proxy instead of the host's
    // D3D12 device. Natively it is the only device there is.
#if defined(_WIN32)
    const bool vulkan_device = bootytrap::sw::get(bootytrap::sw::D3D12) == "vulkan";
#else
    const bool vulkan_device = true;
#endif
    if (vulkan_device) {
        ID3D12Device* vulkan = nullptr;
        HRESULT vhr = rt::d3d12::create_vulkan_device_standalone(
            __uuidof(ID3D12Device), reinterpret_cast<void**>(&vulkan), rt::d3d12::QueueTestSettings::apply);
        if (FAILED(vhr)) {
            BT_WARN("d3d12_xs", "D3D12XboxCreateDevice: Vulkan device failed (hr=0x%08lx)\n",
                         static_cast<unsigned long>(vhr));
            return result(method, vhr);
        }
        vhr = rt::d3d12_xs::create_device_proxy(vulkan, *riid, out);
        if (FAILED(vhr)) {
            vulkan->Release();
            BT_WARN("d3d12_xs", "D3D12XboxCreateDevice: proxy over the Vulkan device failed "
                                 "(hr=0x%08lx)\n", static_cast<unsigned long>(vhr));
            return result(method, vhr);
        }
        rt::d3d12::set_device_outer(vulkan, static_cast<IUnknown*>(*out));
        if (!tracing)
            BT_INFO("d3d12_xs", "D3D12XboxCreateDevice -> proxy %p (Vulkan device %p)\n", *out,
                         static_cast<void*>(vulkan));
        return result(method, S_OK);
    }
#endif

    static auto create = reinterpret_cast<CreateDeviceFn>(host("D3D12CreateDevice"));
    if (!create) return result(method, E_NOTIMPL);

    ID3D12Device* real = nullptr;
    HRESULT hr = create(adapter, D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device),
                        reinterpret_cast<void**>(&real));
    if (FAILED(hr) || !real) {
        if (real) real->Release();
        BT_WARN("d3d12_xs", "D3D12XboxCreateDevice: PC D3D12CreateDevice failed (hr=0x%08lx)\n",
                     static_cast<unsigned long>(hr));
        return result(method, FAILED(hr) ? hr : E_FAIL);
    }

    hr = rt::d3d12_xs::create_device_proxy(real, *riid, out);
    if (FAILED(hr)) {
        // create_device_proxy keeps the caller's reference on failure.
        real->Release();
        BT_WARN("d3d12_xs", "D3D12XboxCreateDevice: proxy creation failed (hr=0x%08lx)\n",
                     static_cast<unsigned long>(hr));
        return result(method, hr);
    }
    if (!tracing)
        BT_INFO("d3d12_xs", "D3D12XboxCreateDevice -> proxy %p (PC device %p)\n", *out,
                     static_cast<void*>(real));
    return result(method, S_OK);
}

static_assert(std::is_same_v<decltype(&serialize_root_signature), SerializeFn>);
static_assert(std::is_same_v<decltype(&create_root_signature_deserializer), DeserializerFn>);
static_assert(std::is_same_v<decltype(&serialize_root_signature_legacy), LegacySerializeFn>);

// Measured call (RT-5, 1.0.2.1): the title calls it once at startup with one pointer to a zeroed 32-byte block whose
// dword at +4 it sets (a count), and only checks the result for failure. The PC/Vulkan side owns virtual memory,
// so the policy is accepted and ignored.
HRESULT WINAPI configure_virtual_memory(void* /*desc*/) { return S_OK; }

}  // namespace

SHIM_TABLE(d3d12_xs,
    {"d3d12_xs.dll", "D3D12SerializeVersionedRootSignature", reinterpret_cast<void*>(&serialize_root_signature)},
    {"d3d12_xs.dll", "D3D12SerializeRootSignature", reinterpret_cast<void*>(&serialize_root_signature_legacy)},
    {"d3d12_xs.dll", "D3D12CreateRootSignatureDeserializer",
     reinterpret_cast<void*>(&create_root_signature_deserializer)},
    {"d3d12_xs.dll", "D3D12XboxCreateDevice", reinterpret_cast<void*>(&D3D12XboxCreateDevice)},
    {"d3d12_xs.dll", "D3D12ConfigureVirtualMemoryX", reinterpret_cast<void*>(&configure_virtual_memory)},
);
