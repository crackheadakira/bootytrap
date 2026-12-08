// Keep the first-call trace at the guest import boundary, including the guest return address.
#include <windows.h>
#include <intrin.h>

#include <cstring>
#include <mutex>
#include <set>
#include <string>

#include "core/shims.h"
#include "diag/startup_trace.h"

extern "C" {
HRESULT WINAPI bt_audio_XApuConnect(const void*, void*, void**);
HRESULT WINAPI bt_audio_XApuDisconnect(void*);
HRESULT WINAPI bt_audio_XApuEnqueueCommand(void*, const void*, uint32_t*);
HRESULT WINAPI bt_audio_XApuDequeueResult(void*, void*);
uint32_t WINAPI bt_audio_XApuGetResultCount(void*, uint32_t*);
HRESULT WINAPI bt_audio_XDspConnectWithMaximumStreamLimit(void*, uint32_t, uint32_t, uint32_t, uint32_t, void**);
HRESULT WINAPI bt_audio_XDspActivate(void*, const void*, const void**, void**);
HRESULT WINAPI bt_audio_XDspDeactivate(void*);
HRESULT WINAPI bt_audio_XDspDisconnect(void*);
HRESULT WINAPI bt_audio_XDspSubmitCommand(void*, const void*, uint32_t*);
}

namespace {

// bootytrap --trace FILE: the first call of each function and the first XApuEnqueueCommand of each command type, with
// the caller, so the first boot shows what the title sends without a line per call.
void note(const char* api, uint64_t value, const void* caller) {
    if (!rt::startup_trace::enabled()) return;
    static std::mutex mutex;
    static std::set<std::pair<std::string, uint64_t>> seen;
    {
        const std::lock_guard lock(mutex);
        if (!seen.insert({api, value}).second) return;
    }
    rt::startup_trace::event(
        "audio_queue", std::string("\"api\":") + rt::startup_trace::quote(api) +
                           ",\"value\":" + rt::startup_trace::quote(rt::startup_trace::hex(value)) + ",\"caller\":" +
                           rt::startup_trace::quote(rt::startup_trace::where(reinterpret_cast<uint64_t>(caller))));
}

HRESULT WINAPI XApuConnect(const void* input, void* output, void** handle) {
    uint32_t process = 0;
    if (input) std::memcpy(&process, input, sizeof(process));
    note("XApuConnect", input ? process : ~0ull, _ReturnAddress());
    return bt_audio_XApuConnect(input, output, handle);
}

HRESULT WINAPI XApuDisconnect(void* handle) {
    note("XApuDisconnect", 0, _ReturnAddress());
    return bt_audio_XApuDisconnect(handle);
}

HRESULT WINAPI XApuEnqueueCommand(void* handle, const void* command, uint32_t* total) {
    uint32_t kind = 0;
    if (command) std::memcpy(&kind, command, sizeof(kind));
    note("XApuEnqueueCommand", command ? kind : ~0ull, _ReturnAddress());
    return bt_audio_XApuEnqueueCommand(handle, command, total);
}

HRESULT WINAPI XApuDequeueResult(void* handle, void* output) {
    note("XApuDequeueResult", 0, _ReturnAddress());
    return bt_audio_XApuDequeueResult(handle, output);
}

uint32_t WINAPI XApuGetResultCount(void* handle, uint32_t* total) {
    note("XApuGetResultCount", 0, _ReturnAddress());
    return bt_audio_XApuGetResultCount(handle, total);
}

HRESULT WINAPI XDspConnectWithMaximumStreamLimit(void* base, uint32_t length, uint32_t ir_seconds, uint32_t streams,
                                                 uint32_t channels, void** handle) {
    note("XDspConnectWithMaximumStreamLimit", streams, _ReturnAddress());
    return bt_audio_XDspConnectWithMaximumStreamLimit(base, length, ir_seconds, streams, channels, handle);
}

HRESULT WINAPI XDspActivate(void* client, const void* params, const void** status, void** stream) {
    note("XDspActivate", 0, _ReturnAddress());
    return bt_audio_XDspActivate(client, params, status, stream);
}

HRESULT WINAPI XDspDeactivate(void* stream) {
    note("XDspDeactivate", 0, _ReturnAddress());
    return bt_audio_XDspDeactivate(stream);
}

HRESULT WINAPI XDspDisconnect(void* client) {
    note("XDspDisconnect", 0, _ReturnAddress());
    return bt_audio_XDspDisconnect(client);
}

HRESULT WINAPI XDspSubmitCommand(void* stream, const void* command, uint32_t* ticket) {
    note("XDspSubmitCommand", 0, _ReturnAddress());
    return bt_audio_XDspSubmitCommand(stream, command, ticket);
}

}  // namespace

SHIM_TABLE(xapu,
    {"xapu.dll", "XApuConnect", reinterpret_cast<void*>(&XApuConnect)},
    {"xapu.dll", "XApuDequeueResult", reinterpret_cast<void*>(&XApuDequeueResult)},
    {"xapu.dll", "XApuDisconnect", reinterpret_cast<void*>(&XApuDisconnect)},
    {"xapu.dll", "XApuEnqueueCommand", reinterpret_cast<void*>(&XApuEnqueueCommand)},
    {"xapu.dll", "XApuGetResultCount", reinterpret_cast<void*>(&XApuGetResultCount)},
);

SHIM_TABLE(chad,
    {"chad.dll", "XDspActivate", reinterpret_cast<void*>(&XDspActivate)},
    {"chad.dll", "XDspConnectWithMaximumStreamLimit", reinterpret_cast<void*>(&XDspConnectWithMaximumStreamLimit)},
    {"chad.dll", "XDspDeactivate", reinterpret_cast<void*>(&XDspDeactivate)},
    {"chad.dll", "XDspDisconnect", reinterpret_cast<void*>(&XDspDisconnect)},
    {"chad.dll", "XDspSubmitCommand", reinterpret_cast<void*>(&XDspSubmitCommand)},
);
