// xapu.dll and chad.dll: the console's audio processing unit (APU) and audio DSP command queues. No PC has either,
// so these give the title connections whose calls succeed, a zeroed shared buffer, a result for each stream open and
// close, and zeroed DSP status: the audio the APU would render stays silent, and nothing the title submits is processed.
//
// Read from the executable's call sites (counts in docs/runtime_imports.md), statically, never run:
//   XApuConnect(block24*, out16*, handle*)    1 site; success is SUCCEEDED(hr). The first qword of the 16-byte
//                                             output is read later as the base of a CPU-visible buffer: per-stream
//                                             input at base + slot * 0x280 and output at base + 0x14000 +
//                                             slot * 0x1E00. The first argument is a 24-byte global of the title
//                                             that other title code also addresses; whether it is an input or an
//                                             output is not known, so it is left untouched.
//   XApuEnqueueCommand(handle, cmd*, 0)       4 sites; the return value is never read. cmd's first dword is a type
//                                             (1, 2 and 3 seen), the second a stream slot.
//   XApuGetResultCount(handle, 0)             1 site; 0 skips the loop that dequeues.
//   XApuDequeueResult(handle, out*)           1 site, called count times into a zeroed 0x50-byte local; a negative
//                                             HRESULT skips that result. The loop reads a type at +0, a stream slot
//                                             at +4 and a dword at +0x34. Its per-slot state machine takes a type 1
//                                             result as "opened" and returns the slot to the title's free list only
//                                             on a type 2 result, after the title enqueued a type 2 command.
//   XApuDisconnect(handle, 0x20)              1 site; the return value is never read. The constant second
//                                             argument is not declared here: nothing reads it.
//   XDspConnectWithMaximumStreamLimit(buffer, u32, u32, 0x80, 1, handle*)   1 site; success is a return of 0. The
//                                             buffer comes from the title's XMemAlloc and stays the title's.
//   XDspActivate(handle, desc*, out*, out*)   1 site; success is a return of 0, else the caller returns -1. The two
//                                             outputs are fields of the caller's object. The title later reads
//                                             dwords at +4 and +0xc through one of them with no null check, and
//                                             passes the other to XDspSubmitCommand.
//   XDspSubmitCommand(stream, cmd*, id*)      1 site; success is a return of 0. The title zeroes *id before the call
//                                             and afterwards waits until the status dword at +0xc is 0 and the one
//                                             at +4 equals *id.
//   XDspDeactivate, XDspDisconnect            1 site each, tail calls: the caller returns what they return.
//
// HYPOTHESIS: the shared buffer is 0x14000 + 128 * 0x1E00 bytes. 128 slots is what fits 0x14000 at the 0x280 input
// stride, and the DSP connect passes 0x80 as its stream limit; no call site shows a bound. The 16-byte output is
// written as {base, size}; only the base is measured.
// HYPOTHESIS: a type 1 (open) or type 2 (close) command produces one result of the same type for the same slot; the
// title's state machine fits that, the console is not measured. Without the close result the title's 256 stream ids
// run out. Only the two dwords are written; other command types are accepted with S_OK and produce no result.
// HYPOTHESIS: XDspActivate's outputs point at zeroed memory owned by the connection. XDspSubmitCommand leaves *id at
// the title's 0, so the zeroed status reads as "command 0 done, no error" and the title does not wait.
#include <windows.h>
#include <intrin.h>

#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdio>

#include "core/shims.h"
#include "diag/startup_trace.h"
#include "core/log.h"

namespace {

// The APU's interface as VIctory (github.com/Marvisak/VIctory, victory-hle apu.rs) uses it to run this title through
// its menus and video: a connection is made for one kind of processing (1 = Opus decoding) with a memory block and an
// optional result event; every command starts with {kind, stream, sequence, options, context} and gets exactly one
// result, in command order, echoing that id. Kinds: 1 activate, 2 deactivate, 3 process (one packet), 4 notify,
// 5 reset. A command with option 1 signals the result event.
// shortcut: no Opus decoder yet. A process command's result reports the frames it asked for, written as silence.
constexpr HRESULT kApuQueueFull = HRESULT(0x8AC81000);
constexpr HRESULT kApuPendingResults = HRESULT(0x8AC81001);
constexpr HRESULT kApuInvalidCommand = HRESULT(0x8AC81002);
constexpr HRESULT kApuInvalidStream = HRESULT(0x8AC81003);
constexpr HRESULT kApuAlreadyActive = HRESULT(0x8AC81005);
constexpr uint32_t kApuActivate = 1, kApuDeactivate = 2, kApuProcess = 3, kApuNotify = 4, kApuReset = 5;
constexpr uint32_t kApuSignal = 1;               // command option
constexpr uint32_t kApuDeinterleaved = 4;        // connect option
constexpr uint32_t kApuResultEvent = 8;          // connect option

#pragma pack(push, 1)
struct ApuConnectInput {
    uint32_t process;
    uint32_t streams;
    uint32_t commands_per_stream;
    uint32_t memory;
    uint32_t frames_per_output;
    uint32_t options;
};
struct ApuConnectOutput {
    void* memory;
    HANDLE result_event;
};
struct ApuCommandId {
    uint32_t kind;
    uint32_t stream;
    uint32_t sequence;
    uint32_t options;
    uint64_t context;
};
struct ApuActivate {
    ApuCommandId id;
    uint32_t channels;
    uint32_t init_length;
    const void* init;
    float start_pitch;
    uint32_t processing_length;
    void* processing;
};
struct ApuProcess {
    ApuCommandId id;
    float pitch_ramp;
    float target_pitch;
    uint32_t first_frame;
    uint32_t frame_count;
    uint32_t input_length;
    const uint8_t* input;
    uint32_t output_length;
    uint8_t* output;
};
struct ApuResult {
    ApuCommandId id;
    uint32_t state;
    uint64_t state_data;
    uint64_t usec;
    HRESULT error;
    uint32_t frames;
    uint32_t output_length;
    uint8_t* output;
    float pitch;
    uint32_t input_length;
    const uint8_t* input;
};
#pragma pack(pop)
static_assert(sizeof(ApuConnectInput) == 24 && sizeof(ApuConnectOutput) == 16 && sizeof(ApuResult) == 0x50);

struct ApuConnection {
    void* memory = nullptr;
    HANDLE event = nullptr;
    uint32_t options = 0;
    uint32_t per_stream = 0;
    std::mutex mutex;
    std::vector<uint32_t> channels;  // per stream: 0 inactive
    std::vector<uint32_t> queued;    // per stream: results not yet dequeued
    std::deque<ApuResult> results;
    uint32_t commands = 0;
    uint32_t dequeued = 0;
};

struct DspConnection {
    uint8_t status[256];
    uint8_t stream[256];
};

// gta6rt --trace FILE: the first call of each function and the first XApuEnqueueCommand of each command type, with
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

HRESULT __stdcall XApuConnect(const ApuConnectInput* input, ApuConnectOutput* output, ApuConnection** handle) {
    note("XApuConnect", input ? input->process : ~0ull, _ReturnAddress());
    if (!input || !output || !handle) return E_INVALIDARG;
    *handle = nullptr;
    BT_INFO("xapu", "connect request: process %u, %u streams, %u commands each, %u bytes, %u frames per "
                 "output, options 0x%x\n", input->process, input->streams, input->commands_per_stream, input->memory,
                 input->frames_per_output, input->options);
    if (input->streams < 1 || input->streams > 500 || input->commands_per_stream < 1 ||
        input->commands_per_stream > 16 || !input->memory)
        return E_INVALIDARG;
    void* memory = VirtualAlloc(nullptr, input->memory, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);  // zeroed
    if (!memory) return E_OUTOFMEMORY;
    auto* c = new (std::nothrow) ApuConnection;  // a throwing new would unwind into the title
    if (!c) {
        VirtualFree(memory, 0, MEM_RELEASE);
        return E_OUTOFMEMORY;
    }
    try {
        c->channels.assign(input->streams, 0);
        c->queued.assign(input->streams, 0);
    } catch (...) {
        VirtualFree(memory, 0, MEM_RELEASE);
        delete c;
        return E_OUTOFMEMORY;
    }
    c->memory = memory;
    c->options = input->options;
    c->per_stream = input->commands_per_stream;
    if (input->options & kApuResultEvent) c->event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    BT_INFO("xapu", "connected for processing %u: %u streams, %u commands each, %u bytes, options 0x%x "
                 "(Opus decoding is silence for now)\n", input->process, input->streams, input->commands_per_stream,
                 input->memory, input->options);
    output->memory = memory;
    output->result_event = c->event;
    *handle = c;
    return S_OK;
}

HRESULT __stdcall XApuDisconnect(ApuConnection* c) {
    note("XApuDisconnect", 0, _ReturnAddress());
    if (!c) return E_INVALIDARG;
    if (c->event) CloseHandle(c->event);
    VirtualFree(c->memory, 0, MEM_RELEASE);
    delete c;
    return S_OK;
}

HRESULT __stdcall XApuEnqueueCommand(ApuConnection* c, const ApuCommandId* command, uint32_t* total) {
    note("XApuEnqueueCommand", command ? command->kind : ~0ull, _ReturnAddress());
    if (!c || !command) return E_INVALIDARG;
    ApuCommandId id;
    std::memcpy(&id, command, sizeof(id));
    const std::lock_guard lock(c->mutex);
    if (id.stream >= c->channels.size()) return kApuInvalidStream;
    if (c->queued[id.stream] >= c->per_stream) return kApuQueueFull;
    ApuResult r{};
    r.id = id;
    r.pitch = 1.0f;
    switch (id.kind) {
    case kApuActivate: {
        ApuActivate a;
        std::memcpy(&a, command, sizeof(a));
        if (c->channels[id.stream]) r.error = kApuAlreadyActive;
        else if (a.channels < 1 || a.channels > 2) r.error = E_INVALIDARG;
        else c->channels[id.stream] = a.channels;
        break;
    }
    case kApuDeactivate: c->channels[id.stream] = 0; break;
    case kApuReset:
    case kApuNotify: break;
    case kApuProcess: {
        ApuProcess p;
        std::memcpy(&p, command, sizeof(p));
        const uint32_t channels = c->channels[id.stream];
        r.input = p.input;
        r.input_length = p.input_length;
        r.output = p.output;
        if (!channels) {
            r.error = kApuInvalidStream;
        } else if (!p.input || !p.output || !p.input_length) {
            r.error = E_INVALIDARG;
        } else {
            const uint32_t frames = std::min<uint32_t>(p.frame_count, p.output_length / (4 * channels));
            std::memset(p.output, 0, size_t(frames) * channels * 4);  // silence
            r.frames = frames;
            r.output_length = frames * channels * 4;
        }
        break;
    }
    default: return kApuInvalidCommand;
    }
    try {
        c->results.push_back(r);
    } catch (...) {
        return E_OUTOFMEMORY;
    }
    ++c->queued[id.stream];
    ++c->commands;
    if (total) *total = c->commands;
    if ((id.options & kApuSignal) && c->event) SetEvent(c->event);
    return S_OK;
}

uint32_t __stdcall XApuGetResultCount(ApuConnection* c, uint32_t* total) {
    note("XApuGetResultCount", 0, _ReturnAddress());
    if (!c) return 0;
    const std::lock_guard lock(c->mutex);
    if (total) *total = c->dequeued;
    return static_cast<uint32_t>(c->results.size());
}

HRESULT __stdcall XApuDequeueResult(ApuConnection* c, ApuResult* out) {
    note("XApuDequeueResult", 0, _ReturnAddress());
    if (!c || !out) return E_INVALIDARG;
    const std::lock_guard lock(c->mutex);
    if (c->results.empty()) return kApuPendingResults;
    const ApuResult r = c->results.front();
    c->results.pop_front();
    if (c->queued[r.id.stream]) --c->queued[r.id.stream];
    ++c->dequeued;
    std::memcpy(out, &r, sizeof(r));
    return S_OK;
}

HRESULT __stdcall XDspConnectWithMaximumStreamLimit(void* buffer, uint32_t a, uint32_t b, uint32_t max_streams,
                                                    uint32_t flags, void** handle) {
    note("XDspConnectWithMaximumStreamLimit", max_streams, _ReturnAddress());
    (void)buffer;
    (void)a;
    (void)b;
    (void)flags;
    if (!handle) return E_INVALIDARG;
    *handle = new (std::nothrow) DspConnection{};
    return *handle ? S_OK : E_OUTOFMEMORY;
}

HRESULT __stdcall XDspDisconnect(void* handle) {
    note("XDspDisconnect", 0, _ReturnAddress());
    delete static_cast<DspConnection*>(handle);
    return S_OK;
}

HRESULT __stdcall XDspActivate(void* handle, const void* description, void** status, void** stream) {
    note("XDspActivate", 0, _ReturnAddress());
    (void)description;
    auto* c = static_cast<DspConnection*>(handle);
    if (!c) return E_INVALIDARG;
    if (status) *status = c->status;
    if (stream) *stream = c->stream;
    return S_OK;
}

HRESULT __stdcall XDspDeactivate(void* handle, uint64_t, uint64_t, uint64_t) {
    note("XDspDeactivate", 0, _ReturnAddress());
    (void)handle;
    return S_OK;
}

// *id stays the 0 the title wrote, which the zeroed status block already reports as done.
HRESULT __stdcall XDspSubmitCommand(void*, void*, uint32_t*) {
    note("XDspSubmitCommand", 0, _ReturnAddress());
    return S_OK;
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
