#include <windows.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "core/shims.h"

#define CHECK(expr)                                                         \
    do {                                                                    \
        if (!(expr)) {                                                      \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);          \
            return false;                                                   \
        }                                                                   \
    } while (false)

namespace {

template <typename T>
T shim(const char* dll, const char* name) {
    return reinterpret_cast<T>(rt::shims::find(dll, name));
}

#pragma pack(push, 1)
struct ShapeContexts {
    uint32_t count[6]{};
    void* arrays[6]{};
    uint32_t apu[6]{};
};

struct AcpMessage {
    uint32_t type;
    uint32_t dropped;
    uint32_t usec;
    uint32_t command;
    uint64_t id;
    uint32_t frame;
};

struct ApuConnectInput {
    uint32_t process, streams, commands_per_stream, bytes, frames_per_output, options;
};

struct ApuConnectOutput {
    void* memory;
    HANDLE event;
};

struct ApuCommandId {
    uint32_t kind, stream, sequence, options;
    uint64_t context;
};

struct ApuResult {
    ApuCommandId id;
    uint32_t state;
    uint64_t state_data, usec;
    HRESULT error;
    uint32_t frames, output_length;
    void* output;
    float pitch;
    uint32_t input_length;
    const void* input;
};
struct DspActivation {
    uint32_t type, options, frames, channels, impulse_samples;
    const float* impulse;
};

struct DspCommand {
    float begin, end;
    const float* input;
    float* output;
    const float* multiplier;
};

struct DspStatus {
    uint32_t submitted, completed, failed;
    HRESULT result;
};
#pragma pack(pop)

static_assert(sizeof(ShapeContexts) == 96 && offsetof(ShapeContexts, apu) == 72);
static_assert(sizeof(AcpMessage) == 28 && offsetof(AcpMessage, id) == 16);
static_assert(sizeof(ApuResult) == 80 && offsetof(ApuResult, output) == 56);
static_assert(sizeof(DspActivation) == 28 && sizeof(DspCommand) == 32 && sizeof(DspStatus) == 16);

struct Acp {
    virtual HRESULT connect(uint32_t, uint32_t) = 0;
    virtual HRESULT disconnect() = 0;
    virtual HRESULT submit(uint32_t, uint64_t, uint32_t, const void*, uint32_t) = 0;
    virtual bool pop(AcpMessage*) = 0;
    virtual uint32_t count() = 0;
    virtual void release() = 0;
};

bool acp_test() {
    constexpr auto dll = "acphal.dll";
    const auto allocate = shim<HRESULT (WINAPI*)(ShapeContexts*)>(dll, "AcpHalAllocateShapeContexts");
    const auto free_contexts = shim<HRESULT (WINAPI*)()>(dll, "AcpHalReleaseShapeContexts");
    const auto alloc = shim<HRESULT (WINAPI*)(void**, uint32_t*, uint32_t, uint32_t, uint32_t)>(dll, "ApuAlloc");
    const auto free = shim<void (WINAPI*)(void*)>(dll, "ApuFree");
    const auto create = shim<HRESULT (WINAPI*)(Acp**)>(dll, "AcpHalCreate");
    const auto map = shim<uint32_t (WINAPI*)(const void*)>(dll, "ApuMapVirtualAddress");
    CHECK(allocate && free_contexts && alloc && free && create && map);

    ShapeContexts shape{};
    shape.count[4] = 2;
    CHECK(allocate(&shape) == S_OK);
    CHECK(shape.arrays[4] && shape.apu[4] == map(shape.arrays[4]));

    uint32_t address = 0;
    void* memory = nullptr;
    CHECK(alloc(&memory, &address, 4, 4, 2) == S_OK);
    Acp* acp = nullptr;
    CHECK(create(&acp) == S_OK && acp);
    CHECK(acp->connect(4, 4) == S_OK);
    constexpr uint32_t completed = 0x10;
    CHECK(acp->submit(2, 0, UINT32_MAX, &completed, 0) == S_OK);
    constexpr uint64_t id = 0xcafef00d12345678;
    uint32_t context = 0;
    CHECK(acp->submit(7, id, UINT32_MAX, &context, address) == S_OK);
    CHECK(*static_cast<uint32_t*>(memory) != 0 && acp->count() == 1);
    AcpMessage msg{};
    CHECK(acp->pop(&msg) && msg.type == completed && msg.command == 7 && msg.id == id);
    CHECK(!acp->pop(&msg));
    CHECK(acp->disconnect() == S_OK);
    acp->release();
    free(memory);
    CHECK(map(memory) == 0 && free_contexts() == S_OK);
    return true;
}

bool xapu_test() {
    constexpr auto dll = "xapu.dll";
    const auto connect = shim<HRESULT (WINAPI*)(const ApuConnectInput*, ApuConnectOutput*, void**)>(dll, "XApuConnect");
    const auto enqueue = shim<HRESULT (WINAPI*)(void*, const ApuCommandId*, uint32_t*)>(dll, "XApuEnqueueCommand");
    const auto count = shim<uint32_t (WINAPI*)(void*, uint32_t*)>(dll, "XApuGetResultCount");
    const auto dequeue = shim<HRESULT (WINAPI*)(void*, ApuResult*)>(dll, "XApuDequeueResult");
    const auto disconnect = shim<HRESULT (WINAPI*)(void*)>(dll, "XApuDisconnect");
    CHECK(connect && enqueue && count && dequeue && disconnect);
    ApuConnectInput input{1, 1, 1, 0x800, 0, 8};
    ApuConnectOutput out{};
    void* handle = nullptr;
    CHECK(connect(&input, &out, &handle) == S_OK && handle && out.memory && out.event);
    ApuCommandId command{4, 0, 126, 1, 0xfedcba9876543210};
    uint32_t total = 0;
    CHECK(enqueue(handle, &command, &total) == S_OK && total == 1);
    CHECK(WaitForSingleObject(out.event, 1000) == WAIT_OBJECT_0);
    CHECK(count(handle, &total) == 1 && total == 0);
    CHECK(enqueue(handle, &command, &total) == HRESULT(0x8ac81000));
    ApuResult result{};
    CHECK(dequeue(handle, &result) == S_OK && result.id.sequence == command.sequence);
    CHECK(result.id.context == command.context && result.error == S_OK);
    CHECK(count(handle, &total) == 0 && total == 1);
    CHECK(disconnect(handle) == S_OK);
    return true;
}

bool dsp_test() {
    constexpr auto dll = "chad.dll";
    const auto connect = shim<HRESULT (WINAPI*)(void*, uint32_t, uint32_t, uint32_t, uint32_t, void**)>(
        dll, "XDspConnectWithMaximumStreamLimit");
    const auto activate = shim<HRESULT (WINAPI*)(void*, const DspActivation*, const DspStatus**, void**)>(
        dll, "XDspActivate");
    const auto submit = shim<HRESULT (WINAPI*)(void*, const DspCommand*, uint32_t*)>(dll, "XDspSubmitCommand");
    const auto deactivate = shim<HRESULT (WINAPI*)(void*)>(dll, "XDspDeactivate");
    const auto disconnect = shim<HRESULT (WINAPI*)(void*)>(dll, "XDspDisconnect");
    CHECK(connect && activate && submit && deactivate && disconnect);

    alignas(16) std::array<float, 0x4000> base{};
    alignas(16) std::array<float, 0x800> response{};
    void* client = nullptr;
    CHECK(connect(base.data(), sizeof(base), 1, 1, 1, &client) == S_OK && client);
    DspActivation params{1, 0, 0x400, 1, uint32_t(response.size()), response.data()};
    const DspStatus* status = nullptr;
    void* stream = nullptr;
    CHECK(activate(client, &params, &status, &stream) == S_OK && status && stream);
    CHECK(FAILED(disconnect(client)));

    float* output = base.data() + 0x400;
    std::fill_n(output, 0x400, 1.0f);
    DspCommand command{1.0f, 1.0f, base.data(), output, nullptr};
    uint32_t ticket = 0;
    CHECK(submit(stream, &command, &ticket) == S_OK && ticket == 1);
    CHECK(status->completed == ticket && status->result == S_OK && status->failed == 0);
    CHECK(std::all_of(output, output + 0x400, [](float sample) { return sample == 0.0f; }));

    command.output = base.data() + base.size() - 4;
    CHECK(submit(stream, &command, &ticket) == E_INVALIDARG && status->completed == 1);
    CHECK(deactivate(stream) == S_OK && disconnect(client) == S_OK);
    return true;
}

}  // namespace

int main() {
    if (!acp_test() || !xapu_test() || !dsp_test()) return 1;
    std::puts("ACP, XApu, and XDSP import ABI passed");
    return 0;
}
