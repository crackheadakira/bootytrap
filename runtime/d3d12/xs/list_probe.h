// The console command list probe: the Probe object and the declarations its files share.
#pragma once

#include "d3d12/xs/internal.h"

namespace rt::d3d12_xs {
namespace xsd {
// ---- Console command-list probe (measurement only) -------------------------------------------------------------
//
// Device slot 73 with IID {c3827890-4024-474c-98cf-645b51dc4874} creates the console's command list (retail
// executable, RVA 0x2478b71: RDX = a 16-byte description, R8 = the slot 9 allocator, R9 = 0, then riid and the output
// on the stack). Its vtable is wider than any PC list (the first call after creation is slot 132) and its order past
// slot 26 is not the PC one (docs/d3d12_command_objects.md section 3.5a), so no slot is forwarded on a guess. Until
// the slots are mapped, slot 73 hands out this probe: every slot is a thunk that records the slot, the argument words
// and the caller, and returns 0 (S_OK for an HRESULT, nothing for void). That makes the title's recording run on with
// nothing drawn, which is what the measurement needs; a slot whose result the title uses (a pointer, a count) will
// still stop it, at a place the log names.
//
//   BOOTYTRAP_LIST_PROBE=on     (default) the probe forwards and records nothing per call.
//   BOOTYTRAP_LIST_PROBE=log    the per-slot counts and log lines below.
//   BOOTYTRAP_LIST_PROBE=stop   end the process (exit code 0x4C495354, "LIST") at the first call of a slot not seen
//                             before past IUnknown, after logging it: one new slot per run.
//   BOOTYTRAP_LIST_PROBE=off    slot 73 goes to the PC method as before.
// Logged per slot (log, stop): the first 4 calls, then the 10th, 100th, 1000th, ... A summary of every slot's count is printed
// at process exit and every 4096 probe calls. Queue slot 10 (ExecuteCommandLists) drops probes from its array and
// logs them; with only probes in it, nothing reaches the real queue.
// The input layout a console pipeline was made with (slot 57/55), for RECTLIST draws (list slot 12).
bool console_pipeline_layout(void* pipeline, std::vector<D3D12_INPUT_ELEMENT_DESC>& out);
std::string pipeline_origin(void* pipeline);

bool diag_xmem_backing(std::uint64_t va, void*& section, std::uint64_t& offset);
bool diag_gpu_view_backing(std::uint64_t va, void*& section, std::uint64_t& offset);
void bvh_watch_bind(std::uint32_t list, void* pipeline, UINT param, std::uint64_t va);
void bvh_watch_dispatch(std::uint32_t list, void* pipeline);
void bvh_coherent_bind(void* pipeline, std::uint64_t va);
std::string describe_bvh_page(std::uint64_t gpu_va);

namespace list_probe {
// {c3827890-4024-474c-98cf-645b51dc4874}
constexpr GUID kConsoleListIid = {0xc3827890, 0x4024, 0x474c, {0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74}};

struct Probe {
    void** vtable;
    std::atomic<std::uint32_t> refs;  // COM reference count: ULONG, 32 bits on both ABIs
    unsigned id;
    // The title's inline command-buffer state lives in the list object: the write pointer at +0x18, the ends it is
    // compared with at +0x28 (draws) and +0x30 (state), flags at +0x140..+0x143, a register table at +0x144 and cached
    // pipeline words at +0x544 (RVAs 0x32520, 0xbfa70). All stay zero here, so no command fits inline and every one
    // reaches the list's methods.
    std::uint64_t title_fields[(0x1000 - 0x10) / 8];
    std::uint32_t desc[4];
    IID iid;  // the interface slot 73 was asked for; QueryInterface answers it too
    ID3D12GraphicsCommandList* real = nullptr;  // what the console methods are forwarded to (forward() below)
    bool open = false;                          // recording, so a Reset must close it first
    ID3D12GraphicsCommandList6* real6 = nullptr;  // `real` as GCL6, not counted (list6)
    ID3D12GraphicsCommandList7* real7 = nullptr;  // `real` as GCL7, not counted (list7)
    // List lifecycle for the run summary: commands recorded since the last Reset, and whether an ExecuteCommandLists
    // took the list since (a list reset with commands it never executed dropped them)
    std::uint32_t recorded = 0;
    std::uint32_t recorded_work = 0;  // draws and dispatches among them
    bool executed = false;
    bool stop_here = false;  // BOOTYTRAP_STOP_AT=bvh: this list binds a bvh/ pipeline (stop_at_bvh)
    // DEBUG (BOOTYTRAP_LABEL_TRACE=1): label writes recorded since the last Reset, (address, value), and when the list
    // closed (ms, 0 while open), for the fork write that never reaches a submission
    std::vector<std::pair<std::uint64_t, std::uint64_t>> label_writes;
    long long closed_ms = 0;
    std::int64_t closed_ns = 0;  // GPU_TIME=timeline: steady_clock ns of the last Close
    // Descriptor tables bound this time, with the descriptors their root parameter reaches: on submit they are copied
    // from the title-placed heap and the buffers their descriptors name are brought up to date.
    struct Table {
        std::uint32_t va;
        std::uint32_t count;
        // TABLE_BUFFERS_EXACT: which of its descriptors the submit decodes as buffers. kScanAll until a draw of a
        // pipeline whose V# offsets are known reaches it (draws this list does not see may read it too), then
        // kScanOffsets with the union of those offsets; kScanAll for good once a draw's are not known
        enum : std::uint8_t { kScanUnreached, kScanOffsets, kScanAll };
        std::uint8_t scan = kScanUnreached;
        const void* scan_pipeline = nullptr;  // the last pipeline merged in, to skip repeats
        std::vector<std::uint32_t> offsets;
    };
    std::vector<Table> tables;
    // The table each root parameter has bound now, per bind point: its index in `tables` and the user SGPR its
    // pointer is in (a draw or dispatch raises that table's count to what the bound pipeline reads, table_reach).
    struct Bound {
        std::uint64_t params = 0;  // bit per root parameter with a table bound
        std::uint64_t set = 0;     // DEBUG: bit per root parameter set by any slot (table, constants, root view)
        std::array<std::uint32_t, 64> table{};
        std::array<std::uint32_t, 64> sgpr{};
        // BOOTYTRAP_ROOT_VIEW_DEFER: root views set and not yet synced (the next draw or dispatch syncs those its
        // root signature declares), with their VA, the bytes synced from it and the kind for the log
        std::uint64_t views_pending = 0;
        std::array<std::uint64_t, 64> view{};
        std::array<std::uint32_t, 64> view_cap{};
        std::array<const char*, 64> view_kind{};
    };
    Bound compute_bound, graphics_bound;
    // Slot 148's upload memory: blocks from d3d12::title_upload_block, bump-allocated, given back at Reset (the
    // window copies what a submission references at its submit, so the bytes are no longer needed by then).
    struct UploadBlock {
        std::uint8_t* base;
        std::size_t size;
    };
    std::vector<UploadBlock> upload_blocks;
    std::size_t upload_used = 0;  // in the last block
    std::uint64_t upload_last = 0, upload_last_bytes = 0;  // the last slot-148 allocation (geometry records)
    ID3D12CommandAllocator* allocator = nullptr;  // the one recorded into now: upload_blocks go back with its Reset
    ID3D12RootSignature* graphics_root = nullptr;  // the last slot 34
    ID3D12RootSignature* compute_root = nullptr;   // the last slot 33
    bool rect = false;                 // topology 0x11 (RECTLIST) is set
    bool force_z_order = false;        // SetPixelShaderDepthForceZOrderX(TRUE) is in effect
    bool resource_heap = false;        // a CBV/SRV/UAV heap was set since the Reset (its VA is the heap pointer SGPR)
    bool sampler_heap = false;         // a sampler heap likewise (its VA goes in the SGPR after the heap pointer)
    void* pipeline = nullptr;          // the last SetPipelineState
    D3D12_VERTEX_BUFFER_VIEW vb0{};    // the vertex buffer in slot 0
    bool diag = false;                 // recorded during a frame the diagnostic run logs (diag/diag_log.h)
    // render and depth targets a diag list bound with the subresource their view writes, snapshot at its Close
    std::vector<std::pair<ID3D12Resource*, UINT>> diag_targets;
    ID3D12Resource* diag_rt0 = nullptr;  // the render target in slot 0, snapshot after each draw (diag_snapshot_draw)
    UINT diag_rt0_sub = 0;
    std::array<std::pair<ID3D12Resource*, UINT>, 8> diag_rts{};  // every render target slot (BOOTYTRAP_CAPTURE_DRAW_RT)
    unsigned diag_draws = 0;             // draws this diag list recorded
    bool diag_steps = false;             // BOOTYTRAP_CAPTURE_STEPS matched a pipeline in this list
    unsigned diag_step_snaps = 0;
    bool snap_forced = false;            // BOOTYTRAP_SNAPSHOT_FIRST picked this list (snapshot_first)
    bool snap_only_hit = false;          // a BOOTYTRAP_CAPTURE_ONLY pipeline ran in this list
    std::vector<ID3D12Resource*> diag_images;          // images this diag list's steps read (references), snapshot at close
    std::unordered_set<std::uint64_t> diag_seen_images;  // their image addresses
    std::unordered_map<std::uint64_t, unsigned> diag_seen_tables;  // table VA -> the step that logged it
    unsigned diag_steps_done = 0;                      // draws and dispatches of this diag list so far
    std::unordered_set<std::uint64_t> diag_step_images;  // images snapshot before the current step (exact inputs)
    unsigned diag_exact_steps = 0;                     // steps given exact inputs (BOOTYTRAP_CAPTURE_EXACT_STEPS)
};
std::uint32_t table_count(ID3D12RootSignature* root, UINT parameter);

ID3D12Resource* diag_target(std::uint64_t handle);

enum class Mode { on, log, stop, off };
Mode mode();
bool is_probe(const void* object);
void format_caller(const void* address, char* out, std::size_t size);
void record(unsigned slot, const Probe* self, const std::uint64_t (&a)[8], const void* caller);

// ---- the diagnostic run: command lists of the selected frames, call by call ----

struct DiagDump {
    ID3D12Resource* resource;  // a reference
    std::string name;
    std::uint64_t due;  // the present count at which it is read back
    // A render or depth target's snapshot, copied by its list (diag_snapshot_targets) into the capture's readback
    // arena at footprint.Offset: the target as that list left it, read back on the CPU without waiting for the queue.
    ID3D12Resource* readback = nullptr;  // the arena (diag_arena), not a reference
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT rows = 0;
    UINT64 row_bytes = 0;
    UINT width = 0, height = 0;  // a cropped snapshot's size (0: the whole resource)
    std::string when = "snapshot at the list's end";
    // The capture pool (diag_pool_*): the list that records the copy, and the fence value its submission signals
    // (0 until submitted); the readback's bytes, counted against BOOTYTRAP_CAPTURE_POOL_MB until written
    unsigned list = 0;
    std::uint64_t submitted = 0;
    std::uint64_t bytes = 0;
};
extern std::mutex g_diag_mutex;
extern std::vector<DiagDump> g_diag_dumps;

struct DiagArena {
    ID3D12Resource* buffer = nullptr;
    bool failed = false;
    std::map<std::uint64_t, std::uint64_t> free;  // offset -> bytes, coalesced
    std::uint64_t used = 0;
};
extern DiagArena g_diag_arena;
std::uint64_t diag_arena_take(ID3D12Device* device, std::uint64_t bytes);
void diag_pool_submitted(ID3D12CommandQueue* queue, const std::vector<unsigned>& lists);
extern std::atomic<std::uint64_t> g_diag_draw_bytes;
std::string diag_resource(ID3D12Resource* r);
std::uint64_t diag_capture_budget();
void diag_queue_dump(ID3D12Resource* r, const char* kind);
UINT diag_target_sub(std::uint64_t handle, std::string* text = nullptr);

ID3D12Resource* resource(std::uint64_t object);
void diag_call(Probe* self, unsigned slot, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3, std::uint64_t a4,
               std::uint64_t a5);
void diag_tables(const Probe& probe);

void diag_queue_title_textures();

// Swizzled 3D and array title textures with no console layout here (make_title_texture copies them as linear): each
// capture writes their bytes as the first fill read them (the title releases the pages later: sp288 faulted reading
// them at the capture), raw_title_<va>_<w>x<h>x<d>_f<format>_m<mips>_s<swizzle>_<bytes>.bin, for working the layout
// out offline.
struct UnlaidTitle {
    std::uint64_t va, size;
    D3D12_RESOURCE_DESC desc;
    std::uint32_t swizzle;
    std::shared_ptr<const std::vector<std::uint8_t>> bytes;  // from the first fill
};
extern std::mutex g_unlaid_mutex;
extern std::vector<UnlaidTitle> g_unlaid_titles;
void note_unlaid_title_bytes(std::uint64_t va, const std::uint8_t* bytes, std::uint64_t size);
void diag_after_present();
const std::vector<std::string>& capture_only_parts();
void capture_watch_add(std::uint64_t va, std::uint64_t bytes);
bool diag_snapshot_buffer(Probe* self, ID3D12GraphicsCommandList* l, ID3D12Resource* buffer, std::uint64_t offset,
                          std::uint64_t bytes, const std::string& name, const char* when);
void diag_snapshot_targets(Probe* self, ID3D12GraphicsCommandList* l);
void diag_snapshot_draw(Probe* self, ID3D12GraphicsCommandList* l, const char* step = nullptr);
const std::vector<std::string>& snapshot_first_parts();
void snapshot_first(Probe* self, ID3D12GraphicsCommandList* l, const char* step);
void diag_step_inputs(Probe* self, ID3D12GraphicsCommandList* l, unsigned slot);
HRESULT create(const std::uint32_t* desc, REFIID iid, void** out, ID3D12Device* device, void* allocator_word);
}  // namespace list_probe
}  // namespace xsd
}  // namespace rt::d3d12_xs
