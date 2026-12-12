/* Replays one recorded compute dispatch of the game's own RDNA2 code on an RDNA2 GPU, as the console ran it: the
 * memory it touches mapped at the console's virtual addresses, the console's user SGPRs, register setup and
 * group counts. The reference the translated SPIR-V is compared against (rdna2spirv's `rdc_frame replay --oracle`).
 *
 *   hw_replay_drm <job dir> <render node>
 *
 * The job directory holds:
 *   code.bin   the program as the game uploads it (the FSPX kind-6 entry or the FSSM code), entered at its first byte
 *   job.txt    lines  rsrc1 <hex> | rsrc2 <hex> | threads <x> <y> <z> | groups <x> <y> <z> | wave <32|64>
 *                     | sgprs <hex> ... (user SGPRs s0.., as many as RSRC2's USER_SGPR field)
 *                     | page <console VA hex>   (one per 64 KiB page, in the order of pages.bin)
 *                     | prt <lo hex> <hi hex>   (optional, up to 8: every gap in [lo, hi) between the mapped pages becomes
 *                       a PRT mapping, reads 0 and writes dropped, so a stray access cannot fault: on RDNA2 a fault
 *                       stalls the wave, the ring times out, and a failed ring reset ends in a full GPU reset. An
 *                       address with bit 47 set is taken as the 48-bit form of the high half)
 *   pages.bin  the pages' contents before the dispatch, 64 KiB each
 * It writes pages_out.bin, the same pages after the dispatch. Exit 0 ok, 2 usage or job error, 3 failure (a dispatch
 * that does not finish before the fence timeout is one; the kernel driver may reset sooner on a fault), 77 no usable device.
 * Its last line gives the dispatch's GPU time twice, from a second submit of the same IB: gpu_us from GPU timestamps
 * around the dispatch, submit_us from submit to fence (with the kernel's submit and the wait).
 *
 * The command stream is hw_oracle_drm.c's (libdrm's gfx10 compute dispatch test), with the job's registers, user
 * data and group counts. The pages are mapped at their own addresses; the code and the command buffers go to the
 * high half of the address space so they cannot overlap a console address. The shader gets no scratch.
 *
 * Build: gcc -O1 hw_replay_drm.c -o hw_replay_drm $(pkg-config --cflags --libs libdrm_amdgpu)
 */
#include <amdgpu.h>
#include <amdgpu_drm.h>

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define PACKET3(op, n) ((3u << 30) | (((op) & 0xFF) << 8) | ((n) & 0x3FFF) << 16)
#define PACKET3_COMPUTE(op, n) (PACKET3(op, n) | (1 << 1))
#define PACKET3_DISPATCH_DIRECT 0x15
#define PACKET3_SET_SH_REG 0x76
#define PACKET3_SET_UCONFIG_REG 0x79
#define PACKET3_SET_SH_REG_INDEX 0x9B
#define PACKET3_COPY_DATA 0x40
#define PACKET3_RELEASE_MEM 0x49
/* the two GPU timestamps around the dispatch, in the command buffer's tail (the IB itself stays far below) */
#define STAMPS_AT 3584u

#define PAGE 65536u
#define MAX_PAGES 65536u
#define MAX_ALIASES (MAX_PAGES * 2u)

struct buffer {
    amdgpu_bo_handle bo;
    amdgpu_va_handle va;
    uint64_t address;
    void *cpu;
    uint64_t size;
};

struct page_alias {
    unsigned page;
    uint64_t address;
};

/* libdrm's device-wide allocator reserves part of the high VA range for PRT. Console VAs can live in that range,
 * so use a separate allocator for this replay context and reserve collisions across all of our BOs ourselves. */
static amdgpu_va_manager_handle replay_va;

/* a 48-bit VA with bit 47 set in the 64-bit form the kernel and libdrm take */
static uint64_t canonical(uint64_t va) {
    return (va & (1ull << 47)) ? (va | 0xffff000000000000ull) : va;
}

/* `at` 0: anywhere in the high half; else exactly there */
static int allocate(amdgpu_device_handle dev, struct buffer *b, uint64_t size, unsigned heap, uint64_t at) {
    struct amdgpu_bo_alloc_request request = {0};
    size = (size + 4095u) & ~(uint64_t)4095u;
    request.alloc_size = size;
    request.phys_alignment = 4096;
    request.preferred_heap = heap;
    b->size = size;
    /* Console descriptors carry 48-bit VAs. libdrm's VA allocator needs the canonical 64-bit form when bit 47 is set. */
    const uint64_t map_at = (at & (1ull << 47)) ? (at | 0xffff000000000000ull) : at;
    if (amdgpu_bo_alloc(dev, &request, &b->bo)) return -1;
    const uint64_t va_flags = (!at || (map_at >> 48) == 0xffff) ? AMDGPU_VA_RANGE_HIGH : 0;
    int va_status = amdgpu_va_range_alloc2(replay_va, amdgpu_gpu_va_range_general, size, at ? PAGE : 4096, map_at,
                                           &b->address, &b->va, va_flags);
    if (va_status) {
        if (getenv("RDC_ORACLE_DEBUG"))
            fprintf(stderr, "VA allocation at %#llx (%#llx bytes) failed: %d\n",
                    (unsigned long long)map_at, (unsigned long long)size, va_status);
        return -1;
    }
    if (at && b->address != map_at) {
        if (getenv("RDC_ORACLE_DEBUG"))
            fprintf(stderr, "VA allocation returned %#llx for requested %#llx\n",
                    (unsigned long long)b->address, (unsigned long long)map_at);
        return -1;
    }
    int map_status = amdgpu_bo_va_op_raw(dev, b->bo, 0, size, b->address,
                                         AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE,
                                         AMDGPU_VA_OP_MAP);
    if (map_status) {
        if (getenv("RDC_ORACLE_DEBUG"))
            fprintf(stderr, "VA map at %#llx (%#llx bytes) failed: %d\n",
                    (unsigned long long)b->address, (unsigned long long)size, map_status);
        return -1;
    }
    return amdgpu_bo_cpu_map(b->bo, &b->cpu);
}

static void *slurp(const char *path, long *bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    *bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = malloc((size_t)*bytes + 1);
    if (p && fread(p, 1, (size_t)*bytes, f) != (size_t)*bytes) { free(p); p = NULL; }
    fclose(f);
    return p;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: hw_replay_drm <job dir> /dev/dri/renderD<n>\n");
        return 2;
    }
    char path[4096];
    uint32_t rsrc1 = 0, rsrc2 = 0, sgprs[32] = {0};
    unsigned threads[3] = {1, 1, 1}, groups[3] = {1, 1, 1}, wave = 64, nsgprs = 0, npages = 0;
    static uint64_t page_va[MAX_PAGES];
    static struct page_alias aliases[MAX_ALIASES];
    unsigned naliases = 0;
    /* PRT windows, canonical addresses */
    uint64_t prt_lo[8], prt_hi[8];
    unsigned nwindows = 0;
    snprintf(path, sizeof path, "%s/job.txt", argv[1]);
    FILE *job = fopen(path, "r");
    if (!job) { perror(path); return 2; }
    char line[8192];
    while (fgets(line, sizeof line, job)) {
        char *rest;
        if (!strncmp(line, "rsrc1 ", 6)) rsrc1 = (uint32_t)strtoul(line + 6, NULL, 16);
        else if (!strncmp(line, "rsrc2 ", 6)) rsrc2 = (uint32_t)strtoul(line + 6, NULL, 16);
        else if (!strncmp(line, "wave ", 5)) wave = (unsigned)strtoul(line + 5, NULL, 10);
        else if (!strncmp(line, "threads ", 8) || !strncmp(line, "groups ", 7)) {
            unsigned *dst = line[0] == 't' ? threads : groups;
            rest = strchr(line, ' ');
            for (int k = 0; k < 3; k++) dst[k] = (unsigned)strtoul(rest, &rest, 10);
        } else if (!strncmp(line, "sgprs", 5)) {
            rest = line + 5;
            while (nsgprs < 32) {
                char *end;
                unsigned long v = strtoul(rest, &end, 16);
                if (end == rest) break;
                sgprs[nsgprs++] = (uint32_t)v;
                rest = end;
            }
        } else if (!strncmp(line, "page ", 5)) {
            if (npages >= MAX_PAGES) { fprintf(stderr, "too many pages\n"); return 2; }
            page_va[npages++] = strtoull(line + 5, NULL, 16);
        } else if (!strncmp(line, "prt ", 4)) {
            char *end;
            if (nwindows >= 8) { fprintf(stderr, "too many prt windows\n"); return 2; }
            prt_lo[nwindows] = canonical(strtoull(line + 4, &end, 16));
            prt_hi[nwindows] = canonical(strtoull(end, NULL, 16));
            /* a window ends at most at the top of its half: never across the hole */
            if (prt_hi[nwindows] <= prt_lo[nwindows] || (prt_lo[nwindows] >> 63) != ((prt_hi[nwindows] - 1) >> 63)) {
                fprintf(stderr, "invalid prt window\n");
                return 2;
            }
            nwindows++;
        } else if (!strncmp(line, "alias ", 6)) {
            if (naliases >= MAX_ALIASES) { fprintf(stderr, "too many page aliases\n"); return 2; }
            char *end;
            unsigned long page = strtoul(line + 6, &end, 10);
            if (end == line + 6 || page >= MAX_PAGES) { fprintf(stderr, "invalid page alias\n"); return 2; }
            aliases[naliases].page = (unsigned)page;
            aliases[naliases++].address = strtoull(end, NULL, 16);
        }
    }
    fclose(job);
    const unsigned user = (rsrc2 >> 1) & 31;
    if (user > nsgprs || (wave != 32 && wave != 64) || !npages) {
        fprintf(stderr, "job: %u user SGPRs wanted, %u given; wave %u; %u pages\n", user, nsgprs, wave, npages);
        return 2;
    }

    const int fd = open(argv[2], O_RDWR);
    if (fd < 0) { perror(argv[2]); return 77; }
    uint32_t major = 0, minor = 0;
    amdgpu_device_handle dev;
    if (amdgpu_device_initialize(fd, &major, &minor, &dev)) { fprintf(stderr, "not an amdgpu device\n"); return 77; }
    struct drm_amdgpu_info_hw_ip ip = {0};
    if (amdgpu_query_hw_ip_info(dev, AMDGPU_HW_IP_COMPUTE, 0, &ip) || ip.hw_ip_version_major != 10) {
        fprintf(stderr, "only compute engine version 10 (RDNA1/RDNA2) is supported\n");
        return 77;
    }

    struct drm_amdgpu_info_device dev_info = {0};
    if (amdgpu_query_info(dev, AMDGPU_INFO_DEV_INFO, sizeof dev_info, &dev_info)) {
        fprintf(stderr, "cannot query GPU VA ranges\n");
        return 77;
    }
    replay_va = amdgpu_va_manager_alloc();
    if (!replay_va) {
        fprintf(stderr, "cannot create replay VA manager\n");
        return 3;
    }
    /* No PRT reservation: the capture's exact console addresses are the replay's fixed mappings. */
    amdgpu_va_manager_init(replay_va, dev_info.virtual_address_offset, dev_info.virtual_address_max,
                           dev_info.high_va_offset, dev_info.high_va_max, dev_info.virtual_address_alignment);

    long code_bytes = 0, page_bytes = 0;
    snprintf(path, sizeof path, "%s/code.bin", argv[1]);
    void *code_data = slurp(path, &code_bytes);
    snprintf(path, sizeof path, "%s/pages.bin", argv[1]);
    char *page_data = slurp(path, &page_bytes);
    if (!code_data || !page_data || page_bytes != (long)npages * PAGE) {
        fprintf(stderr, "code.bin or pages.bin missing, or pages.bin is not %u pages\n", npages);
        return 2;
    }

    amdgpu_context_handle context;
    struct buffer cmd = {0}, code = {0};
    if (amdgpu_cs_ctx_create(dev, &context) ||
        allocate(dev, &code, (uint64_t)code_bytes + 4096, AMDGPU_GEM_DOMAIN_VRAM, 0) ||
        allocate(dev, &cmd, 4096, AMDGPU_GEM_DOMAIN_GTT, 0)) {
        fprintf(stderr, "context, code or command buffer creation failed\n");
        return 3;
    }
    if (getenv("RDC_ORACLE_DEBUG"))
        fprintf(stderr, "allocated code VA %#llx (%#llx bytes), command VA %#llx (%#llx bytes)\n",
                (unsigned long long)code.address, (unsigned long long)code.size,
                (unsigned long long)cmd.address, (unsigned long long)cmd.size);
    memset(code.cpu, 0, code.size);
    memcpy(code.cpu, code_data, (size_t)code_bytes);

    /* the pages, contiguous runs as one buffer each */
    struct buffer *runs = calloc(npages, sizeof *runs);
    unsigned *run_of = calloc(npages, sizeof *run_of);
    uint64_t *run_offset = calloc(npages, sizeof *run_offset);
    unsigned nruns = 0;
    for (unsigned i = 0; i < npages;) {
        unsigned j = i + 1;
        while (j < npages && page_va[j] == page_va[j - 1] + PAGE) j++;
        if (page_va[i] % PAGE) { fprintf(stderr, "page %#llx is not 64 KiB aligned\n", (unsigned long long)page_va[i]); return 2; }
        if (allocate(dev, &runs[nruns], (uint64_t)(j - i) * PAGE, AMDGPU_GEM_DOMAIN_VRAM, page_va[i])) {
            fprintf(stderr, "cannot map %u pages at console VA %#llx\n", j - i, (unsigned long long)page_va[i]);
            return 3;
        }
        for (unsigned k = i; k < j; k++) {
            run_of[k] = nruns;
            run_offset[k] = (uint64_t)(k - i) * PAGE;
            memcpy((char *)runs[nruns].cpu + run_offset[k], page_data + (size_t)k * PAGE, PAGE);
        }
        nruns++;
        i = j;
    }
    /* Some console descriptors address resources through the bit-46-cleared PRT alias. Map both
     * raw 48-bit aliases to the same BO page as the heap-relative address, so writes stay coherent. */
    for (unsigned i = 0; i < naliases; i++) {
        const unsigned k = aliases[i].page;
        if (k >= npages || aliases[i].address % PAGE) { fprintf(stderr, "invalid alias page\n"); return 2; }
        const uint64_t alias = (aliases[i].address & (1ull << 47))
            ? aliases[i].address | 0xffff000000000000ull : aliases[i].address;
        uint64_t allocated = 0;
        amdgpu_va_handle va = NULL;
        const uint64_t flags = (alias >> 48) == 0xffff ? AMDGPU_VA_RANGE_HIGH : 0;
        if (amdgpu_va_range_alloc2(replay_va, amdgpu_gpu_va_range_general, PAGE, PAGE, alias,
                                   &allocated, &va, flags) || allocated != alias) {
            fprintf(stderr, "cannot reserve page alias %#llx\n", (unsigned long long)alias);
            return 3;
        }
        const int status = amdgpu_bo_va_op_raw(dev, runs[run_of[k]].bo, run_offset[k], PAGE, allocated,
                    AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE, AMDGPU_VA_OP_MAP);
        if (status) {
            fprintf(stderr, "cannot map page alias %#llx: %d\n", (unsigned long long)alias, status);
            return 3;
        }
    }
    /* the gaps in each PRT window: PRT, no memory behind them. Everything already mapped is taken, in canonical form:
     * the capture pages, their descriptor aliases, and the code and command buffers (somewhere in the high half) */
    unsigned nprt = 0;
    if (nwindows) {
        const unsigned cap = nruns + naliases + 2;
        uint64_t *taken = calloc((size_t)cap, 2 * sizeof *taken);
        unsigned nt = 0;
        for (unsigned k = 0; k < nruns; k++) taken[2 * nt] = runs[k].address, taken[2 * nt++ + 1] = runs[k].address + runs[k].size;
        for (unsigned k = 0; k < naliases; k++) {
            const uint64_t a = canonical(aliases[k].address);
            taken[2 * nt] = a, taken[2 * nt++ + 1] = a + PAGE;
        }
        taken[2 * nt] = code.address, taken[2 * nt++ + 1] = code.address + code.size;
        taken[2 * nt] = cmd.address, taken[2 * nt++ + 1] = cmd.address + cmd.size;
        /* sorted by start */
        for (unsigned a = 1; a < nt; a++)
            for (unsigned b = a; b > 0 && taken[2 * b] < taken[2 * (b - 1)]; b--) {
                uint64_t t0 = taken[2 * b], t1 = taken[2 * b + 1];
                taken[2 * b] = taken[2 * (b - 1)], taken[2 * b + 1] = taken[2 * (b - 1) + 1];
                taken[2 * (b - 1)] = t0, taken[2 * (b - 1) + 1] = t1;
            }
        for (unsigned w = 0; w < nwindows; w++) {
            /* inside the VA range the kernel gives its half */
            const int high = prt_lo[w] >> 63;
            const uint64_t min = high ? dev_info.high_va_offset : dev_info.virtual_address_offset;
            const uint64_t max = high ? dev_info.high_va_max : dev_info.virtual_address_max;
            const uint64_t from = prt_lo[w] > min ? prt_lo[w] : min, to = prt_hi[w] < max ? prt_hi[w] : max;
            if (to <= from) continue;
            const uint64_t lo = (from + PAGE - 1) & ~(uint64_t)(PAGE - 1), hi = to & ~(uint64_t)(PAGE - 1);
            uint64_t at = lo;
            for (unsigned k = 0; k <= nt && at < hi; k++) {
                if (k < nt && taken[2 * k + 1] <= at) continue;
                uint64_t end = k < nt ? (taken[2 * k] < hi ? taken[2 * k] : hi) : hi;
                /* libdrm keeps separate VA managers below and above 4 GiB: no reservation crosses the boundary */
                const uint64_t four_gib = 1ull << 32;
                int split = 0;
                if (at < four_gib && end > four_gib) {
                    end = four_gib;
                    split = 1;
                }
                if (end > at) {
                    /* straight to the kernel, in pieces of at most 256 MiB: libdrm's allocator only tracks its own VAs */
                    for (uint64_t p = at; p < end; p += 256ull << 20) {
                        const uint64_t n = end - p < (256ull << 20) ? end - p : (256ull << 20);
                        const int m = amdgpu_bo_va_op_raw(dev, NULL, 0, n, p, AMDGPU_VM_PAGE_PRT, AMDGPU_VA_OP_MAP);
                        if (m) {
                            fprintf(stderr, "cannot map PRT %#llx..%#llx: %d\n", (unsigned long long)p,
                                    (unsigned long long)(p + n), m);
                            return 3;
                        }
                    }
                    nprt++;
                }
                if (split) {  /* the rest of this gap, from 4 GiB, on the next pass */
                    at = end;
                    k--;
                    continue;
                }
                if (k < nt && taken[2 * k + 1] > at) at = taken[2 * k + 1];
            }
        }
        free(taken);
    }
    if (getenv("RDC_ORACLE_MAP_DRY")) {
        printf("mapped %u capture pages, %u coherent descriptor aliases and %u PRT gaps; no dispatch submitted\n",
               npages, naliases, nprt);
        return 0;
    }
    if (getenv("RDC_ORACLE_DEBUG")) {
        fprintf(stderr, "code VA %#llx (%#llx bytes), command VA %#llx (%#llx bytes), %u mapped runs\n",
                (unsigned long long)code.address, (unsigned long long)code.size,
                (unsigned long long)cmd.address, (unsigned long long)cmd.size, nruns);
        for (unsigned k = 0; k < nruns; k++)
            fprintf(stderr, "  mapped %#llx..%#llx (%#llx bytes)\n",
                    (unsigned long long)runs[k].address,
                    (unsigned long long)(runs[k].address + runs[k].size),
                    (unsigned long long)runs[k].size);
    }
    amdgpu_bo_handle *resources = calloc(nruns + 2, sizeof *resources);
    for (unsigned r = 0; r < nruns; r++) resources[r] = runs[r].bo;
    resources[nruns] = code.bo;
    resources[nruns + 1] = cmd.bo;
    amdgpu_bo_list_handle list;
    if (amdgpu_bo_list_create(dev, nruns + 2, resources, NULL, &list)) { fprintf(stderr, "bo list creation failed\n"); return 3; }

    uint32_t *p = cmd.cpu;
    int i = 0;
    p[i++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 3);
    p[i++] = 0x204; /* COMPUTE_START_X..Z */
    p[i++] = 0;
    p[i++] = 0;
    p[i++] = 0;
    p[i++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 1);
    p[i++] = 0x218; /* COMPUTE_TMPRING_SIZE: no scratch */
    p[i++] = 0;
    p[i++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 1);
    p[i++] = 0x22a;
    p[i++] = 0;
    p[i++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 6);
    p[i++] = 0x222;
    for (int k = 0; k < 6; k++) p[i++] = 0;
    p[i++] = PACKET3(PACKET3_SET_UCONFIG_REG, 1);
    p[i++] = 0x7b;
    p[i++] = 0x20;
    p[i++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG_INDEX, 2);
    p[i++] = 0x30000216;
    p[i++] = 0xffffffff;
    p[i++] = 0xffffffff;
    p[i++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG_INDEX, 2);
    p[i++] = 0x30000219;
    p[i++] = 0xffffffff;
    p[i++] = 0xffffffff;
    p[i++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 2);
    p[i++] = 0x20c; /* COMPUTE_PGM_LO/HI */
    p[i++] = (uint32_t)(code.address >> 8);
    p[i++] = (uint32_t)(code.address >> 40);
    const uint32_t registers[][2] = {
        {0x2e12, rsrc1}, {0x2e13, rsrc2}, {0x2e07, threads[0]}, {0x2e08, threads[1]}, {0x2e09, threads[2]},
    };
    for (unsigned r = 0; r < sizeof registers / sizeof registers[0]; ++r) {
        p[i++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 1);
        p[i++] = registers[r][0] - 0x2c00;
        p[i++] = registers[r][1];
    }
    p[i++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 1);
    p[i++] = 0x228; /* COMPUTE_PGM_RSRC3 */
    p[i++] = 0;
    if (user) {
        p[i++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, user);
        p[i++] = 0x240; /* COMPUTE_USER_DATA_0.. */
        for (unsigned k = 0; k < user; k++) p[i++] = sgprs[k];
    }
    p[i++] = PACKET3_COMPUTE(PACKET3_SET_SH_REG, 1);
    p[i++] = 0x215; /* COMPUTE_RESOURCE_LIMITS */
    p[i++] = 0;
    /* GPU clock before the dispatch (COPY_DATA from the timestamp counter, 64-bit, write confirmed) */
    const uint64_t stamps = cmd.address + STAMPS_AT;
    p[i++] = PACKET3_COMPUTE(PACKET3_COPY_DATA, 4);
    p[i++] = 9u | 5u << 8 | 1u << 16 | 1u << 20;
    p[i++] = 0;
    p[i++] = 0;
    p[i++] = (uint32_t)stamps;
    p[i++] = (uint32_t)(stamps >> 32);
    p[i++] = PACKET3_COMPUTE(PACKET3_DISPATCH_DIRECT, 3);
    p[i++] = groups[0];
    p[i++] = groups[1];
    p[i++] = groups[2];
    p[i++] = 1u | (wave == 32 ? 1u << 15 : 0);
    /* and when it is done: a bottom-of-pipe timestamp (RELEASE_MEM BOTTOM_OF_PIPE_TS, event index 5, 64-bit counter) */
    p[i++] = PACKET3_COMPUTE(PACKET3_RELEASE_MEM, 6);
    p[i++] = 0x28u | 5u << 8;
    p[i++] = 3u << 29;
    p[i++] = (uint32_t)(stamps + 8);
    p[i++] = (uint32_t)((stamps + 8) >> 32);
    p[i++] = 0;
    p[i++] = 0;
    p[i++] = 0;
    if (i * 4 > STAMPS_AT) { fprintf(stderr, "command stream reaches the timestamps\n"); return 3; }
    while (i & 7) p[i++] = 0xffff1000;

    struct amdgpu_cs_ib_info ib = {0};
    ib.ib_mc_address = cmd.address;
    ib.size = (uint32_t)i;
    struct amdgpu_cs_request request = {0};
    request.ip_type = AMDGPU_HW_IP_COMPUTE;
    request.resources = list;
    request.number_of_ibs = 1;
    request.ibs = &ib;
    struct timespec t_submit, t_done;
    clock_gettime(CLOCK_MONOTONIC, &t_submit);
    if (amdgpu_cs_submit(context, 0, &request, 1)) { fprintf(stderr, "amdgpu_cs_submit failed\n"); return 3; }
    struct amdgpu_cs_fence fence = {0};
    fence.context = context;
    fence.ip_type = AMDGPU_HW_IP_COMPUTE;
    fence.fence = request.seq_no;
    uint64_t timeout_ms = 120000;
    const char *timeout_env = getenv("RDC_ORACLE_TIMEOUT_MS");
    if (timeout_env && *timeout_env) {
        char *end = NULL;
        const unsigned long long parsed = strtoull(timeout_env, &end, 10);
        if (end != timeout_env && !*end && parsed > 0 && parsed <= 600000)
            timeout_ms = parsed;
    }
    uint32_t expired = 0;
    const int waited = amdgpu_cs_query_fence_status(&fence, timeout_ms * 1000000ull, 0, &expired);
    clock_gettime(CLOCK_MONOTONIC, &t_done);
    if (waited || !expired) {
        fprintf(stderr, "the dispatch did not finish within %llu ms (wait returned %d)\n",
                (unsigned long long)timeout_ms, waited);
        return 3;
    }

    snprintf(path, sizeof path, "%s/pages_out.bin", argv[1]);
    FILE *out = fopen(path, "wb");
    if (!out) { perror(path); return 3; }
    for (unsigned k = 0; k < npages; k++) fwrite((char *)runs[run_of[k]].cpu + run_offset[k], 1, PAGE, out);
    fclose(out);
    /* The time: the same IB again on the same input (the pages restored; the first submit's kernel work, the page
     * tables of every mapping, is done by then), submit to fence. The dispatch alone is in the IB, so this is its GPU
     * time plus the kernel's submit (tens of us). The first run's results are already written above. */
    double gpu_us = -1, submit_us = -1;
    volatile uint64_t *stamp = (volatile uint64_t *)((char *)cmd.cpu + STAMPS_AT);
    stamp[0] = stamp[1] = 0;
    for (unsigned k = 0; k < npages; k++) memcpy((char *)runs[run_of[k]].cpu + run_offset[k], page_data + (size_t)k * PAGE, PAGE);
    clock_gettime(CLOCK_MONOTONIC, &t_submit);
    if (!amdgpu_cs_submit(context, 0, &request, 1)) {
        fence.fence = request.seq_no;
        expired = 0;
        if (!amdgpu_cs_query_fence_status(&fence, timeout_ms * 1000000ull, 0, &expired) && expired) {
            clock_gettime(CLOCK_MONOTONIC, &t_done);
            submit_us = (double)(t_done.tv_sec - t_submit.tv_sec) * 1e6 + (double)(t_done.tv_nsec - t_submit.tv_nsec) / 1e3;
            /* the counter runs at gpu_counter_freq kHz */
            if (stamp[1] > stamp[0] && stamp[0] && dev_info.gpu_counter_freq)
                gpu_us = (double)(stamp[1] - stamp[0]) * 1000.0 / (double)dev_info.gpu_counter_freq;
        }
    }
    printf("ok %u pages in %u runs gpu_us %.1f submit_us %.1f\n", npages, nruns, gpu_us, submit_us);
    amdgpu_bo_list_destroy(list);
    amdgpu_cs_ctx_free(context);
    amdgpu_va_manager_deinit(replay_va);
    free(replay_va);
    amdgpu_device_deinitialize(dev);
    close(fd);
    return 0;
}
