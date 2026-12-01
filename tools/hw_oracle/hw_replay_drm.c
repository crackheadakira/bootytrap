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
 *   pages.bin  the pages' contents before the dispatch, 64 KiB each
 * It writes pages_out.bin, the same pages after the dispatch. Exit 0 ok, 2 usage or job error, 3 failure (a dispatch
 * that does not finish within five seconds is one: the kernel driver then resets the GPU), 77 no usable device.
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
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define PACKET3(op, n) ((3u << 30) | (((op) & 0xFF) << 8) | ((n) & 0x3FFF) << 16)
#define PACKET3_COMPUTE(op, n) (PACKET3(op, n) | (1 << 1))
#define PACKET3_DISPATCH_DIRECT 0x15
#define PACKET3_SET_SH_REG 0x76
#define PACKET3_SET_UCONFIG_REG 0x79
#define PACKET3_SET_SH_REG_INDEX 0x9B

#define PAGE 65536u
#define MAX_PAGES 65536u

struct buffer {
    amdgpu_bo_handle bo;
    amdgpu_va_handle va;
    uint64_t address;
    void *cpu;
    uint64_t size;
};

/* `at` 0: anywhere in the high half; else exactly there */
static int allocate(amdgpu_device_handle dev, struct buffer *b, uint64_t size, unsigned heap, uint64_t at) {
    struct amdgpu_bo_alloc_request request = {0};
    size = (size + 4095u) & ~(uint64_t)4095u;
    request.alloc_size = size;
    request.phys_alignment = 4096;
    request.preferred_heap = heap;
    b->size = size;
    if (amdgpu_bo_alloc(dev, &request, &b->bo)) return -1;
    if (amdgpu_va_range_alloc(dev, amdgpu_gpu_va_range_general, size, at ? PAGE : 4096, at, &b->address, &b->va,
                              at ? 0 : AMDGPU_VA_RANGE_HIGH))
        return -1;
    if (at && b->address != at) return -1;
    if (amdgpu_bo_va_op_raw(dev, b->bo, 0, size, b->address,
                            AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE | AMDGPU_VM_PAGE_EXECUTABLE,
                            AMDGPU_VA_OP_MAP))
        return -1;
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
    p[i++] = PACKET3_COMPUTE(PACKET3_DISPATCH_DIRECT, 3);
    p[i++] = groups[0];
    p[i++] = groups[1];
    p[i++] = groups[2];
    p[i++] = 1u | (wave == 32 ? 1u << 15 : 0);
    while (i & 7) p[i++] = 0xffff1000;

    struct amdgpu_cs_ib_info ib = {0};
    ib.ib_mc_address = cmd.address;
    ib.size = (uint32_t)i;
    struct amdgpu_cs_request request = {0};
    request.ip_type = AMDGPU_HW_IP_COMPUTE;
    request.resources = list;
    request.number_of_ibs = 1;
    request.ibs = &ib;
    if (amdgpu_cs_submit(context, 0, &request, 1)) { fprintf(stderr, "amdgpu_cs_submit failed\n"); return 3; }
    struct amdgpu_cs_fence fence = {0};
    fence.context = context;
    fence.ip_type = AMDGPU_HW_IP_COMPUTE;
    fence.fence = request.seq_no;
    uint32_t expired = 0;
    const int waited = amdgpu_cs_query_fence_status(&fence, 5000000000ull, 0, &expired);
    if (waited || !expired) {
        fprintf(stderr, "the dispatch did not finish within 5 s (wait returned %d): the kernel driver will reset the GPU\n",
                waited);
        return 3;
    }

    snprintf(path, sizeof path, "%s/pages_out.bin", argv[1]);
    FILE *out = fopen(path, "wb");
    if (!out) { perror(path); return 3; }
    for (unsigned k = 0; k < npages; k++) fwrite((char *)runs[run_of[k]].cpu + run_offset[k], 1, PAGE, out);
    fclose(out);
    printf("ok %u pages in %u runs\n", npages, nruns);
    amdgpu_bo_list_destroy(list);
    amdgpu_cs_ctx_free(context);
    amdgpu_device_deinitialize(dev);
    close(fd);
    return 0;
}
