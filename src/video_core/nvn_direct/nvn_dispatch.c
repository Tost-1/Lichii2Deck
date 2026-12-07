// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The dispatch boundary between a guest NVN call (its registers) and the front end's
// implementation: one constant offset turns the game's addresses into host pointers into
// Lichii's fastmem arena (object pointers, data pointers, buffer / texture addresses, command
// handles, and the addresses inside the arrays listed in gen_dispatch.py) and turns returned
// host pointers back. Objects and command records stay in place in the game's memory (nxnative's
// model). Values at or past the guest address space are host addresses the front end made itself
// (host-lent command segments, the shared empty recording, virtual pool ranges): they pass both
// ways unchanged.

#include <sys/mman.h>   // (Windows: bananative/shim/win32)
#if defined(__linux__)
#include <errno.h>
#include <unistd.h>   // (Lichii: lseek for nvn_direct_hole_run)
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "hle.h"
#include "nvn_count.h"
#include "nvn_direct.h"
#include "nvn_direct_front.h"
#include "nvn_protos.h"
#include "nvn_obj.h"
#include "nvn_mtl.h"

typedef struct { NVNbufferAddress data; const void* control; uint64_t ext; } shader_data_ext;
typedef struct { NVNmemoryPool* phys; int64_t poff, voff; uint64_t size; int32_t storage_class, pad; } mapping_request;
_Static_assert(sizeof(mapping_request) == 0x28, "NVNmappingRequest");

static uintptr_t g_arena;
static uint64_t g_guest_size;
static nvn_direct_memory g_memory;

static inline uint64_t host_addr(uint64_t a) {
    return a != 0 && a < g_guest_size ? (uint64_t)g_arena + a : a;
}
static inline void* host_ptr(uint64_t a) { return (void*)(uintptr_t)host_addr(a); }
static inline uint64_t guest_addr(uint64_t h) {
    return h >= g_arena && h - g_arena < g_guest_size ? h - g_arena : h;
}
uint64_t nvn_direct_guest_of(uint64_t host) { return guest_addr(host); }
uint64_t nvn_direct_host_of(uint64_t guest) { return host_addr(guest); }
void* nvn_direct_map_view(uint64_t address, uint64_t size, uint64_t* unmapped) {
    *unmapped = 0;
    return g_memory.map_view ? g_memory.map_view(g_memory.context, address, size, unmapped) : NULL;
}
void nvn_direct_unmap_view(void* view, uint64_t size) { g_memory.unmap_view(g_memory.context, view, size); }
int nvn_direct_track_pages(uint64_t address, uint64_t size, int armed) {
    return g_memory.track_pages ? g_memory.track_pages(g_memory.context, address, size, armed) : 1;
}
int nvn_direct_native_image(uint64_t handle, uint64_t* address, uint64_t* size) {
    return g_memory.native_image ? g_memory.native_image(g_memory.context, handle, address, size) : 0;
}
int nvn_direct_backing_file(uint64_t address, uint64_t* offset) {
    if (g_memory.backing_fd < 0 || !g_memory.backing) return -1;
    const uint8_t* const backing = g_memory.backing(g_memory.context, address);
    if (!backing) return -1;
    *offset = (uint64_t)(backing - g_memory.backing_base);
    return g_memory.backing_fd;
}
// (Lichii: SEEK_DATA on the memfd, whose file position nothing else uses: only the call's result is read. Not SEEK_HOLE: from a page
// of data shmem walks every page to the end of the data run, gigabytes of guest memory, under the file's lock: in Ocarina of Time
// that was 16 s of the replay thread's kernel time in its storage checks within 80 s of play. A run of data is the pages that
// follow in the file, up to n, holes after its first page included)
uint64_t nvn_direct_hole_run(uint64_t host, uint64_t n, int* hole) {
    *hole = 0;
    const uint64_t first = 0x1000 - (host & 0xFFF), len0 = first < n ? first : n;
#if defined(__linux__)
    if (host < g_arena || host - g_arena >= g_guest_size) return len0;
    const uint64_t g0 = (host & ~(uint64_t)0xFFF) - g_arena;
    uint64_t off;
    const int fd = nvn_direct_backing_file(g0, &off);
    if (fd < 0) return len0;
    off &= ~(uint64_t)0xFFF;
    const off_t d = lseek(fd, (off_t)off, SEEK_DATA);
    uint64_t end;   // the file's run [off, end) of this kind
    if (d < 0) {
        if (errno != ENXIO) return len0;
        *hole = 1; end = UINT64_MAX;   // (no data from off on)
    } else if ((uint64_t)d > off) {
        *hole = 1; end = (uint64_t)d;
    } else {
        end = UINT64_MAX;
    }
    uint64_t len = len0;
    while (len < n) {   // the next pages while they follow in the file inside the run: page k at len = first + (k - 1) * 4 KiB
        const uint64_t k = 0x1000 + (len - first);
        uint64_t o;
        if (g0 + k >= g_guest_size || nvn_direct_backing_file(g0 + k, &o) != fd || (o & ~(uint64_t)0xFFF) != off + k || off + k >= end) break;
        len += n - len < 0x1000 ? n - len : 0x1000;
    }
    return len;
#else
    (void)host;
    return len0;
#endif
}
#if defined(_WIN32)
// Windows: the range is one of HostMemory's alias regions, and each run of pages that follow each
// other in the backing memory is one view of its section.
void* nvn_direct_alias_reserve(uint64_t size) { return g_memory.alias_reserve(g_memory.context, size); }
void nvn_direct_alias_unmap(void* at, uint64_t size) { g_memory.alias_unmap(g_memory.context, at, size); }
void nvn_direct_alias_release(void* range) { g_memory.alias_release(g_memory.context, range); }
uint64_t nvn_direct_alias_pages(void* to, uint64_t host, uint64_t size) {
    const int guest = host >= g_arena && host - g_arena < g_guest_size && g_memory.backing;
    uint64_t missing = 0;
    g_memory.alias_unmap(g_memory.context, to, size);
    for (uint64_t o = 0, n; o < size; o += n) {
        const uint8_t* const backing = guest ? g_memory.backing(g_memory.context, host - g_arena + o) : NULL;
        n = 0x1000;
        while (backing && o + n < size && g_memory.backing(g_memory.context, host - g_arena + o + n) == backing + n) {
            n += 0x1000;
        }
        if (!backing || !g_memory.alias_map(g_memory.context, (uint8_t*)to + o, (uint64_t)(backing - g_memory.backing_base), n)) {
            missing += n;
        }
    }
    return missing;
}
#else
uint64_t nvn_direct_alias_pages(void* to, uint64_t host, uint64_t size) {
    const int guest = host >= g_arena && host - g_arena < g_guest_size;
    uint64_t missing = 0;
    for (uint64_t o = 0, n; o < size; o += n) {
        uint64_t offset = 0, next = 0;
        const int fd = guest ? nvn_direct_backing_file(host - g_arena + o, &offset) : -1;
        n = 0x1000;
        while (fd >= 0 && o + n < size && nvn_direct_backing_file(host - g_arena + o + n, &next) == fd &&
               next == offset + n) {
            n += 0x1000;
        }
        uint8_t* const at = (uint8_t*)to + o;
        if (fd < 0 || mmap(at, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, offset) ==
                          MAP_FAILED) {
            mmap(at, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
            missing += n;
        }
    }
    return missing;
}
#endif
void* nvn_direct_guest_backing(uint64_t host) {
    if (host < g_arena || host - g_arena >= g_guest_size || !g_memory.backing) return NULL;
    return g_memory.backing(g_memory.context, host - g_arena);
}

void* nvn_direct_writable(uint64_t host) {
    const uint64_t guest = guest_addr(host);
    if (guest >= g_guest_size || !g_memory.backing) return (void*)(uintptr_t)host_addr(host);
    void* const backing = g_memory.backing(g_memory.context, guest);
    return backing ? backing : (void*)(uintptr_t)host_addr(host);
}
int nvn_vpool_page_unmapped(uint64_t a); // hle_nvn.c
const void* nvn_direct_readable(uint64_t host) {
    if (host < g_arena || host - g_arena >= g_guest_size) {
        return nvn_vpool_page_unmapped(host) ? NULL : (const void*)(uintptr_t)host;
    }
    if (!g_memory.backing) return (const void*)(uintptr_t)host;
    return g_memory.backing(g_memory.context, host - g_arena);
}
static inline float F_float(uint64_t v) { uint32_t u = (uint32_t)v; float f; memcpy(&f, &u, 4); return f; }
static inline double F_double(uint64_t v) { double d; memcpy(&d, &v, 8); return d; }
static inline uint64_t R_float(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline uint64_t R_double(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

// Host copies of the arrays a call passes, per thread: at most two arrays per call (gen_dispatch.py
// checks), each copy valid until the thread's next call.
static _Thread_local struct { void* p; size_t cap; } g_scratch[2];
static void* scratch(int k, size_t bytes) {
    if (g_scratch[k].cap < bytes) {
        free(g_scratch[k].p);
        g_scratch[k].cap = bytes < 256 ? 256 : bytes;
        g_scratch[k].p = malloc(g_scratch[k].cap);
    }
    return g_scratch[k].p;
}
static void* xl_pointers(uint64_t a, int n, int k) {
    if (!a || n <= 0) return host_ptr(a);
    const uint64_t* in = host_ptr(a);
    uint64_t* out = scratch(k, sizeof *out * (size_t)n);
    for (int i = 0; i < n; i++) out[i] = host_addr(in[i]);
    return out;
}
static void* xl_handles(uint64_t a, int n, int k) { return xl_pointers(a, n, k); }
static void* xl_buffer_ranges(uint64_t a, int n, int k) {
    if (!a || n <= 0) return host_ptr(a);
    const NVNbufferRange* in = host_ptr(a);
    NVNbufferRange* out = scratch(k, sizeof *out * (size_t)n);
    for (int i = 0; i < n; i++) out[i] = (NVNbufferRange){host_addr(in[i].address), in[i].size};
    return out;
}
static void* xl_shader_data(uint64_t a, int n, int k) {
    if (!a || n <= 0) return host_ptr(a);
    const NVNshaderData* in = host_ptr(a);
    NVNshaderData* out = scratch(k, sizeof *out * (size_t)n);
    for (int i = 0; i < n; i++) out[i] = (NVNshaderData){host_addr(in[i].data), host_ptr((uint64_t)(uintptr_t)in[i].control)};
    return out;
}
static void* xl_shader_data_ext(uint64_t a, int n, int k) {
    if (!a || n <= 0) return host_ptr(a);
    const shader_data_ext* in = host_ptr(a);
    shader_data_ext* out = scratch(k, sizeof *out * (size_t)n);
    for (int i = 0; i < n; i++) out[i] = (shader_data_ext){host_addr(in[i].data), host_ptr((uint64_t)(uintptr_t)in[i].control), in[i].ext};
    return out;
}
static void* xl_mapping_requests(uint64_t a, int n, int k) {
    if (!a || n <= 0) return host_ptr(a);
    const mapping_request* in = host_ptr(a);
    mapping_request* out = scratch(k, sizeof *out * (size_t)n);
    for (int i = 0; i < n; i++) {
        out[i] = in[i];
        out[i].phys = host_ptr((uint64_t)(uintptr_t)in[i].phys);
    }
    return out;
}

// s: the guest's stack at the call (its arguments past x7 / v7), as a host pointer.
typedef uint64_t (*dispatch_fn)(void* fn, const uint64_t* x, const uint64_t* v, const uint64_t* s, uint64_t* v0);
#define D(name, flags, body)                                                                       \
    static uint64_t d_##name(void* fn, const uint64_t* x, const uint64_t* v, const uint64_t* s,   \
                             uint64_t* v0) {                                                       \
        (void)x; (void)v; (void)s; (void)v0;                                                       \
        body                                                                                       \
    }
#include "nvn_dispatch.inc"
#undef D
typedef struct { const char* name; dispatch_fn d; int flags; } dispatch_entry;
#define D(name, flags, body) {#name, d_##name, flags},
static const dispatch_entry g_dispatch[] = {
#include "nvn_dispatch.inc"
};
#undef D

// The front end's slot table (hle_nvn.c)
typedef struct { _Atomic uint64_t cnt; void* fn; } nvn_slot_t;
extern nvn_slot_t nvn_slot[NVN_NFUNC];
extern void* nvn_big_real[NVN_NFUNC];
extern void* nvn_real[NVN_NFUNC];
extern const char* nvn_names[NVN_NFUNC];
void nvn_unimpl_entry(void);
void nvn_prof_entry(void);
void nvn_big_entry(void);
void nvn_nops_register(void);
void* nvn_nop_fn(void);

_Thread_local uint64_t nvn_direct_guest_lr;
static struct { void* fn; const dispatch_entry* d; } g_slot[NVN_NFUNC];
// The empty implementations of names without a prototype (hle_nvn.c g_nops: the shading-rate calls):
// they take no arguments and return nothing.
static uint64_t d_empty(void* fn, const uint64_t* x, const uint64_t* v, const uint64_t* s, uint64_t* v0) {
    (void)x; (void)v; (void)s; (void)v0;
    ((void (*)(void))fn)();
    return 0;
}
static const dispatch_entry g_empty = {"(empty)", d_empty, 0};

// The game's NVN (nvn_direct_init): the front end and the replay choose NVN2's behaviour by
// dm_sdk_ounce and NVN1's API version by dm_sdk_major (upstream's loader.c reads both from the sdk).
static int g_switch2, g_sdk_major;
int dm_sdk_ounce(void) { return g_switch2; }
int dm_sdk_major(void) { return g_sdk_major; }

void nvn_direct_init(uint8_t* arena, uint64_t guest_size, const nvn_direct_memory* memory,
                     int switch2, int sdk_major) {
    g_arena = (uintptr_t)arena;
    g_guest_size = guest_size;
    g_memory = *memory;
    g_switch2 = switch2 != 0;
    g_sdk_major = sdk_major;
    nvn_nops_register();
    for (int i = 0; i < NVN_NFUNC; i++) {
        void* fn = nvn_slot[i].fn;
        if (fn == (void*)nvn_prof_entry) fn = nvn_real[i];
        if (fn == (void*)nvn_big_entry) fn = nvn_big_real[i];
        if (fn == (void*)nvn_unimpl_entry) fn = NULL;
        for (size_t k = 0; fn && k < sizeof g_dispatch / sizeof *g_dispatch; k++)
            if (!strcmp(g_dispatch[k].name, nvn_names[i])) g_slot[i].d = &g_dispatch[k];
        // Without a dispatch entry: an empty implementation, or a name the hook answers itself
        // (nvnBootstrapLoader, nvnDeviceGetProcAddress: gen_dispatch.py HOOK_OWN).
        if (fn && !g_slot[i].d && fn == nvn_nop_fn()) g_slot[i].d = &g_empty;
        g_slot[i].fn = g_slot[i].d ? fn : NULL;
    }
}

int nvn_direct_name_count(void) { return NVN_NFUNC; }
const char* nvn_direct_name(int slot) { return nvn_names[slot]; }
int nvn_direct_implemented(int slot) { return g_slot[slot].fn != NULL; }
int nvn_direct_float_args(int slot) {
    return g_slot[slot].d && (g_slot[slot].d->flags & (NVN_DISPATCH_FLOAT_ARGS | NVN_DISPATCH_FLOAT_RETURN));
}

void dm_log(const char *file, int line, const char *func, const char *fmt, ...);
int nvn_direct_call_blocks(int slot, const uint64_t x[8]) {
    const char* const name = nvn_direct_name(slot);
    if (!strcmp(name, "nvnSyncWait")) {
        const sync_t* const s = host_ptr(x[0]);
        { static int lg = -1; static unsigned n; if (lg < 0) { const char* e = getenv("FRITCHII_NVN_SYNC_TRACE"); lg = e && *e == '1'; }
          uint64_t vka_done(void), vka_fence_last(void);
          if (lg && n++ % 120 == 0) dm_log(__FILE__, __LINE__, __func__, "[nvn] SyncWait: sync %p fenced %u fence %llu; done %llu, last reserved %llu, timeout %llu", (const void*)s, s->fenced,
                                                       (unsigned long long)s->fence, (unsigned long long)vka_done(), (unsigned long long)vka_fence_last(), (unsigned long long)x[1]); }
        return s->fenced && !(s->fenced == 2 ? mtl_wait_acq : mtl_wait)(s->fence, 0);   // (one not fenced yet answers at once: hle_nvn.c)
    }
    if (!strcmp(name, "nvnQueueFinish")) return !mtl_wait(((const queue_t*)host_ptr(x[0]))->last_fence, 0);
    // FRITCHII_NVN_SYNC_SUBMIT=1 (test): a frame's first submit waits until the GPU is done with the frame before it (its present's fence)
    if (!strcmp(name, "nvnQueueSubmitCommands")) {
        static int on = -1; if (on < 0) { const char* e = getenv("FRITCHII_NVN_SYNC_SUBMIT"); on = e && *e == '1'; }
        if (!on) return 0;
        extern uint64_t nvn_window_last_present_fence(void); extern uint64_t nvn_window_presents(void);
        static uint64_t seen; const uint64_t pr = nvn_window_presents(), f = nvn_window_last_present_fence();
        if (pr == seen) return 0;
        if (f && !mtl_wait_acq(f, 0)) return 1;
        seen = pr; return 0;
    }
    // The image the acquire hands out next (nvn_window.c), until Lichii's composite of it is done on the GPU
    if (!strcmp(name, "nvnWindowAcquireTexture") || !strcmp(name, "nvnQueueAcquireTexture")) {
        const win_t* const w = host_ptr(x[name[3] == 'W' ? 0 : 1]);
        const NVNtexture* const t = w->ntex ? w->tex[w->next % w->ntex] : NULL;
        if (t && nvn_direct_present_composite_pending(((const tex_t*)t)->serial)) return 1;
        // Fritchii (upstream PR #2369): and until the GPU is done with the frame that last presented that texture, as the driver's acquire. Answered at once,
        // the game ran frames ahead of the replay's GPU without bound and rewrote the per-frame data of frames still to be drawn (its rings go by the window's
        // textures): Ocarina of Time's foliage mesh draw then drew from overwritten instance data, now and then long enough for a device loss.
        // FRITCHII_NVN_ACQUIRE_WAIT=0: no wait
        static int on = -1; if (on < 0) { const char* e = getenv("FRITCHII_NVN_ACQUIRE_WAIT"); on = !e || *e != '0'; }
        if (!on || w->ntex <= 0) return 0;
        const uint64_t f = w->pfence[w->next % w->ntex];
        return f && !mtl_wait_acq(f, 0);
    }
    // A texture the GPU wrote is read back once everything submitted is done (the game waited for its own work; the replay may still be behind it)
    if (!strcmp(name, "nvnTextureReadTexels") || !strcmp(name, "nvnTextureReadTexelsStrided"))
        return mtl_tex_gpu_owned(((const tex_t*)host_ptr(x[0]))->serial) && !mtl_wait_acq(mtl_last_fence(), 0);
    return 0;
}
static _Thread_local struct { int owed; nvn_direct_guest_call call; } g_guest_call;
void nvn_direct_guest_call_owe(uint64_t function, uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3) {
    if (g_guest_call.owed) return;
    g_guest_call.owed = 1;
    g_guest_call.call = (nvn_direct_guest_call){function, {x0, x1, x2, x3}};
}
int nvn_direct_guest_call_take(nvn_direct_guest_call* call) {
    if (!g_guest_call.owed) return 0;
    g_guest_call.owed = 0;
    *call = g_guest_call.call;
    return 1;
}
uint64_t nvn_direct_call(int slot, const uint64_t x[8], const uint64_t v[8], uint64_t sp, uint64_t lr, uint64_t* v0) {
    nvn_direct_guest_lr = lr;
    return g_slot[slot].d->d(g_slot[slot].fn, x, v, (const uint64_t*)host_ptr(sp), v0);
}

// nvnDeviceGetInteger: the game's own NVN2 driver's answers, as Lichii captured them or read the
// constants among them from its code (hle_nvn.c asks dm_sdk_nvn2_item before its table).
enum { DEVICE_ITEMS = 0x100 };
static int g_item_known[DEVICE_ITEMS], g_item_value[DEVICE_ITEMS];
void nvn_direct_set_device_integer(unsigned item, int value) {
    if (item >= DEVICE_ITEMS) return;
    g_item_value[item] = value;
    g_item_known[item] = 1;
}
int dm_sdk_nvn2_item(unsigned item, int* out) {
    if (item >= DEVICE_ITEMS || !g_item_known[item]) return 0;
    *out = g_item_value[item];
    return 1;
}
