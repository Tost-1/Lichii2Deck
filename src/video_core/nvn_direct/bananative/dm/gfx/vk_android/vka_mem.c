// From Banana Native (github.com/hugorosario/BananaNative, Android port of github.com/seedds/nxnative by seedds), MIT: see LICENSE in src/video_core/nvn_direct/bananative.
// NVN memory pools as placed Vulkan memory (android/PORTING.md "NVN → Vulkan replay", Guest memory).
// Guest RAM stays anonymous memory, committed when touched. Only what the GPU can reach becomes Vulkan memory: when the GPU is first given an address in a memory pool (mtl_pool_need; see Pools
// below), its pages are swapped for one VkDeviceMemory of the guest type (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED on the Adreno 840) mapped with VK_EXT_map_memory_placed at the pool's
// own address, with the bytes the pages held; finalizing the pool (mtl_pool_del) swaps anonymous memory back in, with the bytes and the protection. Driver memory is committed
// when it is allocated, so placing the whole 9 GiB heap of Donkey Kong Bananza (the earlier design: 1 GiB chunks of every opened region) made the low-memory killer end the game.
// Each placed range is a segment: one VkDeviceMemory, one VkBuffer over it, its device address. A pool is normally one segment; parts of a pool another pool's segment already covers
// are shared (counted), and a pool the driver cannot allocate in one piece is split at maxMemoryAllocationSize. Lookups (vka_addr, vka_addr_run) answer for one segment.
// The swap. A pool's pages may hold data (the game fills storage before it makes the pool) and other threads may touch them meanwhile, so neither copy may lose a write or show
// a reader zeros: placing, the range is made read-only, the new memory is mapped where the driver likes and filled from the range, unmapped, then mapped placed over the range in one
// mmap (readers see the old pages or the new ones, both with the bytes); giving back, the bytes go to fresh anonymous pages elsewhere (zero pages skipped, so they stay uncommitted)
// and those are moved over the range with mremap. A thread that writes during a swap faults, waits in the fault hook (or, for the host's own writes, in the pre-write hook) and retries
// Locks. g_pl (a mutex) is held by whoever changes the segment table: placing (mtl_pool_need, or mtl_pool_add under DM_VK_PLACE_LAZY=0), dropping references (mtl_pool_del, vka_mem_release); one placement at a time.
// g_rw (a reader-writer lock) guards the table against the lookups (vka_addr, vka_addr_run, vka_mem_chunks: the replay thread and the game's NVN calls); its write side is
// taken only for the table's own edits (an insert, a reference count, a removal), never across the work of a placement. A placement's Vulkan allocation, copy, placed map
// and prefault take about 0.7 ms a MiB on the Adreno 840, and they ran under the write lock: every lookup that missed its cache meanwhile waited (DKB's level load places
// pools of 100-500 MiB; the replay thread stood 300-500 ms in one submission, the game waited that long on its GPU fences with 3-4 ms of GPU work, and its render thread
// that long in its own NVN calls). A lookup misses no segment by this: a pool's range is not in the table until its placement ends, and no command can use the pool before
// mtl_pool_need returns. DM_VK_MEM_LOCK_WHOLE=1 holds the write lock across a placement as before (diagnostic A/B)
#if defined(__ANDROID__)
#include "vka.h"
#include "../nvn/nvn_mtl.h"
#include "../nvn/nvn_dirty.h"
#include "vka_place.h"
#include "../../host/dm.h"
#include "nvn_direct_front.h"
#include "../../../../nvn_direct.h"
#include <errno.h>
#include <fcntl.h>
#if !defined(_WIN32)   // Lichii: udmabufs and the placement swap's system calls are Linux's
#include <linux/udmabuf.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#endif
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <stdarg.h>
#include <unistd.h>
#include <time.h>

struct pack;
typedef struct { uintptr_t lo, hi; VkDeviceMemory mem; VkBuffer buf; VkDeviceAddress bda; int refs; VkDeviceSize boff; void *view; int import; struct pack *pack; } seg_t;   // boff: where lo is in buf (0, but for a virtual pool's alias: mtl_pool_alias, and a packed import); view: Lichii's import view (import_seg; NULL for a udmabuf); import: Lichii's import of guest memory; pack: the udmabuf pack it lies in (Packs below)
// Lichii: the table is keyed by the game's addresses (nvn_direct_guest_of), not by the host pointers the front end passes: GPU addresses the game wrote into its own data
// (shader-loaded pointers through raw global memory's table, c0's storage table) are guest addresses, and look the same memory up without a translation. Every entry
// point takes either and keys it (key); a virtual pool's own range (outside the arena) keeps its host address
static inline uintptr_t key(uintptr_t a) { return (uintptr_t)nvn_direct_guest_of(a); }
static seg_t *g_sg; static int g_nsg, g_sgcap;   // sorted by lo, disjoint
// Bumped (under g_rw for writing) whenever a segment comes or goes: the replay's per-thread lookup cache (vka_addr, vka_addr_run) holds while it stands
static _Atomic uint64_t g_sg_gen = 1;
uint64_t vka_mem_gen(void) { return atomic_load_explicit(&g_sg_gen, memory_order_acquire); }   // (vka_draw.c gmem_map: the table is kept while it stands)
static pthread_rwlock_t g_rw = PTHREAD_RWLOCK_INITIALIZER;
static pthread_mutex_t g_pl = PTHREAD_MUTEX_INITIALIZER;   // table changes and placements, one at a time (see Locks above)
static int lock_whole(void) { static int v = -1; if (v < 0) { v = VKA_ENV("DM_VK_MEM_LOCK_WHOLE", 0) != 0; if (v) VLOG("DM_VK_MEM_LOCK_WHOLE=1: placements hold the segment table's write lock (lookups wait for them)"); } return v; }
// Attribution ([longframe], vka_perf.c): time in placements and give-backs (any thread), and lookups that waited for the table's lock (the replay thread's and the others')
static _Atomic uint64_t g_place_ns, g_place_bytes, g_place_n, g_give_ns, g_lkw_rec_ns, g_lkw_oth_ns;
void vka_mem_waits(uint64_t *place_ns, uint64_t *place_bytes, uint64_t *place_n, uint64_t *give_ns, uint64_t *wait_rec_ns, uint64_t *wait_other_ns) {
    *place_ns = atomic_load(&g_place_ns); *place_bytes = atomic_load(&g_place_bytes); *place_n = atomic_load(&g_place_n); *give_ns = atomic_load(&g_give_ns);
    *wait_rec_ns = atomic_load(&g_lkw_rec_ns); *wait_other_ns = atomic_load(&g_lkw_oth_ns);
}
static uint64_t g_placed_bytes, g_placed_peak, g_placed_logged;

static int placed_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_PLACED"); v = !(e && !strcmp(e, "0")); if (!v) VLOG("DM_VK_PLACED=0: memory pools stay anonymous memory (the GPU sees none)"); } return v; }
static uintptr_t pg_align(void) { return V.placed_align > 4096 ? (uintptr_t)V.placed_align : 4096; }

static int sg_find(uintptr_t a) {   // the last segment with lo <= a, or -1; caller holds g_rw
    int lo = 0, hi = g_nsg - 1, hit = -1;
    while (lo <= hi) { int m = (lo + hi) / 2; if (g_sg[m].lo <= a) { hit = m; lo = m + 1; } else hi = m - 1; }
    return hit;
}
static void sg_insert(const seg_t *s) {   // caller holds g_rw for writing
    atomic_fetch_add(&g_sg_gen, 1);
    if (g_nsg == g_sgcap) { g_sgcap = g_sgcap ? g_sgcap * 2 : 64; g_sg = realloc(g_sg, (size_t)g_sgcap * sizeof *g_sg); }
    int i = sg_find(s->lo) + 1; memmove(&g_sg[i + 1], &g_sg[i], (size_t)(g_nsg - i) * sizeof *g_sg); g_sg[i] = *s; g_nsg++;
}

// ---------- Swaps and the threads that meet them ----------
// The range being swapped (lo < hi while one runs) and the last few finished ones with their end times. Read in the fault handler: atomics, clock_gettime and sched_yield only.
// A fault taken during a swap can reach the hook just after the swap ended; a fault in a range that finished less than RECENT_NS ago is retried. The cost of a wrong claim
// (a page another hook owns, a real bad access) is at most RECENT_NS of retrying before that hook or the crash report sees it
enum { NRECENT = 8 };
static const uint64_t RECENT_NS = 50000000ull;
static _Atomic uintptr_t g_sw_lo, g_sw_hi;
static struct { _Atomic uintptr_t lo, hi; _Atomic uint64_t end; } g_recent[NRECENT];
static _Atomic unsigned g_nrecent;
static pthread_mutex_t g_swmu = PTHREAD_MUTEX_INITIALIZER;   // one swap at a time
static uint64_t mono_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
#if !defined(_WIN32)   // Lichii: the placement swap (Linux's mmap, mremap and /proc/self/maps; Lichii's device enables no placed maps, so pools are always imports)
static int in_swap(uintptr_t a, uintptr_t b) { uintptr_t lo = atomic_load(&g_sw_lo), hi = atomic_load(&g_sw_hi); return lo < hi && a < hi && b > lo; }
static _Atomic long g_sw_owner;   // the thread that runs the swap (gettid), 0 when none
// A fault the swap's own thread takes in its range is not a writer to hold back: nothing would end the swap, and the thread (with g_pl, the dirty tracker's hold and the swap's
// lock) would spin here for ever while every other thread that needs them stops too. It goes to the next hook and, unhandled, is a crash with a backtrace
static int swap_fault(void *addr, int is_write, void *uc) {
    (void)is_write; (void)uc; uintptr_t a = (uintptr_t)addr;
    if (in_swap(a, a + 1)) { if (atomic_load(&g_sw_owner) == (long)gettid()) return 0; while (in_swap(a, a + 1)) sched_yield(); return 1; }
    uint64_t t = mono_ns();
    for (int i = 0; i < NRECENT; i++) { uint64_t e = atomic_load(&g_recent[i].end); if (e && t - e < RECENT_NS && a >= atomic_load(&g_recent[i].lo) && a < atomic_load(&g_recent[i].hi)) return 1; }
    return 0;
}
static void swap_prep(void *addr, size_t len) { uintptr_t a = (uintptr_t)addr; if (atomic_load(&g_sw_owner) == (long)gettid()) return; while (len && in_swap(a, a + len)) sched_yield(); }
static uint64_t g_sw_reads;   // g_snap_reads at the swap's start (under g_swmu)
static void swap_nomark_begin(void);
// The swap's hooks go in before nvn_dirty's (hooks run in the order they were registered): mtl_pool_add registers them, and hle_nvn.c tracks a pool only after mtl_pool_add.
// A pool is no longer placed at mtl_pool_add (DM_VK_PLACE_LAZY), so the first swap can come long after the tracker's hooks
static void swap_hooks_once(void) { dm_fault_hook_register(swap_fault); dm_guest_write_prep_register(swap_prep); }
static void swap_hooks(void) { static pthread_once_t o = PTHREAD_ONCE_INIT; pthread_once(&o, swap_hooks_once); }   // (every caller returns after they are in)
static void swap_begin(uintptr_t lo, uintptr_t hi) {
    swap_hooks();
    pthread_mutex_lock(&g_swmu); atomic_store(&g_sw_hi, 0); atomic_store(&g_sw_lo, lo); atomic_store(&g_sw_owner, (long)gettid()); atomic_store(&g_sw_hi, hi);
    swap_nomark_begin();
}
static void swap_nomark_end(uintptr_t lo, uintptr_t hi, int exact);
static void swap_end_ok(int exact) { swap_nomark_end(atomic_load(&g_sw_lo), atomic_load(&g_sw_hi), exact); }
static void swap_end(void) {
    unsigned k = atomic_fetch_add(&g_nrecent, 1) % NRECENT;
    atomic_store(&g_recent[k].end, 0); atomic_store(&g_recent[k].lo, atomic_load(&g_sw_lo)); atomic_store(&g_recent[k].hi, atomic_load(&g_sw_hi)); atomic_store(&g_recent[k].end, mono_ns());
    atomic_store(&g_sw_hi, 0); atomic_store(&g_sw_lo, 0); atomic_store(&g_sw_owner, 0);
    pthread_mutex_unlock(&g_swmu);
}

// The protection of [lo, hi) page by page as /proc/self/maps has it: runs of one protection, -1 for unmapped. 0 = could not read it.
// The text is generated from the first mapping on, and the process has thousands (the dirty tracker's write protections split the pools' mappings): one read took
// 1-5 ms, which was 75 % of all placement time on the phone (2026-11-03, `placed memory: 2048 placements: … protections read 7525 ms (5691 lines … a read)`), and the
// game's loading threads place hundreds of small pools in one go (231 pools of 7.9 MB took 1,281 ms on DKB's StageScene threads while its main thread waited: a 1.7 s
// frame). The kernel's PROCMAP_QUERY ioctl would answer per address, but SELinux refuses it to apps (EACCES).
// So the text is read once into a snapshot of the guest address space's runs, and a read answers from it while no protection in its range changed since. Changes are
// seen where they are made: this library's mmap, munmap, mprotect and mremap (defined below over the system calls, so every caller in the host binds to them) mark the
// 256 KiB blocks (PBLK_SHIFT) they touch with a new generation after the call. A range any of whose blocks changed after the snapshot began is read again (the whole text,
// once). Nothing else maps into the guest block (it is one reservation the kernel never places other mappings in). A swap (place / unplace) is the one exception: its calls
// and the Vulkan driver's placed map (made and taken down by the driver's own mmap, which this library does not see) leave the range with the protections it had, so the swap
// makes them through sw_* (the system calls, unmarked) and marks its range at its end only when the end state may differ from what a snapshot holds (swap_end_ok).
// Hits (answers from a snapshot that was not read again for them) are checked against the text: the first 16, then every 64th; a difference turns the snapshot off for
// the run ([RED], with the range and the first run that differs). DM_VK_MAPS_CACHE=0: the text each time
typedef struct { uintptr_t lo, hi; int prot; } prun;
enum { MAXRUN = 64, MAXRUN_ = MAXRUN, PBLK_SHIFT = 18 };
static _Atomic uint64_t g_pgen = 1;
static _Atomic(_Atomic uint64_t *) g_pblk; static uintptr_t g_pg_lo, g_pg_hi;   // the guest block's generation per 256 KiB block (allocated at the first read)
// Snapshot reads begun and ended (+1 each: odd while one runs)
static _Atomic uint64_t g_snap_reads;
static void prot_mark(uintptr_t a, size_t n) {   // async-signal-safe (the dirty tracker unprotects in its fault handler): atomics only
    uint64_t g = atomic_fetch_add_explicit(&g_pgen, 1, memory_order_acq_rel) + 1;
    _Atomic uint64_t *b = atomic_load_explicit(&g_pblk, memory_order_acquire);
    if (!b || !n) return;
    uintptr_t lo = a > g_pg_lo ? a : g_pg_lo, hi = a + n < g_pg_hi ? a + n : g_pg_hi;
    for (uintptr_t x = lo; x < hi; x = ((x >> PBLK_SHIFT) + 1) << PBLK_SHIFT) {   // the block's generation only rises: a thread that took an older one and stores late must not hide a newer change
        _Atomic uint64_t *e = &b[(x - g_pg_lo) >> PBLK_SHIFT]; uint64_t o = atomic_load_explicit(e, memory_order_relaxed);
        while (o < g && !atomic_compare_exchange_weak_explicit(e, &o, g, memory_order_release, memory_order_relaxed)) {}
    }
}
// The swap's own memory calls (under g_swmu): the system calls without the mark. A failed one (a protection not put back, a range not mapped) sets g_sw_fail, and the swap
// marks its range at its end
static int g_sw_fail;
static long sw_mprotect(uintptr_t a, size_t n, int prot) { long r = syscall(__NR_mprotect, a, n, prot); if (r) g_sw_fail = 1; return r; }
static void *sw_mmap_fixed(uintptr_t a, size_t n) { long r = syscall(__NR_mmap, a, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0); if (r == -1 || r != (long)a) { g_sw_fail = 1; return MAP_FAILED; } return (void *)r; }
static void *sw_mremap_to(void *from, size_t n, uintptr_t to) { long r = syscall(__NR_mremap, from, n, n, MREMAP_MAYMOVE | MREMAP_FIXED, to); if (r == -1) { g_sw_fail = 1; return MAP_FAILED; } return (void *)r; }
static int prot_runs_text(uintptr_t lo, uintptr_t hi, prun *out, int max);
#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif
// Before a swap maps its range again where the driver may have taken it down (unplace; place after a failed placed map): the range is reserved with MAP_FIXED_NOREPLACE,
// which the caller's fixed map then replaces. A free range takes the reservation. An occupied one (EEXIST):
// - freed = the Vulkan memory was freed (unplace): only the driver's reservation may be there, all of the range and PROT_NONE (a driver that keeps the range after an unmap
//   with VK_MEMORY_UNMAP_RESERVE_BIT_EXT). Anything else (a mapping with access, a part unmapped: another thread's mmap(NULL), the driver's or libc's, which this library
//   does not see, given all or part of the hole) is [RED]. The text read costs 1-5 ms, under g_swmu, and a driver that keeps its reservations (Turnip) answers EEXIST
//   on every give-back (some 200 pools at a level's end: up to a second). So the driver is learned (g_resv): when the first RESV_LEARN freed give-backs all find the
//   whole range PROT_NONE, the driver keeps its reservations, no hole can open, and the rest of the run takes the msync shortcut below; a probe that finds the range
//   free (the driver took it down: the Adreno driver), or a [RED] after a free while learning, keeps the text check for the run. Decided once, logged with the reservation's line of the text. The check does not
//   look at the line's name (whether Turnip's reservation is unnamed is not known here; the logged line shows it), so another PROT_NONE mapping filling the whole hole
//   (a scudo or ART reservation) would pass
// - not freed (place's failure path, the remap experiment): the range may still hold the old pages or the driver's map; all of it mapped (msync answers ENOMEM for any
//   unmapped page) is taken as that, a part unmapped is [RED].
// The fixed map then replaces what is there (the guest's range), but not silently. (The window itself stays open, see unplace)
static int maps_line(FILE *f, char *ln, int n, int *err);
static void maps_line_of(uintptr_t a, char *out, int n) {   // the line of the text that holds a, or ""
    out[0] = 0; FILE *f = fopen("/proc/self/maps", "re"); if (!f) return;
    char ln[512]; int err = 0;
    while (maps_line(f, ln, sizeof ln, &err)) { unsigned long x, y; if (sscanf(ln, "%lx-%lx", &x, &y) == 2 && a >= x && a < y) { snprintf(out, (size_t)n, "%s", ln); break; } }
    fclose(f); char *nl = strchr(out, '\n'); if (nl) *nl = 0;
}
enum { RESV_LEARN = 4 };
static int g_resv = -1, g_resv_n;   // the driver after a free: -1 not known yet, 0 takes the range down, 1 keeps its reservation (under g_swmu)
static void sw_hole_check(uintptr_t lo, size_t n, int freed, const char *what) {
    const int freed_in = freed;   // the caller's: the Vulkan memory was freed (freed is cleared below once the driver is known to keep its reservations)
    long r = syscall(__NR_mmap, lo, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (r == (long)lo) {
        if (freed && g_resv < 0) { g_resv = 0; VLOG("placed memory: the driver's vkFreeMemory takes a pool's range down: each give-back checks the range against the text when it finds it occupied"); }
        return;
    }
    if (r != -1) { syscall(__NR_munmap, r, n); return; }   // a kernel before 4.17 took the flag as a hint
    if (freed && g_resv == 1) freed = 0;   // the driver keeps its reservations: no hole after a free
    if (errno != EEXIST || (!freed && !msync((void *)lo, n, MS_ASYNC))) return;
    prun pr[MAXRUN]; int k = prot_runs_text(lo, lo + n, pr, MAXRUN), i = 0;
    while (i < k && pr[i].prot == (freed ? PROT_NONE : pr[i].prot) && pr[i].prot >= 0) i++;   // the first piece that is not the expected mapping
    if (k && i == k) {
        if (freed && g_resv < 0 && k == 1 && ++g_resv_n >= RESV_LEARN) {
            char ln[512]; maps_line_of(lo, ln, sizeof ln); g_resv = 1;
            VLOG("placed memory: the driver keeps a pool's range reserved after vkFreeMemory (%d give-backs; its line: %s): no hole can open, the range is no longer checked against the text", RESV_LEARN, ln);
        }
        return;
    }
    g_sw_fail = 1;
    // An intruder after a free, seen while still learning the driver: the run keeps the text check (a later run of whole-range reservations must not turn it off).
    // Only a give-back after vkFreeMemory whose text read gave the range's pieces (k > 0) counts: the not-freed paths (place's failure path, a give-back whose wait
    // failed, DM_VK_UNPLACE_REMAP) and a failed text read say nothing about what the driver leaves after a free
    if (freed_in && k > 0 && g_resv < 0) {
        g_resv = 0; VLOG("placed memory: another mapping was found in a pool's range after vkFreeMemory while learning the driver: each give-back keeps checking the range against the text");
    }
    static _Atomic int nr; if (atomic_fetch_add(&nr, 1) < 8)
        VRED("%s %#lx+%#zx: the range is not as the driver left it (another mapping took all or part of it while it was not mapped; first odd piece %#lx-%#lx prot %d, %d pieces): the guest's pages replace it",
             what, (unsigned long)lo, n, i < k ? (unsigned long)pr[i].lo : 0ul, i < k ? (unsigned long)pr[i].hi : 0ul, i < k ? pr[i].prot : -2, k);
}
static void swap_nomark_begin(void) { g_sw_reads = atomic_load(&g_snap_reads); g_sw_fail = 0; }
// exact = the swap knows the range's protections and put them all back. Marked otherwise, when a call failed, or when a snapshot read ran during any part of the swap
// (it may hold the swap's passing read-only state): one began or ended meanwhile (the count moved), or one runs now (odd: it began before the swap and is still reading)
static void swap_nomark_end(uintptr_t lo, uintptr_t hi, int exact) {
    uint64_t r = atomic_load(&g_snap_reads);
    if (!exact || g_sw_fail || r != g_sw_reads || (r & 1)) prot_mark(lo, hi - lo);
}
// Lichii: upstream defines mmap, mmap64, munmap, mprotect and mremap here, which interpose every caller in the process (Lichii's guest memory, the JIT, the driver).
// They are left out: Lichii's own mappings are none of the replay's business, and the placement swap they kept marks for (placed pool maps) is not used in Lichii
static int prot_runs_text(uintptr_t lo, uintptr_t hi, prun *out, int max);
static uint64_t g_maps_lines;   // lines of /proc/self/maps read (placement phases, below)
static struct { prun *r; int n, cap; uint64_t gen; int ok, off; } g_snap;   // under g_snapmu
static pthread_mutex_t g_snapmu = PTHREAD_MUTEX_INITIALIZER;
// One line of /proc/self/maps into ln (a line longer than ln: its start, the rest skipped); 0 at the end or on an error (*err)
static int maps_line(FILE *f, char *ln, int n, int *err) {
    if (!fgets(ln, n, f)) { *err = ferror(f) != 0; return 0; }
    if (!strchr(ln, '\n')) { int c; while ((c = getc(f)) != EOF && c != '\n') {} if (ferror(f)) { *err = 1; return 0; } }
    return 1;
}
static int snap_read(void) {   // the guest block's runs from the text; caller holds g_snapmu. 0 = no snapshot (none is used until a read succeeds)
    g_snap.ok = 0;
    if (!atomic_load(&g_pblk)) {
        uint8_t *gb; size_t gs; void svc_guest_range(uint8_t **base, size_t *size); svc_guest_range(&gb, &gs);
        if (!gb || !gs) return 0;
        g_pg_lo = (uintptr_t)gb & ~(((uintptr_t)1 << PBLK_SHIFT) - 1); g_pg_hi = (uintptr_t)gb + gs;
        _Atomic uint64_t *b = calloc(((g_pg_hi - g_pg_lo) >> PBLK_SHIFT) + 1, sizeof *b); if (!b) return 0;
        atomic_store_explicit(&g_pblk, b, memory_order_release);
    }
    atomic_fetch_add(&g_snap_reads, 1);
    uint64_t g0 = atomic_load_explicit(&g_pgen, memory_order_acquire);
    FILE *f = fopen("/proc/self/maps", "re"); if (!f) { atomic_fetch_add(&g_snap_reads, 1); return 0; }
    char ln[512]; int err = 0, ok = 1; g_snap.n = 0;
    while (maps_line(f, ln, sizeof ln, &err)) {
        unsigned long a, b; char pm[8];
        if (sscanf(ln, "%lx-%lx %7s", &a, &b, pm) != 3 || b <= g_pg_lo) continue;
        if (a >= g_pg_hi) break;
        int p = (pm[0] == 'r' ? PROT_READ : 0) | (pm[1] == 'w' ? PROT_WRITE : 0) | (pm[2] == 'x' ? PROT_EXEC : 0);
        if (g_snap.n && g_snap.r[g_snap.n - 1].prot == p && g_snap.r[g_snap.n - 1].hi == a) { g_snap.r[g_snap.n - 1].hi = b; continue; }
        if (g_snap.n == g_snap.cap) { int nc = g_snap.cap ? 2 * g_snap.cap : 4096; prun *nr = realloc(g_snap.r, (size_t)nc * sizeof *nr); if (!nr) { ok = 0; break; } g_snap.r = nr; g_snap.cap = nc; }
        g_snap.r[g_snap.n++] = (prun){a, b, p};
    }
    fclose(f);
    atomic_fetch_add(&g_snap_reads, 1);
    if (!ok || err) { g_snap.n = 0; return 0; }   // a truncated snapshot would answer "unmapped" for the rest (and the copy would zero those bytes)
    // A mark of generation g <= g0 took its number before g0 was loaded, after its call (prot_mark runs after the system call; the fetch_add and this acquire load are
    // ordered on g_pgen), so the text read after the load already shows that change: only marks above g0 make the snapshot stale. (With g0 itself the bound, the mark
    // that took g0 made every snapshot read right after it stale: a second read for nothing.)
    g_snap.gen = g0 + 1; g_snap.ok = 1;
    return 1;
}
static int snap_valid(uintptr_t lo, uintptr_t hi) {   // no block of [lo, hi) changed since the snapshot began (marked g_snap.gen or later)
    _Atomic uint64_t *b = atomic_load_explicit(&g_pblk, memory_order_acquire);
    if (!g_snap.ok || !b || lo < g_pg_lo || hi > g_pg_hi) return 0;
    for (uintptr_t x = lo; x < hi; x = ((x >> PBLK_SHIFT) + 1) << PBLK_SHIFT) if (atomic_load_explicit(&b[(x - g_pg_lo) >> PBLK_SHIFT], memory_order_acquire) >= g_snap.gen) return 0;
    return 1;
}
static int snap_runs(uintptr_t lo, uintptr_t hi, prun *out, int max) {   // [lo, hi) from the snapshot; 0 = more than max runs
    int a = 0, z = g_snap.n;   // the first run ending after lo
    while (a < z) { int m = (a + z) / 2; if (g_snap.r[m].hi <= lo) a = m + 1; else z = m; }
    int n = 0; uintptr_t at = lo;
    for (int i = a; i < g_snap.n && at < hi; i++) {
        const prun *r = &g_snap.r[i]; if (r->lo >= hi) break;
        if (r->lo > at) { if (n == max) return 0; out[n++] = (prun){at, r->lo, -1}; at = r->lo; }
        uintptr_t e = r->hi < hi ? r->hi : hi;
        if (n && out[n - 1].prot == r->prot && out[n - 1].hi == at) out[n - 1].hi = e; else { if (n == max) return 0; out[n++] = (prun){at, e, r->prot}; }
        at = e;
    }
    if (at < hi) { if (n == max) return 0; out[n++] = (prun){at, hi, -1}; }
    return n;
}
static int prot_runs(uintptr_t lo, uintptr_t hi, prun *out, int max) {
    if (!VKA_ENV("DM_VK_MAPS_CACHE", 1)) return prot_runs_text(lo, hi, out, max);
    pthread_mutex_lock(&g_snapmu);
    static uint64_t nuse, nread, nhit; static int nfail;
    if (g_snap.off) { pthread_mutex_unlock(&g_snapmu); return prot_runs_text(lo, hi, out, max); }
    int hit = 1;
    if (!snap_valid(lo, hi)) {
        int rd = snap_read();
        if (rd) nfail = 0;
        else if (++nfail >= 8) { g_snap.off = 1; VRED("placed memory: the protections snapshot could not be read 8 times in a row: read from the text from now on"); }   // (else every answer reads the text twice)
        if (!rd || !snap_valid(lo, hi)) { pthread_mutex_unlock(&g_snapmu); return prot_runs_text(lo, hi, out, max); }
        nread++; hit = 0;
    }
    int n = snap_runs(lo, hi, out, max); nuse++;
    // The check against the text, on hits only (a fresh read cannot be stale): the first 16, then every 64th. A difference is looked at up to 3 more times, 50 us apart:
    // another thread's call can be in the text before its mark (nvn_dirty's mprotect, then prot_mark); a later look finds it marked (snap_valid fails), which is no fault
    if (hit && (++nhit <= 16 || !(nhit & 63))) {
        prun o2[MAXRUN_]; int n2 = 0, d = 0, differs = 0;
        for (int pass = 0; pass < 4; pass++) {
            if (pass) { struct timespec ts = {0, 50000}; nanosleep(&ts, NULL); }
            n2 = prot_runs_text(lo, hi, o2, MAXRUN_);
            d = 0; while (d < n && d < n2 && out[d].lo == o2[d].lo && out[d].hi == o2[d].hi && out[d].prot == o2[d].prot) d++;   // the first run that differs (by field: prun has padding)
            differs = n2 && (d < n || d < n2);
            if (!differs || !snap_valid(lo, hi)) break;
        }
        if (differs && !snap_valid(lo, hi)) { memcpy(out, o2, (size_t)n2 * sizeof *out); n = n2; }   // changed meanwhile: the text's answer
        else if (differs) {
            g_snap.off = 1;
            VRED("placed memory: the protections snapshot of %#lx-%#lx (%d runs) differs from /proc/self/maps (%d runs) from run %d on: snapshot %#lx-%#lx prot %d, text %#lx-%#lx prot %d; read from the text from now on",
                 (unsigned long)lo, (unsigned long)hi, n, n2, d, d < n ? (unsigned long)out[d].lo : 0ul, d < n ? (unsigned long)out[d].hi : 0ul, d < n ? out[d].prot : -2,
                 d < n2 ? (unsigned long)o2[d].lo : 0ul, d < n2 ? (unsigned long)o2[d].hi : 0ul, d < n2 ? o2[d].prot : -2);
            memcpy(out, o2, (size_t)n2 * sizeof *out); n = n2;
        }
    }
    if (nuse == 64 || !(nuse & 4095)) VLOG("placed memory: protections from the snapshot, %llu reads of the text for %llu answers (%llu hits)", (unsigned long long)nread, (unsigned long long)nuse, (unsigned long long)nhit);
    pthread_mutex_unlock(&g_snapmu);
    return n;
}
static int prot_runs_text(uintptr_t lo, uintptr_t hi, prun *out, int max) {
    FILE *f = fopen("/proc/self/maps", "re"); if (!f) return 0;
    char ln[512]; int n = 0, err = 0; uintptr_t at = lo;
    while (at < hi && maps_line(f, ln, sizeof ln, &err)) {
        g_maps_lines++;
        unsigned long a, b; char pm[8];
        if (sscanf(ln, "%lx-%lx %7s", &a, &b, pm) != 3 || b <= at) continue;
        if (a >= hi) break;
        if (a > at) { if (n == max) break; out[n++] = (prun){at, a, -1}; at = a; }
        int p = (pm[0] == 'r' ? PROT_READ : 0) | (pm[1] == 'w' ? PROT_WRITE : 0) | (pm[2] == 'x' ? PROT_EXEC : 0);
        uintptr_t e = b < hi ? b : hi;
        if (n && out[n - 1].prot == p && out[n - 1].hi == at) out[n - 1].hi = e; else { if (n == max) break; out[n++] = (prun){at, e, p}; }
        at = e;
    }
    fclose(f);
    if (err) return 0;
    if (at < hi && n < max) out[n++] = (prun){at, hi, -1};
    return at >= hi || (n && out[n - 1].hi == hi) ? n : 0;
}

// The swap's protection changes (sw_mprotect: unmarked, failures noted). A swap maps its whole range read-write, so it leaves the range as a snapshot has it only when every
// run was mapped (no -1 run, which the new map fills) and the runs were read at all (prot_known)
static void prot_apply(const prun *r, int n) { for (int i = 0; i < n; i++) if (r[i].prot >= 0 && r[i].prot != (PROT_READ | PROT_WRITE)) sw_mprotect(r[i].lo, r[i].hi - r[i].lo, r[i].prot); }
static void prot_readonly(const prun *r, int n) { for (int i = 0; i < n; i++) if (r[i].prot >= 0 && (r[i].prot & PROT_WRITE)) sw_mprotect(r[i].lo, r[i].hi - r[i].lo, r[i].prot & ~PROT_WRITE); }
// Place and unplace read the runs before swap_begin and put them back at the end, so a protection the dirty tracker (nvn_dirty.c) changed in the range in between would be
// undone (a page it unprotected made read-only again: state NONE, read-only, a writer spins; one it protected made writable: its writes missed). Placing, the tracker is
// held over the range (nvn_dirty_hold: its protected pages released, none protected until the swap ends), since a pool is placed when the GPU first gets an address in it
// (mtl_pool_need), and its textures may be tracked by then. Unplace swaps only segments no pool references, and hle_nvn.c removes a pool's tracked range before
// mtl_pool_del (unplace waits for fences, so it may not hold the tracker: the replay thread protects pages). Open (narrow): vka_mem_release over a live pool (a game
// error, [RED] there) and the guest's permission SVCs on pool memory
static int prot_known(prun *r, int *n, uintptr_t lo, uintptr_t hi) {   // 1 = the runs were read and all are mapped; with none read, [lo, hi) read-write is assumed (0)
    if (!*n) { r[0] = (prun){lo, hi, PROT_READ | PROT_WRITE}; *n = 1; return 0; }
    for (int i = 0; i < *n; i++) if (r[i].prot < 0) return 0;
    return 1;
}
#else
static void swap_hooks(void) {}
#endif

// ---------- Placing and giving back ----------
static VkBuffer seg_buffer(VkDeviceSize n, const void *next) {
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = next, .size = n,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                 VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT | (V.bda ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0)};
    VkBuffer b = VK_NULL_HANDLE; VkResult r = vk.vkCreateBuffer(V.dev, &bi, NULL, &b);
    return r ? VK_NULL_HANDLE : b;
}
static void unmap_placed(VkDeviceMemory m) { VkMemoryUnmapInfoKHR ui = {VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR, .flags = V.unmap_reserve ? VK_MEMORY_UNMAP_RESERVE_BIT_EXT : 0, .memory = m}; vk.vkUnmapMemory2KHR(V.dev, &ui); }
#if !defined(_WIN32)
static void copy_readable(uint8_t *to, uintptr_t lo, const prun *r, int n) {   // the readable runs of [lo, ...) into to; the rest zero
    for (int i = 0; i < n; i++) { uint8_t *d = to + (r[i].lo - lo); size_t k = r[i].hi - r[i].lo; if (r[i].prot >= 0 && (r[i].prot & PROT_READ)) memcpy(d, (const void *)r[i].lo, k); else memset(d, 0, k); }
}

// Every page of a new placed map is faulted in at once, while the map is still one mapping. The Adreno 840's kernel driver (kgsl) fills a page of its mapping on the first
// touch, and in a mapping that mprotect has split it takes the page at the touch's distance from the start of that piece, not from the start of the allocation: after the dirty
// tracker had write-protected a texture's pages (nvn_dirty.c; each protection splits the mapping), the first touch of a page past such a split read and wrote the allocation's
// first pages instead of its own. The game's writes went to the wrong memory, the GPU read zeros where the CPU had written, and the CPU read another texture's bytes: Donkey Kong
// Bananza's textures uploaded with blocks of other textures (ASTC 5x4 storage holding 8x8 blocks, which the Adreno decodes to NaN: black cores with white bloom on lamps, rocks
// and signs; magenta and wrong colours elsewhere). A page already in the page table keeps its page through any split, so none is left to be filled later (measured with
// DM_VK_NANSCAN's placed memory test, vka_tex.c ptest). The driver's memory is committed when allocated, so this commits nothing more
// No log line here: it runs inside the swap, with the dirty tracker held (nvn_dirty_hold), and a log line takes stderr's lock, which another thread may hold while it waits
// for the tracker: the game thread's frame statistics hold it while their arguments are read (the texture counts wait for the replay's texture lock), and the replay thread
// holds that lock while it waits for the tracker (nvn_dirty_protect). Pokemon Pokopia stopped there, every thread and the log with it. prefault_line logs after the swap
static uint64_t g_pf_ns, g_pf_bytes; static int g_pf_nlog, g_pf_refused;
static void prefault_line(void) {
    static int nr; if (g_pf_refused && !nr++) VLOG("placed memory: MADV_POPULATE_READ refused (errno %d): pages touched one by one", g_pf_refused);
    if (g_pf_nlog < 4 || !(g_pf_nlog & 255)) VLOG("placed memory: %.1f MiB faulted in so far, %.1f ms", g_pf_bytes / 1048576.0, g_pf_ns / 1e6); }   // (caller holds g_pl)
static void prefault(uintptr_t lo, uintptr_t hi) {
    uint64_t t0 = mono_ns();
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
    if (madvise((void *)lo, hi - lo, MADV_POPULATE_READ)) { g_pf_refused = errno ? errno : -1;
        for (uintptr_t a = lo; a < hi; a += 4096) (void)*(volatile const uint8_t *)a; }
    g_pf_ns += mono_ns() - t0; g_pf_bytes += hi - lo; g_pf_nlog++;
}

#endif

// Place [lo, hi) (no segment overlaps it; caller holds g_pl, and g_rw for writing only under DM_VK_MEM_LOCK_WHOLE). 1 = placed, 0 = failed with the range as it was; *grow = the size the driver wants when it is larger than the range
// Where a placement's time goes (logged every 256 placements): buffer and allocation, the protections read, the copy, the maps, the prefault, the protections put back
static uint64_t g_ph[6], g_ph_n;
static __thread uint64_t t_place_bytes, t_pend_ns;
// Lichii: how pools are imported, chosen once at device creation. A host-pointer import of shared memfd memory, as Lichii's guest memory is, works on
// NVIDIA's driver. amdgpu refuses it: libdrm asks the kernel for userptr of anonymous memory only (AMDGPU_GEM_USERPTR_ANONONLY), and RADV reports the kernel's -EPERM as
// VK_ERROR_INVALID_EXTERNAL_HANDLE (measured on the Steam Deck: anonymous memory imports, a MAP_SHARED or MAP_PRIVATE memfd mapping or shared anonymous memory does not).
// There the pools are udmabufs of the memfd's own pages imported with VK_EXT_external_memory_dma_buf: still the guest's pages, coherent both ways (measured there).
// The probe imports a page of a shared memfd mapping: on RADV a refused import leaves later ones working (measured); NVIDIA's would not, but it imports it
#if !defined(_WIN32)
static struct udmabuf_create_list *g_ul; static uint32_t g_ulcap, g_ul_max = 1024;   // g_ul_max: udmabuf's list_limit
#endif
void vka_mem_import_choose(int dmabuf) {
    const size_t n = 65536; VkResult r = VK_ERROR_UNKNOWN;
#if defined(_WIN32)   // Lichii: guest memory there is a section in the page file (common/host_memory.cpp), and a shared anonymous mapping is a view of one
    int fd = -1; void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
#else
    int fd = memfd_create("vka-import-probe", MFD_CLOEXEC);
    void *p = fd >= 0 && !ftruncate(fd, n) ? mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
#endif
    if (p != MAP_FAILED) {
        VkMemoryHostPointerPropertiesEXT hp = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        uint32_t t = vk.vkGetMemoryHostPointerPropertiesEXT(V.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, p, &hp) ? UINT32_MAX : vka_mem_type(hp.memoryTypeBits, 0, 0);
        VkImportMemoryHostPointerInfoEXT ih = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, .pHostPointer = p};
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &ih, .allocationSize = n, .memoryTypeIndex = t};
        VkDeviceMemory m = VK_NULL_HANDLE;
        r = t == UINT32_MAX ? VK_ERROR_FEATURE_NOT_PRESENT : vk.vkAllocateMemory(V.dev, &ai, NULL, &m);
        if (!r) vk.vkFreeMemory(V.dev, m, NULL);
        munmap(p, n);
    }
    if (fd >= 0) close(fd);
    if (!r) return;
#if defined(_WIN32)   // Lichii: no udmabufs
    (void)dmabuf;
    VRED("pool memory: the driver refuses host-pointer imports of shared memory (%d): the GPU sees no memory pool", r);
    V.host_import = 0;
#else
    int x = dmabuf && vk.vkGetMemoryFdPropertiesKHR, u = x ? open("/dev/udmabuf", O_RDWR | O_CLOEXEC) : -1, err = errno;
    if (u < 0) {
        VRED("pool memory: the driver refuses host-pointer imports of shared memory (%d), and %s%s: the GPU sees no memory pool", r,
             x ? "/dev/udmabuf: " : "no VK_EXT_external_memory_dma_buf for udmabufs", x ? strerror(err) : "");
        V.host_import = 0;
        return;
    }
    long mb = 64;   // (the kernel's default)
    FILE *f = fopen("/sys/module/udmabuf/parameters/size_limit_mb", "r");
    if (f) { if (fscanf(f, "%ld", &mb) != 1 || mb <= 0) mb = 64; fclose(f); }
    V.udmabuf = 1; V.udmabuf_fd = u; V.udmabuf_max = (VkDeviceSize)mb << 20;
    long ll = 0; f = fopen("/sys/module/udmabuf/parameters/list_limit", "r");
    if (f) { if (fscanf(f, "%ld", &ll) == 1 && ll > 0) g_ul_max = (uint32_t)ll; fclose(f); }
    VLOG("pool memory: the driver refuses host-pointer imports of shared memory (%d): pools are imported as udmabufs of the guest memory's pages, %ld MiB and %u runs at most each", r, mb, g_ul_max);
#endif
}

#if defined(_WIN32)
static int udmabuf_of(uintptr_t lo, VkDeviceSize n) { (void)lo; (void)n; return -1; }   // (V.udmabuf is never set there)
#else
// Lichii: a udmabuf of the memfd pages behind guest [lo, lo + n): one item a run of pages that follow each other in the file. -1 (logged) when a page has no file
// behind it (the guest has not mapped it) or udmabuf refuses (more runs than its list_limit). Caller holds g_pl (the list g_ul is reused)
// The runs behind guest [lo, lo + n) appended to g_ul after its first *cnt items (the first one continuing the last item where the file does). 0 (logged) when a page has no file behind it
static int ul_add(uint32_t *cnt, uintptr_t lo, VkDeviceSize n) {
    for (VkDeviceSize o = 0; o < n; o += 4096) {
        uint64_t off; int fd = nvn_direct_backing_file(lo + o, &off);
        if (fd < 0) { VRED("pool memory %#lx+%#llx: guest page %#lx has no memory file behind it: no udmabuf", (unsigned long)lo, (unsigned long long)n, (unsigned long)(lo + o)); return 0; }
        struct udmabuf_create_item *e = *cnt ? &g_ul->list[*cnt - 1] : NULL;
        if (e && e->memfd == (uint32_t)fd && e->offset + e->size == off) { e->size += 4096; continue; }
        if (*cnt == g_ulcap) { g_ulcap = g_ulcap ? 2 * g_ulcap : 256; g_ul = realloc(g_ul, sizeof *g_ul + g_ulcap * sizeof *g_ul->list); }
        g_ul->list[(*cnt)++] = (struct udmabuf_create_item){.memfd = (uint32_t)fd, .offset = off, .size = 4096};
    }
    return 1;
}
static int ul_create(uint32_t cnt, uintptr_t lo, VkDeviceSize n) {   // the udmabuf of g_ul's first cnt items, or -1 (logged)
    g_ul->flags = UDMABUF_FLAGS_CLOEXEC; g_ul->count = cnt;
    int d = ioctl(V.udmabuf_fd, UDMABUF_CREATE_LIST, g_ul);
    if (d < 0) VRED("pool memory %#lx+%#llx: udmabuf of %u runs of guest memory: %s", (unsigned long)lo, (unsigned long long)n, cnt, strerror(errno));
    return d;
}
// Lichii (diagnostic): guest memory a udmabuf pinned first (not again in a pack), and of it the pages the guest had never touched: holes in its memory file, which the
// pin allocates (a page in swap is not a hole). Read through a file description of its own (/proc/self/fd), so the memory file's offset is not moved.
// Only with EDEN_NX2_NVN_PIN_SCAN=1 (the lseek walk is a kernel cost per udmabuf)
static _Atomic uint64_t g_ub_bytes, g_ub_new;
static uint64_t ul_holes(uint32_t cnt) {   // caller holds g_pl
    static int src = -1, fd = -1; uint64_t h = 0;
    for (uint32_t i = 0; i < cnt; i++) { const struct udmabuf_create_item *e = &g_ul->list[i];
        if ((int)e->memfd != src) { if (fd >= 0) close(fd); char p[64]; snprintf(p, sizeof p, "/proc/self/fd/%d", (int)e->memfd); fd = open(p, O_RDONLY | O_CLOEXEC); src = (int)e->memfd; }
        if (fd < 0) return 0;
        off_t a = (off_t)e->offset; const off_t end = (off_t)(e->offset + e->size);
        while (a < end) { const off_t hs = lseek(fd, a, SEEK_HOLE); if (hs < 0 || hs >= end) break;
            off_t ds = lseek(fd, hs, SEEK_DATA); if (ds < 0 || ds > end) ds = end;
            h += (uint64_t)(ds - hs); a = ds; } }
    return h;
}
static int udmabuf_of(uintptr_t lo, VkDeviceSize n) {
    uint32_t cnt = 0; if (!ul_add(&cnt, lo, n)) return -1;
    if (VKA_ENV("EDEN_NX2_NVN_PIN_SCAN", 0)) { atomic_fetch_add(&g_ub_bytes, n); atomic_fetch_add(&g_ub_new, ul_holes(cnt)); }
    return ul_create(cnt, lo, n);
}
#endif

// Lichii: [lo, hi) (guest addresses; no segment overlaps it; caller holds g_pl) as guest memory imported with VK_EXT_external_memory_host or, where the driver refuses
// that (V.udmabuf), as a udmabuf of the same pages with VK_EXT_external_memory_dma_buf. A host-pointer import is made of a view of its own (nvn_direct_map_view: the same
// pages mapped once more, read-write), never of the fastmem arena: the arena's pages may be write-protected by Lichii's tracking or not mapped, and on NVIDIA's driver one
// refused import makes every later one fail. The pages stay the guest's: CPU writes through the arena and GPU writes through the import meet in the same
// memory, nothing is copied or swapped. An import pins its pages: it is given back before the guest unmaps them (vka_mem_release)
static uint64_t g_imp_n, g_imp_unmapped;
static void pack_maybe(void);   // (Packs below)
static int import_seg(uintptr_t lo, uintptr_t hi) {
    VkDeviceSize n = hi - lo; uint64_t p0 = mono_ns(), unmapped = 0; VkResult r;
    if (V.udmabuf && n > V.udmabuf_max) return 0;   // (cover places it in pieces of udmabuf_max)
    void *view = NULL; int dfd = -1; uint32_t types = V.host_import_types;
    VkExternalMemoryHandleTypeFlagBits ht = V.udmabuf ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT : VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    if (V.udmabuf) {
        if ((dfd = udmabuf_of(lo, n)) < 0) return 0;
        VkMemoryFdPropertiesKHR fp = {VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        types = vk.vkGetMemoryFdPropertiesKHR(V.dev, ht, dfd, &fp) ? 0 : fp.memoryTypeBits;
    } else {
        if (!(view = nvn_direct_map_view(lo, n, &unmapped))) { VRED("pool memory %#lx+%#llx: no view of its pages to import", (unsigned long)lo, (unsigned long long)n); return 0; }
        if (!V.host_import_types) {
            VkMemoryHostPointerPropertiesEXT hp = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
            if (!vk.vkGetMemoryHostPointerPropertiesEXT(V.dev, ht, view, &hp)) V.host_import_types = hp.memoryTypeBits;
        }
        types = V.host_import_types;
    }
    seg_t s = {lo, hi, .refs = 1, .view = view, .import = 1};
    VkExternalMemoryBufferCreateInfo eb = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = ht};
    if (!(s.buf = seg_buffer(n, &eb))) { VRED("pool memory %#lx+%#llx: vkCreateBuffer failed", (unsigned long)lo, (unsigned long long)n); goto fail; }
    VkMemoryRequirements mr; vk.vkGetBufferMemoryRequirements(V.dev, s.buf, &mr);
    uint32_t bits = mr.memoryTypeBits & types, t = vka_mem_type(bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
    if (t == UINT32_MAX) t = vka_mem_type(bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
    if (t == UINT32_MAX || mr.size > n) {
        VRED("pool memory %#lx+%#llx: no import (buffer types %#x, %s types %#x, %llu bytes wanted)", (unsigned long)lo, (unsigned long long)n, mr.memoryTypeBits,
             V.udmabuf ? "udmabuf" : "host pointer", types, (unsigned long long)mr.size);
        goto fail;
    }
    VkMemoryAllocateFlagsInfo af = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkImportMemoryHostPointerInfoEXT ih = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, .pNext = V.bda ? &af : NULL, .handleType = ht, .pHostPointer = view};
    VkImportMemoryFdInfoKHR fi = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, .pNext = V.bda ? &af : NULL, .handleType = ht, .fd = dfd};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = V.udmabuf ? (void *)&fi : (void *)&ih, .allocationSize = n, .memoryTypeIndex = t};
    if ((r = vk.vkAllocateMemory(V.dev, &ai, NULL, &s.mem))) {
        VRED("pool memory %#lx+%#llx: import %d (%.2f GiB imported so far)", (unsigned long)lo, (unsigned long long)n, r, g_placed_bytes / 1073741824.0);
        s.mem = VK_NULL_HANDLE; goto fail;
    }
    dfd = -1;   // (the memory owns it now)
    if ((r = vk.vkBindBufferMemory(V.dev, s.buf, s.mem, 0))) {
        VRED("pool memory %#lx+%#llx: binding the import %d", (unsigned long)lo, (unsigned long long)n, r);
        goto fail;
    }
    if (V.bda) { VkBufferDeviceAddressInfo bai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = s.buf}; s.bda = vk.vkGetBufferDeviceAddress(V.dev, &bai); }
    if (!lock_whole()) pthread_rwlock_wrlock(&g_rw);
    sg_insert(&s);
    g_placed_bytes += n; if (g_placed_bytes > g_placed_peak) g_placed_peak = g_placed_bytes; t_place_bytes += n;
    if (!lock_whole()) pthread_rwlock_unlock(&g_rw);
    g_ph[0] += mono_ns() - p0; g_imp_unmapped += unmapped;
    if (++g_imp_n <= 4 || !(g_imp_n & 255) || unmapped)
        VLOG("pool memory %#lx+%#llx imported (%s, type %u, %.1f ms%s%.0f KiB of it not mapped by the guest); %llu imports, %.2f GiB, %.0f ms in all", (unsigned long)lo, (unsigned long long)n,
             V.udmabuf ? "udmabuf" : "host pointer", t, (mono_ns() - p0) / 1e6, unmapped ? ", " : "; ", unmapped / 1024.0, (unsigned long long)g_imp_n, g_placed_bytes / 1073741824.0, g_ph[0] / 1e6);
    vka_mem_grew(n);
    pack_maybe();
    return 1;
fail:
    if (s.mem) vk.vkFreeMemory(V.dev, s.mem, NULL);
    if (s.buf) vk.vkDestroyBuffer(V.dev, s.buf, NULL);
    if (view) nvn_direct_unmap_view(view, n);
    if (dfd >= 0) close(dfd);
    return 0;
}   // this thread's bytes placed and time in pend_wait (mtl_pool_add's attribution: other threads place while it waits)
static int place(uintptr_t lo, uintptr_t hi, VkDeviceSize *grow) {
    if (V.host_import) return import_seg(lo, hi);
#if defined(_WIN32)
    (void)grow; return 0;   // (no placed maps: V.placed is never set there)
#else
    VkDeviceSize n = hi - lo; seg_t s = {lo, hi, .refs = 1}; VkResult r; uint64_t p0 = mono_ns(), p1, p2, p3, p4, p5;
    if (!(s.buf = seg_buffer(n, NULL))) { VRED("pool memory %#lx+%#llx: vkCreateBuffer failed", (unsigned long)lo, (unsigned long long)n); return 0; }
    VkMemoryRequirements mr; vk.vkGetBufferMemoryRequirements(V.dev, s.buf, &mr);
    if (V.guest_type == UINT32_MAX || !(mr.memoryTypeBits >> V.guest_type & 1)) {
        VRED("pool memory %#lx+%#llx: the buffer takes types %#x, not the guest type %u", (unsigned long)lo, (unsigned long long)n, mr.memoryTypeBits, V.guest_type);
        vk.vkDestroyBuffer(V.dev, s.buf, NULL); return 0;
    }
    if (mr.size > n && !V.placed_range) { if (grow) *grow = mr.size; vk.vkDestroyBuffer(V.dev, s.buf, NULL); return 0; }   // a whole-memory map would cover bytes past the range
    VkMemoryAllocateFlagsInfo af = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = V.bda ? &af : NULL, .allocationSize = mr.size, .memoryTypeIndex = V.guest_type};
    if ((r = vk.vkAllocateMemory(V.dev, &ai, NULL, &s.mem))) {
        if (n <= V.max_alloc || !V.max_alloc) VRED("pool memory %#lx+%#llx: vkAllocateMemory %d (%.2f GiB placed so far)", (unsigned long)lo, (unsigned long long)n, r, g_placed_bytes / 1073741824.0);
        vk.vkDestroyBuffer(V.dev, s.buf, NULL); return 0;
    }
    vk.vkBindBufferMemory(V.dev, s.buf, s.mem, 0);
    p1 = mono_ns(); g_ph[0] += p1 - p0;
    nvn_dirty_hold((const void *)lo, n);   // (see the note above prot_known; released after swap_end)
    prun pr[MAXRUN]; int npr = prot_runs(lo, hi, pr, MAXRUN), exact = prot_known(pr, &npr, lo, hi);
    p2 = mono_ns(); g_ph[1] += p2 - p1; p1 = p2;
    void *p = NULL; int ok = 0;
    swap_begin(lo, hi);
    prot_readonly(pr, npr);   // writers wait in the fault hook from here
    if (!vk.vkMapMemory(V.dev, s.mem, 0, VK_WHOLE_SIZE, 0, &p) && p) {
        copy_readable(p, lo, pr, npr);
        p3 = mono_ns(); g_ph[2] += p3 - p2; p2 = p3;
        vk.vkUnmapMemory(V.dev, s.mem);
        VkMemoryMapPlacedInfoEXT pi = {VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT, .pPlacedAddress = (void *)lo};
        VkMemoryMapInfoKHR mi = {VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, .pNext = &pi, .flags = VK_MEMORY_MAP_PLACED_BIT_EXT, .memory = s.mem, .offset = 0, .size = V.placed_range ? n : VK_WHOLE_SIZE};
        void *q = NULL;
        if (!(r = vk.vkMapMemory2KHR(V.dev, &mi, &q)) && q == (void *)lo) ok = 1;   // (the driver's own mmap: not marked, see swap_end_ok below)
        else {   // the range may be gone now: put anonymous pages back with the bytes, which the memory still holds
            if (!r) unmap_placed(s.mem);
            sw_hole_check(lo, n, 0, "pool memory");
            void *a = sw_mmap_fixed(lo, n);
            if (a != MAP_FAILED && !vk.vkMapMemory(V.dev, s.mem, 0, VK_WHOLE_SIZE, 0, &p)) { memcpy((void *)lo, p, n); vk.vkUnmapMemory(V.dev, s.mem); }
        }
    }
    static int pf = -1; if (pf < 0) { const char *e = getenv("DM_VK_PREFAULT"); pf = !(e && !strcmp(e, "0")); if (!pf) VLOG("DM_VK_PREFAULT=0: placed maps are not faulted in (a diagnostic: DM_VK_NANSCAN's placed memory test shows whether the driver needs it)"); }
    p3 = mono_ns();
    if (ok && pf) prefault(lo, hi);   // before any mprotect splits the mapping (see prefault)
    p4 = mono_ns();
    if (!ok) { for (int i = 0; i < npr; i++) if (pr[i].prot >= 0) sw_mprotect(pr[i].lo, pr[i].hi - pr[i].lo, pr[i].prot); }
    else prot_apply(pr, npr);   // the placed map is read-write: the protections the range had
    swap_end_ok(ok && exact);   // (marked if it failed, a call failed, the runs were not all known or a snapshot was read meanwhile)
    swap_end();
    nvn_dirty_unhold();
    if (ok && pf) prefault_line();
    p5 = mono_ns();
    g_ph[3] += p3 - p2; g_ph[4] += p4 - p3; g_ph[5] += p5 - p4;
    if (!(++g_ph_n & 255)) VLOG("placed memory: %llu placements: allocation %.0f ms, protections read %.0f ms (%.0f lines of /proc/self/maps a read), copy %.0f ms, maps %.0f ms, prefault %.0f ms, protections back %.0f ms",
                               (unsigned long long)g_ph_n, g_ph[0] / 1e6, g_ph[1] / 1e6, (double)g_maps_lines / g_ph_n, g_ph[2] / 1e6, g_ph[3] / 1e6, g_ph[4] / 1e6, g_ph[5] / 1e6);
    if (!ok) { VRED("pool memory %#lx+%#llx: placed map %d at %p", (unsigned long)lo, (unsigned long long)n, r, p); vk.vkDestroyBuffer(V.dev, s.buf, NULL); vk.vkFreeMemory(V.dev, s.mem, NULL); return 0; }
    if (V.bda) { VkBufferDeviceAddressInfo bai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = s.buf}; s.bda = vk.vkGetBufferDeviceAddress(V.dev, &bai); }
    if (!lock_whole()) pthread_rwlock_wrlock(&g_rw);
    sg_insert(&s);
    g_placed_bytes += n; if (g_placed_bytes > g_placed_peak) g_placed_peak = g_placed_bytes; t_place_bytes += n;
    if (!lock_whole()) pthread_rwlock_unlock(&g_rw);
    vka_mem_grew(n);   // (its log line outside the table's lock: no log line under a lock another logging thread may wait for)
    return 1;
#endif
}

// Segments taken out of the table, to be given back once the lock is dropped
typedef struct { seg_t *s; int n, cap; } segvec;
// Ranges detached and not yet given back (unplace_all runs without g_pl). A placement over one of them (a pool sharing an alignment granule with a finalized one, the
// grow path) would put new memory there that the pending give-back then copies from, unmaps and frees (the free takes the new placed range down). cover waits until the
// give-backs over its range end (pend_wait). It drops g_pl while it waits (a give-back waits for fences: other placements must not stall behind it) and cover looks at
// the table again afterwards. Lock order g_pl, g_rw, g_pendmu
static struct { uintptr_t lo, hi; } *g_pend; static int g_npend, g_pendcap;
static pthread_mutex_t g_pendmu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_pendcv = PTHREAD_COND_INITIALIZER;
static int pend_overlaps(uintptr_t lo, uintptr_t hi) { for (int i = 0; i < g_npend; i++) if (g_pend[i].lo < hi && lo < g_pend[i].hi) return 1; return 0; }   // under g_pendmu
// Caller holds g_pl (and g_rw for writing under DM_VK_MEM_LOCK_WHOLE); 1 = it waited, with both dropped meanwhile and taken again: the table may have changed
static int pend_wait(uintptr_t lo, uintptr_t hi) {
    pthread_mutex_lock(&g_pendmu); int busy = pend_overlaps(lo, hi); pthread_mutex_unlock(&g_pendmu);
    if (!busy) return 0;
    uint64_t t0 = mono_ns();
    if (lock_whole()) pthread_rwlock_unlock(&g_rw);
    pthread_mutex_unlock(&g_pl);
    pthread_mutex_lock(&g_pendmu); while (pend_overlaps(lo, hi)) pthread_cond_wait(&g_pendcv, &g_pendmu); pthread_mutex_unlock(&g_pendmu);
    pthread_mutex_lock(&g_pl);
    if (lock_whole()) pthread_rwlock_wrlock(&g_rw);
    uint64_t dt = mono_ns() - t0; t_pend_ns += dt;
    static int nl; if (nl++ < 8) VLOG("pool memory %#lx+%#lx: waited %.1f ms for the give-back of an overlapping segment before placing", (unsigned long)lo, (unsigned long)(hi - lo), dt / 1e6);
    return 1;
}
static void pend_done(uintptr_t lo, uintptr_t hi) {
    pthread_mutex_lock(&g_pendmu);
    for (int i = 0; i < g_npend; i++) if (g_pend[i].lo == lo && g_pend[i].hi == hi) { g_pend[i] = g_pend[--g_npend]; break; }
    pthread_cond_broadcast(&g_pendcv); pthread_mutex_unlock(&g_pendmu);
}
static void detach(int i, segvec *v) {   // caller holds g_pl, and g_rw for writing
    pthread_mutex_lock(&g_pendmu);
    if (g_npend == g_pendcap) { g_pendcap = g_pendcap ? 2 * g_pendcap : 16; g_pend = realloc(g_pend, (size_t)g_pendcap * sizeof *g_pend); }
    g_pend[g_npend].lo = g_sg[i].lo; g_pend[g_npend++].hi = g_sg[i].hi;
    pthread_mutex_unlock(&g_pendmu);
    if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 8; v->s = realloc(v->s, (size_t)v->cap * sizeof *v->s); }
    v->s[v->n++] = g_sg[i]; g_placed_bytes -= g_sg[i].hi - g_sg[i].lo;
    atomic_fetch_add(&g_sg_gen, 1);
    memmove(&g_sg[i], &g_sg[i + 1], (size_t)(g_nsg - i - 1) * sizeof *g_sg); g_nsg--;
}
// Give a detached segment back: anonymous memory with its bytes and protection over its range. Called without g_rw (a submission being recorded may hold it while its fence
// is reserved). The Vulkan memory is freed before the anonymous pages move in: the Adreno driver's vkFreeMemory takes the placed range down even after an unmap with
// VK_MEMORY_UNMAP_RESERVE_BIT_EXT, so freeing it later (once the GPU was past it) unmapped the game's heap pages there and the next access faulted (DKB, after its
// accessibility screen). So the GPU is waited for first; the game finalizes a pool only once its GPU work is done, so the wait is short. It comes before the range turns
// read-only: the completion thread writes events and counter reports into pools, and one that faults on this range would wait for the swap while the swap waits for it.
// Memory the GPU is not known to be done with (the wait ran into the hang time, or a GPU hang was declared) is never freed: it stays allocated (leaked) behind the anonymous pages,
// since a free under work the GPU still runs faults the GPU (freed anyway after 2 s before, on the way to a system restart on the phone)
static void seg_free(const seg_t *s, int waited, uint64_t fence) {
    if (waited) { vk.vkDestroyBuffer(V.dev, s->buf, NULL); vk.vkFreeMemory(V.dev, s->mem, NULL); return; }
    static _Atomic int nk; if (atomic_fetch_add(&nk, 1) < 8) VRED("giving back pool memory %#lx+%#zx: the GPU is not known to be done with it (fence %llu%s): its Vulkan memory is kept, not freed",
                                                               (unsigned long)s->lo, (size_t)(s->hi - s->lo), (unsigned long long)fence, vka_hung() ? ", GPU hang" : " not reached in the hang time");
}
static void alias_drop_buf(VkBuffer buf, VkDeviceSize lo, VkDeviceSize hi);   // (Virtual pools below)
// Lichii: an import's buffer, memory and view, freed by the completion thread once the GPU is past the fence (unplace)
typedef struct { VkBuffer buf; VkDeviceMemory mem; void *view; size_t n; } import_free;
static void import_free_run(void *arg) {
    import_free *f = arg;
    vk.vkDestroyBuffer(V.dev, f->buf, NULL);
    vk.vkFreeMemory(V.dev, f->mem, NULL);
    if (f->view) nvn_direct_unmap_view(f->view, f->n);
    free(f);
}
static void import_free_after(uint64_t fence, VkBuffer buf, VkDeviceMemory mem, void *view, size_t n) {
    import_free *f = malloc(sizeof *f); *f = (import_free){buf, mem, view, n};
    vka_after(fence, import_free_run, f);
}

// ---------- Packs (Lichii) ----------
// amdgpu: every import is a BO in RADV's global BO list (its own allocations are VM_ALWAYS_VALID and are not), and that list goes with every vkQueueSubmit, where the
// kernel locks, validates and fences each BO. Measured on the Steam Deck (RADV 26.2.6, a submit-time test with N imported BOs): a submission takes 0.02 ms
// with no imports, 1.9 ms with 1,000 and 17 ms with 5,000, all of it kernel time; Mario Kart World's race holds ~4,800 pool imports (most of 16-500 KiB), and the replay,
// its uploads and Lichii's presenter paid that on every submission (~80 % of the replay thread's time, 6 fps).
// So small imports are packed: one udmabuf lists the memfd runs of many segments one after the other (at most udmabuf_max bytes and list_limit runs), is imported once,
// and each segment names the pack's buffer at its offset (boff, bda). The pages stay the guest's, so a segment reads and writes the same memory through its own import
// or through the pack, and the swap is a table edit; a segment's old import is freed once the GPU is past the last fence reserved (as unplace does). A pack lives while
// a segment lies in it: a segment given back leaves its pages pinned in the pack (dead bytes) until the pack goes. A round (pack_maybe, after an import) packs the
// single imports of at most PACK_SEG_MAX together with the segments of loose packs (under half of udmabuf_max, or under half live), so packs grow and the dead get
// dropped; it runs once PACK_SOLO single imports are waiting or PACK_DEAD more bytes died since the last round
typedef struct pack { VkDeviceMemory mem; VkBuffer buf; VkDeviceAddress bda; VkDeviceSize size, live; int members; } pack_t;
enum { PACK_SOLO = 64 };
static const VkDeviceSize PACK_DEAD = 64ull << 20;
static pthread_mutex_t g_packmu = PTHREAD_MUTEX_INITIALIZER;   // packs' members, live and dead bytes (segments are given back without g_pl: unplace)
static VkDeviceSize g_pack_dead, g_pack_dead_round; static int g_npack; static uint64_t g_pack_rounds;   // (under g_packmu; g_pack_dead_round: dead bytes after the last round)
static VkDeviceSize pack_seg_max(void) { return V.udmabuf_max / 4; }
static int pack_loose(const pack_t *p) { return p->size < V.udmabuf_max / 2 || p->live * 2 < p->size; }   // (caller holds g_packmu)
static int pack_cand(const seg_t *s) {   // (caller holds g_packmu)
    return s->mem && s->import && s->hi - s->lo <= pack_seg_max() && (!s->pack || pack_loose(s->pack));
}
// A segment of n bytes leaves pack p; 1 = it was the last: p is out of the counts, for pack_free. Caller holds g_packmu
static int pack_leave(pack_t *p, VkDeviceSize n) {
    p->live -= n; g_pack_dead += n;
    if (--p->members) return 0;
    g_pack_dead -= p->size; g_npack--;
    return 1;
}
static void pack_free(pack_t *p, uint64_t fence) { import_free_after(fence, p->buf, p->mem, NULL, 0); free(p); }   // its memory once the GPU is past fence
#if defined(_WIN32)
static void pack_maybe(void) {}   // (packs are udmabufs)
#else
// A pack of the segments at g_sg[idx[0..n)] (their runs are g_ul's first cnt items, size bytes in all): imported, and the segments moved into it. Caller holds g_pl
static int pack_make(const int *idx, int n, uint32_t cnt, VkDeviceSize size) {
    int fd = ul_create(cnt, g_sg[idx[0]].lo, size); if (fd < 0) return 0;
    const VkExternalMemoryHandleTypeFlagBits ht = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    pack_t *p = calloc(1, sizeof *p); p->size = size;
    VkMemoryFdPropertiesKHR fp = {VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    uint32_t types = vk.vkGetMemoryFdPropertiesKHR(V.dev, ht, fd, &fp) ? 0 : fp.memoryTypeBits;
    VkExternalMemoryBufferCreateInfo eb = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = ht};
    VkMemoryRequirements mr = {0}; uint32_t t = UINT32_MAX;
    if ((p->buf = seg_buffer(size, &eb))) {
        vk.vkGetBufferMemoryRequirements(V.dev, p->buf, &mr);
        t = vka_mem_type(mr.memoryTypeBits & types, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
        if (t == UINT32_MAX) t = vka_mem_type(mr.memoryTypeBits & types, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
    }
    VkMemoryAllocateFlagsInfo af = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkImportMemoryFdInfoKHR fi = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, .pNext = V.bda ? &af : NULL, .handleType = ht, .fd = fd};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &fi, .allocationSize = size, .memoryTypeIndex = t};
    VkResult r = !p->buf || t == UINT32_MAX || mr.size > size ? VK_ERROR_FEATURE_NOT_PRESENT : vk.vkAllocateMemory(V.dev, &ai, NULL, &p->mem);
    if (!r) { fd = -1; r = vk.vkBindBufferMemory(V.dev, p->buf, p->mem, 0); }
    if (r) {
        static _Atomic int nr; if (atomic_fetch_add(&nr, 1) < 4) VRED("pool memory: a pack of %d imports (%.1f MiB, %u runs) could not be imported (%d): they stay as they are", n, size / 1048576.0, cnt, r);
        if (p->mem) vk.vkFreeMemory(V.dev, p->mem, NULL);
        if (p->buf) vk.vkDestroyBuffer(V.dev, p->buf, NULL);
        if (fd >= 0) close(fd);
        free(p); return 0;
    }
    if (V.bda) { VkBufferDeviceAddressInfo bai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = p->buf}; p->bda = vk.vkGetBufferDeviceAddress(V.dev, &bai); }
    typedef struct { VkBuffer buf; VkDeviceSize lo, hi, to; } moved;   // a segment's old place [lo, hi) in buf, now at to in the pack
    moved *mv = malloc((size_t)n * sizeof *mv);
    import_free *solo = malloc((size_t)n * sizeof *solo); int nsolo = 0;
    pack_t **gone = malloc((size_t)n * sizeof *gone); int ngone = 0;
    if (!lock_whole()) pthread_rwlock_wrlock(&g_rw);
    pthread_mutex_lock(&g_packmu);
    VkDeviceSize at = 0;
    for (int i = 0; i < n; i++) {
        seg_t *s = &g_sg[idx[i]], o = *s; VkDeviceSize k = s->hi - s->lo;
        mv[i] = (moved){o.buf, o.boff, o.boff + k, at};
        s->mem = p->mem; s->buf = p->buf; s->boff = at; s->bda = p->bda ? p->bda + at : 0; s->pack = p;
        p->members++; p->live += k; at += k;
        if (!o.pack) solo[nsolo++] = (import_free){o.buf, o.mem, NULL, 0};
        else if (pack_leave(o.pack, k)) gone[ngone++] = o.pack;
    }
    for (int j = 0; j < g_nsg; j++) {   // aliases (virtual pools) naming a moved segment's memory: the pack's
        seg_t *a = &g_sg[j]; if (a->mem) continue;
        for (int i = 0; i < n; i++) if (a->buf == mv[i].buf && a->boff >= mv[i].lo && a->boff < mv[i].hi) {
            a->buf = p->buf; a->boff = mv[i].to + (a->boff - mv[i].lo); if (a->bda) a->bda = p->bda + a->boff; break; }
    }
    g_npack++;
    pthread_mutex_unlock(&g_packmu);
    atomic_fetch_add(&g_sg_gen, 1);
    if (!lock_whole()) pthread_rwlock_unlock(&g_rw);
    // The old imports: freed once the GPU is past every submission reserved so far (one being recorded may hold a lookup made before the edit)
    uint64_t fence = vka_fence_last();
    for (int i = 0; i < nsolo; i++) import_free_after(fence, solo[i].buf, solo[i].mem, NULL, 0);
    for (int i = 0; i < ngone; i++) pack_free(gone[i], fence);
    free(solo); free(gone); free(mv);
    return 1;
}
// After an import (caller holds g_pl): a round of packing when enough single imports wait or enough bytes in packs are dead
static void pack_maybe(void) {
    if (!V.udmabuf) return;
    pthread_mutex_lock(&g_packmu);
    int nsolo = 0; for (int i = 0; i < g_nsg; i++) if (g_sg[i].mem && g_sg[i].import && !g_sg[i].pack && g_sg[i].hi - g_sg[i].lo <= pack_seg_max()) nsolo++;
    int go = nsolo >= PACK_SOLO || g_pack_dead >= g_pack_dead_round + PACK_DEAD;
    int *idx = go ? malloc((size_t)g_nsg * sizeof *idx) : NULL, nc = 0;
    if (idx) for (int i = 0; i < g_nsg; i++) if (pack_cand(&g_sg[i])) idx[nc++] = i;   // (the table changes only under g_pl, which the caller holds: the indices stay valid)
    pthread_mutex_unlock(&g_packmu);
    if (!go) return;
    uint64_t t0 = mono_ns(); int made = 0, packed = 0; VkDeviceSize bytes = 0;
    for (int a = 0; a < nc;) {   // in address order, as many as one udmabuf holds
        uint32_t cnt = 0; VkDeviceSize size = 0; int b = a, m = a;   // idx[a..m): this pack's (idx[m..b) skipped: a page with no file behind it)
        while (b < nc) {
            const seg_t *s = &g_sg[idx[b]]; VkDeviceSize k = s->hi - s->lo;
            if (size + k > V.udmabuf_max) break;
            uint32_t c0 = cnt; uint64_t last = cnt ? g_ul->list[cnt - 1].size : 0;
            int ok = ul_add(&cnt, s->lo, k);
            if (!ok || cnt > g_ul_max) { cnt = c0; if (cnt) g_ul->list[cnt - 1].size = last; if (ok) break; b++; continue; }
            size += k; idx[m++] = idx[b++];
        }
        if (m - a >= 2 && pack_make(idx + a, m - a, cnt, size)) { made++; packed += m - a; bytes += size; }
        a = b > a ? b : a + 1;
    }
    free(idx);
    pthread_mutex_lock(&g_packmu); uint64_t rounds = ++g_pack_rounds; int np = g_npack; VkDeviceSize dead = g_pack_dead_round = g_pack_dead; pthread_mutex_unlock(&g_packmu);
    int nimp = 0; for (int i = 0; i < g_nsg; i++) if (g_sg[i].mem && g_sg[i].import && !g_sg[i].pack) nimp++;
    if (rounds <= 8 || !(rounds & 63))
        VLOG("pool memory: packing round %llu: %d imports (%d single) into %d udmabufs of %.1f MiB in all, %.1f ms; now %d packs (%.1f MiB of them dead) and %d single imports",
             (unsigned long long)rounds, packed, nsolo, made, bytes / 1048576.0, (mono_ns() - t0) / 1e6, np, dead / 1048576.0, nimp);
}
#endif
static void unplace(const seg_t *sp) {
    seg_t s = *sp; size_t n = s.hi - s.lo;
    uint64_t fence = vka_fence_last();
    // Lichii: an import keeps the guest's pages where they are (its view is a mapping of its own), so it is freed once the GPU is past the fence, without
    // the caller waiting: with the NVN queues as Vulkan queues the last fence may be a queue's submission that waits for an event the game signals only after it gave the
    // pool back (Mario Kart World at a course's load: a stall until the host let the wait through)
    if (s.pack) {   // Lichii: a packed import (Packs above): it leaves its pack, which goes with its last segment
        alias_drop_buf(s.buf, s.boff, s.boff + n);
        pthread_mutex_lock(&g_packmu); int last = pack_leave(s.pack, n); pthread_mutex_unlock(&g_packmu);
        if (last) pack_free(s.pack, fence);
        return;
    }
    if (s.import) {   // Lichii: an import (import_seg): nothing to copy back, the pages are the guest's; its view goes with the memory (kept, as the memory, while the GPU may use it)
        alias_drop_buf(s.buf, 0, n);
        import_free_after(fence, s.buf, s.mem, s.view, n);
        return;
    }
    int waited = vka_wait_done(fence, vka_hang_ns()) && !vka_hung();
    alias_drop_buf(s.buf, 0, n);
#if !defined(_WIN32)   // (a placed segment: never there)
    prun pr[MAXRUN]; int npr = prot_runs(s.lo, s.hi, pr, MAXRUN), exact = prot_known(pr, &npr, s.lo, s.hi);
    swap_begin(s.lo, s.hi);
    prot_readonly(pr, npr);
    uint8_t *t = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (t != MAP_FAILED)
        for (int k = 0; k < npr; k++) {
            if (pr[k].prot < 0 || !(pr[k].prot & PROT_READ)) continue;
            for (uintptr_t a = pr[k].lo; a < pr[k].hi; a += 4096) {   // zero pages stay untouched (uncommitted)
                const uint64_t *w = (const uint64_t *)a; uint64_t o = 0; for (int j = 0; j < 512 && !o; j++) o |= w[j];
                if (o) memcpy(t + (a - s.lo), (const void *)a, 4096);
            }
        }
    unmap_placed(s.mem);   // the CPU mapping only: the GPU's stays with the allocation
    // DM_VK_UNPLACE_REMAP=1 (experiment, off): map the memory again where the driver likes, so that the address the driver keeps is outside the guest range, then move the
    // pages in before the free (no hole, if the driver's free takes down only its last map). Checked after the free: a range the free took down anyway is [RED]
    void *elsewhere = NULL;
    if (waited && t != MAP_FAILED && VKA_ENV("DM_VK_UNPLACE_REMAP", 0) && (vk.vkMapMemory(V.dev, s.mem, 0, VK_WHOLE_SIZE, 0, &elsewhere) || !elsewhere)) elsewhere = NULL;
    if (!elsewhere) seg_free(&s, waited, fence);
    // Open: from the driver's vkFreeMemory, which takes the range down (above), to this mremap the guest range has a hole, and another thread's mmap(NULL) (the driver's,
    // libc's malloc: calls this library does not see) could be given part of it. The window is the few microseconds between the two calls, and it cannot be closed here:
    // anything mapped into the range before the free (a reservation, these pages) is taken down by the free, and the free cannot wait until after (the bug above). What
    // is done: sw_hole_check reserves the range and says so ([RED]) when another mapping took part of it, which the mremap then replaces. A driver that keeps the range
    // reserved after an unmap with VK_MEMORY_UNMAP_RESERVE_BIT_EXT, as the extension specifies (the application owns the range from the unmap on), has no hole: the
    // mremap replaces that reservation. DM_VK_UNPLACE_REMAP is the experiment for a driver that does not (not yet tried on the phone)
    if (t != MAP_FAILED) sw_hole_check(s.lo, n, waited && !elsewhere, "giving back pool memory");
    if (t == MAP_FAILED || sw_mremap_to(t, n, s.lo) == MAP_FAILED) {
        VRED_ONCE("giving back pool memory %#lx+%#zx: no anonymous pages with its bytes (errno %d): they are lost", (unsigned long)s.lo, n, errno);
        if (t != MAP_FAILED) munmap(t, n);
        sw_mmap_fixed(s.lo, n);
    }
    if (elsewhere) {
        vk.vkUnmapMemory(V.dev, s.mem); seg_free(&s, waited, fence);
        if (msync((void *)s.lo, n, MS_ASYNC)) {   // the free took the range down after all: the bytes are lost
            static int nr; if (nr++ < 4) VRED("DM_VK_UNPLACE_REMAP: the driver's vkFreeMemory took down pool memory %#lx+%#zx after the anonymous pages moved in: the experiment fails on this driver (the bytes are lost)", (unsigned long)s.lo, n);
            sw_mmap_fixed(s.lo, n);
        } else { static int nl; if (!nl++) VLOG("DM_VK_UNPLACE_REMAP: pool memory %#lx+%#zx freed after the anonymous pages moved in, and the range stayed mapped", (unsigned long)s.lo, n); }
    }
    for (int k = 0; k < npr; k++) if (pr[k].prot >= 0 && pr[k].prot != (PROT_READ | PROT_WRITE)) sw_mprotect(pr[k].lo, pr[k].hi - pr[k].lo, pr[k].prot);
    swap_end_ok(t != MAP_FAILED && exact);   // (marked as well when a call failed, e.g. the mremap and its fallback map)
    swap_end();
    uint64_t left = vka_mem_placed_bytes(NULL);
    static int nlog; if (nlog++ < 4) VLOG("pool memory %#lx+%#zx given back as anonymous memory (%.2f GiB placed)", (unsigned long)s.lo, n, left / 1073741824.0);
#endif
}
static void unplace_all(segvec *v) { for (int i = 0; i < v->n; i++) { unplace(&v->s[i]); pend_done(v->s[i].lo, v->s[i].hi); } free(v->s); *v = (segvec){0}; }

// The segments one pool holds references on (by start)
typedef struct { uintptr_t *lo; int n, cap; } seglist;
static void sl_add(seglist *l, uintptr_t lo) { if (l->n == l->cap) { l->cap = l->cap ? l->cap * 2 : 2; l->lo = realloc(l->lo, (size_t)l->cap * sizeof *l->lo); } l->lo[l->n++] = lo; }
static int sl_has(const seglist *l, uintptr_t lo) { for (int i = 0; i < l->n; i++) if (l->lo[i] == lo) return 1; return 0; }
static int place_ref(uintptr_t lo, uintptr_t hi, VkDeviceSize *grow, seglist *l) { if (!place(lo, hi, grow)) return 0; sl_add(l, lo); return 1; }
// Make [lo, hi) GPU-visible: segments over what no segment covers yet, references on the ones that do, all listed in l. 0 = some part is not placed. Caller holds g_pl
// (so the table changes under no one else here: it is read without g_rw, and written under it), except while pend_wait waits: then the step starts again at a.
// A segment l lists already (a pool placed by parts holds its earlier parts there) takes no second reference
static int cover(uintptr_t lo, uintptr_t hi, seglist *l) {
    int ok = 1;
    for (uintptr_t a = lo; a < hi;) {
        int k = sg_find(a);
        if (k >= 0 && a < g_sg[k].hi) {
            if (!sl_has(l, g_sg[k].lo)) { if (!lock_whole()) pthread_rwlock_wrlock(&g_rw); g_sg[k].refs++; if (!lock_whole()) pthread_rwlock_unlock(&g_rw); sl_add(l, g_sg[k].lo); }
            a = g_sg[k].hi; continue;
        }
        uintptr_t e = k + 1 < g_nsg && g_sg[k + 1].lo < hi ? g_sg[k + 1].lo : hi;   // the gap up to the next segment
        VkDeviceSize grow = 0;
        if (pend_wait(a, e)) continue;
        if (place_ref(a, e, &grow, l)) { a = e; continue; }
        if (grow) {   // the driver wants more than the gap: take the bytes after it too, when nothing placed is there
            uintptr_t g = a + ((grow + pg_align() - 1) & ~(VkDeviceSize)(pg_align() - 1));
            if (k + 1 >= g_nsg || g_sg[k + 1].lo >= g) { if (pend_wait(a, g)) continue; if (place_ref(a, g, NULL, l)) { a = g; continue; } }
            VRED("pool memory %#lx+%#lx: the driver wants %llu bytes, which would overlap placed memory: not placed", (unsigned long)a, (unsigned long)(e - a), (unsigned long long)grow);
            ok = 0; a = e; continue;
        }
        uintptr_t piece = V.max_alloc ? (uintptr_t)V.max_alloc & ~(pg_align() - 1) : 0;
        if (V.udmabuf && (!piece || V.udmabuf_max < piece)) piece = (uintptr_t)V.udmabuf_max & ~(pg_align() - 1);   // (Lichii: one udmabuf holds at most that)
        if (piece && e - a > piece) {   // larger than one allocation can be: pieces of maxMemoryAllocationSize (a lookup answers within one piece)
            VLOG("pool memory %#lx+%#lx is larger than one allocation (or udmabuf): placed in pieces of %lu MiB", (unsigned long)a, (unsigned long)(e - a), (unsigned long)(piece >> 20));
            for (uintptr_t b = a; b < e; b += piece) ok &= place_ref(b, b + piece < e ? b + piece : e, NULL, l);
            a = e; continue;
        }
        ok = 0; a = e;
    }
    return ok;
}
// Drop a pool's references; segments no pool needs any more are given back. Caller holds g_pl and g_rw for writing
static void uncover(seglist *l, segvec *v) {
    for (int j = 0; j < l->n; j++) { int k = sg_find(l->lo[j]); if (k >= 0 && g_sg[k].lo == l->lo[j] && --g_sg[k].refs <= 0) detach(k, v); }
    free(l->lo); *l = (seglist){0};
}

// Without placed maps (an emulator's driver), host memory the GPU sees: one allocation of the guest type mapped wherever the driver maps it, entered as a segment at that address.
// For the selftest only (a game's pools must sit at their own addresses); it stays for the process's life
void *vka_mem_mapped(size_t n) {
    if (!vka_init()) return NULL;
    seg_t s = {.refs = 1 << 30}; void *p = NULL; VkMemoryRequirements mr;
    if (!(s.buf = seg_buffer(n, NULL))) return NULL;
    vk.vkGetBufferMemoryRequirements(V.dev, s.buf, &mr);
    VkMemoryAllocateFlagsInfo af = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = V.bda ? &af : NULL, .allocationSize = mr.size, .memoryTypeIndex = V.guest_type};
    if (V.guest_type == UINT32_MAX || !(mr.memoryTypeBits >> V.guest_type & 1) || vk.vkAllocateMemory(V.dev, &ai, NULL, &s.mem) || vk.vkBindBufferMemory(V.dev, s.buf, s.mem, 0)
        || vk.vkMapMemory(V.dev, s.mem, 0, VK_WHOLE_SIZE, 0, &p)) { vk.vkDestroyBuffer(V.dev, s.buf, NULL); if (s.mem) vk.vkFreeMemory(V.dev, s.mem, NULL); return NULL; }
    memset(p, 0, n);
    s.lo = (uintptr_t)p; s.hi = s.lo + n;
    if (V.bda) { VkBufferDeviceAddressInfo bdi = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = s.buf}; s.bda = vk.vkGetBufferDeviceAddress(V.dev, &bdi); }
    pthread_mutex_lock(&g_pl); pthread_rwlock_wrlock(&g_rw); sg_insert(&s); pthread_rwlock_unlock(&g_rw); pthread_mutex_unlock(&g_pl);
    return p;
}

// The host gives [lo, hi) back (heap shrink, UnmapPhysicalMemory). Pools live there are a game error: their segments are given back first (logged), then the host's own release runs
static void lazy_release_note(uintptr_t lo, uintptr_t hi);
int vka_mem_release(uintptr_t lo, uintptr_t hi) {
    if (!vka_ok() || hi <= lo) return 0;
    const uintptr_t len = hi - lo; lo = key(lo); hi = lo + len;
    segvec v = {0};
    pthread_mutex_lock(&g_pl); pthread_rwlock_wrlock(&g_rw);
    int k = sg_find(lo); if (k < 0 || g_sg[k].hi <= lo) k++;
    while (k < g_nsg && g_sg[k].lo < hi) {
        if (!g_sg[k].mem) { k++; continue; }   // (a virtual pool's alias: no memory of its own)
        static _Atomic int nred; if (atomic_fetch_add(&nred, 1) < 8) VRED("guest memory %#lx+%#lx is given back under live pool memory %#lx+%#lx: that memory leaves the GPU", (unsigned long)lo, (unsigned long)(hi - lo), (unsigned long)g_sg[k].lo, (unsigned long)(g_sg[k].hi - g_sg[k].lo));
        detach(k, &v);
    }
    pthread_rwlock_unlock(&g_rw); pthread_mutex_unlock(&g_pl);
    unplace_all(&v);
    lazy_release_note((uintptr_t)nvn_direct_host_of(lo), (uintptr_t)nvn_direct_host_of(lo) + (hi - lo));   // pools not placed yet (DM_VK_PLACE_LAZY) over the range: their storage leaves the guest too
    return 0;
}
// Lichii: the guest unmaps memory (Core::Memory::UnmapRegion): imports over it are given back before its pages can be reused (a hole punched under a live import leaves
// the GPU with the old pages). Then the replay's readers of guest storage (nvn_pool_use: texture uploads, which check that pages are mapped and then read
// them in place) are kept out until the pages are gone (nvn_direct_guest_unmap_done)
void nvn_pool_unmap(int on);   // hle_nvn.c
void nvn_direct_guest_unmap(uint64_t address, uint64_t size) { void fritchii_hitch_add(int, unsigned long long); const uint64_t t0 = mono_ns(); vka_mem_release((uintptr_t)address, (uintptr_t)(address + size)); nvn_pool_unmap(1); fritchii_hitch_add(8, mono_ns() - t0); }
void nvn_direct_guest_unmap_done(void) { nvn_pool_unmap(0); }

// The segments this thread found, by address block (the draws look up their vertex and uniform buffers, ~10 lookups a draw): valid while g_sg_gen stands.
// A segment is unplaced only after the last fence reserved has completed (unplace), so one still in a cache that the generation has not caught yet is not freed under
// a submission that uses it
enum { NLC = 1024 };   // direct-mapped by 64 KiB block of the address: the level's ~8,000 draws read buffers in ~1,000 segments
typedef struct { uint64_t gen; seg_t s[NLC]; } lcache;
static __thread lcache *t_lc;
// The recording thread's cache outside TLS: a __thread variable of a dlopen'ed library is reached through the dynamic TLS descriptor resolver at every access, and the
// lookups run ~10 times a draw (profile p2: the lookup 8 % of the replay thread, the resolver in it). The first thread that records a submission (vka_mem_rec_thread) owns it
// for the life of the process; any other thread keeps its own TLS cache, so the global one is only ever touched by its owner (DM_VK_LC_GLOBAL=0: TLS for every thread)
static lcache g_rlc; static _Atomic(void *) g_rlc_tp;
#if defined(_WIN32)   // Lichii: a thread-local variable's address names the thread there (clang targets no thread pointer for Windows)
static __thread char t_thread_id;
#define THREAD_POINTER() ((void *)&t_thread_id)
#else
#define THREAD_POINTER() __builtin_thread_pointer()
#endif
void vka_mem_rec_thread(void) {
    void *tp = THREAD_POINTER(), *none = NULL;
    if (!atomic_load_explicit(&g_rlc_tp, memory_order_relaxed) && VKA_ENV("DM_VK_LC_GLOBAL", 1)) atomic_compare_exchange_strong(&g_rlc_tp, &none, tp);
}
static const seg_t *lookup(uintptr_t a, seg_t *tmp) {   // the segment holding a, or NULL
    a = key(a);
    lcache *c;
    if (THREAD_POINTER() == atomic_load_explicit(&g_rlc_tp, memory_order_relaxed)) c = &g_rlc;
    else { c = t_lc; if (!c) c = t_lc = calloc(1, sizeof *c); }
    uint64_t gen = atomic_load_explicit(&g_sg_gen, memory_order_acquire);
    seg_t *e = c ? &c->s[(a >> 16) & (NLC - 1)] : NULL;
    if (e && c->gen == gen && a >= e->lo && a < e->hi) return e;
    if (pthread_rwlock_tryrdlock(&g_rw)) {   // contended: a table edit (or, under DM_VK_MEM_LOCK_WHOLE, a placement) holds it
        uint64_t t0 = mono_ns(); pthread_rwlock_rdlock(&g_rw);
        atomic_fetch_add_explicit(c == &g_rlc ? &g_lkw_rec_ns : &g_lkw_oth_ns, mono_ns() - t0, memory_order_relaxed); { void fritchii_hitch_add(int, unsigned long long); fritchii_hitch_add(9, mono_ns() - t0); }
    }
    gen = atomic_load_explicit(&g_sg_gen, memory_order_relaxed);
    int i = sg_find(a); const seg_t *r = NULL;
    if (i >= 0 && a < g_sg[i].hi) {
        *tmp = g_sg[i]; r = tmp;
        if (c) { if (c->gen != gen) { memset(c->s, 0, sizeof c->s); c->gen = gen; } *e = g_sg[i]; }
    }
    pthread_rwlock_unlock(&g_rw);
    return r;
}
static int aq_wait(uintptr_t lo, uintptr_t hi);   // (Placing off the game's threads, below)
static int addr_nw(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off, VkDeviceAddress *bda) {   // vka_addr without the wait for queued placements (this file's own asks)
    addr = key((uintptr_t)addr);
    seg_t tmp; const seg_t *g = lookup((uintptr_t)addr, &tmp);
    int ok = g && addr + len <= g->hi;
    if (ok) { if (buf) *buf = g->buf; if (off) *off = addr - g->lo + g->boff; if (bda) *bda = g->bda ? g->bda + (addr - g->lo) : 0; }
    return ok;
}
// Lichii: a miss over a pool whose placement is queued (EDEN_NX2_NVN_PLACE_ASYNC) waits for it and looks again: the game had the address before it handed the command over.
// It looks again whether it waited or not: the placer may have placed the pool and taken the ask off the queue between the miss and the wait
int vka_addr(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off, VkDeviceAddress *bda) {
    if (addr_nw(addr, len, buf, off, bda)) return 1;
    const uintptr_t k = key((uintptr_t)addr);
    aq_wait(k, k + (len ? len : 1));
    return addr_nw(addr, len, buf, off, bda);
}

// Diagnostics (DM_VK_NANSCAN): the segment holding addr and its neighbours
void vka_mem_describe(uint64_t addr, char *out, size_t n) {
    addr = key((uintptr_t)addr);
    pthread_rwlock_rdlock(&g_rw);
    int i = sg_find((uintptr_t)addr); size_t o = 0;
    o += (size_t)snprintf(out + o, n - o, "%d segments; ", g_nsg);
    for (int k = i - 1; k <= i + 1 && o < n; k++) if (k >= 0 && k < g_nsg)
        o += (size_t)snprintf(out + o, n - o, "%s[%#lx-%#lx refs %d mem %#llx] ", k == i ? "*" : "", (unsigned long)g_sg[k].lo, (unsigned long)g_sg[k].hi, g_sg[k].refs, (unsigned long long)(uintptr_t)g_sg[k].mem);
    pthread_rwlock_unlock(&g_rw);
}
uint64_t vka_addr_run(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off) {
    addr = key((uintptr_t)addr);
    seg_t tmp; const seg_t *g = lookup((uintptr_t)addr, &tmp); uint64_t n = 0;
    if (!g) { aq_wait((uintptr_t)addr, (uintptr_t)addr + 1); g = lookup((uintptr_t)addr, &tmp); }   // (a queued placement: as vka_addr)
    if (g) { n = g->hi - addr; if (n > len) n = len; *buf = g->buf; *off = addr - g->lo + g->boff; }
    return n;
}

// ---------- Virtual pools (hle_nvn.c vpool_map) ----------
// A sparse virtual pool's mapping request: [va, va+n) is [phys, phys+n) of a physical pool. Placed Vulkan memory cannot be mapped a second time at va (the placed map
// owns its range, and the Linux / Android drivers give no memfd), so the GPU side aliases instead: an alias segment over [va, va+n) that names the physical pool's
// segment buffer at phys's offset (boff) and its device address there. Lookups of va then answer with the physical memory, as the GPU's page table does on the Switch.
// The CPU never writes a virtual pool (no CPU access); the host reads its textures through the page table. An alias holds no memory and no reference: it goes with an
// unmap over it (phys NULL: the parts outside the unmap stay), or with the physical segment (unplace)
static void alias_cut(uintptr_t lo, uintptr_t hi) {   // caller holds g_pl and g_rw for writing: aliases over [lo, hi) removed, their parts outside it kept
    for (int i = 0; i < g_nsg; i++) {
        seg_t s = g_sg[i];
        if (s.mem || s.hi <= lo || s.lo >= hi) continue;   // (only aliases have no memory of their own)
        memmove(&g_sg[i], &g_sg[i + 1], (size_t)(g_nsg - i - 1) * sizeof *g_sg); g_nsg--; atomic_fetch_add(&g_sg_gen, 1);
        if (s.lo < lo) { seg_t a = s; a.hi = lo; sg_insert(&a); }
        if (s.hi > hi) { seg_t b = s; b.boff += hi - s.lo; if (b.bda) b.bda += hi - s.lo; b.lo = hi; sg_insert(&b); }
        i = -1;   // (the table moved)
    }
}
static void alias_drop_buf(VkBuffer buf, VkDeviceSize lo, VkDeviceSize hi) {   // the physical segment over [lo, hi) of buf is going: its aliases with it
    pthread_mutex_lock(&g_pl); pthread_rwlock_wrlock(&g_rw);
    for (int i = 0; i < g_nsg; i++) if (!g_sg[i].mem && g_sg[i].buf == buf && g_sg[i].boff >= lo && g_sg[i].boff < hi) { memmove(&g_sg[i], &g_sg[i + 1], (size_t)(g_nsg - i - 1) * sizeof *g_sg); g_nsg--; i--; atomic_fetch_add(&g_sg_gen, 1); }
    pthread_rwlock_unlock(&g_rw); pthread_mutex_unlock(&g_pl);
}
static void pool_need(const void *addr, uint64_t len, const char *why, int may_queue);   // (Pools below)
static pthread_mutex_t g_vrs = PTHREAD_MUTEX_INITIALIZER; static __thread int t_vrs;   // Lichii: (Virtual pools placed by what the GPU is given, below) t_vrs: this thread holds g_vrs
static int va_map(uintptr_t lo, uintptr_t hi, const void *phys);
void mtl_pool_alias(const void *va, uint64_t n, const void *phys) {
    uintptr_t lo = key((uintptr_t)va), hi = lo + n, pk = key((uintptr_t)phys);
    if (!vka_ok() || !n) return;
    const int vr = va_map(lo, hi, phys);   // Lichii: 1 = left to the GPU's asks (EDEN_NX2_NVN_PIN_LAZY); 0 = a virtual pool's range placed now, as below, under g_vrs
    if (vr > 0) return;
    if (phys) pool_need(phys, n, "a virtual pool's mapping", 0);   // (the physical pool placed first, here and now: the alias names its segment)
    pthread_mutex_lock(&g_pl); pthread_rwlock_wrlock(&g_rw);
    alias_cut(lo, hi);
    int ok = 1;
    // One alias a physical segment the range lies in: a physical pool placed in pieces (cover) takes one alias a piece (Lichii: 64 MiB udmabufs)
    for (uintptr_t p = pk, e = pk + n, v = lo; phys && p < e;) {
        int k = sg_find(p);
        if (k < 0 || !g_sg[k].mem || p >= g_sg[k].hi) { ok = 0; break; }
        uintptr_t q = g_sg[k].hi < e ? g_sg[k].hi : e; VkDeviceSize o = p - g_sg[k].lo;
        seg_t a = {v, v + (q - p), VK_NULL_HANDLE, g_sg[k].buf, g_sg[k].bda ? g_sg[k].bda + o : 0, 0, g_sg[k].boff + o, NULL};
        sg_insert(&a); v += q - p; p = q;
    }
    pthread_rwlock_unlock(&g_rw); pthread_mutex_unlock(&g_pl);
    if (!vr) { t_vrs = 0; pthread_mutex_unlock(&g_vrs); }
    static _Atomic uint64_t na, nf;
    if (phys && ok && atomic_fetch_add(&na, 1) == 0) VLOG("virtual pool pages %#lx+%#llx alias physical pool memory at %p for the GPU (later mappings not logged)", (unsigned long)lo, (unsigned long long)n, phys);
    if (!ok && atomic_fetch_add(&nf, 1) < 8) VRED("virtual pool pages %#lx+%#llx: the physical pool memory at %p is not all placed: the GPU does not see (all of) them", (unsigned long)lo, (unsigned long long)n, phys);
}

// The placed segments in address order (raw global memory's table, vka_draw.c gmem_map): at most max, the count returned
static void aq_wait_upto(void);   // (Placing off the game's threads, below)
int vka_mem_chunks(uint64_t *lo, uint64_t *hi, uint64_t *bda, int max) {
    aq_wait_upto();   // Lichii: shaders reach pools through this table, not a lookup: every placement queued before the submission being recorded is in it
    pthread_rwlock_rdlock(&g_rw);
    int n = 0; for (int i = 0; i < g_nsg && n < max; i++) if (g_sg[i].bda) { lo[n] = g_sg[i].lo; hi[n] = g_sg[i].hi; bda[n] = g_sg[i].bda; n++; }
    if (n == max && n < g_nsg) VRED_ONCE("more than %d placed segments: raw global memory sees the first %d", max, max);
    pthread_rwlock_unlock(&g_rw);
    return n;
}

// ---------- Pools ----------
// A pool becomes placed memory when the GPU is first given an address in it (mtl_pool_need: a buffer made on it, its buffer address, a texture's address, a linear texture,
// whose GPU content is copied back into the storage), not when the game makes it. Until then it stays anonymous guest memory, committed page by page as the CPU writes it:
// the replay reads textures from guest memory on the CPU (uploads into images of their own), and NVN hands the GPU no other address of a pool. Mario Kart World 1.8.0 makes
// 4,641 MiB of pools before its first frame, of which 765 MiB hold anything that is not zero: a 2.37 GiB texture heap that holds 349 MiB of textures and no buffer,
// 1,183 MiB of physical pools (GPU_NO_ACCESS) that only back virtual pools, 371 MiB of CPU_NO_ACCESS texture pools; placed at Initialize, all of it was committed
// (docs/reference/memory.md "Placed pools commit what the game only reserved"). DM_VK_PLACE_LAZY=0 places every pool at Initialize, as before.
// Large pools are placed by parts (vka_place.h): a pool of at least DM_VK_PLACE_PART_MB (1024; 0 = whole pools, as before) becomes placed memory granule by granule
// (DM_VK_PLACE_GRANULE_MB, 16, counted from the pool's start): the granules the GPU is given an address in, not the whole pool. Pokemon Pokopia makes a 3.4 GiB pool
// before its first frame and gives the GPU a buffer 38 MiB into it: placed whole, its 3.4 GiB of driver memory (committed when allocated) and the rest made the low-memory
// killer end the game before its first frame. NVN gives the GPU an address only by a buffer, a texture or the pool's own address (which places the rest of the pool),
// so a granule no buffer or texture lies in is one the GPU is never sent to. A range given to the GPU across a granule placed earlier and one placed now lies in two
// segments: lookups over the whole range fail there (vka_addr; runs, as for copies and uniform buffers, still work), [RED] once per pool
typedef struct { uintptr_t mem; uint64_t size; seglist segs; int lazy, part; uint64_t id, pbytes; uint32_t nparts, nspan; uint64_t *gmap; int held; } pool_ent;   // held: placing ahead left it to the lazy rule (vka_mem_place_stats)   // gmap: a pool placed by parts, one bit a granule placed (under g_pmu)   // lazy: 1 not (wholly) placed yet, 2 being placed (mtl_pool_need); part: placed by parts (pbytes placed so far, in nparts placements); id: unique (two pools may share a start)
static pool_ent *g_pool; static int g_npool, g_poolcap;
static pthread_mutex_t g_pmu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_lzcv = PTHREAD_COND_INITIALIZER;   // g_lzcv: a placement by mtl_pool_need ended
static _Atomic int g_nlazy; static uint64_t g_lazy_bytes, g_pool_id;   // pools not (wholly) placed yet and their bytes not placed (g_lazy_bytes, g_pool_id under g_pmu)
static _Atomic uint64_t g_lzgen = 1;   // bumped when a pool not placed yet comes (mtl_pool_add): mtl_pool_need's per-thread record of ranges with nothing left to place holds while it stands
static int lazy_on(void) { static int v = -1; if (v < 0) { v = VKA_ENV("DM_VK_PLACE_LAZY", 1) != 0; if (!v) VLOG("DM_VK_PLACE_LAZY=0: every memory pool is placed when it is made"); } return v; }
// Lichii: with udmabufs (RADV) a pool is placed in pieces of udmabuf_max (64 MiB) anyway, and no lookup answers across a piece's end (cover). Parts of that size from two
// pieces on (DM_VK_PLACE_PART_MB 128, DM_VK_PLACE_GRANULE_MB 64 there) end where the pieces do, so they add no range that fails, and only the pieces the GPU is given an
// address in pin guest pages and take GTT: Ocarina of Time's pools of 150-610 MiB were placed whole on the Deck
static int udmabuf_mb(void) { return V.udmabuf && V.udmabuf_max >= (2u << 20) ? (int)(V.udmabuf_max >> 20) : 0; }
static uint64_t part_min(void) { static int64_t v = -1; if (v < 0) { v = (int64_t)VKA_ENV("DM_VK_PLACE_PART_MB", udmabuf_mb() ? 2 * udmabuf_mb() : 1024) << 20; if (v < 0) v = 0; if (!v) VLOG("DM_VK_PLACE_PART_MB=0: every memory pool is placed whole"); } return (uint64_t)v; }
static uint64_t part_gran(void) {
    static int64_t v = -1;
    if (v < 0) { int64_t m = VKA_ENV("DM_VK_PLACE_GRANULE_MB", udmabuf_mb() ? udmabuf_mb() : 16); if (m < 1) m = 1; v = m << 20; uintptr_t al = pg_align(); v = (v + (int64_t)al - 1) & ~(int64_t)(al - 1); }
    return (uint64_t)v;
}
static int can_place(uint64_t size) { return size && vka_ok() && placed_on() && (V.placed || V.host_import); }
// Place [mem, mem+size) (page aligned out): its segments into *l (which may list some already: they take no second reference). Caller holds g_pl. *lg: the placed total
// crossed a 256 MiB step since the last line (*tot). *mine: the bytes this call placed
static int place_pool(uintptr_t mem, uint64_t size, seglist *l, int *lg, uint64_t *tot, uint64_t *mine_out) {
    mem = key(mem);
    uintptr_t al = pg_align(), lo = mem & ~(al - 1), hi = (mem + size + al - 1) & ~(al - 1);
    if (lock_whole()) pthread_rwlock_wrlock(&g_rw);
    // The placement's own time and bytes: from here (not the wait for another placement), less the time cover waited for give-backs (pend_wait, which lets other
    // placements run: their bytes are theirs)
    uint64_t b0 = t_place_bytes, tw = mono_ns(); t_pend_ns = 0;
    int placed = cover(lo, hi, l); *tot = g_placed_bytes;
    uint64_t mine = t_place_bytes - b0, waitns = t_pend_ns;
    if (*tot >= g_placed_logged + (256ull << 20) || *tot + (256ull << 20) <= g_placed_logged) { g_placed_logged = *tot; *lg = 1; }
    if (lock_whole()) pthread_rwlock_unlock(&g_rw);
    if (mine) { atomic_fetch_add(&g_place_bytes, mine); atomic_fetch_add(&g_place_n, 1); }
    atomic_fetch_add(&g_place_ns, mono_ns() - tw - waitns);
    if (mine_out) *mine_out = mine;
    return placed;
}
static void placed_line(uint64_t tot) {
    pthread_mutex_lock(&g_pmu); int n = g_npool, nl = atomic_load(&g_nlazy), np = 0; uint64_t lb = g_lazy_bytes;
    for (int i = 0; i < g_npool; i++) if (g_pool[i].lazy && g_pool[i].pbytes) np++;
    pthread_mutex_unlock(&g_pmu);
    VLOG("%.2f GiB of memory pools is placed Vulkan memory (%d pools whole, %d by parts; %d pools, %.2f GiB not placed: no GPU address taken in them yet)", tot / 1073741824.0, n - nl, np, nl, lb / 1073741824.0);
}
// Fritchii: pools placed ahead, on a thread of their own (FRITCHII_PLACE_AHEAD=0: off). A lazy pool is placed when the GPU is first given an address in it
// (mtl_pool_need), inside the game's NVN call: walking into a new area of Ocarina of Time streams in pools, and their placements (2-8 ms each) held up the game
// for half a second (37 fps). A whole pool is now placed right after the game makes it; one the game needs while it is being placed waits for that placement
// (mtl_pool_need). Pools placed by parts stay lazy
// Lichii: placing ahead places pools the lazy rule may never place (texture storage the replay reads on the CPU), and each pins its guest pages and takes GTT: on the
// Steam Deck 3991 pools, 3.1 GiB, were placed when the device was lost for want of memory. So it is off by default on an integrated GPU (FRITCHII_PLACE_AHEAD=1 turns it
// on), and elsewhere a pool is left to the lazy rule while the memory pressure (vka_dev.c) is at EDEN_NX2_NVN_AHEAD_PCT (default 50) or more: held back, counted, and
// counted again if the GPU is given an address in it later (vka_mem_place_stats)
enum { AHEAD_Q = 256 };
static const char *const k_why[] = {"placed ahead", "a buffer", "a buffer's address", "the pool's address", "a texture's address", "a linear texture", "a buffer texture", "a virtual pool's mapping"};
enum { NWHY = sizeof k_why / sizeof k_why[0] + 1 };   // (+ others)
static _Atomic uint64_t g_why_n[NWHY], g_why_b[NWHY], g_held_n, g_held_b, g_held_later_n, g_held_later_b;
static int why_of(const char *why) { for (int i = 0; i < NWHY - 1; i++) if (!strcmp(why, k_why[i])) return i; return NWHY - 1; }
static void ahead_hold(const void *mem, uint64_t size) {   // placing ahead leaves the pool to the lazy rule
    int found = 0;
    pthread_mutex_lock(&g_pmu);
    for (int i = 0; i < g_npool; i++) if (g_pool[i].mem == (uintptr_t)mem && g_pool[i].size == size && g_pool[i].lazy == 1 && !g_pool[i].part) { g_pool[i].held = 1; found = 1; break; }
    pthread_mutex_unlock(&g_pmu);
    if (found) { atomic_fetch_add(&g_held_n, 1); atomic_fetch_add(&g_held_b, size); }
}
static struct { const void *mem; uint64_t size; } g_ahead[AHEAD_Q];
static unsigned g_ahead_h, g_ahead_t; static int g_ahead_thr;
static pthread_mutex_t g_ahead_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_ahead_cv = PTHREAD_COND_INITIALIZER;
void mtl_pool_need(const void *addr, uint64_t len, const char *why);
static __thread int t_bg;   // Lichii: this thread places ahead or for the queue (Placing off the game's threads, below): it places itself and never waits for the queue
static void pool_need(const void *addr, uint64_t len, const char *why, int may_queue);
static void *ahead_main(void *arg) {
    (void)arg; t_bg = 1;
    for (;;) {
        pthread_mutex_lock(&g_ahead_mu);
        while (g_ahead_h == g_ahead_t) pthread_cond_wait(&g_ahead_cv, &g_ahead_mu);
        const void *mem = g_ahead[g_ahead_t % AHEAD_Q].mem; uint64_t size = g_ahead[g_ahead_t % AHEAD_Q].size; g_ahead_t++;
        pthread_mutex_unlock(&g_ahead_mu);
        if (vka_mem_pressure() >= VKA_ENV("EDEN_NX2_NVN_AHEAD_PCT", 50)) { ahead_hold(mem, size); continue; }
        pool_need(mem, size, k_why[0], 0);   // (a pool deleted meanwhile is not in the table: nothing to place)
    }
    return NULL;
}
static void ahead_push(const void *mem, uint64_t size) {
    static int on = -1;
    if (on < 0) { on = VKA_ENV("FRITCHII_PLACE_AHEAD", -1); if (on < 0) { on = !vka_integrated(); if (!on) VLOG("memory pools are not placed ahead on an integrated GPU: each is placed when the GPU is first given an address in it (FRITCHII_PLACE_AHEAD=1: ahead)"); } }
    if (!on) return;
    pthread_mutex_lock(&g_ahead_mu);
    if (!g_ahead_thr) { pthread_t t; g_ahead_thr = pthread_create(&t, NULL, ahead_main, NULL) ? -1 : 1; if (g_ahead_thr > 0) pthread_detach(t); }
    if (g_ahead_thr > 0 && g_ahead_h - g_ahead_t < AHEAD_Q) { g_ahead[g_ahead_h % AHEAD_Q].mem = mem; g_ahead[g_ahead_h % AHEAD_Q].size = size; g_ahead_h++; pthread_cond_signal(&g_ahead_cv); }
    pthread_mutex_unlock(&g_ahead_mu);
}
void mtl_pool_add(const void *mem, uint64_t size) {
    vka_init(); swap_hooks();
    int placed = 0, lg = 0, lazy = 0, part = 0; uint64_t t0 = mono_ns(), tot = 0; seglist l = {0};
    if (can_place(size) && lazy_on()) { lazy = 1; part = vkp_by_parts(size, part_min(), part_gran()); }
    else if (can_place(size)) { pthread_mutex_lock(&g_pl); placed = place_pool((uintptr_t)mem, size, &l, &lg, &tot, NULL); pthread_mutex_unlock(&g_pl); }
    else placed = addr_nw((uintptr_t)mem, size, NULL, NULL, NULL);   // the selftest's mapped allocation
    pthread_mutex_lock(&g_pmu);
    if (g_npool == g_poolcap) { g_poolcap = g_poolcap ? g_poolcap * 2 : 64; g_pool = realloc(g_pool, (size_t)g_poolcap * sizeof *g_pool); }
    g_pool[g_npool++] = (pool_ent){(uintptr_t)mem, size, l, lazy, part, ++g_pool_id, 0, 0, 0, part ? calloc((size_t)(size / part_gran() / 64 + 1), 8) : NULL, 0};
    if (lazy) { atomic_fetch_add(&g_nlazy, 1); g_lazy_bytes += size; atomic_fetch_add(&g_lzgen, 1); }
    static int nlog; int first = nlog++ < 8;
    pthread_mutex_unlock(&g_pmu);
    if (lazy && !part) ahead_push(mem, size);
    if (lazy) {
        static _Atomic int once, oncep;
        if (!atomic_exchange(&once, 1)) VLOG("memory pool %p+%#llx: placed when the GPU is first given an address in it (DM_VK_PLACE_LAZY)", mem, (unsigned long long)size);
        if (part && !atomic_exchange(&oncep, 1)) VLOG("memory pool %p+%#llx: placed by parts of %llu MiB, those the GPU is given an address in (pools of %llu MiB and more; DM_VK_PLACE_PART_MB, DM_VK_PLACE_GRANULE_MB)",
                                                      mem, (unsigned long long)size, (unsigned long long)(part_gran() >> 20), (unsigned long long)(part_min() >> 20));
        return;
    }
    VkDeviceAddress bda = 0; addr_nw((uintptr_t)mem, 1, NULL, NULL, &bda);
    if (!placed) { static _Atomic int nred; if (size && atomic_fetch_add(&nred, 1) < 8) VRED("memory pool %p+%#llx is not in placed memory: the GPU does not see it", mem, (unsigned long long)size); }
    else if (first) VLOG("memory pool %p+%#llx placed at device address %#llx (%.1f ms)", mem, (unsigned long long)size, (unsigned long long)bda, (mono_ns() - t0) / 1e6);
    if (lg) placed_line(tot);
}
// The GPU is given [addr, addr+len) (why: by what): every pool not placed yet that overlaps it is placed now, whole (its other addresses follow from this one), or, for a
// pool placed by parts, the granules [addr, addr+len) touches. Returns once they are placed, also when another thread is placing one of them (Lichii: on the game's
// threads, once they are queued: Placing off the game's threads, below)
// Ranges a thread asked for with nothing left to place (no pool not placed yet overlaps them, or the parts they touch are placed), while g_lzgen stands (direct-mapped by
// 64 KiB block): the asks that keep missing one placed segment (a buffer past its pool's end, one across two segments, a buffer of a sparse virtual pool) skip the scan of every pool
enum { NNEG = 64, NDONE = 8 };
// [a, e) of pool p (placed by parts) lies in granules all placed already: nothing to place, and no wait for a placement of another part (caller holds g_pmu)
static int parts_placed(const pool_ent *p, uintptr_t a, uintptr_t e) {
    if (!p->gmap) return 0;
    uint64_t g = part_gran(), s = a > p->mem ? a - p->mem : 0, t = (e < p->mem + p->size ? e : p->mem + p->size) - p->mem;
    if (t <= s) return 1;
    for (uint64_t k = s / g; k <= (t - 1) / g; k++) if (!(p->gmap[k >> 6] >> (k & 63) & 1)) return 0;
    return 1;
}
static void parts_mark(pool_ent *p, uintptr_t lo, uintptr_t hi) {   // caller holds g_pmu
    if (!p->gmap || hi <= lo) return;
    uint64_t g = part_gran();
    for (uint64_t k = (lo - p->mem) / g; k <= (hi - 1 - p->mem) / g; k++) p->gmap[k >> 6] |= 1ull << (k & 63);
}
typedef struct { uint64_t gen; uintptr_t a, e; } negent;
static __thread negent t_neg[NNEG];
static int aq_push(uintptr_t a, uintptr_t e, uintptr_t wlo, uintptr_t whi, const char *why);   // (Placing off the game's threads, below)
static _Atomic uint64_t g_gpl_n, g_gpl_ns;   // Lichii: asks on the game's threads that placed or waited for a placement, and their time (the 10 s line)
static int need_sync(uintptr_t a, uintptr_t e, const char *why, negent *ng, uint64_t gen);
static void va_need(uintptr_t addr, uint64_t len, const char *why, int may_queue);   // (Virtual pools placed by what the GPU is given, below)
static void pool_need(const void *addr, uint64_t len, const char *why, int may_queue) {
    va_need((uintptr_t)addr, len, why, may_queue);   // Lichii: an ask in a virtual pool places its pages pending there
    if (!atomic_load_explicit(&g_nlazy, memory_order_relaxed)) return;
    uintptr_t a = (uintptr_t)addr, e = a + (len ? len : 1);
    if (e < a) e = UINTPTR_MAX;
    if (addr_nw(a, e - a, NULL, NULL, NULL)) return;   // placed already (the common case: one lookup, cached per thread)
    negent *ng = &t_neg[(a >> 16) & (NNEG - 1)];
    uint64_t gen = atomic_load_explicit(&g_lzgen, memory_order_acquire);
    if (ng->gen == gen && a >= ng->a && e <= ng->e) return;
    // Lichii: on the game's threads the pools left to place are queued for the placer thread (EDEN_NX2_NVN_PLACE_ASYNC). Imports only: the guest's pages stay where
    // they are, so the CPU sees no change and only the GPU's lookups need the placement (they wait for it: vka_addr, vka_mem_chunks)
    if (may_queue && !vka_on_replay && !t_bg && V.host_import && VKA_ENV("EDEN_NX2_NVN_PLACE_ASYNC", 1)) {
        uintptr_t wlo = UINTPTR_MAX, whi = 0;   // the pools it may place
        pthread_mutex_lock(&g_pmu);
        for (int i = 0; i < g_npool; i++) if (g_pool[i].lazy && g_pool[i].mem < e && a < g_pool[i].mem + (g_pool[i].size ? g_pool[i].size : 1) && !parts_placed(&g_pool[i], a, e)) {
            if (g_pool[i].mem < wlo) wlo = g_pool[i].mem;
            if (g_pool[i].mem + (g_pool[i].size ? g_pool[i].size : 1) > whi) whi = g_pool[i].mem + (g_pool[i].size ? g_pool[i].size : 1);
        }
        if (whi <= wlo) *ng = (negent){gen, a, e};   // nothing to place (gen read before the scan)
        pthread_mutex_unlock(&g_pmu);
        if (whi <= wlo || aq_push(a, e, wlo, whi, why)) return;
    }
    const uint64_t t0 = mono_ns();
    if (need_sync(a, e, why, ng, gen) && !vka_on_replay && !t_bg) {   // Lichii: the game's threads' share (the slow-frame line, the 10 s line)
        const uint64_t dt = mono_ns() - t0;
        VKA_SC_ADD(VS_GPL_N, 1); VKA_SC_ADD(VS_GPL_NS, dt); atomic_fetch_add(&g_gpl_n, 1); atomic_fetch_add(&g_gpl_ns, dt);
    }
}
void mtl_pool_need(const void *addr, uint64_t len, const char *why) { pool_need(addr, len, why, 1); }
// The placements themselves (pool_need): 0 = nothing placed and no wait for another thread's placement
static int need_sync(uintptr_t a, uintptr_t e, const char *why, negent *ng, uint64_t gen) {
    uint64_t done[NDONE]; int ndone = 0, did = 0;   // pools placed by parts this call has placed its part of (each is still not wholly placed: the scan skips it)
    for (;;) {
        pthread_mutex_lock(&g_pmu);
        int k = -1, busy = 0;
        for (int i = 0; i < g_npool; i++) if (g_pool[i].lazy && g_pool[i].mem < e && a < g_pool[i].mem + (g_pool[i].size ? g_pool[i].size : 1)) {
            int skip = 0; for (int j = 0; j < ndone; j++) if (done[j] == g_pool[i].id) skip = 1;
            if (skip || parts_placed(&g_pool[i], a, e)) continue;
            if (g_pool[i].lazy == 2) busy = 1; else { k = i; break; }
        }
        if (k < 0 && busy) { const uint64_t w0 = now_ns(); pthread_cond_wait(&g_lzcv, &g_pmu); pthread_mutex_unlock(&g_pmu); VKA_SC_RADD(VS_PLACE_NS, now_ns() - w0); did++; continue; }
        if (k < 0) { *ng = (negent){gen, a, e}; pthread_mutex_unlock(&g_pmu); return did; }   // (gen read before the scan: a pool added since bumped it)
        if (ndone == NDONE) { pthread_mutex_unlock(&g_pmu); static _Atomic int nr; if (!atomic_fetch_add(&nr, 1)) VRED("the GPU is given %#lx+%#lx across more than %d memory pools placed by parts: the rest is not placed", (unsigned long)a, (unsigned long)(e - a), NDONE); return did; }
        did++;
        pool_ent pe = g_pool[k]; g_pool[k].lazy = 2;
        pthread_mutex_unlock(&g_pmu);
        uint64_t plo = pe.mem, phi = pe.mem + pe.size;
        int whole = !(pe.part && vkp_part(pe.mem, pe.size, a, e, part_gran(), &plo, &phi));
        seglist l = pe.segs; int lg = 0, span = 0; uint64_t tot = 0, t0 = mono_ns(), mine = 0;   // (l: the parts it holds already)
        const long ff = vka_fph_begin();
        pthread_mutex_lock(&g_pl);
        int placed = place_pool(plo, phi - plo, &l, &lg, &tot, &mine);
        if (placed && !whole) { uintptr_t sa = a > pe.mem ? a : pe.mem, se = e < pe.mem + pe.size ? e : pe.mem + pe.size; span = !addr_nw(sa, se - sa, NULL, NULL, NULL); }
        pthread_mutex_unlock(&g_pl);
        vka_fph_end(ff, VS_MAJF_PLACE); VKA_SC_RADD(VS_PLACE_N, 1); VKA_SC_RADD(VS_PLACE_NS, mono_ns() - t0);   // (Lichii: the slow-frame line)
        pthread_mutex_lock(&g_pmu);   // (mtl_pool_del waits while the pool is being placed: it is still in the table)
        uint32_t nparts = 0, nspan = 0; int was_held = 0;
        for (int i = 0; i < g_npool; i++) if (g_pool[i].id == pe.id) {
            pool_ent *p = &g_pool[i]; p->segs = l;
            if (placed && mine && p->held) { was_held = 1; p->held = 0; }
            if (whole && (placed || !pe.part)) { g_lazy_bytes -= pe.size - (pe.pbytes < pe.size ? pe.pbytes : pe.size); p->lazy = 0; atomic_fetch_sub(&g_nlazy, 1); }
            else {   // a part, or a whole placement of a pool placed by parts that failed: it stays not wholly placed, what was placed counted
                uint64_t m = mine < pe.size - p->pbytes ? mine : pe.size - p->pbytes; p->pbytes += m; g_lazy_bytes -= m; p->lazy = 1;
                if (placed && !whole) parts_mark(p, plo, phi);
            }
            if (mine) p->nparts++;
            if (span) p->nspan++;
            nparts = p->nparts; nspan = span ? p->nspan : 0;
            break;
        }
        if ((!whole || pe.part) && ndone < NDONE) done[ndone++] = pe.id;
        pthread_cond_broadcast(&g_lzcv);
        if (placed && mine) { int w = why_of(why); atomic_fetch_add(&g_why_n[w], 1); atomic_fetch_add(&g_why_b[w], mine); if (was_held) { atomic_fetch_add(&g_held_later_n, 1); atomic_fetch_add(&g_held_later_b, mine); } }
        static int nlog; int first = nlog++ < 8 || (whole && pe.pbytes);
        pthread_mutex_unlock(&g_pmu);
        if (!placed) { static _Atomic int nred; if (atomic_fetch_add(&nred, 1) < 8) VRED("memory pool %#lx+%#llx is not in placed memory: the GPU does not see it", (unsigned long)pe.mem, (unsigned long long)pe.size); }
        else if (whole && pe.pbytes) VLOG("memory pool %#lx+%#llx placed whole after %u parts (%.0f MiB) when the GPU was given %#lx+%#lx (%s; %.1f ms): ranges across the parts' ends lie in two segments",
                                         (unsigned long)pe.mem, (unsigned long long)pe.size, nparts, pe.pbytes / 1048576.0, (unsigned long)a, (unsigned long)(e - a), why, (mono_ns() - t0) / 1e6);
        else if (whole && first) VLOG("memory pool %#lx+%#llx placed when the GPU was given %#lx+%#lx (%s; %.1f ms)", (unsigned long)pe.mem, (unsigned long long)pe.size, (unsigned long)a, (unsigned long)(e - a), why, (mono_ns() - t0) / 1e6);
        else if (!whole && mine && (nparts <= 8 || !(nparts & 63)))
            VLOG("memory pool %#lx+%#llx: part %u, %#llx+%#llx (%.0f MiB), placed when the GPU was given %#lx+%#lx (%s; %.1f ms; %.0f MiB of the pool placed)", (unsigned long)pe.mem, (unsigned long long)pe.size, nparts,
                 (unsigned long long)plo, (unsigned long long)(phi - plo), mine / 1048576.0, (unsigned long)a, (unsigned long)(e - a), why, (mono_ns() - t0) / 1e6, (pe.pbytes + mine) / 1048576.0);
        if (span && nspan == 1) VRED("memory pool %#lx+%#llx (placed by parts): the GPU is given %#lx+%#lx (%s) across two of its parts: lookups over the whole range fail (draws that need it in one piece are skipped)",
                                     (unsigned long)pe.mem, (unsigned long long)pe.size, (unsigned long)a, (unsigned long)(e - a), why);
        if (lg) placed_line(tot);
    }
}
// ---------- Placing off the game's threads (Lichii) ----------
// A pool was placed inside the game's NVN call that first gave the GPU an address in it: on the Steam Deck an import costs about 0.65 ms a MiB (udmabuf, pin,
// vkAllocateMemory), and Ocarina of Time's file select places a 149 MiB pool in its first frame (95 ms of a 189 ms frame). EDEN_NX2_NVN_PLACE_ASYNC=1 (default, live):
// the ask is queued for the placer thread and the call returns at once. Nothing on the CPU needs the placement (an import leaves the guest's pages where they are);
// the GPU reaches a pool only through a lookup or the raw global memory table, and both wait for it:
// - a lookup that misses (vka_addr, vka_addr_run) over the pools a queued ask may place waits until that ask is done and looks again. The game had the address before
//   it handed over the command that uses it, so the ask is in the queue by then
// - vka_mem_chunks waits for every ask queued before the submission being recorded (its ticket: vka_mem_place_ticket at the push, vka_mem_place_upto at the replay).
//   gmem_map builds its kept table again when the ask now due (vka_mem_place_due) is newer than the last one the table holds
// Kept on the calling thread: the replay thread's own asks, a virtual pool's mapping placed whole (mtl_pool_alias reads the segments at once; its pages left pending by
// EDEN_NX2_NVN_PIN_LAZY are queued as asks are, see below), the placer's and the ahead thread's, and
// every ask with placed maps (the Android swap). A pool finalized while queued is not in the table when the placer gets to it; one being placed holds mtl_pool_del until
// it is (as for any placement on another thread). Waits are counted (the slow-frame line's `pool placement`, the 10 s line). The teardown stops the placer and joins it
// (aq_stop: the placement it is in ends, the asks left are dropped) before the table goes
typedef struct { uintptr_t a, e, wlo, whi; uint64_t tk; const char *why; int run; } areq;   // the ask (as given), the pools it may place (keyed, as lookups are), its ticket
static areq *g_aq; static int g_naq, g_aqcap, g_aq_thr, g_aq_stop; static uint64_t g_aq_tk; static pthread_t g_aq_t;   // asks queued or being placed, in order; the placer (under g_amu)
static _Atomic int g_aq_live; static _Atomic uint64_t g_aq_last;   // asks in g_aq; the last ticket given
static pthread_mutex_t g_amu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_aq_cv = PTHREAD_COND_INITIALIZER, g_aq_done = PTHREAD_COND_INITIALIZER;
static _Atomic uint64_t g_apq_n, g_apl_n, g_apl_ns, g_apw_n[2], g_apw_ns[2];   // asks queued, placed by the placer (n, ns), waits for it ([0] the replay's, [1] other threads')
static __thread uint64_t t_upto = UINT64_MAX;   // the replay thread: the ticket of the submission it records
uint64_t vka_mem_place_ticket(void) { return atomic_load_explicit(&g_aq_last, memory_order_acquire); }
void vka_mem_place_upto(uint64_t tk) { t_upto = tk; }
uint64_t vka_mem_place_due(void) { const uint64_t l = vka_mem_place_ticket(); return l < t_upto ? l : t_upto; }
static void *placer_main(void *arg) {
    (void)arg; t_bg = 1; pthread_setname_np(pthread_self(), "vk-place");
    for (;;) {
        pthread_mutex_lock(&g_amu);
        int i;
        for (;;) {
            if (g_aq_stop) { pthread_mutex_unlock(&g_amu); return NULL; }
            for (i = 0; i < g_naq && g_aq[i].run; i++) {}
            if (i < g_naq) break;
            pthread_cond_wait(&g_aq_cv, &g_amu);
        }
        g_aq[i].run = 1; const areq r = g_aq[i];
        pthread_mutex_unlock(&g_amu);
        const uint64_t t0 = mono_ns();
        pool_need((const void *)r.a, r.e - r.a, r.why, 0);
        const uint64_t dt = mono_ns() - t0;
        VKA_SC_ADD(VS_APL_N, 1); VKA_SC_ADD(VS_APL_NS, dt); atomic_fetch_add(&g_apl_n, 1); atomic_fetch_add(&g_apl_ns, dt);
        pthread_mutex_lock(&g_amu);
        for (i = 0; i < g_naq; i++) if (g_aq[i].tk == r.tk) { memmove(&g_aq[i], &g_aq[i + 1], (size_t)(g_naq - i - 1) * sizeof *g_aq); g_naq--; break; }
        atomic_store_explicit(&g_aq_live, g_naq, memory_order_release);
        pthread_cond_broadcast(&g_aq_done);
        pthread_mutex_unlock(&g_amu);
    }
    return NULL;
}
// 1 = queued (or the same ask waits in the queue already: its pools widened by these); 0 = no placer thread (or the teardown stopped it) or no room: the caller places
static int aq_push(uintptr_t a, uintptr_t e, uintptr_t wlo, uintptr_t whi, const char *why) {
    const uintptr_t klo = key(wlo), khi = klo + (whi - wlo);
    pthread_mutex_lock(&g_amu);
    if (!g_aq_thr && !g_aq_stop) {
        g_aq_thr = pthread_create(&g_aq_t, NULL, placer_main, NULL) ? -1 : 1;
        if (g_aq_thr > 0) VLOG("memory pools are placed on a thread of their own: the game's NVN calls queue them and return (EDEN_NX2_NVN_PLACE_ASYNC=0: in the call)");
        else VRED("no pool placer thread: pools are placed in the game's NVN calls");
    }
    if (g_aq_thr <= 0 || g_aq_stop) { pthread_mutex_unlock(&g_amu); return 0; }
    for (int i = 0; i < g_naq; i++) if (!g_aq[i].run && g_aq[i].a <= a && e <= g_aq[i].e) {   // (one not begun: its scan still comes, and sees what this one saw)
        if (klo < g_aq[i].wlo) g_aq[i].wlo = klo;
        if (khi > g_aq[i].whi) g_aq[i].whi = khi;
        pthread_mutex_unlock(&g_amu); return 1;
    }
    if (g_naq == g_aqcap) { int nc = g_aqcap ? 2 * g_aqcap : 64; areq *n = realloc(g_aq, (size_t)nc * sizeof *n); if (!n) { pthread_mutex_unlock(&g_amu); return 0; } g_aq = n; g_aqcap = nc; }
    g_aq[g_naq++] = (areq){a, e, klo, khi, ++g_aq_tk, why, 0};
    atomic_store_explicit(&g_aq_last, g_aq_tk, memory_order_release); atomic_store_explicit(&g_aq_live, g_naq, memory_order_release);
    pthread_cond_signal(&g_aq_cv);
    pthread_mutex_unlock(&g_amu);
    VKA_SC_ADD(VS_APQ_N, 1); atomic_fetch_add(&g_apq_n, 1);
    return 1;
}
// Wait while an ask over [lo, hi) (keyed) is queued or being placed (upto: or one with a ticket up to it); 1 = it waited. Never on the placer or the ahead thread
static int aq_wait_on(uintptr_t lo, uintptr_t hi, uint64_t upto) {
    if (t_bg || !atomic_load_explicit(&g_aq_live, memory_order_acquire)) return 0;
    uint64_t t0 = 0;
    pthread_mutex_lock(&g_amu);
    for (;;) {
        int hit = 0; for (int i = 0; i < g_naq && !hit; i++) hit = (g_aq[i].wlo < hi && lo < g_aq[i].whi) || g_aq[i].tk <= upto;
        if (!hit) break;
        if (!t0) t0 = mono_ns();
        pthread_cond_wait(&g_aq_done, &g_amu);
    }
    pthread_mutex_unlock(&g_amu);
    if (!t0) return 0;
    const uint64_t dt = mono_ns() - t0; const int o = !vka_on_replay;
    VKA_SC_ADD(VS_APW_N, 1); VKA_SC_ADD(VS_APW_NS, dt); atomic_fetch_add(&g_apw_n[o], 1); atomic_fetch_add(&g_apw_ns[o], dt);
    return 1;
}
static int aq_wait(uintptr_t lo, uintptr_t hi) { return aq_wait_on(lo, hi, 0); }
static void aq_wait_upto(void) { aq_wait_on(0, 0, t_upto); }
static void aq_stop(void) {   // (the teardown: the placer ends the placement it is in and exits before the table goes; the asks left are dropped and their waiters woken)
    pthread_mutex_lock(&g_amu);
    g_aq_stop = 1; const int thr = g_aq_thr > 0;
    pthread_cond_broadcast(&g_aq_cv);
    pthread_mutex_unlock(&g_amu);
    if (thr) pthread_join(g_aq_t, NULL);
    pthread_mutex_lock(&g_amu);
    if (g_naq) VLOG("teardown: %d pool placements left in the queue, not made", g_naq);
    free(g_aq); g_aq = NULL; g_naq = g_aqcap = 0; atomic_store_explicit(&g_aq_live, 0, memory_order_release);
    pthread_cond_broadcast(&g_aq_done);
    pthread_mutex_unlock(&g_amu);
}
// ---------- Virtual pools placed by what the GPU is given (Lichii) ----------
// A virtual pool's mapping placed the physical memory it names at once, whole (mtl_pool_alias): Ocarina of Time maps a 610 MiB physical pool into a virtual pool at its
// start, and on the Steam Deck the udmabufs pinned all of it, most of it pages the guest never touched (the pin allocates them, and pinned pages cannot be swapped). The GPU
// reaches a virtual pool only by an address the game was given in it (a buffer, its address, a texture's address, the pool's address: mtl_pool_need), as any pool.
// EDEN_NX2_NVN_PIN_LAZY=1 (default, live: mappings made from then on): a mapping aliases the physical memory placed already and leaves the rest pending. An ask in a
// virtual pool marks the granules it touches (part_gran, from the pool's start) asked, and pending pages in asked granules are placed and aliased: after the ask (on the
// game's threads queued for the placer, as pools are, so lookups and the raw global memory table wait for it), or at a later mapping into an asked granule (the pool's
// address asks the whole pool: its mappings are placed as before). The virtual pools' ranges come from hle_nvn.c (mtl_pool_vrange); a mapping outside them is placed
// at once. Lock order: g_vrs (one mapping or pending placement at a time), then g_pmu, g_pl, g_rw; g_vmu (the lists) is taken last
typedef struct { uintptr_t lo, hi; uint64_t *asked; } vres;   // a virtual pool's own range (keyed); asked: one bit a granule the GPU was given an address in
typedef struct { uintptr_t lo, hi; const uint8_t *ph; } vpend;   // [lo, hi) of a virtual pool is the memory at ph (as the front end passes it), not aliased yet
static vres *g_vr; static int g_nvr, g_vrcap; static vpend *g_vp; static int g_nvp, g_vpcap;   // (under g_vmu)
static _Atomic uintptr_t g_vr_lo = UINTPTR_MAX, g_vr_hi;   // the ranges' bounds: asks elsewhere skip the lists
static _Atomic uint64_t g_vp_put, g_vp_placed;   // bytes left pending at mappings, and placed since (the 10 s line)
static pthread_mutex_t g_vmu = PTHREAD_MUTEX_INITIALIZER;
static int pin_lazy(void) {
    if (!V.host_import || !lazy_on() || !VKA_ENV("EDEN_NX2_NVN_PIN_LAZY", 1)) return 0;
    static _Atomic int once; if (!atomic_exchange(&once, 1)) VLOG("virtual pool mappings: the physical memory they name is placed when the GPU is first given an address in it (EDEN_NX2_NVN_PIN_LAZY=0: at the mapping)");
    return 1;
}
static int vr_of(uintptr_t a) { for (int i = 0; i < g_nvr; i++) if (a >= g_vr[i].lo && a < g_vr[i].hi) return i; return -1; }   // caller holds g_vmu
static int vr_asked(const vres *v, uintptr_t a) { const uint64_t k = (a - v->lo) / part_gran(); return v->asked[k >> 6] >> (k & 63) & 1; }
static uintptr_t vr_next(const vres *v, uintptr_t a) { const uint64_t g = part_gran(); return v->lo + ((a - v->lo) / g + 1) * g; }   // the next granule's start
static void vp_add(uintptr_t lo, uintptr_t hi, const uint8_t *ph) {   // caller holds g_vmu
    if (g_nvp == g_vpcap) {
        const int nc = g_vpcap ? 2 * g_vpcap : 16; vpend *n = realloc(g_vp, (size_t)nc * sizeof *n);
        if (!n) { VRED_ONCE("virtual pool pages %#lx+%#lx: no memory to keep them pending: the GPU does not see them", (unsigned long)lo, (unsigned long)(hi - lo)); return; }
        g_vp = n; g_vpcap = nc;
    }
    g_vp[g_nvp++] = (vpend){lo, hi, ph};
}
static void vp_cut(uintptr_t lo, uintptr_t hi) {   // pending pages over [lo, hi) dropped (caller holds g_vmu)
    for (int i = 0; i < g_nvp; i++) {
        const vpend p = g_vp[i];
        if (p.hi <= lo || p.lo >= hi) continue;
        g_vp[i--] = g_vp[--g_nvp];
        if (p.lo < lo) vp_add(p.lo, lo, p.ph);
        if (p.hi > hi) vp_add(hi, p.hi, p.ph + (hi - p.lo));
    }
}
// The first pending piece in [a, e) that lies in asked granules, into [*lo, *hi) and *ph; 0 = none (caller holds g_vmu)
static int vp_next(uintptr_t a, uintptr_t e, uintptr_t *lo, uintptr_t *hi, const uint8_t **ph) {
    for (int i = 0; i < g_nvp; i++) {
        const vpend *p = &g_vp[i]; const int r = vr_of(p->lo);
        uintptr_t s = p->lo > a ? p->lo : a; const uintptr_t t = p->hi < e ? p->hi : e;
        if (r < 0 || s >= t) continue;
        const vres *v = &g_vr[r];
        while (s < t && !vr_asked(v, s)) s = vr_next(v, s);
        if (s >= t) continue;
        uintptr_t u = s; while (u < t && vr_asked(v, u)) u = vr_next(v, u);
        *lo = s; *hi = u < t ? u : t; *ph = p->ph + (s - p->lo);
        return 1;
    }
    return 0;
}
// Aliases over [lo, hi) of the physical segments from pk (keyed) on, one a segment as mtl_pool_alias makes them; one that continues an alias before or after it within the
// same segment is merged with it (lookups across granules placed at different times answer in one piece). 0 = a part is not placed (no alias from there). Caller holds
// g_pl and g_rw for writing, and no alias lies over [lo, hi)
static int alias_same(const seg_t *a, const seg_t *b, const seg_t *s) {   // b continues a, both within the physical segment s
    return !a->mem && !b->mem && a->hi == b->lo && a->buf == s->buf && b->buf == s->buf && a->boff + (a->hi - a->lo) == b->boff && a->boff >= s->boff && b->boff + (b->hi - b->lo) <= s->boff + (s->hi - s->lo);
}
static int alias_put(uintptr_t lo, uintptr_t hi, uintptr_t pk) {
    for (uintptr_t p = pk, e = pk + (hi - lo), v = lo; p < e;) {
        const int k = sg_find(p);
        if (k < 0 || !g_sg[k].mem || p >= g_sg[k].hi) return 0;
        const seg_t s = g_sg[k]; const uintptr_t q = s.hi < e ? s.hi : e; const VkDeviceSize o = p - s.lo;
        const seg_t a = {v, v + (q - p), VK_NULL_HANDLE, s.buf, s.bda ? s.bda + o : 0, 0, s.boff + o, NULL};
        int i = sg_find(v);
        if (i >= 0 && alias_same(&g_sg[i], &a, &s)) { g_sg[i].hi = a.hi; atomic_fetch_add(&g_sg_gen, 1); }
        else { sg_insert(&a); i = sg_find(v); }
        if (i + 1 < g_nsg && alias_same(&g_sg[i], &g_sg[i + 1], &s)) {
            g_sg[i].hi = g_sg[i + 1].hi; memmove(&g_sg[i + 1], &g_sg[i + 2], (size_t)(g_nsg - i - 2) * sizeof *g_sg); g_nsg--; atomic_fetch_add(&g_sg_gen, 1);
        }
        v += q - p; p = q;
    }
    return 1;
}
// Pending pages in asked granules of [a, e): their physical memory placed, then aliased (caller holds g_vrs)
static void va_resolve(uintptr_t a, uintptr_t e, const char *why) {
    for (;;) {
        uintptr_t lo, hi; const uint8_t *ph;
        pthread_mutex_lock(&g_vmu); const int f = vp_next(a, e, &lo, &hi, &ph); pthread_mutex_unlock(&g_vmu);
        if (!f) return;
        const uint64_t t0 = mono_ns();
        pool_need(ph, hi - lo, k_why[7], 0);
        pthread_mutex_lock(&g_pl); pthread_rwlock_wrlock(&g_rw);
        const int ok = alias_put(lo, hi, key((uintptr_t)ph));
        pthread_rwlock_unlock(&g_rw); pthread_mutex_unlock(&g_pl);
        pthread_mutex_lock(&g_vmu); vp_cut(lo, hi); pthread_mutex_unlock(&g_vmu);
        atomic_fetch_add(&g_vp_placed, hi - lo);
        static _Atomic int nl, nf;
        if (!ok && atomic_fetch_add(&nf, 1) < 8) VRED("virtual pool pages %#lx+%#lx: the physical pool memory at %p is not all placed (or its pool went): the GPU does not see (all of) them", (unsigned long)lo, (unsigned long)(hi - lo), (const void *)ph);
        else if (ok && atomic_fetch_add(&nl, 1) < 8) VLOG("virtual pool pages %#lx+%#lx placed when the GPU was given an address in their granules (%s; %.1f ms)", (unsigned long)lo, (unsigned long)(hi - lo), why, (mono_ns() - t0) / 1e6);
    }
}
// pool_need's first step: an ask in a virtual pool's range marks its granules asked (not on the placer: it runs asks marked already, and mappings' placements), and
// places the pending pages there (queued on the game's threads, as pool_need does)
static void va_need(uintptr_t addr, uint64_t len, const char *why, int may_queue) {
    const uintptr_t k = key(addr), ke = k + (len ? len : 1);
    if (k >= atomic_load_explicit(&g_vr_hi, memory_order_relaxed) || ke <= atomic_load_explicit(&g_vr_lo, memory_order_relaxed) || ke < k || t_vrs) return;
    uintptr_t ga = 0, ge = 0, lo, hi; const uint8_t *ph; int any = 0;
    pthread_mutex_lock(&g_vmu);
    for (int i = 0; i < g_nvr; i++) {
        const vres *v = &g_vr[i];
        if (ke <= v->lo || k >= v->hi) continue;
        const uintptr_t s = k > v->lo ? k : v->lo, t = ke < v->hi ? ke : v->hi; const uint64_t g = part_gran(), k0 = (s - v->lo) / g, k1 = (t - 1 - v->lo) / g;
        if (!t_bg) for (uint64_t j = k0; j <= k1; j++) v->asked[j >> 6] |= 1ull << (j & 63);
        ga = v->lo + k0 * g; ge = v->lo + (k1 + 1) * g; if (ge > v->hi) ge = v->hi;
        any = vp_next(ga, ge, &lo, &hi, &ph);
        break;   // (the ranges are disjoint)
    }
    pthread_mutex_unlock(&g_vmu);
    if (!any) return;
    if (may_queue && !vka_on_replay && !t_bg && VKA_ENV("EDEN_NX2_NVN_PLACE_ASYNC", 1) && aq_push(ga, ge, ga, ge, why)) return;
    pthread_mutex_lock(&g_vrs); t_vrs = 1; va_resolve(ga, ge, why); t_vrs = 0; pthread_mutex_unlock(&g_vrs);
}
// mtl_pool_alias's first step: -1 = not in a virtual pool's range (as before); 0 = in one, its pending pages over [lo, hi) dropped and g_vrs held (the caller aliases
// now, as before, and lets go of it); 1 = done: the physical memory placed already aliased, the rest pending, and placed now where the granules were asked
static int va_map(uintptr_t lo, uintptr_t hi, const void *phys) {
    if (lo >= atomic_load_explicit(&g_vr_hi, memory_order_relaxed) || hi <= atomic_load_explicit(&g_vr_lo, memory_order_relaxed)) return -1;
    pthread_mutex_lock(&g_vrs); t_vrs = 1;
    pthread_mutex_lock(&g_vmu); const int r = vr_of(lo), in = r >= 0 && hi <= g_vr[r].hi; if (in) vp_cut(lo, hi); pthread_mutex_unlock(&g_vmu);
    if (!in) { t_vrs = 0; pthread_mutex_unlock(&g_vrs); return -1; }
    if (!phys || !pin_lazy()) return 0;
    const uintptr_t pk = key((uintptr_t)phys); uint64_t now = 0, left = 0;
    pthread_mutex_lock(&g_pl); pthread_rwlock_wrlock(&g_rw);
    alias_cut(lo, hi);
    for (uintptr_t v = lo; v < hi;) {
        const uintptr_t p = pk + (v - lo); const int k = sg_find(p);
        if (k >= 0 && g_sg[k].mem && p < g_sg[k].hi) {   // placed already: aliased now
            uintptr_t q = lo + (g_sg[k].hi - pk); if (q > hi) q = hi;
            alias_put(v, q, p);   // (the segment holds all of it)
            now += q - v; v = q; continue;
        }
        uintptr_t q = hi; if (k + 1 < g_nsg && g_sg[k + 1].lo - pk < hi - lo) q = lo + (g_sg[k + 1].lo - pk);   // up to the next segment
        pthread_mutex_lock(&g_vmu); vp_add(v, q, (const uint8_t *)phys + (v - lo)); pthread_mutex_unlock(&g_vmu);
        left += q - v; v = q;
    }
    pthread_rwlock_unlock(&g_rw); pthread_mutex_unlock(&g_pl);
    atomic_fetch_add(&g_vp_put, left);
    static _Atomic int nl; if (atomic_fetch_add(&nl, 1) < 4) VLOG("virtual pool pages %#lx+%#lx mapped to physical pool memory at %p: %.0f MiB of it placed already and aliased, %.0f MiB left until the GPU is given an address in them",
                                                               (unsigned long)lo, (unsigned long)(hi - lo), phys, now / 1048576.0, left / 1048576.0);
    pthread_mutex_lock(&g_vmu); uintptr_t a, b; const uint8_t *ph; const int ask = left && vp_next(lo, hi, &a, &b, &ph); pthread_mutex_unlock(&g_vmu);
    if (ask && !(!vka_on_replay && !t_bg && VKA_ENV("EDEN_NX2_NVN_PLACE_ASYNC", 1) && aq_push(lo, hi, lo, hi, k_why[7]))) va_resolve(lo, hi, k_why[7]);
    t_vrs = 0; pthread_mutex_unlock(&g_vrs);
    return 1;
}
// hle_nvn.c: a virtual pool's own range is reserved (on) or goes (off, after its mappings were taken down)
void mtl_pool_vrange(const void *base, uint64_t len, int on) {
    if (!len || (on && !vka_init())) return;
    const uintptr_t lo = key((uintptr_t)base), hi = lo + len;
    pthread_mutex_lock(&g_vrs);   // (no placement of its pending pages runs while it goes)
    pthread_mutex_lock(&g_vmu);
    if (on) {
        uint64_t *m = calloc((size_t)(len / part_gran() / 64 + 1), 8);
        if (m && g_nvr == g_vrcap) { const int nc = g_vrcap ? 2 * g_vrcap : 16; vres *n = realloc(g_vr, (size_t)nc * sizeof *n); if (n) { g_vr = n; g_vrcap = nc; } }
        if (m && g_nvr < g_vrcap) g_vr[g_nvr++] = (vres){lo, hi, m};
        else free(m);   // (not tracked: its mappings are placed at once)
    } else {
        vp_cut(lo, hi);
        for (int i = 0; i < g_nvr; i++) if (g_vr[i].lo == lo) { free(g_vr[i].asked); g_vr[i--] = g_vr[--g_nvr]; }
    }
    uintptr_t a = UINTPTR_MAX, b = 0; for (int i = 0; i < g_nvr; i++) { if (g_vr[i].lo < a) a = g_vr[i].lo; if (g_vr[i].hi > b) b = g_vr[i].hi; }
    atomic_store(&g_vr_lo, a); atomic_store(&g_vr_hi, b);
    pthread_mutex_unlock(&g_vmu);
    pthread_mutex_unlock(&g_vrs);
}
// A physical pool goes: its pages pending in virtual pools with it (as the aliases of its segments go with them)
static void va_drop_phys(uintptr_t mem, uint64_t size) {
    pthread_mutex_lock(&g_vmu);
    for (int i = 0; i < g_nvp; i++) {
        const vpend p = g_vp[i]; const uintptr_t s = (uintptr_t)p.ph, t = s + (p.hi - p.lo);
        if (t <= mem || s >= mem + size) continue;
        vp_cut(p.lo + (s < mem ? mem - s : 0), p.hi - (t > mem + size ? t - (mem + size) : 0)); i = -1;
    }
    pthread_mutex_unlock(&g_vmu);
}
static void lazy_release_note(uintptr_t lo, uintptr_t hi) {
    pthread_mutex_lock(&g_pmu);   // pools not placed yet (DM_VK_PLACE_LAZY) over the range: their storage leaves the guest too
    for (int i = 0; i < g_npool; i++) if (g_pool[i].lazy && g_pool[i].mem < hi && lo < g_pool[i].mem + g_pool[i].size) {
        static _Atomic int nred; if (atomic_fetch_add(&nred, 1) < 8) VRED("guest memory %#lx+%#lx is given back under live pool memory %#lx+%#llx (not placed): its textures read zeros there", (unsigned long)lo, (unsigned long)(hi - lo), (unsigned long)g_pool[i].mem, (unsigned long long)g_pool[i].size);
    }
    pthread_mutex_unlock(&g_pmu);
}
void mtl_pool_del(const void *mem) {
    pool_ent e = {0};
    pthread_mutex_lock(&g_pmu);
    for (int i = 0; i < g_npool; i++) if (g_pool[i].mem == (uintptr_t)mem) {
        if (g_pool[i].lazy == 2) { pthread_cond_wait(&g_lzcv, &g_pmu); i = -1; continue; }   // being placed (mtl_pool_need): its segments are given back below once it is
        e = g_pool[i]; g_pool[i] = g_pool[--g_npool];
        if (e.lazy == 1) { atomic_fetch_sub(&g_nlazy, 1); g_lazy_bytes -= e.size - (e.pbytes < e.size ? e.pbytes : e.size); }   // (a pool placed by parts: its parts are in segs)
        break;
    }
    pthread_mutex_unlock(&g_pmu);
    if (e.size) va_drop_phys(e.mem, e.size);   // Lichii
    free(e.gmap);
    if (!e.segs.n) { free(e.segs.lo); return; }
    segvec v = {0}; uint64_t t0 = mono_ns();
    pthread_mutex_lock(&g_pl); pthread_rwlock_wrlock(&g_rw); uncover(&e.segs, &v); pthread_rwlock_unlock(&g_rw); pthread_mutex_unlock(&g_pl);
    unplace_all(&v);
    atomic_fetch_add(&g_give_ns, mono_ns() - t0);
}
// Lichii: for the 10 s memory line (vka_tex.c vka_tex_budget): the bytes placed by what the GPU was given (counted when a placement made new memory), what placing ahead
// held back and how much of that the GPU took later, the pools placed by parts and what is placed of them, the whole pools not placed
void vka_mem_place_stats(char *o, size_t n) {
    static const char *const name[NWHY] = {"ahead", "buffers", "buffer addresses", "pool addresses", "texture addresses", "linear textures", "buffer textures", "virtual pool mappings", "other"};
    size_t k = (size_t)snprintf(o, n, "pools placed for:");
    for (int i = 0; i < NWHY && k < n; i++) if (atomic_load(&g_why_n[i])) k += (size_t)snprintf(o + k, n - k, " %s %llu (%.0f MiB),", name[i], (unsigned long long)atomic_load(&g_why_n[i]), atomic_load(&g_why_b[i]) / 1048576.0);
    int np = 0, nl = 0; uint64_t pb = 0, ps = 0, lb = 0;
    pthread_mutex_lock(&g_pmu);
    for (int i = 0; i < g_npool; i++) { const pool_ent *p = &g_pool[i]; if (p->part) { np++; pb += p->lazy ? p->pbytes : p->size; ps += p->size; } else if (p->lazy) { nl++; lb += p->size; } }
    pthread_mutex_unlock(&g_pmu);
#if !defined(_WIN32)
    if (k < n && atomic_load(&g_ub_bytes)) k += (size_t)snprintf(o + k, n - k, " pinned by udmabufs %.0f MiB, of it never touched by the guest before %.0f MiB (the pin allocated it);",
                                                                  atomic_load(&g_ub_bytes) / 1048576.0, atomic_load(&g_ub_new) / 1048576.0);
#endif
    if (k < n && atomic_load(&g_vp_put)) {   // Lichii: virtual pool pages left until the GPU is given an address in them (EDEN_NX2_NVN_PIN_LAZY)
        uint64_t now = 0; pthread_mutex_lock(&g_vmu); for (int i = 0; i < g_nvp; i++) now += g_vp[i].hi - g_vp[i].lo; pthread_mutex_unlock(&g_vmu);
        k += (size_t)snprintf(o + k, n - k, " virtual pool pages not placed at their mapping %.0f MiB, of them placed since %.0f MiB, not placed now %.0f MiB;",
                              atomic_load(&g_vp_put) / 1048576.0, atomic_load(&g_vp_placed) / 1048576.0, now / 1048576.0);
    }
    if (k < n) k += (size_t)snprintf(o + k, n - k, " held back from placing ahead %llu (%.0f MiB), of them placed later %llu (%.0f MiB); by parts (from %llu MiB, %llu MiB granules) %d pools, %.0f of %.0f MiB placed; %d whole pools not placed (%.0f MiB)",
                        (unsigned long long)atomic_load(&g_held_n), atomic_load(&g_held_b) / 1048576.0, (unsigned long long)atomic_load(&g_held_later_n), atomic_load(&g_held_later_b) / 1048576.0,
                        (unsigned long long)(part_min() >> 20), (unsigned long long)(part_gran() >> 20), np, pb / 1048576.0, ps / 1048576.0, nl, lb / 1048576.0);
    // Lichii: where pools were placed since the start (Placing off the game's threads)
    if (k < n) snprintf(o + k, n - k, "; placed in the game's calls %llu in %.0f ms; queued for the placer %llu, placed there %llu in %.0f ms; waits for the placer: the replay %llu in %.0f ms, other threads %llu in %.0f ms",
                        (unsigned long long)atomic_load(&g_gpl_n), atomic_load(&g_gpl_ns) / 1e6, (unsigned long long)atomic_load(&g_apq_n), (unsigned long long)atomic_load(&g_apl_n), atomic_load(&g_apl_ns) / 1e6,
                        (unsigned long long)atomic_load(&g_apw_n[0]), atomic_load(&g_apw_ns[0]) / 1e6, (unsigned long long)atomic_load(&g_apw_n[1]), atomic_load(&g_apw_ns[1]) / 1e6);
}
// The live memory pools (the frame capture's regions, vka_capture.c): at most max of them, the count returned
int vka_pools(uint64_t *lo, uint64_t *size, int max) {
    pthread_mutex_lock(&g_pmu);
    int n = g_npool; for (int i = 0; i < n && i < max; i++) { lo[i] = g_pool[i].mem; size[i] = g_pool[i].size; }
    pthread_mutex_unlock(&g_pmu);
    return n;
}
int vka_pool_bda(uint64_t addr, VkDeviceAddress *bda) { VkDeviceAddress b = 0; if (!vka_addr(addr, 1, NULL, NULL, &b) || !b) return 0; *bda = b; return 1; }
void mtl_alias_drop_pool(const void *pool) { (void)pool; }
int mtl_addr(uint64_t addr, uint64_t len, void **buf, uint64_t *off) {
    VkBuffer b; VkDeviceSize o;
    if (!vka_addr(addr, len, &b, &o, NULL)) { if (off) *off = 0; return 0; }
    if (buf) *buf = (void *)b; if (off) *off = o; return 1;
}
uint64_t vka_mem_placed_nolock(void) { return g_placed_bytes; }
uint64_t vka_mem_placed_bytes(uint64_t *peak) { pthread_rwlock_rdlock(&g_rw); uint64_t n = g_placed_bytes; if (peak) *peak = g_placed_peak; pthread_rwlock_unlock(&g_rw); return n; }

// The hook hle_svc.c calls when it gives guest memory back (weak no-op there for the Apple builds; its region and open hooks stay the weak no-ops)
int dm_gfx_guest_release(uintptr_t lo, uintptr_t hi) { return vka_mem_release(lo, hi); }

// Lichii: the teardown (vka_dev.c vka_destroy): every import and pack, the views of guest memory under them, udmabuf's device
void vka_mem_destroy(void) {
    aq_stop();   // (the placer joined: nothing imports while the table, the pools and udmabuf go)
    pthread_mutex_lock(&g_pl); pthread_rwlock_wrlock(&g_rw);
    for (int i = 0; i < g_nsg; i++) {
        seg_t *s = &g_sg[i];
        if (!s->mem) continue;   // (an alias: the memory is its physical segment's)
        if (s->pack) {   // (the pack goes with its last segment)
            if (!--s->pack->members) { vk.vkDestroyBuffer(V.dev, s->pack->buf, NULL); vk.vkFreeMemory(V.dev, s->pack->mem, NULL); free(s->pack); }
            continue;
        }
        vk.vkDestroyBuffer(V.dev, s->buf, NULL); vk.vkFreeMemory(V.dev, s->mem, NULL);
        if (s->view) nvn_direct_unmap_view(s->view, s->hi - s->lo);
    }
    free(g_sg); g_sg = NULL; g_nsg = 0;
    pthread_rwlock_unlock(&g_rw); pthread_mutex_unlock(&g_pl);
    pthread_mutex_lock(&g_pmu);
    for (int i = 0; i < g_npool; i++) { free(g_pool[i].gmap); free(g_pool[i].segs.lo); }
    free(g_pool); g_pool = NULL; g_npool = 0;
    pthread_mutex_unlock(&g_pmu);
    free(g_pend);
    pthread_mutex_lock(&g_vmu);
    for (int i = 0; i < g_nvr; i++) free(g_vr[i].asked);
    free(g_vr); g_vr = NULL; g_nvr = g_vrcap = 0; free(g_vp); g_vp = NULL; g_nvp = g_vpcap = 0;
    atomic_store(&g_vr_lo, UINTPTR_MAX); atomic_store(&g_vr_hi, 0);
    pthread_mutex_unlock(&g_vmu);
#if !defined(_WIN32)
    free(g_ul);
    if (V.udmabuf) close(V.udmabuf_fd);
#endif
    free(t_lc); t_lc = NULL;
}
#endif
