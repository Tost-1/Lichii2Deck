// From Banana Native (github.com/hugorosario/BananaNative, Android port of github.com/seedds/nxnative by seedds), MIT: see LICENSE in src/video_core/nvn_direct/bananative.
// Image memory: small images share 64 MiB blocks instead of a VkDeviceMemory each (android/PORTING.md, NVN → Vulkan replay, Textures).
// Every image had a dedicated allocation of its own. Beside the placed pool segments (vka_mem.c) that runs into the device's maxMemoryAllocationCount: Mario Kart World's
// image allocations all failed from about 2,300 images on (beside 1,732 segments, "-2; 262 MiB in images", small images too), and Donkey Kong Bananza keeps about 7,200.
// The count problem is thousands of small images, so only an image under VKA_IMEM_MAX (4 MiB) whose memory requirements neither require nor prefer a dedicated allocation
// (VkMemoryDedicatedRequirements) takes space in a block of its memory type: exactly the 256-byte units its size needs, at its alignment, first fit (vka_extents.h). Larger
// images, the ones the driver wants dedicated, every image with DM_VK_IMGMEM=0, and an image whose block could not be allocated keep a dedicated allocation as before.
// Only optimal-tiling images live in the blocks, so bufferImageGranularity (which separates linear from optimal resources) does not apply between them.
// Memory overhead: block space no image uses is committed memory too (the "free in blocks" of the stats line), which matters to a game near the low-memory killer (Donkey Kong
// Bananza: 8.07 GB RSS, killed at about 9.2 GB); an earlier version rounded every image up to a power of two (a third more for mipped textures, up to half for 8-16 MiB ones).
// Lifetime: as before, an image's memory is given back in img_destroy, which runs once the GPU is done with the image (vka_after), after vkDestroyImage. A block with no image
// left is freed, except one empty block a memory type keeps for the next images. The 64 MiB vkAllocateMemory runs outside the lock (other threads' allocations and frees go on).
// Large never-written GPU-content images instead alias one zeroed allocation per create info (vka_imem_bind_zero; vka_tex.c "Zero-shared images")
#if defined(__ANDROID__)
#include "vka.h"
#include "vka_extents.h"
#include "vka_zshare.h"
#include <stdlib.h>
#include <sys/mman.h>

#define UNIT 256ull
#define BLOCK (64ull << 20)
#define VKA_IMEM_MAX (4ull << 20)            // images from 4 MiB take the large blocks (Fritchii)
#define BIG_BLOCK ((uint64_t)VKA_ENV("FRITCHII_IMEM_BIG_MB", 256) << 20)   // (Fritchii: the large blocks' size, a test switch)
#define VKA_IMEM_BIG (64ull << 20)           // Fritchii: images of at least 64 MiB keep their own allocation (a dedicated vkAllocateMemory per image blocked the replay thread ~12% of a camera turn in OoT)
typedef struct iblock { struct iblock *next; VkDeviceMemory dm; uint32_t type, list, src; uint64_t size; vke_list free; } iblock;   // (src, in the pool: 0 made ahead, 1 kept, 2 refilled)
// Lichii: images with attachment use (render targets, and the few uncompressed textures that may be drawn into) take blocks of their own (vka_imem_rt). Ocarina of
// Time makes hundreds of targets at an area change and lets them go together, while its textures live on: in shared blocks the targets' room stayed allocated around
// the textures left in each block (225-940 MiB free in blocks on the Steam Deck, blocks under half used holding idle targets beside live textures). Apart, the targets'
// blocks empty together and go back to the driver. EDEN_NX2_NVN_IMEM_RT_BLOCKS=0 (live, for the images made from then on): one set of blocks for all, as before
static iblock *g_blocks[4 * VK_MAX_MEMORY_TYPES];   // by (memory type * 2 + size class (0: 64 MiB blocks, 1: 256 MiB blocks)) * 2 + kind (1: attachment use)
static pthread_mutex_t g_imu = PTHREAD_MUTEX_INITIALIZER;
// Stats (under g_imu): blocks, images in blocks (count, units' bytes, the images' own sizes), dedicated allocations (count, bytes), blocks freed, block allocations that failed;
// Lichii: blocks' and runs' bytes by kind
static struct { uint64_t blocks, runs, run_bytes, req_bytes, ded, ded_bytes, freed, fail, block_bytes, kb[2], kr[2]; } S;
_Thread_local int vka_imem_rt;
static int rt_blocks(void) { return VKA_ENV("EDEN_NX2_NVN_IMEM_RT_BLOCKS", 1) != 0; }   // (a block keeps its list: one made before a change is freed into it)
_Atomic uint64_t vka_imem_allocs[2];   // Lichii: allocations begun, ended (vka_sub_mark)
static VkResult alloc_mem(const VkMemoryAllocateInfo *ai, VkDeviceMemory *dm) {
    atomic_fetch_add_explicit(&vka_imem_allocs[0], 1, memory_order_relaxed);
    const VkResult r = vk.vkAllocateMemory(V.dev, ai, NULL, dm);
    atomic_fetch_add_explicit(&vka_imem_allocs[1], 1, memory_order_relaxed);
    return r;
}

// Shared memory for the image (it fits a block): 1, or 0 (a dedicated allocation)
static int sharable(VkImage img, uint32_t type, const VkMemoryRequirements *mr) {
    const uint64_t lim = VKA_ENV("FRITCHII_IMEM_BIG", 1) && BIG_BLOCK <= V.max_alloc ? VKA_IMEM_BIG : VKA_IMEM_MAX;
    if (!VKA_ENV("DM_VK_IMGMEM", 1) || mr->size >= lim || mr->alignment > VKA_IMEM_MAX || type >= VK_MAX_MEMORY_TYPES || BLOCK > V.max_alloc
        || !vk.vkGetImageMemoryRequirements2) return 0;
    VkMemoryDedicatedRequirements dr = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 r2 = {VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &dr};
    VkImageMemoryRequirementsInfo2 ri = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, NULL, img};
    vk.vkGetImageMemoryRequirements2(V.dev, &ri, &r2);
    return !dr.prefersDedicatedAllocation && !dr.requiresDedicatedAllocation;
}
static void ahead_trade(uint64_t bytes);
static VkResult dedicated(VkImage img, uint32_t type, const VkMemoryRequirements *mr, vka_imem *m) {   // as before: one allocation for the image
    ahead_trade(mr->size);
    VkMemoryDedicatedAllocateInfo dai = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .image = img};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &dai, .allocationSize = mr->size, .memoryTypeIndex = type};
    VkResult r; const uint64_t t0 = now_ns();
    r = alloc_mem(&ai, &m->dm); VKA_SC_ADD(VS_DED_N, 1); VKA_SC_ADD(VS_DED_NS, now_ns() - t0);   // (Lichii: the slow-frame line)
    if (r) { m->dm = VK_NULL_HANDLE; return r; }
    if ((r = vk.vkBindImageMemory(V.dev, img, m->dm, 0))) { vk.vkFreeMemory(V.dev, m->dm, NULL); m->dm = VK_NULL_HANDLE; return r; }
    m->size = mr->size;
    pthread_mutex_lock(&g_imu); S.ded++; S.ded_bytes += mr->size; pthread_mutex_unlock(&g_imu);
    return VK_SUCCESS;
}
static int take(iblock *b, uint32_t n, uint32_t al, const VkMemoryRequirements *mr, vka_imem *m) {   // n units of b (caller holds g_imu): 1, or 0 when they do not fit
    int64_t u = vke_alloc(&b->free, n, al);
    if (u < 0) return 0;
    S.runs++; S.run_bytes += n * UNIT; S.req_bytes += mr->size; S.kr[b->list & 1] += n * UNIT;
    m->dm = b->dm; m->off = (uint64_t)u * UNIT; m->blk = b; m->units = n; m->size = mr->size;
    return 1;
}

// Fritchii: the fullest block with room first (FRITCHII_IMEM_BEST_FIT=0: first fit, newest block first). With first fit, Ocarina of Time's camera turns spread
// the live render targets over many blocks as older images went, and those blocks stayed allocated at 10-40% use (1.7 GB free in blocks): the fullest first
// keeps the emptier blocks emptying, and blocks_compact (vka_tex.c) gives them back
static int take_best(uint32_t list, uint32_t n, uint32_t al, const VkMemoryRequirements *mr, vka_imem *m) {   // (caller holds g_imu)
    static int best = -1; if (best < 0) best = VKA_ENV("FRITCHII_IMEM_BEST_FIT", 1);
    if (!best) { for (iblock *b = g_blocks[list]; b; b = b->next) if (take(b, n, al, mr, m)) return 1; return 0; }
    iblock *c[128]; int nc = 0;
    for (iblock *b = g_blocks[list]; b && nc < 128; b = b->next) if (b->free.used + n <= b->size / UNIT) c[nc++] = b;
    for (int i = 1; i < nc; i++) { iblock *x = c[i]; int j = i - 1; while (j >= 0 && c[j]->free.used < x->free.used) { c[j + 1] = c[j]; j--; } c[j + 1] = x; }
    for (int i = 0; i < nc; i++) if (take(c[i], n, al, mr, m)) return 1;
    for (iblock *b = g_blocks[list]; b; b = b->next) { int listed = 0; for (int i = 0; i < nc; i++) listed |= c[i] == b; if (!listed && take(b, n, al, mr, m)) return 1; }   // (beyond 128 blocks)
    return 0;
}

// Fritchii: one spare block per memory type and size class, allocated ahead on a thread of its own (FRITCHII_IMEM_SPARE=0: off). A camera turn in Ocarina of Time streams
// ~3 GB of textures in a few seconds: each new 256 MiB block's vkAllocateMemory held up the replay thread. A list that takes its spare asks for the next one
// Lichii: spares also while memory is tight (they were off then, and the Steam Deck was tight for good: single 64 MiB allocations held the replay thread for up to
// 1.4 s while the kernel found the pages), EDEN_NX2_NVN_IMEM_SPARES (live, default 1, at most 4) a list. A list asks for them at its first new block and again as soon as
// one is taken. With none ready, a texture that may wait for the streaming budget waits for one instead (vka_imem_may_wait: vka_imem_bind returns VK_NOT_READY, and
// vka_tex.c holds every such texture back until the spare is there, vka_imem_waiting); an image that cannot wait takes the spare being made if one is (counted), else
// allocates in line (counted: "in line" in the stats and the slow-frame line). EDEN_NX2_NVN_SPARES_TIGHT=0: none while memory is tight, as before; EDEN_NX2_NVN_IMEM_WAIT=0:
// no image waits for a spare, not even for one being made (in line, as before)
enum { NSPARE = 4, NLIST = 2 * VK_MAX_MEMORY_TYPES };
static iblock *g_spare[NLIST][NSPARE]; static int g_nspare[NLIST]; static uint64_t g_spare_size[NLIST]; static uint8_t g_spare_want[NLIST], g_spare_busy[NLIST], g_spare_mw[NLIST];
static pthread_mutex_t g_smu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_scv = PTHREAD_COND_INITIALIZER, g_sdone = PTHREAD_COND_INITIALIZER; static int g_spare_thr;
static _Atomic int g_mwait;   // lists a texture is waiting on (g_spare_mw set)
static struct { uint64_t made, made_ns, made_max, taken, failed, inl, inl_ns, inl_max, waits, wait_ns, held; } SP;   // (under g_smu, inl under g_imu)
_Thread_local int vka_imem_may_wait, vka_imem_refused;
static int spares_want(void) { int n = VKA_ENV("EDEN_NX2_NVN_IMEM_SPARES", 1); return n < 0 ? 0 : n > NSPARE ? NSPARE : n; }
static void mw_clear(int l) { if (g_spare_mw[l]) { g_spare_mw[l] = 0; atomic_fetch_sub(&g_mwait, 1); } }   // (caller holds g_smu)
// Lichii: image memory made ahead (EDEN_NX2_NVN_IMEM_AHEAD_MB, live; default 3712 for Ocarina of Time on a small device, else 0): 64 MiB blocks of the memory type of the
// first block asked for, made by the spare thread from then on while the system has more than EDEN_NX2_NVN_IMEM_AHEAD_FLOOR_MB (live, default 2048) available, and taken
// before any spare. Ocarina of Time's first turn after its load made 2.6 GiB of blocks in 20 s on the Steam Deck while the system swapped; amdgpu makes a block under a
// lock its command submission takes, so every vkQueueSubmit over 50 ms in that turn (29, 7.1 s in all) waited exactly as long as a spare block being made (up to 0.8 s).
// Made at the start, they are allocated while memory is free. Until taken they do not count in the pressure (vka_mem_pressure_update). 0 live: the untaken ones given back
static iblock *g_ahead; static uint32_t g_ahead_type = UINT32_MAX; static _Atomic uint64_t g_ahead_held;
static struct { uint64_t made, bytes, ns, max, taken, back, stop_avail; int stop; } AH;   // (under g_smu) stop: 1 the floor, 2 memory tight, 3 an allocation failed
static uint64_t ahead_target(void) {
    static int def = -1; if (def < 0) { int fritchii_oot_title(void); def = fritchii_oot_title() && vka_small_device() ? 3712 : 0; }
    const int mb = VKA_ENV("EDEN_NX2_NVN_IMEM_AHEAD_MB", def); return mb > 0 ? (uint64_t)mb << 20 : 0;
}
static int ahead_want(void) { return g_ahead_type != UINT32_MAX && !AH.stop && AH.bytes + BLOCK <= ahead_target(); }   // (caller holds g_smu)
// Lichii: the blocks made ahead are the pool of spare blocks of their memory type (g_ahead) while EDEN_NX2_NVN_IMEM_AHEAD_MB is set. Once all made ahead were taken (about 87 s
// into Ocarina of Time on the Steam Deck), emptied blocks were freed and new ones made while the system swapped, up to 406 ms each, and the submissions beside one waited as
// long (on the spare thread or in line alike: amdgpu makes a block under a lock its command submission takes). Now an emptied block of that memory type goes back to the pool
// while the blocks and the pool together stay within EDEN_NX2_NVN_IMEM_KEEP_MB (live; default 4096; -1: the ahead budget; 0: freed as before), and beyond it while the pool holds
// fewer than twice EDEN_NX2_NVN_IMEM_LOW_WATER blocks (live, default 2, at most 16; 0: none, and no refill): a block is made again only when the images need more than the
// pool and the lists hold. Under the mark the spare thread makes the pool's next 64 MiB block (refilled), and an image that finds the pool empty waits for that block
// instead of allocating in line. Neither at EDEN_NX2_NVN_SPARE_DROP_PCT pressure, where vka_imem_spares_drop gives the pool back
static struct { uint64_t kept, kept_bytes, made, ns, max, failed, taken[3]; int stop; } PL;   // (under g_smu) stop: a refill failed (tried again after the next block taken from the pool; the lists' own spares meanwhile)
static uint8_t g_pool_busy;   // the spare thread makes a block for the pool now (under g_smu)
static int pool_low_water(void) { int n = VKA_ENV("EDEN_NX2_NVN_IMEM_LOW_WATER", 2); return n < 0 ? 0 : n > 16 ? 16 : n; }
static uint64_t pool_keep_bytes(void) { const int mb = VKA_ENV("EDEN_NX2_NVN_IMEM_KEEP_MB", 4096); return mb < 0 ? ahead_target() : (uint64_t)mb << 20; }
static int pool_room(void) { return vka_mem_pressure() < VKA_ENV("EDEN_NX2_NVN_SPARE_DROP_PCT", 95); }
static int pool_under(int blocks) { return vka_imem_ahead_bytes() < (uint64_t)blocks * BLOCK; }
static int refill_want(void) { return g_ahead_type != UINT32_MAX && ahead_target() && !PL.stop && !ahead_want() && pool_low_water() && pool_under(pool_low_water()) && pool_room(); }   // (caller holds g_smu)
// A block into the pool (caller holds g_smu): 1, or 0 when the caller frees it. blocks: the bytes of the blocks in the lists without b. how: 1 emptied (counted), 0 a block
// made and not needed (both within the budget), 2 a block taken from the pool and not needed (back as it was)
static int pool_put(iblock *b, uint64_t blocks, int how) {
    if (!ahead_target() || b->type != g_ahead_type || !b->dm || !pool_room()) return 0;
    const uint64_t keep = pool_keep_bytes();
    if (how != 2 && (!keep || (blocks + vka_imem_ahead_bytes() + b->size > keep && !pool_under(2 * pool_low_water())))) return 0;
    if (how != 2) b->src = 1;
    if (how == 1) { PL.kept++; PL.kept_bytes += b->size; b->free.f[0] = (vke_ext){0, b->free.units}; b->free.nf = 1; }   // (whole again: units a lost free left out)
    b->next = g_ahead; g_ahead = b; atomic_fetch_add(&g_ahead_held, b->size);
    pthread_cond_broadcast(&g_sdone);   // (an image waiting for a refill takes this one)
    return 1;
}
static iblock *pool_pop(uint32_t type, uint64_t need) {   // a pool block of the memory type with room for need bytes (caller holds g_smu; NULL: none)
    if (type != g_ahead_type) return NULL;
    for (iblock **p = &g_ahead; *p; p = &(*p)->next) if ((*p)->size >= need) {
        iblock *b = *p; *p = b->next; b->next = NULL; atomic_fetch_sub(&g_ahead_held, b->size); AH.taken++; PL.taken[b->src < 3 ? b->src : 0]++; PL.stop = 0;
        if (refill_want()) pthread_cond_signal(&g_scv);
        return b;
    }
    return NULL;
}
static void pool_landed(uint32_t type) {   // a block for the pool made or not (caller holds g_smu): textures held back for a spare of the type try again, waiters look
    for (int l = 0; l < NLIST; l++) if ((uint32_t)l / 2 == type) mw_clear(l);
    pthread_cond_broadcast(&g_sdone);
}
// Lichii: before a dedicated allocation of a block's size or more while the system's available memory is low, untaken blocks made ahead of as many bytes are given back first
// (EDEN_NX2_NVN_IMEM_AHEAD_TRADE, live, default 0; 1: on), so the kernel finds the new allocation's pages free instead of reclaiming for them on the replay thread: in Ocarina of
// Time's first turn one 297 MiB image took 1.8 s there while the system swapped, with blocks made ahead still untaken. Given back, they are not made again. Off by
// default: on the Steam Deck it gave back 12 blocks (768 MiB) in the load, the blocks made ahead ran out sooner, and the image blocks made later were made while
// the system swapped (one 284 ms in line on the replay thread, one 346 ms beside a submission), where they had been taken from the blocks made ahead
static struct { uint64_t n, bytes, allocs; } TR;   // (under g_smu)
static void ahead_trade(uint64_t bytes) {
    if (bytes < BLOCK || !vka_imem_ahead_bytes() || VKA_ENV("EDEN_NX2_NVN_IMEM_AHEAD_TRADE", 0) <= 0 || !vka_mem_sys_low()) return;
    iblock *gone = NULL; uint64_t got = 0;
    pthread_mutex_lock(&g_smu);
    while (g_ahead && got < bytes) { iblock *b = g_ahead; g_ahead = b->next; b->next = gone; gone = b; got += b->size; atomic_fetch_sub(&g_ahead_held, b->size); TR.n++; TR.bytes += b->size; }
    if (gone) TR.allocs++;
    pthread_mutex_unlock(&g_smu);
    for (iblock *b = gone, *nx; b; b = nx) { nx = b->next; vk.vkFreeMemory(V.dev, b->dm, NULL); vke_fini(&b->free); free(b); }
}
// Lichii: room made before a block allocation of the spare thread while the system's available memory is low (EDEN_NX2_NVN_IMEM_ROOM, live, default 1): the block's size of
// anonymous memory written and given back, so the kernel reclaims for it here, before amdgpu takes the lock its submissions wait for, and finds the block's pages free
static struct { uint64_t n, ns; } RM;   // (under g_smu)
static uint64_t room_make(uint64_t bytes) {   // the time it took (0: not made)
    if (VKA_ENV("EDEN_NX2_NVN_IMEM_ROOM", 1) <= 0 || !vka_mem_sys_low()) return 0;
    const uint64_t t0 = now_ns();
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return 0;
    madvise(p, bytes, MADV_NOHUGEPAGE);   // (no compaction for huge pages)
    if (madvise(p, bytes, 23 /* MADV_POPULATE_WRITE, Linux 5.14 */)) for (uint64_t o = 0; o < bytes; o += 4096) ((volatile uint8_t *)p)[o] = 1;
    munmap(p, bytes);
    return now_ns() - t0;
}
static iblock *block_new(uint32_t type, uint64_t bsize, uint64_t *ns, uint64_t *room) {   // a block allocated here (the spare thread), NULL when it could not be
    *room = room_make(bsize);
    iblock *nb = calloc(1, sizeof *nb);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = bsize, .memoryTypeIndex = type};
    const uint64_t t0 = now_ns();
    int ok = nb && vke_init(&nb->free, (uint32_t)(bsize / UNIT)) && !alloc_mem(&ai, &nb->dm);
    *ns = now_ns() - t0;
    if (nb && !ok) { vke_fini(&nb->free); free(nb); nb = NULL; }
    if (nb) nb->size = bsize;   // (its own size: the list's may change with the pressure meanwhile)
    return nb;
}
static void *spare_main(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk-imem-spare");
    pthread_mutex_lock(&g_smu);
    for (;;) {
        int l = 0; for (; l < NLIST && !(g_spare_want[l] && g_nspare[l] < spares_want()); l++) {}
        if (l == NLIST && ahead_want()) {   // (Lichii: no spare asked for: the next block ahead)
            const uint32_t type = g_ahead_type; g_pool_busy = 1;
            pthread_mutex_unlock(&g_smu);
            const uint64_t av = vka_mem_sys_avail(), fl = (uint64_t)VKA_ENV("EDEN_NX2_NVN_IMEM_AHEAD_FLOOR_MB", 2048) << 20;
            const int stop = av && av < fl + BLOCK ? 1 : vka_mem_tight() ? 2 : 0;
            uint64_t dt = 0, rm = 0; iblock *nb = stop ? NULL : block_new(type, BLOCK, &dt, &rm);
            pthread_mutex_lock(&g_smu);
            g_pool_busy = 0;
            if (rm) { RM.n++; RM.ns += rm; }
            if (nb) { nb->type = type; nb->src = 0; nb->next = g_ahead; g_ahead = nb; AH.made++; AH.bytes += BLOCK; AH.ns += dt; if (dt > AH.max) AH.max = dt; atomic_fetch_add(&g_ahead_held, BLOCK); }
            else { AH.stop = stop ? stop : 3; AH.stop_avail = av; }
            pool_landed(type);
            continue;
        }
        if (l == NLIST && refill_want()) {   // (Lichii: the pool under its low-water mark: its next block, off the replay thread)
            const uint32_t type = g_ahead_type; g_pool_busy = 1;
            pthread_mutex_unlock(&g_smu);
            uint64_t dt = 0, rm = 0; iblock *nb = block_new(type, BLOCK, &dt, &rm);
            pthread_mutex_lock(&g_smu);
            g_pool_busy = 0;
            if (rm) { RM.n++; RM.ns += rm; }
            if (nb) { nb->type = type; nb->src = 2; nb->next = g_ahead; g_ahead = nb; atomic_fetch_add(&g_ahead_held, nb->size); PL.made++; PL.ns += dt; if (dt > PL.max) PL.max = dt;
                      VKA_SC_ADD(VS_PLM_N, 1); VKA_SC_ADD(VS_PLM_NS, dt); }
            else { PL.failed++; PL.stop = 1; }
            pool_landed(type);
            continue;
        }
        if (l == NLIST) { pthread_cond_wait(&g_scv, &g_smu); continue; }
        const uint64_t bsize = g_spare_size[l]; g_spare_busy[l] = 1;
        pthread_mutex_unlock(&g_smu);
        uint64_t dt = 0, rm = 0; iblock *nb = block_new((uint32_t)l / 2, bsize, &dt, &rm);
        pthread_mutex_lock(&g_smu);
        if (rm) { RM.n++; RM.ns += rm; }
        g_spare_busy[l] = 0;
        if (nb) { g_spare[l][g_nspare[l]++] = nb; SP.made++; SP.made_ns += dt; if (dt > SP.made_max) SP.made_max = dt; VKA_SC_ADD(VS_SPM_N, 1); VKA_SC_ADD(VS_SPM_NS, dt); }
        else { SP.failed++; g_spare_want[l] = 0; }   // (asked for again at the next take)
        mw_clear(l);
        pthread_cond_broadcast(&g_sdone);
    }
    return NULL;
}
// The list's spare (NULL: none ready), and a request for the next. *wait: 1 = none ready and the caller may wait for it (vka_imem_may_wait)
static void spare_thread(void) { if (!g_spare_thr) { pthread_t t; g_spare_thr = pthread_create(&t, NULL, spare_main, NULL) ? -1 : 1; if (g_spare_thr > 0) pthread_detach(t); } }   // (caller holds g_smu)
static iblock *ahead_take(uint32_t type, uint64_t need) {   // Lichii: a pool block of the memory type with room for need bytes (NULL: none); the first call starts making them
    if (!atomic_load_explicit(&g_ahead_held, memory_order_relaxed) && (g_ahead_type != UINT32_MAX || !ahead_target())) return NULL;   // (a racy look: a block made meanwhile waits for the next call)
    pthread_mutex_lock(&g_smu);
    if (g_ahead_type == UINT32_MAX && ahead_target()) { g_ahead_type = type; spare_thread(); pthread_cond_signal(&g_scv); }
    iblock *b = pool_pop(type, need);
    pthread_mutex_unlock(&g_smu);
    return b;
}
static iblock *spare_take(uint32_t list, uint64_t bsize, uint64_t need, int *wait, int *pooled) {   // (Lichii: pooled: the block came from the pool)
    static int on = -1; if (on < 0) on = (int)VKA_ENV("FRITCHII_IMEM_SPARE", 1);
    *wait = 0; *pooled = 0;
    { iblock *a = ahead_take(list / 2, need); if (a) { *pooled = 1; return a; } }
    if (!on || !spares_want() || (vka_mem_tight() && !VKA_ENV("EDEN_NX2_NVN_SPARES_TIGHT", 1))) return NULL;
    const int wait_on = VKA_ENV("EDEN_NX2_NVN_IMEM_WAIT", 1) != 0;
    pthread_mutex_lock(&g_smu);
    spare_thread();
    // (Lichii: the spare thread makes or is about to make the pool's next block, which serves this list: no spare of the list's own beside it)
    const uint32_t type = list / 2; const int pool_on = type == g_ahead_type && need <= BLOCK && (g_pool_busy || refill_want());
    if (!pool_on) { g_spare_size[list] = bsize; g_spare_want[list] = 1; }
    pthread_cond_signal(&g_scv);
    iblock *b = NULL;
    if (!g_nspare[list] && g_spare_thr > 0 && vka_imem_may_wait && !SP.failed) {   // (after a failed spare, in line as before)
        if (!g_spare_mw[list]) { g_spare_mw[list] = 1; atomic_fetch_add(&g_mwait, 1); }
        SP.held++; pthread_mutex_unlock(&g_smu); *wait = 1; return NULL;
    }
    if (!g_nspare[list] && (g_spare_busy[list] || pool_on) && wait_on) {   // one is being made: waited for (no second allocation beside it)
        const uint64_t t0 = now_ns();
        struct timespec dl; clock_gettime(CLOCK_REALTIME, &dl); dl.tv_sec += 5;
        while (!g_nspare[list] && !(b = pool_pop(type, need)) && (g_spare_busy[list] || g_pool_busy || (pool_on && refill_want())))
            if (pthread_cond_timedwait(&g_sdone, &g_smu, &dl)) break;
        SP.waits++; SP.wait_ns += now_ns() - t0; VKA_SC_ADD(VS_SPW_N, 1); VKA_SC_ADD(VS_SPW_NS, now_ns() - t0);
    }
    if (b) *pooled = 1;
    else if (g_nspare[list]) { b = g_spare[list][--g_nspare[list]]; SP.taken++; pthread_cond_signal(&g_scv); }
    else if (pool_on) { g_spare_size[list] = bsize; g_spare_want[list] = 1; }   // (Lichii: none came: the list's own spare from now on)
    pthread_mutex_unlock(&g_smu);
    return b;
}
int vka_imem_waiting(void) { return atomic_load_explicit(&g_mwait, memory_order_relaxed) > 0 && spares_want(); }
void vka_imem_spares_drop(void) {
    iblock *gone[NLIST * NSPARE]; int n = 0;
    pthread_mutex_lock(&g_smu);
    for (int l = 0; l < NLIST; l++) { while (g_nspare[l]) gone[n++] = g_spare[l][--g_nspare[l]]; g_spare_want[l] = 0; mw_clear(l); }   // (Lichii: no texture waits for a spare no longer asked for)
    iblock *ah = g_ahead; g_ahead = NULL; for (iblock *b = ah; b; b = b->next) { AH.back++; atomic_fetch_sub(&g_ahead_held, b->size); }   // (Lichii: and the blocks made ahead)
    pthread_mutex_unlock(&g_smu);
    for (int i = 0; i < n; i++) { vk.vkFreeMemory(V.dev, gone[i]->dm, NULL); vke_fini(&gone[i]->free); free(gone[i]); }
    for (iblock *b = ah, *nx; b; b = nx) { nx = b->next; vk.vkFreeMemory(V.dev, b->dm, NULL); vke_fini(&b->free); free(b); }
}
uint64_t vka_imem_ahead_bytes(void) { return atomic_load_explicit(&g_ahead_held, memory_order_relaxed); }
void vka_imem_ahead_check(void) {   // (Lichii: EDEN_NX2_NVN_IMEM_AHEAD_MB=0 live: the untaken blocks given back)
    if (!vka_imem_ahead_bytes() || ahead_target()) return;
    pthread_mutex_lock(&g_smu);
    iblock *ah = g_ahead; g_ahead = NULL; uint64_t n = 0; for (iblock *b = ah; b; b = b->next) { n++; AH.back++; atomic_fetch_sub(&g_ahead_held, b->size); }
    pthread_mutex_unlock(&g_smu);
    for (iblock *b = ah, *nx; b; b = nx) { nx = b->next; vk.vkFreeMemory(V.dev, b->dm, NULL); vke_fini(&b->free); free(b); }
    if (n) VLOG("image memory made ahead: %llu untaken blocks given back (EDEN_NX2_NVN_IMEM_AHEAD_MB=0)", (unsigned long long)n);
}
uint64_t vka_imem_spare_bytes(void) {
    uint64_t b = 0; pthread_mutex_lock(&g_smu); for (int l = 0; l < NLIST; l++) for (int i = 0; i < g_nspare[l]; i++) b += g_spare[l][i]->size; pthread_mutex_unlock(&g_smu); return b;
}
// The image's memory (type: the memory type the caller picked from mr's memoryTypeBits): space in a block, or a dedicated allocation as before; bound to the image.
// VK_SUCCESS, or the Vulkan error with nothing allocated
VkResult vka_imem_bind(VkImage img, uint32_t type, const VkMemoryRequirements *mr, vka_imem *m) {
    memset(m, 0, sizeof *m);
    if (!sharable(img, type, mr)) return dedicated(img, type, mr, m);
    uint32_t n = (uint32_t)((mr->size + UNIT - 1) / UNIT), al = mr->alignment > UNIT ? (uint32_t)(mr->alignment / UNIT) : 1;
    if (al & (al - 1)) return dedicated(img, type, mr, m);   // (Vulkan alignments are powers of two)
    // (Lichii: large images take 64 MiB blocks too while memory is tight: a new 256 MiB block is mostly room no image uses yet. Also while the system's available
    // memory is low, vka_mem_sys_low: the Steam Deck's heaps stayed under the tight mark while it swapped, with a 256 MiB spare block and 256 MiB blocks)
    const uint32_t sl = type * 2 + (mr->size >= VKA_IMEM_MAX), list = sl * 2 + (vka_imem_rt && rt_blocks()); uint64_t bsize = mr->size >= VKA_IMEM_MAX && !vka_mem_tight() && !vka_mem_sys_low() ? BIG_BLOCK : BLOCK;
    // (Lichii: while the system's available memory is low, the small images' blocks and their spare are EDEN_NX2_NVN_LOW_BLOCK_MB, default 32: a block allocated then
    // waits for the kernel to find its pages, and the Steam Deck's submits stalled behind it, up to 0.8 s for 64 MiB. Every image under VKA_IMEM_MAX fits any of them;
    // the large images keep 64 MiB blocks. 0 or 64: as before)
    if (mr->size < VKA_IMEM_MAX && vka_mem_sys_low()) { const uint64_t lb = (uint64_t)VKA_ENV("EDEN_NX2_NVN_LOW_BLOCK_MB", 32) << 20; if (lb >= 2 * VKA_IMEM_MAX && lb < bsize) bsize = lb; }
    pthread_mutex_lock(&g_imu);
    int got = 0;
    got = take_best(list, n, al, mr, m);
    pthread_mutex_unlock(&g_imu);
    if (!got) {   // a new block, allocated without the lock; another thread may have added one meanwhile, which is tried first
        int wait, pooled; iblock *nb = spare_take(sl, bsize, (uint64_t)n * UNIT, &wait, &pooled); int ok = nb != NULL;   // (Lichii: the spares are by memory type and size class, either kind takes them)
        if (wait) { vka_imem_refused = 1; return VK_NOT_READY; }   // (nothing allocated: the texture waits for the spare)
        if (nb) VKA_SC_ADD(VS_SPH_N, 1);
        if (!nb) {
            nb = calloc(1, sizeof *nb);
            VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = bsize, .memoryTypeIndex = type};
            const uint64_t t0 = now_ns();
            ok = nb && vke_init(&nb->free, (uint32_t)(bsize / UNIT)) && !alloc_mem(&ai, &nb->dm);
            const uint64_t dt = now_ns() - t0;
            VKA_SC_ADD(VS_MEM_N, 1); VKA_SC_ADD(VS_MEM_NS, dt);
            pthread_mutex_lock(&g_smu); SP.inl++; SP.inl_ns += dt; if (dt > SP.inl_max) SP.inl_max = dt; pthread_mutex_unlock(&g_smu);
            if (nb && !ok) nb->dm = VK_NULL_HANDLE;
            if (nb) nb->size = bsize;
        }
        pthread_mutex_lock(&g_imu);
        got = take_best(list, n, al, mr, m);
        if (!got && ok) { nb->type = type; nb->list = list; nb->next = g_blocks[list]; g_blocks[list] = nb; S.blocks++; S.block_bytes += nb->size; S.kb[list & 1] += nb->size; got = take(nb, n, al, mr, m); nb = NULL; }
        if (!ok) S.fail++;
        const uint64_t lists = S.block_bytes;
        pthread_mutex_unlock(&g_imu);
        if (nb && ok) { nb->type = type; pthread_mutex_lock(&g_smu); if (pool_put(nb, lists, pooled ? 2 : 0)) nb = NULL; pthread_mutex_unlock(&g_smu); }   // (Lichii: an unneeded block into the pool)
        if (nb) { if (nb->dm) vk.vkFreeMemory(V.dev, nb->dm, NULL); vke_fini(&nb->free); free(nb); }   // not needed (another thread's block had room) or not allocated
        if (!got) return dedicated(img, type, mr, m);   // the block could not be allocated: this image as before
    }
    VkResult r;
    if ((r = vk.vkBindImageMemory(V.dev, img, m->dm, m->off))) { vka_imem_free(m); return r; }
    return VK_SUCCESS;
}

// Zero-shared memory (vka_zshare.h; vka_tex.c "Zero-shared images"): the image is bound at offset 0 of the allocation its key names, made (size mr->size, type) at the key's
// first image. *fresh: 1 when this call made it (the caller counts its bytes once). VK_SUCCESS, or the Vulkan error with nothing bound (the caller binds the image as before).
// An image the driver requires a dedicated allocation for is refused (VK_ERROR_FEATURE_NOT_PRESENT): a dedicated allocation names one image
static vkz_tab Z;
VkResult vka_imem_bind_zero(VkImage img, uint32_t type, const VkMemoryRequirements *mr, const void *key, uint32_t klen, vka_imem *m, int *fresh) {
    memset(m, 0, sizeof *m); *fresh = 0;
    if (klen > VKZ_KEY) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (vk.vkGetImageMemoryRequirements2) {
        VkMemoryDedicatedRequirements dr = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
        VkMemoryRequirements2 r2 = {VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &dr};
        VkImageMemoryRequirementsInfo2 ri = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, NULL, img};
        vk.vkGetImageMemoryRequirements2(V.dev, &ri, &r2);
        if (dr.requiresDedicatedAllocation) return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    pthread_mutex_lock(&g_imu);
    int i = vkz_ref(&Z, key, klen);
    VkDeviceMemory dm = i >= 0 ? (VkDeviceMemory)(uintptr_t)Z.e[i].h : VK_NULL_HANDLE;
    pthread_mutex_unlock(&g_imu);
    VkResult r;
    if (i < 0) {   // the key's first image: its allocation (callers hold vka_tex.c's table lock, so no other image of the key comes meanwhile)
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr->size, .memoryTypeIndex = type};
        if ((r = alloc_mem(&ai, &dm))) return r;
        if ((r = vk.vkBindImageMemory(V.dev, img, dm, 0))) { vk.vkFreeMemory(V.dev, dm, NULL); return r; }
        pthread_mutex_lock(&g_imu); int k = vkz_add(&Z, key, klen, (uint64_t)(uintptr_t)dm, mr->size); pthread_mutex_unlock(&g_imu);
        if (k < 0) { m->dm = dm; return VK_SUCCESS; }   // no room in the table: the allocation is this image's own (size 0: freed outside the stats)
        *fresh = 1;
    } else if ((r = vk.vkBindImageMemory(V.dev, img, dm, 0))) {
        pthread_mutex_lock(&g_imu); vkz_unref(&Z, (uint64_t)(uintptr_t)dm); pthread_mutex_unlock(&g_imu);   // (not the last: the entry's other images hold it)
        return r;
    }
    m->dm = dm; m->size = mr->size; m->z = 1;
    return VK_SUCCESS;
}
uint64_t vka_imem_zbytes(void) { uint64_t b; pthread_mutex_lock(&g_imu); vkz_stats(&Z, NULL, NULL, &b, NULL); pthread_mutex_unlock(&g_imu); return b; }
uint64_t vka_imem_zbytes_nolock(void) { uint64_t b = 0; for (int i = 0; i < Z.n; i++) b += Z.e[i].size; return b; }   // (a log line's value, read without the lock)
void vka_imem_zowned(void) { pthread_mutex_lock(&g_imu); vkz_note_own(&Z); pthread_mutex_unlock(&g_imu); }

// The memory back (after vkDestroyImage of the image bound to it, once the GPU is done with it)
void vka_imem_free(vka_imem *m) {
    if (!m->dm) return;
    if (m->z) {   // a zero-shared allocation: freed with its last image
        pthread_mutex_lock(&g_imu); int last = vkz_unref(&Z, (uint64_t)(uintptr_t)m->dm); pthread_mutex_unlock(&g_imu);
        if (last < 0) VRED_ONCE("zero-shared image memory given back twice or never taken (left as it is)");
        if (last == 1) vk.vkFreeMemory(V.dev, m->dm, NULL);
        memset(m, 0, sizeof *m); return;
    }
    if (!m->blk) {
        vk.vkFreeMemory(V.dev, m->dm, NULL);
        if (m->size) { pthread_mutex_lock(&g_imu); S.ded--; S.ded_bytes -= m->size; pthread_mutex_unlock(&g_imu); }   // (size 0: an allocation made elsewhere, vka_framegen.c)
        memset(m, 0, sizeof *m); return;
    }
    iblock *b = m->blk, *gone = NULL;
    pthread_mutex_lock(&g_imu);
    int fr = vke_free(&b->free, (uint32_t)(m->off / UNIT), m->units);
    if (fr == -2) VRED_ONCE("image memory block: units %llu+%u given back twice or never given (left as they are)", (unsigned long long)(m->off / UNIT), m->units);
    else if (fr) { VRED_ONCE("image memory block: free extent list not grown, %u units lost to reuse until the block empties", m->units); b->free.used -= m->units; }   // still counted free: the block can be released
    if (fr != -2) { S.runs--; S.run_bytes -= m->units * UNIT; S.req_bytes -= m->size; S.kr[b->list & 1] -= m->units * UNIT; }   // a bad free was never a run
    if (vke_empty(&b->free)) {   // freed unless it is the memory type's only empty block
        int empties = 0; for (int k = 0; k < 2; k++) for (iblock *x = g_blocks[b->list ^ (uint32_t)k]; x; x = x->next) empties += vke_empty(&x->free);   // (Lichii: one for both kinds)
        if (empties > 1) {
            for (iblock **p = &g_blocks[b->list]; *p; p = &(*p)->next) if (*p == b) { *p = b->next; break; }
            S.blocks--; S.block_bytes -= b->size; S.kb[b->list & 1] -= b->size;
            pthread_mutex_lock(&g_smu); const int kept = pool_put(b, S.block_bytes, 1); pthread_mutex_unlock(&g_smu);   // (Lichii: kept as a spare within the budget)
            if (kept) VKA_SC_ADD(VS_KEEP_N, 1);
            else { gone = b; S.freed++; VKA_SC_ADD(VS_BFREE_N, 1); }
        }
    }
    pthread_mutex_unlock(&g_imu);
    if (gone) { vk.vkFreeMemory(V.dev, gone->dm, NULL); vke_fini(&gone->free); free(gone); }
    memset(m, 0, sizeof *m);
}

// Lichii: the blocks' free space (bytes) and the share of a block its images use (0-1; read without the lock: a heuristic's input)
uint64_t vka_imem_block_free(uint64_t *block_bytes) { pthread_mutex_lock(&g_imu); uint64_t all = S.block_bytes, f = all - S.run_bytes; pthread_mutex_unlock(&g_imu); if (block_bytes) *block_bytes = all; return f; }
double vka_imem_block_use(const void *blk) { const iblock *b = blk; return b ? (double)b->free.used / (double)(b->size / UNIT) : 1.0; }
// For the stats line: the blocks, the bytes the images in them take, what rounding to units and the blocks' free space leave unused, the dedicated allocations
void vka_imem_stats(char *o, size_t n) {
    pthread_mutex_lock(&g_imu);
    snprintf(o, n, "image memory: %llu blocks (%.0f MiB, %llu freed), used %.1f MiB by %llu images (wasted %.2f MiB rounding to units, %.1f MiB free in blocks), %llu dedicated (%.0f MiB)",
             (unsigned long long)S.blocks, S.block_bytes / 1048576.0, (unsigned long long)S.freed, S.req_bytes / 1048576.0, (unsigned long long)S.runs,
             (S.run_bytes - S.req_bytes) / 1048576.0, ((double)S.block_bytes - S.run_bytes) / 1048576.0, (unsigned long long)S.ded, S.ded_bytes / 1048576.0);
    if (S.fail) { size_t l = strlen(o); snprintf(o + l, n - l, "; %llu block allocations failed (those images dedicated)", (unsigned long long)S.fail); }
    { size_t l = strlen(o);   // Lichii: by kind (EDEN_NX2_NVN_IMEM_RT_BLOCKS)
      snprintf(o + l, n - l, "; blocks of attachable images %.0f MiB (%.1f free), of the others %.0f MiB (%.1f free)%s", S.kb[1] / 1048576.0, ((double)S.kb[1] - S.kr[1]) / 1048576.0,
               S.kb[0] / 1048576.0, ((double)S.kb[0] - S.kr[0]) / 1048576.0, rt_blocks() ? "" : " (EDEN_NX2_NVN_IMEM_RT_BLOCKS=0: one set)"); }
    {   // Lichii: the blocks made ahead and the ones the replay waited for or made in line
        pthread_mutex_lock(&g_smu); size_t l = strlen(o);
        snprintf(o + l, n - l, "; spare blocks: %llu made ahead in %.0f ms (longest %.1f ms), %llu taken, %llu failed; textures held back for one %llu times; waited for one being made %llu times "
                               "(%.1f ms); blocks allocated in line %llu (%.1f ms, longest %.1f ms)", (unsigned long long)SP.made, SP.made_ns / 1e6, SP.made_max / 1e6, (unsigned long long)SP.taken,
                 (unsigned long long)SP.failed, (unsigned long long)SP.held, (unsigned long long)SP.waits, SP.wait_ns / 1e6, (unsigned long long)SP.inl, SP.inl_ns / 1e6, SP.inl_max / 1e6);
        static const char *const stop[] = {"", "; stopped at the floor (EDEN_NX2_NVN_IMEM_AHEAD_FLOOR_MB), ", "; stopped: memory tight", "; stopped: an allocation failed"};
        char sa[64] = ""; if (AH.stop == 1) snprintf(sa, sizeof sa, "%.0f MiB available", AH.stop_avail / 1048576.0);
        l = strlen(o);   // Lichii: the blocks made ahead (EDEN_NX2_NVN_IMEM_AHEAD_MB) and the room made before blocks (EDEN_NX2_NVN_IMEM_ROOM)
        snprintf(o + l, n - l, "; made ahead: %llu blocks (%.0f MiB of %.0f) in %.0f ms (longest %.1f ms), taken %llu, %.0f MiB untaken, given back %llu%s%s, %llu given back for %llu large allocations (%.0f MiB); room made before a block %llu times in %.0f ms",
                 (unsigned long long)AH.made, AH.bytes / 1048576.0, ahead_target() / 1048576.0, AH.ns / 1e6, AH.max / 1e6, (unsigned long long)AH.taken, vka_imem_ahead_bytes() / 1048576.0,
                 (unsigned long long)AH.back, stop[AH.stop & 3], sa, (unsigned long long)TR.n, (unsigned long long)TR.allocs, TR.bytes / 1048576.0, (unsigned long long)RM.n, RM.ns / 1e6);
        l = strlen(o);   // Lichii: the pool after the blocks made ahead (untaken above: all its blocks), EDEN_NX2_NVN_IMEM_KEEP_MB and _LOW_WATER
        snprintf(o + l, n - l, "; spare pool (keep %.0f MiB, low water %d): taken made ahead %llu, kept %llu, refilled %llu; emptied blocks kept %llu (%.0f MiB); refilled %llu in %.0f ms (longest %.1f ms), %llu failed",
                 pool_keep_bytes() / 1048576.0, pool_low_water(), (unsigned long long)PL.taken[0], (unsigned long long)PL.taken[1], (unsigned long long)PL.taken[2], (unsigned long long)PL.kept,
                 PL.kept_bytes / 1048576.0, (unsigned long long)PL.made, PL.ns / 1e6, PL.max / 1e6, (unsigned long long)PL.failed);
        pthread_mutex_unlock(&g_smu); }
    if (Z.made) { uint64_t zi, za, zb, zs; vkz_stats(&Z, &zi, &za, &zb, &zs); size_t l = strlen(o);
        snprintf(o + l, n - l, "; zero-shared: %llu images in %llu allocations (%.0f MiB, %.0f MiB saved), %llu made their own", (unsigned long long)zi, (unsigned long long)za, zb / 1048576.0, zs / 1048576.0, (unsigned long long)Z.owned); }
    pthread_mutex_unlock(&g_imu);
}
uint64_t vka_imem_allocations(void) { pthread_mutex_lock(&g_imu); uint64_t c = S.blocks + S.ded + (uint64_t)Z.n; pthread_mutex_unlock(&g_imu); return c; }
// Lichii: the teardown (vka_dev.c vka_destroy, after every image went): the empty blocks the memory types kept, the zero-shared table
void vka_imem_destroy(void) {
    for (int t = 0; t < 4 * VK_MAX_MEMORY_TYPES; t++)
        for (iblock *b = g_blocks[t], *n; b; b = n) { n = b->next; vk.vkFreeMemory(V.dev, b->dm, NULL); vke_fini(&b->free); free(b); }
    for (iblock *b = g_ahead, *n; b; b = n) { n = b->next; vk.vkFreeMemory(V.dev, b->dm, NULL); vke_fini(&b->free); free(b); }   // (Lichii: untaken blocks made ahead)
    g_ahead = NULL; atomic_store(&g_ahead_held, 0);
    for (int i = 0; i < Z.n; i++) vk.vkFreeMemory(V.dev, (VkDeviceMemory)(uintptr_t)Z.e[i].h, NULL);   // (none: freed with their last image)
    free(Z.e);
}
#endif
