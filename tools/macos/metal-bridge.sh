#!/bin/sh
# Builds the bridge to Metal for VICTORY_GPU=metal (crates/victory-gpu/src/metal):
#   tools/macos/metal-bridge.sh OUTPUT_DIR WINDOWS_CC
# It writes OUTPUT_DIR/x86_64-unix/victory_metal.so, an x86_64 macOS library
# that calls Metal, and OUTPUT_DIR/x86_64-windows/victory_metal.dll, a PE stub
# marked as a Wine builtin DLL. Wine loads the stub with the library as its
# unix side when OUTPUT_DIR is on WINEDLLPATH. VIctory loads the stub by its
# full path (VICTORY_METAL_DLL) or from beside victory.exe; Wine then loads
# the WINEDLLPATH copy and binds the library to it.
#
# WINDOWS_CC is the llvm-mingw clang for x86_64-w64-mingw32. The sources are
# kept here because the repository's asset policy allows shell scripts but
# not C or Objective-C files. The library is x86_64 because victory.exe runs
# under Rosetta: one process, one architecture. macOS 15 is the floor: the
# backend keeps all its memory resident through one MTLResidencySet.
set -e
out="$1"
cc="$2"
[ -n "$out" ] && [ -n "$cc" ] || { echo "usage: $0 OUTPUT_DIR WINDOWS_CC" >&2; exit 2; }
mkdir -p "$out/x86_64-unix" "$out/x86_64-windows"
so="$out/x86_64-unix/victory_metal.so"
dll="$out/x86_64-windows/victory_metal.dll"

/usr/bin/clang -arch x86_64 -mmacosx-version-min=15.0 -O2 -g -fobjc-arc -fvisibility=hidden \
    -Wall -Wno-unused-function -dynamiclib -install_name @rpath/victory_metal.so -o "$so" \
    -x objective-c - -framework Metal -framework QuartzCore -framework Foundation -framework ImageIO -framework CoreGraphics <<'OBJC'
// The unix side of VIctory's Metal backend. Wine calls these entries from
// victory.exe through ntdll's __wine_unix_call with one argument pointer, on
// the calling thread's unix stack (1 MiB). Every argument struct holds only
// 64-bit words and byte arrays, so Win64 and SysV lay it out alike; the Rust
// side (crates/victory-gpu/src/metal/bridge.rs) declares the same structs.
//
// Objects are handed to the PE side as handles: a retained pointer as a
// 64-bit word, released by the release entry. Both halves share one address
// space, so the PE side's memory (command streams, argument bytes, uploads)
// is read here in place.
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <QuartzCore/CAMetalLayer.h>
#import <ImageIO/ImageIO.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <math.h>
#include <stdlib.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <os/lock.h>
#include <pthread.h>
#include <pthread/qos.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// VICTORY_METAL_QOS=1: a thread that submits or presents is raised to the user-interactive class once, so macOS
// keeps it on the performance cores (Wine gives the title's threads Mach priorities that let them drift to the
// efficiency cores). Off by default.
static void fast_cores(void)
{
    static int on = -1;
    static __thread int done;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_QOS"); on = e && strcmp(e, "0") != 0; }
    if (!on || done) return;
    done = 1;
    int r = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    static _Atomic int told;
    if (atomic_fetch_add(&told, 1) < 4) fprintf(stderr, "victory_metal: thread raised to user-interactive (VICTORY_METAL_QOS): %s\n", r ? strerror(r) : "ok");
}
#include <unistd.h>

typedef uint32_t NTSTATUS;
typedef uint64_t u64;

// Raised whenever an entry, an argument struct or a stream command changes.
#define ABI 18

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLSharedEvent> event;
// Every resource is untracked, so Metal orders nothing by itself: every
// encoder waits for this fence when it starts and updates it when it ends,
// which keeps all work on the queue in order (to be relaxed later).
static id<MTLFence> fence;
// VICTORY_METAL_RR_FRAG_WAIT=3: a second fence that only compute and blit encoders update (never a render pass), so
// a pass prep encoder after a render pass can wait for the compute and blit work before that pass, not for the pass.
static id<MTLFence> gfence;
// VICTORY_METAL_MESH_PULL: a third fence, which a render pass with pulled draws updates after its vertex stage and the
// next pulled draws' kernels wait for: what they write to the scratch ring may take the place of what that pass's
// vertex stage read (its fragment stage reads none of it, so that still overlaps). Made with the ring.
// Two of them, for VICTORY_METAL_MESH_PULL_AHEAD=1: pulled pass i (counted by `pull_seq`) has fence i & 1, so its
// kernels wait for the vertex stage of pulled pass i - 2 and run beside that of pass i - 1, whose place in the ring
// the prep keeps theirs out of: two passes' places are live at most, however many command buffers are in flight.
// Without the switch every pass has fence 0 (the kernels wait for the pass before, as they did).
// `pfence_armed`: a pass updated the fence since a kernels' encoder last waited for it (or since it was made); an
// encoder waits only for an armed one. All of it under the submit lock.
static id<MTLFence> pfence[2];
static int pfence_armed[2];
static u64 pull_seq;
static id<MTLResidencySet> residency;
static os_unfair_lock residency_lock = OS_UNFAIR_LOCK_INIT;
static int residency_dirty;
// Whether an allocation was added since the set was last asked for residency (`requestResidency`), under the
// residency lock. A commit does not clear it: the background commit (VICTORY_METAL_ASYNC_RESIDENCY) used to
// clear `residency_dirty` alone, and the next submit, finding the set clean, then never asked for the new
// allocations (submit asked only with its own commit). With VICTORY_METAL_RESIDENCY_BATCH=1 whoever commits
// asks too, and submit asks whenever this is still set.
static int residency_unrequested;
// VICTORY_METAL_RESIDENCY_BATCH=1: released allocations leave the residency set in batches (at most
// twice a second, kept alive until then) instead of each forcing a commit of the whole set at the next
// submit, and a commit asks for residency at once rather than at the GPU's first use.
static NSMutableArray *res_pending_remove;
static u64 res_last_flush;
static _Atomic u64 res_commits, res_commit_ns;
static int res_batch(void) { static int on = -1; if (on < 0) { const char *v = getenv("VICTORY_METAL_RESIDENCY_BATCH"); on = v && strcmp(v, "1") == 0; } return on; }
// Metal IR (converted MTLLibrary + reflection) and MTLBinaryArchive disk cache.
static NSString *ir_cache_dir;
static NSString *archive_path;
static NSMutableDictionary<NSString *, NSArray *> *ir_cache;
static os_unfair_lock ir_cache_lock = OS_UNFAIR_LOCK_INIT;
static id<MTLBinaryArchive> binary_archive;
static pthread_rwlock_t archive_lock = PTHREAD_RWLOCK_INITIALIZER;
static dispatch_queue_t archive_save_queue;
static _Atomic u64 archive_dirty_count, archive_save_scheduled;
static int gpu_family;
static id<MTLBuffer> ambient_cells, ambient_points;

// VICTORY_METAL_MSC_APPLE10_FLAGS=1 (a probe, off by default): the converter's compatibility
// flags below Apple 10 (LOD bias 8, sample NaN to zero 32, 0x100) are left out, as on an
// M5, whose picture is right where an M2 Pro's world arrives black. Its own cache folder.
static int apple10_flags(void) { static int on = -1; if (on < 0) { const char *v = getenv("VICTORY_METAL_MSC_APPLE10_FLAGS"); on = v && strcmp(v, "1") == 0; } return on; }
// VICTORY_METAL_MSC_COHERENT=0 (a probe, default 1): the converter leaves `globallycoherent` UAVs as ordinary
// ones (IRCompilerSupportGloballyCoherent false), to measure what device coherence costs. Not exact: groups that
// hand data to each other through device memory may read stale values. Its own cache folder (`-c0`) and its own
// IR cache keys, so programs converted either way never mix; the default keeps today's folder.
static int msc_coherent(void) { static int on = -1; if (on < 0) { const char *v = getenv("VICTORY_METAL_MSC_COHERENT"); on = !(v && strcmp(v, "0") == 0); } return on; }
// VICTORY_METAL_FAST_IR=1 (a probe, default 0): the converter's bounds checks (1) and sample NaN to zero (32)
// are left out, as macbox's MACBOX_METAL_FAST_IR=1 does. VICTORY_METAL_MSC_FLAGS=<value> (a probe, strtoull
// base 0) sets the whole mask instead, over VICTORY_METAL_MSC_APPLE10_FLAGS and VICTORY_METAL_FAST_IR. Either
// one gives its own cache folder (`-m<mask>`) and IR cache keys; with neither, the mask and keys are today's.
static int fast_ir(void) { static int on = -1; if (on < 0) { const char *v = getenv("VICTORY_METAL_FAST_IR"); on = v && strcmp(v, "1") == 0; } return on; }
static int msc_flags_set(uint64_t *mask)
{
    static int set = -1;
    static uint64_t value;
    if (set < 0) {
        const char *v = getenv("VICTORY_METAL_MSC_FLAGS");
        char *end = NULL;
        set = 0;
        if (v && v[0]) {
            value = strtoull(v, &end, 0);
            set = end && *end == 0;
        }
    }
    if (set && mask) *mask = value;
    return set;
}
static int msc_flags_custom(void) { return fast_ir() || msc_flags_set(NULL); }
// VICTORY_MSC_STAGE_FLAGS=1 (off by default until it is measured; from the macbox-gdk fork: 4f37e27, 69f8ec3,
// 7bf7c24 and the converter part of a7b3583): the converter is set up for the program's stage, read from its
// DXIL container (`configure`), not the same for every program. A compute program: no float-to-unorm patch,
// no payload read workaround, and without the mask's bits that act on positions and screen derivatives
// (positions inf to NaN 2, LOD bias 8, position invariance 16). A vertex program converted by itself: the
// same two off, and no LOD bias 8. A pixel program: no payload read workaround, and without 2 and 16. Any
// program: FP64 emulation only where its feature flags name doubles. Mesh and object programs and the halves
// of the converter's geometry emulation keep every setting. Its own cache folder (`-s1`) and IR cache keys, so
// programs converted either way never mix; without it the folder, the keys and the conversions are today's.
static int msc_stage_flags(void) { static int on = -1; if (on < 0) { const char *v = getenv("VICTORY_MSC_STAGE_FLAGS"); on = v && strcmp(v, "1") == 0; } return on; }
// The converter's compatibility flags (needs gpu_family): bounds check 1, positions inf to NaN 2, minimum LOD
// clamp 4, LOD bias 8 (below Apple 10), position invariance 16, sample NaN to zero 32 (below Apple 10),
// D3DMetal's 0x80 and 0x100 (below Apple 10), and 0x600. Logged once.
static uint64_t msc_compat_flags(void)
{
    uint64_t flags = 1 | 2 | 4 | 16 | 0x80 | 0x600;
    if (gpu_family < 1010 && !apple10_flags()) flags |= 8 | 32 | 0x100;
    if (fast_ir()) flags &= ~0x21ULL;
    msc_flags_set(&flags);
    static _Atomic int told;
    if (!atomic_exchange(&told, 1))
        fprintf(stderr, "victory_metal: msc_flags=0x%llx (family %d, VICTORY_METAL_FAST_IR %d, VICTORY_METAL_MSC_FLAGS %s)\n",
                (unsigned long long)flags, gpu_family, fast_ir(), msc_flags_set(NULL) ? "set" : "unset");
    return flags;
}

static void init_cache(void)
{
    for (gpu_family = 1010; gpu_family > 1001 && ![device supportsFamily:(MTLGPUFamily)gpu_family]; gpu_family--) {}
    ir_cache = [NSMutableDictionary new];
    if (getenv("VICTORY_METAL_NO_CACHE")) return;
    const char *raw = getenv("VICTORY_METAL_CACHE");
    if (!raw || !raw[0]) raw = getenv("VICTORY_CACHE_DIR");
    if (!raw || !raw[0]) return;
    // Convert Wine Z:\... paths to POSIX /...
    char buf[1024];
    size_t i = 0, o = 0;
    if ((raw[0] == 'Z' || raw[0] == 'z') && raw[1] == ':') i = 2;
    for (; raw[i] && o + 1 < sizeof(buf); i++) buf[o++] = raw[i] == '\\' ? '/' : raw[i];
    buf[o] = 0;
    if (buf[0] != '/') return;
    NSString *base = [NSString stringWithUTF8String:buf];
    NSString *tag = [NSString stringWithFormat:@"metal-cache-v1-f%d%s%s", gpu_family, apple10_flags() ? "-a10" : "",
                     msc_coherent() ? "" : "-c0"];
    if (msc_flags_custom()) tag = [tag stringByAppendingFormat:@"-m%llx", (unsigned long long)msc_compat_flags()];
    if (msc_stage_flags()) tag = [tag stringByAppendingString:@"-s1"];
    NSString *root = [base stringByAppendingPathComponent:tag];
    ir_cache_dir = [root stringByAppendingPathComponent:@"ir"];
    archive_path = [root stringByAppendingPathComponent:@"pipelines.metallib"];
    NSError *err = nil;
    if (![[NSFileManager defaultManager] createDirectoryAtPath:ir_cache_dir withIntermediateDirectories:YES attributes:nil error:&err]) {
        ir_cache_dir = nil;
        archive_path = nil;
        return;
    }
    archive_save_queue = dispatch_queue_create("victory.metal.archive_save", DISPATCH_QUEUE_SERIAL);
    MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
    if ([[NSFileManager defaultManager] fileExistsAtPath:archive_path]) {
        bd.url = [NSURL fileURLWithPath:archive_path];
        binary_archive = [device newBinaryArchiveWithDescriptor:bd error:&err];
        if (!binary_archive) {
            fprintf(stderr, "victory_metal: binary archive reload failed (%s), starting fresh\n",
                    err.localizedDescription.UTF8String ?: "?");
            bd.url = nil;
            binary_archive = [device newBinaryArchiveWithDescriptor:bd error:&err];
        }
    } else {
        binary_archive = [device newBinaryArchiveWithDescriptor:bd error:&err];
    }
}

static void save_archive_now(void)
{
    if (!binary_archive || !archive_path) return;
    u64 dirty = atomic_exchange(&archive_dirty_count, 0);
    if (!dirty) return;
    NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d", archive_path, (int)getpid()];
    NSURL *tmp_url = [NSURL fileURLWithPath:tmp];
    NSError *err = nil;
    pthread_rwlock_wrlock(&archive_lock);
    BOOL ok = [binary_archive serializeToURL:tmp_url error:&err];
    pthread_rwlock_unlock(&archive_lock);
    if (ok) {
        rename(tmp.UTF8String, archive_path.UTF8String);
    } else {
        unlink(tmp.UTF8String);
    }
}

static void mark_archive_dirty(void)
{
    u64 n = atomic_fetch_add(&archive_dirty_count, 1) + 1;
    if (!archive_save_queue) return;
    if (n >= 128 && atomic_exchange(&archive_save_scheduled, 1) == 0) {
        dispatch_async(archive_save_queue, ^{
            save_archive_now();
            atomic_store(&archive_save_scheduled, 0);
        });
    } else if (atomic_exchange(&archive_save_scheduled, 1) == 0) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 8LL * NSEC_PER_SEC), archive_save_queue, ^{
            save_archive_now();
            atomic_store(&archive_save_scheduled, 0);
        });
    }
}
// Serials are taken and committed under this lock, so they rise in the
// queue's order.
static pthread_mutex_t submit_lock = PTHREAD_MUTEX_INITIALIZER;
static u64 last_serial;
// VICTORY_METAL_ERROR_DETAIL=1 (off by default): a submission's command buffer is made with the encoder execution
// status kept (still without retained references), its encoders are labelled (kind, number in the buffer, why a
// compute encoder was opened, a pass's size) and get a signpost at each pipeline they set, and a failed buffer's
// report names the encoders that faulted or were affected (`report_error`). For finding what a GPU address fault
// came from in one run; the labels and signposts cost a string each, so only with the switch.
static int error_detail(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("VICTORY_METAL_ERROR_DETAIL");
        on = v && strcmp(v, "1") == 0;
        if (on) fprintf(stderr, "victory_metal: VICTORY_METAL_ERROR_DETAIL=1: a failed command buffer names its faulted and affected encoders\n");
    }
    return on;
}
// A queue the system has stopped taking submissions from (code 4, "Ignored (for causing prior/excessive GPU
// errors)": after four address faults in one frame every later buffer came back so until the run ended). A
// completed handler notes it (`note_revoked`), only for a buffer of the live queue: `queue_raw` is that queue's
// address, compared and never retained or released, so a handler's thread touches no reference of `queue`
// itself (buffers of a queue already replaced still come back ignored, and must not ask again). The next
// command buffer made under the submit lock makes a new queue and new fences first (`recover_queue_locked`).
static _Atomic int queue_dead;
static _Atomic(void *) queue_raw;
static void recover_queue_locked(void);
static void note_revoked(id<MTLCommandBuffer> done)
{
    if (done.error.code != MTLCommandBufferErrorAccessRevoked) return;
    void *live = atomic_load(&queue_raw);
    if (live && (__bridge void *)done.commandQueue == live) atomic_store(&queue_dead, 1);
}
// PE memory: the last serial the GPU finished, and how many command buffers
// ended in an error.
static _Atomic u64 *completion_word;
// VICTORY_METAL_CPU_TIMES=1: GPU busy time and the idle gaps between one command buffer's end and the next one's start.
static os_unfair_lock gap_lock = OS_UNFAIR_LOCK_INIT;
static double gap_last_end;
static _Atomic u64 gap_busy_ns, gap_idle_ns, gap_big_ns, gap_big_n, gap_cbs;
// The present command buffers' GPU time (not in the PE side's gpu_ns, which sums the title's command buffers).
static _Atomic u64 present_gpu_ns;
// Notes command buffer `done` in the busy and idle sums above (VICTORY_METAL_CPU_TIMES=1).
static void gap_note(id<MTLCommandBuffer> done)
{
    if (done.status != MTLCommandBufferStatusCompleted || done.GPUEndTime <= done.GPUStartTime) return;
    os_unfair_lock_lock(&gap_lock);
    double gap = gap_last_end > 0 ? done.GPUStartTime - gap_last_end : 0;
    if (done.GPUEndTime > gap_last_end) gap_last_end = done.GPUEndTime;
    os_unfair_lock_unlock(&gap_lock);
    atomic_fetch_add(&gap_busy_ns, (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9));
    atomic_fetch_add(&gap_cbs, 1);
    if (gap > 0 && gap < 1.0) {
        atomic_fetch_add(&gap_idle_ns, (u64)(gap * 1e9));
        if (gap > 0.001) { atomic_fetch_add(&gap_big_ns, (u64)(gap * 1e9)); atomic_fetch_add(&gap_big_n, 1); }
    }
}
// Barriers the title asked for inside compute encoders: sent / left out (VICTORY_METAL_SERIAL_NO_BARRIER), and dispatches.
static _Atomic u64 bar_sent, bar_skipped, disp_n;
// And of the barriers with hints (K_BARRIER_*, VICTORY_METAL_ENHANCED_BARRIERS on the PE side): compute barriers of
// one scope, for resources, left out (none in compute, or nothing unsynced in their scope); render barriers left out.
static _Atomic u64 bar_narrow, bar_res, bar_no_compute, bar_no_render;
// Indirect dispatches (K_INDIRECT of kind 2), for the VICTORY_METAL_CPU_TIMES line: runs of them clamped by one
// dispatch of ours (IC_RUNS) and the records clamped in those (IC_JOBS are the commands); the memory barriers put
// before a clamp (work since the last barrier) and after it (VICTORY_METAL_CLAMP_NO_SPLIT=1), and the encoders ended
// and begun anew after it instead (without that switch); commands and records run from the clamped copy, and
// commands and records run straight from the title's buffer (VICTORY_METAL_INDIRECT_NO_CLAMP=1).
enum { IC_RUNS, IC_JOBS, IC_BAR_BEFORE, IC_BAR_AFTER, IC_SPLITS, IC_CLAMPED, IC_CLAMPED_RECORDS, IC_DIRECT, IC_DIRECT_RECORDS, IC_COUNTERS };
static _Atomic u64 ic_n[IC_COUNTERS];
// VICTORY_METAL_INDIRECT_NO_CLAMP=1 (a measurement, off by default): an indirect dispatch with no count buffer,
// whose records lie at multiples of 4 bytes, reads its groups straight from the title's buffer (x, y, z first in
// each record, as Metal reads them): no clamp dispatch of ours and no barrier or encoder split after it. Nothing
// bounds the groups then: arguments a dropped or wrong pass left can run the GPU until the system ends the
// command buffer, and a list's budget is not kept. One with a count buffer is clamped as before (only the clamp
// reads the count).
static int indirect_no_clamp(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("VICTORY_METAL_INDIRECT_NO_CLAMP");
        on = v && strcmp(v, "1") == 0;
        if (on) fprintf(stderr, "victory_metal: VICTORY_METAL_INDIRECT_NO_CLAMP=1: indirect dispatches without a count buffer read the title's arguments unclamped (a measurement)\n");
    }
    return on;
}
// Whether the K_INDIRECT command with operands `c` (kind 2) runs straight from the title's buffer.
static inline int indirect_direct(const u64 *c)
{
    return indirect_no_clamp() && c[1] && !c[5] && ((c[2] | c[3]) & 3) == 0;
}
// VICTORY_METAL_RR_FRAG_WAIT=1: render passes that waited for the fence only before their fragment stage.
static _Atomic u64 rr_frag_waits;
// VICTORY_METAL_RR_FRAG_WAIT as a level: unset or 0 off; 1 a pass right after a pass with no barrier since the one
// before began waits for the fence only before its fragment stage; 2 also with barriers between; 3 also a pass whose
// pass prep encoder came right after a render pass (that encoder waits and updates `gfence` only, the pass waits for
// `gfence` before its object, mesh and vertex stages and for `fence` before its fragment stage). A value that is not
// a number (but not "0") is 1, as before.
static int rr_frag_level(void)
{
    static int level = -1;
    if (level < 0) {
        const char *e = getenv("VICTORY_METAL_RR_FRAG_WAIT");
        level = 0;
        if (e && strcmp(e, "0") != 0) { level = atoi(e); if (level < 1) level = 1; if (level > 3) level = 3; }
        if (level >= 3 && !gfence) level = 2;
    }
    return level;
}
// Render passes that follow one another with nothing between: all / same targets / same targets and no clear (one pass would do).
static _Atomic u64 bp_pairs, bp_same, bp_merge, bp_bar, bp_passes;
// The same question past what the stream holds between two passes (the census above sees only passes with
// nothing between, and every list's passes are parted from the next list's by a barrier at least): each pass
// against the one before it, by what lay between them: nothing, barriers only, compute work (dispatches, depth
// syncs, UAV clears, the ambient passes), copies only, or several of these. Per kind: pairs, pairs with the same
// targets, and of those the ones with no clear (one pass would do, were the encoder kept). `bpx_one`: passes that
// continue the one before (same targets, no clear, nothing or barriers between); of them with pass prep jobs
// (their indirect clamps and merged runs would have to run before the pass they continue), and of 0.3 megapixels
// or more. `bpx_aba`: passes with other targets than the one before but those of the pass before that (two
// target sets taking turns). The state is kept across submissions (all under the submit lock); a present starts
// it anew. Log only: the VICTORY_METAL_CPU_TIMES line, and with VICTORY_METAL_GPU_TIMES the continuing passes'
// GPU time and the gaps before them.
enum { BPB_NONE, BPB_BARRIER, BPB_COMPUTE, BPB_BLIT, BPB_MIXED, BPB_KINDS };
static const char *const bpb_name[BPB_KINDS] = {"nothing", "barriers", "compute", "copies", "mixed"};
static _Atomic u64 bpx_pairs[BPB_KINDS], bpx_same[BPB_KINDS], bpx_merge[BPB_KINDS];
static _Atomic u64 bpx_one, bpx_one_prep, bpx_one_big, bpx_aba;
static u64 bpx_prev[52], bpx_prev2[52];
static int bpx_have, bpx_have2, bpx_open;
static unsigned bpx_between;
// Mesh draws by how they reach Metal, with VICTORY_METAL_GPU_TIMES set and nothing else (the read-back below adds
// a blit encoder and a buffer to each command buffer with mesh draws, which a run that measures frame rate with
// VICTORY_METAL_CPU_TIMES or VICTORY_METAL_QUEUE_STATS alone must not pay). Log only, a line every 5 s:
// commands, their mesh thread groups (x * y * z of the
// arguments Metal runs), the commands with no group at all (draws the title's culling emptied still cost a
// command), and threads (groups times the threads of a group: the vertex and primitive slots a group's mesh
// function has, which the translation fills to the declared maximum, `victory-shader`'s `mesh_prologue`).
// MQ_INDIRECT: a record of an indirect mesh draw, its clamped arguments; MQ_MERGED: a merged run's one draw
// (VICTORY_MERGE_DRAWS), its summed arguments; MQ_GEOMETRY: a record through the geometry emulation; MQ_DIRECT:
// draws whose groups the stream gives (counted as encoded). The first three are written by the GPU into the
// command buffer's scratch: the scratch is copied once after the buffer's work (it may be reused before the
// completed handler runs) and read there, as VICTORY_METAL_SPLIT_FNV reads its dispatches' groups.
enum { MQ_INDIRECT, MQ_MERGED, MQ_GEOMETRY, MQ_DIRECT, MQ_KINDS };
static const char *const mq_name[MQ_KINDS] = {"indirect", "merged runs", "geometry emulation", "direct"};
static _Atomic u64 mq_cmds[MQ_KINDS], mq_groups[MQ_KINDS], mq_none[MQ_KINDS], mq_threads[MQ_KINDS], mq_most, mq_presents, mq_said_ns;
static _Atomic u64 pull_presents; // VICTORY_METAL_MESH_PULL: presents since its last line (`pull_say`)
struct mq_job { u64 off; uint32_t kind, threads; };
static int mesh_count_on(void)
{
    static int on = -1;
    if (on < 0) on = getenv("VICTORY_METAL_GPU_TIMES") != NULL;
    return on;
}
static void mq_note(int kind, u64 groups, u64 threads)
{
    atomic_fetch_add(&mq_cmds[kind], 1);
    atomic_fetch_add(&mq_groups[kind], groups);
    atomic_fetch_add(&mq_threads[kind], groups * threads);
    if (!groups) atomic_fetch_add(&mq_none[kind], 1);
    u64 most = atomic_load(&mq_most);
    while (groups > most && !atomic_compare_exchange_weak(&mq_most, &most, groups)) {}
}
// Every 5 s, from a completed handler.
static u64 now_ns(void);
static void mq_say(void)
{
    u64 now = now_ns(), last = atomic_load(&mq_said_ns);
    if (now - last < 5000000000ull || !atomic_compare_exchange_strong(&mq_said_ns, &last, now)) return;
    if (!last) return; // the first window starts here
    char line[700];
    int n = snprintf(line, sizeof line, "victory_metal: mesh draws (5 s, %llu presents; commands/groups/commands with no group/threads):",
                     atomic_exchange(&mq_presents, 0));
    for (int k = 0; k < MQ_KINDS; k++)
        n += snprintf(line + n, sizeof line - n, " %s %llu/%llu/%llu/%llu%s", mq_name[k], atomic_exchange(&mq_cmds[k], 0),
                      atomic_exchange(&mq_groups[k], 0), atomic_exchange(&mq_none[k], 0), atomic_exchange(&mq_threads[k], 0),
                      k + 1 < MQ_KINDS ? "," : "");
    snprintf(line + n, sizeof line - n, "; most groups in one command %llu", atomic_exchange(&mq_most, 0));
    fprintf(stderr, "%s\n", line);
}
// Whether pass `o` has the targets of pass `p` (K_PASS operands); `clear`: whether `o` clears any of them.
static int bpx_same_targets(const u64 *o, const u64 *p, int *clear)
{
    int same = 1;
    *clear = 0;
    for (int q = 0; q < 8; q++) {
        if (o[5 * q] != p[5 * q] || o[5 * q + 1] != p[5 * q + 1]) same = 0;
        if (o[5 * q] && (o[5 * q + 2] & 0xff) % 3 == 1) *clear = 1;
    }
    if (o[40] != p[40] || o[41] != p[41] || o[44] != p[44] || o[45] != p[45]) same = 0;
    if (o[48] != p[48] || o[49] != p[49] || o[50] != p[50] || o[51] != p[51]) same = 0;
    if (o[40] && (o[42] & 0xff) % 3 == 1) *clear = 1;
    if (o[44] && (o[46] & 0xff) % 3 == 1) *clear = 1;
    return same;
}
// VICTORY_MERGE_DRAWS=1: a run of indirect mesh draws of one pipeline with only their user data changing between
// them runs as one indirect draw of the merged pipeline (victory-shader `Options::merged_draws`), which finds each
// thread group's draw in a draw table: dwords 0 the draws, 1 and 2 the mesh stage's user-data stride and first row,
// 3 and 4 the pixel stage's, from 8 each draw's first group in the merged grid and then the grid's end. A compute
// pass before the render pass sums the draws' groups (`merge_runs`). Counters per 5 s with
// VICTORY_METAL_GPU_TIMES (`merge_n`).
static int merge_draws_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_MERGE_DRAWS");
        on = e && !strcmp(e, "1");
        if (on) fprintf(stderr, "victory_metal: VICTORY_MERGE_DRAWS=1: runs of indirect mesh draws run as one draw each\n");
    }
    return on;
}
enum { MERGE_IN, MERGE_OUT, MERGE_RUNS, MERGE_MERGED, MERGE_NOT_ARGS_ONLY, MERGE_OUTSIDE, MERGE_COUNTED,
       MERGE_NO_VARIANT, MERGE_SPLIT, MERGE_NO_SPACE, MERGE_COUNTERS };
static _Atomic u64 merge_n[MERGE_COUNTERS];
// MERGE_NOT_ARGS_ONLY by the kind (K_*, 31 for any above) of the first command other than arguments after
// the run's last draw: what breaks runs (VICTORY_METAL_GPU_TIMES prints it with the merge line).
static _Atomic u64 merge_break[32];
static const char *const k_name[32] = {
    "?", "dispatch", "barrier", "copy", "fill", "pass", "end pass", "render pipeline", "raster", "viewports",
    "scissors", "blend color", "stencil ref", "args", "draw", "draw indexed", "draw mesh", "upload", "download",
    "draw geometry", "copy texture", "indirect", "vertex buffers", "sync depth", "ambient", "clear uav",
    "expand rects indirect", "margs", "pargs", "?", "?", "other"};
// At most 128 draws a run (the merged program's search takes seven steps), 512 runs a pass.
#define MERGE_MAX_RUN 128
struct merge_run {
    u64 pipeline;         // the merged pipeline
    u64 table_off;        // the draw table, in scratch
    u64 args_off;         // the merged draw's arguments {groups, 1, 1}, in scratch
    const u64 *margs[4];  // the run's first draw's K_MARGS operands by stage (fragment 1, mesh 2)
    u64 groups;           // a run of direct draws (K_DRAW_MESH): its groups in all, known here (`args_off` unused)
};
// A run of direct mesh draws (K_DRAW_MESH, each with its K_MARGS, `victory-gpu`'s VICTORY_MERGE_DIRECT) of one
// pipeline, with only their arguments between them and groups in x alone, runs as one draw of the merged pipeline
// too: their groups are in the stream, so the draw table is written here and no compute pass sums anything.
// `dmm_*`: such runs and the draws they took, per 5 s with VICTORY_METAL_GPU_TIMES.
static _Atomic u64 dmm_runs, dmm_draws;
struct merge_job {
    uint32_t table_off, addrs_off, args_off, n;
};
static const char *MERGE_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct MergeJob { uint table_off, addrs_off, args_off, n; };\n"
    "kernel void merge_runs(device const MergeJob *jobs [[buffer(0)]], device uchar *base [[buffer(1)]],\n"
    "                       uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup uint sums[128];\n"
    "    MergeJob j = jobs[tg];\n"
    "    device uint *table = (device uint *)(base + j.table_off);\n"
    "    device const ulong *addrs = (device const ulong *)(base + j.addrs_off);\n"
    "    uint groups = 0;\n"
    "    if (lane < j.n) {\n"
    "        device const uint *a = (device const uint *)addrs[lane];\n"
    "        groups = min(a[0], 65535u) * min(a[1], 1u) * min(a[2], 1u);\n"
    "    }\n"
    "    sums[lane] = groups;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint step = 1; step < 128; step <<= 1) {\n"
    "        uint add = lane >= step ? sums[lane - step] : 0u;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        sums[lane] += add;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (lane < j.n) table[8 + lane] = sums[lane] - groups;\n"
    "    if (lane == 0) {\n"
    "        uint end = sums[j.n - 1];\n"
    "        table[8 + j.n] = end;\n"
    "        uint total = min(end, 65535u);\n"
    "        device uint *g = (device uint *)(base + j.args_off);\n"
    "        g[0] = total; g[1] = total ? 1u : 0u; g[2] = total ? 1u : 0u;\n"
    "    }\n"
    "}\n";
static id<MTLComputePipelineState> merge_runs_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:MERGE_SOURCE] options:nil error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"merge_runs"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "victory_metal: the draw merge's compute did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}
// Whether two draws' K_MARGS operands (`a`, `b`, either may be NULL) agree everywhere but in their user data and the
// draw-table address: one merged draw can take both.
static int margs_alike(const u64 *a, const u64 *b)
{
    if (!a || !b) return a == b;
    for (int i = 0; i < 9; i++) if (i != 1 && a[i] != b[i]) return 0;
    const uint8_t *x = (const uint8_t *)(uintptr_t)a[1], *y = (const uint8_t *)(uintptr_t)b[1];
    u64 len = a[2], u0 = a[5], u1 = a[5] + 4 * a[6], t0 = a[7], t1 = a[7] == ~0ull ? a[7] : a[7] + 8;
    if (!x || !y) return 0;
    for (u64 at = 0; at < len;) {
        if (at >= u0 && at < u1) { at = u1; continue; }
        if (t0 != ~0ull && at >= t0 && at < t1) { at = t1; continue; }
        u64 end = len;
        if (u0 > at && u0 < end) end = u0;
        if (t0 != ~0ull && t0 > at && t0 < end) end = t0;
        if (memcmp(x + at, y + at, end - at)) return 0;
        at = end;
    }
    return 1;
}
// (OBJ is defined further down the file.)
#define MERGE_OBJ(handle) ((__bridge id)(void *)(uintptr_t)(handle))
// One stage's root arguments `bytes` (with a GPU address written at `patch` if not ~0) at buffer 2 and its heaps at
// 0 and 1, as K_ARGS binds them; through the argument ring when it has room.
static void merge_bind(id<MTLRenderCommandEncoder> render, int stage, id<MTLBuffer> tlab, uint8_t *tlab_ptr, u64 *tlab_used,
                       u64 tlab_cap, int *cur_rtlab, u64 (*cur_rh)[2], const void *bytes, u64 len, u64 h0, u64 h1,
                       u64 patch, u64 value)
{
    uint8_t local[4096];
    const void *src = bytes;
    int use_tlab = tlab_ptr && len && *tlab_used + len <= tlab_cap;
    u64 toff = 0;
    if (use_tlab) {
        toff = *tlab_used;
        memcpy(tlab_ptr + toff, bytes, len);
        if (patch != ~0ull && patch + 8 <= len) memcpy(tlab_ptr + toff + patch, &value, 8);
        *tlab_used += (len + 15) & ~15ull;
    } else if (patch != ~0ull && len <= sizeof local && patch + 8 <= len) {
        memcpy(local, bytes, len);
        memcpy(local + patch, &value, 8);
        src = local;
    }
    if (stage == 1) {
        if (h0 && cur_rh[1][0] != h0) { [render setFragmentBuffer:MERGE_OBJ(h0) offset:0 atIndex:0]; cur_rh[1][0] = h0; }
        if (h1 && cur_rh[1][1] != h1) { [render setFragmentBuffer:MERGE_OBJ(h1) offset:0 atIndex:1]; cur_rh[1][1] = h1; }
        if (use_tlab) {
            if (!cur_rtlab[1]) { [render setFragmentBuffer:tlab offset:toff atIndex:2]; cur_rtlab[1] = 1; }
            else [render setFragmentBufferOffset:toff atIndex:2];
        } else if (len) { [render setFragmentBytes:src length:len atIndex:2]; cur_rtlab[1] = 0; }
    } else if (stage == 2) {
        if (h0 && cur_rh[2][0] != h0) { [render setMeshBuffer:MERGE_OBJ(h0) offset:0 atIndex:0]; cur_rh[2][0] = h0; }
        if (h1 && cur_rh[2][1] != h1) { [render setMeshBuffer:MERGE_OBJ(h1) offset:0 atIndex:1]; cur_rh[2][1] = h1; }
        if (use_tlab) {
            if (!cur_rtlab[2]) { [render setMeshBuffer:tlab offset:toff atIndex:2]; cur_rtlab[2] = 1; }
            else [render setMeshBufferOffset:toff atIndex:2];
        } else if (len) { [render setMeshBytes:src length:len atIndex:2]; cur_rtlab[2] = 0; }
    }
}
// Encoders made, and the blit-type commands behind the blit ones.
static _Atomic u64 enc_compute, enc_blit, cmd_copy, cmd_fill, cmd_upload, cmd_copytex, cmd_download, cmd_clearuav;
// VICTORY_METAL_CPU_TIMES=1: compute encoders by why they were opened (ENC_*), and depth twin syncs by mode
// (K_SYNC_DEPTH: 0 u16->d, 1 d->u16, 2 u32->d, 3 d->u32, 4 u8->s, 5 s->u8) with the texels' bytes they move.
enum { ENC_TITLE, ENC_PASS_PREP, ENC_INDIRECT_SPLIT, ENC_DEPTH_SYNC, ENC_CLEAR_UAV, ENC_MESH_PULL, ENC_CAUSES };
static _Atomic u64 enc_cause[ENC_CAUSES], sync_depth_n[6], sync_depth_bytes;
// VICTORY_METAL_TIMELINE=1: every 20 s the last 40 command buffers (commit, GPU start and end, completed handler) and the
// presents between them, in ms from the first commit: where a frame waits.
struct tl_ev { u64 serial; double commit, gs, ge, hdl; unsigned ne_c, nd, ne_r, ndraw; };
static struct tl_ev tl_ring[64];
static unsigned tl_head;
static double tl_pres[32];
static unsigned tl_phead;
static os_unfair_lock tl_lock = OS_UNFAIR_LOCK_INIT;
static double tl_last_dump;
static int tl_slow;      // a present came more than 45 ms after the one before: dump at the next completed buffer
static double tl_slow_at;
static double tl_now(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return (double)mach_absolute_time() * base.numer / base.denom / 1e9;
}
static int tl_on(void)
{
    static int on = -1;
    if (on < 0) on = getenv("VICTORY_METAL_TIMELINE") != NULL;
    return on;
}
static void tl_dump(void)
{
    unsigned n = tl_head < 40 ? tl_head : 40, first = tl_head - n;
    double t0 = tl_ring[first % 64].commit;
    for (unsigned i = 0; i < n; i++) {
        struct tl_ev *e = &tl_ring[(first + i) % 64];
        double prev = i ? tl_ring[(first + i - 1) % 64].commit : t0 - 1;
        for (unsigned k = 0; k < 32 && k < tl_phead; k++) {
            double pt = tl_pres[k];
            if (pt > prev && pt <= e->commit) fprintf(stderr, "victory_metal: timeline PRESENT +%.2f\n", (pt - t0) * 1e3);
        }
        fprintf(stderr, "victory_metal: timeline s%llu commit +%.2f gpu +%.2f..+%.2f (%.2f ms) handler +%.2f | %u compute enc %u dispatches, %u passes %u draws\n", e->serial,
                (e->commit - t0) * 1e3, (e->gs - t0) * 1e3, (e->ge - t0) * 1e3, (e->ge - e->gs) * 1e3, (e->hdl - t0) * 1e3, e->ne_c, e->nd, e->ne_r, e->ndraw);
    }
}
static _Atomic u64 *error_word;
// Nanoseconds the GPU spent running command buffers, summed.
static _Atomic u64 *gpu_word;

static u64 now_ns(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return mach_absolute_time() * base.numer / base.denom;
}

#define SAY(field, ...) snprintf(field, sizeof(field), __VA_ARGS__)
#define OBJ(handle) ((__bridge id)(void *)(uintptr_t)(handle))

static u64 hand_out(id object) { return (u64)(uintptr_t)(__bridge_retained void *)object; }

// Textures promoted to one with more usage (`promote_texture`): the old texture's handle and each of its
// views' handles name the new texture or its view of the same place wherever a stream or a present names
// them, so that commands recorded before the promotion and submitted after it use the new one. Each entry
// holds its new object and goes when release_handle lets go of its old handle (VIctory releases a handle
// only once no recorded or in-flight stream names it), never earlier, and never later: a released handle's
// address may come back as another object's.
static os_unfair_lock remap_lock = OS_UNFAIR_LOCK_INIT;
static NSMutableDictionary<NSNumber *, id> *remap_map;
static _Atomic u64 remap_n;
static u64 remap_slow(u64 handle)
{
    os_unfair_lock_lock(&remap_lock);
    id to = remap_map[@(handle)];
    os_unfair_lock_unlock(&remap_lock);
    return to ? (u64)(uintptr_t)(__bridge void *)to : handle;
}
static inline u64 remap(u64 handle)
{
    return handle && atomic_load_explicit(&remap_n, memory_order_acquire) ? remap_slow(handle) : handle;
}
// A texture a stream or a present names: its promoted twin, if it has one.
#define TOBJ(handle) OBJ(remap(handle))
static void remap_drop(u64 handle)
{
    if (!atomic_load_explicit(&remap_n, memory_order_acquire)) return;
    @autoreleasepool {
        id gone = nil;
        os_unfair_lock_lock(&remap_lock);
        NSNumber *k = @(handle);
        gone = remap_map[k];
        if (gone) { [remap_map removeObjectForKey:k]; atomic_fetch_sub(&remap_n, 1); }
        os_unfair_lock_unlock(&remap_lock);
        gone = nil;
    }
}

// Bytes held outside the heap pools, by kind: wrapped title memory, standalone
// buffers and standalone textures. Printed by say_memory.
static _Atomic long long mem_wrap, mem_buf, mem_tex;
static NSMutableArray<id<MTLHeap>> *tex_heaps, *rt_heaps, *buf_heaps;
// Guard the pools: tex_heap_lock for tex_heaps and rt_heaps, buf_heap_lock for buf_heaps.
static os_unfair_lock tex_heap_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock buf_heap_lock = OS_UNFAIR_LOCK_INIT;
static double pool_used;
static double pool_gib(NSMutableArray<id<MTLHeap>> *pool, int *n)
{
    double t = 0, u = 0;
    *n = (int)pool.count;
    for (id<MTLHeap> h in pool) { t += h.size; u += h.usedSize; }
    pool_used = u / 1073741824.0;
    return t / 1073741824.0;
}

// GPU memory and residency summary, reported on GPU errors and refused wraps.
static void say_memory(const char *when)
{
    int nt = 0, nr = 0, nb = 0;
    // Other threads add and prune heaps meanwhile: enumerating a pool unlocked threw NSGenericException.
    os_unfair_lock_lock(&tex_heap_lock);
    double gt = pool_gib(tex_heaps, &nt), ut = pool_used, gr = pool_gib(rt_heaps, &nr), ur = pool_used;
    os_unfair_lock_unlock(&tex_heap_lock);
    os_unfair_lock_lock(&buf_heap_lock);
    double gb = pool_gib(buf_heaps, &nb), ub = pool_used;
    os_unfair_lock_unlock(&buf_heap_lock);
    fprintf(stderr, "victory_metal: by kind: wraps %.2f GiB, buffers %.2f GiB, textures %.2f GiB, tex heaps %d (%.2f GiB, %.2f used), rt heaps %d (%.2f GiB, %.2f used), buf heaps %d (%.2f GiB, %.2f used)\n",
            mem_wrap / 1073741824.0, mem_buf / 1073741824.0, mem_tex / 1073741824.0, nt, gt, ut, nr, gr, ur, nb, gb, ub);
    os_unfair_lock_lock(&residency_lock);
    u64 resident = residency.allocatedSize, count = residency.allocationCount;
    os_unfair_lock_unlock(&residency_lock);
    fprintf(stderr, "victory_metal: memory at %s: device %.1f GiB allocated of %.1f GiB working set; residency set %.1f GiB in %llu allocations\n",
            when, device.currentAllocatedSize / 1073741824.0, device.recommendedMaxWorkingSetSize / 1073741824.0,
            resident / 1073741824.0, count);
}

// VICTORY_METAL_CPU_TIMES=1: time spent waiting for the residency lock and adding in make_resident, and committing the set in submit.
static _Atomic u64 rs_ns[4], rs_n[4];
static int rs_on(void)
{
    static int on = -1;
    if (on < 0) on = getenv("VICTORY_METAL_CPU_TIMES") != NULL;
    return on;
}
// VICTORY_METAL_ASYNC_RESIDENCY=1: new allocations are committed to the residency set by a background thread about 2 ms after
// they were added (several adds share one commit), so submit usually finds the set committed. A commit costs per added
// allocation (about 0.35 ms for wrapped memory in the 160-185 s scene change of the boat run) and ran on the submit
// thread with the residency lock held. Off by default.
static dispatch_semaphore_t res_sem;
static _Atomic int res_pending, res_ready;
static void *res_worker(void *arg)
{
    (void)arg;
    pthread_setname_np("victory-residency");
    for (;;) {
        dispatch_semaphore_wait(res_sem, DISPATCH_TIME_FOREVER);
        usleep(2000);
        atomic_store(&res_pending, 0);
        @autoreleasepool {
            os_unfair_lock_lock(&residency_lock);
            if (residency_dirty) {
                u64 rc0 = rs_on() ? now_ns() : 0;
                [residency commit];
                residency_dirty = 0;
                // As submit's own commit does: asked for at once, not left to the GPU's first use.
                if (res_batch() && residency_unrequested) { [residency requestResidency]; residency_unrequested = 0; }
                if (rc0) { atomic_fetch_add(&rs_ns[3], now_ns() - rc0); atomic_fetch_add(&rs_n[3], 1); }
            }
            os_unfair_lock_unlock(&residency_lock);
        }
    }
    return NULL;
}
static void res_kick(void)
{
    static int async = -1;
    if (async < 0) { const char *e = getenv("VICTORY_METAL_ASYNC_RESIDENCY"); async = e && strcmp(e, "0") != 0; }
    if (!async) return;
    if (atomic_exchange(&res_pending, 1)) return;
    static _Atomic int started;
    if (!atomic_exchange(&started, 1)) {
        res_sem = dispatch_semaphore_create(0);
        atomic_store(&res_ready, 1);
        pthread_t th;
        pthread_create(&th, NULL, res_worker, NULL);
        pthread_detach(th);
    }
    while (!atomic_load(&res_ready)) sched_yield();
    dispatch_semaphore_signal(res_sem);
}
static void make_resident(id<MTLAllocation> allocation)
{
    u64 t0 = rs_on() ? now_ns() : 0;
    os_unfair_lock_lock(&residency_lock);
    u64 t1 = t0 ? now_ns() : 0;
    [residency addAllocation:allocation];
    residency_dirty = 1;
    residency_unrequested = 1;
    os_unfair_lock_unlock(&residency_lock);
    if (t0) {
        atomic_fetch_add(&rs_ns[0], t1 - t0); atomic_fetch_add(&rs_n[0], 1);
        atomic_fetch_add(&rs_ns[1], now_ns() - t1); atomic_fetch_add(&rs_n[1], 1);
    }
    res_kick();
}
// A new buffer heap: added, committed and asked for at once, on the calling thread, before any buffer of it is
// handed out. Its buffers back title memory (physical-page sections, named in the page tables as soon as they
// are mapped) and upload staging, so the GPU can reach one within the same frame, from a command buffer being
// encoded or one already in flight; left to the background commit, a 256 MiB heap took 93 ms to commit in the
// run of 2026-12-09 (1080p), and the one GPU address fault of that run fell in those seconds, with the new heap
// in the memory snapshot of the error. Whatever the residency switches: a heap is made a few times a run.
static void make_resident_now(id<MTLAllocation> allocation)
{
    os_unfair_lock_lock(&residency_lock);
    u64 rc0 = now_ns();
    [residency addAllocation:allocation];
    [residency commit];
    [residency requestResidency];
    residency_dirty = 0;
    residency_unrequested = 0;
    atomic_fetch_add(&res_commits, 1);
    atomic_fetch_add(&res_commit_ns, now_ns() - rc0);
    if (rs_on()) { atomic_fetch_add(&rs_ns[2], now_ns() - rc0); atomic_fetch_add(&rs_n[2], 1); }
    os_unfair_lock_unlock(&residency_lock);
}

// 0: the device, its queue, the completion event and the residency set,
// made once. `completion` and `errors` are PE words this library writes.
struct init_args { u64 abi, ok, completion, errors, gpu_ns, max_buffer, working_set, unified, max_samplers; char name[64]; char err[128]; };
static NTSTATUS init(void *p)
{
    struct init_args *a = p;
    @autoreleasepool {
        if (a->abi != ABI) {
            SAY(a->err, "the library has ABI %d and the caller %llu: rebuild both", ABI, a->abi);
            a->abi = ABI;
            return 0;
        }
        if (!device) {
            device = MTLCreateSystemDefaultDevice();
            queue = [device newCommandQueueWithMaxCommandBufferCount:256];
            atomic_store(&queue_raw, (__bridge void *)queue);
            event = [device newSharedEvent];
            fence = [device newFence];
            gfence = [device newFence];
            MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
            rd.label = @"victory";
            rd.initialCapacity = 4096;
            NSError *e = nil;
            residency = [device newResidencySetWithDescriptor:rd error:&e];
            if (residency) {
                [residency requestResidency];
                [queue addResidencySet:residency];
            }
            init_cache();
        }
        if (!device || !queue || !event || !fence || !residency) {
            SAY(a->err, "no Metal device, queue, event or residency set");
            return 0;
        }
        completion_word = (_Atomic u64 *)(uintptr_t)a->completion;
        error_word = (_Atomic u64 *)(uintptr_t)a->errors;
        gpu_word = (_Atomic u64 *)(uintptr_t)a->gpu_ns;
        a->max_buffer = device.maxBufferLength;
        a->working_set = device.recommendedMaxWorkingSetSize;
        a->unified = device.hasUnifiedMemory;
        a->max_samplers = device.maxArgumentBufferSamplerCount;
        strncpy(a->name, device.name.UTF8String, sizeof(a->name) - 1);
        a->ok = 1;
    }
    return 0;
}

// 1: nothing; the cost of a call.
static NTSTATUS nop(void *p)
{
    (void)p;
    return 0;
}

// winemac's table for D3DMetal (winemac.drv/d3dmetal.c): its first ten
// entries. client_cocoa_view is at offset 24 of the window data.
struct macdrv_functions {
    void (*init_display_devices)(int);
    void *(*get_win_data)(void *hwnd);
    void (*release_win_data)(void *data);
    void *(*get_cocoa_window)(void *hwnd, int require_on_screen);
    void *(*create_metal_device)(void);
    void (*release_metal_device)(void *device);
    void *(*view_create_metal_view)(void *view, void *device);
    void *(*view_get_metal_layer)(void *metal_view);
    void (*view_release_metal_view)(void *metal_view);
    void (*on_main_thread)(dispatch_block_t block);
};
static struct macdrv_functions *macdrv;
static CAMetalLayer *layer;
static void *metal_view;

// The layer's size in pixels from its bounds, on the main thread; set as
// its drawable size when it differs (the window was resized).
static CGSize fit_layer(void)
{
    __block CGSize size;
    macdrv->on_main_thread(^{
        CGSize points = layer.bounds.size;
        CGFloat scale = layer.contentsScale;
        CGSize pixels = CGSizeMake(points.width * scale, points.height * scale);
        if (pixels.width >= 1 && pixels.height >= 1 && !CGSizeEqualToSize(pixels, layer.drawableSize))
            layer.drawableSize = pixels;
        size = layer.drawableSize;
    });
    return size;
}

// 2: a Metal layer on window `hwnd`'s client area, through winemac.
struct layer_args { u64 hwnd, ok, width, height; char err[128]; };
static NTSTATUS make_layer(void *p)
{
    struct layer_args *a = p;
    @autoreleasepool {
        if (!device) {
            SAY(a->err, "no device yet");
            return 0;
        }
        if (!macdrv) macdrv = dlsym(RTLD_DEFAULT, "macdrv_functions");
        if (!macdrv) {
            SAY(a->err, "winemac's macdrv_functions not found");
            return 0;
        }
        if (!layer) {
            void *data = macdrv->get_win_data((void *)a->hwnd);
            if (!data) {
                SAY(a->err, "no winemac data for the window");
                return 0;
            }
            void *view = *(void **)((char *)data + 24);
            metal_view = view ? macdrv->view_create_metal_view(view, (__bridge void *)device) : NULL;
            layer = metal_view ? (__bridge CAMetalLayer *)macdrv->view_get_metal_layer(metal_view) : nil;
            macdrv->release_win_data(data);
            if (!layer) {
                SAY(a->err, view ? "no Metal layer on the window's view" : "the window has no view yet");
                return 0;
            }
            macdrv->on_main_thread(^{
                layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
                // VICTORY_METAL_SHOT reads the drawable back.
                if (getenv("VICTORY_METAL_SHOT")) layer.framebufferOnly = NO;
                // `VICTORY_METAL_DISPLAY_SYNC=0` presents without waiting for the display's refresh,
                // lifting the cap at the display rate (tearing possible). Default: on, as before.
                const char *ds = getenv("VICTORY_METAL_DISPLAY_SYNC");
                if (ds && strcmp(ds, "0") == 0) layer.displaySyncEnabled = NO;
            });
        }
        CGSize size = fit_layer();
        a->width = size.width;
        a->height = size.height;
        a->ok = 1;
    }
    return 0;
}

// The present pass: a full-screen triangle that samples the plane at the
// nearest texel centre for each drawable pixel (composite.rs's rule), plus
// an optional live FPS HUD pill (disable with VICTORY_METAL_FPS_OVERLAY=0).
static id<MTLRenderPipelineState> present_pipeline, overlay_pipeline, fps_hud_pipeline, blend_pipeline;
struct fps_hud_uniform {
    float rect[4];
    float inv_target[4];
    float color[4];
    uint32_t count, fps_chars, pad0, pad1;
    uint8_t chars[32];
};
static NSString *const PRESENT_SOURCE = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct V { float4 position [[position]]; float2 uv; };\n"
    "vertex V present_vertex(uint id [[vertex_id]]) {\n"
    "    float2 uv = float2((id << 1) & 2, id & 2);\n"
    "    V v; v.position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); v.uv = uv; return v;\n"
    "}\n"
    "fragment float4 present_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "    uint2 at = min(uint2(v.uv * float2(size)), size - 1);\n"
    "    return float4(plane.read(at).rgb, 1);\n"
    "}\n"
    // The picture scaled to the drawable with a filter (VICTORY_METAL_PRESENT_SHARP, on unless 0): bilinear,
    // then sharpened against its four neighbours and held within their range so edges do not ring.
    "fragment float4 present_sharp_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler lin(filter::linear, address::clamp_to_edge);\n"
    "    float2 t = 1.0 / float2(plane.get_width(), plane.get_height());\n"
    "    float3 c = plane.sample(lin, v.uv).rgb;\n"
    "    float3 n = plane.sample(lin, v.uv + float2(0, -t.y)).rgb, s = plane.sample(lin, v.uv + float2(0, t.y)).rgb;\n"
    "    float3 w = plane.sample(lin, v.uv + float2(-t.x, 0)).rgb, e = plane.sample(lin, v.uv + float2(t.x, 0)).rgb;\n"
    "    float3 lo = min(c, min(min(n, s), min(w, e))), hi = max(c, max(max(n, s), max(w, e)));\n"
    "    float3 r = clamp(c + 0.4 * (4.0 * c - n - s - w - e) * 0.25, lo, hi);\n"
    "    return float4(r, 1);\n"
    "}\n"
    "fragment float4 overlay_linear_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler lin(filter::linear, address::clamp_to_edge);\n"
    "    return plane.sample(lin, v.uv);\n"
    "}\n"
    "fragment float4 blend_fragment(V v [[stage_in]], texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]]) {\n"
    "    uint2 size = uint2(a.get_width(), a.get_height());\n"
    "    uint2 at = min(uint2(v.uv * float2(size)), size - 1);\n"
    "    return float4(mix(a.read(at).rgb, b.read(at).rgb, 0.5), 1);\n"
    "}\n"
    "fragment float4 overlay_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "    uint2 at = min(uint2(v.uv * float2(size)), size - 1);\n"
    "    return plane.read(at);\n"
    "}\n"
    "struct FpsHud {\n"
    "    float4 rect;\n"
    "    float4 inv_target;\n"
    "    float4 color;\n"
    "    uint count, fps_chars, pad0, pad1;\n"
    "    uchar chars[32];\n"
    "};\n"
    "constant uchar kHudGlyphs[20][7] = {\n"
    "    {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},\n" // 0
    "    {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},\n" // 1
    "    {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F},\n" // 2
    "    {0x0E,0x11,0x01,0x06,0x01,0x11,0x0E},\n" // 3
    "    {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},\n" // 4
    "    {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},\n" // 5
    "    {0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E},\n" // 6
    "    {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},\n" // 7
    "    {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},\n" // 8
    "    {0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E},\n" // 9
    "    {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C},\n" // 10: .
    "    {0x00,0x00,0x00,0x00,0x00,0x00,0x00},\n" // 11: space
    "    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},\n" // 12: F
    "    {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},\n" // 13: P
    "    {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},\n" // 14: S
    "    {0x00,0x00,0x1A,0x15,0x15,0x11,0x11},\n" // 15: m
    "    {0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E},\n" // 16: s
    "    {0x00,0x00,0x00,0x1F,0x00,0x00,0x00},\n" // 17: -
    "    {0x00,0x00,0x00,0x04,0x00,0x00,0x00},\n" // 18: dot sep
    "    {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F},\n" // 19: G
    "};\n"
    "static inline bool hud_hit(int2 gp, constant FpsHud &h, thread uint &ci_out) {\n"
    "    if (gp.x < 0 || gp.y < 0 || gp.y >= 7) return false;\n"
    "    uint ci = uint(gp.x) / 6u;\n"
    "    uint gx = uint(gp.x) % 6u;\n"
    "    if (ci >= h.count || gx >= 5u) return false;\n"
    "    uchar g = h.chars[ci];\n"
    "    if (g >= 20u) return false;\n"
    "    ci_out = ci;\n"
    "    return ((kHudGlyphs[g][gp.y] >> (4u - gx)) & 1u) != 0u;\n"
    "}\n"
    "vertex V fps_hud_vertex(uint id [[vertex_id]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    const float2 c[6] = { float2(0,0), float2(1,0), float2(0,1), float2(1,0), float2(1,1), float2(0,1) };\n"
    "    float2 k = c[id];\n"
    "    float2 px = h.rect.xy + k * h.rect.zw;\n"
    "    float2 ndc = float2(px.x * h.inv_target.x * 2.0 - 1.0, 1.0 - px.y * h.inv_target.y * 2.0);\n"
    "    V o; o.position = float4(ndc, 0.0, 1.0); o.uv = k * h.rect.zw; return o;\n"
    "}\n"
    "fragment float4 fps_hud_fragment(V v [[stage_in]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    float sc = h.inv_target.z;\n"
    "    float radius = 3.5 * sc;\n"
    "    float2 half_sz = h.rect.zw * 0.5;\n"
    "    float2 q = abs(v.uv - half_sz) - (half_sz - radius);\n"
    "    float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;\n"
    "    if (d > 0.5) discard_fragment();\n"
    "    float edge_a = clamp(0.5 - d, 0.0, 1.0);\n"
    "    float border = smoothstep(-1.5, -0.5, d);\n"
    "    float4 bg = mix(float4(0.05, 0.07, 0.10, 0.76), float4(1.0, 1.0, 1.0, 0.24), border);\n"
    "    bg.a *= edge_a;\n"
    "    int2 gp = int2(floor((v.uv - float2(5.0 * sc, 3.0 * sc)) / sc));\n"
    "    uint ci = 0;\n"
    "    if (hud_hit(gp, h, ci)) {\n"
    "        float3 fg = (ci < h.fps_chars) ? h.color.rgb : float3(0.86, 0.90, 0.94);\n"
    "        return float4(fg, 0.98 * edge_a);\n"
    "    }\n"
    "    uint sci = 0;\n"
    "    if (hud_hit(gp - int2(1, 1), h, sci)) {\n"
    "        return float4(0.0, 0.0, 0.0, 0.85 * edge_a);\n"
    "    }\n"
    "    return bg;\n"
    "}\n";

static int fps_overlay_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_FPS_OVERLAY");
        on = (!e || strcmp(e, "0") != 0) ? 1 : 0;
    }
    return on;
}

static uint8_t hud_char_code(char ch)
{
    if (ch >= '0' && ch <= '9') return (uint8_t)(ch - '0');
    switch (ch) {
    case '.': return 10;
    case ' ': return 11;
    case 'F': return 12;
    case 'P': return 13;
    case 'S': return 14;
    case 'm': return 15;
    case 's': return 16;
    case '-': return 17;
    case '|': return 18;
    case 'G': return 19;
    default:  return 11;
    }
}

static int fg_on(void);
static double fg_real_fps(void);
static void fill_fps_hud(struct fps_hud_uniform *hud, float target_w, float target_h)
{
    static u64 ts[64];
    static int head = 0, count = 0;
    static double disp_fps = -1.0, disp_ms = -1.0;
    static u64 last_update = 0;

    u64 now = now_ns();
    ts[head] = now;
    head = (head + 1) & 63;
    if (count < 64) count++;

    if (count >= 2 && (last_update == 0 || now - last_update >= 200000000ull)) {
        // Walk back up to ~500 ms (at least 2 samples) for a smooth live reading.
        int n = 1;
        u64 oldest = now;
        for (int i = 1; i < count; i++) {
            u64 t = ts[(head - 1 - i) & 63];
            if (now - t > 500000000ull && n >= 2) break;
            oldest = t;
            n++;
        }
        if (n >= 2 && now > oldest) {
            double dt = (double)(now - oldest) * 1e-9;
            disp_fps = (double)(n - 1) / dt;
            disp_ms = (disp_fps > 0.01) ? (1000.0 / disp_fps) : 999.9;
            last_update = now;
        }
    }

    char buf[32];
    int fps_len = 8;
    if (disp_fps >= 0.0) {
        double f = disp_fps > 999.9 ? 999.9 : disp_fps;
        double m = disp_ms > 999.9 ? 999.9 : disp_ms;
        if (fg_on()) { snprintf(buf, sizeof(buf), "%4.1f FPS | FG %4.1f FPS", fg_real_fps() > 999.9 ? 999.9 : fg_real_fps(), f); }
        else snprintf(buf, sizeof(buf), "%4.1f FPS | %4.1f ms", f, m);
    } else {
        snprintf(buf, sizeof(buf), "--.- FPS | --.- ms");
    }

    memset(hud, 0, sizeof(*hud));
    uint32_t len = (uint32_t)strlen(buf);
    if (len > 32) len = 32;
    for (uint32_t i = 0; i < len; i++) hud->chars[i] = hud_char_code(buf[i]);
    hud->count = len;
    hud->fps_chars = (uint32_t)fps_len;

    float sc = (target_h >= 1200.0f) ? 4.0f : ((target_h >= 800.0f) ? 3.0f : 2.0f);
    float box_w = ((float)(len * 6u - 1u) + 10.0f) * sc;
    float box_h = (7.0f + 6.0f) * sc;
    float margin = 6.0f * sc;
    hud->rect[0] = margin;
    hud->rect[1] = margin;
    hud->rect[2] = box_w;
    hud->rect[3] = box_h;
    hud->inv_target[0] = target_w > 0.0f ? (1.0f / target_w) : 0.0f;
    hud->inv_target[1] = target_h > 0.0f ? (1.0f / target_h) : 0.0f;
    hud->inv_target[2] = sc;
    hud->inv_target[3] = 0.0f;

    // With FG the colour follows the game's own rate, not the shown one.
    double col = fg_on() && disp_fps >= 0.0 ? fg_real_fps() : disp_fps;
    if (col < 0.0 || col >= 28.0) {
        hud->color[0] = 0.35f; hud->color[1] = 0.96f; hud->color[2] = 0.55f; hud->color[3] = 1.0f;
    } else if (col >= 20.0) {
        hud->color[0] = 1.00f; hud->color[1] = 0.82f; hud->color[2] = 0.25f; hud->color[3] = 1.0f;
    } else {
        hud->color[0] = 1.00f; hud->color[1] = 0.38f; hud->color[2] = 0.35f; hud->color[3] = 1.0f;
    }
}

static id<MTLRenderPipelineState> make_present_pipeline(void)
{
    if (present_pipeline) return present_pipeline;
    NSError *e = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:PRESENT_SOURCE options:nil error:&e];
    if (!library) {
        fprintf(stderr, "victory_metal: present shader failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"present_vertex"];
    const char *sharp_env = getenv("VICTORY_METAL_PRESENT_SHARP");
    int sharp = !(sharp_env && strcmp(sharp_env, "0") == 0);
    d.fragmentFunction = [library newFunctionWithName:sharp ? @"present_sharp_fragment" : @"present_fragment"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    present_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // The overlay plane over it: lerp by the overlay's alpha (composite.rs).
    d.fragmentFunction = [library newFunctionWithName:sharp ? @"overlay_linear_fragment" : @"overlay_fragment"];
    d.colorAttachments[0].blendingEnabled = YES;
    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
    d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    overlay_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    d.fragmentFunction = [library newFunctionWithName:@"blend_fragment"];
    d.colorAttachments[0].blendingEnabled = NO;
    blend_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    d.colorAttachments[0].blendingEnabled = YES;
    // Live FPS HUD overlay (drawn on top of game & UI overlay).
    d.vertexFunction = [library newFunctionWithName:@"fps_hud_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"fps_hud_fragment"];
    fps_hud_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    return present_pipeline;
}

// 3: presents frame `frame`: texture `texture` scaled to the drawable, or a
// clear to a colour that moves with the frame number when it is 0. The
// present is committed behind everything submitted before it. `cpu_ns` is
// the time in this call, `waited_ns` the part of it spent waiting for a
// drawable. Every `refit` frames the drawable size follows the window.
struct present_args { u64 frame, refit, texture, overlay, ok, width, height, cpu_ns, waited_ns; };

// Diagnostics, off unless VICTORY_METAL_SHOT=<macOS folder> is set: when the
// file <folder>/go exists, the next frame's large render targets (in pass
// order), the presented plane, the overlay plane and the window's picture
// are written as PNGs into the folder, each with a log line (size, format,
// RGB min/max/mean, and whether the plane was a render target that frame).
static const char *shot_dir(void) { static const char *d; static int once; if (!once) { d = getenv("VICTORY_METAL_SHOT"); once = 1; } return d; }
static _Atomic int shot_state; // 0 idle, 1 recording passes, 2 dump at this present
static NSMutableArray<id<MTLTexture>> *shot_rts;
static os_unfair_lock shot_lock = OS_UNFAIR_LOCK_INIT;
static u64 shot_frame;

static void shot_note_pass(MTLRenderPassDescriptor *pass)
{
    if (atomic_load(&shot_state) != 1) return;
    os_unfair_lock_lock(&shot_lock);
    for (int i = 0; i < 8; i++) {
        id<MTLTexture> t = pass.colorAttachments[i].texture;
        if (t && t.width >= 640 && shot_rts.count < 32 && ![shot_rts containsObject:t]) [shot_rts addObject:t];
    }
    os_unfair_lock_unlock(&shot_lock);
}

static float shot_half(uint16_t h)
{
    uint32_t e = h >> 10 & 31, m = h & 1023; float v;
    if (e == 0) v = ldexpf((float)m, -24); else if (e == 31) v = m ? NAN : INFINITY; else v = ldexpf((float)(m | 1024), (int)e - 25);
    return h & 0x8000 ? -v : v;
}
static float shot_f11(uint32_t x, int mb) { uint32_t e = x >> mb & 31, m = x & ((1u << mb) - 1); return e == 0 ? ldexpf((float)m, -14 - mb) : ldexpf((float)(m | (1u << mb)), (int)e - 15 - mb); }

// Bytes per texel of the formats it can write; 0 for the rest.
static int shot_bpp(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatR8Unorm: return 1;
    case MTLPixelFormatR16Float: return 2;
    case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB:
    case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatBGR10A2Unorm: case MTLPixelFormatRG11B10Float: case MTLPixelFormatR32Float: case MTLPixelFormatRG16Float: return 4;
    case MTLPixelFormatRGBA16Float: return 8;
    case MTLPixelFormatRGBA32Float: return 16;
    default: return 0;
    }
}

static void shot_texel(MTLPixelFormat f, const uint8_t *p, float c[4])
{
    uint32_t w = 0; if (shot_bpp(f) == 4) memcpy(&w, p, 4);
    const uint16_t *h = (const uint16_t *)p; const float *fl = (const float *)p;
    c[0] = c[1] = c[2] = 0; c[3] = 1;
    switch (f) {
    case MTLPixelFormatR8Unorm: c[0] = c[1] = c[2] = p[0] / 255.f; break;
    case MTLPixelFormatR16Float: c[0] = c[1] = c[2] = shot_half(h[0]); break;
    case MTLPixelFormatR32Float: c[0] = c[1] = c[2] = fl[0]; break;
    case MTLPixelFormatRG16Float: c[0] = shot_half(h[0]); c[1] = shot_half(h[1]); break;
    case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: for (int i = 0; i < 4; i++) c[i] = p[i] / 255.f; break;
    case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB: c[0] = p[2] / 255.f; c[1] = p[1] / 255.f; c[2] = p[0] / 255.f; c[3] = p[3] / 255.f; break;
    case MTLPixelFormatRGB10A2Unorm: c[0] = (w & 1023) / 1023.f; c[1] = (w >> 10 & 1023) / 1023.f; c[2] = (w >> 20 & 1023) / 1023.f; c[3] = (w >> 30) / 3.f; break;
    case MTLPixelFormatBGR10A2Unorm: c[2] = (w & 1023) / 1023.f; c[1] = (w >> 10 & 1023) / 1023.f; c[0] = (w >> 20 & 1023) / 1023.f; c[3] = (w >> 30) / 3.f; break;
    case MTLPixelFormatRG11B10Float: c[0] = shot_f11(w & 2047, 6); c[1] = shot_f11(w >> 11 & 2047, 6); c[2] = shot_f11(w >> 22, 5); break;
    case MTLPixelFormatRGBA16Float: for (int i = 0; i < 4; i++) c[i] = shot_half(h[i]); break;
    case MTLPixelFormatRGBA32Float: for (int i = 0; i < 4; i++) c[i] = fl[i]; break;
    default: break;
    }
}

struct shot_item { char name[64]; id<MTLTexture> tex; id<MTLBuffer> buf; u64 row; };

// Encodes the copy of level 0, slice 0 of `t` into a shared buffer; NO if its format is not handled.
static BOOL shot_copy(id<MTLBlitCommandEncoder> blit, id<MTLTexture> t, struct shot_item *it)
{
    int bpp = shot_bpp(t.pixelFormat);
    if (!bpp || t.sampleCount > 1 || t.textureType == MTLTextureType3D) {
        fprintf(stderr, "victory_metal: shot %s: %lux%lu format %lu type %lu samples %lu not written\n", it->name,
                (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.pixelFormat, (unsigned long)t.textureType, (unsigned long)t.sampleCount);
        return NO;
    }
    it->row = (u64)t.width * bpp;
    it->buf = [device newBufferWithLength:it->row * t.height options:MTLResourceStorageModeShared];
    if (!it->buf) return NO;
    it->tex = t;
    [blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(t.width, t.height, 1)
                 toBuffer:it->buf destinationOffset:0 destinationBytesPerRow:it->row destinationBytesPerImage:it->row * t.height];
    return YES;
}

static void shot_write(const struct shot_item *it, const char *note)
{
    id<MTLTexture> t = it->tex; size_t w = t.width, h = t.height; int bpp = shot_bpp(t.pixelFormat);
    uint8_t *rgba = malloc(w * h * 4); const uint8_t *src = it->buf.contents;
    float mn[3] = {INFINITY, INFINITY, INFINITY}, mx[3] = {-INFINITY, -INFINITY, -INFINITY}; double sum[3] = {0}, asum = 0;
    for (size_t y = 0; y < h; y++) for (size_t x = 0; x < w; x++) {
        float c[4]; shot_texel(t.pixelFormat, src + y * it->row + x * bpp, c);
        for (int k = 0; k < 3; k++) { if (c[k] < mn[k]) mn[k] = c[k]; if (c[k] > mx[k]) mx[k] = c[k]; sum[k] += c[k]; }
        asum += c[3];
        uint8_t *d = rgba + (y * w + x) * 4;
        for (int k = 0; k < 3; k++) { float v = c[k] != c[k] ? 0 : c[k] < 0 ? 0 : c[k] > 1 ? 1 : c[k]; d[k] = (uint8_t)(v * 255.f + .5f); }
        d[3] = 255; // alpha shown opaque; its mean is logged
    }
    double n = (double)(w * h);
    fprintf(stderr, "victory_metal: shot frame %llu %s: %zux%zu format %lu%s rgb min %.3g %.3g %.3g max %.3g %.3g %.3g mean %.3g %.3g %.3g alpha mean %.3g\n",
            shot_frame, it->name, w, h, (unsigned long)t.pixelFormat, note, mn[0], mn[1], mn[2], mx[0], mx[1], mx[2], sum[0] / n, sum[1] / n, sum[2] / n, asum / n);
    char path[1024]; snprintf(path, sizeof path, "%s/frame%llu-%s.png", shot_dir(), shot_frame, it->name);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(rgba, w, h, 8, w * 4, cs, kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big);
    CGImageRef img = ctx ? CGBitmapContextCreateImage(ctx) : NULL;
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)path, (CFIndex)strlen(path), false);
    CGImageDestinationRef dst = url && img ? CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, NULL) : NULL;
    if (dst) { CGImageDestinationAddImage(dst, img, NULL); if (!CGImageDestinationFinalize(dst)) fprintf(stderr, "victory_metal: shot: %s not written\n", path); CFRelease(dst); }
    else fprintf(stderr, "victory_metal: shot: cannot write %s\n", path);
    if (url) CFRelease(url); if (img) CGImageRelease(img); if (ctx) CGContextRelease(ctx); CGColorSpaceRelease(cs); free(rgba);
}

// VICTORY_FRAMEGEN=1: a simple frame generator. Between two frames of the title's it
// shows one more, the half-way mix of both, then the newer frame half a frame later.
// Moving things ghost; it adds about half a frame of latency.
static int fg_on(void) { static int on = -1; if (on < 0) { const char *v = getenv("VICTORY_FRAMEGEN"); on = v && strcmp(v, "1") == 0; } return on; }
// The title's thread only copies its frame (and UI plane) into a ring of three and
// goes on; a thread of the FG's own shows the mix, waits half a frame, then the frame,
// so waiting for the display never holds the title up.
static id<MTLTexture> fg_ring[3], fg_oring[3];
static int fg_ohas[3], fg_latest = -1, fg_prevslot = -1;
static u64 fg_seq;
static pthread_mutex_t fg_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t fg_cv = PTHREAD_COND_INITIALIZER;
static u64 fg_last;
static double fg_dt = 0.1, fg_fps = -1.0;
static double fg_real_fps(void) { return fg_fps; }
static void fg_tick(void)
{
    u64 now = now_ns();
    if (fg_last) { double dt = (double)(now - fg_last) * 1e-9; if (dt > 0.5) dt = 0.5; fg_dt = fg_fps < 0 ? dt : fg_dt * 0.85 + dt * 0.15; fg_fps = 1.0 / fg_dt; }
    fg_last = now;
}
static id<MTLTexture> fg_fit(id<MTLTexture> have, id<MTLTexture> like)
{
    if (have && have.width == like.width && have.height == like.height && have.pixelFormat == like.pixelFormat) return have;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:like.pixelFormat width:like.width height:like.height mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead; td.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:td];
}
// One picture to the window: the mix of slots `p` and `l` (p >= 0) or slot `l`, the UI and the pill over it.
static void fg_show(int p, int l)
{
    @autoreleasepool {
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (!drawable) return;
        id<MTLTexture> target = drawable.texture;
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pthread_mutex_lock(&submit_lock);
        recover_queue_locked();
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLRenderCommandEncoder> e = [commands renderCommandEncoderWithDescriptor:pass];
        [e waitForFence:fence beforeStages:MTLRenderStageFragment];
        [e setRenderPipelineState:p >= 0 ? blend_pipeline : present_pipeline];
        [e setFragmentTexture:fg_ring[p >= 0 ? p : l] atIndex:0];
        if (p >= 0) [e setFragmentTexture:fg_ring[l] atIndex:1];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (fg_ohas[l] && overlay_pipeline) {
            [e setRenderPipelineState:overlay_pipeline];
            [e setFragmentTexture:fg_oring[l] atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        if (fps_overlay_enabled() && fps_hud_pipeline) {
            struct fps_hud_uniform hud;
            fill_fps_hud(&hud, (float)target.width, (float)target.height);
            [e setRenderPipelineState:fps_hud_pipeline];
            [e setVertexBytes:&hud length:sizeof(hud) atIndex:0];
            [e setFragmentBytes:&hud length:sizeof(hud) atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        }
        [e updateFence:fence afterStages:MTLRenderStageFragment];
        [e endEncoding];
        [commands presentDrawable:drawable];
        [commands commit];
        pthread_mutex_unlock(&submit_lock);
    }
}
static void *fg_thread(void *unused)
{
    (void)unused;
    u64 seen = 0;
    for (;;) {
        pthread_mutex_lock(&fg_mu);
        while (fg_seq == seen) pthread_cond_wait(&fg_cv, &fg_mu);
        seen = fg_seq; int l = fg_latest, p = fg_prevslot; double dt = fg_dt;
        pthread_mutex_unlock(&fg_mu);
        // Above about 25 frames a second a mix adds judder, not smoothness.
        if (p >= 0 && dt > 0.04) {
            fg_show(p, l);
            // Half a frame on screen, unless the next frame is already here.
            struct timespec until; clock_gettime(CLOCK_REALTIME, &until);
            u64 ns = (u64)until.tv_nsec + (u64)(dt * 0.5e9);
            until.tv_sec += (time_t)(ns / 1000000000ull); until.tv_nsec = (long)(ns % 1000000000ull);
            pthread_mutex_lock(&fg_mu);
            while (fg_seq == seen && pthread_cond_timedwait(&fg_cv, &fg_mu, &until) == 0) {}
            int newer = fg_seq != seen;
            pthread_mutex_unlock(&fg_mu);
            if (newer) continue;
        }
        fg_show(-1, l);
    }
    return NULL;
}
static void fg_start(void) { pthread_t th; pthread_create(&th, NULL, fg_thread, NULL); pthread_detach(th); }
// The title's present with VICTORY_FRAMEGEN=1: copy, hand over, return.
static void fg_submit(struct present_args *a)
{
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, fg_start);
    fg_tick();
    id<MTLTexture> cur = TOBJ(a->texture), ov = a->overlay ? TOBJ(a->overlay) : nil;
    pthread_mutex_lock(&fg_mu);
    int l = fg_latest, p = fg_prevslot;
    pthread_mutex_unlock(&fg_mu);
    int w = 0; while (w == l || w == p) w++;
    pthread_mutex_lock(&submit_lock);
    fg_ring[w] = fg_fit(fg_ring[w], cur);
    if (ov) fg_oring[w] = fg_fit(fg_oring[w], ov);
    fg_ohas[w] = ov != nil;
    BOOL fresh = l >= 0 && (fg_ring[l].width != cur.width || fg_ring[l].height != cur.height || fg_ring[l].pixelFormat != cur.pixelFormat);
    recover_queue_locked();
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLBlitCommandEncoder> b = [commands blitCommandEncoder];
    [b waitForFence:fence];
    [b copyFromTexture:cur toTexture:fg_ring[w]];
    if (ov) [b copyFromTexture:ov toTexture:fg_oring[w]];
    [b updateFence:fence];
    if (rr_frag_level() >= 3) [b updateFence:gfence];
    [b endEncoding];
    [commands commit];
    pthread_mutex_unlock(&submit_lock);
    pthread_mutex_lock(&fg_mu);
    fg_prevslot = fresh ? -1 : l; fg_latest = w; fg_seq++;
    pthread_cond_signal(&fg_cv);
    pthread_mutex_unlock(&fg_mu);
    CGSize sz = layer.drawableSize;
    a->width = (u64)sz.width; a->height = (u64)sz.height;
    a->ok = 1;
}

static NTSTATUS present(void *p)
{
    fast_cores();
    if (tl_on()) { os_unfair_lock_lock(&tl_lock); double nowt = tl_now();
        if (tl_phead && nowt - tl_pres[(tl_phead - 1) % 32] > 0.045 && nowt - tl_slow_at > 6.0 && nowt - tl_last_dump > 2.0) { tl_slow = 1; tl_slow_at = nowt; }
        tl_pres[tl_phead++ % 32] = nowt; os_unfair_lock_unlock(&tl_lock); }
    struct present_args *a = p;
    @autoreleasepool {
        if (!layer) return 0;
        u64 start = now_ns();
        if (a->refit) fit_layer();
        if (fg_on() && a->texture && make_present_pipeline() && blend_pipeline) {
            fg_submit(a);
            a->waited_ns = 0;
            a->cpu_ns = now_ns() - start;
            return 0;
        }
        u64 asked = now_ns();
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        a->waited_ns = now_ns() - asked;
        if (!drawable) {
            a->cpu_ns = now_ns() - start;
            return 0;
        }
        id<MTLTexture> target = drawable.texture;
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderPipelineState> pipeline = a->texture ? make_present_pipeline() : nil;
        if (!pipeline && fps_overlay_enabled()) make_present_pipeline();
        if (pipeline) {
            pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        } else {
            double f = (double)(a->frame % 240) / 240.0;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0.1 + 0.5 * f, 0.25, 0.6 - 0.5 * f, 1.0);
        }
        // Encoded and committed under the submit lock: Metal orders a fence's
        // waits and updates as they are encoded, so a command buffer must
        // be committed in the order its fence waits were encoded, or one
        // waits for an update committed after it and the queue stalls.
        pthread_mutex_lock(&submit_lock);
        recover_queue_locked();
        bpx_have = 0; bpx_have2 = 0; bpx_between = 0; bpx_open = 0; // the pass census: a frame's passes against its own
        atomic_fetch_add(&mq_presents, 1);
        atomic_fetch_add(&pull_presents, 1);
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        // VICTORY_METAL_SHOT: arm on <folder>/go (record the next frame's passes), dump at the present after it.
        struct shot_item shots[40]; int nshots = 0; BOOL shooting = NO;
        if (shot_dir()) {
            int st = atomic_load(&shot_state);
            if (st == 0) {
                char go[1024]; snprintf(go, sizeof go, "%s/go", shot_dir());
                if (access(go, F_OK) == 0) { unlink(go); os_unfair_lock_lock(&shot_lock); shot_rts = [NSMutableArray new]; os_unfair_lock_unlock(&shot_lock); atomic_store(&shot_state, 1); }
            } else if (st == 1) {
                shooting = YES; shot_frame = a->frame;
                id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
                [blit waitForFence:fence];
                os_unfair_lock_lock(&shot_lock); NSArray<id<MTLTexture>> *rts = [shot_rts copy]; atomic_store(&shot_state, 2); os_unfair_lock_unlock(&shot_lock);
                for (NSUInteger i = 0; i < rts.count && nshots < 36; i++) { snprintf(shots[nshots].name, 64, "rt%02lu", (unsigned long)i); if (shot_copy(blit, rts[i], &shots[nshots])) nshots++; }
                if (a->texture) { snprintf(shots[nshots].name, 64, "plane"); if (shot_copy(blit, TOBJ(a->texture), &shots[nshots])) nshots++; }
                else fprintf(stderr, "victory_metal: shot frame %llu: no plane texture (the window shows the clear colour)\n", a->frame);
                if (a->overlay) { snprintf(shots[nshots].name, 64, "overlay"); if (shot_copy(blit, TOBJ(a->overlay), &shots[nshots])) nshots++; }
                id<MTLTexture> pt = a->texture ? TOBJ(a->texture) : nil, base = pt.parentTexture ?: pt;
                BOOL was_rt = NO; for (id<MTLTexture> r in rts) if (r == pt || (r.parentTexture ?: r) == base) was_rt = YES;
                fprintf(stderr, "victory_metal: shot frame %llu: %lu render targets >= 640 wide this frame; the plane (%p, base %p, %lux%lu, usage %lu) %s one of them\n",
                        a->frame, (unsigned long)rts.count, (__bridge void *)pt, (__bridge void *)base, (unsigned long)pt.width, (unsigned long)pt.height,
                        (unsigned long)pt.usage, was_rt ? "was" : "was NOT");
                [blit endEncoding];
            }
        }
        id<MTLTexture> shown = a->texture ? TOBJ(a->texture) : nil;
        id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
        // After every encoder submitted before it, and before the next frame
        // overwrites the presented texture (all untracked).
        [encoder waitForFence:fence beforeStages:MTLRenderStageFragment];
        if (pipeline) {
            [encoder setRenderPipelineState:pipeline];
            [encoder setFragmentTexture:shown atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            if (a->overlay && overlay_pipeline) {
                [encoder setRenderPipelineState:overlay_pipeline];
                [encoder setFragmentTexture:TOBJ(a->overlay) atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
        }
        if (fps_overlay_enabled() && fps_hud_pipeline) {
            struct fps_hud_uniform hud;
            fill_fps_hud(&hud, (float)target.width, (float)target.height);
            [encoder setRenderPipelineState:fps_hud_pipeline];
            [encoder setVertexBytes:&hud length:sizeof(hud) atIndex:0];
            [encoder setFragmentBytes:&hud length:sizeof(hud) atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        }
        [encoder updateFence:fence afterStages:MTLRenderStageFragment];
        [encoder endEncoding];
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            // The present's own GPU time, and its place in the busy and idle sums (VICTORY_METAL_CPU_TIMES=1).
            if (done.status == MTLCommandBufferStatusCompleted && done.GPUEndTime > done.GPUStartTime)
                atomic_fetch_add(&present_gpu_ns, (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9));
            if (getenv("VICTORY_METAL_CPU_TIMES")) gap_note(done);
            if (done.status == MTLCommandBufferStatusError) {
                note_revoked(done);
                static _Atomic u64 psaid;
                if (atomic_fetch_add(&psaid, 1) < 4)
                    fprintf(stderr, "victory_metal: present command buffer failed: code %ld, %s\n",
                            (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
            }
        }];
        if (shooting) {
            id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
            snprintf(shots[nshots].name, 64, "window"); if (shot_copy(blit, target, &shots[nshots])) nshots++;
            [blit endEncoding];
        }
        [commands presentDrawable:drawable];
        [commands commit];
        pthread_mutex_unlock(&submit_lock);
        if (shooting) {
            [commands waitUntilCompleted];
            for (int i = 0; i < nshots; i++) shot_write(&shots[i], "");
            for (int i = 0; i < nshots; i++) { shots[i].tex = nil; shots[i].buf = nil; }
            fprintf(stderr, "victory_metal: shot frame %llu: %d images in %s\n", a->frame, nshots, shot_dir());
            atomic_store(&shot_state, 0);
        }
        a->width = target.width;
        a->height = target.height;
        a->cpu_ns = now_ns() - start;
        a->ok = 1;
    }
    return 0;
}

// Diagnostics, off unless VICTORY_METAL_WRAP_CHECK=1: right before Metal wraps a range, the
// bytes in it that are not writable (the GPU's writes there are dropped with no error on an
// M2 Pro, measured: only the protection at wrap time counts), by kind, and the lifts that failed.
static _Atomic u64 wc_protect_failed, wc_wraps, wc_bad, wc_ro, wc_ro_fixed_max, wc_none, wc_hole;
static int wrap_check_on(void) { static int on = -1; if (on < 0) { const char *v = getenv("VICTORY_METAL_WRAP_CHECK"); on = v && strcmp(v, "1") == 0; } return on; }
static void wrap_check(u64 va, u64 len)
{
    mach_vm_address_t cur = va, end = va + len;
    u64 ro = 0, ro_max = 0, none = 0, hole = 0;
    natural_t depth = 0;
    while (cur < end) {
        mach_vm_address_t reg_addr = cur;
        mach_vm_size_t reg_size = 0;
        vm_region_submap_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        if (mach_vm_region_recurse(mach_task_self(), &reg_addr, &reg_size, &depth, (vm_region_recurse_info_t)&info, &count) != KERN_SUCCESS || reg_size == 0) { hole += end - cur; break; }
        if (info.is_submap) { depth++; continue; }
        if (reg_addr >= end) { hole += end - cur; break; }
        if (reg_addr > cur) { hole += reg_addr - cur; cur = reg_addr; }
        mach_vm_address_t seg_end = reg_addr + reg_size < end ? reg_addr + reg_size : end;
        u64 n = seg_end - cur;
        if (!(info.protection & VM_PROT_READ)) none += n;
        else if (!(info.protection & VM_PROT_WRITE)) { if (info.max_protection & VM_PROT_WRITE) ro += n; else ro_max += n; }
        cur = seg_end;
        depth = 0;
    }
    u64 w = atomic_fetch_add(&wc_wraps, 1) + 1;
    if (ro | ro_max | none | hole) {
        u64 k = atomic_fetch_add(&wc_bad, 1);
        atomic_fetch_add(&wc_ro, ro); atomic_fetch_add(&wc_ro_fixed_max, ro_max); atomic_fetch_add(&wc_none, none); atomic_fetch_add(&wc_hole, hole);
        if (k < 20) fprintf(stderr, "victory_metal: wrap check: [%#llx, +%#llx) not all writable: read-only %llu B (max read-only %llu B), no access %llu B, unmapped %llu B\n",
                            va, len, ro, ro_max, none, hole);
    }
    if ((w & 4095) == 0)
        fprintf(stderr, "victory_metal: wrap check: %llu wraps, %llu not all writable; read-only %llu MiB (max read-only %llu MiB), no access %llu MiB, unmapped %llu MiB; failed lifts %llu\n",
                w, atomic_load(&wc_bad), atomic_load(&wc_ro) >> 20, atomic_load(&wc_ro_fixed_max) >> 20, atomic_load(&wc_none) >> 20, atomic_load(&wc_hole) >> 20, atomic_load(&wc_protect_failed));
}

// VICTORY_METAL_WRITABLE_ALIAS=1 (off by default): Metal maps no-copy memory for the GPU with
// the protection it has when wrapped, and drops GPU writes to pages read-only then with no
// error (an M2 Pro, measured). Lifting the title's own pages (the default path below) races
// with the guards and Wine's write watch, which protect them again (seen: a few wraps a
// thousand left partly read-only) and turns those guards off for the pages it lifts. So the
// range is mapped a second time (mach_vm_remap, copy = FALSE: the same pages both ways), the
// alias made read and write, and Metal wraps the alias; the title's address keeps its
// protection. The alias goes with the buffer (its deallocator), which the PE side releases
// only frames after the GPU's last use. Ported from upstream's victory-d3d12 alias.rs
// (1407de0c, e7f5a3c7). 0 where no alias can be made: the range is wrapped as before.
static int writable_alias_on(void) { static int on = -1; if (on < 0) { const char *v = getenv("VICTORY_METAL_WRITABLE_ALIAS"); on = v && strcmp(v, "1") == 0; } return on; }
static u64 writable_alias(u64 va, u64 len)
{
    static _Atomic u64 failed;
    kern_return_t kr = KERN_INVALID_ARGUMENT;
    mach_vm_address_t at = 0;
    if (!((va | len) & (vm_page_size - 1))) {
        vm_prot_t cur, max;
        kr = mach_vm_remap(mach_task_self(), &at, len, 0, VM_FLAGS_ANYWHERE, mach_task_self(), va, FALSE, &cur, &max, VM_INHERIT_NONE);
        if (kr == KERN_SUCCESS) {
            kr = mach_vm_protect(mach_task_self(), at, len, FALSE, VM_PROT_READ | VM_PROT_WRITE);
            if (kr != KERN_SUCCESS) { mach_vm_deallocate(mach_task_self(), at, len); at = 0; }
        } else {
            at = 0;
        }
    }
    if (!at && atomic_fetch_add(&failed, 1) < 8)
        fprintf(stderr, "victory_metal: no writable alias for [%#llx, +%#llx) (kern_return %d): wrapped as before\n", va, len, kr);
    return at;
}

// 4: wraps PE memory [va, va + len) as a shared, untracked Metal buffer with
// no copy, and makes it resident. Both ends must be page-aligned.
struct wrap_args { u64 va, len, ok, handle, gpu; };
// VICTORY_METAL_CPU_TIMES=1: where a wrap's time goes (lifting the Mach protections, creating the buffer, making it resident).
static _Atomic u64 wrap_split_ns[3];
static NTSTATUS wrap(void *p)
{
    struct wrap_args *a = p;
    static int split_on = -1;
    if (split_on < 0) split_on = getenv("VICTORY_METAL_CPU_TIMES") != NULL;
    u64 wt0 = split_on ? now_ns() : 0, wt1 = 0, wt2 = 0;
    @autoreleasepool {
        // Wine implements MEM_WRITE_WATCH by keeping untouched pages at Mach
        // VM_PROT_READ while VirtualQuery reports PAGE_READWRITE (and
        // VirtualProtect(PAGE_READWRITE) leaves VPROT_WRITEWATCH pages
        // VM_PROT_READ). On Apple Silicon, newBufferWithBytesNoCopy maps
        // VM_PROT_READ pages read-only in the GPU MMU, so a GPU write there
        // faults. Lift any writable-max read-only Mach subregions before
        // wrapping so every page receives a read-write GPU mapping.
        // VICTORY_METAL_WRITABLE_ALIAS=1: wrap a read-write alias of the range instead (see writable_alias).
        u64 at = writable_alias_on() ? writable_alias(a->va, a->len) : 0;
        mach_vm_address_t cur = (mach_vm_address_t)a->va;
        mach_vm_address_t end = at ? cur : cur + (mach_vm_address_t)a->len;
        natural_t depth = 0;
        while (cur < end) {
            mach_vm_address_t reg_addr = cur;
            mach_vm_size_t reg_size = 0;
            vm_region_submap_info_data_64_t info;
            mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
            kern_return_t kr = mach_vm_region_recurse(mach_task_self(), &reg_addr, &reg_size, &depth,
                                                      (vm_region_recurse_info_t)&info, &count);
            if (kr != KERN_SUCCESS || reg_size == 0) break;
            if (info.is_submap) {
                depth++;
                continue;
            }
            if (reg_addr >= end) break;
            mach_vm_address_t seg_start = reg_addr > cur ? reg_addr : cur;
            mach_vm_address_t seg_end = reg_addr + reg_size;
            if (seg_end > end) seg_end = end;
            if (seg_end <= cur) break;
            if ((info.protection & VM_PROT_READ) && !(info.protection & VM_PROT_WRITE)
                && (info.max_protection & VM_PROT_WRITE)) {
                if (mach_vm_protect(mach_task_self(), seg_start, seg_end - seg_start, FALSE,
                                    info.protection | VM_PROT_WRITE) != KERN_SUCCESS)
                    atomic_fetch_add(&wc_protect_failed, 1);
            }
            cur = seg_end;
            depth = 0;
        }
        if (wrap_check_on()) wrap_check(at ? at : a->va, a->len);
        if (split_on) wt1 = now_ns();
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)(at ? at : a->va) length:a->len
                                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                deallocator:at ? ^(void *ptr, NSUInteger n) { mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)ptr, n); } : nil];
        if (split_on) wt2 = now_ns();
        if (!b && at) mach_vm_deallocate(mach_task_self(), at, a->len);
        if (!b) {
            static _Atomic u64 refused;
            if (atomic_fetch_add(&refused, 1) < 4) say_memory("a refused wrap");
            return 0;
        }
        b.label = @"w";
        atomic_fetch_add(&mem_wrap, (long long)a->len);
        make_resident(b);
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->ok = 1;
        if (split_on) {
            u64 wt3 = now_ns();
            atomic_fetch_add(&wrap_split_ns[0], wt1 - wt0);
            atomic_fetch_add(&wrap_split_ns[1], wt2 - wt1);
            atomic_fetch_add(&wrap_split_ns[2], wt3 - wt2);
        }
    }
    return 0;
}

// 5: releases a handle (any object this library handed out); a buffer or
// texture also leaves the residency set.
static void prune_empty_tex_heaps(void);
static void keep_heaps(NSUInteger out[3]);
struct release_args { u64 handle; };
static void conc_drop(u64 handle);
// VICTORY_METAL_HOLD_RELEASE=1: command buffers are made without retained references, so a released
// buffer or texture (a wrap of title memory, a texture of a heap) is held (and one not in a heap kept in the residency set) until the GPU has
// finished every command buffer committed up to the next serial after its release, then let go at a
// later submit. Without it, an object leaves at once (or at the next half-second batch) even while a
// command buffer still in flight reads it: a GPU address fault (kIOGPUCommandBufferCallbackErrorPageFault)
// after long play with much memory churn. Off by default.
static int hold_release(void) { static int on = -1; if (on < 0) { const char *v = getenv("VICTORY_METAL_HOLD_RELEASE"); on = v && strcmp(v, "1") == 0; if (on) fprintf(stderr, "victory_metal: released objects held until the GPU is past them (VICTORY_METAL_HOLD_RELEASE)\n"); } return on; }
static NSMutableArray *held_objects;     // released objects, oldest first
static NSMutableArray *held_serials;     // NSNumber: the serial each must see completed
static os_unfair_lock held_lock = OS_UNFAIR_LOCK_INIT;
static NTSTATUS release_now(void *raw);
// Lets go of held objects the GPU is past; called at submit, outside the submit lock's encoding.
static void release_held_in_pool(void);
static void release_held(void)
{
    if (!hold_release()) return;
    // submit runs on a Wine thread with no autorelease pool of its own: without one, the autoreleased
    // subarray below kept every released object alive for ever (device memory 14.5 -> 19.7 GiB).
    // Freed on a queue of its own, not here: letting go of a wrap unmaps its memory and leaves the residency
    // set, and while moving thousands come due at once, which held submit for 400-550 ms frames.
    static dispatch_queue_t q;
    static _Atomic int queued;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ q = dispatch_queue_create("victory.metal.release_held", DISPATCH_QUEUE_SERIAL); });
    int no = 0;
    if (!atomic_compare_exchange_strong(&queued, &no, 1)) return;
    dispatch_async(q, ^{ atomic_store(&queued, 0); @autoreleasepool { release_held_in_pool(); } });
}
static void release_held_in_pool(void)
{
    u64 done = event.signaledValue;
    NSMutableArray *ready = nil;
    os_unfair_lock_lock(&held_lock);
    NSUInteger n = 0;
    while (n < held_serials.count && [held_serials[n] unsignedLongLongValue] <= done) n++;
    if (n) {
        ready = [[held_objects subarrayWithRange:NSMakeRange(0, n)] mutableCopy];
        [held_objects removeObjectsInRange:NSMakeRange(0, n)];
        [held_serials removeObjectsInRange:NSMakeRange(0, n)];
    }
    os_unfair_lock_unlock(&held_lock);
    // Each handed over at +1, as a handle is, so it is freed inside release_now as before.
    while (ready.count) {
        void *raw;
        @autoreleasepool { raw = (__bridge_retained void *)ready.lastObject; [ready removeLastObject]; }
        release_now(raw);
    }
}
static NTSTATUS release_handle(void *p)
{
    struct release_args *a = p;
    remap_drop(a->handle);
    conc_drop(a->handle);
    if (hold_release()) {
        @autoreleasepool {
            // Heap-backed resources (textures of the texture and render target heaps, mostly) are held as well: a
            // texture let go while a command buffer in flight still samples it through a heap slot it read before
            // the slot changed is a GPU address fault too (the faults of 9 December were in passes of skinned and
            // textured shadow and G-buffer draws). Their heap space is reused that much later, so the texture heaps
            // may grow (an earlier trial saw about 160 to 590 heaps in 6 minutes, before held objects were freed off
            // the submit path): VICTORY_METAL_HOLD_HEAP=0 lets them go at once as before, to compare the "tex heaps"
            // count of the memory lines.
            static int hold_heap = -1;
            if (hold_heap < 0) { const char *v = getenv("VICTORY_METAL_HOLD_HEAP"); hold_heap = !(v && strcmp(v, "0") == 0); }
            if (!hold_heap) {
                id peek = (__bridge id)(void *)(uintptr_t)a->handle;
                if ([peek conformsToProtocol:@protocol(MTLResource)] && [(id<MTLResource>)peek heap] != nil) {
                    peek = nil;
                    return release_now((void *)(uintptr_t)a->handle);
                }
                peek = nil;
            }
            id object = (__bridge_transfer id)(void *)(uintptr_t)a->handle;
            // A command buffer being encoded now commits as last_serial + 1.
            u64 after = __atomic_load_n(&last_serial, __ATOMIC_ACQUIRE) + 1;
            os_unfair_lock_lock(&held_lock);
            if (!held_objects) { held_objects = [NSMutableArray new]; held_serials = [NSMutableArray new]; }
            [held_objects addObject:object];
            [held_serials addObject:@(after)];
            os_unfair_lock_unlock(&held_lock);
        }
        return 0;
    }
    return release_now((void *)(uintptr_t)a->handle);
}
static NTSTATUS release_now(void *raw)
{
    @autoreleasepool {
        id object = (__bridge_transfer id)raw;
        // Heap-backed resources stay resident via their owning MTLHeap and are
        // never added to or removed from the residency set individually.
        int from_heap = [object conformsToProtocol:@protocol(MTLResource)] && [(id<MTLResource>)object heap] != nil;
        if (!from_heap && [object conformsToProtocol:@protocol(MTLAllocation)]) {
            os_unfair_lock_lock(&residency_lock);
            if (res_batch()) {
                if (!res_pending_remove) res_pending_remove = [NSMutableArray new];
                [res_pending_remove addObject:object];
            } else {
                [residency removeAllocation:object];
                residency_dirty = 1;
            }
            os_unfair_lock_unlock(&residency_lock);
        }
        if (!from_heap) {
            if ([object conformsToProtocol:@protocol(MTLBuffer)]) {
                u64 n = ((id<MTLBuffer>)object).length;
                atomic_fetch_sub([((id<MTLBuffer>)object).label isEqualToString:@"w"] ? &mem_wrap : &mem_buf, (long long)n);
            } else if ([object conformsToProtocol:@protocol(MTLTexture)] && ((id<MTLTexture>)object).parentTexture == nil && ((id<MTLTexture>)object).buffer == nil) {
                atomic_fetch_sub(&mem_tex, (long long)((id<MTLTexture>)object).allocatedSize);
            }
        }
        object = nil;
        if (from_heap) {
            static _Atomic u64 heap_releases = 0;
            static _Atomic u64 last_prune_ns = 0;
            u64 now = now_ns(), last = atomic_load(&last_prune_ns);
            if ((atomic_fetch_add(&heap_releases, 1) & 255) == 255 || now - last > 1000000000ull) {
                atomic_store(&last_prune_ns, now);
                prune_empty_tex_heaps();
            }
        }
    }
    return 0;
}

// The converter's C API (Apple's Metal shader converter), loaded at run time
// from VICTORY_MSC_LIB. The shader's DXIL container carries its root
// signature, which the converter honours.
typedef struct IRCompiler IRCompiler;
typedef struct IRObject IRObject;
typedef struct IRError IRError;
typedef struct IRMetalLibBinary IRMetalLibBinary;
typedef struct IRShaderReflection IRShaderReflection;
static struct {
    IRCompiler *(*CompilerCreate)(void);
    void (*CompilerDestroy)(IRCompiler *);
    IRObject *(*ObjectCreateFromDXIL)(const uint8_t *, size_t, int);
    IRObject *(*CompileAndLink)(IRCompiler *, const char *, const IRObject *, IRError **);
    int (*ObjectStage)(const IRObject *);
    IRMetalLibBinary *(*LibCreate)(void);
    bool (*ObjectLib)(const IRObject *, int, IRMetalLibBinary *);
    size_t (*LibSize)(const IRMetalLibBinary *);
    size_t (*LibBytes)(const IRMetalLibBinary *, uint8_t *);
    void (*LibDestroy)(IRMetalLibBinary *);
    uint32_t (*ErrorCode)(const IRError *);
    void (*ErrorDestroy)(IRError *);
    IRShaderReflection *(*ReflCreate)(void);
    bool (*ObjectRefl)(const IRObject *, int, IRShaderReflection *);
    const char *(*ReflEntry)(const IRShaderReflection *);
    const char *(*ReflJSON)(const IRShaderReflection *);
    void (*ReflReleaseString)(const char *);
    void (*ReflDestroy)(IRShaderReflection *);
    void (*ObjectDestroy)(IRObject *);
    // Geometry emulation; may be missing (then kind 3 pipelines are refused).
    void (*EnableEmulation)(IRCompiler *, bool);
    void (*HasGeometryShader)(IRCompiler *, bool);
    void (*InputTopology)(IRCompiler *, int);
    // Dual-source blending (IRDualSourceBlendingConfiguration); may be missing.
    void (*DualSource)(IRCompiler *, int);
    // The settings D3DMetal makes (`configure`); each may be missing.
    void (*CompatibilityFlags)(IRCompiler *, uint64_t);
    void (*MinimumFamily)(IRCompiler *, int);
    void (*Yield)(IRCompiler *, bool, int, uint16_t, uint16_t);
    void (*GloballyCoherent)(IRCompiler *, bool);
    void (*FP64Emulation)(IRCompiler *, bool);
    void (*FloatToUnorm)(IRCompiler *, bool);
    void (*PayloadReadWA)(IRCompiler *, bool);
    void (*ShaderDetection)(IRCompiler *, bool);
} ir;
static pthread_mutex_t converter_lock = PTHREAD_MUTEX_INITIALIZER;

static int load_converter(char *err, size_t errlen)
{
    pthread_mutex_lock(&converter_lock);
    int ok = ir.CompilerCreate != NULL;
    if (!ok) {
        const char *path = getenv("VICTORY_MSC_LIB");
        void *h = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
        ok = h != NULL;
        if (!h) snprintf(err, errlen, "dlopen %s: %s", path ? path : "(VICTORY_MSC_LIB unset)", dlerror());
#define SYM(field, name) if (ok && !(*(void **)&ir.field = dlsym(h, name))) { snprintf(err, errlen, "missing %s", name); ok = 0; }
        SYM(CompilerDestroy, "IRCompilerDestroy")
        SYM(ObjectCreateFromDXIL, "IRObjectCreateFromDXIL") SYM(CompileAndLink, "IRCompilerAllocCompileAndLink")
        SYM(ObjectStage, "IRObjectGetMetalIRShaderStage") SYM(LibCreate, "IRMetalLibBinaryCreate")
        SYM(ObjectLib, "IRObjectGetMetalLibBinary") SYM(LibSize, "IRMetalLibGetBytecodeSize")
        SYM(LibBytes, "IRMetalLibGetBytecode") SYM(LibDestroy, "IRMetalLibBinaryDestroy")
        SYM(ErrorCode, "IRErrorGetCode") SYM(ErrorDestroy, "IRErrorDestroy")
        SYM(ReflCreate, "IRShaderReflectionCreate") SYM(ObjectRefl, "IRObjectGetReflection")
        SYM(ReflEntry, "IRShaderReflectionGetEntryPointFunctionName") SYM(ReflDestroy, "IRShaderReflectionDestroy")
        SYM(ReflJSON, "IRShaderReflectionCopyJSONString") SYM(ReflReleaseString, "IRShaderReflectionReleaseString")
        SYM(ObjectDestroy, "IRObjectDestroy")
        if (ok) {
            *(void **)&ir.EnableEmulation = dlsym(h, "IRCompilerEnableGeometryAndTessellationEmulation");
            *(void **)&ir.HasGeometryShader = dlsym(h, "IRCompilerSetHasGeometryShader");
            *(void **)&ir.InputTopology = dlsym(h, "IRCompilerSetInputTopology");
            *(void **)&ir.DualSource = dlsym(h, "IRCompilerSetDualSourceBlendingConfiguration");
            *(void **)&ir.CompatibilityFlags = dlsym(h, "IRCompilerSetCompatibilityFlags");
            *(void **)&ir.MinimumFamily = dlsym(h, "IRCompilerSetMinimumGPUFamily");
            // C++ entries of the converter D3DMetal ships, by their mangled names.
            *(void **)&ir.Yield = dlsym(h, "_Z21IRCompilerEnableYieldP10IRCompilerb17DXIL2AIRYieldModett");
            *(void **)&ir.GloballyCoherent = dlsym(h, "_Z33IRCompilerSupportGloballyCoherentP10IRCompilerb");
            *(void **)&ir.FP64Emulation = dlsym(h, "_Z29IRCompilerEnableFP64EmulationP10IRCompilerb");
            *(void **)&ir.FloatToUnorm = dlsym(h, "_Z27IRCompilerPatchFloatToUnormP10IRCompilerb");
            *(void **)&ir.PayloadReadWA = dlsym(h, "_Z32IRCompilerEnableGOSPayloadReadWAP10IRCompilerb");
            *(void **)&ir.ShaderDetection = dlsym(h, "_Z31IRCompilerEnableShaderDetectionP10IRCompilerb");
        }
        // Last: the other calls test this one to know the table is whole.
        SYM(CompilerCreate, "IRCompilerCreate")
#undef SYM
    }
    pthread_mutex_unlock(&converter_lock);
    return ok;
}

// Part `name` of a DXBC container (its data and size), or NULL where the container cannot be read or has none.
static const uint8_t *dxil_part(u64 dxil, u64 len, const char name[4], uint32_t *size)
{
    if (!dxil || len < 36) return NULL;
    const uint8_t *b = (const uint8_t *)(uintptr_t)dxil;
    if (memcmp(b, "DXBC", 4) != 0) return NULL;
    uint32_t parts = 0;
    memcpy(&parts, b + 28, 4);
    if (parts > 64 || (u64)32 + (u64)parts * 4 > len) return NULL;
    for (uint32_t i = 0; i < parts; i++) {
        uint32_t off = 0, n = 0;
        memcpy(&off, b + 32 + i * 4, 4);
        if ((u64)off + 8 > len) continue;
        memcpy(&n, b + off + 4, 4);
        if ((u64)off + 8 + n > len) continue;
        if (memcmp(b + off, name, 4) == 0) { *size = n; return b + off + 8; }
    }
    return NULL;
}

// The program kind in a DXIL container's program header (the version word's high half): 0 pixel, 1 vertex,
// 2 geometry, 5 compute, 13 mesh, 14 amplification; -1 where it cannot be read.
static int dxil_kind(u64 dxil, u64 len)
{
    uint32_t n = 0, version = 0;
    const uint8_t *p = dxil_part(dxil, len, "DXIL", &n);
    if (!p || n < 4) return -1;
    memcpy(&version, p, 4);
    return (int)(version >> 16);
}

// Whether a DXIL container's feature flags (`SFI0`, bit 0) name doubles; also where they cannot be read, so
// that such a program keeps the converter's FP64 emulation.
static int dxil_has_fp64(u64 dxil, u64 len)
{
    uint32_t n = 0;
    uint64_t features = 0;
    const uint8_t *p = dxil_part(dxil, len, "SFI0", &n);
    if (!p || n < 8) return 1;
    memcpy(&features, p, 8);
    return (features & 1) != 0;
}

// Configure the shader converter with bounds checks, loop yield on Apple 9/10,
// globally coherent views, FP64 emulation, and family workarounds for the
// highest GPU family supported by the device (up to Apple 10). `plain`: the
// program is converted by itself (not a half of the geometry emulation).
static void configure(IRCompiler *compiler, u64 dxil, u64 len, int plain)
{
    int family = gpu_family;
    int yield = (family == 1009 || family == 1010);
    // Bounds check 1, positions inf to NaN 2, minimum LOD clamp 4, LOD bias 8
    // (below Apple 10), position invariance 16, sample NaN to zero 32 (below
    // Apple 10), D3DMetal's 0x80 and 0x100 (below Apple 10), and 0x600.
    uint64_t flags = msc_compat_flags();
    int fp64 = 1, unorm = 1, payload = 1;
    // VICTORY_MSC_STAGE_FLAGS=1: by the program's stage (see `msc_stage_flags`).
    if (msc_stage_flags()) {
        const int kind = plain ? dxil_kind(dxil, len) : -1;
        if (kind == 5) { flags &= ~(uint64_t)(2 | 8 | 16); unorm = 0; payload = 0; }
        else if (kind == 1) { flags &= ~(uint64_t)8; unorm = 0; payload = 0; }
        else if (kind == 0) { flags &= ~(uint64_t)(2 | 16); payload = 0; }
        fp64 = dxil_has_fp64(dxil, len);
        static _Atomic int told;
        if (!atomic_exchange(&told, 1))
            fprintf(stderr, "victory_metal: VICTORY_MSC_STAGE_FLAGS=1: the converter is set up by stage (compute and vertex "
                    "programs without the float-to-unorm patch and the payload read workaround, pixel programs without the "
                    "latter, FP64 emulation only for programs with doubles; first program: kind %d, flags 0x%llx, fp64 %d)\n",
                    kind, (unsigned long long)flags, fp64);
    }
    if (ir.CompatibilityFlags) ir.CompatibilityFlags(compiler, flags);
    if (ir.MinimumFamily) ir.MinimumFamily(compiler, family);
    if (ir.Yield) ir.Yield(compiler, yield, yield ? 3 : 0, yield ? 128 : 0, yield ? 2048 : 0);
    if (ir.GloballyCoherent) ir.GloballyCoherent(compiler, msc_coherent());
    if (ir.FP64Emulation) ir.FP64Emulation(compiler, fp64);
    if (ir.FloatToUnorm) ir.FloatToUnorm(compiler, unorm);
    if (ir.PayloadReadWA) ir.PayloadReadWA(compiler, payload);
    if (ir.ShaderDetection) ir.ShaderDetection(compiler, family >= 1008);
}

// How convert() takes a program: by itself, or as one of the converter's
// geometry emulation: a vertex program feeding a geometry program (its
// object function) or the geometry program (a mesh function).
enum { PLAIN = 0, EMULATED_VERTEX = 1, EMULATED_GEOMETRY = 2 };

// The attribute index the converter gave vertex input `name` (its
// "vertex_inputs" entry's "index"), or -1 if the program reads no such input.
static long vertex_input_index(NSString *json, const char *name)
{
    const char *text = json.UTF8String;
    const char *start = text ? strstr(text, "\"vertex_inputs\":[") : NULL;
    if (!start) return -1;
    const char *end = strchr(start, ']');
    char key[64];
    snprintf(key, sizeof(key), "\"name\":\"%s\"", name);
    const char *at = strstr(start, key);
    if (!at || (end && at > end)) return -1;
    const char *object = at;
    while (object > start && *object != '{') object--;
    const char *index = strstr(object, "\"index\":");
    return index && index < at ? strtol(index + 8, NULL, 10) : -1;
}

// "name":number in a reflection's text, else `otherwise`.
static long number(NSString *json, const char *name, long otherwise)
{
    const char *text = json.UTF8String;
    char key[96];
    snprintf(key, sizeof(key), "\"%s\":", name);
    const char *at = text ? strstr(text, key) : NULL;
    long value;
    return at && sscanf(at + strlen(key), "%ld", &value) == 1 ? value : otherwise;
}

static NSString *ir_cache_key(u64 dxil, u64 len, int mode, int dual)
{
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    uint32_t hdr[3] = {(uint32_t)mode, (uint32_t)dual, (uint32_t)gpu_family};
    CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
    // VICTORY_METAL_MSC_COHERENT=0 converts differently: its keys differ too. The default adds nothing, so
    // the keys (and files) made before the switch stay the ones read.
    if (!msc_coherent()) {
        static const char probe[] = "msc coherent 0";
        CC_SHA256_Update(&ctx, probe, (CC_LONG)(sizeof probe - 1));
    }
    // VICTORY_METAL_FAST_IR / VICTORY_METAL_MSC_FLAGS: the mask in the key too; without them, nothing is added.
    if (msc_flags_custom()) {
        static const char probe[] = "msc flags ";
        uint64_t mask = msc_compat_flags();
        CC_SHA256_Update(&ctx, probe, (CC_LONG)(sizeof probe - 1));
        CC_SHA256_Update(&ctx, &mask, (CC_LONG)sizeof mask);
    }
    // VICTORY_MSC_STAGE_FLAGS=1 converts by stage: its keys differ too; without it, nothing is added.
    if (msc_stage_flags()) {
        static const char probe[] = "msc stage flags 1";
        CC_SHA256_Update(&ctx, probe, (CC_LONG)(sizeof probe - 1));
    }
    CC_SHA256_Update(&ctx, (const void *)(uintptr_t)dxil, (CC_LONG)len);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char d[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        hex[i * 2] = d[digest[i] >> 4];
        hex[i * 2 + 1] = d[digest[i] & 15];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = 0;
    return [NSString stringWithUTF8String:hex];
}

static void on_big_stack(void (^body)(void));

// Converts one DXIL container (carrying its root signature) to a Metal
// function; with `json`, the converter's reflection as text. The emulated
// programs are specialized with the vertex program's output size,
// `*vertex_output` (the vertex program sets it). A pixel program for
// dual-source blending (`dual`) writes its second target as the first
// target's second source. Uses an in-memory and on-disk IR cache; only
// cache misses invoke `libmetalirconverter` (on a big stack).
static id<MTLFunction> convert_as(u64 dxil, u64 len, int mode, long *vertex_output, int dual, char *err, size_t errlen, NSString **json)
{
    static const uint32_t IR_MAGIC = 0x564D4952u; // "VMIR"
    NSString *key = ir_cache_key(dxil, len, mode, dual);
    id<MTLLibrary> library = nil;
    NSString *entry = nil, *reflected = nil;

    // 1. In-memory IR cache lookup.
    os_unfair_lock_lock(&ir_cache_lock);
    NSArray *cached = ir_cache[key];
    os_unfair_lock_unlock(&ir_cache_lock);
    if (cached) {
        library = cached[0];
        entry = cached[1];
        NSString *r = cached[2];
        reflected = r.length ? r : nil;
    }

    // 2. On-disk IR cache lookup.
    NSString *file_path = (!library && ir_cache_dir) ? [ir_cache_dir stringByAppendingPathComponent:[key stringByAppendingString:@".ir"]] : nil;
    if (!library && file_path) {
        NSData *blob = [NSData dataWithContentsOfFile:file_path];
        if (blob.length >= 16) {
            const uint8_t *p = (const uint8_t *)blob.bytes;
            uint32_t h[4];
            memcpy(h, p, 16);
            if (h[0] == IR_MAGIC && (size_t)16 + h[1] + h[2] + h[3] == blob.length && h[1] > 0 && h[3] > 0) {
                NSString *e_str = [[NSString alloc] initWithBytes:p + 16 length:h[1] encoding:NSUTF8StringEncoding];
                NSString *j_str = h[2] ? [[NSString alloc] initWithBytes:p + 16 + h[1] length:h[2] encoding:NSUTF8StringEncoding] : nil;
                dispatch_data_t data = dispatch_data_create(p + 16 + h[1] + h[2], h[3], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                NSError *lib_err = nil;
                id<MTLLibrary> lib = [device newLibraryWithData:data error:&lib_err];
                if (lib && e_str) {
                    library = lib;
                    entry = e_str;
                    reflected = j_str;
                    os_unfair_lock_lock(&ir_cache_lock);
                    ir_cache[key] = @[library, entry, reflected ?: @""];
                    os_unfair_lock_unlock(&ir_cache_lock);
                }
            }
        }
    }

    // 3. Cache miss: run Apple's DXIL-to-Metal-IR converter.
    if (!library) {
        if (!load_converter(err, errlen)) return nil;
        IRCompiler *compiler = ir.CompilerCreate();
        configure(compiler, dxil, len, mode == PLAIN);
        if (dual) {
            if (!ir.DualSource) {
                snprintf(err, errlen, "this converter has no dual-source blending");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            // IRDualSourceBlendingConfigurationForceEnabled.
            ir.DualSource(compiler, 1);
        }
        if (mode != PLAIN) {
            if (!ir.EnableEmulation || !ir.HasGeometryShader || !ir.InputTopology) {
                snprintf(err, errlen, "this converter has no geometry emulation");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            ir.EnableEmulation(compiler, true);
            if (mode == EMULATED_VERTEX) {
                ir.HasGeometryShader(compiler, true);
                // Triangles: the only input the recorder feeds a geometry program.
                ir.InputTopology(compiler, 3);
            }
        }
        IRObject *in = ir.ObjectCreateFromDXIL((const uint8_t *)(uintptr_t)dxil, len, 0);
        __block IRError *e = NULL;
        __block IRObject *out = NULL;
        if (in) {
            on_big_stack(^{
                out = ir.CompileAndLink(compiler, NULL, in, &e);
            });
        }
        if (!out) {
            snprintf(err, errlen, "the converter refused it (error %u)", e ? ir.ErrorCode(e) : 0);
            if (e) ir.ErrorDestroy(e);
            if (in) ir.ObjectDestroy(in);
            ir.CompilerDestroy(compiler);
            return nil;
        }
        int stage = ir.ObjectStage(out);
        IRMetalLibBinary *lib = ir.LibCreate();
        NSMutableData *bytes = nil;
        if (ir.ObjectLib(out, stage, lib)) {
            bytes = [NSMutableData dataWithLength:ir.LibSize(lib)];
            ir.LibBytes(lib, bytes.mutableBytes);
        }
        entry = @"main";
        IRShaderReflection *r = ir.ReflCreate();
        if (ir.ObjectRefl(out, stage, r)) {
            if (ir.ReflEntry(r)) entry = [NSString stringWithUTF8String:ir.ReflEntry(r)];
            // Always capture reflection JSON so cache hits serve any caller needing it.
            const char *text = ir.ReflJSON(r);
            if (text) {
                reflected = [NSString stringWithUTF8String:text];
                ir.ReflReleaseString(text);
            }
        }
        ir.ReflDestroy(r);
        ir.LibDestroy(lib);
        ir.ObjectDestroy(out);
        ir.ObjectDestroy(in);
        ir.CompilerDestroy(compiler);
        if (!bytes) {
            snprintf(err, errlen, "no metallib for stage %d", stage);
            return nil;
        }
        NSError *lib_err = nil;
        dispatch_data_t data = dispatch_data_create(bytes.bytes, bytes.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        library = [device newLibraryWithData:data error:&lib_err];
        if (!library) {
            snprintf(err, errlen, "newLibraryWithData: %s", lib_err.localizedDescription.UTF8String ?: "?");
            return nil;
        }
        os_unfair_lock_lock(&ir_cache_lock);
        ir_cache[key] = @[library, entry, reflected ?: @""];
        os_unfair_lock_unlock(&ir_cache_lock);
        if (file_path) {
            NSData *e_data = [entry dataUsingEncoding:NSUTF8StringEncoding];
            NSData *j_data = reflected ? [reflected dataUsingEncoding:NSUTF8StringEncoding] : [NSData data];
            uint32_t h[4] = {IR_MAGIC, (uint32_t)e_data.length, (uint32_t)j_data.length, (uint32_t)bytes.length};
            NSMutableData *out_blob = [NSMutableData dataWithCapacity:16 + e_data.length + j_data.length + bytes.length];
            [out_blob appendBytes:h length:16];
            [out_blob appendData:e_data];
            [out_blob appendData:j_data];
            [out_blob appendData:bytes];
            NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d.%llu", file_path, (int)getpid(), (u64)(uintptr_t)pthread_self()];
            if ([out_blob writeToFile:tmp atomically:NO]) {
                rename(tmp.UTF8String, file_path.UTF8String);
            } else {
                unlink(tmp.UTF8String);
            }
        }
    }

    if (json) *json = reflected;
    NSError *error = nil;
    if (mode == PLAIN) {
        id<MTLFunction> function = [library newFunctionWithName:entry];
        if (!function) snprintf(err, errlen, "no function: %s", error.localizedDescription.UTF8String ?: "");
        return function;
    }
    if (mode == EMULATED_VERTEX) {
        *vertex_output = number(reflected, "vertex_output_size_in_bytes", 0);
        entry = [entry stringByAppendingString:@".dxil_irconverter_object_shader"];
    }
    MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
    bool tessellation = false;
    int size = (int)*vertex_output;
    [constants setConstantValue:&tessellation type:MTLDataTypeBool withName:@"tessellationEnabled"];
    [constants setConstantValue:&size type:MTLDataTypeInt withName:@"vertex_shader_output_size_fc"];
    id<MTLFunction> function = [library newFunctionWithName:entry constantValues:constants error:&error];
    if (!function) snprintf(err, errlen, "no %s: %s", entry.UTF8String, error.localizedDescription.UTF8String ?: "");
    return function;
}

static id<MTLFunction> convert(u64 dxil, u64 len, char *err, size_t errlen, NSString **json)
{
    return convert_as(dxil, len, PLAIN, NULL, 0, err, errlen, json);
}

// "name":[x,y,z] in a reflection's text, into `out`.
static void three(NSString *json, const char *name, u64 *out)
{
    const char *text = json.UTF8String;
    char key[64];
    snprintf(key, sizeof(key), "\"%s\":[", name);
    const char *at = text ? strstr(text, key) : NULL;
    unsigned x = 0, y = 0, z = 0;
    if (at && sscanf(at + strlen(key), "%u,%u,%u", &x, &y, &z) == 3) {
        out[0] = x;
        out[1] = y;
        out[2] = z;
    }
}

// Runs `body` on a thread with a 16 MiB stack (the converter recurses
// deeply; the unix-call stack is 1 MiB).
static void *run_block(void *p)
{
    void (^body)(void) = (__bridge void (^)(void))p;
    body();
    return NULL;
}
static void on_big_stack(void (^body)(void))
{
    pthread_attr_t attr;
    pthread_t thread;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16 << 20);
    if (pthread_create(&thread, &attr, run_block, (__bridge void *)body) == 0) pthread_join(thread, NULL);
}

// 6: a compute pipeline from a DXIL container that carries its root
// signature; `threads` is its thread-group size.
struct pipeline_args { u64 kind, dxil, len, ok, handle, threads_x, threads_y, threads_z, convert_us, build_us; char err[256]; };
static int use_binary_archive(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    return on && binary_archive != nil;
}

// VICTORY_METAL_CONCURRENT_PIPES=<fnv,fnv,...> (the FNV-1a hashes `VICTORY_METAL_GPU_TIMES=1` logs for each
// compute pipeline): runs of dispatches of these pipelines go to a concurrent encoder instead of the serial one
// (their dispatches may overlap; the title's own barriers still apply, and the encoders stay ordered by fences).
// Only for pipelines whose dispatches write independent cells; off by default.
// A released handle's address is reused by later objects, so release drops it from the list.
static u64 conc_handles[64];
static int conc_n;
static os_unfair_lock conc_lock = OS_UNFAIR_LOCK_INIT;
static int conc_pipe(u64 handle)
{
    int found = 0;
    os_unfair_lock_lock(&conc_lock);
    for (int i = 0; i < conc_n; i++) if (conc_handles[i] == handle) found = 1;
    os_unfair_lock_unlock(&conc_lock);
    return found;
}
// VICTORY_METAL_SPLIT_FNV=<fnv,fnv,...> with VICTORY_METAL_GPU_TIMES=1: a compute encoder whose first dispatch
// runs one of these pipelines is ended after it, and so is every compute encoder after it up to the next render
// pass or blit encoder (a chain, at most SW_MAX encoders): each dispatch gets timestamps of its own, where the
// timing sums an encoder by its first pipeline, and the chain's encoders are summed by place every 5 s. Each
// extra encoder waits on the fence, so the chain runs a little slower; a probe, off by default. Under conc_lock.
#define SW_MAX 512
static u64 split_handles[64];
static int split_n;
static int split_pipe(u64 handle)
{
    int found = 0;
    os_unfair_lock_lock(&conc_lock);
    for (int i = 0; i < split_n; i++) if (split_handles[i] == handle) found = 1;
    os_unfair_lock_unlock(&conc_lock);
    return found;
}
static void conc_drop(u64 handle)
{
    if (!conc_n && !split_n) return;
    os_unfair_lock_lock(&conc_lock);
    for (int i = 0; i < conc_n; i++) if (conc_handles[i] == handle) { conc_handles[i] = conc_handles[--conc_n]; break; }
    for (int i = 0; i < split_n; i++) if (split_handles[i] == handle) { split_handles[i] = split_handles[--split_n]; break; }
    os_unfair_lock_unlock(&conc_lock);
}
// VICTORY_METAL_GPU_TIMES=1: each compute pipeline's FNV by handle, for the chain's lines (a handle made again
// takes its new hash).
#define PFN_MAX 16384
static u64 pf_h[PFN_MAX], pf_fnv[PFN_MAX];
static int pf_n;
static os_unfair_lock pf_lock = OS_UNFAIR_LOCK_INIT;
static void pf_note(u64 handle, u64 fnv)
{
    os_unfair_lock_lock(&pf_lock);
    int i = 0;
    while (i < pf_n && pf_h[i] != handle) i++;
    if (i < PFN_MAX) { pf_h[i] = handle; pf_fnv[i] = fnv; if (i == pf_n) pf_n++; }
    os_unfair_lock_unlock(&pf_lock);
}
static u64 pf_find(u64 handle)
{
    u64 fnv = 0;
    os_unfair_lock_lock(&pf_lock);
    for (int i = 0; i < pf_n; i++) if (pf_h[i] == handle) { fnv = pf_fnv[i]; break; }
    os_unfair_lock_unlock(&pf_lock);
    return fnv;
}

static NTSTATUS make_pipeline(void *p)
{
    struct pipeline_args *a = p;
    if (a->kind != 0) {
        SAY(a->err, "pipeline kind %llu: use the graphics entry", a->kind);
        return 0;
    }
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        id<MTLFunction> function = convert(a->dxil, a->len, a->err, sizeof(a->err), &json);
        a->convert_us = (now_ns() - t) / 1000;
        if (!function) return 0;
        three(json, "tg_size", &a->threads_x);
        t = now_ns();
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = nil;
        if (use_binary_archive()) {
            MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
            cd.computeFunction = function;
            cd.binaryArchives = @[binary_archive];
            pthread_rwlock_rdlock(&archive_lock);
            pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
            pthread_rwlock_unlock(&archive_lock);
            if (!pipeline) {
                cd.binaryArchives = nil;
                pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&error];
                if (pipeline) {
                    pthread_rwlock_wrlock(&archive_lock);
                    [binary_archive addComputePipelineFunctionsWithDescriptor:cd error:nil];
                    pthread_rwlock_unlock(&archive_lock);
                    mark_archive_dirty();
                }
            }
        } else {
            pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        }
        a->build_us = (now_ns() - t) / 1000;
        if (!pipeline) {
            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
            return 0;
        }
        a->handle = hand_out(pipeline);
        const char *conc_list = getenv("VICTORY_METAL_CONCURRENT_PIPES");
        if (conc_list || getenv("VICTORY_METAL_GPU_TIMES") || error_detail()) {
            u64 h = 1469598103934665603ull;
            for (u64 i = 0; i < a->len; i++) h = (h ^ ((const unsigned char *)(uintptr_t)a->dxil)[i]) * 1099511628211ull;
            // What bounds how many of its threads a core keeps (registers: max threads; group memory: its length).
            if (getenv("VICTORY_METAL_GPU_TIMES"))
                fprintf(stderr, "victory_metal: compute pipeline %#llx dxil %llu bytes fnv %016llx max threads %lu width %lu group memory %lu\n",
                        a->handle, a->len, h, (unsigned long)pipeline.maxTotalThreadsPerThreadgroup,
                        (unsigned long)pipeline.threadExecutionWidth, (unsigned long)pipeline.staticThreadgroupMemoryLength);
            char hex[17];
            snprintf(hex, sizeof hex, "%016llx", h);
            const char *split_list = getenv("VICTORY_METAL_SPLIT_FNV");
            // VICTORY_METAL_ERROR_DETAIL=1: the hash by handle for an encoder's signposts.
            if (error_detail() && !getenv("VICTORY_METAL_GPU_TIMES")) pf_note(a->handle, h);
            if (getenv("VICTORY_METAL_GPU_TIMES")) {
                pf_note(a->handle, h);
                if (split_list && strcasestr(split_list, hex) && split_n < 64) {
                    os_unfair_lock_lock(&conc_lock);
                    split_handles[split_n++] = a->handle;
                    os_unfair_lock_unlock(&conc_lock);
                    fprintf(stderr, "victory_metal: pipeline %#llx (fnv %s) starts a chain of one-dispatch encoders (VICTORY_METAL_SPLIT_FNV)\n", a->handle, hex);
                }
            }
            if (conc_list && strcasestr(conc_list, hex) && conc_n < 64) {
                os_unfair_lock_lock(&conc_lock);
                conc_handles[conc_n++] = a->handle;
                os_unfair_lock_unlock(&conc_lock);
                fprintf(stderr, "victory_metal: pipeline %#llx (fnv %s) dispatches concurrently (VICTORY_METAL_CONCURRENT_PIPES)\n", a->handle, hex);
            }
        }
        a->ok = 1;
    }
    return 0;
}

// 12: a render pipeline: kind 1, a vertex and a fragment program; kind 2, a
// mesh and a fragment program (no object stage); kind 3, a vertex, a
// geometry and a fragment program, through the converter's geometry
// emulation (the vertex program as an object function, the geometry
// program as a mesh function). `fragment` may be 0 (depth only). Formats are MTLPixelFormat values; each `blend` word packs
// one target's state: enabled (bit 0), source and destination factors and
// operation for colour (bits 1-5, 6-10, 11-13) and alpha (14-18, 19-23,
// 24-26), and the MTLColorWriteMask (27-30). `topology` is the input
// MTLPrimitiveTopologyClass of a vertex pipeline. `threads` returns a mesh
// program's thread-group size; for kind 3, the vertices an object thread
// group runs (whole triangles whose outputs fit the payload), the input
// triangles a mesh thread group takes and the geometry program's instances.
// A vertex input of an input layout: the converter's name for it (the
// semantic in lower case and its index), MTLVertexFormat, byte offset, the
// title's vertex buffer slot, per instance, instance step rate.
struct vertex_input { char name[40]; u64 format, offset, slot, instanced, step_rate; };
struct graphics_args {
    u64 kind, first, first_len, geometry, geometry_len, fragment, fragment_len;
    u64 colors[8], depth, stencil, samples, alpha_to_coverage, topology, blend[8];
    u64 inputs;
    struct vertex_input input[16];
    u64 ok, handle, threads[3], convert_us, build_us;
    char err[256];
};
static NTSTATUS make_graphics(void *p)
{
    struct graphics_args *a = p;
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        long vertex_output = 0;
        id<MTLFunction> first = a->kind == 3
            ? convert_as(a->first, a->first_len, EMULATED_VERTEX, &vertex_output, 0, a->err, sizeof(a->err), NULL)
            : convert(a->first, a->first_len, a->err, sizeof(a->err), &json);
        id<MTLFunction> geometry = first && a->kind == 3
            ? convert_as(a->geometry, a->geometry_len, EMULATED_GEOMETRY, &vertex_output, 0, a->err, sizeof(a->err), &json)
            : nil;
        // Dual-source blending: the first target's blending reads the
        // second source (MTLBlendFactorSource1Color to
        // OneMinusSource1Alpha, 15 to 18).
        static const int factors_at[] = {1, 6, 14, 19};
        int dual = 0;
        for (int i = 0; i < 4 && (a->blend[0] & 1); i++) {
            u64 factor = a->blend[0] >> factors_at[i] & 31;
            dual |= factor >= 15 && factor <= 18;
        }
        id<MTLFunction> fragment = first && (a->kind != 3 || geometry) && a->fragment
            ? convert_as(a->fragment, a->fragment_len, PLAIN, NULL, dual, a->err, sizeof(a->err), NULL) : nil;
        a->convert_us = (now_ns() - t) / 1000;
        if (!first || (a->kind == 3 && !geometry) || (a->fragment && !fragment)) return 0;
            t = now_ns();
            NSError *error = nil;
            id<MTLRenderPipelineState> pipeline = nil;
            void (^targets)(MTLRenderPipelineColorAttachmentDescriptorArray *) = ^(MTLRenderPipelineColorAttachmentDescriptorArray *colors) {
                for (int i = 0; i < 8; i++) {
                    if (!a->colors[i]) continue;
                    MTLRenderPipelineColorAttachmentDescriptor *c = colors[i];
                    u64 b = a->blend[i];
                    c.pixelFormat = (MTLPixelFormat)a->colors[i];
                    c.blendingEnabled = b & 1;
                    c.sourceRGBBlendFactor = (MTLBlendFactor)(b >> 1 & 31);
                    c.destinationRGBBlendFactor = (MTLBlendFactor)(b >> 6 & 31);
                    c.rgbBlendOperation = (MTLBlendOperation)(b >> 11 & 7);
                    c.sourceAlphaBlendFactor = (MTLBlendFactor)(b >> 14 & 31);
                    c.destinationAlphaBlendFactor = (MTLBlendFactor)(b >> 19 & 31);
                    c.alphaBlendOperation = (MTLBlendOperation)(b >> 24 & 7);
                    c.writeMask = (MTLColorWriteMask)(b >> 27 & 15);
                }
            };
            if (a->kind == 1) {
                MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                d.vertexFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)a->topology;
                // An input layout: Metal's vertex fetch, the converter's
                // stage-in attributes from 11, the title's slot s at buffer
                // 6 + s, strides given with each draw's buffers.
                if (a->inputs) {
                    MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
                    for (u64 i = 0; i < a->inputs && i < 16; i++) {
                        const struct vertex_input *e = &a->input[i];
                        char name[41];
                        memcpy(name, e->name, 40);
                        name[40] = 0;
                        long index = vertex_input_index(json, name);
                        if (index < 0) continue;
                        MTLVertexAttributeDescriptor *at = v.attributes[11 + index];
                        at.format = (MTLVertexFormat)e->format;
                        at.offset = e->offset;
                        at.bufferIndex = 6 + e->slot;
                        MTLVertexBufferLayoutDescriptor *l = v.layouts[6 + e->slot];
                        l.stride = MTLBufferLayoutStrideDynamic;
                        if (!e->instanced) {
                            l.stepFunction = MTLVertexStepFunctionPerVertex;
                        } else if (e->step_rate) {
                            l.stepFunction = MTLVertexStepFunctionPerInstance;
                            l.stepRate = e->step_rate;
                        } else {
                            l.stepFunction = MTLVertexStepFunctionConstant;
                            l.stepRate = 0;
                        }
                    }
                    d.vertexDescriptor = v;
                }
                if (use_binary_archive()) {
                    d.binaryArchives = @[binary_archive];
                    pthread_rwlock_rdlock(&archive_lock);
                    pipeline = [device newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    pthread_rwlock_unlock(&archive_lock);
                    if (!pipeline) {
                        d.binaryArchives = nil;
                        pipeline = [device newRenderPipelineStateWithDescriptor:d error:&error];
                        if (pipeline) {
                            pthread_rwlock_wrlock(&archive_lock);
                            [binary_archive addRenderPipelineFunctionsWithDescriptor:d error:nil];
                            pthread_rwlock_unlock(&archive_lock);
                            mark_archive_dirty();
                        }
                    }
                } else {
                    pipeline = [device newRenderPipelineStateWithDescriptor:d error:&error];
                }
            } else if (a->kind == 2) {
                three(json, "num_threads", a->threads);
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.meshFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                u64 threads = a->threads[0] * (a->threads[1] ? a->threads[1] : 1) * (a->threads[2] ? a->threads[2] : 1);
                if (threads) d.maxTotalThreadsPerMeshThreadgroup = threads;
                if (use_binary_archive()) {
                    d.binaryArchives = @[binary_archive];
                    pthread_rwlock_rdlock(&archive_lock);
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    pthread_rwlock_unlock(&archive_lock);
                    if (!pipeline) {
                        d.binaryArchives = nil;
                        pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                        if (pipeline) {
                            pthread_rwlock_wrlock(&archive_lock);
                            [binary_archive addMeshRenderPipelineFunctionsWithDescriptor:d error:nil];
                            pthread_rwlock_unlock(&archive_lock);
                            mark_archive_dirty();
                        }
                    }
                } else {
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                }
            } else if (a->kind == 3) {
                long payload = number(json, "max_payload_size_in_bytes", 0);
                long prims = number(json, "max_input_primitives_per_mesh_threadgroup", 0);
                if (vertex_output <= 0 || payload <= 0 || prims <= 0) {
                    SAY(a->err, "geometry emulation sizes: vertex output %ld, payload %ld, primitives %ld", vertex_output, payload, prims);
                    return 0;
                }
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.objectFunction = first;
                d.meshFunction = geometry;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                if (use_binary_archive()) {
                    d.binaryArchives = @[binary_archive];
                    pthread_rwlock_rdlock(&archive_lock);
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    pthread_rwlock_unlock(&archive_lock);
                    if (!pipeline) {
                        d.binaryArchives = nil;
                        pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                        if (pipeline) {
                            pthread_rwlock_wrlock(&archive_lock);
                            [binary_archive addMeshRenderPipelineFunctionsWithDescriptor:d error:nil];
                            pthread_rwlock_unlock(&archive_lock);
                            mark_archive_dirty();
                        }
                    }
                } else {
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                }
                // Whole triangles: as many as the payload holds and an
                // object thread group runs.
                long most = pipeline ? (long)pipeline.maxTotalThreadsPerObjectThreadgroup : 0;
                long vertices = payload / vertex_output / 3 * 3;
                if (vertices > most / 3 * 3) vertices = most / 3 * 3;
                if (pipeline && vertices < 3) {
                    SAY(a->err, "geometry emulation: a %ld-byte vertex leaves no triangle in %ld payload bytes", vertex_output, payload);
                    return 0;
                }
                a->threads[0] = (u64)vertices;
                a->threads[1] = (u64)prims;
                a->threads[2] = (u64)number(json, "instance_count", 1);
            } else {
                SAY(a->err, "graphics kind %llu unknown", a->kind);
                return 0;
            }
            a->build_us = (now_ns() - t) / 1000;
            if (!pipeline) {
                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                return 0;
            }
            a->handle = hand_out(pipeline);
            a->ok = 1;
        }
    return 0;
}

// 13: a depth-stencil state. Compares are MTLCompareFunction values, the
// stencil operations MTLStencilOperation values (front, then back face:
// fail, depth fail, pass, compare).
struct depth_args { u64 compare, write, stencil, front[4], back[4], read_mask, write_mask, ok, handle; };
static NTSTATUS make_depth(void *p)
{
    struct depth_args *a = p;
    @autoreleasepool {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = (MTLCompareFunction)a->compare;
        d.depthWriteEnabled = a->write != 0;
        if (a->stencil) {
            MTLStencilDescriptor *faces[2] = {[MTLStencilDescriptor new], [MTLStencilDescriptor new]};
            const u64 *ops[2] = {a->front, a->back};
            for (int f = 0; f < 2; f++) {
                faces[f].stencilFailureOperation = (MTLStencilOperation)ops[f][0];
                faces[f].depthFailureOperation = (MTLStencilOperation)ops[f][1];
                faces[f].depthStencilPassOperation = (MTLStencilOperation)ops[f][2];
                faces[f].stencilCompareFunction = (MTLCompareFunction)ops[f][3];
                faces[f].readMask = (uint32_t)a->read_mask;
                faces[f].writeMask = (uint32_t)a->write_mask;
            }
            d.frontFaceStencil = faces[0];
            d.backFaceStencil = faces[1];
        }
        id<MTLDepthStencilState> state = [device newDepthStencilStateWithDescriptor:d];
        if (!state) return 0;
        a->handle = hand_out(state);
        a->ok = 1;
    }
    return 0;
}

// The command stream: 64-bit words, each command a header word (kind in
// bits 0-15, its length in words, header included, in bits 16-31) and its
// operands. Kinds (crates/victory-gpu/src/metal/stream.rs keeps the same):
enum {
    K_DISPATCH = 1,  // pipeline, resource heap, sampler heap, tlab address, tlab bytes, groups x y z, threads x y z
    K_BARRIER = 2,   // earlier writes are visible to later commands; operands: none, or one to eight textures (the
                     // barrier is for those alone); hints in the header's high half (K_BARRIER_*)
    K_COPY = 3,      // source buffer, source offset, destination buffer, destination offset, bytes
    K_FILL = 4,      // buffer, offset, bytes, byte value
    K_PASS = 5,      // a render pass: 8 colours (texture, level | slice << 16, load | store << 8,
                     // clear red | green << 32, clear blue | alpha << 32, as float bits), depth
                     // (texture, level | slice << 16, load | store << 8, clear depth bits), stencil
                     // (texture, level | slice << 16, load | store << 8, clear value), width,
                     // height, samples, layers. Load: 0 load, 1 clear, 2 don't care. Store: 0
                     // store, 1 don't care. Bit 16 of the depth's actions (K_PASS_DEPTH_READ_ONLY): the
                     // title's depth view is read-only (read by VICTORY_METAL_MERGE_PASSES alone).
    K_END_PASS = 6,  // (nothing)
    K_RENDER_PIPELINE = 7, // pipeline, depth-stencil state (0: none)
    K_RASTER = 8,    // cull, winding, fill, depth bias, slope, clamp (float bits), depth clip mode
    K_VIEWPORTS = 9, // count, then x | y << 32, width | height << 32, near | far << 32 (float bits) each
    K_SCISSORS = 10, // count, then x | y << 32, width | height << 32 each
    K_BLEND_COLOR = 11, // red | green << 32, blue | alpha << 32 (float bits)
    K_STENCIL_REF = 12, // front, back
    K_ARGS = 13,     // stage (0 vertex, 1 fragment, 2 mesh, 3 object), tlab address, tlab bytes, resource heap, sampler heap
    K_DRAW = 14,     // primitive, vertex start, vertex count, instances, base instance
    K_DRAW_INDEXED = 15, // primitive, index count, index type (0 16-bit, 1 32-bit), index buffer,
                     // index offset, instances, base vertex, base instance
    K_DRAW_MESH = 16, // groups x y z, threads per mesh group x y z
    K_UPLOAD = 17,   // buffer, offset, row bytes, image bytes, texture, level, slice, x, y, z, width, height, depth
    K_DOWNLOAD = 18, // texture, level, slice, x, y, z, width, height, depth, buffer, offset, row bytes, image bytes
    K_DRAW_GEOMETRY = 19, // through a kind 3 pipeline: index type (0 none, 1 16-bit, 2 32-bit), index
                     // buffer GPU address, count, instances, first vertex or index, base vertex,
                     // base instance, vertices per object group, triangles per mesh group, instances
                     // of the geometry program
    K_COPY_TEXTURE = 20, // source texture, slice, level, x, y, z, width, height, depth, destination
                     // texture, slice, level, x, y, z
    K_VERTEX_BUFFERS = 22, // count, then per buffer: the title's slot, buffer, offset, stride
    K_INDIRECT = 21, // ExecuteIndirect of one argument: kind (0 draw, 1 indexed draw, 2 dispatch, 3 mesh
                     // dispatch), records buffer, offset, stride, most records, count buffer (0: none),
                     // offset, the most groups in x; then a draw's primitive, an indexed draw's primitive,
                     // index type (0 16-bit, 1 32-bit), index buffer and offset, a dispatch's pipeline,
                     // resource heap, sampler heap, tlab address, tlab bytes, threads x y z, a mesh
                     // dispatch's threads x y z (16 operands in all)
    K_SYNC_DEPTH = 23, // mode (0 u16->d, 1 d->u16, 2 u32->d, 3 d->u32, 4 u8->s, 5 s->u8), src tex, dst tex, w, h
    K_AMBIENT = 24, // pass (0 keep..6 hold), uav tex, srv tex, sky tex, gx, gy, gz, const_ptr, const_len
    K_CLEAR_UAV = 25, // mode (0 buf, 1..9 tex), handle, p2, p3, p4, v0|v1, v2|v3
    K_EXPAND_RECTS_INDIRECT = 26, // slot, src_buf, src_off, stride, max_rects, elems_len, elems...
    K_MARGS = 27,    // a draw merge's arguments for the next indirect mesh draw (VICTORY_MERGE_DRAWS): stage, address,
                     // bytes, resource heap, sampler heap, user-data byte offset, user-data dwords, draw-table byte
                     // offset (~0: none), the merged pipeline
    K_PARGS = 28,    // the next mesh draw is a pulled one (VICTORY_METAL_MESH_PULL; the render pipeline set is its pull
                     // variant's, not a mesh pipeline): the compute form's arguments' address, bytes, resource heap,
                     // sampler heap, the byte offsets of the record's and of the scratch ring's address, the compute
                     // pipeline, the bytes of a vertex in the ring, threads x y z
};

// Hints in a K_BARRIER header (victory-gpu `Stream::BARRIER_*_BIT`, VICTORY_METAL_ENHANCED_BARRIERS; none: the barrier
// it always was): only textures, or only buffers, were written or are read; no barrier in a compute encoder; none
// in a render pass; in a render pass, before the fragment stage alone.
static const u64 K_BARRIER_TEXTURES = 1ull << 33, K_BARRIER_BUFFERS = 1ull << 34, K_BARRIER_NO_COMPUTE = 1ull << 35,
                 K_BARRIER_NO_RENDER = 1ull << 36, K_BARRIER_FRAGMENT = 1ull << 37;

// VICTORY_METAL_MERGE_PASSES=1 (from macbox-gdk c6b97b8, MACBOX_METAL_MERGE_PASSES there; off unless it is 1 or 2): a
// render pass that continues the one before it in its command buffer stays in that pass's encoder, in place of a
// store, a fence and a load of every target between the two. A pass continues the one before when nothing or only
// barriers lie between them, it has the same targets (textures, levels, slices, size, samples, layers), clears none
// of them and stores what the open one stores (`mp_continues`). The barriers between run in the open pass, as
// barriers recorded inside a pass do. Unlike the other fork's, these are not merged:
// - a pass that needs work of ours before it (indirect draws: their clamps, merged runs and rectangle expansions;
//   pulled mesh draws: their prep and kernels): that work needs a compute encoder, which ends the pass;
// - a pass whose first draw would inherit a viewport or scissor set in the open encoder (a new encoder starts with
//   the whole target; the recording sets both anew in every pass when the title has set any);
// - a pass whose depth view is read-only (K_PASS_DEPTH_READ_ONLY) after one that may write depth: such a pass may
//   sample the depth the pass before wrote, which is in the texture only once that pass's encoder has ended (a
//   memory barrier in a render pass is not one for its targets on Apple GPUs). 2 merges these too, as the other
//   fork does (a measurement: wrong where the pass does sample that depth).
// Counted per 5 s on the VICTORY_METAL_CPU_TIMES line, or on a line of its own without it (`mp_say`).
static const u64 K_PASS_DEPTH_READ_ONLY = 1ull << 16; // in a K_PASS's depth actions (victory-gpu `Stream::pass_reads_depth`)
static _Atomic u64 mp_merged, mp_prep, mp_store, mp_state, mp_depth, mp_said_ns;
static int merge_passes_level(void)
{
    static int level = -1;
    if (level < 0) {
        const char *e = getenv("VICTORY_METAL_MERGE_PASSES");
        level = e && !strcmp(e, "1") ? 1 : e && !strcmp(e, "2") ? 2 : 0;
        if (level)
            fprintf(stderr, "victory_metal: VICTORY_METAL_MERGE_PASSES=%d: a render pass continuing the one before (same targets, no "
                    "clear, only barriers between, no pass prep of ours) stays in its encoder%s\n", level,
                    level == 2 ? "; also one whose depth view turns read-only (a measurement)" : "");
    }
    return level;
}
static int bpx_same_targets(const u64 *o, const u64 *p, int *clear);
// Whether the pass after the K_END_PASS that ends before word `at` continues the open one (`cur`: its K_PASS
// operands; `vp_set`, `sc_set`: whether the open encoder has a viewport, a scissor set).
static int mp_continues(const u64 *w, u64 words, u64 at, const u64 *cur, int vp_set, int sc_set, int level)
{
    while (at < words) {
        const u64 h = w[at], l = (h >> 16) & 0xffff;
        if ((h & 0xffff) != K_BARRIER || !l || at + l > words) break;
        at += l;
    }
    if (at >= words) return 0;
    const u64 len = (w[at] >> 16) & 0xffff;
    if ((w[at] & 0xffff) != K_PASS || len != 53 || at + len > words) return 0;
    const u64 *o = w + at + 1;
    int clear = 0;
    if (!bpx_same_targets(o, cur, &clear) || clear) return 0;
    for (int q = 0; q < 10; q++) {
        const int i = q < 8 ? 5 * q : q == 8 ? 40 : 44;
        if (o[i] && ((o[i + 2] >> 8) & 0xff) % 2 != ((cur[i + 2] >> 8) & 0xff) % 2) { atomic_fetch_add(&mp_store, 1); return 0; }
    }
    if (level < 2 && o[40] && (o[42] & K_PASS_DEPTH_READ_ONLY) && !(cur[42] & K_PASS_DEPTH_READ_ONLY)) {
        atomic_fetch_add(&mp_depth, 1);
        return 0;
    }
    int vp = 0, sc = 0, drawn = 0;
    for (u64 i = at + len; i < words;) {
        const u64 h = w[i], l = (h >> 16) & 0xffff, k = h & 0xffff;
        if (!l || i + l > words || k == K_END_PASS || k == K_PASS) break;
        if (k == K_INDIRECT || k == K_PARGS || k == K_EXPAND_RECTS_INDIRECT) { atomic_fetch_add(&mp_prep, 1); return 0; }
        if (k == K_VIEWPORTS) vp = 1;
        else if (k == K_SCISSORS) sc = 1;
        else if (!drawn && (k == K_DRAW || k == K_DRAW_INDEXED || k == K_DRAW_MESH || k == K_DRAW_GEOMETRY)) {
            drawn = 1;
            if ((vp_set && !vp) || (sc_set && !sc)) { atomic_fetch_add(&mp_state, 1); return 0; }
        }
        i += l;
    }
    return 1;
}
// The counters since the last line, as text (" | " first on the VICTORY_METAL_CPU_TIMES line).
static int mp_text(char *line, size_t size, const char *lead)
{
    return snprintf(line, size, "%spasses merged into the one before %llu (not merged: pass prep of ours %llu, depth turning read-only %llu, "
                    "another store action %llu, a viewport or scissor kept %llu)", lead,
                    atomic_exchange(&mp_merged, 0), atomic_exchange(&mp_prep, 0), atomic_exchange(&mp_depth, 0),
                    atomic_exchange(&mp_store, 0), atomic_exchange(&mp_state, 0));
}
static u64 now_ns(void);
// Every 5 s, from a completed handler, without VICTORY_METAL_CPU_TIMES (with it the counters are on its line).
static void mp_say(void)
{
    static int own = -1;
    if (own < 0) own = merge_passes_level() && !getenv("VICTORY_METAL_CPU_TIMES");
    if (!own) return;
    u64 now = now_ns(), last = atomic_load(&mp_said_ns);
    if (now - last < 5000000000ull || !atomic_compare_exchange_strong(&mp_said_ns, &last, now)) return;
    if (!last) return; // the first window starts here
    char line[320];
    mp_text(line, sizeof line, "");
    fprintf(stderr, "victory_metal: VICTORY_METAL_MERGE_PASSES (5 s): %s\n", line);
}

// Indirect records are clamped on the GPU before they run, as the D3D12
// path clamps them (src/indirect-clamp.hlsl, the same rules): vertex and
// index counts to 2^24, instances to 2^26 vertex instances, groups to
// 65,535 a dimension (x up to `widest`) and 2^20 a dispatch, mesh
// dispatches one-dimensional, and a budget of 2^27 vertex instances or
// threads per command buffer past which records run empty. Records past
// the count run empty too. The clamped records go to the command buffer's
// scratch, 20 bytes each (a budget word first); indirect draws are clamped
// before their render pass, so that nothing comes between its draws.
static const char *CLAMP_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "static uint clamped(device const uint *a, device uint *d, uint kind, uint widest, uint vertices) {\n"
    "    if (kind <= 1 || kind >= 4) {\n"
    "        uint indexed = (kind == 1 || kind == 5) ? 1u : 0u;\n"
    "        uint count = min(a[0], 1u << 24);\n"
    "        uint instances = min(a[1], (1u << 26) / max(count, 1u));\n"
    "        d[0] = count; d[1] = instances; d[2] = a[2]; d[3] = a[3]; d[4] = indexed ? a[4] : 0;\n"
    "        if (kind >= 4) {\n"
    "            uint gx = (count && instances && vertices) ? (count + vertices - 1u) / vertices : 0u;\n"
    "            d[5] = gx; d[6] = gx ? instances : 0u; d[7] = gx ? 1u : 0u;\n"
    "        }\n"
    "        return count * instances;\n"
    "    }\n"
    "    uint3 g = uint3(a[0], a[1], a[2]);\n"
    "    if (kind == 2) {\n"
    "        g = uint3(g.x <= widest ? g.x : 65535u, min(g.y, 65535u), min(g.z, 65535u));\n"
    "        if ((g.y != 0 && g.x > (1u << 20) / g.y) || (g.z != 0 && g.x * g.y > (1u << 20) / g.z)) g = uint3(0);\n"
    "    } else {\n"
    "        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));\n"
    "    }\n"
    "    d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = 0; d[4] = 0;\n"
    "    return g.x * g.y * g.z * (kind == 2 ? 64u : 128u);\n"
    "}\n"
    "struct ClampJob {\n"
    "    ulong in_gpu;\n"
    "    ulong count_gpu;\n"
    "    uint out_off, kind, stride, records, counted, widest, vertices, _pad;\n"
    "};\n"
    "kernel void clamp_batch(device const ClampJob *jobs [[buffer(0)]], device atomic_uint *budget [[buffer(1)]],\n"
    "                        device uchar *dest_base [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint lane [[thread_index_in_threadgroup]]) {\n"
    "    ClampJob r = jobs[tg];\n"
    "    device const uchar *args = (device const uchar *)r.in_gpu;\n"
    "    device const uint *count = (device const uint *)r.count_gpu;\n"
    "    device uint *dest = (device uint *)(dest_base + r.out_off);\n"
    "    threadgroup uint costs[64];\n"
    "    uint walked = r.counted ? min(r.records, count[0]) : r.records;\n"
    "    uint words = r.kind >= 4 ? 8u : 5u;\n"
    "    for (uint tile = 0; tile < (r.records + 63) / 64; tile++) {\n"
    "        uint record = tile * 64 + lane;\n"
    "        device uint *d = dest + record * words;\n"
    "        uint cost = 0;\n"
    "        if (record < walked) cost = clamped((device const uint *)(args + record * r.stride), d, r.kind, r.widest, r.vertices);\n"
    "        else if (record < r.records) {\n"
    "            for (uint j = 0; j < words; j++) d[j] = 0;\n"
    "        }\n"
    "        costs[lane] = cost;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lane == 0 && tile * 64 < walked) {\n"
    "            uint used = atomic_load_explicit(budget, memory_order_relaxed);\n"
    "            uint left = (1u << 27) - min(used, 1u << 27);\n"
    "            uint spent = 0;\n"
    "            for (uint i = 0; i < 64; i++) {\n"
    "                if (costs[i] > left) { costs[i] = 0xffffffffu; left = 0; } else { left -= costs[i]; spent += costs[i]; }\n"
    "            }\n"
    "            if (spent) atomic_fetch_add_explicit(budget, spent, memory_order_relaxed);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (costs[lane] == 0xffffffffu) {\n"
    "            d[0] = 0;\n"
    "            if (r.kind >= 4) { d[5] = 0; d[6] = 0; d[7] = 0; }\n"
    "        }\n"
    "    }\n"
    "}\n";

// Compute kernels that sync a depth/stencil texture with its compute-writable twin
// (matching crates/victory-gpu/src/twin.rs, including the 16-bit 0x37800080 scale).
// Apple Silicon forbids compute `access::write` on depth/stencil pixel formats, so
// twin -> depth/stencil copies go through a scratch buffer + MTLBlitCommandEncoder
// (with `u16_to_f32_buf` converting R16_UINT -> float32 for upgraded D16 -> Depth32Float).
static const char *SYNC_DEPTH_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void u16_to_f32_buf(texture2d<uint, access::read> s [[texture(0)]], device float *d [[buffer(0)]], constant uint &stride [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < s.get_width() && p.y < s.get_height()) d[p.y * stride + p.x] = float(s.read(p).x) * as_type<float>(0x37800080u);\n"
    "}\n"
    "kernel void depth_to_u16(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(uint(saturate(s.read(p).x) * 65535.0f + 0.5f), 0, 0, 0), p);\n"
    "}\n"
    "kernel void depth_to_u32(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(as_type<uint>(s.read(p).x), 0, 0, 0), p);\n"
    "}\n"
    "kernel void u8_copy(texture2d<uint, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(s.read(p).x, 0, 0, 0), p);\n"
    "}\n";

static id<MTLComputePipelineState> sync_depth_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[4];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:SYNC_DEPTH_SOURCE] options:nil error:&e];
        static NSString *names[4] = {@"u16_to_f32_buf", @"depth_to_u16", @"depth_to_u32", @"u8_copy"};
        for (int i = 0; i < 4; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "victory_metal: sync_depth[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 4 ? made[mode] : nil;
}

static id<MTLBuffer> sync_depth_scratch_buf(u64 bytes)
{
    static id<MTLBuffer> buf;
    static u64 cap;
    if (bytes <= cap && buf) return buf;
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (1ull << 20)) want = 1ull << 20;
    id<MTLBuffer> next = [device newBufferWithLength:want options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!next) return nil;
    buf = next;
    cap = want;
    return buf;
}

static id<MTLBuffer> rect_expand_scratch_buf(u64 bytes)
{
    static id<MTLBuffer> buf;
    static u64 cap;
    if (bytes <= cap && buf) return buf;
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (1ull << 20)) want = 1ull << 20;
    id<MTLBuffer> next = [device newBufferWithLength:want options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!next) return nil;
    buf = next;
    cap = want;
    return buf;
}

// Compute kernels for ClearUnorderedAccessViewUint / Float (buffers & 2D/2DArray/3D textures).
static const char *CLEAR_UAV_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct ClearUavArgs { uint4 v; uint x0; uint y0; uint w; uint h; uint slices; uint channels; };\n"
    "kernel void clear_buf_u32(device uint *dst [[buffer(0)]], constant ClearUavArgs &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.w) { uint ch = max(a.channels, 1u); dst[id] = a.v[id % ch]; }\n"
    "}\n"
    "kernel void clear_tex2d_f(texture2d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_u(texture2d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_i(texture2d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2da_f(texture2d_array<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_u(texture2d_array<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_i(texture2d_array<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex3d_f(texture3d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, p.z));\n"
    "}\n"
    "kernel void clear_tex3d_u(texture3d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint3(a.x0 + p.x, a.y0 + p.y, p.z));\n"
    "}\n"
    "kernel void clear_tex3d_i(texture3d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, p.z));\n"
    "}\n"
    "kernel void scale_tex3d_f(texture3d<float, access::read_write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) { uint3 c = uint3(a.x0 + p.x, a.y0 + p.y, p.z); d.write(d.read(c) * as_type<float>(a.v.x), c); }\n"
    "}\n";

struct clear_uav_args { uint32_t v[4]; uint32_t x0, y0, w, h, slices, channels; };

static id<MTLComputePipelineState> clear_uav_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[11];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLEAR_UAV_SOURCE] options:nil error:&e];
        static NSString *names[11] = {
            @"clear_buf_u32",
            @"clear_tex2d_f", @"clear_tex2d_u", @"clear_tex2d_i",
            @"clear_tex2da_f", @"clear_tex2da_u", @"clear_tex2da_i",
            @"clear_tex3d_f", @"clear_tex3d_u", @"clear_tex3d_i",
            @"scale_tex3d_f"
        };
        for (int i = 0; i < 11; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "victory_metal: clear_uav[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 11 ? made[mode] : nil;
}

// Compute kernels for GPU-side indirect RECTANGLE_LIST vertex expansion (3 corners -> 6 triangle vertices).
static const char *EXPAND_RECTS_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct RectExpandParams {\n"
    "    uint stride; uint max_rects; uint elems_len; uint indexed; uint src_verts;\n"
    "    uint elem_off[16]; uint elem_kind[16]; uint elem_n[16];\n"
    "};\n"
    "struct RectRewriteParams { uint max_rects; uint is_indexed; };\n"
    "static inline uint elem_bytes(uint k) { return k == 0 ? 4u : ((k == 1 || k == 2 || k == 4) ? 2u : 1u); }\n"
    "static inline float read_comp(const device uchar *p, uint k) {\n"
    "    if (k == 0) { uint u = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24); return as_type<float>(u); }\n"
    "    if (k == 1) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(as_type<half>(u)); }\n"
    "    if (k == 2) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(u) / 65535.0f; }\n"
    "    if (k == 3) { return float(p[0]) / 255.0f; }\n"
    "    if (k == 4) { short s = as_type<short>(ushort(uint(p[0]) | (uint(p[1]) << 8))); return max(float(s) / 32767.0f, -1.0f); }\n"
    "    char s = as_type<char>(p[0]); return max(float(s) / 127.0f, -1.0f);\n"
    "}\n"
    "static inline void write_comp(device uchar *p, uint k, float v) {\n"
    "    if (k == 0) { uint u = as_type<uint>(v); p[0]=u&255; p[1]=(u>>8)&255; p[2]=(u>>16)&255; p[3]=(u>>24)&255; }\n"
    "    else if (k == 1) { ushort u = as_type<ushort>(half(v)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 2) { ushort u = ushort(rint(clamp(v, 0.0f, 1.0f) * 65535.0f)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 3) { p[0] = uchar(rint(clamp(v, 0.0f, 1.0f) * 255.0f)); }\n"
    "    else if (k == 4) { ushort u = as_type<ushort>(short(rint(clamp(v, -1.0f, 1.0f) * 32767.0f))); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else { p[0] = as_type<uchar>(char(rint(clamp(v, -1.0f, 1.0f) * 127.0f))); }\n"
    "}\n"
    "static inline uint fetch_index(const device uchar *ib, uint idx, uint indexed, int base_v, uint max_v) {\n"
    "    uint raw = (indexed == 2u)\n"
    "        ? (uint(ib[idx*4u]) | (uint(ib[idx*4u+1u]) << 8) | (uint(ib[idx*4u+2u]) << 16) | (uint(ib[idx*4u+3u]) << 24))\n"
    "        : (uint(ib[idx*2u]) | (uint(ib[idx*2u+1u]) << 8));\n"
    "    int v = int(raw) + base_v;\n"
    "    return uint(clamp(v, 0, max(int(max_v) - 1, 0)));\n"
    "}\n"
    "kernel void expand_rects_indirect(\n"
    "    const device uint *args [[buffer(0)]],\n"
    "    const device uchar *src [[buffer(1)]],\n"
    "    device uchar *dst [[buffer(2)]],\n"
    "    constant RectExpandParams &p [[buffer(3)]],\n"
    "    const device uchar *ib [[buffer(4)]],\n"
    "    uint rid [[thread_position_in_grid]]\n"
    ") {\n"
    "    uint rects = min(args[0] / 3u, p.max_rects);\n"
    "    if (rid >= rects || p.stride == 0 || p.src_verts == 0) return;\n"
    "    uint start_i = args[2];\n"
    "    uint v0, v1, v2;\n"
    "    if (p.indexed == 0u) {\n"
    "        uint last = p.src_verts - 1u;\n"
    "        v0 = min(start_i + rid * 3u, last);\n"
    "        v1 = min(v0 + 1u, last);\n"
    "        v2 = min(v0 + 2u, last);\n"
    "    } else {\n"
    "        int bv = as_type<int>(args[3]);\n"
    "        v0 = fetch_index(ib, start_i + rid * 3u, p.indexed, bv, p.src_verts);\n"
    "        v1 = fetch_index(ib, start_i + rid * 3u + 1u, p.indexed, bv, p.src_verts);\n"
    "        v2 = fetch_index(ib, start_i + rid * 3u + 2u, p.indexed, bv, p.src_verts);\n"
    "    }\n"
    "    uint s0 = v0 * p.stride;\n"
    "    uint s1 = v1 * p.stride;\n"
    "    uint s2 = v2 * p.stride;\n"
    "    uint right = 1u;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        if (k <= 1u && n >= 2u && off + 2u * eb <= p.stride) {\n"
    "            float2 q0 = float2(read_comp(src + s0 + off, k), read_comp(src + s0 + off + eb, k));\n"
    "            float2 q1 = float2(read_comp(src + s1 + off, k), read_comp(src + s1 + off + eb, k));\n"
    "            float2 q2 = float2(read_comp(src + s2 + off, k), read_comp(src + s2 + off + eb, k));\n"
    "            float d0 = abs(dot(q1 - q0, q2 - q0));\n"
    "            float d1 = abs(dot(q0 - q1, q2 - q1));\n"
    "            float d2 = abs(dot(q0 - q2, q1 - q2));\n"
    "            right = (d0 <= d1 && d0 <= d2) ? 0u : ((d1 <= d2) ? 1u : 2u);\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    uint a = (right + 2u) % 3u, b = (right + 1u) % 3u;\n"
    "    uint sv[3] = { s0, s1, s2 };\n"
    "    uint map[6] = { 0u, 1u, 2u, a, b, a };\n"
    "    uint db = rid * 6u * p.stride;\n"
    "    for (uint slot = 0; slot < 6u; slot++) {\n"
    "        uint sp = sv[map[slot]], dp = db + slot * p.stride;\n"
    "        for (uint i = 0; i < p.stride; i++) dst[dp + i] = src[sp + i];\n"
    "    }\n"
    "    uint d5 = db + 5u * p.stride;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        uint inside = (off < p.stride) ? ((p.stride - off) / eb) : 0u;\n"
    "        uint cnt = min(n, inside);\n"
    "        for (uint c = 0; c < cnt; c++) {\n"
    "            uint co = off + c * eb;\n"
    "            float va = read_comp(src + sv[a] + co, k);\n"
    "            float vb = read_comp(src + sv[b] + co, k);\n"
    "            float vr = read_comp(src + sv[right] + co, k);\n"
    "            write_comp(dst + d5 + co, k, va + vb - vr);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void rewrite_rect_indirect(device uint *args [[buffer(0)]], constant RectRewriteParams &rw [[buffer(1)]]) {\n"
    "    uint rects = min(args[0] / 3u, rw.max_rects);\n"
    "    args[0] = rects * 6u;\n"
    "    args[2] = 0u;\n"
    "    if (rw.is_indexed != 0u) args[3] = args[4];\n"
    "}\n";

struct rect_expand_params {
    uint32_t stride, max_rects, elems_len, indexed, src_verts;
    uint32_t elem_off[16], elem_kind[16], elem_n[16];
};
struct rect_rewrite_params { uint32_t max_rects, is_indexed; };

static id<MTLComputePipelineState> expand_rects_pipeline(int rewrite)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:EXPAND_RECTS_SOURCE] options:nil error:&e];
        static NSString *names[2] = {@"expand_rects_indirect", @"rewrite_rect_indirect"};
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "victory_metal: expand_rects[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return made[rewrite ? 1 : 0];
}

// Compute kernels for VICTORY_AMBIENT=estimate (exact MSL mirror of ambient_estimate_set.rs::SOURCE).
static const char *AMBIENT_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "constant uint CX = 64u, CY = 36u, CELLS = 2304u, PX = 160u, PY = 90u, FLOOR_AT = 2u * 2304u + 1u;\n"
    "struct AmbientSet {\n"
    "    float level; float strength; float radius; float near_z;\n"
    "    float tan_y; float follow; float most; uint width;\n"
    "    uint height; uint flat; float air; uint slices;\n"
    "    float jump; float fresh; float dt; float held;\n"
    "    float mean_part; float turn; float least_part; float most_part;\n"
    "    float sky_gain; float sky_least; float sky_power; float floor_r;\n"
    "    float floor_g; float floor_b; uint sky_width; uint sky_height;\n"
    "    float reflect_least;\n"
    "};\n"
    "static inline float luma(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }\n"
    "static inline float3 seen(texture2d<float, access::read> depth, int2 p, float2 size, float near_z, float tan_y) {\n"
    "    int2 c = clamp(p, int2(0, 0), int2(size) - 1);\n"
    "    float d = depth.read(uint2(c)).x;\n"
    "    float z = min(near_z / max(d, 1e-7f), 1000.0f);\n"
    "    float2 ndc = (float2(p) + 0.5f) / size * 2.0f - 1.0f;\n"
    "    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);\n"
    "}\n"
    "static inline float3 unpack9995(uint v) {\n"
    "    return float3(v & 511u, (v >> 9u) & 511u, (v >> 18u) & 511u) * exp2(float(v >> 27u) - 24.0f);\n"
    "}\n"
    "static inline uint pack9995(float3 c) {\n"
    "    c = clamp(c, 0.0f, 65408.0f);\n"
    "    float top = max(c.x, max(c.y, c.z));\n"
    "    int e = clamp(int(floor(log2(max(top, 1e-9f)))) + 16, 0, 31);\n"
    "    float scale = exp2(float(24 - e));\n"
    "    if (top * scale >= 511.5f) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }\n"
    "    uint3 m = min(uint3(c * scale + 0.5f), uint3(511u));\n"
    "    return m.x | (m.y << 9u) | (m.z << 18u) | (uint(e) << 27u);\n"
    "}\n"
    "kernel void ambient_keep(device float4 *cells [[buffer(0)]], constant AmbientSet &s [[buffer(2)]],\n"
    "                         texture2d<float, access::read> radiance [[texture(1)]], uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= CX || at.y >= CY) return;\n"
    "    float3 sum = float3(0.0f);\n"
    "    for (uint y = 0; y < 5; y++)\n"
    "        for (uint x = 0; x < 5; x++) {\n"
    "            uint2 p = uint2((float2(at) + (float2(x, y) + 0.5f) / 5.0f) * float2(s.width, s.height) / float2(CX, CY));\n"
    "            p = min(p, uint2(s.width - 1, s.height - 1));\n"
    "            float3 c = radiance.read(p).xyz;\n"
    "            bool sane = c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f && c.x < 65100.0f && c.y < 65100.0f && c.z < 65100.0f;\n"
    "            if (!sane) c = float3(0.0f);\n"
    "            sum += c / max(1.0f, luma(c) / 20.0f);\n"
    "        }\n"
    "    cells[at.y * CX + at.x] = float4(sum / 25.0f, 1.0f);\n"
    "}\n"
    "kernel void ambient_mean(device float4 *cells [[buffer(0)]], constant AmbientSet &s [[buffer(2)]],\n"
    "                         texture2d<float, access::read> sky [[texture(2)]]) {\n"
    "    float3 sum = float3(0.0f);\n"
    "    for (uint i = 0; i < CELLS; i++) sum += cells[i].xyz;\n"
    "    float4 was = cells[CELLS];\n"
    "    float3 mean = sum / float(CELLS);\n"
    "    float a = max(luma(mean), 1e-5f), b = max(luma(was.xyz), 1e-5f);\n"
    "    bool jumped = s.jump > 0.0f && max(a / b, b / a) > s.jump;\n"
    "    float age = 0.001f;\n"
    "    if (was.w > 0.0f && !jumped) { age = was.w + s.dt; mean = mix(was.xyz, mean, s.follow); }\n"
    "    cells[CELLS] = float4(mean, age);\n"
    "    float3 least_light = float3(s.floor_r, s.floor_g, s.floor_b);\n"
    "    if (s.sky_gain > 0.0f && s.sky_width > 0 && s.sky_height > 0) {\n"
    "        float3 all = float3(0.0f);\n"
    "        const uint N = 8u;\n"
    "        for (uint y = 0; y < N; y++)\n"
    "            for (uint x = 0; x < N; x++) {\n"
    "                uint2 sp = uint2((x * 2u + 1u) * s.sky_width / (N * 2u), (y * 2u + 1u) * s.sky_height / (N * 2u));\n"
    "                all += clamp(sky.read(sp).xyz, 0.0f, 8.0f);\n"
    "            }\n"
    "        float3 dome = all / float(N * N);\n"
    "        float m = luma(dome);\n"
    "        const float3 NIGHT = float3(0.6f, 0.75f, 1.0f);\n"
    "        float3 hue = mix(NIGHT, mix(float3(1.0f), dome / max(m, 1e-6f), 0.5f), saturate(m / 0.05f));\n"
    "        least_light = hue * (s.sky_gain * pow(max(m, 0.0f), s.sky_power) + s.sky_least);\n"
    "    }\n"
    "    cells[FLOOR_AT] = float4(least_light, 1.0f);\n"
    "}\n"
    "kernel void ambient_place(device float4 *cells [[buffer(0)]], constant AmbientSet &s [[buffer(2)]],\n"
    "                          texture2d<float, access::read> depth [[texture(1)]], uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= CX || at.y >= CY) return;\n"
    "    float2 size = float2(s.width, s.height);\n"
    "    float3 p = seen(depth, int2((float2(at) + 0.5f) * size / float2(CX, CY)), size, s.near_z, s.tan_y);\n"
    "    cells[CELLS + 1u + at.y * CX + at.x] = float4(p, p.z * p.z);\n"
    "}\n"
    "kernel void ambient_gather(device const float4 *cells [[buffer(0)]], device float4 *points [[buffer(1)]],\n"
    "                           constant AmbientSet &s [[buffer(2)]], texture2d<float, access::read> depth [[texture(1)]],\n"
    "                           uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= PX || at.y >= PY) return;\n"
    "    float2 size = float2(s.width, s.height);\n"
    "    float3 p = seen(depth, int2((float2(at) + 0.5f) * size / float2(PX, PY)), size, s.near_z, s.tan_y);\n"
    "    float r2 = 0.25f + 0.0025f * p.z * p.z;\n"
    "    float whole = 0.0f;\n"
    "    float3 toward = float3(0.0f), light = float3(0.0f), red = float3(0.0f), green = float3(0.0f), blue = float3(0.0f);\n"
    "    for (uint i = 0; i < CELLS; i++) {\n"
    "        float4 c = cells[CELLS + 1u + i];\n"
    "        float3 L = cells[i].xyz;\n"
    "        float3 d = c.xyz - p;\n"
    "        float dd = dot(d, d);\n"
    "        float w = c.w / (dd + r2);\n"
    "        float3 dir = d / sqrt(dd + 0.25f * r2);\n"
    "        whole += w; toward += w * dir; light += w * L;\n"
    "        red += w * L.x * dir; green += w * L.y * dir; blue += w * L.z * dir;\n"
    "    }\n"
    "    whole = max(whole, 1e-6f); light /= whole; toward /= whole;\n"
    "    uint at0 = (at.y * PX + at.x) * 3u;\n"
    "    points[at0]      = float4(red / whole - light.x * toward, light.x);\n"
    "    points[at0 + 1u] = float4(green / whole - light.y * toward, light.y);\n"
    "    points[at0 + 2u] = float4(blue / whole - light.z * toward, light.z);\n"
    "}\n"
    "kernel void ambient_raise(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                          constant AmbientSet &s [[buffer(2)]], texture2d<uint, access::read_write> light [[texture(0)]],\n"
    "                          texture2d<float, access::read> depth [[texture(1)]], uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height) return;\n"
    "    float2 size = float2(s.width, s.height);\n"
    "    int2 p = int2(at);\n"
    "    float4 around = cells[CELLS];\n"
    "    float3 found = around.xyz * s.level;\n"
    "    float open = 1.0f;\n"
    "    if (s.flat == 0u) {\n"
    "        float3 c = seen(depth, p, size, s.near_z, s.tan_y);\n"
    "        float3 l = seen(depth, p + int2(-1, 0), size, s.near_z, s.tan_y);\n"
    "        float3 r = seen(depth, p + int2(1, 0), size, s.near_z, s.tan_y);\n"
    "        float3 u = seen(depth, p + int2(0, -1), size, s.near_z, s.tan_y);\n"
    "        float3 d = seen(depth, p + int2(0, 1), size, s.near_z, s.tan_y);\n"
    "        float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;\n"
    "        float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;\n"
    "        float3 n = normalize(cross(dy, dx) + float3(0.0f, 0.0f, -1e-9f));\n"
    "        if (dot(n, c) > 0.0f) n = -n;\n"
    "        float px = min(s.radius * size.y / (2.0f * s.tan_y * c.z), 128.0f);\n"
    "        float noise = fract(52.9829189f * fract(dot(float2(p), float2(0.06711056f, 0.00583715f))));\n"
    "        if (s.strength > 0.0f && px >= 1.5f && c.z < 400.0f) {\n"
    "            float shut = 0.0f;\n"
    "            const int N = 12;\n"
    "            for (int i = 0; i < N; i++) {\n"
    "                float a = float(i) * 2.399963f + noise * 6.2831853f;\n"
    "                float2 o = float2(cos(a), sin(a)) * (sqrt((float(i) + 0.5f) / float(N)) * px);\n"
    "                float3 v = seen(depth, p + int2(round(o)), size, s.near_z, s.tan_y) - c;\n"
    "                float vv = dot(v, v);\n"
    "                float over = dot(v, n) - 0.004f * c.z - 0.005f;\n"
    "                shut += max(over, 0.0f) / sqrt(vv + 1e-6f) * saturate(1.0f - vv / (s.radius * s.radius));\n"
    "            }\n"
    "            open = saturate(1.0f - s.strength * 2.0f * shut / float(N));\n"
    "        }\n"
    "        float2 g = (float2(p) + 0.5f) / size * float2(PX, PY) - 0.5f + (noise - 0.5f) * 0.5f;\n"
    "        int2 g0 = int2(floor(g));\n"
    "        float2 f = g - float2(g0);\n"
    "        float4 sr = float4(0.0f), sg = float4(0.0f), sb = float4(0.0f);\n"
    "        float sum = 0.0f;\n"
    "        for (int k = 0; k < 4; k++) {\n"
    "            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX - 1, PY - 1));\n"
    "            float z = seen(depth, int2((float2(q) + 0.5f) * size / float2(PX, PY)), size, s.near_z, s.tan_y).z;\n"
    "            float bx = (k & 1) != 0 ? f.x : 1.0f - f.x;\n"
    "            float by = (k >> 1) != 0 ? f.y : 1.0f - f.y;\n"
    "            float w = (bx * by + 1e-3f) / (0.02f + abs(z - c.z) / c.z);\n"
    "            uint at0 = uint(q.y * int(PX) + q.x) * 3u;\n"
    "            sr += w * points[at0]; sg += w * points[at0 + 1u]; sb += w * points[at0 + 2u]; sum += w;\n"
    "        }\n"
    "        float3 all = float3(sr.w, sg.w, sb.w) / sum;\n"
    "        float3 lit = all + s.turn * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;\n"
    "        lit = clamp(lit, s.least_part * all, s.most_part * all);\n"
    "        found = mix(lit, around.xyz, s.mean_part) * s.level * open;\n"
    "    }\n"
    "    found = max(found, cells[FLOOR_AT].xyz * open);\n"
    "    float3 written = found;\n"
    "    if (s.most > 0.0f) {\n"
    "        float3 was = unpack9995(light.read(at).x);\n"
    "        float bound = s.most;\n"
    "        if (s.fresh > 0.0f) bound = mix(1.0f, s.most, saturate(around.w / s.fresh));\n"
    "        float top = max(luma(found) * bound, 1e-6f);\n"
    "        was *= min(1.0f, top / max(luma(was), 1e-6f));\n"
    "        written = max(was, found);\n"
    "    }\n"
    "    light.write(uint4(pack9995(written), 0u, 0u, 0u), at);\n"
    "}\n"
    "kernel void ambient_air(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                        constant AmbientSet &s [[buffer(2)]], texture3d<float, access::read_write> scattered [[texture(0)]],\n"
    "                        uint3 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height || at.z >= s.slices) return;\n"
    "    uint2 q = min(uint2((float2(at.xy) + 0.5f) / float2(s.width, s.height) * float2(PX, PY)), uint2(PX - 1u, PY - 1u));\n"
    "    uint at0 = (q.y * PX + q.x) * 3u;\n"
    "    float3 seen_there = float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);\n"
    "    float away = float(at.z) / float(s.slices);\n"
    "    float cap = s.air * max(mix(luma(cells[CELLS].xyz), luma(seen_there), away), luma(cells[FLOOR_AT].xyz));\n"
    "    float4 c = scattered.read(at);\n"
    "    float has = luma(c.xyz);\n"
    "    if (has > cap) scattered.write(float4(c.xyz * (cap / has), c.w), at);\n"
    "}\n"
    "kernel void ambient_hold(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                         constant AmbientSet &s [[buffer(2)]], texture2d<uint, access::read_write> light [[texture(0)]],\n"
    "                         uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height) return;\n"
    "    uint2 q = min(uint2((float2(at) + 0.5f) / float2(s.width, s.height) * float2(PX, PY)), uint2(PX - 1u, PY - 1u));\n"
    "    uint at0 = (q.y * PX + q.x) * 3u;\n"
    "    float3 seen_there = float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);\n"
    "    float cap = max(luma(mix(seen_there, cells[CELLS].xyz, s.mean_part)) * s.level, luma(cells[FLOOR_AT].xyz)) * s.held;\n"
    "    float3 there = unpack9995(light.read(at).x);\n"
    "    float has = luma(there);\n"
    "    if (has > cap) {\n"
    "        light.write(uint4(pack9995(there * (cap / has)), 0u, 0u, 0u), at);\n"
    "    } else if (s.reflect_least > 0.0f) {\n"
    "        float3 around = mix(seen_there, cells[CELLS].xyz, s.mean_part) * s.level;\n"
    "        if (luma(around) < luma(cells[FLOOR_AT].xyz)) around = cells[FLOOR_AT].xyz;\n"
    "        float3 least = around * s.reflect_least;\n"
    "        if (has < luma(least)) light.write(uint4(pack9995(least), 0u, 0u, 0u), at);\n"
    "    }\n"
    "}\n";

static id<MTLComputePipelineState> ambient_pipeline(u64 pass)
{
    static id<MTLComputePipelineState> made[7];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        ambient_cells = [device newBufferWithLength:(2 * 2304 + 2) * 16 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        ambient_points = [device newBufferWithLength:160 * 90 * 48 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (ambient_cells) memset(ambient_cells.contents, 0, ambient_cells.length);
        if (ambient_points) memset(ambient_points.contents, 0, ambient_points.length);
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:AMBIENT_SOURCE] options:nil error:&e];
        if (!l) fprintf(stderr, "victory_metal: ambient library failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        static NSString *names[7] = {@"ambient_keep", @"ambient_mean", @"ambient_place", @"ambient_gather", @"ambient_raise", @"ambient_air", @"ambient_hold"};
        for (int i = 0; i < 7; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "victory_metal: ambient[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return pass < 7 ? made[pass] : nil;
}

static id<MTLComputePipelineState> clamp_batch_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLAMP_SOURCE] options:nil error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"clamp_batch"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "victory_metal: indirect clamp did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}

struct clamp_job {
    u64 in_gpu;
    u64 count_gpu;
    uint32_t out_off, kind, stride, records, counted, widest, vertices, _pad;
};
_Static_assert(sizeof(struct clamp_job) == 48, "clamp_job must match MSL ClampJob (48 bytes)");

// Dispatches `n_jobs` clamp_job entries written at `scratch + jobs_off`.
static void dispatch_clamp_batch(id<MTLComputeCommandEncoder> compute, id<MTLBuffer> scratch, u64 jobs_off, u64 n_jobs)
{
    id<MTLComputePipelineState> p = clamp_batch_pipeline();
    if (!p || !scratch || !n_jobs) return;
    // VICTORY_METAL_ERROR_DETAIL=1: our clamp reads the title's indirect arguments at their GPU address, with no
    // length: named in a failed buffer's report like the pipelines an encoder sets.
    if (error_detail()) [compute insertDebugSignpost:[NSString stringWithFormat:@"indirect clamp of ours, %llu jobs", (unsigned long long)n_jobs]];
    [compute setComputePipelineState:p];
    [compute setBuffer:scratch offset:jobs_off atIndex:0];
    [compute setBuffer:scratch offset:0 atIndex:1];
    [compute setBuffer:scratch offset:0 atIndex:2];
    [compute dispatchThreadgroups:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// VICTORY_METAL_MESH_PULL (victory-gpu `pipeline::mesh_pull`, victory-shader `Options::mesh_pull`). An M1 or M2 runs a
// mesh program in a hidden compute pass of the driver's before the rasteriser (about 120 us a pass and 4 us a draw,
// tools/macos/mesh-probe.sh). A mesh draw recorded with K_PARGS (direct with groups in x alone, or indirect with one
// record and no count) runs instead as the mesh program's compute form before its pass, which writes each thread's
// vertex (its output elements, `stride` bytes) and its primitive's three indices to the scratch ring, and as an
// indexed indirect draw in the pass of the pull variant's render pipeline, whose vertex program (converted like any
// other; its one root argument is the ring's address) reads the vertex at SV_VertexID. The indices count vertices from
// the ring's start and the base vertex is 0: the converter's SV_VertexID leaves a base vertex out.
// Before the pass: `pull_prep` (one thread a draw, in the pass's prep encoder) reads the draw's groups, takes its
// place in the ring and writes, into 64 bytes of the command buffer's scratch, the record the compute form reads
// (the byte of its first vertex, of its first index, its first vertex's number), its groups (the kernel's indirect
// dispatch, at 16) and its indexed draw's arguments (at 32). Then a concurrent compute encoder runs the kernels, a
// dispatch a draw (an encoder of its own: an indirect dispatch's groups are fetched in fence order, not barrier
// order, as for the clamp).
// The ring is 512 MiB of private memory, taken round and round. A pass's draws take one contiguous place together
// (`pull_prep` sums them: one thread group, a prefix sum a tile of 64 draws, no atomics to wait on), which starts
// again at 0 where it would run past the end. What a pass's kernels wrote is read by that pass's vertex stage alone,
// and the next kernels wait for that stage's end (`pfence`), so the ring must hold one pass. Draws past the ring's
// size in their pass draw nothing and are counted (overflows); `pull_say` gives the most a pass took.
//
// VICTORY_METAL_MESH_PULL_AHEAD=1 (off until measured): the ring is 1 GiB, and a pass's kernels wait for the vertex
// stage of the pulled pass before the last one (`pfence`), not of the last, so they run beside that one. `pull_prep`
// then keeps the place of the pass before (the header's `prev_start`, `prev_end`; with the switch every prep writes them, an empty
// place for a pass of empty draws) out of the new one: at the cursor if the pass fits there, else after the place
// before, else at the ring's start, else in the larger of the two free parts with the draws past its end left out
// (overflows), so what that pass's vertex stage may still read is never written. The prep itself reads and writes
// only the header and the command buffer's scratch, never the ring, and waits for no `pfence`.
// VICTORY_METAL_MESH_PULL_SORT=1 (off until measured): a pass's kernels run by compute pipeline, in the order the
// pipelines first come: each dispatch reads its own record and arguments by address and writes its own place, which
// the prep gave by the draw's place among the jobs, not by the order of the dispatches.
static int pull_ahead(void)
{
    static int on = -1;
    if (on < 0) { const char *v = getenv("VICTORY_METAL_MESH_PULL_AHEAD"); on = v && strcmp(v, "1") == 0; }
    return on;
}
static int pull_sort(void)
{
    static int on = -1;
    if (on < 0) { const char *v = getenv("VICTORY_METAL_MESH_PULL_SORT"); on = v && strcmp(v, "1") == 0; }
    return on;
}
static u64 pull_ring_bytes(void) { return pull_ahead() ? 1024ull << 20 : 512ull << 20; }
#define PULL_RING_BYTES pull_ring_bytes()
enum { PH_CURSOR, PH_UNITS, PH_WRAPS, PH_OVERFLOWS, PH_DRAWS, PH_GROUPS, PH_EMPTY, PH_PASS_MOST, PH_PREV_START, PH_PREV_END, PH_WORDS = 16 };
static id<MTLBuffer> pull_ring_buf, pull_head_buf;
static _Atomic u64 pull_passes, pull_cmds, pull_encs, pull_unplaced, pull_said_ns, pull_none, pull_waits, pull_psets;
// Log only: runs of pulled passes one after another in a command buffer with no compute encoder of the title's
// (dispatches, depth syncs, clears) and no blit encoder opened between two of them: what one prep and one kernels'
// encoder could serve. By length (1, 2, 3, 4-7, 8-15, 16 or more): the runs and their passes. A run is counted when
// it ends (`pull_run_len`, `pull_run_broken` under the submit lock).
#define PR_BUCKETS 6
static const char *const pr_name[PR_BUCKETS] = {"1", "2", "3", "4-7", "8-15", "16+"};
static _Atomic u64 pull_run_hist[PR_BUCKETS], pull_run_passes[PR_BUCKETS];
static u64 pull_run_len;
static int pull_run_broken;
static void pull_run_close(void)
{
    if (!pull_run_len) return;
    const int b = pull_run_len == 1 ? 0 : pull_run_len == 2 ? 1 : pull_run_len == 3 ? 2 : pull_run_len < 8 ? 3 : pull_run_len < 16 ? 4 : 5;
    atomic_fetch_add(&pull_run_hist[b], 1);
    atomic_fetch_add(&pull_run_passes[b], pull_run_len);
    pull_run_len = 0;
}
static os_unfair_lock pull_lock = OS_UNFAIR_LOCK_INIT;
static uint32_t pull_seen[PH_WORDS];
// With VICTORY_METAL_GPU_TIMES: the kernels' encoders, and the render passes with pull draws (whole, and their
// vertex and fragment stages), under `pull_lock`.
static double pull_kernel_ms, pull_pass_ms, pull_pass_vms, pull_pass_fms;
static u64 pull_kernel_n, pull_pass_n;
struct pull_job { u64 args_gpu; uint32_t groups, threads, vertex_bytes, out_off; };
_Static_assert(sizeof(struct pull_job) == 24, "pull_job must match MSL PullJob (24 bytes)");
struct pull_params { uint32_t jobs, ring_bytes, ahead, _pad; };
_Static_assert(sizeof(struct pull_params) == 16, "pull_params must match MSL PullParams (16 bytes)");
// A pulled draw of the command buffer: its K_PARGS operands, its 64 bytes in the scratch, its arguments in the
// argument ring, and its groups (an indirect draw's at `args_gpu`).
struct pull_draw { const u64 *pa; u64 out_off, toff, args_gpu, groups; };
static const char *PULL_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct PullJob { ulong args_gpu; uint groups, threads, vertex_bytes, out_off; };\n"
    "struct PullParams { uint jobs, ring_bytes, ahead, pad; };\n"
    // The place to take next (bytes) and counters: 64-byte units taken, wraps, overflows, draws, groups, empty draws,
    // the most bytes a pass took. One prep runs at a time (encoders are in fence order): the first four and the last
    // are its first thread's alone, and so are the last two: the place of the pass before
    // (VICTORY_METAL_MESH_PULL_AHEAD).
    "struct PullHead { atomic_uint cursor, units, wraps, overflows, draws, groups, empty, pass_most, prev_start, prev_end; };\n"
    "static uint groups_of(PullJob j) {\n"
    "    if (j.args_gpu == 0ul) return j.groups;\n"
    "    device const uint *a = (device const uint *)j.args_gpu;\n"
    "    return min(a[0], 65535u) * min(a[1], 1u) * min(a[2], 1u);\n"
    "}\n"
    // The vertices, the indices, and a vertex of slack: the first vertex is a whole number of vertices from the ring's start.
    "static ulong need_of(PullJob j, uint groups) {\n"
    "    uint stride = max(j.vertex_bytes & ~3u, 4u);\n"
    "    return groups == 0u ? 0ul : ulong(groups) * ulong(j.threads) * ulong(stride + 12u) + ulong(stride);\n"
    "}\n"
    "kernel void pull_prep(device const PullJob *jobs [[buffer(0)]], device uchar *base [[buffer(1)]],\n"
    "                      device PullHead &head [[buffer(2)]], constant PullParams &p [[buffer(3)]],\n"
    "                      uint lane [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup ulong sums[64];\n"
    "    threadgroup ulong run[3];\n"
    "    const uint tiles = (p.jobs + 63u) / 64u;\n"
    "    const ulong limit = ulong(p.ring_bytes);\n"
    // 1: the pass's bytes, and its place.
    "    ulong mine = 0ul;\n"
    "    for (uint t = 0u; t < tiles; t++) {\n"
    "        uint i = t * 64u + lane;\n"
    "        if (i < p.jobs) { PullJob j = jobs[i]; mine += need_of(j, groups_of(j)); }\n"
    "    }\n"
    "    sums[lane] = mine;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lane == 0u) {\n"
    "        ulong total = 0ul;\n"
    "        for (uint k = 0u; k < 64u; k++) total += sums[k];\n"
    "        uint cur = atomic_load_explicit(&head.cursor, memory_order_relaxed);\n"
    "        uint take, from, cap;\n"
    "        if (p.ahead == 0u) {\n"
    "            take = uint(min(total, limit));\n"
    "            from = cur > p.ring_bytes - take ? 0u : cur;\n"
    "            cap = p.ring_bytes;\n"
    "            if (from == 0u && cur != 0u && take != 0u) atomic_fetch_add_explicit(&head.wraps, 1u, memory_order_relaxed);\n"
    "        } else {\n"
    // The place of the pass before, [ps, pe), may still be read: the new place is outside it. An empty one (no
    // pass yet, or one of empty draws) leaves the whole ring: ps = pe = 0. The free parts are [pe, ring) and
    // [0, ps); `c` is the cursor, moved past the place before if it lies inside (it is that place's end otherwise),
    // and `room_c` what is free from it on. The first of these that holds the pass takes it: at the cursor, after
    // the place before, at the ring's start; if none does, the larger free part, and `cap` leaves the draws past
    // its end out (overflows): nothing is written outside [from, from + cap).
    "            uint ring = p.ring_bytes;\n"
    "            uint pe = min(atomic_load_explicit(&head.prev_end, memory_order_relaxed), ring);\n"
    "            uint ps = min(atomic_load_explicit(&head.prev_start, memory_order_relaxed), pe);\n"
    "            if (ps >= pe) { ps = 0u; pe = 0u; }\n"
    "            uint want = uint(min(total, limit));\n"
    "            uint c = min(cur, ring);\n"
    "            if (c >= ps && c < pe) c = pe;\n"
    "            uint room_c = c >= pe ? ring - c : ps - c;\n"
    "            uint room_hi = ring - pe;\n"
    "            uint room_lo = ps;\n"
    "            if (want <= room_c) { from = c; cap = room_c; }\n"
    "            else if (want <= room_hi) { from = pe; cap = room_hi; }\n"
    "            else if (want <= room_lo) { from = 0u; cap = room_lo; }\n"
    "            else if (room_hi >= room_lo) { from = pe; cap = room_hi; }\n"
    "            else { from = 0u; cap = room_lo; }\n"
    "            take = min(want, cap);\n"
    "            if (from < cur && take != 0u) atomic_fetch_add_explicit(&head.wraps, 1u, memory_order_relaxed);\n"
    "            atomic_store_explicit(&head.prev_start, from, memory_order_relaxed);\n"
    "            atomic_store_explicit(&head.prev_end, from + take, memory_order_relaxed);\n"
    "        }\n"
    "        atomic_store_explicit(&head.cursor, from + take, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&head.units, (take + 63u) / 64u, memory_order_relaxed);\n"
    "        if (take > atomic_load_explicit(&head.pass_most, memory_order_relaxed)) atomic_store_explicit(&head.pass_most, take, memory_order_relaxed);\n"
    "        run[0] = 0ul;\n"
    "        run[1] = ulong(from);\n"
    "        run[2] = ulong(cap);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    // 2: each draw's place: the pass's, plus the bytes of the draws before it.
    "    for (uint t = 0u; t < tiles; t++) {\n"
    "        uint i = t * 64u + lane;\n"
    "        bool has = i < p.jobs;\n"
    "        PullJob j = jobs[has ? i : 0u];\n"
    "        uint groups = has ? groups_of(j) : 0u;\n"
    "        ulong need = has ? need_of(j, groups) : 0ul;\n"
    "        sums[lane] = need;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint step = 1u; step < 64u; step <<= 1u) {\n"
    "            ulong add = lane >= step ? sums[lane - step] : 0ul;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            sums[lane] += add;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        ulong end = run[0] + sums[lane];\n"
    "        ulong tile_end = run[0] + sums[63];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lane == 0u) run[0] = tile_end;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (!has) continue;\n"
    "        bool placed = groups != 0u && end <= run[2];\n"
    "        if (groups == 0u) atomic_fetch_add_explicit(&head.empty, 1u, memory_order_relaxed);\n"
    "        else if (!placed) {\n"
    "            atomic_fetch_add_explicit(&head.overflows, 1u, memory_order_relaxed);\n"
    "            groups = 0u;\n"
    "        } else {\n"
    "            atomic_fetch_add_explicit(&head.draws, 1u, memory_order_relaxed);\n"
    "            atomic_fetch_add_explicit(&head.groups, groups, memory_order_relaxed);\n"
    "        }\n"
    "        uint slots = groups * j.threads;\n"
    "        uint stride = max(j.vertex_bytes & ~3u, 4u);\n"
    "        uint start = placed ? uint(run[1] + end - need) : 0u;\n"
    "        uint first = (start + stride - 1u) / stride;\n"
    "        uint vertices_at = first * stride;\n"
    "        uint indices_at = vertices_at + slots * stride;\n"
    "        device uint *out = (device uint *)(base + j.out_off);\n"
    "        out[0] = vertices_at; out[1] = indices_at; out[2] = first; out[3] = 0u;\n"
    "        out[4] = groups; out[5] = groups != 0u ? 1u : 0u; out[6] = out[5]; out[7] = 0u;\n"
    "        out[8] = slots * 3u; out[9] = out[5]; out[10] = indices_at / 4u; out[11] = 0u; out[12] = 0u;\n"
    "    }\n"
    "}\n";
static id<MTLComputePipelineState> pull_prep_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:PULL_SOURCE] options:nil error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"pull_prep"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "victory_metal: mesh pull: the prep compute did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}
// The scratch ring and its header (the place to take next and the counters, which the GPU keeps), made at the first
// pulled draw; nil where that fails (pulled draws then draw nothing, and are counted).
static id<MTLBuffer> pull_ring(void)
{
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        if (!pull_prep_pipeline()) return;
        id<MTLBuffer> ring = [device newBufferWithLength:PULL_RING_BYTES options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        id<MTLBuffer> head = [device newBufferWithLength:4 * PH_WORDS options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!ring || !head) {
            fprintf(stderr, "victory_metal: mesh pull: NO %llu MiB SCRATCH RING: pulled draws draw nothing (run without VICTORY_METAL_MESH_PULL)\n", PULL_RING_BYTES >> 20);
            return;
        }
        memset(head.contents, 0, 4 * PH_WORDS);
        ring.label = @"mesh pull scratch ring";
        make_resident_now(ring);
        make_resident_now(head);
        pfence[0] = [device newFence];
        pfence[1] = [device newFence];
        pfence_armed[0] = pfence_armed[1] = 0;
        pull_head_buf = head;
        pull_ring_buf = ring;
        fprintf(stderr, "victory_metal: mesh pull (VICTORY_METAL_MESH_PULL): a %llu MiB scratch ring; kernels %s; their dispatches %s\n",
                PULL_RING_BYTES >> 20,
                pull_ahead() ? "wait for the vertex stage of the pulled pass before the last (VICTORY_METAL_MESH_PULL_AHEAD=1)"
                             : "wait for the vertex stage of the last pulled pass",
                pull_sort() ? "by compute pipeline (VICTORY_METAL_MESH_PULL_SORT=1)" : "in the draws' order");
    });
    return pull_ring_buf;
}
// VICTORY_METAL_GPU_TIMES: an encoder with pulled draws (`gt_rec.pull`): the kernels' compute encoder (kind 0), or a
// render pass (kind 1) with its vertex and fragment stages (`vms` below 0: no stage timestamps).
static void pull_gpu_note(int kind, double ms, double vms, double fms)
{
    os_unfair_lock_lock(&pull_lock);
    if (kind == 0) { pull_kernel_ms += ms; pull_kernel_n++; }
    else if (kind == 1) { pull_pass_ms += ms; pull_pass_n++; if (vms >= 0) { pull_pass_vms += vms; pull_pass_fms += fms; } }
    os_unfair_lock_unlock(&pull_lock);
}

// What the converter's emulated stages read at buffer 5 (object and mesh).
struct __attribute__((packed)) draw_info {
    uint16_t index_type;
    uint8_t topology, threads_per_patch;
    uint16_t primitives_per_mesh_group, object_group_vertices, mesh_group_primitives;
    uint16_t geometry_instances, patches_per_object_group, control_points;
    uint64_t index_buffer;
};
_Static_assert(sizeof(struct draw_info) == 24, "the converter's draw info is 24 bytes");

static float as_float(u64 bits)
{
    uint32_t b = (uint32_t)bits;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

// The stages a fence or barrier waits for or covers in a render pass.
static const MTLRenderStages ALL_RENDER = MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh;

// Report the first few command buffers that caused GPU errors (not the victims
// of an earlier fault, code 1).
// With the submit lock held, before a command buffer is made (every place that makes one): a queue noted as taking
// no more submissions is replaced. `queue`, `fence` and `gfence` are read and written under the submit lock alone
// (each command buffer is made, encoded and committed under it), so they change here with no reader beside; the
// old ones are kept (`dead_queues`): their buffers still in flight come back through them. The fences are new too:
// one updated by an encoder of an ignored buffer is never updated for a waiter on the new queue. The new queue's
// first buffer is ours and only updates both new fences, so no encoder after it waits for a fence nothing has
// updated; its completed handler says whether the new queue runs. At most three times a run, two seconds apart
// (a queue that dies at once again is a fault that repeats, not one to hide).
static NSMutableArray *dead_queues;
static void recover_queue_locked(void)
{
    if (!atomic_load(&queue_dead)) return;
    static int made, gave_up;
    static u64 last_ns;
    if (gave_up) return;
    u64 now = now_ns();
    if (last_ns && now - last_ns < 2000000000ull) return;
    if (made >= 3) {
        gave_up = 1;
        fprintf(stderr, "victory_metal: the command queue takes no submissions again after 3 new queues; left as it is\n");
        return;
    }
    last_ns = now;
    made++;
    @autoreleasepool {
        id<MTLCommandQueue> nq = [device newCommandQueueWithMaxCommandBufferCount:256];
        id<MTLFence> nf = [device newFence], ng = [device newFence];
        if (!nq || !nf || !ng) {
            fprintf(stderr, "victory_metal: the command queue takes no submissions, and no new queue or fence could be made (try %d of 3)\n", made);
            return;
        }
        os_unfair_lock_lock(&residency_lock);
        [nq addResidencySet:residency];
        os_unfair_lock_unlock(&residency_lock);
        if (!dead_queues) dead_queues = [NSMutableArray new];
        [dead_queues addObject:queue];
        [dead_queues addObject:fence];
        if (gfence) [dead_queues addObject:gfence];
        queue = nq;
        fence = nf;
        gfence = ng;
        // (The dead queue runs nothing more: no vertex stage of its passes is left to wait for.)
        for (int s = 0; s < 2; s++) {
            if (pfence[s]) { [dead_queues addObject:pfence[s]]; pfence[s] = [device newFence]; }
            pfence_armed[s] = 0;
        }
        atomic_store(&queue_raw, (__bridge void *)nq);
        atomic_store(&queue_dead, 0);
        const int n = made;
        id<MTLCommandBuffer> first = [nq commandBuffer];
        id<MTLBlitCommandEncoder> b = [first blitCommandEncoder];
        [b updateFence:nf];
        [b updateFence:ng];
        [b endEncoding];
        [first addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError) {
                note_revoked(done);
                fprintf(stderr, "victory_metal: new command queue %d of 3: its first command buffer failed: code %ld, %s\n", n,
                        (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
            } else {
                fprintf(stderr, "victory_metal: new command queue %d of 3 runs command buffers\n", n);
            }
        }];
        [first commit];
        fprintf(stderr, "victory_metal: the command queue took no more submissions (code 4): a new queue and new fences made (%d of 3)\n", n);
    }
}

static const char *encoder_state(MTLCommandEncoderErrorState s)
{
    switch (s) {
    case MTLCommandEncoderErrorStateCompleted: return "completed";
    case MTLCommandEncoderErrorStateAffected: return "affected";
    case MTLCommandEncoderErrorStatePending: return "pending";
    case MTLCommandEncoderErrorStateFaulted: return "FAULTED";
    default: return "unknown";
    }
}

static void report_error(id<MTLCommandBuffer> done, u64 serial)
{
    static _Atomic u64 said, said_code1;
    NSError *e = done.error;
    // Before the limits below: a queue that died is noted however many errors were said.
    note_revoked(done);
    if (e.code == 1) {
        if (atomic_fetch_add(&said_code1, 1) >= 4) return;
    } else if (atomic_fetch_add(&said, 1) >= 10) {
        return;
    }
    say_memory("a GPU error");
    fprintf(stderr, "victory_metal: command buffer %llu failed: code %ld, %s\n", serial, (long)e.code,
            e.localizedDescription.UTF8String ?: "?");
    // VICTORY_METAL_ERROR_DETAIL=1: the buffer's encoders by state, and each faulted or affected one (at most 12)
    // with its label and the last pipelines it set (its signposts, the last 6).
    if (!error_detail()) return;
    NSArray<id<MTLCommandBufferEncoderInfo>> *infos = e.userInfo[MTLCommandBufferEncoderInfoErrorKey];
    if (!infos.count) {
        fprintf(stderr, "victory_metal:   no encoder status came with the error\n");
        return;
    }
    unsigned long by[5] = {0, 0, 0, 0, 0};
    for (id<MTLCommandBufferEncoderInfo> info in infos) {
        NSInteger s = info.errorState;
        by[s >= 0 && s < 5 ? s : 0]++;
    }
    fprintf(stderr, "victory_metal:   %lu encoders: %lu completed, %lu faulted, %lu affected, %lu pending, %lu unknown\n",
            (unsigned long)infos.count, by[MTLCommandEncoderErrorStateCompleted], by[MTLCommandEncoderErrorStateFaulted],
            by[MTLCommandEncoderErrorStateAffected], by[MTLCommandEncoderErrorStatePending], by[MTLCommandEncoderErrorStateUnknown]);
    int shown = 0;
    unsigned long at = 0;
    for (id<MTLCommandBufferEncoderInfo> info in infos) {
        MTLCommandEncoderErrorState s = info.errorState;
        if ((s == MTLCommandEncoderErrorStateFaulted || s == MTLCommandEncoderErrorStateAffected) && shown < 12) {
            NSArray<NSString *> *posts = info.debugSignposts;
            NSUInteger from = posts.count > 6 ? posts.count - 6 : 0;
            NSString *last = [[posts subarrayWithRange:NSMakeRange(from, posts.count - from)] componentsJoinedByString:@"; "];
            fprintf(stderr, "victory_metal:   encoder %lu %s: %s; %lu pipelines set%s%s\n", at, encoder_state(s),
                    info.label.UTF8String ?: "(no label)", (unsigned long)posts.count, posts.count ? ", the last: " : "",
                    last.UTF8String ?: "");
            shown++;
        }
        at++;
    }
}

// 7: encodes one stream into one command buffer and commits it. `serial`
// gets the number the completion word reaches when the GPU has finished it.
// `bad` names the word where decoding stopped, when it did.
struct submit_args { u64 stream, words, ok, serial, bad; };
static id<MTLCounterSet> gt_set;
// VICTORY_METAL_GPU_TIMES=1: GPU timestamps at the start and end of every
// compute, render and blit encoder, summed per kind and printed every 5 s with the
// five longest encoders (their dispatch or draw count, the first dispatch's
// groups and threads, a pass's size). For finding what the GPU time is spent
// on; off by default (a counter sample buffer is made for every submission).
#define GT_MAX 1024
// `cause`: a compute encoder's ENC_* (why it was opened); render and blit go by `kind`. `loads`, `stores`:
// a render pass's attachments (colour, depth, stencil) with load action Load and store action Store.
// `chain`, `how`, `ind`, `ipipe`: a compute encoder's place in a VICTORY_METAL_SPLIT_FNV chain (1 on, 0 none),
// what it runs there (0 a dispatch, 1 an indirect dispatch, 2 only the clamp of one, 3 the work its encoder held
// before the chain's first dispatch), its indirect dispatch records and their first pipeline.
// `prep`: a render pass's jobs in the compute encoder just before it (indirect clamps, merged runs, rectangle
// expansions); `first`: its first draw command (DK_*); `mesh_first`: its mesh draw commands before its first
// vertex one; `vtx`: whether it has a vertex one.
struct gt_rec { uint32_t kind, calls, w, h, gx, gy, gz, tx, ty, tz, cause, loads, stores, chain, how, ind, prep, first, mesh_first, vtx, cont, dcmds, pull; u64 pipe, ipipe, groups, root; };
// `dcmds`: a render pass's draw commands of every kind (`calls` leaves the indirect ones out; a merged run is one).
// `root`: the listed pipeline that began the VICTORY_METAL_SPLIT_FNV chain a compute encoder is a place of (several
// may be listed: each one's chain is summed and printed apart).
// `cont`: a render pass that continues the one before (`bpx_one`): 1 with no pass prep jobs, 2 with.
// `groups`: a compute encoder's thread groups, its dispatches' by their sizes and, with VICTORY_METAL_SPLIT_FNV,
// its indirect dispatches' by their clamped arguments, read back after the command buffer: a `gq_job` each,
// its records copied from the scratch at the command buffer's end (the scratch is not reused before then).
struct gq_job { int rec; uint32_t records; u64 off; };
// Draw commands as the GPU timestamps see them: a render pass's vertex stage start is sampled at the boundary of
// its vertex stage, and draws through the converter's mesh path (mesh pipelines, the geometry emulation,
// merged runs) run object and mesh stages instead.
enum { DK_NONE, DK_VERTEX, DK_VERTEX_INDIRECT, DK_MESH, DK_MESH_INDIRECT, DK_PULL, DK_KINDS };
static const char *const dk_name[DK_KINDS] = {"no draw", "vertex", "vertex indirect", "mesh", "mesh indirect", "mesh pull"};
// Mesh draw commands before the first vertex one: none (a vertex draw first), 1-3, 4-15, 16 or more, all of the
// pass's (no vertex draw); passes with no draw go by DK_NONE.
#define MF_CLASSES 5
static int mf_class(const struct gt_rec *r)
{
    return !r->vtx ? 4 : r->mesh_first == 0 ? 0 : r->mesh_first < 4 ? 1 : r->mesh_first < 16 ? 2 : 3;
}
static const char *const mf_name[MF_CLASSES] = {"vertex first", "1-3", "4-15", "16+", "no vertex draw"};
// Render pass gaps by attachments x pass area (pixels): none, under 0.5 M, 0.5-2 M, 2-8 M, 8 M or more.
#define RG_CLASSES 5
static int rg_class(u64 px) { return px == 0 ? 0 : px < 500000 ? 1 : px < 2000000 ? 2 : px < 8000000 ? 3 : 4; }
static const char *const rg_class_name[RG_CLASSES] = {"0", "<0.5M", "0.5-2M", "2-8M", ">=8M"};
// Render pass times by draw commands: none, 1, 2-7, 8-31, 32 or more.
#define DC_CLASSES 5
static int dc_class(uint32_t n) { return n == 0 ? 0 : n == 1 ? 1 : n < 8 ? 2 : n < 32 ? 3 : 4; }
static const char *const dc_class_name[DC_CLASSES] = {"no draw", "1", "2-7", "8-31", "32+"};
static int gt_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        on = 0;
        if (getenv("VICTORY_METAL_GPU_TIMES") && [device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            for (id<MTLCounterSet> cs in device.counterSets)
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) { gt_set = cs; on = 1; }
        }
        fprintf(stderr, "victory_metal: GPU timestamps per encoder %s\n", on ? "on" : "off (VICTORY_METAL_GPU_TIMES unset or not supported)");
    }
    return on;
}
static os_unfair_lock gt_lock = OS_UNFAIR_LOCK_INIT;
static struct {
    int clock_set; u64 cpu0, gpu0; double ns_per_tick;
    // By encoder kind: 0 compute, 1 render, 2 blit.
    double ms[3]; u64 enc[3], calls[3], submits, last_ns;
    double top_ms[5]; struct gt_rec top[5];
    // Render passes summed per size (the top five hide how many small ones add up).
    struct { uint32_t w, h; u64 passes, draws; double ms; } sz[32];
    // GPU time between one encoder's end and the next one's start in the same command buffer, by the
    // next encoder: compute by cause (ENC_*), then render, then blit, then (ENC_CAUSES + 2) any encoder
    // after one or more without timestamps, from the last that had them. `gap_none`: the next started
    // at or before the last one ended; `gap_unsampled`: encoders without timestamps; `gap_wild`: gaps
    // over a second, left out. Command buffers' fill of GT_MAX: the most encoders timed in one, those
    // that reached GT_MAX, encoders left untimed.
    double gap_ms[ENC_CAUSES + 3];
    u64 gap_n[ENC_CAUSES + 3], gap_none, gap_unsampled, gap_wild, max_n, full_cbs, untimed;
    // The gaps before render passes again: by the encoder before (compute by cause, ENC_CAUSES render,
    // + 1 blit, + 2 after encoders without timestamps); by the pass's loaded attachments x area; and,
    // after a render pass, by that pass's stored and this pass's loaded attachments x area.
    double rg_prev_ms[ENC_CAUSES + 3], rg_load_ms[RG_CLASSES], rg_rr_ms[RG_CLASSES][RG_CLASSES];
    u64 rg_prev_n[ENC_CAUSES + 3], rg_load_n[RG_CLASSES], rg_rr_n[RG_CLASSES][RG_CLASSES];
    // And by the encoder before as render (0), compute (1), blit or without timestamps (2): crossed with whether
    // the pass had jobs in the compute encoder before it; with its first draw command; with its mesh draw
    // commands before its first vertex one (passes with draws).
    double rg_prep_ms[2][3], rg_first_ms[DK_KINDS][3], rg_mf_ms[MF_CLASSES][3];
    u64 rg_prep_n[2][3], rg_first_n[DK_KINDS][3], rg_mf_n[MF_CLASSES][3];
    // Render passes that continue the one before (`gt_rec.cont`; [1] with no pass prep jobs, [2] with), and all
    // the others ([0]): their time, their draws, and the gaps before them.
    double cont_ms[3], cont_gap_ms[3];
    u64 cont_n[3], cont_draws[3], cont_gap_n[3];
    // Render pass times (vertex stage start to fragment stage end, so with what the pass waited between its
    // stages) by loaded attachments x area crossed with draw commands, and by stored attachments x area: what a
    // pass costs with few draws at each class is its loads and stores, what grows with the draws is their work.
    double pl_ms[RG_CLASSES][DC_CLASSES], ps_ms[RG_CLASSES];
    u64 pl_n[RG_CLASSES][DC_CLASSES], ps_n[RG_CLASSES];
    // Render passes' stages (four samples an encoder), by the pass's first draw command (DK_*) and by its draw commands
    // (DC_CLASSES): [0] the vertex stage (start to end), [1] between the vertex stage's end and the fragment
    // stage's start, [2] the fragment stage; passes with all four timestamps, and those without (a stage that
    // did not run leaves no timestamp).
    double st_first_ms[DK_KINDS][3], st_dc_ms[DC_CLASSES][3];
    u64 st_first_n[DK_KINDS], st_dc_n[DC_CLASSES], st_none, two_only;
} gt;
// VICTORY_METAL_GPU_TIMES=1 also sums compute encoders by their first pipeline (under gt_lock): the 10
// costliest every 5 s, to find the shaders worth a concurrent encoder (VICTORY_METAL_CONCURRENT_PIPES).
#define GP_MAX 512
static u64 gp_h[GP_MAX], gp_enc[GP_MAX], gp_calls[GP_MAX];
static double gp_ms[GP_MAX];
static int gp_n;
// And render passes by the first render pipeline they set (a pass has many: its time goes to the first, as a
// compute encoder's does), with the passes' vertex stage and fragment stage times apart (four samples an encoder): the 30
// costliest every 5 s. `victory-gpu` logs each handle's shaders ("metal render pipeline").
#define GR_MAX 1024
static u64 gr_h[GR_MAX], gr_enc[GR_MAX], gr_calls[GR_MAX];
static double gr_ms[GR_MAX], gr_vms[GR_MAX], gr_fms[GR_MAX];
static int gr_n;
// How many of each the 5 s lines name (the rest are summed in a line of their own).
#define GP_TOP 30
// Four samples an encoder (`GT_AT`): its start and end, and for a render pass (start of its vertex stage, end of its
// fragment stage) also the end of its vertex stage and the start of its fragment stage, so a pass's time splits
// into its geometry (vertex, or object and mesh stages as far as the GPU counts them there), the wait between the
// stages and its fragments. 4 x GT_MAX timestamps are the 32768 bytes a counter sample buffer may hold; where the
// device gives no buffer of that many (seen right after a command queue was replaced, with the old queue's
// buffers still holding theirs), that command buffer takes two an encoder as before and its passes' stages are
// not split: `gt_q` is the samples an encoder of the command buffer at hand (4 or 2), kept with it, so buffers
// of both kinds in flight are each read as they were written.
#define GT_AT(i) (gt_q * (i))
// VICTORY_METAL_GPU_TIMES, for merging direct mesh draws (log only; written under the submit lock): the direct
// mesh draws (K_DRAW_MESH), the runs they form (draws one after another in a pass with one render pipeline and
// only arguments between: what one merged draw could take), the runs of one draw, the draws that follow another
// direct mesh draw but start a new run, by the first command other than arguments between the two, and of those
// the ones whose pipeline is the same (another depth-stencil state, or other state between).
static _Atomic u64 dm_draws, dm_runs, dm_single, dm_same_pipe, dm_break[32];
// And render pipelines by pass: passes that set one, the pipelines set (changes of pipeline), the different ones,
// the sets of a pipeline the pass had set before (A, B, A: what sorting a pass's draws by pipeline would join),
// and passes by their different pipelines (1, 2-3, 4-7, 8-15, 16 or more).
static _Atomic u64 pp_passes, pp_sets, pp_distinct, pp_returns, pp_hist[5];
// The same by pass size, for the sizes seen first in a window (under the submit lock; read with `gt_lock` held
// too, so a line may miss a pass): where the sets of a pipeline set before are (shadow maps, the G-buffer).
#define PPZ 16
static struct { uint32_t w, h; u64 passes, sets, distinct, returns; } pp_sz[PPZ];
// VICTORY_METAL_SPLIT_FNV's chains (under gt_lock): encoders by place, pipeline and what they run, and the
// chains begun (their first encoders timed).
#define SWT_MAX 2048
static struct { uint32_t place, how, gx, gy, gz, tx, ty, tz; u64 pipe, ipipe, enc, calls, ind, groups, root; double ms; } swt[SWT_MAX];
static int swt_n;
static u64 swt_chains;
static void gt_account(id<MTLCounterSampleBuffer> sb, const struct gt_rec *rec, int n, int untimed, int gt_q)
{
    NSData *data = [sb resolveCounterRange:NSMakeRange(0, (NSUInteger)GT_AT(n))];
    if (!data || data.length < 8 * (NSUInteger)GT_AT(n)) return;
    const uint64_t *t = data.bytes;
    MTLTimestamp cpu = 0, gpu = 0;
    [device sampleTimestamps:&cpu gpuTimestamp:&gpu];
    os_unfair_lock_lock(&gt_lock);
    if (!gt.clock_set) { gt.clock_set = 1; gt.cpu0 = cpu; gt.gpu0 = gpu; }
    else if (cpu > gt.cpu0 + 200000000ull && gpu > gt.gpu0) gt.ns_per_tick = (double)(cpu - gt.cpu0) / (double)(gpu - gt.gpu0);
    if (gt.ns_per_tick > 0) {
        for (int i = 0; i < n; i++) {
            uint64_t a = t[GT_AT(i)], b = t[GT_AT(i) + 1];
            if (a == ~0ull || b == ~0ull || b < a || (a == 0 && b != 0)) continue;
            double ms = (double)(b - a) * gt.ns_per_tick / 1e6;
            int k = rec[i].kind;
            gt.ms[k] += ms; gt.enc[k]++; gt.calls[k] += rec[i].calls;
            // A render pass's stages: vertex start `a`, vertex end, fragment start, fragment end `b`.
            double vms = -1, wms = 0, fms = 0;
            if (k == 1 && gt_q == 4) {
                uint64_t ve = t[GT_AT(i) + 2], fs = t[GT_AT(i) + 3];
                if (a && ve && fs && ve != ~0ull && fs != ~0ull && ve >= a && fs <= b) {
                    vms = (double)(ve - a) * gt.ns_per_tick / 1e6;
                    wms = fs > ve ? (double)(fs - ve) * gt.ns_per_tick / 1e6 : 0;
                    fms = (double)(b - fs) * gt.ns_per_tick / 1e6;
                    const int fk = rec[i].first < DK_KINDS ? (int)rec[i].first : DK_NONE, dc = dc_class(rec[i].dcmds);
                    gt.st_first_ms[fk][0] += vms; gt.st_first_ms[fk][1] += wms; gt.st_first_ms[fk][2] += fms; gt.st_first_n[fk]++;
                    gt.st_dc_ms[dc][0] += vms; gt.st_dc_ms[dc][1] += wms; gt.st_dc_ms[dc][2] += fms; gt.st_dc_n[dc]++;
                } else gt.st_none++;
            }
            if (rec[i].pull) pull_gpu_note(k, ms, vms, fms);
            if (k == 1 && rec[i].pipe) {
                int g = -1;
                for (int j = 0; j < gr_n; j++) if (gr_h[j] == rec[i].pipe) { g = j; break; }
                if (g < 0 && gr_n < GR_MAX) { g = gr_n++; gr_h[g] = rec[i].pipe; gr_ms[g] = 0; gr_vms[g] = 0; gr_fms[g] = 0; gr_enc[g] = 0; gr_calls[g] = 0; }
                if (g >= 0) { gr_ms[g] += ms; gr_enc[g]++; gr_calls[g] += rec[i].dcmds; if (vms >= 0) { gr_vms[g] += vms; gr_fms[g] += fms; } }
            }
            if (k == 0 && rec[i].pipe) {
                int g = -1;
                for (int j = 0; j < gp_n; j++) if (gp_h[j] == rec[i].pipe) { g = j; break; }
                if (g < 0 && gp_n < GP_MAX) { g = gp_n++; gp_h[g] = rec[i].pipe; gp_ms[g] = 0; gp_enc[g] = 0; gp_calls[g] = 0; }
                if (g >= 0) { gp_ms[g] += ms; gp_enc[g]++; gp_calls[g] += rec[i].calls; }
            }
            if (k == 0 && rec[i].chain) {
                const struct gt_rec *r = &rec[i];
                int s = -1;
                for (int j = 0; j < swt_n; j++)
                    if (swt[j].place == r->chain && swt[j].pipe == r->pipe && swt[j].ipipe == r->ipipe && swt[j].how == r->how && swt[j].root == r->root) { s = j; break; }
                if (s < 0 && swt_n < SWT_MAX) {
                    s = swt_n++;
                    memset(&swt[s], 0, sizeof swt[s]);
                    swt[s].place = r->chain; swt[s].how = r->how; swt[s].pipe = r->pipe; swt[s].ipipe = r->ipipe; swt[s].root = r->root;
                    swt[s].gx = r->gx; swt[s].gy = r->gy; swt[s].gz = r->gz; swt[s].tx = r->tx; swt[s].ty = r->ty; swt[s].tz = r->tz;
                }
                if (s >= 0) { swt[s].ms += ms; swt[s].enc++; swt[s].calls += r->calls; swt[s].ind += r->ind; swt[s].groups += r->groups; }
                if (r->chain == 1) swt_chains++;
            }
            if (k == 1) {
                int b = -1;
                for (int j = 0; j < 32; j++) if (gt.sz[j].passes && gt.sz[j].w == rec[i].w && gt.sz[j].h == rec[i].h) { b = j; break; }
                if (b < 0) for (int j = 0; j < 32; j++) if (!gt.sz[j].passes) { b = j; gt.sz[j].w = rec[i].w; gt.sz[j].h = rec[i].h; break; }
                if (b >= 0) { gt.sz[b].passes++; gt.sz[b].draws += rec[i].calls; gt.sz[b].ms += ms; }
                const int cc = rec[i].cont < 3 ? (int)rec[i].cont : 0;
                gt.cont_ms[cc] += ms; gt.cont_n[cc]++; gt.cont_draws[cc] += rec[i].calls;
                const u64 area = (u64)rec[i].w * rec[i].h;
                const int lc = rg_class(rec[i].loads * area), sc = rg_class(rec[i].stores * area), dc = dc_class(rec[i].dcmds);
                gt.pl_ms[lc][dc] += ms; gt.pl_n[lc][dc]++;
                gt.ps_ms[sc] += ms; gt.ps_n[sc]++;
            }
            int worst = 0;
            for (int j = 1; j < 5; j++) if (gt.top_ms[j] < gt.top_ms[worst]) worst = j;
            if (ms > gt.top_ms[worst]) { gt.top_ms[worst] = ms; gt.top[worst] = rec[i]; }
        }
        // The records are the command buffer's first `n` encoders in the order they were encoded (timing
        // stops only at GT_MAX). A render pass is sampled at stage boundaries, and a stage that did not
        // run leaves its sample 0 (not ~0): taken from 0, a gap was the GPU clock itself (thousands of
        // seconds). So 0 is no timestamp too, and the gap is from the last encoder that had both.
        uint64_t last_end = 0;
        int across = 0, last_i = -1;
        for (int i = 0; i < n; i++) {
            uint64_t start_cur = t[GT_AT(i)], end_cur = t[GT_AT(i) + 1];
            if (!start_cur || !end_cur || start_cur == ~0ull || end_cur == ~0ull || end_cur < start_cur) {
                gt.gap_unsampled++;
                if (last_end) across = 1;
                continue;
            }
            if (last_end) {
                if (start_cur <= last_end) gt.gap_none++;
                else {
                    double ms = (double)(start_cur - last_end) * gt.ns_per_tick / 1e6;
                    int g = across ? ENC_CAUSES + 2 : rec[i].kind == 1 ? ENC_CAUSES : rec[i].kind == 2 ? ENC_CAUSES + 1
                          : rec[i].cause < ENC_CAUSES ? (int)rec[i].cause : ENC_TITLE;
                    if (ms > 1000.0) gt.gap_wild++;
                    else {
                        gt.gap_ms[g] += ms; gt.gap_n[g]++;
                        if (rec[i].kind == 1 && last_i >= 0) {
                            const struct gt_rec *pr = &rec[last_i];
                            int pk = across ? ENC_CAUSES + 2 : pr->kind == 1 ? ENC_CAUSES : pr->kind == 2 ? ENC_CAUSES + 1
                                   : pr->cause < ENC_CAUSES ? (int)pr->cause : ENC_TITLE;
                            int lc = rg_class((u64)rec[i].loads * rec[i].w * rec[i].h);
                            gt.rg_prev_ms[pk] += ms; gt.rg_prev_n[pk]++;
                            gt.rg_load_ms[lc] += ms; gt.rg_load_n[lc]++;
                            { const int cc = rec[i].cont < 3 ? (int)rec[i].cont : 0; gt.cont_gap_ms[cc] += ms; gt.cont_gap_n[cc]++; }
                            if (pk == ENC_CAUSES) {
                                int sc = rg_class((u64)pr->stores * pr->w * pr->h);
                                gt.rg_rr_ms[sc][lc] += ms; gt.rg_rr_n[sc][lc]++;
                            }
                            int pg = pk == ENC_CAUSES ? 0 : pk < ENC_CAUSES ? 1 : 2, pp = rec[i].prep != 0;
                            int fk = rec[i].first < DK_KINDS ? (int)rec[i].first : DK_NONE;
                            gt.rg_prep_ms[pp][pg] += ms; gt.rg_prep_n[pp][pg]++;
                            gt.rg_first_ms[fk][pg] += ms; gt.rg_first_n[fk][pg]++;
                            if (fk != DK_NONE) { int mc = mf_class(&rec[i]); gt.rg_mf_ms[mc][pg] += ms; gt.rg_mf_n[mc][pg]++; }
                        }
                    }
                }
            }
            last_end = end_cur;
            last_i = i;
            across = 0;
        }
    }
    if ((u64)n > gt.max_n) gt.max_n = (u64)n;
    if (n >= GT_MAX) gt.full_cbs++;
    gt.untimed += (u64)(untimed > 0 ? untimed : 0);
    if (gt_q != 4) gt.two_only++;
    gt.submits++;
    u64 now = now_ns();
    if (now - gt.last_ns > 5000000000ull) {
        if (gt.last_ns) {
            fprintf(stderr, "victory_metal: gpu times (5 s, %llu submits): compute %.0f ms in %llu encoders (%llu dispatches), render %.0f ms in %llu passes (%llu draws), blit %.0f ms in %llu encoders (%llu commands)\n",
                    gt.submits, gt.ms[0], gt.enc[0], gt.calls[0], gt.ms[1], gt.enc[1], gt.calls[1], gt.ms[2], gt.enc[2], gt.calls[2]);
            for (int j = 0; j < 5; j++) {
                const struct gt_rec *r = &gt.top[j];
                if (gt.top_ms[j] <= 0) continue;
                if (r->kind == 0) fprintf(stderr, "victory_metal:   %6.2f ms compute, %u dispatches, first %ux%ux%u groups of %ux%ux%u, first pipeline %#llx\n", gt.top_ms[j], r->calls, r->gx, r->gy, r->gz, r->tx, r->ty, r->tz, r->pipe);
                else if (r->kind == 2) fprintf(stderr, "victory_metal:   %6.2f ms blit, %u commands\n", gt.top_ms[j], r->calls);
                else fprintf(stderr, "victory_metal:   %6.2f ms render %ux%u, %u draws\n", gt.top_ms[j], r->w, r->h, r->calls);
            }
            // A render pass is timed from its vertex start to its fragment end: its load and store actions
            // fall in the gaps before and after it.
            fprintf(stderr, "victory_metal: gpu gaps before encoders (5 s, within a command buffer): compute title %.0f ms/%llu, "
                    "pass prep %.0f ms/%llu, indirect split %.0f ms/%llu, depth sync %.0f ms/%llu, clear uav %.0f ms/%llu, "
                    "render %.0f ms/%llu, blit %.0f ms/%llu, after encoders without timestamps %.0f ms/%llu; none or overlapping %llu, "
                    "encoders without timestamps %llu, over 1 s (left out) %llu; timed encoders per "
                    "command buffer at most %llu of %d, command buffers full %llu, encoders untimed %llu\n",
                    gt.gap_ms[ENC_TITLE], gt.gap_n[ENC_TITLE], gt.gap_ms[ENC_PASS_PREP], gt.gap_n[ENC_PASS_PREP],
                    gt.gap_ms[ENC_INDIRECT_SPLIT], gt.gap_n[ENC_INDIRECT_SPLIT], gt.gap_ms[ENC_DEPTH_SYNC], gt.gap_n[ENC_DEPTH_SYNC],
                    gt.gap_ms[ENC_CLEAR_UAV], gt.gap_n[ENC_CLEAR_UAV], gt.gap_ms[ENC_CAUSES], gt.gap_n[ENC_CAUSES],
                    gt.gap_ms[ENC_CAUSES + 1], gt.gap_n[ENC_CAUSES + 1], gt.gap_ms[ENC_CAUSES + 2], gt.gap_n[ENC_CAUSES + 2],
                    gt.gap_none, gt.gap_unsampled, gt.gap_wild,
                    gt.max_n, GT_MAX, gt.full_cbs, gt.untimed);
            fprintf(stderr, "victory_metal: gpu gaps before render passes (5 s), by the encoder before: render %.0f ms/%llu, "
                    "compute title %.0f ms/%llu, pass prep %.0f ms/%llu, indirect split %.0f ms/%llu, depth sync %.0f ms/%llu, "
                    "clear uav %.0f ms/%llu, blit %.0f ms/%llu, without timestamps %.0f ms/%llu\n",
                    gt.rg_prev_ms[ENC_CAUSES], gt.rg_prev_n[ENC_CAUSES], gt.rg_prev_ms[ENC_TITLE], gt.rg_prev_n[ENC_TITLE],
                    gt.rg_prev_ms[ENC_PASS_PREP], gt.rg_prev_n[ENC_PASS_PREP], gt.rg_prev_ms[ENC_INDIRECT_SPLIT],
                    gt.rg_prev_n[ENC_INDIRECT_SPLIT], gt.rg_prev_ms[ENC_DEPTH_SYNC], gt.rg_prev_n[ENC_DEPTH_SYNC],
                    gt.rg_prev_ms[ENC_CLEAR_UAV], gt.rg_prev_n[ENC_CLEAR_UAV], gt.rg_prev_ms[ENC_CAUSES + 1],
                    gt.rg_prev_n[ENC_CAUSES + 1], gt.rg_prev_ms[ENC_CAUSES + 2], gt.rg_prev_n[ENC_CAUSES + 2]);
            if (gt.gap_n[ENC_MESH_PULL] || gt.rg_prev_n[ENC_MESH_PULL])
                fprintf(stderr, "victory_metal: gpu gaps (5 s) before mesh pull compute %.0f ms/%llu; before render passes after mesh pull "
                        "compute %.0f ms/%llu\n", gt.gap_ms[ENC_MESH_PULL], gt.gap_n[ENC_MESH_PULL], gt.rg_prev_ms[ENC_MESH_PULL],
                        gt.rg_prev_n[ENC_MESH_PULL]);
            {
                // Attachments x pass area in pixels: loaded (load action Load) by this pass; after a render
                // pass, stored (store action Store) by it, against this pass's loaded, nonzero cells only.
                char rl[1600]; int rn = snprintf(rl, sizeof rl, "victory_metal: gpu gaps before render passes (5 s), by loaded attachments x area:");
                for (int c = 0; c < RG_CLASSES; c++)
                    rn += snprintf(rl + rn, sizeof rl - rn, " %s %.0f ms/%llu;", rg_class_name[c], gt.rg_load_ms[c], gt.rg_load_n[c]);
                rn += snprintf(rl + rn, sizeof rl - rn, " after a render pass, by its stored x this one's loaded:");
                for (int sc = 0; sc < RG_CLASSES; sc++)
                    for (int lc = 0; lc < RG_CLASSES; lc++)
                        if (gt.rg_rr_n[sc][lc] && rn < (int)sizeof rl - 60)
                            rn += snprintf(rl + rn, sizeof rl - rn, " stored %s loaded %s %.0f ms/%llu;", rg_class_name[sc],
                                           rg_class_name[lc], gt.rg_rr_ms[sc][lc], gt.rg_rr_n[sc][lc]);
                fprintf(stderr, "%s\n", rl);
            }
            {
                // By the encoder before (render, compute, other), nonzero cells only.
                static const char *const pg_name[3] = {"after render", "after compute", "after other"};
                char dl[2400]; int dn = snprintf(dl, sizeof dl, "victory_metal: gpu gaps before render passes (5 s), by jobs in the compute encoder before:");
                for (int pp = 0; pp < 2; pp++)
                    for (int pg = 0; pg < 3; pg++)
                        if (gt.rg_prep_n[pp][pg] && dn < (int)sizeof dl - 80)
                            dn += snprintf(dl + dn, sizeof dl - dn, " %s %s %.0f ms/%llu;", pp ? "jobs" : "no jobs", pg_name[pg],
                                           gt.rg_prep_ms[pp][pg], gt.rg_prep_n[pp][pg]);
                dn += snprintf(dl + dn, sizeof dl - dn, " by first draw:");
                for (int fk = 0; fk < DK_KINDS; fk++)
                    for (int pg = 0; pg < 3; pg++)
                        if (gt.rg_first_n[fk][pg] && dn < (int)sizeof dl - 80)
                            dn += snprintf(dl + dn, sizeof dl - dn, " %s %s %.0f ms/%llu;", dk_name[fk], pg_name[pg],
                                           gt.rg_first_ms[fk][pg], gt.rg_first_n[fk][pg]);
                dn += snprintf(dl + dn, sizeof dl - dn, " by mesh draws before the first vertex draw:");
                for (int mc = 0; mc < MF_CLASSES; mc++)
                    for (int pg = 0; pg < 3; pg++)
                        if (gt.rg_mf_n[mc][pg] && dn < (int)sizeof dl - 80)
                            dn += snprintf(dl + dn, sizeof dl - dn, " %s %s %.0f ms/%llu;", mf_name[mc], pg_name[pg],
                                           gt.rg_mf_ms[mc][pg], gt.rg_mf_n[mc][pg]);
                fprintf(stderr, "%s\n", dl);
            }
            if (merge_draws_on()) {
                u64 mv[MERGE_COUNTERS];
                for (int q = 0; q < MERGE_COUNTERS; q++) mv[q] = atomic_exchange(&merge_n[q], 0);
                // Draws that could have joined a run (a merged pipeline, one record) but ran alone.
                u64 singles = mv[MERGE_IN] > mv[MERGE_MERGED] + mv[MERGE_COUNTED] + mv[MERGE_NO_VARIANT]
                    ? mv[MERGE_IN] - mv[MERGE_MERGED] - mv[MERGE_COUNTED] - mv[MERGE_NO_VARIANT] : 0;
                fprintf(stderr, "victory_metal: draw merge (5 s): indirect mesh draws %llu -> commands %llu; %llu runs merging %llu draws; "
                        "not merged %llu (runs broken by: other commands between %llu, arguments outside user data %llu, "
                        "128-draw split %llu; no merged pipeline %llu, count buffer or several records %llu, no scratch room %llu)\n",
                        mv[MERGE_IN], mv[MERGE_OUT], mv[MERGE_RUNS], mv[MERGE_MERGED], singles, mv[MERGE_NOT_ARGS_ONLY],
                        mv[MERGE_OUTSIDE], mv[MERGE_SPLIT], mv[MERGE_NO_VARIANT], mv[MERGE_COUNTED], mv[MERGE_NO_SPACE]);
                char brk[600]; int bn = snprintf(brk, sizeof brk, "victory_metal: draw merge (5 s): other commands between, by the first after a run's last draw:");
                for (int q = 0; q < 32; q++) {
                    u64 v = atomic_exchange(&merge_break[q], 0);
                    if (v && bn < (int)sizeof brk - 40) bn += snprintf(brk + bn, sizeof brk - bn, " %s %llu;", k_name[q], v);
                }
                fprintf(stderr, "%s\n", brk);
            }
        }
        if (gt.last_ns && gp_n) {
            // The GP_TOP costliest (with their container's hash, as "compute pipeline ... fnv" gives it), then
            // all the others in one line: every encoder's time is in one of the two.
            for (int r = 0; r < GP_TOP; r++) {
                int best = -1;
                for (int j = 0; j < gp_n; j++) if (gp_ms[j] > 0 && (best < 0 || gp_ms[j] > gp_ms[best])) best = j;
                if (best < 0) break;
                fprintf(stderr, "victory_metal: gpu by pipeline (5 s): %#llx %.0f ms in %llu encoders, %llu dispatches, fnv %016llx, %.1f us an encoder\n",
                        gp_h[best], gp_ms[best], gp_enc[best], gp_calls[best], pf_find(gp_h[best]),
                        gp_enc[best] ? gp_ms[best] * 1000.0 / (double)gp_enc[best] : 0.0);
                gp_ms[best] = -1;
            }
            double rest_ms = 0; u64 rest_enc = 0, rest_calls = 0, rest_n = 0;
            for (int j = 0; j < gp_n; j++) if (gp_ms[j] > 0) { rest_ms += gp_ms[j]; rest_enc += gp_enc[j]; rest_calls += gp_calls[j]; rest_n++; }
            if (rest_n)
                fprintf(stderr, "victory_metal: gpu by pipeline (5 s): %llu other first pipelines %.0f ms in %llu encoders, %llu dispatches%s\n",
                        rest_n, rest_ms, rest_enc, rest_calls, gp_n >= GP_MAX ? " (the table was full: more went uncounted)" : "");
        }
        gp_n = 0;
        if (gt.last_ns && gr_n) {
            for (int r = 0; r < GP_TOP; r++) {
                int best = -1;
                for (int j = 0; j < gr_n; j++) if (gr_ms[j] > 0 && (best < 0 || gr_ms[j] > gr_ms[best])) best = j;
                if (best < 0) break;
                fprintf(stderr, "victory_metal: gpu by render pipeline (5 s; a pass's first): %#llx %.0f ms in %llu passes, %llu draw commands; "
                        "vertex stage %.0f ms, fragment stage %.0f ms\n",
                        gr_h[best], gr_ms[best], gr_enc[best], gr_calls[best], gr_vms[best], gr_fms[best]);
                gr_ms[best] = -1;
            }
            double rest_ms = 0; u64 rest_enc = 0, rest_n = 0;
            for (int j = 0; j < gr_n; j++) if (gr_ms[j] > 0) { rest_ms += gr_ms[j]; rest_enc += gr_enc[j]; rest_n++; }
            if (rest_n)
                fprintf(stderr, "victory_metal: gpu by render pipeline (5 s; a pass's first): %llu others %.0f ms in %llu passes%s\n",
                        rest_n, rest_ms, rest_enc, gr_n >= GR_MAX ? " (the table was full: more went uncounted)" : "");
        }
        gr_n = 0;
        if (gt.last_ns) {
            char line[1500]; int n = snprintf(line, sizeof line, "victory_metal: render pass stages (5 s; vertex stage/between/fragment stage ms, passes) by first draw:");
            for (int fk = 0; fk < DK_KINDS; fk++)
                if (gt.st_first_n[fk] && n < (int)sizeof line - 100)
                    n += snprintf(line + n, sizeof line - n, " %s %.0f/%.0f/%.0f %llu;", dk_name[fk], gt.st_first_ms[fk][0],
                                  gt.st_first_ms[fk][1], gt.st_first_ms[fk][2], gt.st_first_n[fk]);
            n += snprintf(line + n, sizeof line - n, " by draw commands:");
            for (int d = 0; d < DC_CLASSES; d++)
                if (gt.st_dc_n[d] && n < (int)sizeof line - 100)
                    n += snprintf(line + n, sizeof line - n, " %s %.0f/%.0f/%.0f %llu;", dc_class_name[d], gt.st_dc_ms[d][0],
                                  gt.st_dc_ms[d][1], gt.st_dc_ms[d][2], gt.st_dc_n[d]);
            snprintf(line + n, sizeof line - n, " passes without all four timestamps %llu; command buffers with two samples an encoder %llu",
                     gt.st_none, gt.two_only);
            fprintf(stderr, "%s\n", line);
            // Direct mesh draws and the runs a merged draw could take; pipelines by pass.
            u64 dd = atomic_exchange(&dm_draws, 0), dr = atomic_exchange(&dm_runs, 0), ds = atomic_exchange(&dm_single, 0);
            u64 dp = atomic_exchange(&dm_same_pipe, 0);
            n = snprintf(line, sizeof line, "victory_metal: direct mesh draws (5 s): %llu draws in %llu runs of one pipeline with only arguments "
                         "between (%llu runs of one draw); a draw after another starts a new run at:", dd, dr, ds);
            for (int q = 0; q < 32; q++) {
                u64 v = atomic_exchange(&dm_break[q], 0);
                if (v && n < (int)sizeof line - 120) n += snprintf(line + n, sizeof line - n, " %s %llu;", k_name[q], v);
            }
            snprintf(line + n, sizeof line - n, " of them with the same pipeline %llu; merged (VICTORY_MERGE_DIRECT): %llu runs of %llu draws", dp,
                     atomic_exchange(&dmm_runs, 0), atomic_exchange(&dmm_draws, 0));
            fprintf(stderr, "%s\n", line);
            u64 ph[5];
            for (int q = 0; q < 5; q++) ph[q] = atomic_exchange(&pp_hist[q], 0);
            fprintf(stderr, "victory_metal: render pipelines by pass (5 s): %llu passes set %llu pipelines, %llu different ones, %llu sets of one the "
                    "pass had set before; passes by different pipelines: 1 %llu, 2-3 %llu, 4-7 %llu, 8-15 %llu, 16+ %llu\n",
                    atomic_exchange(&pp_passes, 0), atomic_exchange(&pp_sets, 0), atomic_exchange(&pp_distinct, 0),
                    atomic_exchange(&pp_returns, 0), ph[0], ph[1], ph[2], ph[3], ph[4]);
            n = snprintf(line, sizeof line, "victory_metal: render pipelines by pass size (5 s; passes/pipelines set/different/set before):");
            for (int q = 0; q < PPZ; q++)
                if (pp_sz[q].passes && pp_sz[q].sets > pp_sz[q].passes && n < (int)sizeof line - 90)
                    n += snprintf(line + n, sizeof line - n, " %ux%u %llu/%llu/%llu/%llu;", pp_sz[q].w, pp_sz[q].h, pp_sz[q].passes, pp_sz[q].sets,
                                  pp_sz[q].distinct, pp_sz[q].returns);
            fprintf(stderr, "%s\n", line);
            memset(pp_sz, 0, sizeof pp_sz);
        }
        memset(gt.st_first_ms, 0, sizeof gt.st_first_ms); memset(gt.st_first_n, 0, sizeof gt.st_first_n);
        memset(gt.st_dc_ms, 0, sizeof gt.st_dc_ms); memset(gt.st_dc_n, 0, sizeof gt.st_dc_n); gt.st_none = 0; gt.two_only = 0;
        if (gt.last_ns && swt_n) {
            // In chain order; at one place, the costliest first.
            double total = 0;
            for (int j = 0; j < swt_n; j++) total += swt[j].ms;
            fprintf(stderr, "victory_metal: gpu split chain (VICTORY_METAL_SPLIT_FNV, 5 s): %llu chains, %.0f ms in all\n", swt_chains, total);
            for (int r = 0; r < swt_n; r++) {
                int best = -1;
                for (int j = 0; j < swt_n; j++) {
                    if (swt[j].ms < 0) continue;
                    if (best < 0 || swt[j].root < swt[best].root
                        || (swt[j].root == swt[best].root && (swt[j].place < swt[best].place || (swt[j].place == swt[best].place && swt[j].ms > swt[best].ms)))) best = j;
                }
                if (best < 0) break;
                char what[240];
                if (swt[best].how == 3)
                    snprintf(what, sizeof what, "its encoder before the chain: %llu dispatches, first pipeline %#llx fnv %016llx; "
                             "%llu indirect records, first pipeline %#llx fnv %016llx", swt[best].calls, swt[best].pipe,
                             pf_find(swt[best].pipe), swt[best].ind, swt[best].ipipe, pf_find(swt[best].ipipe));
                else if (swt[best].how == 2) snprintf(what, sizeof what, "indirect clamp only");
                else if (swt[best].how == 1)
                    snprintf(what, sizeof what, "pipeline %#llx fnv %016llx, indirect %llu records, groups of %ux%ux%u", swt[best].pipe,
                             pf_find(swt[best].pipe), swt[best].ind, swt[best].tx, swt[best].ty, swt[best].tz);
                else
                    snprintf(what, sizeof what, "pipeline %#llx fnv %016llx, %llu dispatches, first %ux%ux%u groups of %ux%ux%u", swt[best].pipe,
                             pf_find(swt[best].pipe), swt[best].calls, swt[best].gx, swt[best].gy, swt[best].gz, swt[best].tx, swt[best].ty, swt[best].tz);
                // Thread groups: all the place's, per encoder, and its time per group.
                char grp[120] = "";
                if (swt[best].how != 2 && swt[best].enc)
                    snprintf(grp, sizeof grp, "; %llu groups, %.0f per encoder, %.3f us per group", swt[best].groups,
                             (double)swt[best].groups / (double)swt[best].enc,
                             swt[best].groups ? swt[best].ms * 1000.0 / (double)swt[best].groups : 0.0);
                fprintf(stderr, "victory_metal:   chain of %016llx %3u: %s: %.2f ms in %llu encoders (%.0f us each)%s\n", pf_find(swt[best].root),
                        swt[best].place, what, swt[best].ms, swt[best].enc, swt[best].enc ? swt[best].ms * 1000.0 / (double)swt[best].enc : 0.0, grp);
                swt[best].ms = -1;
            }
        }
        swt_n = 0; swt_chains = 0;
        if (gt.last_ns) {
            char line[2600]; int n = snprintf(line, sizeof line, "victory_metal: render passes by size (5 s):");
            for (int j = 0; j < 32; j++) if (gt.sz[j].passes && n < (int)sizeof line - 70)
                n += snprintf(line + n, sizeof line - n, " %ux%u %llu passes %llu draws %.0f ms;", gt.sz[j].w, gt.sz[j].h, gt.sz[j].passes, gt.sz[j].draws, gt.sz[j].ms);
            fprintf(stderr, "%s\n", line);
            fprintf(stderr, "victory_metal: render passes continuing the one before (5 s; same targets, no clear, nothing or only "
                    "barriers between): without pass prep jobs %llu passes %llu draws %.0f ms, gaps before them %.0f ms/%llu; with "
                    "pass prep jobs %llu passes %llu draws %.0f ms, gaps before them %.0f ms/%llu; all other passes %llu passes "
                    "%llu draws %.0f ms, gaps before them %.0f ms/%llu\n",
                    gt.cont_n[1], gt.cont_draws[1], gt.cont_ms[1], gt.cont_gap_ms[1], gt.cont_gap_n[1],
                    gt.cont_n[2], gt.cont_draws[2], gt.cont_ms[2], gt.cont_gap_ms[2], gt.cont_gap_n[2],
                    gt.cont_n[0], gt.cont_draws[0], gt.cont_ms[0], gt.cont_gap_ms[0], gt.cont_gap_n[0]);
        }
        if (gt.last_ns) {
            char line[1400]; int n = snprintf(line, sizeof line, "victory_metal: render pass times (5 s; ms/passes) by loaded attachments x area, each by draw commands:");
            for (int l = 0; l < RG_CLASSES; l++) {
                u64 any = 0;
                for (int d = 0; d < DC_CLASSES; d++) any += gt.pl_n[l][d];
                if (!any) continue;
                n += snprintf(line + n, sizeof line - n, " %s:", rg_class_name[l]);
                for (int d = 0; d < DC_CLASSES; d++)
                    if (gt.pl_n[l][d]) n += snprintf(line + n, sizeof line - n, " %s %.0f/%llu,", dc_class_name[d], gt.pl_ms[l][d], gt.pl_n[l][d]);
                line[n - 1] = ';';
            }
            n += snprintf(line + n, sizeof line - n, " by stored attachments x area:");
            for (int c = 0; c < RG_CLASSES; c++)
                if (gt.ps_n[c]) n += snprintf(line + n, sizeof line - n, " %s %.0f/%llu;", rg_class_name[c], gt.ps_ms[c], gt.ps_n[c]);
            fprintf(stderr, "%s\n", line);
        }
        memset(gt.pl_ms, 0, sizeof gt.pl_ms); memset(gt.pl_n, 0, sizeof gt.pl_n);
        memset(gt.ps_ms, 0, sizeof gt.ps_ms); memset(gt.ps_n, 0, sizeof gt.ps_n);
        memset(gt.cont_ms, 0, sizeof gt.cont_ms); memset(gt.cont_gap_ms, 0, sizeof gt.cont_gap_ms);
        memset(gt.cont_n, 0, sizeof gt.cont_n); memset(gt.cont_draws, 0, sizeof gt.cont_draws); memset(gt.cont_gap_n, 0, sizeof gt.cont_gap_n);
        memset(gt.sz, 0, sizeof gt.sz);
        memset(gt.ms, 0, sizeof gt.ms); memset(gt.enc, 0, sizeof gt.enc); memset(gt.calls, 0, sizeof gt.calls);
        memset(gt.top_ms, 0, sizeof gt.top_ms); gt.submits = 0; gt.last_ns = now;
        memset(gt.gap_ms, 0, sizeof gt.gap_ms); memset(gt.gap_n, 0, sizeof gt.gap_n);
        gt.gap_none = 0; gt.gap_unsampled = 0; gt.gap_wild = 0; gt.max_n = 0; gt.full_cbs = 0; gt.untimed = 0;
        memset(gt.rg_prev_ms, 0, sizeof gt.rg_prev_ms); memset(gt.rg_prev_n, 0, sizeof gt.rg_prev_n);
        memset(gt.rg_load_ms, 0, sizeof gt.rg_load_ms); memset(gt.rg_load_n, 0, sizeof gt.rg_load_n);
        memset(gt.rg_rr_ms, 0, sizeof gt.rg_rr_ms); memset(gt.rg_rr_n, 0, sizeof gt.rg_rr_n);
        memset(gt.rg_prep_ms, 0, sizeof gt.rg_prep_ms); memset(gt.rg_prep_n, 0, sizeof gt.rg_prep_n);
        memset(gt.rg_first_ms, 0, sizeof gt.rg_first_ms); memset(gt.rg_first_n, 0, sizeof gt.rg_first_n);
        memset(gt.rg_mf_ms, 0, sizeof gt.rg_mf_ms); memset(gt.rg_mf_n, 0, sizeof gt.rg_mf_n);
    }
    os_unfair_lock_unlock(&gt_lock);
}

// VICTORY_METAL_MESH_PULL: every 5 s, from a completed handler: what the GPU counted in the ring's header since the
// last line (read as it stands), what the encoding counted, and with VICTORY_METAL_GPU_TIMES the GPU time of the
// kernels' encoders and of the passes with pulled draws.
static void pull_say(void)
{
    u64 now = now_ns(), last = atomic_load(&pull_said_ns);
    if (now - last < 5000000000ull || !atomic_compare_exchange_strong(&pull_said_ns, &last, now)) return;
    if (!last || !pull_head_buf) return; // the first window starts here
    uint32_t cur[PH_WORDS], d[PH_WORDS];
    memcpy(cur, pull_head_buf.contents, sizeof cur);
    os_unfair_lock_lock(&pull_lock);
    // (The most a pass took is the GPU's running maximum: taken and started again here.)
    ((uint32_t *)pull_head_buf.contents)[PH_PASS_MOST] = 0;
    for (int i = 0; i < PH_WORDS; i++) { d[i] = cur[i] - pull_seen[i]; pull_seen[i] = i == PH_PASS_MOST ? 0 : cur[i]; }
    double kms = pull_kernel_ms, pms = pull_pass_ms, vms = pull_pass_vms, fms = pull_pass_fms;
    u64 kn = pull_kernel_n, pn = pull_pass_n;
    pull_kernel_ms = pull_pass_ms = pull_pass_vms = pull_pass_fms = 0;
    pull_kernel_n = pull_pass_n = 0;
    os_unfair_lock_unlock(&pull_lock);
    u64 presents = atomic_exchange(&pull_presents, 0);
    double mib = (double)d[PH_UNITS] * 64.0 / 1048576.0;
    char line[1500];
    int n = snprintf(line, sizeof line, "victory_metal: mesh pull (5 s, %llu presents): pull draws %u, groups %u, overflows %u (draws left out: "
                     "their pass past the room of the %llu MiB scratch ring), draws with no group %u (and %llu direct ones left out when encoding); "
                     "scratch taken %.0f MiB (%.1f MiB a present), max MiB a pass %.1f, ring wraps %u; encoded: draw commands %llu in "
                     "%llu passes, %llu kernel encoders (%llu waited for an earlier pass's vertex stage; %llu compute pipelines set), "
                     "draws left out for want of the ring, argument or scratch room %llu",
                     presents, d[PH_DRAWS], d[PH_GROUPS], d[PH_OVERFLOWS], PULL_RING_BYTES >> 20, d[PH_EMPTY], atomic_exchange(&pull_none, 0), mib,
                     presents ? mib / (double)presents : 0.0, (double)cur[PH_PASS_MOST] / 1048576.0, d[PH_WRAPS],
                     atomic_exchange(&pull_cmds, 0), atomic_exchange(&pull_passes, 0), atomic_exchange(&pull_encs, 0),
                     atomic_exchange(&pull_waits, 0), atomic_exchange(&pull_psets, 0), atomic_exchange(&pull_unplaced, 0));
    if (n > (int)sizeof line - 1) n = (int)sizeof line - 1;
    if (gt_enabled())
        n += snprintf(line + n, sizeof line - n, "; gpu: kernels %.1f ms in %llu encoders, passes with pull draws %.1f ms in %llu (vertex stage %.1f "
                      "ms, fragment stage %.1f ms)", kms, kn, pms, pn, vms, fms);
    if (n > (int)sizeof line - 1) n = (int)sizeof line - 1;
    // The runs ended in the window (one still open is counted when it ends).
    n += snprintf(line + n, sizeof line - n, "; runs of pulled passes in a command buffer with no compute or copy of the title's between, by length (runs/passes):");
    for (int b = 0; b < PR_BUCKETS; b++) {
        if (n > (int)sizeof line - 1) n = (int)sizeof line - 1;
        n += snprintf(line + n, sizeof line - n, " %s %llu/%llu%s", pr_name[b], atomic_exchange(&pull_run_hist[b], 0),
                      atomic_exchange(&pull_run_passes[b], 0), b + 1 < PR_BUCKETS ? "," : "");
    }
    fprintf(stderr, "%s\n", line);
}
static void release_held(void);
static NTSTATUS submit(void *p)
{
    fast_cores();
    release_held();
    struct submit_args *a = p;
    @autoreleasepool {
        const u64 *w = (const u64 *)(uintptr_t)a->stream;
        // Encoded and committed under the submit lock, in one piece: fence
        // waits are ordered as encoded (see `present`).
        pthread_mutex_lock(&submit_lock);
        recover_queue_locked();
        // VICTORY_METAL_ERROR_DETAIL=1: the same buffer (no retained references) with its encoders' execution status
        // kept for `report_error`; `ed_n` numbers its encoders in the order they are opened.
        const int ed = error_detail();
        unsigned ed_n = 0;
        id<MTLCommandBuffer> commands;
        if (ed) {
            MTLCommandBufferDescriptor *cbd = [MTLCommandBufferDescriptor new];
            cbd.retainedReferences = NO;
            cbd.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
            commands = [queue commandBufferWithDescriptor:cbd];
        } else {
            commands = [queue commandBufferWithUnretainedReferences];
        }
        id<MTLCounterSampleBuffer> gt_sb = nil;
        int gt_q = 4; // samples an encoder in `gt_sb` (GT_AT)
        struct gt_rec gt_rec[GT_MAX];
        int gt_n = 0, gt_untimed = 0;
        struct gt_rec *gt_cur = NULL;
        if (gt_enabled()) {
            MTLCounterSampleBufferDescriptor *sd = [MTLCounterSampleBufferDescriptor new];
            sd.counterSet = gt_set;
            sd.storageMode = MTLStorageModeShared;
            sd.sampleCount = (NSUInteger)GT_AT(GT_MAX);
            gt_sb = [device newCounterSampleBufferWithDescriptor:sd error:nil];
            if (!gt_sb) {
                // No buffer of four samples an encoder now: this command buffer's takes two.
                static _Atomic int told;
                if (!atomic_exchange(&told, 1))
                    fprintf(stderr, "victory_metal: GPU timestamps: no sample buffer of %d samples for a command buffer; two an encoder there, "
                            "its render pass stages not split (counted in the \"render pass stages\" line)\n", 4 * GT_MAX);
                gt_q = 2;
                sd.sampleCount = (NSUInteger)GT_AT(GT_MAX);
                gt_sb = [device newCounterSampleBufferWithDescriptor:sd error:nil];
            }
        }
        id<MTLComputeCommandEncoder> compute = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        id<MTLRenderCommandEncoder> render = nil;
        u64 cur_cpipe = 0, cur_ch0 = 0, cur_ch1 = 0;
        int cur_ctlab = 0, cur_rtlab[4] = {0, 0, 0, 0};
        u64 cur_rpipe = 0, cur_rdstate = ~0ull, cur_rh[4][2] = {{0}};
        u64 cur_raster[7] = {0}, cur_blend[2] = {0}, cur_sref[2] = {0};
        int cur_has_raster = 0, cur_has_blend = 0, cur_has_sref = 0;
        int compute_dirty = 0, render_dirty = 0, rect_expanded_next = 0;
        int compute_conc = 0, want_conc = 0;
        // VICTORY_METAL_RR_FRAG_WAIT (`rr_frag_level`): the last encoder ended (0 none, 1 compute, 2 blit, 3 render)
        // and whether a barrier came since the last render pass began; a pass right after a pass, with no barrier
        // since the one before began (level 1) or with (2), waits for the fence only before its fragment stage, so its
        // vertex/object/mesh work overlaps. Level 3: `prep_gonly` whether the open compute encoder is a pass prep
        // encoder opened right after a render pass (it waits and updates `gfence` only), `after_gonly` whether the
        // last encoder ended was one (the pass after it waits for `gfence` before its geometry, `fence` before its
        // fragment stage); `g3` whether compute and blit encoders update `gfence` too.
        const int rr_frag_wait = rr_frag_level(), g3 = rr_frag_wait >= 3;
        int prep_gonly = 0, after_gonly = 0;
        int pull_pass = 0; // VICTORY_METAL_MESH_PULL: the open render pass has pulled draws (END_RENDER updates `pfence`)
        int pull_slot = 0; // and which of the two fences is that pass's (set with its kernels' encoder)
        // A command buffer that is not committed (a bad stream) leaves these as it found them.
        const u64 pull_seq_0 = pull_seq;
        const int pfence_armed_0[2] = { pfence_armed[0], pfence_armed[1] };
        // (Log only: a run of pulled passes ends with its command buffer.)
        pull_run_broken = 1;
        int last_enc = 0, bar_since_render = 1;
        int compute_cause = ENC_TITLE; // why the next COMPUTE would open an encoder (ENC_*)
        int sw_chain = 0; // VICTORY_METAL_SPLIT_FNV: the place of the next compute encoder in a chain, 0 in none
        u64 sw_root = 0;  // and the listed pipeline that began that chain (each place's `gt_rec.root`)
        // Serial compute encoders match D3DMetal (`[commands computeCommandEncoder]`)
        // and prevent races when a title dispatches back-to-back compute passes
        // on the same UAV without an intervening UAV barrier.
        // `VICTORY_METAL_SERIAL_COMPUTE=0` opts back into concurrent dispatch.
        static int serial_compute = -1;
        if (serial_compute < 0) {
            const char *v = getenv("VICTORY_METAL_SERIAL_COMPUTE");
            serial_compute = (!v || strcmp(v, "0") != 0);
            // Three switches act on serial encoders only (`serial_compute &&` at each of them below): with
            // VICTORY_METAL_SERIAL_COMPUTE=0 they change nothing, which is said once, with the ones this run sets
            // (tools/macos/forjavi-play.sh sets all three in its recommended profile).
            if (!serial_compute) {
                const char *pipes = getenv("VICTORY_METAL_CONCURRENT_PIPES"), *run = getenv("VICTORY_METAL_CONCURRENT_RUN");
                const char *no_bar = getenv("VICTORY_METAL_SERIAL_NO_BARRIER");
                const int pipes_set = pipes && pipes[0], run_set = run && atoi(run) > 0, no_bar_set = no_bar && strcmp(no_bar, "0") != 0;
                fprintf(stderr, "victory_metal: WARNING: VICTORY_METAL_SERIAL_COMPUTE=0: every compute encoder dispatches concurrently and "
                        "every barrier the title asks for inside one is sent. Switches that act on serial encoders only do nothing in "
                        "this run: VICTORY_METAL_CONCURRENT_PIPES (%s), VICTORY_METAL_CONCURRENT_RUN (%s), "
                        "VICTORY_METAL_SERIAL_NO_BARRIER (%s)\n",
                        pipes_set ? "set: its pipelines get no encoder of their own" : "not set",
                        run_set ? "set: no run of dispatches is told apart" : "not set",
                        no_bar_set ? "set: no barrier is left out" : "not set");
            }
        }
        static id<MTLDepthStencilState> default_depth = nil;
        if (!default_depth) {
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionAlways;
            dd.depthWriteEnabled = NO;
            default_depth = [device newDepthStencilStateWithDescriptor:dd];
        }
        u64 pass_w = 0, pass_h = 0;
        // VICTORY_METAL_ERROR_DETAIL=1: a compute encoder's label names why it was opened; ED_POST leaves a signpost
        // for a pipeline an encoder sets (a compute pipeline's FNV when it is known, as VICTORY_METAL_GPU_TIMES logs it).
        static const char *const ED_CAUSE[ENC_CAUSES] = { "title", "pass prep", "indirect split", "depth sync", "clear uav", "mesh pull" };
#define ED_POST(enc, what, handle) do { if (ed) { u64 ed_f = pf_find(handle); \
            [(enc) insertDebugSignpost:ed_f ? [NSString stringWithFormat:@"%s %#llx fnv %016llx", (what), (unsigned long long)(handle), (unsigned long long)ed_f] \
                                            : [NSString stringWithFormat:@"%s %#llx", (what), (unsigned long long)(handle)]]; } } while (0)
#define RESET_COMPUTE_CACHE() do { cur_cpipe = 0; cur_ch0 = 0; cur_ch1 = 0; cur_ctlab = 0; } while (0)
#define RESET_RENDER_CACHE() do { cur_rpipe = 0; cur_rdstate = ~0ull; memset(cur_rh, 0, sizeof(cur_rh)); memset(cur_rtlab, 0, sizeof(cur_rtlab)); cur_has_raster = 0; cur_has_blend = 0; cur_has_sref = 0; } while (0)
#define END_COMPUTE if (compute) { last_enc = 1; if (gt_cur && gt_cur->kind == 0 && gt_cur->chain) gt_cur->root = sw_root; \
            if (prep_gonly) { [compute updateFence:gfence]; after_gonly = 1; } \
            else { [compute updateFence:fence]; if (g3) [compute updateFence:gfence]; after_gonly = 0; } \
            prep_gonly = 0; [compute endEncoding]; compute = nil; compute_dirty = 0; compute_conc = 0; RESET_COMPUTE_CACHE(); }
#define END_BLIT if (blit) { last_enc = 2; after_gonly = 0; [blit updateFence:fence]; if (g3) [blit updateFence:gfence]; [blit endEncoding]; blit = nil; }
#define END_RENDER if (render) { last_enc = 3; after_gonly = 0; if (pull_pass) { [render updateFence:pfence[pull_slot] afterStages:MTLRenderStageVertex]; pfence_armed[pull_slot] = 1; pull_pass = 0; } [render updateFence:fence afterStages:ALL_RENDER]; [render endEncoding]; render = nil; render_dirty = 0; rect_expanded_next = 0; pass_w = 0; pass_h = 0; RESET_RENDER_CACHE(); }
#define COMPUTE if (compute && compute_conc != want_conc) { END_COMPUTE } \
        if (!compute) { END_BLIT END_RENDER compute_conc = want_conc; atomic_fetch_add(&enc_compute, 1); \
            atomic_fetch_add(&enc_cause[compute_cause], 1); \
            if (compute_cause != ENC_PASS_PREP && compute_cause != ENC_MESH_PULL) pull_run_broken = 1; \
            if (gt_sb && gt_n < GT_MAX) { \
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor]; \
                cpd.dispatchType = (serial_compute && !want_conc) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent; \
                cpd.sampleBufferAttachments[0].sampleBuffer = gt_sb; \
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = GT_AT(gt_n); \
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = GT_AT(gt_n) + 1; \
                compute = [commands computeCommandEncoderWithDescriptor:cpd]; \
                gt_cur = &gt_rec[gt_n++]; memset(gt_cur, 0, sizeof *gt_cur); gt_cur->cause = (uint32_t)compute_cause; \
            } else { \
                gt_cur = NULL; if (gt_sb) gt_untimed++; \
                compute = [commands computeCommandEncoderWithDispatchType:(serial_compute && !want_conc) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent]; \
            } \
            if (ed) compute.label = [NSString stringWithFormat:@"compute %u (%s%s)", ed_n++, ED_CAUSE[compute_cause < ENC_CAUSES ? compute_cause : 0], want_conc ? ", concurrent" : ""]; \
            if (g3 && (compute_cause == ENC_PASS_PREP || compute_cause == ENC_MESH_PULL) && last_enc == 3) { prep_gonly = 1; [compute waitForFence:gfence]; } \
            else [compute waitForFence:fence]; } \
        compute_cause = ENC_TITLE;
#define BLIT if (!blit) { END_COMPUTE END_RENDER atomic_fetch_add(&enc_blit, 1); sw_chain = 0; pull_run_broken = 1; \
            if (gt_sb && gt_n < GT_MAX) { \
                MTLBlitPassDescriptor *bpd = [MTLBlitPassDescriptor blitPassDescriptor]; \
                bpd.sampleBufferAttachments[0].sampleBuffer = gt_sb; \
                bpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = GT_AT(gt_n); \
                bpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = GT_AT(gt_n) + 1; \
                blit = [commands blitCommandEncoderWithDescriptor:bpd]; \
                gt_cur = &gt_rec[gt_n++]; memset(gt_cur, 0, sizeof *gt_cur); gt_cur->kind = 2; \
            } else { \
                gt_cur = NULL; if (gt_sb) gt_untimed++; \
                blit = [commands blitCommandEncoder]; \
            } \
            if (ed) blit.label = [NSString stringWithFormat:@"blit %u", ed_n++]; \
            [blit waitForFence:fence]; } \
        if (gt_cur && gt_cur->kind == 2) gt_cur->calls++;
        // Indirect commands + TLAB arguments: pre-size pooled scratch and TLAB
        // shared buffers in one pass so dispatches/draws use `setBufferOffset:`
        // instead of per-call `setBytes:`.
        u64 indirect = 0, dmesh = 0, pargs = 0, scratch_bytes = 16, tlab_bytes = 0;
        u64 rect_expands = 0, rect_scratch_bytes = 0;
        for (u64 i = 0; i < a->words;) {
            u64 h = w[i], k = h & 0xffff, l = (h >> 16) & 0xffff;
            if (l == 0) break;
            if (k == K_DISPATCH && l == 12) {
                tlab_bytes += (w[i + 5] + 15) & ~15ull;
            } else if (k == K_ARGS && l == 6) {
                tlab_bytes += (w[i + 3] + 15) & ~15ull;
            } else if (k == K_INDIRECT && l == 17) {
                indirect++;
                u64 rec_bytes = w[i + 1] >= 4 ? 32 : 20;
                scratch_bytes += ((w[i + 5] * rec_bytes + 15) & ~15ull) + sizeof(struct clamp_job);
                // A merged run's share per draw: its first group and arguments address, and the run's header,
                // grid end, merged arguments and job (a run has two draws or more).
                if (w[i + 1] == 3) scratch_bytes += 96;
                if (w[i + 1] == 2) tlab_bytes += (w[i + 13] + 15) & ~15ull;
            } else if (k == K_DRAW_MESH && l == 7) {
                // A merged run of direct draws: a draw's first group, and its share of the run's header and end.
                dmesh++;
                scratch_bytes += 64;
            } else if (k == K_MARGS && l == 10) {
                // The merged draw's arguments and the restored ones after it; its table rows.
                tlab_bytes += 2 * ((w[i + 3] + 15) & ~15ull);
                scratch_bytes += 4 * w[i + 7] + 16;
            } else if (k == K_PARGS && l == 12) {
                // A pulled draw's arguments; its record, groups and indexed draw (64 bytes) and its prep job.
                pargs++;
                tlab_bytes += (w[i + 2] + 15) & ~15ull;
                scratch_bytes += 112;
            } else if (k == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                rect_expands++;
                u64 out_b = w[i + 5] * 6ull * (w[i + 4] & 0xffffffffu);
                rect_scratch_bytes += (out_b + 15) & ~15ull;
            }
            i += l;
        }
        id<MTLBuffer> rect_scratch = rect_scratch_bytes > 0 ? rect_expand_scratch_buf(rect_scratch_bytes) : nil;
        u64 *rect_offs = rect_expands ? calloc(rect_expands, sizeof(u64)) : NULL;
        u64 rect_scratch_used = 0, rect_seen = 0, rect_prepped = 0;
        static u64 scratch_serial[32];
        static __strong id<MTLBuffer> scratch_buf[32];
        id<MTLBuffer> scratch = nil;
        int scratch_slot = -1;
        u64 *clamped_at = NULL, scratch_used = 16, indirect_seen = 0, dmesh_seen = 0;
        int32_t *dm_role = NULL; // per direct mesh draw: 0 not merged, r + 1 the head of merged run r, -1 a merged draw after it
        // VICTORY_METAL_MESH_PULL: the command buffer's pulled draws, and per indirect and per direct mesh draw
        // 0 (not pulled) or its place there + 1; whether the open pass has the ring's address as its vertex stage's
        // arguments; whether a K_PARGS came since the last mesh draw. (A direct draw of no group has place -1:
        // nothing to run or draw.)
        struct pull_draw *pull_draws = NULL;
        int32_t *pull_ind = NULL, *pull_dir = NULL;
        uint32_t *pull_next = NULL; // VICTORY_METAL_MESH_PULL_SORT: per pulled draw, the next one of its compute pipeline in its pass
        u64 pull_n = 0;
        int pull_vb = 0, pargs_pending = 0;
        // The mesh draws whose groups the GPU writes into the scratch (`mq_*`): where, and the threads of a group.
        const int mq_on = mesh_count_on();
        struct mq_job *mq = NULL;
        int mq_n = 0, mq_cap = 0;
#define MQ_ADD(at_off, what, thr) do { if (mq_on) { \
            if (mq_n == mq_cap) { int cap = mq_cap ? 2 * mq_cap : 256; struct mq_job *more = realloc(mq, (size_t)cap * sizeof *mq); if (more) { mq = more; mq_cap = cap; } } \
            if (mq_n < mq_cap) mq[mq_n++] = (struct mq_job){ (at_off), (uint32_t)(what), (uint32_t)(thr) }; } } while (0)
        // VICTORY_METAL_MESH_PULL: a pulled draw `pd` in the open pass, whose pipeline is its pull variant's: the
        // vertex stage's arguments are the ring's address (until a vertex pipeline's K_ARGS binds its own).
#define PULL_DRAW(pd) do { \
            if (!pull_vb) { \
                uint64_t ring_ = pull_ring_buf.gpuAddress; \
                [render setVertexBytes:&ring_ length:sizeof ring_ atIndex:2]; cur_rtlab[0] = 0; \
                [render useResource:pull_ring_buf usage:MTLResourceUsageRead stages:MTLRenderStageVertex]; \
                [render useResource:scratch usage:MTLResourceUsageRead stages:MTLRenderStageVertex]; \
                pull_vb = 1; \
            } \
            if (!pull_pass) { pull_pass = 1; atomic_fetch_add(&pull_passes, 1); } \
            [render drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32 indexBuffer:pull_ring_buf indexBufferOffset:0 \
                           indirectBuffer:scratch indirectBufferOffset:(pd)->out_off + 32]; \
            render_dirty = 1; atomic_fetch_add(&pull_cmds, 1); \
            if (gt_cur && gt_cur->kind == 1) gt_cur->pull++; \
        } while (0)
        struct gq_job *gq = NULL; // VICTORY_METAL_SPLIT_FNV: indirect dispatches whose groups are read back
        int gq_n = 0, gq_cap = 0;
        int32_t *merge_role = NULL; // per indirect: 0 not merged, r + 1 the head of merged run r, -1 a merged draw after it
        struct merge_run *merge_runs = NULL;
        u64 merge_runs_n = 0, merge_runs_cap = 0;
        const u64 *last_args[4] = {NULL, NULL, NULL, NULL}; // the last K_ARGS operands by stage, to restore after a merged draw
        const int direct_runs = dmesh >= 2 && merge_draws_on();
        u64 done_serial = (indirect || direct_runs || tlab_bytes) ? event.signaledValue : 0;
        if (indirect || direct_runs || pargs) {
            for (int i = 0; i < 32; i++) {
                if (scratch_buf[i] && scratch_serial[i] <= done_serial && scratch_buf[i].length >= scratch_bytes) {
                    scratch = scratch_buf[i];
                    scratch_slot = i;
                    break;
                }
            }
            if (!scratch) {
                u64 want = (scratch_bytes + 65535) & ~65535ull;
                scratch = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (scratch) {
                    for (int i = 0; i < 32; i++) {
                        if (!scratch_buf[i] || scratch_serial[i] <= done_serial) {
                            scratch_buf[i] = scratch;
                            scratch_slot = i;
                            break;
                        }
                    }
                }
            }
            if (scratch) memset(scratch.contents, 0, 16);
            if (indirect) clamped_at = calloc(indirect, sizeof(u64));
            if (indirect && merge_draws_on()) merge_role = calloc(indirect, sizeof(int32_t));
            if (direct_runs && scratch) dm_role = calloc(dmesh, sizeof(int32_t));
            if (pargs && scratch && pull_ring()) {
                pull_draws = calloc(pargs, sizeof *pull_draws);
                if (pull_draws && pull_sort() && pargs < 0xffffffffull) pull_next = calloc(pargs, sizeof(uint32_t));
                if (pull_draws && indirect) pull_ind = calloc(indirect, sizeof(int32_t));
                if (pull_draws && dmesh) pull_dir = calloc(dmesh, sizeof(int32_t));
            }
        }
        static u64 tlab_serial[32];
        static __strong id<MTLBuffer> tlab_buf[32];
        id<MTLBuffer> tlab = nil;
        uint8_t *tlab_ptr = NULL;
        u64 tlab_cap = 0, tlab_used = 0;
        int tlab_slot = -1;
        if (tlab_bytes) {
            for (int i = 0; i < 32; i++) {
                if (tlab_buf[i] && tlab_serial[i] <= done_serial && tlab_buf[i].length >= tlab_bytes) {
                    tlab = tlab_buf[i];
                    tlab_slot = i;
                    break;
                }
            }
            if (!tlab) {
                u64 want = (tlab_bytes + 262143) & ~262143ull;
                if (want < 1048576) want = 1048576;
                tlab = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (tlab) {
                    for (int i = 0; i < 32; i++) {
                        if (!tlab_buf[i] || tlab_serial[i] <= done_serial) {
                            tlab_buf[i] = tlab;
                            tlab_slot = i;
                            break;
                        }
                    }
                }
            }
            if (tlab) {
                tlab_ptr = (uint8_t *)tlab.contents;
                tlab_cap = tlab.length;
            }
        }
        u64 at = 0;
        int ok = 1;
        u64 cur_begin[52], prev_begin[52];
        int have_cur = 0, adj = 0;
        // VICTORY_METAL_MERGE_PASSES: its level; whether the K_END_PASS before left its pass open for the next
        // K_PASS to continue; whether the open encoder has a viewport, a scissor set.
        const int mp_level = merge_passes_level();
        int mp_next = 0, mp_vp = 0, mp_sc = 0;
        // The open pass's run of direct mesh draws and its pipelines (`dm_*`, `pp_*`; past 64 different pipelines
        // every further one counts as new).
        int dmr_prev = 0, dmr_args_only = 0, dmr_len = 0, pp_n = 0, pp_sets_here = 0, pp_returns_here = 0;
        u64 dmr_pipe = 0, dmr_breaker = 0, pp_seen[64];
        while (at < a->words) {
            u64 header = w[at];
            u64 kind = header & 0xffff, len = (header >> 16) & 0xffff;
            if (len == 0 || at + len > a->words) { ok = 0; break; }
            const u64 *o = w + at + 1;
            if (kind != K_PASS && kind != K_END_PASS) { if (adj && kind == K_BARRIER) atomic_fetch_add(&bp_bar, 1); adj = 0; }
            if (!bpx_open && kind != K_PASS && kind != K_END_PASS)
                bpx_between |= kind == K_BARRIER ? 1u
                             : kind == K_DISPATCH || kind == K_SYNC_DEPTH || kind == K_AMBIENT || kind == K_CLEAR_UAV
                               || (kind == K_INDIRECT && len == 17 && o[0] == 2) ? 2u
                             : kind == K_COPY || kind == K_FILL || kind == K_UPLOAD || kind == K_DOWNLOAD || kind == K_COPY_TEXTURE ? 4u : 8u;
            if (gt_cur && gt_cur->kind == 1 && render
                && (kind == K_DRAW || kind == K_DRAW_INDEXED || kind == K_DRAW_MESH || kind == K_DRAW_GEOMETRY))
                gt_cur->calls++;
            if (gt_sb && render) {
                // Direct mesh draws' runs and the pass's pipelines (`dm_*`, `pp_*`), before the command runs:
                // `cur_rpipe` is still the pipeline before a K_RENDER_PIPELINE here.
                if (kind == K_DRAW_MESH) {
                    atomic_fetch_add(&dm_draws, 1);
                    if (dmr_prev && dmr_args_only && dmr_pipe == cur_rpipe) dmr_len++;
                    else {
                        if (dmr_prev) {
                            atomic_fetch_add(&dm_break[dmr_breaker < 32 ? dmr_breaker : 31], 1);
                            if (dmr_pipe == cur_rpipe) atomic_fetch_add(&dm_same_pipe, 1);
                            if (dmr_len == 1) atomic_fetch_add(&dm_single, 1);
                        }
                        atomic_fetch_add(&dm_runs, 1);
                        dmr_len = 1;
                    }
                    dmr_prev = 1; dmr_args_only = 1; dmr_pipe = cur_rpipe; dmr_breaker = 0;
                } else if (kind != K_ARGS && kind != K_MARGS && kind != K_END_PASS && kind != K_PASS) {
                    if (dmr_args_only) dmr_breaker = kind;
                    dmr_args_only = 0;
                }
                if (kind == K_RENDER_PIPELINE && len == 3 && o[0] != cur_rpipe) {
                    int seen = 0;
                    for (int q = 0; q < pp_n; q++) if (pp_seen[q] == o[0]) { seen = 1; break; }
                    pp_sets_here++;
                    if (seen) pp_returns_here++;
                    else { if (pp_n < 64) pp_seen[pp_n] = o[0]; pp_n++; }
                }
                if (kind == K_END_PASS || kind == K_PASS) { // (a pass also ends where the next begins)
                    if (dmr_prev && dmr_len == 1) atomic_fetch_add(&dm_single, 1);
                    dmr_prev = 0; dmr_len = 0;
                    if (pp_n) {
                        atomic_fetch_add(&pp_passes, 1); atomic_fetch_add(&pp_sets, (u64)pp_sets_here);
                        atomic_fetch_add(&pp_distinct, (u64)pp_n); atomic_fetch_add(&pp_returns, (u64)pp_returns_here);
                        atomic_fetch_add(&pp_hist[pp_n == 1 ? 0 : pp_n < 4 ? 1 : pp_n < 8 ? 2 : pp_n < 16 ? 3 : 4], 1);
                        int z = -1;
                        for (int q = 0; q < PPZ; q++) if (pp_sz[q].passes && pp_sz[q].w == (uint32_t)pass_w && pp_sz[q].h == (uint32_t)pass_h) { z = q; break; }
                        if (z < 0) for (int q = 0; q < PPZ; q++) if (!pp_sz[q].passes) { z = q; pp_sz[q].w = (uint32_t)pass_w; pp_sz[q].h = (uint32_t)pass_h; break; }
                        if (z >= 0) { pp_sz[z].passes++; pp_sz[z].sets += (u64)pp_sets_here; pp_sz[z].distinct += (u64)pp_n; pp_sz[z].returns += (u64)pp_returns_here; }
                    }
                    pp_n = 0; pp_sets_here = 0; pp_returns_here = 0;
                }
            }
            if (gt_cur && gt_cur->kind == 1 && render) {
                // A draw command's kind, before it runs: indirect draws by kind (0 and 1 vertex, 3 mesh, 4 and 5
                // the geometry emulation; a merged run's head draws mesh, the draws after it nothing).
                int dk = DK_NONE;
                if (kind == K_DRAW || kind == K_DRAW_INDEXED) dk = DK_VERTEX;
                else if (kind == K_DRAW_MESH && pull_dir && dmesh_seen < dmesh && pull_dir[dmesh_seen] > 0) dk = DK_PULL;
                else if (kind == K_INDIRECT && len == 17 && pull_ind && indirect_seen < indirect && pull_ind[indirect_seen] > 0) dk = DK_PULL;
                else if (kind == K_DRAW_MESH && dm_role && dmesh_seen < dmesh && dm_role[dmesh_seen] < 0) dk = DK_NONE;
                else if (kind == K_DRAW_MESH || kind == K_DRAW_GEOMETRY) dk = DK_MESH;
                else if (kind == K_INDIRECT && len == 17 && o[0] != 2 && o[4]) {
                    int32_t role = merge_role && indirect_seen < indirect ? merge_role[indirect_seen] : 0;
                    dk = role < 0 ? DK_NONE : role > 0 || o[0] >= 3 ? DK_MESH_INDIRECT : DK_VERTEX_INDIRECT;
                }
                if (dk != DK_NONE) {
                    gt_cur->dcmds++;
                    if (gt_cur->first == DK_NONE) gt_cur->first = (uint32_t)dk;
                    if (dk == DK_VERTEX || dk == DK_VERTEX_INDIRECT || dk == DK_PULL) gt_cur->vtx = 1;
                    else if (!gt_cur->vtx) gt_cur->mesh_first++;
                }
            }
            switch (kind) {
            case K_INDIRECT: {
                if (len != 17) { ok = 0; break; }
                u64 k = indirect_seen++, records = o[4];
                if (!records) break;
                u64 off = ~0ull;
                if (o[0] == 2) {
                    COMPUTE
                    // VICTORY_METAL_INDIRECT_NO_CLAMP=1: straight from the title's records.
                    const int direct = indirect_direct(o);
                    if (direct) {
                        off = 0;
                    } else if (clamped_at && clamped_at[k]) {
                        off = clamped_at[k];
                    } else if (scratch && clamped_at) {
                        // Batch all consecutive kind-2 K_INDIRECTs up to the next barrier/non-compute command.
                        u64 n_jobs = 0;
                        for (u64 si = at, sk = k; si < a->words;) {
                            u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                            if (sl == 0) break;
                            if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                if (!clamped_at[sk] && w[si + 5] && w[si + 2] && !indirect_direct(w + si + 1)) n_jobs++;
                                sk++;
                            } else if (skind != K_DISPATCH) {
                                break;
                            }
                            si += sl;
                        }
                        if (n_jobs > 0) {
                            u64 jobs_off = scratch_used;
                            scratch_used += n_jobs * sizeof(struct clamp_job);
                            struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                            u64 ji = 0;
                            for (u64 si = at, sk = k; si < a->words && ji < n_jobs;) {
                                u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                                if (sl == 0) break;
                                if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                    const u64 *co = w + si + 1;
                                    if (!clamped_at[sk] && co[4] && co[1] && !indirect_direct(co)) {
                                        u64 out_off = scratch_used;
                                        scratch_used += (co[4] * 20 + 15) & ~15ull;
                                        __unsafe_unretained id<MTLBuffer> inb = OBJ(co[1]);
                                        __unsafe_unretained id<MTLBuffer> cntb = co[5] ? OBJ(co[5]) : nil;
                                        jobs[ji++] = (struct clamp_job){
                                            .in_gpu = inb.gpuAddress + co[2],
                                            .count_gpu = cntb ? (cntb.gpuAddress + co[6]) : 0,
                                            .out_off = (uint32_t)out_off,
                                            .kind = 2,
                                            .stride = (uint32_t)co[3],
                                            .records = (uint32_t)co[4],
                                            .counted = co[5] != 0,
                                            .widest = (uint32_t)co[7],
                                            .vertices = 0,
                                            ._pad = 0,
                                        };
                                        clamped_at[sk] = out_off;
                                    }
                                    sk++;
                                } else if (skind != K_DISPATCH) {
                                    break;
                                }
                                si += sl;
                            }
                            if (compute_dirty) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                compute_dirty = 0;
                                atomic_fetch_add(&ic_n[IC_BAR_BEFORE], 1);
                            }
                            dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                            atomic_fetch_add(&ic_n[IC_RUNS], 1);
                            atomic_fetch_add(&ic_n[IC_JOBS], ji);
                            // End and restart the compute encoder so the indirect command
                            // processor waits on the MTLFence before reading clamped args
                            // from `scratch` (`MTLBarrierScopeBuffers` only orders shader
                            // buffer reads, not indirect dispatch fetches).
                            // VICTORY_METAL_CLAMP_NO_SPLIT=1 keeps the encoder and puts a buffer
                            // memory barrier there instead, a probe of whether the barrier orders
                            // the fetch too (metal::tests' clamped_indirect_dispatches_read_this_
                            // submits_records); the clamp's bindings are dropped from the cache.
                            static int no_split = -1;
                            if (no_split < 0) { const char *e = getenv("VICTORY_METAL_CLAMP_NO_SPLIT"); no_split = e && strcmp(e, "0") != 0; }
                            if (no_split) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                RESET_COMPUTE_CACHE();
                                atomic_fetch_add(&ic_n[IC_BAR_AFTER], 1);
                            } else {
                                atomic_fetch_add(&ic_n[IC_SPLITS], 1);
                                // In a chain, an encoder holding only this clamp is a place of its own.
                                if (sw_chain && gt_cur && gt_cur->kind == 0 && !gt_cur->calls && !gt_cur->ind && !gt_cur->chain) {
                                    gt_cur->chain = (uint32_t)sw_chain; gt_cur->how = 2;
                                    sw_chain = sw_chain < SW_MAX ? sw_chain + 1 : 0;
                                }
                                END_COMPUTE
                                compute_cause = ENC_INDIRECT_SPLIT;
                                COMPUTE
                            }
                        }
                        off = clamped_at[k] ? clamped_at[k] : ~0ull;
                    }
                    if (off == ~0ull) break;
                    // VICTORY_METAL_SPLIT_FNV: as for a dispatch (K_DISPATCH); ending the encoder here also orders
                    // the clamp before the indirect fetch, as the split does.
                    if (split_n && !sw_chain && gt_cur && gt_cur->kind == 0 && split_pipe(o[8])) {
                        sw_root = o[8];
                        if (gt_cur->calls || gt_cur->ind) {
                            gt_cur->chain = 1; gt_cur->how = 3;
                            END_COMPUTE
                            COMPUTE
                            sw_chain = 2;
                        } else sw_chain = 1;
                    }
                    if (gt_cur && gt_cur->kind == 0) {
                        if (!gt_cur->ipipe) gt_cur->ipipe = o[8];
                        if (sw_chain && !gt_cur->chain && !gt_cur->calls && !gt_cur->ind) {
                            gt_cur->chain = (uint32_t)sw_chain; gt_cur->how = 1; gt_cur->pipe = o[8];
                            gt_cur->tx = (uint32_t)o[13]; gt_cur->ty = (uint32_t)o[14]; gt_cur->tz = (uint32_t)o[15];
                        }
                        gt_cur->ind += (uint32_t)records;
                        if (split_n && scratch && !direct) {
                            if (gq_n == gq_cap) {
                                int cap = gq_cap ? 2 * gq_cap : 64;
                                struct gq_job *more = realloc(gq, (size_t)cap * sizeof *gq);
                                if (more) { gq = more; gq_cap = cap; }
                            }
                            if (gq_n < gq_cap) gq[gq_n++] = (struct gq_job){ (int)(gt_cur - gt_rec), (uint32_t)records, off };
                        }
                    }
                    if (cur_cpipe != o[8]) { [compute setComputePipelineState:OBJ(o[8])]; cur_cpipe = o[8]; ED_POST(compute, "indirect dispatch", o[8]); }
                    if (o[9] && cur_ch0 != o[9]) { [compute setBuffer:OBJ(o[9]) offset:0 atIndex:0]; cur_ch0 = o[9]; }
                    if (o[10] && cur_ch1 != o[10]) { [compute setBuffer:OBJ(o[10]) offset:0 atIndex:1]; cur_ch1 = o[10]; }
                    if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                        u64 toff = tlab_used;
                        memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                        tlab_used += (o[12] + 15) & ~15ull;
                        if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                        else [compute setBufferOffset:toff atIndex:2];
                    } else {
                        [compute setBytes:(const void *)(uintptr_t)o[11] length:o[12] atIndex:2];
                        cur_ctlab = 0;
                    }
                    if (direct) {
                        // Each record's first three words are its groups, where the title wrote them.
                        __unsafe_unretained id<MTLBuffer> records_buffer = OBJ(o[1]);
                        for (u64 r = 0; r < records; r++)
                            [compute dispatchThreadgroupsWithIndirectBuffer:records_buffer indirectBufferOffset:o[2] + o[3] * r
                                                     threadsPerThreadgroup:MTLSizeMake(o[13], o[14], o[15])];
                        atomic_fetch_add(&ic_n[IC_DIRECT], 1);
                        atomic_fetch_add(&ic_n[IC_DIRECT_RECORDS], records);
                    } else {
                        for (u64 r = 0; r < records; r++)
                            [compute dispatchThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:off + 20 * r
                                                     threadsPerThreadgroup:MTLSizeMake(o[13], o[14], o[15])];
                        atomic_fetch_add(&ic_n[IC_CLAMPED], 1);
                        atomic_fetch_add(&ic_n[IC_CLAMPED_RECORDS], records);
                    }
                    compute_dirty = 3;
                    if (sw_chain) { END_COMPUTE sw_chain = sw_chain < SW_MAX ? sw_chain + 1 : 0; }
                    break;
                }
                if (!render) { ok = 0; break; }
                {
                    // VICTORY_METAL_MESH_PULL: a pulled draw's kernel ran before the pass. One recorded as pulled but
                    // not taken (no ring, no room) draws nothing: the pipeline set is no mesh pipeline.
                    const int was_pulled = pargs_pending;
                    pargs_pending = 0;
                    if (pull_ind && pull_ind[k]) {
                        PULL_DRAW(&pull_draws[pull_ind[k] - 1]);
                        if (o[0] == 3 && merge_role) atomic_fetch_add(&merge_n[MERGE_OUT], 1);
                        rect_expanded_next = 0;
                        break;
                    }
                    if (was_pulled) { atomic_fetch_add(&pull_unplaced, 1); rect_expanded_next = 0; break; }
                }
                if (merge_role && merge_role[k] < 0) break; // drawn by its run's merged draw
                if (merge_role && merge_role[k] > 0) {
                    struct merge_run *mr = &merge_runs[merge_role[k] - 1];
                    u64 table = scratch.gpuAddress + mr->table_off;
                    for (int st = 1; st <= 2; st++) {
                        const u64 *m = mr->margs[st];
                        if (m) merge_bind(render, st, tlab, tlab_ptr, &tlab_used, tlab_cap, cur_rtlab, cur_rh,
                                          (const void *)(uintptr_t)m[1], m[2], m[3], m[4], m[7], table);
                    }
                    [render useResource:scratch usage:MTLResourceUsageRead stages:MTLRenderStageMesh | MTLRenderStageFragment];
                    [render setRenderPipelineState:OBJ(mr->pipeline)];
                    [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:mr->args_off
                                       threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                                         threadsPerMeshThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                    MQ_ADD(mr->args_off, MQ_MERGED, o[8] * o[9] * o[10]);
                    // Back to the title's pipeline and the last draw's arguments, for what follows.
                    if (cur_rpipe) [render setRenderPipelineState:OBJ(cur_rpipe)];
                    for (int st = 1; st <= 2; st++) {
                        const u64 *la = last_args[st];
                        if (la) merge_bind(render, st, tlab, tlab_ptr, &tlab_used, tlab_cap, cur_rtlab, cur_rh,
                                           (const void *)(uintptr_t)la[1], la[2], la[3], la[4], ~0ull, 0);
                    }
                    render_dirty = 1;
                    atomic_fetch_add(&merge_n[MERGE_OUT], 1);
                    rect_expanded_next = 0;
                    break;
                }
                if (o[0] == 3 && merge_role) atomic_fetch_add(&merge_n[MERGE_OUT], 1);
                off = clamped_at ? clamped_at[k] : 0;
                if (!off || off == ~0ull) break;
                render_dirty = 1;
                if (o[0] == 4 || o[0] == 5) {
                    uint32_t vertices = (uint32_t)o[8], prims = (uint32_t)o[9];
                    if (!vertices || !prims) break;
                    struct draw_info info = {
                        .index_type = (uint16_t)(o[0] == 5 ? o[11] : 0), .topology = 3,
                        .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                        .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[10] ? o[10] : 1),
                        .index_buffer = o[0] == 5 ? o[12] : 0,
                    };
                    [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                    [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                    for (u64 r = 0; r < records; r++) {
                        u64 rec = off + 32 * r;
                        [render setObjectBuffer:scratch offset:rec atIndex:4];
                        [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec + 20
                                           threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                                             threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                        MQ_ADD(rec + 20, MQ_GEOMETRY, prims);
                    }
                    break;
                }
                for (u64 r = 0; r < records; r++) {
                    u64 rec = off + 20 * r;
                    if (o[0] == 0 || (o[0] == 1 && rect_expanded_next))
                        [render drawPrimitives:(MTLPrimitiveType)o[8] indirectBuffer:scratch indirectBufferOffset:rec];
                    else if (o[0] == 1)
                        [render drawIndexedPrimitives:(MTLPrimitiveType)o[8] indexType:o[9] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                          indexBuffer:OBJ(o[10]) indexBufferOffset:o[11] indirectBuffer:scratch indirectBufferOffset:rec];
                    else {
                        [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec
                                           threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                                             threadsPerMeshThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                        MQ_ADD(rec, MQ_INDIRECT, o[8] * o[9] * o[10]);
                    }
                }
                rect_expanded_next = 0;
                break;
            }
            case K_DISPATCH:
                if (len != 12) { ok = 0; break; }
                atomic_fetch_add(&disp_n, 1);
                want_conc = serial_compute && conc_n && conc_pipe(o[0]);
                // VICTORY_METAL_CONCURRENT_RUN=<n>: a run of n or more dispatches (with barriers between, which are kept) that
                // would start a compute encoder goes to a concurrent one; shorter runs stay serial.
                static int run_min = -1;
                if (run_min < 0) { const char *e = getenv("VICTORY_METAL_CONCURRENT_RUN"); run_min = e ? atoi(e) : 0; }
                if (run_min > 0 && serial_compute && !want_conc) {
                    if (compute) want_conc = compute_conc;
                    else {
                        int nd = 0;
                        for (u64 j = at; j < a->words && nd < run_min; ) {
                            u64 hk = w[j] & 0xffff, hl = (w[j] >> 16) & 0xffff;
                            if (!hl) break;
                            if (hk == K_DISPATCH) nd++; else if (hk != K_BARRIER) break;
                            j += hl;
                        }
                        want_conc = nd >= run_min;
                    }
                }
                COMPUTE
                // VICTORY_METAL_SPLIT_FNV: a dispatch of a listed pipeline outside a chain starts one in an encoder
                // of its own. An encoder already holding work (indirect dispatches, as every encoder after a
                // clamp's split begins; or other dispatches) ends first, and that work is the chain's place 1.
                if (split_n && !sw_chain && gt_cur && gt_cur->kind == 0 && compute && split_pipe(o[0])) {
                    sw_root = o[0];
                    if (gt_cur->calls || gt_cur->ind) {
                        gt_cur->chain = 1; gt_cur->how = 3;
                        END_COMPUTE
                        COMPUTE
                        sw_chain = 2;
                    } else sw_chain = 1;
                }
                want_conc = 0;
                if (gt_cur && gt_cur->kind == 0 && compute) gt_cur->groups += o[5] * o[6] * o[7];
                if (gt_cur && gt_cur->kind == 0 && compute && gt_cur->calls++ == 0) {
                    gt_cur->gx = (uint32_t)o[5]; gt_cur->gy = (uint32_t)o[6]; gt_cur->gz = (uint32_t)o[7]; gt_cur->pipe = o[0];
                    gt_cur->tx = (uint32_t)o[8]; gt_cur->ty = (uint32_t)o[9]; gt_cur->tz = (uint32_t)o[10];
                    if (sw_chain) gt_cur->chain = (uint32_t)sw_chain;
                }
                if (cur_cpipe != o[0]) { [compute setComputePipelineState:OBJ(o[0])]; cur_cpipe = o[0]; ED_POST(compute, "dispatch", o[0]); }
                if (o[1] && cur_ch0 != o[1]) { [compute setBuffer:OBJ(o[1]) offset:0 atIndex:0]; cur_ch0 = o[1]; }
                if (o[2] && cur_ch1 != o[2]) { [compute setBuffer:OBJ(o[2]) offset:0 atIndex:1]; cur_ch1 = o[2]; }
                if (tlab_ptr && o[4] && tlab_used + o[4] <= tlab_cap) {
                    u64 toff = tlab_used;
                    memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[3], o[4]);
                    tlab_used += (o[4] + 15) & ~15ull;
                    if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                    else [compute setBufferOffset:toff atIndex:2];
                } else {
                    [compute setBytes:(const void *)(uintptr_t)o[3] length:o[4] atIndex:2];
                    cur_ctlab = 0;
                }
                [compute dispatchThreadgroups:MTLSizeMake(o[5], o[6], o[7])
                        threadsPerThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                compute_dirty = 3;
                if (sw_chain) { END_COMPUTE sw_chain = sw_chain < SW_MAX ? sw_chain + 1 : 0; }
                break;
            case K_BARRIER: {
                // Inside a compute encoder or a render pass, a memory barrier;
                // skip redundant barriers with no intervening work (new encoders
                // already synchronized via `waitForFence:`).
                // With hints (K_BARRIER_*; a header without them and without operands is as before): of one scope,
                // none in a compute encoder or none in a render pass, before the fragment stage alone; with
                // operands, for those textures alone. `compute_dirty` holds what is written and not yet behind a
                // barrier: 1 buffers, 2 textures (every write sets both; a barrier of one scope clears its own,
                // one for resources clears neither).
                if (len > 9) { ok = 0; break; }
                const int b_scope = (header & K_BARRIER_TEXTURES) ? 2 : (header & K_BARRIER_BUFFERS) ? 1 : 3;
                u64 b_res = len - 1;
                __unsafe_unretained id<MTLResource> bres[8];
                for (u64 q = 0; q < b_res; q++) {
                    __unsafe_unretained id obj = TOBJ(o[q]);
                    if (!obj) { b_res = 0; break; } // (then a barrier of its scope)
                    bres[q] = obj;
                }
                bar_since_render = 1;
                if (compute && compute_dirty) {
                    // A serial encoder already runs each dispatch after the one before it, memory effects included,
                    // so VICTORY_METAL_SERIAL_NO_BARRIER=1 leaves the extra memory barrier out there (a concurrent
                    // encoder, for VICTORY_METAL_CONCURRENT_PIPES, keeps it).
                    static int no_bar = -1;
                    if (no_bar < 0) { const char *e = getenv("VICTORY_METAL_SERIAL_NO_BARRIER"); no_bar = e && strcmp(e, "0") != 0; }
                    if (no_bar && serial_compute && !compute_conc) { atomic_fetch_add(&bar_skipped, 1); compute_dirty = 0; }
                    else if (header & K_BARRIER_NO_COMPUTE) atomic_fetch_add(&bar_no_compute, 1);
                    else if (b_res) {
                        [compute memoryBarrierWithResources:bres count:(NSUInteger)b_res];
                        atomic_fetch_add(&bar_sent, 1);
                        atomic_fetch_add(&bar_res, 1);
                    } else {
                        const int eff = compute_dirty & b_scope;
                        if (eff) {
                            [compute memoryBarrierWithScope:((eff & 1) ? MTLBarrierScopeBuffers : 0) | ((eff & 2) ? MTLBarrierScopeTextures : 0)];
                            atomic_fetch_add(&bar_sent, 1);
                            if (eff != 3) atomic_fetch_add(&bar_narrow, 1);
                            compute_dirty &= ~eff;
                        } else atomic_fetch_add(&bar_no_compute, 1);
                    }
                }
                if (render && render_dirty) {
                    const MTLRenderStages before = (header & K_BARRIER_FRAGMENT) ? MTLRenderStageFragment : ALL_RENDER;
                    if (header & K_BARRIER_NO_RENDER) atomic_fetch_add(&bar_no_render, 1);
                    else if (b_res)
                        [render memoryBarrierWithResources:bres count:(NSUInteger)b_res afterStages:ALL_RENDER beforeStages:before];
                    else {
                        [render memoryBarrierWithScope:b_scope == 2 ? MTLBarrierScopeTextures : b_scope == 1 ? MTLBarrierScopeBuffers
                                                       : (MTLBarrierScopeBuffers | MTLBarrierScopeTextures)
                                           afterStages:ALL_RENDER
                                          beforeStages:before];
                        // (Only a whole barrier leaves nothing unsynced.)
                        if (b_scope == 3 && before == ALL_RENDER) render_dirty = 0;
                    }
                }
                END_BLIT
                break;
            }
            case K_COPY:
                atomic_fetch_add(&cmd_copy, 1);
                if (len != 6) { ok = 0; break; }
                BLIT
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] toBuffer:OBJ(o[2]) destinationOffset:o[3] size:o[4]];
                break;
            case K_FILL:
                atomic_fetch_add(&cmd_fill, 1);
                if (len != 5) { ok = 0; break; }
                BLIT
                [blit fillBuffer:OBJ(o[0]) range:NSMakeRange(o[1], o[2]) value:(uint8_t)o[3]];
                break;
            case K_PASS: {
                sw_chain = 0; // a render pass ends a VICTORY_METAL_SPLIT_FNV chain
                if (len >= 53) {
                    atomic_fetch_add(&bp_passes, 1);
                    if (adj) {
                        atomic_fetch_add(&bp_pairs, 1);
                        int same = 1, clear = 0;
                        for (int q = 0; q < 8; q++) {
                            if (o[5 * q] != prev_begin[5 * q] || o[5 * q + 1] != prev_begin[5 * q + 1]) same = 0;
                            if (o[5 * q] && (o[5 * q + 2] & 0xff) % 3 == 1) clear = 1;
                        }
                        if (o[40] != prev_begin[40] || o[41] != prev_begin[41] || o[44] != prev_begin[44] || o[45] != prev_begin[45]) same = 0;
                        if (o[48] != prev_begin[48] || o[49] != prev_begin[49] || o[50] != prev_begin[50] || o[51] != prev_begin[51]) same = 0;
                        if (o[40] && (o[42] & 0xff) % 3 == 1) clear = 1;
                        if (o[44] && (o[46] & 0xff) % 3 == 1) clear = 1;
                        if (same) { atomic_fetch_add(&bp_same, 1); if (!clear) atomic_fetch_add(&bp_merge, 1); }
                    }
                    memcpy(cur_begin, o, 52 * sizeof(u64)); have_cur = 1; adj = 0;
                }
                // The pass against the one before it, whatever lay between (`bpx_*`).
                int bpx_cont = 0;
                if (len >= 53) {
                    if (bpx_have) {
                        const unsigned bw = bpx_between;
                        const int b = bw == 0 ? BPB_NONE : bw == 1 ? BPB_BARRIER : (bw & ~1u) == 2 ? BPB_COMPUTE
                                    : (bw & ~1u) == 4 ? BPB_BLIT : BPB_MIXED;
                        int clear = 0, clear2 = 0;
                        const int same = bpx_same_targets(o, bpx_prev, &clear);
                        atomic_fetch_add(&bpx_pairs[b], 1);
                        if (same) { atomic_fetch_add(&bpx_same[b], 1); if (!clear) atomic_fetch_add(&bpx_merge[b], 1); }
                        bpx_cont = same && !clear && b <= BPB_BARRIER;
                        if (!same && bpx_have2 && bpx_same_targets(o, bpx_prev2, &clear2)) atomic_fetch_add(&bpx_aba, 1);
                    }
                    memcpy(bpx_prev2, bpx_prev, sizeof bpx_prev2); bpx_have2 = bpx_have;
                    memcpy(bpx_prev, o, sizeof bpx_prev); bpx_have = 1;
                    bpx_between = 0; bpx_open = 1;
                }
                if (len != 53) { ok = 0; break; }
                // VICTORY_METAL_MERGE_PASSES: the pass continues the open one (`mp_continues` at its K_END_PASS):
                // the encoder stays. Nothing below opens a compute encoder for such a pass (it has no indirect
                // draw, no pulled draw and no rectangle expansion); its runs of direct mesh draws are still found.
                const int mp_join = mp_next && render != nil;
                mp_next = 0;
                if (!mp_join) {
                END_BLIT
                END_RENDER
                }
                // VICTORY_MERGE_DRAWS: the pass's runs of indirect mesh draws to merge, their tables and jobs.
                u64 merge_jobs_off = 0, merge_jobs = 0;
                u64 prep_jobs = 0; // the pass's clamp, merge and rectangle jobs, for VICTORY_METAL_GPU_TIMES
                if (merge_role && clamped_at && scratch && merge_runs_pipeline()) {
                    u64 run_k[MERGE_MAX_RUN];
                    const u64 *run_m[MERGE_MAX_RUN][4];
                    const u64 *run_c[MERGE_MAX_RUN];
                    u64 run_n = 0;
                    const u64 *pend[4] = {NULL, NULL, NULL, NULL}; // K_MARGS since the last indirect draw
                    int args_only = 0;
                    u64 breaker = 0; // the first command other than arguments since the last indirect draw
                    struct merge_job jobs_here[512];
                    u64 jobs_n = 0;
                    // Ends the run collected so far: two draws or more become a merged run.
                    #define MERGE_CLOSE() do { \
                        if (run_n >= 2 && jobs_n < 512) { \
                            const u64 *mm = run_m[0][2], *mf = run_m[0][1]; \
                            u64 sm = mm[6], sp = mf ? mf[6] : 0; \
                            u64 rows_m = (8 + run_n + 1 + 3) & ~3ull, rows_p = rows_m + run_n * sm; \
                            u64 words = rows_p + run_n * sp; \
                            u64 t_off = (scratch_used + 15) & ~15ull; \
                            u64 a_off = (t_off + 4 * words + 15) & ~15ull; \
                            u64 g_off = (a_off + 8 * run_n + 15) & ~15ull; \
                            if (g_off + 16 <= scratch.length) { \
                                scratch_used = g_off + 16; \
                                uint32_t *t = (uint32_t *)((uint8_t *)scratch.contents + t_off); \
                                uint64_t *ad = (uint64_t *)((uint8_t *)scratch.contents + a_off); \
                                memset(t, 0, 32); \
                                t[0] = (uint32_t)run_n; t[1] = (uint32_t)sm; t[2] = (uint32_t)rows_m; t[3] = (uint32_t)sp; t[4] = (uint32_t)rows_p; \
                                for (u64 d = 0; d < run_n; d++) { \
                                    const uint8_t *bm = (const uint8_t *)(uintptr_t)run_m[d][2][1]; \
                                    memcpy(t + rows_m + d * sm, bm + run_m[d][2][5], 4 * sm); \
                                    if (sp) { \
                                        const uint8_t *bp = (const uint8_t *)(uintptr_t)run_m[d][1][1]; \
                                        memcpy(t + rows_p + d * sp, bp + run_m[d][1][5], 4 * sp); \
                                    } \
                                    __unsafe_unretained id<MTLBuffer> ib = OBJ(run_c[d][1]); \
                                    ad[d] = ib.gpuAddress + run_c[d][2]; \
                                } \
                                if (merge_runs_n == merge_runs_cap) { \
                                    merge_runs_cap = merge_runs_cap ? 2 * merge_runs_cap : 64; \
                                    merge_runs = realloc(merge_runs, merge_runs_cap * sizeof *merge_runs); \
                                } \
                                struct merge_run *mr = &merge_runs[merge_runs_n++]; \
                                mr->pipeline = mm[8]; mr->table_off = t_off; mr->args_off = g_off; \
                                for (int st = 0; st < 4; st++) mr->margs[st] = run_m[0][st]; \
                                merge_role[run_k[0]] = (int32_t)merge_runs_n; \
                                for (u64 d = 1; d < run_n; d++) merge_role[run_k[d]] = -1; \
                                jobs_here[jobs_n++] = (struct merge_job){(uint32_t)t_off, (uint32_t)a_off, (uint32_t)g_off, (uint32_t)run_n}; \
                                atomic_fetch_add(&merge_n[MERGE_RUNS], 1); \
                                atomic_fetch_add(&merge_n[MERGE_MERGED], run_n); \
                            } else atomic_fetch_add(&merge_n[MERGE_NO_SPACE], run_n); \
                        } else if (run_n >= 2) atomic_fetch_add(&merge_n[MERGE_NO_SPACE], run_n); \
                        run_n = 0; \
                    } while (0)
                    for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff, hk = h & 0xffff;
                        if (l == 0 || hk == K_END_PASS || hk == K_PASS) break;
                        const u64 *c = w + i + 1;
                        if (hk == K_MARGS && l == 10) {
                            if (c[0] < 4) pend[c[0]] = c;
                        } else if (hk == K_INDIRECT && l == 17) {
                            if (c[0] == 3) {
                                atomic_fetch_add(&merge_n[MERGE_IN], 1);
                                const u64 *mm = pend[2];
                                if (c[4] != 1 || c[5]) {
                                    MERGE_CLOSE();
                                    atomic_fetch_add(&merge_n[MERGE_COUNTED], 1);
                                } else if (!mm || !mm[8]) {
                                    MERGE_CLOSE();
                                    atomic_fetch_add(&merge_n[MERGE_NO_VARIANT], 1);
                                } else {
                                    int joins = run_n > 0;
                                    if (joins && !args_only) {
                                        joins = 0;
                                        atomic_fetch_add(&merge_n[MERGE_NOT_ARGS_ONLY], 1);
                                        atomic_fetch_add(&merge_break[breaker < 32 ? breaker : 31], 1);
                                    } else if (joins && (!margs_alike(run_m[0][2], mm) || !margs_alike(run_m[0][1], pend[1]))) {
                                        joins = 0; atomic_fetch_add(&merge_n[MERGE_OUTSIDE], 1);
                                    } else if (joins && run_n >= MERGE_MAX_RUN) { joins = 0; atomic_fetch_add(&merge_n[MERGE_SPLIT], 1); }
                                    if (!joins) MERGE_CLOSE();
                                    run_k[run_n] = k;
                                    for (int st = 0; st < 4; st++) run_m[run_n][st] = pend[st];
                                    run_c[run_n] = c;
                                    run_n++;
                                }
                            } else MERGE_CLOSE();
                            k++;
                            for (int st = 0; st < 4; st++) pend[st] = NULL;
                            args_only = 1;
                        } else if (hk != K_ARGS) {
                            if (args_only) breaker = hk;
                            args_only = 0;
                        }
                        i += l;
                    }
                    MERGE_CLOSE();
                    #undef MERGE_CLOSE
                    if (jobs_n) {
                        merge_jobs_off = (scratch_used + 15) & ~15ull;
                        if (merge_jobs_off + jobs_n * sizeof(struct merge_job) <= scratch.length) {
                            memcpy((uint8_t *)scratch.contents + merge_jobs_off, jobs_here, jobs_n * sizeof(struct merge_job));
                            scratch_used = merge_jobs_off + jobs_n * sizeof(struct merge_job);
                            merge_jobs = jobs_n;
                        } else {
                            // No room for the jobs: none of these runs is merged after all.
                            for (u64 r = merge_runs_n - jobs_n; r < merge_runs_n; r++)
                                for (u64 q = 0; q < indirect; q++)
                                    if (merge_role[q] == (int32_t)(r + 1)) merge_role[q] = 0;
                            for (u64 q = 0; q < indirect; q++) if (merge_role[q] == -1 && q >= indirect_seen) merge_role[q] = 0;
                            atomic_fetch_add(&merge_n[MERGE_NO_SPACE], jobs_n);
                        }
                    }
                }
                // Runs of direct mesh draws to merge (`dm_role`): the same test as for indirect ones (a merged
                // pipeline, the same arguments outside the user data, only arguments between two draws), and groups
                // in x alone with one thread group size. The table is whole here: each draw's first group, the end.
                if (dm_role && scratch) {
                    u64 run_k[MERGE_MAX_RUN], run_g[MERGE_MAX_RUN], run_n = 0;
                    const u64 *run_m[MERGE_MAX_RUN][4];
                    const u64 *run_c0 = NULL;
                    const u64 *pend[4] = {NULL, NULL, NULL, NULL};
                    int args_only = 0;
                    #define DIRECT_CLOSE() do { \
                        if (run_n >= 2) { \
                            const u64 *mm = run_m[0][2], *mf = run_m[0][1]; \
                            u64 sm = mm[6], sp = mf ? mf[6] : 0; \
                            u64 rows_m = (8 + run_n + 1 + 3) & ~3ull, rows_p = rows_m + run_n * sm; \
                            u64 words = rows_p + run_n * sp; \
                            u64 t_off = (scratch_used + 15) & ~15ull; \
                            if (t_off + 4 * words + 16 <= scratch.length) { \
                                scratch_used = t_off + 4 * words; \
                                uint32_t *t = (uint32_t *)((uint8_t *)scratch.contents + t_off); \
                                memset(t, 0, 32); \
                                t[0] = (uint32_t)run_n; t[1] = (uint32_t)sm; t[2] = (uint32_t)rows_m; t[3] = (uint32_t)sp; t[4] = (uint32_t)rows_p; \
                                u64 first = 0; \
                                for (u64 d = 0; d < run_n; d++) { \
                                    t[8 + d] = (uint32_t)first; first += run_g[d]; \
                                    const uint8_t *bm = (const uint8_t *)(uintptr_t)run_m[d][2][1]; \
                                    memcpy(t + rows_m + d * sm, bm + run_m[d][2][5], 4 * sm); \
                                    if (sp) { \
                                        const uint8_t *bp = (const uint8_t *)(uintptr_t)run_m[d][1][1]; \
                                        memcpy(t + rows_p + d * sp, bp + run_m[d][1][5], 4 * sp); \
                                    } \
                                } \
                                t[8 + run_n] = (uint32_t)first; \
                                if (merge_runs_n == merge_runs_cap) { \
                                    merge_runs_cap = merge_runs_cap ? 2 * merge_runs_cap : 64; \
                                    merge_runs = realloc(merge_runs, merge_runs_cap * sizeof *merge_runs); \
                                } \
                                struct merge_run *mr = &merge_runs[merge_runs_n++]; \
                                mr->pipeline = mm[8]; mr->table_off = t_off; mr->args_off = 0; mr->groups = first; \
                                for (int st = 0; st < 4; st++) mr->margs[st] = run_m[0][st]; \
                                dm_role[run_k[0]] = (int32_t)merge_runs_n; \
                                for (u64 d = 1; d < run_n; d++) dm_role[run_k[d]] = -1; \
                                atomic_fetch_add(&dmm_runs, 1); \
                                atomic_fetch_add(&dmm_draws, run_n); \
                            } \
                        } \
                        run_n = 0; \
                    } while (0)
                    for (u64 i = at + len, k = dmesh_seen; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff, hk = h & 0xffff;
                        if (l == 0 || hk == K_END_PASS || hk == K_PASS) break;
                        const u64 *c = w + i + 1;
                        if (hk == K_MARGS && l == 10) {
                            if (c[0] < 4) pend[c[0]] = c;
                        } else if (hk == K_DRAW_MESH && l == 7) {
                            const u64 *mm = pend[2];
                            // The merged draw needs every member's mesh-stage rows and, where the first has a
                            // fragment stage, each one's fragment rows too.
                            if (!mm || !mm[8] || c[1] != 1 || c[2] != 1 || c[0] > 0xffffff) {
                                DIRECT_CLOSE();
                            } else {
                                int joins = run_n > 0 && args_only && run_n < MERGE_MAX_RUN
                                    && c[3] == run_c0[3] && c[4] == run_c0[4] && c[5] == run_c0[5]
                                    && margs_alike(run_m[0][2], mm) && margs_alike(run_m[0][1], pend[1]);
                                if (!joins) DIRECT_CLOSE();
                                if (!run_n) run_c0 = c;
                                run_k[run_n] = k; run_g[run_n] = c[0];
                                for (int st = 0; st < 4; st++) run_m[run_n][st] = pend[st];
                                run_n++;
                            }
                            k++;
                            for (int st = 0; st < 4; st++) pend[st] = NULL;
                            args_only = 1;
                        } else if (hk != K_ARGS) {
                            args_only = 0;
                        }
                        i += l;
                    }
                    DIRECT_CLOSE();
                    #undef DIRECT_CLOSE
                }
                // VICTORY_METAL_MESH_PULL: the pass's mesh draws recorded with K_PARGS (direct with groups in x alone,
                // indirect with one record and no count; not in a merged run): each one's 64 bytes of scratch, its
                // arguments with the addresses of its record and of the ring, and its prep job.
                const u64 pull_first = pull_n;
                if (pull_draws && scratch) {
                    const u64 *pp = NULL; // the K_PARGS since the last mesh draw
                    #define PULL_TAKE(role, gpu, n_groups) do { \
                        u64 plen = pp[1], o_off = (scratch_used + 15) & ~15ull; \
                        if (pull_n < pargs && tlab_ptr && plen && tlab_used + plen <= tlab_cap && pp[4] + 8 <= plen && pp[5] + 8 <= plen \
                            && pp[6] && pp[7] >= 4 && pp[7] <= 4096 && !(pp[7] & 3) && o_off + 64 <= scratch.length && o_off + 64 <= 0xffffffffull) { \
                            u64 t_off = tlab_used, rec = scratch.gpuAddress + o_off, ring = pull_ring_buf.gpuAddress; \
                            memcpy(tlab_ptr + t_off, (const void *)(uintptr_t)pp[0], plen); \
                            memcpy(tlab_ptr + t_off + pp[4], &rec, 8); \
                            memcpy(tlab_ptr + t_off + pp[5], &ring, 8); \
                            tlab_used += (plen + 15) & ~15ull; \
                            scratch_used = o_off + 64; \
                            pull_draws[pull_n] = (struct pull_draw){ pp, o_off, t_off, (gpu), (n_groups) }; \
                            (role) = (int32_t)++pull_n; \
                        } \
                    } while (0)
                    for (u64 i = at + len, k = indirect_seen, dk = dmesh_seen; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff, hk = h & 0xffff;
                        if (l == 0 || hk == K_END_PASS || hk == K_PASS) break;
                        const u64 *c = w + i + 1;
                        if (hk == K_PARGS && l == 12) pp = c;
                        else if (hk == K_INDIRECT && l == 17) {
                            if (pp && c[0] == 3 && c[4] == 1 && !c[5] && c[1] && pull_ind && !(merge_role && merge_role[k])) {
                                __unsafe_unretained id<MTLBuffer> ib = OBJ(c[1]);
                                PULL_TAKE(pull_ind[k], ib.gpuAddress + c[2], 0);
                            }
                            pp = NULL;
                            k++;
                        } else if (hk == K_DRAW_MESH && l == 7) {
                            if (pp && c[1] == 1 && c[2] == 1 && c[0] == 0 && pull_dir && dk < dmesh) {
                                pull_dir[dk] = -1; // a direct draw of no group: no kernel, no draw
                                atomic_fetch_add(&pull_none, 1);
                            } else if (pp && c[1] == 1 && c[2] == 1 && c[0] <= 65535 && pull_dir && dk < dmesh && !(dm_role && dm_role[dk]))
                                PULL_TAKE(pull_dir[dk], 0, c[0]);
                            pp = NULL;
                            dk++;
                        }
                        i += l;
                    }
                    #undef PULL_TAKE
                    u64 pulled = pull_n - pull_first, jobs_off = (scratch_used + 15) & ~15ull;
                    if (pulled && jobs_off + pulled * sizeof(struct pull_job) > scratch.length) {
                        // No room for the jobs: none of these draws is pulled after all.
                        for (u64 q = 0; q < indirect && pull_ind; q++) if (pull_ind[q] > (int32_t)pull_first) pull_ind[q] = 0;
                        for (u64 q = 0; q < dmesh && pull_dir; q++) if (pull_dir[q] > (int32_t)pull_first) pull_dir[q] = 0;
                        atomic_fetch_add(&pull_unplaced, pulled);
                        pull_n = pull_first;
                        pulled = 0;
                    }
                    if (pulled) {
                        struct pull_job *jobs = (struct pull_job *)((uint8_t *)scratch.contents + jobs_off);
                        scratch_used = jobs_off + pulled * sizeof(struct pull_job);
                        for (u64 q = 0; q < pulled; q++) {
                            const struct pull_draw *pd = &pull_draws[pull_first + q];
                            jobs[q] = (struct pull_job){ pd->args_gpu, (uint32_t)pd->groups, (uint32_t)(pd->pa[8] * pd->pa[9] * pd->pa[10]), (uint32_t)pd->pa[7],
                                                         (uint32_t)pd->out_off };
                        }
                        struct pull_params prm = { (uint32_t)pulled, (uint32_t)PULL_RING_BYTES, (uint32_t)pull_ahead(), 0 };
                        compute_cause = ENC_PASS_PREP;
                        COMPUTE
                        if (compute_dirty) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                            compute_dirty = 0;
                        }
                        if (ed) [compute insertDebugSignpost:[NSString stringWithFormat:@"mesh pull prep of ours, %llu draws", (unsigned long long)pulled]];
                        [compute setComputePipelineState:pull_prep_pipeline()];
                        [compute setBuffer:scratch offset:jobs_off atIndex:0];
                        [compute setBuffer:scratch offset:0 atIndex:1];
                        [compute setBuffer:pull_head_buf offset:0 atIndex:2];
                        [compute setBytes:&prm length:sizeof prm atIndex:3];
                        // One thread group: it takes the pass's place in the ring, then each draw's by prefix sums.
                        [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        compute_dirty = 3;
                        RESET_COMPUTE_CACHE();
                        prep_jobs += pulled;
                    }
                }
                // The pass's indirect draws, clamped in one batched compute dispatch before it starts (not the
                // merged ones: `merge_runs` reads their arguments; nor the pulled ones, whose prep reads theirs).
                if (clamped_at && scratch) {
                    u64 n_jobs = 0;
                    for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff;
                        if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                        if ((h & 0xffff) == K_INDIRECT && l == 17) {
                            if (w[i + 1] != 2 && w[i + 5] && w[i + 2] && !(merge_role && merge_role[k]) && !(pull_ind && pull_ind[k])) n_jobs++;
                            k++;
                        }
                        i += l;
                    }
                    if (n_jobs > 0) {
                        u64 jobs_off = scratch_used;
                        scratch_used += n_jobs * sizeof(struct clamp_job);
                        struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                        u64 ji = 0;
                        for (u64 i = at + len, k = indirect_seen; i < a->words && ji < n_jobs;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                            if ((h & 0xffff) == K_INDIRECT && l == 17) {
                                const u64 *c = w + i + 1;
                                if (c[0] != 2 && c[4] && c[1] && !(merge_role && merge_role[k]) && !(pull_ind && pull_ind[k])) {
                                    u64 rec_bytes = c[0] >= 4 ? 32 : 20;
                                    u64 out_off = scratch_used;
                                    scratch_used += (c[4] * rec_bytes + 15) & ~15ull;
                                    __unsafe_unretained id<MTLBuffer> inb = OBJ(c[1]);
                                    __unsafe_unretained id<MTLBuffer> cntb = c[5] ? OBJ(c[5]) : nil;
                                    jobs[ji++] = (struct clamp_job){
                                        .in_gpu = inb.gpuAddress + c[2],
                                        .count_gpu = cntb ? (cntb.gpuAddress + c[6]) : 0,
                                        .out_off = (uint32_t)out_off,
                                        .kind = (uint32_t)c[0],
                                        .stride = (uint32_t)c[3],
                                        .records = (uint32_t)c[4],
                                        .counted = c[5] != 0,
                                        .widest = (uint32_t)c[7],
                                        .vertices = (uint32_t)(c[0] >= 4 ? c[8] : 0),
                                        ._pad = 0,
                                    };
                                    clamped_at[k] = out_off;
                                }
                                k++;
                            }
                            i += l;
                        }
                        compute_cause = ENC_PASS_PREP;
                        COMPUTE
                        if (compute_dirty) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                            compute_dirty = 0;
                        }
                        dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                        RESET_COMPUTE_CACHE();
                        prep_jobs += ji;
                    }
                    if (merge_jobs) {
                        prep_jobs += merge_jobs;
                        compute_cause = ENC_PASS_PREP;
                        COMPUTE
                        if (compute_dirty) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                            compute_dirty = 0;
                        }
                        if (ed) [compute insertDebugSignpost:[NSString stringWithFormat:@"merged runs' sums of ours, %llu runs", (unsigned long long)merge_jobs]];
                        [compute setComputePipelineState:merge_runs_pipeline()];
                        [compute setBuffer:scratch offset:merge_jobs_off atIndex:0];
                        [compute setBuffer:scratch offset:0 atIndex:1];
                        [compute dispatchThreadgroups:MTLSizeMake(merge_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(MERGE_MAX_RUN, 1, 1)];
                        compute_dirty = 3;
                        RESET_COMPUTE_CACHE();
                    }
                    // GPU-side indirect RECTANGLE_LIST vertex expansion right after clamping.
                    if (rect_scratch && rect_offs) {
                        u64 n_rects_pass = 0;
                        for (u64 i = at + len; i < a->words;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                            if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) n_rects_pass++;
                            i += l;
                        }
                        if (n_rects_pass > 0) {
                            prep_jobs += n_rects_pass;
                            id<MTLComputePipelineState> ep = expand_rects_pipeline(0);
                            id<MTLComputePipelineState> rp = expand_rects_pipeline(1);
                            compute_cause = ENC_PASS_PREP;
                            COMPUTE
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                                u64 h = w[i], l = (h >> 16) & 0xffff;
                                if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                                if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                                    // Find the immediately following K_INDIRECT's clamped slot `k` and rewrite once.
                                    u64 group_start = i, group_end = i;
                                    u64 min_max_rects = ~0ull;
                                    uint32_t group_indexed = 0;
                                    while (group_end < a->words) {
                                        u64 gh = w[group_end], gl = (gh >> 16) & 0xffff;
                                        if (gl == 0 || (gh & 0xffff) != K_EXPAND_RECTS_INDIRECT || gl < 9) break;
                                        if (w[group_end + 5] < min_max_rects) min_max_rects = w[group_end + 5];
                                        if ((w[group_end + 1] >> 33) & 1u) group_indexed = 1;
                                        group_end += gl;
                                    }
                                    u64 args_off = (k < indirect) ? clamped_at[k] : 0;
                                    for (u64 gi = group_start; gi < group_end;) {
                                        u64 gl = (w[gi] >> 16) & 0xffff;
                                        const u64 *ro = w + gi + 1;
                                        u64 stride = ro[3] & 0xffffffffu, src_verts = ro[3] >> 32;
                                        u64 max_rects = ro[4], elen = ro[5];
                                        uint32_t is_idx = (uint32_t)((ro[0] >> 33) & 1u);
                                        uint32_t wide_idx = (uint32_t)((ro[0] >> 32) & 1u);
                                        if (elen > 16) elen = 16;
                                        u64 out_b = (max_rects * 6ull * stride + 15) & ~15ull;
                                        u64 out_off = rect_scratch_used;
                                        rect_scratch_used += out_b;
                                        if (rect_prepped < rect_expands) rect_offs[rect_prepped++] = out_off;
                                        if (ep && args_off && ro[1] && (!is_idx || ro[6]) && max_rects > 0 && stride > 0) {
                                            struct rect_expand_params prm = {0};
                                            prm.stride = (uint32_t)stride;
                                            prm.max_rects = (uint32_t)max_rects;
                                            prm.elems_len = (uint32_t)elen;
                                            prm.indexed = is_idx ? (wide_idx ? 2u : 1u) : 0u;
                                            prm.src_verts = (uint32_t)src_verts;
                                            for (u64 ei = 0; ei < elen; ei++) {
                                                u64 ew = ro[8 + ei];
                                                prm.elem_off[ei] = (uint32_t)(ew & 0xffffffffu);
                                                prm.elem_kind[ei] = (uint32_t)((ew >> 32) & 0xffu);
                                                prm.elem_n[ei] = (uint32_t)((ew >> 40) & 0xffu);
                                            }
                                            [compute setComputePipelineState:ep];
                                            [compute setBuffer:scratch offset:args_off atIndex:0];
                                            [compute setBuffer:OBJ(ro[1]) offset:ro[2] atIndex:1];
                                            [compute setBuffer:rect_scratch offset:out_off atIndex:2];
                                            [compute setBytes:&prm length:sizeof(prm) atIndex:3];
                                            [compute setBuffer:(is_idx ? OBJ(ro[6]) : scratch) offset:(is_idx ? ro[7] : 0) atIndex:4];
                                            [compute dispatchThreadgroups:MTLSizeMake((max_rects + 63) / 64, 1, 1)
                                                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                        }
                                        gi += gl;
                                    }
                                    if (rp && args_off && min_max_rects != ~0ull) {
                                        struct rect_rewrite_params rw = { (uint32_t)min_max_rects, group_indexed };
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                        [compute setComputePipelineState:rp];
                                        [compute setBuffer:scratch offset:args_off atIndex:0];
                                        [compute setBytes:&rw length:sizeof(rw) atIndex:1];
                                        [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    }
                                    RESET_COMPUTE_CACHE();
                                    i = group_end;
                                    continue;
                                }
                                if ((h & 0xffff) == K_INDIRECT && l == 17) k++;
                                i += l;
                            }
                        }
                    }
                }
                // VICTORY_METAL_MESH_PULL: the pulled draws' kernels, a dispatch a draw in a concurrent encoder of
                // their own after the prep's (their groups and records are read in fence order). After a prep encoder
                // that waited for `gfence` alone (level 3), this one does too.
                if (pull_n > pull_first) {
                    const int was_gonly = prep_gonly;
                    END_COMPUTE
                    if (was_gonly) last_enc = 3;
                    compute_cause = ENC_MESH_PULL;
                    want_conc = 1;
                    COMPUTE
                    want_conc = 0;
                    atomic_fetch_add(&pull_encs, 1);
                    // (Log only: this pass goes on the run of pulled passes, or begins one.)
                    if (pull_run_broken) pull_run_close();
                    pull_run_broken = 0;
                    pull_run_len++;
                    // What these write may take the place of what an earlier pulled pass's vertex stage reads: the
                    // last pass's (fence 0 always), or with VICTORY_METAL_MESH_PULL_AHEAD the one before the last
                    // (the fence of this pass's parity, which that pass updated; the prep kept this pass's place out
                    // of the last one's). A fence no pass updated since it was last waited for is not waited for.
                    pull_slot = pull_ahead() ? (int)(pull_seq & 1) : 0;
                    pull_seq++;
                    if (pfence_armed[pull_slot]) {
                        [compute waitForFence:pfence[pull_slot]];
                        pfence_armed[pull_slot] = 0;
                        atomic_fetch_add(&pull_waits, 1);
                    }
                    [compute useResource:pull_ring_buf usage:MTLResourceUsageWrite];
                    [compute useResource:scratch usage:MTLResourceUsageRead];
                    // One signpost an encoder (VICTORY_METAL_ERROR_DETAIL), not one a pipeline set.
                    if (ed) [compute insertDebugSignpost:[NSString stringWithFormat:@"mesh pull kernels of ours, %llu draws", (unsigned long long)(pull_n - pull_first)]];
                    ED_POST(compute, "mesh pull kernel (the first)", pull_draws[pull_first].pa[6]);
                    u64 psets = 0;
                    #define PULL_KERNEL(q_) do { \
                        const struct pull_draw *pd = &pull_draws[(q_)]; \
                        const u64 *pa = pd->pa; \
                        if (cur_cpipe != pa[6]) { [compute setComputePipelineState:OBJ(pa[6])]; cur_cpipe = pa[6]; psets++; } \
                        if (pa[2] && cur_ch0 != pa[2]) { [compute setBuffer:OBJ(pa[2]) offset:0 atIndex:0]; cur_ch0 = pa[2]; } \
                        if (pa[3] && cur_ch1 != pa[3]) { [compute setBuffer:OBJ(pa[3]) offset:0 atIndex:1]; cur_ch1 = pa[3]; } \
                        if (!cur_ctlab) { [compute setBuffer:tlab offset:pd->toff atIndex:2]; cur_ctlab = 1; } \
                        else [compute setBufferOffset:pd->toff atIndex:2]; \
                        [compute dispatchThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:pd->out_off + 16 \
                                                 threadsPerThreadgroup:MTLSizeMake(pa[8], pa[9], pa[10])]; \
                    } while (0)
                    // VICTORY_METAL_MESH_PULL_SORT: the draws by compute pipeline, the pipelines in the order they
                    // first come and a pipeline's draws in theirs (`pull_next` chains them). A dispatch's record,
                    // groups and arguments are its own draw's (`out_off`, `toff`), and its place in the ring is the
                    // prep's, by the draw's place among the jobs: the order of the dispatches changes neither.
                    // Past PG_MAX pipelines in a pass the draws run in their own order.
                    enum { PG_MAX = 256, PG_HASH = 1024 };
                    int grouped = pull_next != NULL, pg_n = 0;
                    u64 pg_pipe[PG_MAX];
                    uint32_t pg_head[PG_MAX], pg_tail[PG_MAX];
                    if (grouped) {
                        int16_t pg_at[PG_HASH];
                        memset(pg_at, 0xff, sizeof pg_at);
                        for (u64 q = pull_first; q < pull_n; q++) {
                            const u64 pipe = pull_draws[q].pa[6];
                            uint32_t h = (uint32_t)((pipe * 0x9e3779b97f4a7c15ull) >> 54);
                            int g;
                            while ((g = pg_at[h]) >= 0 && pg_pipe[g] != pipe) h = (h + 1) & (PG_HASH - 1);
                            pull_next[q] = ~0u;
                            if (g < 0) {
                                if (pg_n == PG_MAX) { grouped = 0; break; }
                                g = pg_n++;
                                pg_at[h] = (int16_t)g;
                                pg_pipe[g] = pipe;
                                pg_head[g] = (uint32_t)q;
                            } else pull_next[pg_tail[g]] = (uint32_t)q;
                            pg_tail[g] = (uint32_t)q;
                        }
                    }
                    if (grouped) {
                        for (int g = 0; g < pg_n; g++)
                            for (uint32_t q = pg_head[g]; q != ~0u; q = pull_next[q]) PULL_KERNEL(q);
                    } else {
                        for (u64 q = pull_first; q < pull_n; q++) PULL_KERNEL(q);
                    }
                    #undef PULL_KERNEL
                    atomic_fetch_add(&pull_psets, psets);
                    if (gt_cur && gt_cur->kind == 0) {
                        // (Its time goes by the first kernel's pipeline in the "gpu by compute pipeline" lines.)
                        gt_cur->pull = (uint32_t)(pull_n - pull_first);
                        gt_cur->calls = gt_cur->pull;
                        gt_cur->pipe = pull_draws[pull_first].pa[6];
                        gt_cur->tx = (uint32_t)pull_draws[pull_first].pa[8]; gt_cur->ty = (uint32_t)pull_draws[pull_first].pa[9];
                        gt_cur->tz = (uint32_t)pull_draws[pull_first].pa[10];
                    }
                    compute_dirty = 3;
                }
                END_COMPUTE
                if (mp_join && render) {
                    // (Were a compute encoder opened above after all, the pass before is ended and this one
                    // begins as any other.)
                    atomic_fetch_add(&mp_merged, 1);
                    if (bpx_cont) {
                        atomic_fetch_add(&bpx_one, 1);
                        if (o[48] * o[49] >= 300000) atomic_fetch_add(&bpx_one_big, 1);
                    }
                    break;
                }
                MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
                static const MTLLoadAction loads[3] = {MTLLoadActionLoad, MTLLoadActionClear, MTLLoadActionDontCare};
                static const MTLStoreAction stores[2] = {MTLStoreActionStore, MTLStoreActionDontCare};
                for (int i = 0; i < 8; i++) {
                    const u64 *c = o + 5 * i;
                    if (!c[0]) continue;
                    __unsafe_unretained MTLRenderPassColorAttachmentDescriptor *d = pass.colorAttachments[i];
                    __unsafe_unretained id<MTLTexture> ct = TOBJ(c[0]);
                    d.texture = ct;
                    d.level = c[1] & 0xffff;
                    // A 3D texture's slices are its depth planes.
                    if (ct.textureType == MTLTextureType3D) d.depthPlane = c[1] >> 16 & 0xffff;
                    else d.slice = c[1] >> 16 & 0xffff;
                    d.loadAction = loads[(c[2] & 0xff) % 3];
                    d.storeAction = stores[(c[2] >> 8 & 0xff) % 2];
                    d.clearColor = MTLClearColorMake(as_float(c[3]), as_float(c[3] >> 32), as_float(c[4]), as_float(c[4] >> 32));
                }
                const u64 *dp = o + 40, *st = o + 44;
                if (dp[0]) {
                    __unsafe_unretained MTLRenderPassDepthAttachmentDescriptor *da = pass.depthAttachment;
                    da.texture = TOBJ(dp[0]);
                    da.level = dp[1] & 0xffff;
                    da.slice = dp[1] >> 16 & 0xffff;
                    da.loadAction = loads[(dp[2] & 0xff) % 3];
                    da.storeAction = stores[(dp[2] >> 8 & 0xff) % 2];
                    da.clearDepth = as_float(dp[3]);
                }
                if (st[0]) {
                    __unsafe_unretained MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment;
                    sa.texture = TOBJ(st[0]);
                    sa.level = st[1] & 0xffff;
                    sa.slice = st[1] >> 16 & 0xffff;
                    sa.loadAction = loads[(st[2] & 0xff) % 3];
                    sa.storeAction = stores[(st[2] >> 8 & 0xff) % 2];
                    sa.clearStencil = (uint32_t)st[3];
                }
                // A pass with no attachment (rasterizing for its side effects)
                // needs its size and sample count given.
                pass.renderTargetWidth = o[48];
                pass.renderTargetHeight = o[49];
                pass.defaultRasterSampleCount = o[50] ? o[50] : 1;
                if (o[51] > 1) pass.renderTargetArrayLength = o[51];
                if (gt_sb && gt_n < GT_MAX) {
                    pass.sampleBufferAttachments[0].sampleBuffer = gt_sb;
                    pass.sampleBufferAttachments[0].startOfVertexSampleIndex = GT_AT(gt_n);
                    pass.sampleBufferAttachments[0].endOfFragmentSampleIndex = GT_AT(gt_n) + 1;
                    if (gt_q == 4) {
                        pass.sampleBufferAttachments[0].endOfVertexSampleIndex = GT_AT(gt_n) + 2;
                        pass.sampleBufferAttachments[0].startOfFragmentSampleIndex = GT_AT(gt_n) + 3;
                    }
                    gt_cur = &gt_rec[gt_n++]; memset(gt_cur, 0, sizeof *gt_cur);
                    gt_cur->kind = 1; gt_cur->w = (uint32_t)o[48]; gt_cur->h = (uint32_t)o[49];
                    gt_cur->prep = (uint32_t)(prep_jobs < 0xffffffffull ? prep_jobs : 0xffffffffull);
                    gt_cur->cont = bpx_cont ? (prep_jobs ? 2 : 1) : 0;
                    // Attachments loaded (load code 0, Load) and stored (store code 0, Store): 8 colours, depth, stencil.
                    for (int q = 0; q < 10; q++) {
                        const u64 *at = q < 8 ? o + 5 * q : q == 8 ? o + 40 : o + 44;
                        if (!at[0]) continue;
                        if ((at[2] & 0xff) % 3 == 0) gt_cur->loads++;
                        if ((at[2] >> 8 & 0xff) % 2 == 0) gt_cur->stores++;
                    }
                } else {
                    gt_cur = NULL;
                    if (gt_sb) gt_untimed++;
                }
                if (bpx_cont) {
                    atomic_fetch_add(&bpx_one, 1);
                    if (prep_jobs) atomic_fetch_add(&bpx_one_prep, 1);
                    if (o[48] * o[49] >= 300000) atomic_fetch_add(&bpx_one_big, 1);
                }
                render = [commands renderCommandEncoderWithDescriptor:pass];
                if (!render) { ok = 0; break; }
                if (ed) render.label = [NSString stringWithFormat:@"render %u (%llux%llu)", ed_n++, (unsigned long long)o[48], (unsigned long long)o[49]];
                if (shot_dir()) shot_note_pass(pass);
                RESET_RENDER_CACHE();
                pull_vb = 0; pull_pass = 0;
                mp_vp = 0; mp_sc = 0;
                if (after_gonly) {
                    // Level 3: the geometry after this pass's prep (which waited for the compute and blit work
                    // before the pass before), the fragment stage after the pass before.
                    [render waitForFence:gfence beforeStages:MTLRenderStageVertex | MTLRenderStageObject | MTLRenderStageMesh];
                    [render waitForFence:fence beforeStages:MTLRenderStageFragment];
                    atomic_fetch_add(&rr_frag_waits, 1);
                } else if (rr_frag_wait && last_enc == 3 && (rr_frag_wait >= 2 || !bar_since_render)) {
                    // Level 3: the geometry still after the compute and blit work before the pass before (done
                    // already, mostly), which levels 1 and 2 leave unordered.
                    if (g3) [render waitForFence:gfence beforeStages:MTLRenderStageVertex | MTLRenderStageObject | MTLRenderStageMesh];
                    [render waitForFence:fence beforeStages:MTLRenderStageFragment];
                    atomic_fetch_add(&rr_frag_waits, 1);
                } else [render waitForFence:fence beforeStages:ALL_RENDER];
                after_gonly = 0;
                bar_since_render = 0;
                pass_w = o[48];
                pass_h = o[49];
                break;
            }
            case K_END_PASS:
                if (have_cur) { memcpy(prev_begin, cur_begin, sizeof prev_begin); adj = 1; }
                bpx_open = 0;
                if (mp_level && render && have_cur && mp_continues(w, a->words, at + len, cur_begin, mp_vp, mp_sc, mp_level)) {
                    mp_next = 1; // the next K_PASS goes on in this encoder
                    rect_expanded_next = 0;
                    break;
                }
                END_RENDER
                break;
            case K_RENDER_PIPELINE:
                if (len != 3 || !render) { ok = 0; break; }
                if (gt_cur && gt_cur->kind == 1 && !gt_cur->pipe) gt_cur->pipe = o[0];
                if (cur_rpipe != o[0]) { [render setRenderPipelineState:OBJ(o[0])]; cur_rpipe = o[0]; ED_POST(render, "draws", o[0]); }
                if (cur_rdstate != o[1]) { [render setDepthStencilState:o[1] ? OBJ(o[1]) : default_depth]; cur_rdstate = o[1]; }
                break;
            case K_RASTER:
                if (len != 8 || !render) { ok = 0; break; }
                if (!cur_has_raster || memcmp(cur_raster, o, sizeof(cur_raster)) != 0) {
                    memcpy(cur_raster, o, sizeof(cur_raster));
                    cur_has_raster = 1;
                    [render setCullMode:(MTLCullMode)o[0]];
                    [render setFrontFacingWinding:(MTLWinding)o[1]];
                    [render setTriangleFillMode:(MTLTriangleFillMode)o[2]];
                    [render setDepthBias:as_float(o[3]) slopeScale:as_float(o[4]) clamp:as_float(o[5])];
                    [render setDepthClipMode:(MTLDepthClipMode)o[6]];
                }
                break;
            case K_VIEWPORTS: {
                if (len < 2 || !render || len != 2 + 3 * o[0] || o[0] > 16) { ok = 0; break; }
                MTLViewport v[16];
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *x = o + 1 + 3 * i;
                    v[i] = (MTLViewport){as_float(x[0]), as_float(x[0] >> 32), as_float(x[1]), as_float(x[1] >> 32),
                                         as_float(x[2]), as_float(x[2] >> 32)};
                }
                [render setViewports:v count:o[0]];
                mp_vp = 1;
                break;
            }
            case K_SCISSORS: {
                if (len < 2 || !render || len != 2 + 2 * o[0] || o[0] > 16) { ok = 0; break; }
                MTLScissorRect r[16];
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *x = o + 1 + 2 * i;
                    NSUInteger sx = (NSUInteger)(x[0] & 0xffffffff), sy = (NSUInteger)(x[0] >> 32);
                    NSUInteger sw = (NSUInteger)(x[1] & 0xffffffff), sh = (NSUInteger)(x[1] >> 32);
                    if (pass_w && sx > pass_w) sx = pass_w;
                    if (pass_h && sy > pass_h) sy = pass_h;
                    if (pass_w && sx + sw > pass_w) sw = pass_w - sx;
                    if (pass_h && sy + sh > pass_h) sh = pass_h - sy;
                    r[i] = (MTLScissorRect){sx, sy, sw, sh};
                }
                [render setScissorRects:r count:o[0]];
                mp_sc = 1;
                break;
            }
            case K_BLEND_COLOR:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_blend || cur_blend[0] != o[0] || cur_blend[1] != o[1]) {
                    cur_blend[0] = o[0]; cur_blend[1] = o[1]; cur_has_blend = 1;
                    [render setBlendColorRed:as_float(o[0]) green:as_float(o[0] >> 32) blue:as_float(o[1]) alpha:as_float(o[1] >> 32)];
                }
                break;
            case K_STENCIL_REF:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_sref || cur_sref[0] != o[0] || cur_sref[1] != o[1]) {
                    cur_sref[0] = o[0]; cur_sref[1] = o[1]; cur_has_sref = 1;
                    [render setStencilFrontReferenceValue:(uint32_t)o[0] backReferenceValue:(uint32_t)o[1]];
                }
                break;
            case K_MARGS:
                if (len != 10) ok = 0;
                break;
            case K_PARGS:
                if (len != 12) ok = 0;
                pargs_pending = 1;
                break;
            case K_ARGS: {
                if (len != 6 || !render) { ok = 0; break; }
                if (o[0] < 4) last_args[o[0]] = o;
                const void *bytes = (const void *)(uintptr_t)o[1];
                int use_tlab = (tlab_ptr && o[2] && tlab_used + o[2] <= tlab_cap);
                u64 toff = 0;
                if (use_tlab) {
                    toff = tlab_used;
                    memcpy(tlab_ptr + toff, bytes, o[2]);
                    tlab_used += (o[2] + 15) & ~15ull;
                }
                switch (o[0]) {
                case 0:
                    pull_vb = 0; // (the pulled draws' ring address was at buffer 2)
                    if (o[3] && cur_rh[0][0] != o[3]) { [render setVertexBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[0][0] = o[3]; }
                    if (o[4] && cur_rh[0][1] != o[4]) { [render setVertexBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[0][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[0]) { [render setVertexBuffer:tlab offset:toff atIndex:2]; cur_rtlab[0] = 1; }
                        else [render setVertexBufferOffset:toff atIndex:2];
                    } else { [render setVertexBytes:bytes length:o[2] atIndex:2]; cur_rtlab[0] = 0; }
                    break;
                case 1:
                    if (o[3] && cur_rh[1][0] != o[3]) { [render setFragmentBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[1][0] = o[3]; }
                    if (o[4] && cur_rh[1][1] != o[4]) { [render setFragmentBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[1][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[1]) { [render setFragmentBuffer:tlab offset:toff atIndex:2]; cur_rtlab[1] = 1; }
                        else [render setFragmentBufferOffset:toff atIndex:2];
                    } else { [render setFragmentBytes:bytes length:o[2] atIndex:2]; cur_rtlab[1] = 0; }
                    break;
                case 2:
                    if (o[3] && cur_rh[2][0] != o[3]) { [render setMeshBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[2][0] = o[3]; }
                    if (o[4] && cur_rh[2][1] != o[4]) { [render setMeshBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[2][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[2]) { [render setMeshBuffer:tlab offset:toff atIndex:2]; cur_rtlab[2] = 1; }
                        else [render setMeshBufferOffset:toff atIndex:2];
                    } else { [render setMeshBytes:bytes length:o[2] atIndex:2]; cur_rtlab[2] = 0; }
                    break;
                case 3:
                    if (o[3] && cur_rh[3][0] != o[3]) { [render setObjectBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[3][0] = o[3]; }
                    if (o[4] && cur_rh[3][1] != o[4]) { [render setObjectBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[3][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[3]) { [render setObjectBuffer:tlab offset:toff atIndex:2]; cur_rtlab[3] = 1; }
                        else [render setObjectBufferOffset:toff atIndex:2];
                    } else { [render setObjectBytes:bytes length:o[2] atIndex:2]; cur_rtlab[3] = 0; }
                    break;
                default:
                    ok = 0;
                }
                break;
            }
            case K_DRAW:
                if (len != 6 || !render) { ok = 0; break; }
                render_dirty = 1;
                [render drawPrimitives:(MTLPrimitiveType)o[0] vertexStart:o[1] vertexCount:o[2] instanceCount:o[3] baseInstance:o[4]];
                break;
            case K_DRAW_INDEXED:
                if (len != 9 || !render) { ok = 0; break; }
                render_dirty = 1;
                [render drawIndexedPrimitives:(MTLPrimitiveType)o[0] indexCount:o[1]
                                    indexType:o[2] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                  indexBuffer:OBJ(o[3]) indexBufferOffset:o[4]
                                instanceCount:o[5] baseVertex:(NSInteger)o[6] baseInstance:o[7]];
                break;
            case K_UPLOAD:
                atomic_fetch_add(&cmd_upload, 1);
                if (len != 14) { ok = 0; break; }
                BLIT
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] sourceBytesPerRow:o[2] sourceBytesPerImage:o[3]
                          sourceSize:MTLSizeMake(o[10], o[11], o[12]) toTexture:TOBJ(o[4]) destinationSlice:o[6]
                    destinationLevel:o[5] destinationOrigin:MTLOriginMake(o[7], o[8], o[9])];
                break;
            case K_COPY_TEXTURE:
                atomic_fetch_add(&cmd_copytex, 1);
                if (len != 16) { ok = 0; break; }
                BLIT
                [blit copyFromTexture:TOBJ(o[0]) sourceSlice:o[1] sourceLevel:o[2] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toTexture:TOBJ(o[9]) destinationSlice:o[10]
                     destinationLevel:o[11] destinationOrigin:MTLOriginMake(o[12], o[13], o[14])];
                break;
            case K_DOWNLOAD:
                atomic_fetch_add(&cmd_download, 1);
                if (len != 14) { ok = 0; break; }
                BLIT
                [blit copyFromTexture:TOBJ(o[0]) sourceSlice:o[2] sourceLevel:o[1] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toBuffer:OBJ(o[9]) destinationOffset:o[10]
               destinationBytesPerRow:o[11] destinationBytesPerImage:o[12]];
                break;
            case K_VERTEX_BUFFERS: {
                if (len < 2 || !render || len != 2 + 4 * o[0]) { ok = 0; break; }
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *b = o + 1 + 4 * i;
                    [render setVertexBuffer:OBJ(b[1]) offset:b[2] attributeStride:b[3] atIndex:6 + b[0]];
                }
                break;
            }
            case K_DRAW_GEOMETRY: {
                if (len != 11 || !render) { ok = 0; break; }
                uint32_t count = (uint32_t)o[2], instances = (uint32_t)o[3];
                uint32_t vertices = (uint32_t)o[7], prims = (uint32_t)o[8];
                if (!count || !instances || !vertices || !prims) break;
                // {count, instances, first, base instance} drawn, {count,
                // instances, first index, base vertex, base instance} indexed.
                uint32_t args[5] = {count, instances, (uint32_t)o[4], (uint32_t)(o[0] ? o[5] : o[6]), (uint32_t)(o[0] ? o[6] : 0)};
                struct draw_info info = {
                    .index_type = (uint16_t)o[0], .topology = 3,
                    .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                    .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[9] ? o[9] : 1),
                    .index_buffer = o[1],
                };
                [render setObjectBytes:args length:sizeof(args) atIndex:4];
                [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                render_dirty = 1;
                [render drawMeshThreadgroups:MTLSizeMake((count + vertices - 1) / vertices, instances, 1)
                 threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                if (mq_on) mq_note(MQ_DIRECT, (u64)((count + vertices - 1) / vertices) * instances, prims);
                break;
            }
            case K_DRAW_MESH: {
                if (len != 7 || !render) { ok = 0; break; }
                const u64 dk = dmesh_seen++;
                {
                    // VICTORY_METAL_MESH_PULL: as for an indirect draw (K_INDIRECT).
                    const int was_pulled = pargs_pending;
                    pargs_pending = 0;
                    if (pull_dir && dk < dmesh && pull_dir[dk] > 0) {
                        PULL_DRAW(&pull_draws[pull_dir[dk] - 1]);
                        break;
                    }
                    if (pull_dir && dk < dmesh && pull_dir[dk] < 0) break; // no group: nothing to draw
                    if (was_pulled) { atomic_fetch_add(&pull_unplaced, 1); break; }
                }
                if (dm_role && dk < dmesh && dm_role[dk] < 0) break; // drawn by its run's merged draw
                if (dm_role && dk < dmesh && dm_role[dk] > 0) {
                    struct merge_run *mr = &merge_runs[dm_role[dk] - 1];
                    u64 table = scratch.gpuAddress + mr->table_off;
                    for (int st = 1; st <= 2; st++) {
                        const u64 *m = mr->margs[st];
                        if (m) merge_bind(render, st, tlab, tlab_ptr, &tlab_used, tlab_cap, cur_rtlab, cur_rh,
                                          (const void *)(uintptr_t)m[1], m[2], m[3], m[4], m[7], table);
                    }
                    [render useResource:scratch usage:MTLResourceUsageRead stages:MTLRenderStageMesh | MTLRenderStageFragment];
                    [render setRenderPipelineState:OBJ(mr->pipeline)];
                    if (mr->groups)
                        [render drawMeshThreadgroups:MTLSizeMake(mr->groups, 1, 1)
                         threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                           threadsPerMeshThreadgroup:MTLSizeMake(o[3], o[4], o[5])];
                    if (mq_on) mq_note(MQ_MERGED, mr->groups, o[3] * o[4] * o[5]);
                    // Back to the title's pipeline and the last draw's arguments, for what follows.
                    if (cur_rpipe) [render setRenderPipelineState:OBJ(cur_rpipe)];
                    for (int st = 1; st <= 2; st++) {
                        const u64 *la = last_args[st];
                        if (la) merge_bind(render, st, tlab, tlab_ptr, &tlab_used, tlab_cap, cur_rtlab, cur_rh,
                                           (const void *)(uintptr_t)la[1], la[2], la[3], la[4], ~0ull, 0);
                    }
                    render_dirty = 1;
                    break;
                }
                render_dirty = 1;
                [render drawMeshThreadgroups:MTLSizeMake(o[0], o[1], o[2])
                 threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(o[3], o[4], o[5])];
                if (mq_on) mq_note(MQ_DIRECT, o[0] * o[1] * o[2], o[3] * o[4] * o[5]);
                break;
            }
            case K_SYNC_DEPTH: {
                if (len != 6) { ok = 0; break; }
                u64 mode = o[0], w = o[3], h = o[4];
                if (!o[1] || !o[2] || !w || !h) break;
                if (mode < 6) {
                    atomic_fetch_add(&sync_depth_n[mode], 1);
                    atomic_fetch_add(&sync_depth_bytes, w * h * (mode <= 1 ? 2 : mode <= 3 ? 4 : 1));
                }
                if (mode == 1 || mode == 3 || mode == 5) {
                    // Depth/stencil -> color uint twin: compute read of depth/stencil is valid on Metal.
                    u64 pidx = mode == 1 ? 1 : (mode == 3 ? 2 : 3);
                    __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline(pidx);
                    if (!sp) break;
                    compute_cause = ENC_DEPTH_SYNC;
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    [compute setComputePipelineState:sp];
                    cur_cpipe = 0;
                    [compute setTexture:TOBJ(o[1]) atIndex:0];
                    [compute setTexture:TOBJ(o[2]) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((w + 7) / 8, (h + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                } else if (mode == 0 || mode == 2 || mode == 4) {
                    // Color uint twin -> depth/stencil: use blit via scratch buffer (Apple Silicon forbids
                    // compute shader writes directly to depth/stencil pixel formats).
                    __unsafe_unretained id<MTLTexture> sv = TOBJ(o[1]);
                    __unsafe_unretained id<MTLTexture> dv = TOBJ(o[2]);
                    __unsafe_unretained id<MTLTexture> st = sv.parentTexture ?: sv;
                    NSUInteger sl = sv.parentTexture ? sv.parentRelativeLevel : 0;
                    NSUInteger ss = sv.parentTexture ? sv.parentRelativeSlice : 0;
                    __unsafe_unretained id<MTLTexture> dt = dv.parentTexture ?: dv;
                    NSUInteger dl = dv.parentTexture ? dv.parentRelativeLevel : 0;
                    NSUInteger ds = dv.parentTexture ? dv.parentRelativeSlice : 0;
                    MTLPixelFormat dfmt = dt.pixelFormat;
                    MTLBlitOption bopt = MTLBlitOptionNone;
                    if (dfmt == MTLPixelFormatDepth32Float_Stencil8) {
                        bopt = (mode == 4) ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil;
                    }
                    if (mode == 0 && dfmt != MTLPixelFormatDepth16Unorm) {
                        // Upgraded D16 -> Depth32Float / Depth32Float_Stencil8: expand u16 to float32 in scratch.
                        __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline(0);
                        u64 bpr = ((w * 4) + 255ull) & ~255ull;
                        u64 bytes = bpr * h;
                        id<MTLBuffer> scratch = sp ? sync_depth_scratch_buf(bytes) : nil;
                        if (!scratch) break;
                        uint32_t stride = (uint32_t)(bpr / 4);
                        compute_cause = ENC_DEPTH_SYNC;
                        COMPUTE
                        if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        [compute setComputePipelineState:sp];
                        RESET_COMPUTE_CACHE();
                        [compute setTexture:sv atIndex:0];
                        [compute setBuffer:scratch offset:0 atIndex:0];
                        [compute setBytes:&stride length:sizeof(stride) atIndex:1];
                        [compute dispatchThreadgroups:MTLSizeMake((w + 7) / 8, (h + 7) / 8, 1)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        BLIT
                        [blit copyFromBuffer:scratch sourceOffset:0 sourceBytesPerRow:bpr sourceBytesPerImage:bytes
                                  sourceSize:MTLSizeMake(w, h, 1)
                                   toTexture:dt destinationSlice:ds destinationLevel:dl
                           destinationOrigin:MTLOriginMake(0, 0, 0) options:bopt];
                    } else {
                        u64 bpp = (mode == 0) ? 2 : (mode == 2 ? 4 : 1);
                        u64 bpr = ((w * bpp) + 255ull) & ~255ull;
                        u64 bytes = bpr * h;
                        id<MTLBuffer> scratch = sync_depth_scratch_buf(bytes);
                        if (!scratch) break;
                        BLIT
                        [blit copyFromTexture:st sourceSlice:ss sourceLevel:sl
                                 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                                     toBuffer:scratch destinationOffset:0
                         destinationBytesPerRow:bpr destinationBytesPerImage:bytes];
                        [blit copyFromBuffer:scratch sourceOffset:0 sourceBytesPerRow:bpr sourceBytesPerImage:bytes
                                  sourceSize:MTLSizeMake(w, h, 1)
                                   toTexture:dt destinationSlice:ds destinationLevel:dl
                           destinationOrigin:MTLOriginMake(0, 0, 0) options:bopt];
                    }
                }
                break;
            }
            case K_AMBIENT: {
                if (len != 10) { ok = 0; break; }
                __unsafe_unretained id<MTLComputePipelineState> ap = ambient_pipeline(o[0]);
                if (!ap || !ambient_cells || !ambient_points || !o[4] || !o[5] || !o[6]) break;
                static const MTLSize tgs[7] = {
                    {8, 4, 1}, {1, 1, 1}, {8, 4, 1}, {8, 2, 1}, {8, 8, 1}, {8, 8, 2}, {8, 8, 1}
                };
                compute_cause = ENC_CLEAR_UAV;
                COMPUTE
                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [compute setComputePipelineState:ap];
                RESET_COMPUTE_CACHE();
                [compute setBuffer:ambient_cells offset:0 atIndex:0];
                [compute setBuffer:ambient_points offset:0 atIndex:1];
                [compute setBytes:(const void *)(uintptr_t)o[7] length:o[8] atIndex:2];
                if (o[1]) [compute setTexture:TOBJ(o[1]) atIndex:0];
                if (o[2]) [compute setTexture:TOBJ(o[2]) atIndex:1];
                if (o[3]) [compute setTexture:TOBJ(o[3]) atIndex:2];
                [compute dispatchThreadgroups:MTLSizeMake(o[4], o[5], o[6])
                        threadsPerThreadgroup:tgs[o[0]]];
                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                compute_dirty = 0;
                break;
            }
            case K_CLEAR_UAV: {
                atomic_fetch_add(&cmd_clearuav, 1);
                if (len != 8) { ok = 0; break; }
                u64 mode = o[0];
                __unsafe_unretained id<MTLComputePipelineState> cp = clear_uav_pipeline(mode);
                if (!cp || !o[1]) break;
                struct clear_uav_args ca = {
                    .v = { (uint32_t)o[5], (uint32_t)(o[5] >> 32), (uint32_t)o[6], (uint32_t)(o[6] >> 32) },
                    .x0 = (uint32_t)o[2],
                    .y0 = (uint32_t)(o[2] >> 32),
                    .w = (uint32_t)o[3],
                    .h = (uint32_t)(o[3] >> 32),
                    .slices = (uint32_t)o[4],
                    .channels = (uint32_t)(o[3] >> 32),
                };
                if (mode == 0) {
                    if (!ca.w) break;
                    compute_cause = ENC_CLEAR_UAV;
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setBuffer:OBJ(o[1]) offset:o[2] atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((ca.w + 63) / 64, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    compute_dirty = 3;
                } else if (mode <= 10) {
                    if (!ca.w || !ca.h) break;
                    u64 z = (mode >= 4) ? (ca.slices ? ca.slices : 1) : 1;
                    compute_cause = ENC_CLEAR_UAV;
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:TOBJ(o[1]) atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:0];
                    if (mode <= 3) {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, 1)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    } else {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, z)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    }
                    compute_dirty = 3;
                }
                break;
            }
            case K_EXPAND_RECTS_INDIRECT: {
                if (len < 9 || !render) { ok = 0; break; }
                if (rect_scratch && rect_offs && rect_seen < rect_expands) {
                    [render setVertexBuffer:rect_scratch offset:rect_offs[rect_seen++] atIndex:6 + (o[0] & 0xffffffffu)];
                    rect_expanded_next = 1;
                }
                break;
            }
            default:
                ok = 0;
            }
            if (!ok) break;
            at += len;
        }
        END_COMPUTE
        END_BLIT
        END_RENDER
        // VICTORY_METAL_SPLIT_FNV: the clamped arguments of this command buffer's indirect dispatches, copied
        // after all of its work for the completed handler to count their thread groups.
        id<MTLBuffer> gq_buf = nil;
        if (ok && gq_n && gt_sb) {
            u64 bytes = 0;
            for (int q = 0; q < gq_n; q++) bytes += 20ull * gq[q].records;
            gq_buf = bytes ? [device newBufferWithLength:bytes options:MTLResourceStorageModeShared] : nil;
            if (gq_buf) {
                id<MTLBlitCommandEncoder> copy = [commands blitCommandEncoder];
                [copy waitForFence:fence];
                u64 to = 0;
                for (int q = 0; q < gq_n; q++) {
                    [copy copyFromBuffer:scratch sourceOffset:gq[q].off toBuffer:gq_buf destinationOffset:to size:20ull * gq[q].records];
                    to += 20ull * gq[q].records;
                }
                [copy endEncoding];
            }
        }
        if (!gq_buf) { free(gq); gq = NULL; gq_n = 0; }
        // The mesh draws' arguments (`mq_*`): the scratch up to the last of them, copied after all of the buffer's
        // work for the completed handler to read.
        id<MTLBuffer> mq_buf = nil;
        if (ok && mq_n && scratch) {
            u64 bytes = 0;
            for (int q = 0; q < mq_n; q++) if (mq[q].off + 12 > bytes) bytes = mq[q].off + 12;
            if (bytes > scratch.length) bytes = scratch.length;
            mq_buf = bytes ? [device newBufferWithLength:bytes options:MTLResourceStorageModeShared] : nil;
            if (mq_buf) {
                id<MTLBlitCommandEncoder> copy = [commands blitCommandEncoder];
                [copy waitForFence:fence];
                [copy copyFromBuffer:scratch sourceOffset:0 toBuffer:mq_buf destinationOffset:0 size:bytes];
                [copy endEncoding];
            }
        }
        if (!mq_buf) { free(mq); mq = NULL; mq_n = 0; }
#undef MQ_ADD
        free(clamped_at);
        free(merge_role);
        free(dm_role);
        free(pull_draws);
        free(pull_ind);
        free(pull_dir);
        free(pull_next);
        free(merge_runs);
        free(rect_offs);
#undef ED_POST
#undef RESET_COMPUTE_CACHE
#undef RESET_RENDER_CACHE
#undef END_COMPUTE
#undef END_BLIT
#undef END_RENDER
#undef COMPUTE
#undef BLIT
        if (!ok) {
            free(gq);
            free(mq);
            pull_seq = pull_seq_0;
            pfence_armed[0] = pfence_armed_0[0]; pfence_armed[1] = pfence_armed_0[1];
            a->bad = at;
            pthread_mutex_unlock(&submit_lock);
            return 0;
        }
        os_unfair_lock_lock(&residency_lock);
        if (res_batch() && res_pending_remove.count && now_ns() - res_last_flush > 500000000ull) {
            for (id o in res_pending_remove) [residency removeAllocation:o];
            [res_pending_remove removeAllObjects];
            res_last_flush = now_ns();
            residency_dirty = 1;
        }
        if (residency_dirty) {
            u64 rc0 = now_ns();
            [residency commit];
            if (res_batch()) { [residency requestResidency]; residency_unrequested = 0; }
            residency_dirty = 0;
            atomic_fetch_add(&res_commits, 1);
            atomic_fetch_add(&res_commit_ns, now_ns() - rc0);
            if (rs_on()) { atomic_fetch_add(&rs_ns[2], now_ns() - rc0); atomic_fetch_add(&rs_n[2], 1); }
        } else if (res_batch() && residency_unrequested) {
            // Committed by the background thread since: still to be asked for before this buffer goes.
            [residency requestResidency];
            residency_unrequested = 0;
        }
        os_unfair_lock_unlock(&residency_lock);
        u64 serial = ++last_serial;
        if (scratch_slot >= 0) scratch_serial[scratch_slot] = serial;
        if (tlab_slot >= 0) tlab_serial[tlab_slot] = serial;
        [commands encodeSignalEvent:event value:serial];
        struct gt_rec *gt_copy = NULL;
        if (gt_sb && gt_n) { gt_copy = malloc(gt_n * sizeof *gt_copy); memcpy(gt_copy, gt_rec, gt_n * sizeof *gt_copy); }
        int gt_count = gt_n, gt_missed = gt_untimed;
        double tl_commit = tl_on() ? tl_now() : 0;
        unsigned tl_nec = 0, tl_nd = 0, tl_ner = 0, tl_ndraw = 0;
        for (int q = 0; tl_commit > 0 && gt_copy && q < gt_count; q++) {
            if (gt_copy[q].kind == 0) { tl_nec++; tl_nd += gt_copy[q].calls; }
            else if (gt_copy[q].kind == 1) { tl_ner++; tl_ndraw += gt_copy[q].calls; }
        }
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            // Keep pooled scratch and TLAB buffers alive until the GPU finishes.
            (void)scratch;
            (void)tlab;
            if (gt_copy && gq && done.status == MTLCommandBufferStatusCompleted) {
                // Each record's thread groups (x, y, z first in its 20 bytes), to its encoder's.
                const uint8_t *g = gq_buf.contents;
                for (int q = 0; q < gq_n; q++) {
                    for (uint32_t r = 0; r < gq[q].records; r++, g += 20) {
                        const uint32_t *xyz = (const uint32_t *)(const void *)g;
                        if (gq[q].rec >= 0 && gq[q].rec < gt_count) gt_copy[gq[q].rec].groups += (u64)xyz[0] * xyz[1] * xyz[2];
                    }
                }
            }
            free(gq);
            if (mq) {
                if (done.status == MTLCommandBufferStatusCompleted) {
                    const uint8_t *base = mq_buf.contents;
                    const u64 length = mq_buf.length;
                    for (int q = 0; q < mq_n; q++) {
                        if (mq[q].off + 12 > length) continue;
                        const uint32_t *xyz = (const uint32_t *)(const void *)(base + mq[q].off);
                        mq_note((int)mq[q].kind, (u64)xyz[0] * xyz[1] * xyz[2], mq[q].threads);
                    }
                }
                free(mq);
            }
            if (mq_on) mq_say();
            if (pull_ring_buf) pull_say();
            mp_say();
            if (gt_copy) {
                if (done.status == MTLCommandBufferStatusCompleted) gt_account(gt_sb, gt_copy, gt_count, gt_missed, gt_q);
                free(gt_copy);
            }
            if (done.status == MTLCommandBufferStatusError && error_word) {
                atomic_fetch_add(error_word, 1);
                report_error(done, serial);
            }
            if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0)
                atomic_fetch_add(gpu_word, (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9));
            if (tl_commit > 0 && done.GPUEndTime > done.GPUStartTime) {
                double hdl = tl_now();
                os_unfair_lock_lock(&tl_lock);
                tl_ring[tl_head++ % 64] = (struct tl_ev){ serial, tl_commit, done.GPUStartTime, done.GPUEndTime, hdl, tl_nec, tl_nd, tl_ner, tl_ndraw };
                if (tl_slow && tl_head >= 40 && hdl - tl_slow_at > 0.12) { fprintf(stderr, "victory_metal: timeline SLOW FRAME (a present more than 45 ms after the one before)\n"); tl_dump(); tl_slow = 0; tl_last_dump = hdl; }
                else if (hdl - tl_last_dump > 60.0) { if (tl_last_dump > 0 && tl_head >= 40) tl_dump(); tl_last_dump = hdl; }
                os_unfair_lock_unlock(&tl_lock);
            }
            if (getenv("VICTORY_METAL_CPU_TIMES")) gap_note(done);
            if (!completion_word) return;
            u64 seen = atomic_load(completion_word);
            while (seen < serial && !atomic_compare_exchange_weak(completion_word, &seen, serial)) {}
        }];
        [commands commit];
        pthread_mutex_unlock(&submit_lock);
        a->serial = serial;
        a->ok = 1;
    }
    return 0;
}

// 8: waits until the GPU has finished serial `serial` or `timeout_ms` passed;
// `done` is the last serial finished.
struct wait_args { u64 serial, timeout_ms, done; };
static NTSTATUS wait_serial(void *p)
{
    struct wait_args *a = p;
    @autoreleasepool {
        u64 t0 = now_ns();
        [event waitUntilSignaledValue:a->serial timeoutMS:a->timeout_ms];
        // The event is signalled when the GPU finishes the command buffer; the completion word the caller
        // checks is set by the buffer's completed handler, a little later. Returning before it is set made
        // the completion thread loop at full speed (millions of calls a second, one core busy), so wait for
        // the word, sleeping in between, within the same timeout.
        static int early = -1;
        if (early < 0) { const char *e = getenv("VICTORY_METAL_COMPLETION_EARLY"); early = !(e && strcmp(e, "0") == 0); }
        if (completion_word && early && event.signaledValue >= a->serial) {
            // The event is the last thing in the buffer, signalled once its commands have run: the work up to
            // the signalled serial is done, so the word can move now instead of when the completed handler
            // gets to run (it sets it too, never lower). Saves the handler's delay on every fence the title waits for.
            u64 sig = event.signaledValue, seen = atomic_load(completion_word);
            while (seen < sig && !atomic_compare_exchange_weak(completion_word, &seen, sig)) {}
        } else if (completion_word && getenv("VICTORY_METAL_COMPLETION_SPIN") == NULL) {
            u64 limit = t0 + a->timeout_ms * 1000000ull;
            while (atomic_load(completion_word) < a->serial && now_ns() < limit) usleep(30);
        }
        a->done = event.signaledValue;
    }
    return 0;
}

// Private texture heap pools: separate long-lived render/depth targets (64 MiB
// heaps) from streamed CPU-fed textures (32 MiB heaps) so transient loading
// textures never pin render-target heaps and empty heaps reclaim cleanly.
// Smaller texture heaps fragment less: a heap goes back to the system once its
// last texture dies, so 16 MiB heaps empty out far more often than 64 MiB ones.
// VICTORY_METAL_TEX_HEAP_MB overrides (default 16).
static NSUInteger tex_heap_bytes(void)
{
    static NSUInteger v;
    if (!v) { const char *e = getenv("VICTORY_METAL_TEX_HEAP_MB"); int mb = e ? atoi(e) : 16; v = (NSUInteger)(mb < 4 ? 4 : mb > 64 ? 64 : mb) << 20; }
    return v;
}
static const NSUInteger RT_HEAP_BYTES = 64ull << 20;
static const NSUInteger TEX_HEAP_MAX_ALLOC = 64ull << 20;

static void prune_heap_pool_locked(NSMutableArray<id<MTLHeap>> *pool, NSUInteger keep)
{
    if (!pool || pool.count <= keep) return;
    for (NSInteger k = (NSInteger)pool.count - 1; k >= 0 && pool.count > keep; k--) {
        id<MTLHeap> eh = pool[(NSUInteger)k];
        if (eh.usedSize == 0) {
            os_unfair_lock_lock(&residency_lock);
            [residency removeAllocation:eh];
            residency_dirty = 1;
            os_unfair_lock_unlock(&residency_lock);
            [pool removeObjectAtIndex:(NSUInteger)k];
        }
    }
}

// Memory policy (24 GB Macs): VICTORY_METAL_BUDGET_GB caps the device's
// allocated size. Above it, empty heaps are given back at once (keep 0) instead
// of staying resident. VICTORY_METAL_KEEP_HEAPS=<tex>,<rt>,<buf> sets how many
// empty heaps each pool keeps below the budget (default 2,1,2).
static double budget_gb(void)
{
    static double v = -1;
    if (v < 0) { const char *e = getenv("VICTORY_METAL_BUDGET_GB"); v = e ? atof(e) : 0; }
    return v;
}
static int over_budget(void)
{
    double b = budget_gb();
    return b > 0 && device.currentAllocatedSize / 1073741824.0 > b;
}
static void keep_heaps(NSUInteger out[3])
{
    static NSUInteger k[3] = {2, 1, 2};
    static int init;
    if (!init) {
        init = 1;
        const char *e = getenv("VICTORY_METAL_KEEP_HEAPS");
        if (e) sscanf(e, "%lu,%lu,%lu", (unsigned long *)&k[0], (unsigned long *)&k[1], (unsigned long *)&k[2]);
    }
    int over = over_budget();
    for (int i = 0; i < 3; i++) out[i] = over ? 0 : k[i];
}

static void prune_empty_tex_heaps(void)
{
    static _Atomic u64 last_say;
    if (getenv("VICTORY_METAL_MEMLOG")) {
        u64 n = now_ns(), l = atomic_load(&last_say);
        if (n - l > 5000000000ull) { atomic_store(&last_say, n); say_memory("periodic"); }
    }
    NSUInteger keep[3];
    keep_heaps(keep);
    os_unfair_lock_lock(&tex_heap_lock);
    prune_heap_pool_locked(tex_heaps, keep[0]);
    prune_heap_pool_locked(rt_heaps, keep[1]);
    os_unfair_lock_unlock(&tex_heap_lock);
    os_unfair_lock_lock(&buf_heap_lock);
    prune_heap_pool_locked(buf_heaps, keep[2]);
    os_unfair_lock_unlock(&buf_heap_lock);
}

static id<MTLTexture> alloc_private_texture(MTLTextureDescriptor *d)
{
    MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:d];
    if (sa.size == 0 || sa.size > TEX_HEAP_MAX_ALLOC) return nil;
    int is_rt = (d.usage & MTLTextureUsageRenderTarget) != 0;
    os_unfair_lock_lock(&tex_heap_lock);
    if (!tex_heaps) tex_heaps = [NSMutableArray new];
    if (!rt_heaps) rt_heaps = [NSMutableArray new];
    NSMutableArray<id<MTLHeap>> *pool = is_rt ? rt_heaps : tex_heaps;
    NSUInteger heap_bytes = is_rt ? RT_HEAP_BYTES : tex_heap_bytes();
    id<MTLTexture> t = nil;
    NSUInteger count = pool.count;
    // First-fit from oldest heap so long-lived textures pack into early heaps
    // and newer heaps empty out cleanly after loading bursts.
    for (NSUInteger k = 0; k < count; k++) {
        id<MTLHeap> h = pool[k];
        if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
            t = [h newTextureWithDescriptor:d];
            if (t) break;
        }
    }
    if (!t) {
        { NSUInteger kp[3]; keep_heaps(kp); prune_heap_pool_locked(pool, is_rt ? kp[1] : kp[0]); }
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypeAutomatic;
        hd.storageMode = MTLStorageModePrivate;
        hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = sa.size > heap_bytes ? sa.size : heap_bytes;
        id<MTLHeap> h = [device newHeapWithDescriptor:hd];
        if (h) {
            make_resident(h);
            [pool addObject:h];
            t = [h newTextureWithDescriptor:d];
        }
    }
    os_unfair_lock_unlock(&tex_heap_lock);
    return t;
}

// 9: a texture, made resident. `usage` and `storage` are MTLTextureUsage and
// MTLStorageMode values; `resource_id` is its gpuResourceID for heap entries.
struct texture_args { u64 type, format, width, height, depth, layers, levels, samples, usage, storage, ok, handle, resource_id; };

static NTSTATUS make_texture(void *p)
{
    struct texture_args *a = p;
    @autoreleasepool {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = (MTLTextureType)a->type;
        d.pixelFormat = (MTLPixelFormat)a->format;
        d.width = a->width;
        d.height = a->height;
        d.depth = a->depth ? a->depth : 1;
        d.arrayLength = a->layers ? a->layers : 1;
        d.mipmapLevelCount = a->levels ? a->levels : 1;
        d.sampleCount = a->samples ? a->samples : 1;
        d.usage = (MTLTextureUsage)a->usage;
        d.storageMode = (MTLStorageMode)a->storage;
        d.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLTexture> t = nil;
        int pooled = 0;
        if (a->storage == MTLStorageModePrivate) {
            t = alloc_private_texture(d);
            pooled = (t != nil);
        }
        if (!t) t = [device newTextureWithDescriptor:d];
        if (!t) return 0;
        if (!pooled) { make_resident(t); atomic_fetch_add(&mem_tex, (long long)t.allocatedSize); }
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// 10: a sampler that heaps can hold. Filters, address modes and the compare
// function are MTLSampler* values; LOD clamps are float bits.
struct sampler_args { u64 min, mag, mip, u, v, w, compare, anisotropy, lod_min, lod_max, border, normalized, ok, handle, resource_id; };
static NTSTATUS make_sampler(void *p)
{
    struct sampler_args *a = p;
    @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = (MTLSamplerMinMagFilter)a->min;
        d.magFilter = (MTLSamplerMinMagFilter)a->mag;
        d.mipFilter = (MTLSamplerMipFilter)a->mip;
        d.sAddressMode = (MTLSamplerAddressMode)a->u;
        d.tAddressMode = (MTLSamplerAddressMode)a->v;
        d.rAddressMode = (MTLSamplerAddressMode)a->w;
        d.compareFunction = (MTLCompareFunction)a->compare;
        d.maxAnisotropy = a->anisotropy ? a->anisotropy : 1;
        float lod_min, lod_max;
        uint32_t bits = (uint32_t)a->lod_min;
        memcpy(&lod_min, &bits, 4);
        bits = (uint32_t)a->lod_max;
        memcpy(&lod_max, &bits, 4);
        d.lodMinClamp = lod_min;
        d.lodMaxClamp = lod_max;
        d.borderColor = (MTLSamplerBorderColor)a->border;
        d.normalizedCoordinates = a->normalized != 0;
        d.supportArgumentBuffers = YES;
        id<MTLSamplerState> s = [device newSamplerStateWithDescriptor:d];
        if (!s) return 0;
        a->resource_id = s.gpuResourceID._impl;
        a->handle = hand_out(s);
        a->ok = 1;
    }
    return 0;
}

// 11: copies bytes between PE memory and a region of a shared texture on the
// CPU: `write` 1 uploads from `memory`, 0 reads into it. For tests and shots;
// the GPU must not be using the texture.
struct region_args { u64 texture, write, level, slice, x, y, z, width, height, depth, memory, row_bytes, image_bytes, ok; };
static NTSTATUS texture_region(void *p)
{
    struct region_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLRegion r = MTLRegionMake3D(a->x, a->y, a->z, a->width, a->height, a->depth ? a->depth : 1);
        if (a->write)
            [t replaceRegion:r mipmapLevel:a->level slice:a->slice withBytes:(const void *)(uintptr_t)a->memory
                 bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes];
        else
            [t getBytes:(void *)(uintptr_t)a->memory bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes
                fromRegion:r mipmapLevel:a->level slice:a->slice];
        a->ok = 1;
    }
    return 0;
}

// 14: a view of a texture in another format, type, range of levels and
// slices, or channel order (`swizzle`: MTLTextureSwizzle red, green, blue,
// alpha in bytes 0-3; 0 keeps the identity).
struct view_args { u64 texture, format, type, level, levels, slice, slices, swizzle, ok, handle, resource_id; };
static NTSTATUS make_view(void *p)
{
    struct view_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLTextureSwizzleChannels s = MTLTextureSwizzleChannelsDefault;
        if (a->swizzle)
            s = MTLTextureSwizzleChannelsMake(a->swizzle & 0xff, a->swizzle >> 8 & 0xff, a->swizzle >> 16 & 0xff, a->swizzle >> 24 & 0xff);
        id<MTLTexture> v = [t newTextureViewWithPixelFormat:(MTLPixelFormat)a->format textureType:(MTLTextureType)a->type
                                                     levels:NSMakeRange(a->level, a->levels)
                                                     slices:NSMakeRange(a->slice, a->slices)
                                                    swizzle:s];
        if (!v) return 0;
        a->resource_id = v.gpuResourceID._impl;
        a->handle = hand_out(v);
        a->ok = 1;
    }
    return 0;
}

// 17: promotes texture `old` to `neu`, a texture of the same shape made with more usage (mac,
// VICTORY_METAL_RT_LAZY_USAGE): one command buffer, committed as serial `serial` after everything
// committed before it and ordered after it by the fence, copies every level and slice of `old` into
// `neu` (a cube's six faces per element, a 3D level's depth); then the `count` pairs of handles at
// `pairs` (old, new: the texture's own and each of its views') take effect (`remap`), still under the
// submit lock, so every stream submitted after this call uses `neu` where it names `old`. Both stay
// alive while the command buffer runs: it retains them. `neu` is a texture of its own, never
// aliasable: Metal never places it over `old`, which is alive until its handle is released.
struct promote_args { u64 old, neu, pairs, count, ok, serial; char err[128]; };
static NTSTATUS promote_texture(void *p)
{
    struct promote_args *a = p;
    @autoreleasepool {
        id<MTLTexture> from = OBJ(a->old), to = OBJ(a->neu);
        if (from.textureType != to.textureType || from.pixelFormat != to.pixelFormat || from.width != to.width
            || from.height != to.height || from.depth != to.depth || from.arrayLength != to.arrayLength
            || from.mipmapLevelCount != to.mipmapLevelCount || from.sampleCount != to.sampleCount) {
            SAY(a->err, "the textures differ in shape");
            return 0;
        }
        if (from.sampleCount > 1 || from.parentTexture || to.parentTexture) {
            SAY(a->err, "a multisample texture or a view");
            return 0;
        }
        if (from.isAliasable || to.isAliasable || (from.heap && from.heap == to.heap && from.heap.type == MTLHeapTypePlacement)) {
            SAY(a->err, "the textures may share memory");
            return 0;
        }
        MTLTextureType type = from.textureType;
        NSUInteger faces = (type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray) ? 6 : 1;
        NSUInteger slices = from.arrayLength * faces;
        const u64 *pairs = (const u64 *)(uintptr_t)a->pairs;
        pthread_mutex_lock(&submit_lock);
        recover_queue_locked();
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        [blit waitForFence:fence];
        for (NSUInteger level = 0; level < from.mipmapLevelCount; level++) {
            NSUInteger w = from.width >> level, h = from.height >> level, d = from.depth >> level;
            MTLSize size = MTLSizeMake(w ? w : 1, h ? h : 1, type == MTLTextureType3D ? (d ? d : 1) : 1);
            for (NSUInteger slice = 0; slice < slices; slice++)
                [blit copyFromTexture:from sourceSlice:slice sourceLevel:level sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:size toTexture:to destinationSlice:slice destinationLevel:level
                    destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        [blit updateFence:fence];
        if (rr_frag_level() >= 3) [blit updateFence:gfence];
        [blit endEncoding];
        os_unfair_lock_lock(&remap_lock);
        if (!remap_map) remap_map = [NSMutableDictionary new];
        for (u64 i = 0; i < a->count; i++) {
            NSNumber *k = @(pairs[2 * i]);
            if (!remap_map[k]) atomic_fetch_add(&remap_n, 1);
            remap_map[k] = OBJ(pairs[2 * i + 1]);
        }
        os_unfair_lock_unlock(&remap_lock);
        u64 serial = ++last_serial;
        [commands encodeSignalEvent:event value:serial];
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError && error_word) {
                atomic_fetch_add(error_word, 1);
                report_error(done, serial);
            }
            if (!completion_word) return;
            u64 seen = atomic_load(completion_word);
            while (seen < serial && !atomic_compare_exchange_weak(completion_word, &seen, serial)) {}
        }];
        [commands commit];
        pthread_mutex_unlock(&submit_lock);
        a->serial = serial;
        a->ok = 1;
    }
    return 0;
}

// 15: a typed buffer view: a texture buffer of `width` texels of `format`
// over `buffer` from byte `offset` (16-byte aligned), read and written by
// shaders. The converter takes a typed view's heap entry as {address,
// the texture buffer's resource id, length}; it applies no element offset
// of its own, so the view starts where the title's does.
struct buffer_view_args { u64 buffer, offset, width, format, bytes_per_texel, ok, handle, resource_id; };
static NTSTATUS make_buffer_view(void *p)
{
    struct buffer_view_args *a = p;
    @autoreleasepool {
        id<MTLBuffer> b = OBJ(a->buffer);
        MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:(MTLPixelFormat)a->format
                                                                                         width:a->width
                                                                               resourceOptions:b.resourceOptions
                                                                                         usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite];
        id<MTLTexture> t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        if (!t) return 0;
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// Shared buffer heap pool for PhysicalHeap sections <= 32 MiB (64 KiB aligned),
// keeping the residency set small even when the title allocates many small
// physical-page sections.
static const NSUInteger BUF_HEAP_BYTES = 256ull << 20;
static const NSUInteger BUF_HEAP_MAX_ALLOC = 32ull << 20;

// 16: allocates a shared, untracked Metal buffer of `len` bytes (zeroed) for
// backing a physical-page section, made resident (directly or via its heap).
struct new_buffer_args { u64 len, ok, handle, gpu, cpu; };
static NTSTATUS make_buffer(void *p)
{
    struct new_buffer_args *a = p;
    @autoreleasepool {
        if (a->len == 0) return 0;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b = nil;
        int pooled = 0;
        // Suballocate 64 KiB-multiple sections up to 32 MiB from 256 MiB shared
        // heaps; verify 16 KiB page alignment required by mach_vm_remap.
        if (a->len <= BUF_HEAP_MAX_ALLOC && (a->len & 0xffffull) == 0) {
            MTLSizeAndAlign sa = [device heapBufferSizeAndAlignWithLength:a->len options:opts];
            if (sa.size > 0 && sa.size <= BUF_HEAP_BYTES) {
                os_unfair_lock_lock(&buf_heap_lock);
                if (!buf_heaps) buf_heaps = [NSMutableArray new];
                NSUInteger count = buf_heaps.count;
                for (NSUInteger k = 0; k < count; k++) {
                    id<MTLHeap> h = buf_heaps[k];
                    if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                            break;
                        }
                    }
                }
                if (!b) {
                    { NSUInteger kp[3]; keep_heaps(kp); prune_heap_pool_locked(buf_heaps, kp[2]); }
                    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
                    hd.type = MTLHeapTypeAutomatic;
                    hd.storageMode = MTLStorageModeShared;
                    hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
                    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    hd.size = BUF_HEAP_BYTES;
                    id<MTLHeap> h = [device newHeapWithDescriptor:hd];
                    if (h) {
                        make_resident_now(h);
                        [buf_heaps addObject:h];
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                        }
                    }
                }
                os_unfair_lock_unlock(&buf_heap_lock);
            }
        }
        if (pooled) {
            // Reused heap regions are not guaranteed zeroed by Metal.
            memset(b.contents, 0, a->len);
        } else {
            b = [device newBufferWithLength:a->len options:opts];
            if (!b) return 0;
            atomic_fetch_add(&mem_buf, (long long)a->len);
            make_resident(b);
        }
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->cpu = (u64)(uintptr_t)b.contents;
        a->ok = 1;
    }
    return 0;
}

// VICTORY_METAL_CPU_TIMES=1: the time every call into this library takes on the calling thread, summed per
// entry and printed every 5 s with the call counts (threads overlap, so the sums can pass the wall time).
// For finding where a frame's CPU time goes when the GPU time does not explain it; off by default.
#define CT_N 18
static const char *const ct_names[CT_N] = { "init", "nop", "layer", "present", "wrap", "release", "pipeline", "submit", "wait", "texture", "sampler",
    "tex_region", "graphics", "depth", "view", "buffer_view", "buffer", "promote" };
static _Atomic u64 ct_ns[CT_N], ct_calls[CT_N], ct_last;
static int ct_on(void)
{
    static int on = -1;
    if (on < 0) on = getenv("VICTORY_METAL_CPU_TIMES") != NULL;
    return on;
}
static void ct_note(int i, u64 ns)
{
    atomic_fetch_add(&ct_ns[i], ns);
    atomic_fetch_add(&ct_calls[i], 1);
    u64 now = now_ns(), last = atomic_load(&ct_last);
    if (!last) { atomic_compare_exchange_strong(&ct_last, &last, now); return; }
    if (now - last < 5000000000ull || !atomic_compare_exchange_strong(&ct_last, &last, now)) return;
    // Room for every part below (about 1,400 bytes in all): a part that did not fit would leave `n` past the end.
    char line[4096]; int n = snprintf(line, sizeof line, "victory_metal: cpu in calls (5 s):");
    u64 submit_ns = 0, presents = 0;
    for (int k = 0; k < CT_N; k++) {
        u64 t = atomic_exchange(&ct_ns[k], 0), c = atomic_exchange(&ct_calls[k], 0);
        if (k == 7) submit_ns = t;
        if (k == 3) presents = c;
        if (c && k != 8 && n < (int)sizeof line - 60) n += snprintf(line + n, sizeof line - n, " %s %llu ms/%llu", ct_names[k], t / 1000000, c);
        else if (c && k == 8 && n < (int)sizeof line - 60) n += snprintf(line + n, sizeof line - n, " (wait %llu ms/%llu)", t / 1000000, c);
    }
    n += snprintf(line + n, sizeof line - n, " | wrap split: protect %llu ms newbuffer %llu ms resident %llu ms",
                  atomic_exchange(&wrap_split_ns[0], 0) / 1000000, atomic_exchange(&wrap_split_ns[1], 0) / 1000000, atomic_exchange(&wrap_split_ns[2], 0) / 1000000);
    n += snprintf(line + n, sizeof line - n, " | residency: lock wait %llu ms/%llu add %llu ms/%llu commit %llu ms/%llu bg commit %llu ms/%llu",
                  atomic_exchange(&rs_ns[0], 0) / 1000000, atomic_exchange(&rs_n[0], 0), atomic_exchange(&rs_ns[1], 0) / 1000000, atomic_exchange(&rs_n[1], 0),
                  atomic_exchange(&rs_ns[2], 0) / 1000000, atomic_exchange(&rs_n[2], 0),
                  atomic_exchange(&rs_ns[3], 0) / 1000000, atomic_exchange(&rs_n[3], 0));
    n += snprintf(line + n, sizeof line - n, " | dispatches %llu barriers sent %llu skipped %llu (with hints: of one scope %llu, for "
                  "resources %llu, none in compute %llu, none in render %llu)",
                  atomic_exchange(&disp_n, 0), atomic_exchange(&bar_sent, 0), atomic_exchange(&bar_skipped, 0),
                  atomic_exchange(&bar_narrow, 0), atomic_exchange(&bar_res, 0), atomic_exchange(&bar_no_compute, 0),
                  atomic_exchange(&bar_no_render, 0));
    {
        u64 ic[IC_COUNTERS];
        for (int q = 0; q < IC_COUNTERS; q++) ic[q] = atomic_exchange(&ic_n[q], 0);
        n += snprintf(line + n, sizeof line - n, " | indirect dispatch: clamp runs %llu (commands %llu; barriers before %llu after %llu, encoder splits %llu), "
                      "clamped commands %llu records %llu, direct commands %llu records %llu",
                      ic[IC_RUNS], ic[IC_JOBS], ic[IC_BAR_BEFORE], ic[IC_BAR_AFTER], ic[IC_SPLITS],
                      ic[IC_CLAMPED], ic[IC_CLAMPED_RECORDS], ic[IC_DIRECT], ic[IC_DIRECT_RECORDS]);
    }
    if (getenv("VICTORY_METAL_RR_FRAG_WAIT"))
        n += snprintf(line + n, sizeof line - n, " | passes waiting before fragment only %llu", atomic_exchange(&rr_frag_waits, 0));
    n += snprintf(line + n, sizeof line - n, " | encoders: compute %llu blit %llu (copy %llu fill %llu upload %llu copytex %llu download %llu clearuav %llu)",
                  atomic_exchange(&enc_compute, 0), atomic_exchange(&enc_blit, 0), atomic_exchange(&cmd_copy, 0), atomic_exchange(&cmd_fill, 0),
                  atomic_exchange(&cmd_upload, 0), atomic_exchange(&cmd_copytex, 0), atomic_exchange(&cmd_download, 0), atomic_exchange(&cmd_clearuav, 0));
    n += snprintf(line + n, sizeof line - n, " | compute encoders by cause: title %llu pass prep %llu indirect split %llu depth sync %llu clear uav %llu mesh pull %llu",
                  atomic_exchange(&enc_cause[ENC_TITLE], 0), atomic_exchange(&enc_cause[ENC_PASS_PREP], 0),
                  atomic_exchange(&enc_cause[ENC_INDIRECT_SPLIT], 0), atomic_exchange(&enc_cause[ENC_DEPTH_SYNC], 0),
                  atomic_exchange(&enc_cause[ENC_CLEAR_UAV], 0), atomic_exchange(&enc_cause[ENC_MESH_PULL], 0));
    n += snprintf(line + n, sizeof line - n, " | depth twin syncs u16->d %llu d->u16 %llu u32->d %llu d->u32 %llu u8->s %llu s->u8 %llu (%llu MB)",
                  atomic_exchange(&sync_depth_n[0], 0), atomic_exchange(&sync_depth_n[1], 0), atomic_exchange(&sync_depth_n[2], 0),
                  atomic_exchange(&sync_depth_n[3], 0), atomic_exchange(&sync_depth_n[4], 0), atomic_exchange(&sync_depth_n[5], 0),
                  atomic_exchange(&sync_depth_bytes, 0) >> 20);
    n += snprintf(line + n, sizeof line - n, " | passes %llu adjacent %llu same-targets %llu mergeable %llu (barrier between %llu)",
                  atomic_exchange(&bp_passes, 0), atomic_exchange(&bp_pairs, 0), atomic_exchange(&bp_same, 0), atomic_exchange(&bp_merge, 0), atomic_exchange(&bp_bar, 0));
    n += snprintf(line + n, sizeof line - n, " | pass pairs by what lies between (pairs/same targets/same and no clear):");
    for (int b = 0; b < BPB_KINDS; b++)
        n += snprintf(line + n, sizeof line - n, " %s %llu/%llu/%llu%s", bpb_name[b], atomic_exchange(&bpx_pairs[b], 0),
                      atomic_exchange(&bpx_same[b], 0), atomic_exchange(&bpx_merge[b], 0), b + 1 < BPB_KINDS ? "," : "");
    n += snprintf(line + n, sizeof line - n, "; passes continuing the one before %llu (with pass prep jobs %llu, 0.3 MP or more %llu), "
                  "targets of the pass before the last %llu",
                  atomic_exchange(&bpx_one, 0), atomic_exchange(&bpx_one_prep, 0), atomic_exchange(&bpx_one_big, 0), atomic_exchange(&bpx_aba, 0));
    if (merge_passes_level()) n += mp_text(line + n, sizeof line - n, " | ");
    u64 idle_ns = atomic_exchange(&gap_idle_ns, 0), commit_ns = atomic_exchange(&res_commit_ns, 0);
    u64 pgpu_ns = atomic_exchange(&present_gpu_ns, 0);
    n += snprintf(line + n, sizeof line - n, " | gpu busy %llu ms idle %llu ms (gaps>1ms %llu ms/%llu) in %llu CBs",
                  atomic_exchange(&gap_busy_ns, 0) / 1000000, idle_ns / 1000000,
                  atomic_exchange(&gap_big_ns, 0) / 1000000, atomic_exchange(&gap_big_n, 0), atomic_exchange(&gap_cbs, 0));
    n += snprintf(line + n, sizeof line - n, " | residency commits %llu (%llu ms)",
                  atomic_exchange(&res_commits, 0), commit_ns / 1000000);
    // Per presented frame, to set beside the frame summary's frame_ms and gpu_ms (whose gpu_ms leaves out the present):
    // frame_ms ~ gpu_ms + present gpu + gpu idle; submit is encoding and committing (with the wait for submit_lock).
    if (presents)
        n += snprintf(line + n, sizeof line - n, " | per frame (%llu presents): present gpu %.2f ms gpu idle %.2f ms submit %.2f ms residency commit %.2f ms",
                      presents, pgpu_ns / 1e6 / presents, idle_ns / 1e6 / presents, submit_ns / 1e6 / presents, commit_ns / 1e6 / presents);
    fprintf(stderr, "%s\n", line);
}
#define CT(i, fn) static NTSTATUS fn##_ct(void *p) { if (!ct_on()) return fn(p); u64 t = now_ns(); NTSTATUS r = fn(p); ct_note(i, now_ns() - t); return r; }
CT(0, init) CT(1, nop) CT(2, make_layer) CT(3, present) CT(4, wrap) CT(5, release_handle) CT(6, make_pipeline) CT(7, submit) CT(8, wait_serial)
CT(9, make_texture) CT(10, make_sampler) CT(11, texture_region) CT(12, make_graphics) CT(13, make_depth) CT(14, make_view) CT(15, make_buffer_view)
CT(16, make_buffer) CT(17, promote_texture)

__attribute__((visibility("default"))) const void *__wine_unix_call_funcs[] = {
    init_ct,
    nop_ct,
    make_layer_ct,
    present_ct,
    wrap_ct,
    release_handle_ct,
    make_pipeline_ct,
    submit_ct,
    wait_serial_ct,
    make_texture_ct,
    make_sampler_ct,
    texture_region_ct,
    make_graphics_ct,
    make_depth_ct,
    make_view_ct,
    make_buffer_view_ct,
    make_buffer_ct,
    promote_texture_ct,
};
OBJC
codesign -s - -f "$so" 2>/dev/null

"$cc" -O2 -shared -o "$dll" -x c - <<'C'
/* The PE side of the Metal bridge: nothing but a module for Wine to bind
   victory_metal.so to. VIctory finds the library's calls through ntdll. */
#include <windows.h>
BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    (void)instance; (void)reason; (void)reserved;
    return TRUE;
}
C
# Wine treats a PE file as builtin when "Wine builtin DLL" and a NUL are at
# offset 0x40 (server/mapping.c). That is in the DOS stub, before the PE
# header (its offset is the 32-bit word at 0x3c), which must start at 0x60
# or later for the 32 bytes to fit.
pe=$(od -An -t u4 -j 60 -N 4 "$dll" | tr -d ' ')
[ "$pe" -ge 96 ] || { echo "$dll: PE header at $pe, inside the builtin mark" >&2; exit 1; }
{ printf 'Wine builtin DLL'; head -c 16 /dev/zero; } | dd of="$dll" bs=1 seek=64 conv=notrunc 2>/dev/null
nm -gU "$so" | grep -q ___wine_unix_call_funcs || { echo "$so: no __wine_unix_call_funcs" >&2; exit 1; }
