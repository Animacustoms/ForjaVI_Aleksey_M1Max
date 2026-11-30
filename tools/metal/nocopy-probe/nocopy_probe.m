// NoCopy probes for the native Metal plan (docs/metal/BINDING_SYNC.md §4).
//
//   align  probe 1, second half: which pointer/length alignments
//          newBufferWithBytesNoCopy takes, for anonymous memory (VirtualAlloc)
//          and a MAP_SHARED file mapping (sections), and whether the GPU then
//          reads and writes the right bytes.
//   remap  probe 3: wrap a mapping, then replace the pages at that VA
//          (MAP_FIXED another section, munmap + mmap, decommit + recommit as
//          Wine does it). What do the GPU and the CPU see through the old
//          buffer, and where do GPU writes land?
//   poll   probe 4: a GPU store into a NoCopy buffer, followed by more work in
//          the same command buffer. Does a polling CPU see the value before
//          the command buffer completes, and how long after?
//
// Kernels are compiled at run time (no Xcode needed).
// Build: tools/metal/nocopy-probe/run.sh   (x86_64, the form victory.exe's dylib runs as)
// Run:   nocopy_probe [align] [remap] [poll]   (all three when none given)
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <QuartzCore/QuartzCore.h>
#include <mach/mach.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include <stdatomic.h>

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static NSString *const KERNELS = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void copy_words(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],\n"
"                       constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    if (i < n) dst[i] = src[i];\n"
"}\n"
"kernel void fill_words(device uint *dst [[buffer(0)]], constant uint &base [[buffer(1)]],\n"
"                       constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"    if (i < n) dst[i] = base + i;\n"
"}\n"
"kernel void store_value(device atomic_uint *flag [[buffer(0)]], constant uint &value [[buffer(1)]],\n"
"                        uint i [[thread_position_in_grid]]) {\n"
"    if (i == 0) atomic_store_explicit(flag, value, memory_order_relaxed);\n"
"}\n"
"kernel void store_then_spin(device atomic_uint *flag [[buffer(0)]], constant uint &value [[buffer(1)]],\n"
"                            device uint *sink [[buffer(2)]], constant uint &iters [[buffer(3)]],\n"
"                            uint i [[thread_position_in_grid]]) {\n"
"    if (i == 0) atomic_store_explicit(flag, value, memory_order_relaxed);\n"
"    uint x = i * 2654435761u;\n"
"    for (uint k = 0; k < iters; k++) x = x * 1664525u + 1013904223u;\n"
"    if (x == 0x12345678u) sink[i] = x;\n"
"}\n"
"kernel void spin(device uint *sink [[buffer(0)]], constant uint &iters [[buffer(1)]],\n"
"                 uint i [[thread_position_in_grid]]) {\n"
"    uint x = i * 2654435761u;\n"
"    for (uint k = 0; k < iters; k++) x = x * 1664525u + 1013904223u;\n"
"    if (x == 0x12345678u) sink[i] = x;\n"
"}\n";

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> p_copy, p_fill, p_store, p_store_spin, p_spin;

static id<MTLComputePipelineState> pipe_named(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
    if (!p) { fprintf(stderr, "pipeline %s: %s\n", name.UTF8String, err.description.UTF8String); exit(1); }
    return p;
}

static void dispatch1d(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, NSUInteger n) {
    [e setComputePipelineState:p];
    NSUInteger tg = MIN(p.maxTotalThreadsPerThreadgroup, (NSUInteger)256);
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

static const char *status_name(MTLCommandBufferStatus s) {
    switch (s) {
    case MTLCommandBufferStatusNotEnqueued: return "not enqueued";
    case MTLCommandBufferStatusEnqueued: return "enqueued";
    case MTLCommandBufferStatusCommitted: return "committed";
    case MTLCommandBufferStatusScheduled: return "scheduled";
    case MTLCommandBufferStatusCompleted: return "completed";
    case MTLCommandBufferStatusError: return "error";
    }
    return "?";
}

// GPU copies n words out of `src` (at byte offset) into a fresh shared buffer.
// Returns the buffer, or nil if the command buffer failed (reason printed).
static id<MTLBuffer> gpu_read(id<MTLBuffer> src, NSUInteger offset, uint32_t n) {
    id<MTLBuffer> dst = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
    memset(dst.contents, 0xEE, n * 4);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setBuffer:src offset:offset atIndex:0];
    [e setBuffer:dst offset:0 atIndex:1];
    [e setBytes:&n length:4 atIndex:2];
    dispatch1d(e, p_copy, n);
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("      GPU read failed: %s %s\n", status_name(cb.status), cb.error.localizedDescription.UTF8String);
        return nil;
    }
    return dst;
}

static BOOL gpu_fill(id<MTLBuffer> dstbuf, NSUInteger offset, uint32_t base, uint32_t n) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setBuffer:dstbuf offset:offset atIndex:0];
    [e setBytes:&base length:4 atIndex:1];
    [e setBytes:&n length:4 atIndex:2];
    dispatch1d(e, p_fill, n);
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        printf("      GPU write failed: %s %s\n", status_name(cb.status), cb.error.localizedDescription.UTF8String);
        return NO;
    }
    return YES;
}

// How many of n words equal base + i.
static uint32_t matching(const uint32_t *w, uint32_t base, uint32_t n) {
    uint32_t ok = 0;
    for (uint32_t i = 0; i < n; i++) ok += w[i] == base + i;
    return ok;
}

static void pattern(uint32_t *w, uint32_t base, size_t n) {
    for (size_t i = 0; i < n; i++) w[i] = base + (uint32_t)i;
}

static char tmpl[256];

static int new_file(size_t size) {
    snprintf(tmpl, sizeof tmpl, "%s/nocopy-probe-XXXXXX", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
    int fd = mkstemp(tmpl);
    if (fd < 0 || ftruncate(fd, size) != 0) { perror("file"); exit(1); }
    unlink(tmpl);
    return fd;
}

// A region whose base is aligned to `align`, with spare room after it.
static uint8_t *aligned_region(size_t size, size_t align, int shared_fd) {
    uint8_t *raw = mmap(NULL, size + align, PROT_NONE, MAP_ANON | MAP_PRIVATE, -1, 0);
    uint8_t *base = (uint8_t *)(((uintptr_t)raw + align - 1) & ~(uintptr_t)(align - 1));
    void *m = shared_fd >= 0
        ? mmap(base, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, shared_fd, 0)
        : mmap(base, size, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0);
    if (m != base) { perror("mmap"); exit(1); }
    return base;
}

// ---------------------------------------------------------------- align
static void probe_align(void) {
    printf("\n== align: newBufferWithBytesNoCopy pointer/length alignment\n");
    printf("   getpagesize %d, vm_page_size %zu, vm_kernel_page_size %zu\n",
           getpagesize(), (size_t)vm_page_size, (size_t)vm_kernel_page_size);
    const size_t REGION = 1 << 20, ALIGN = 1 << 16;
    const size_t offs[] = {0, 4096, 8192, 12288, 16384, 32768};
    const size_t lens[] = {4096, 8192, 12288, 16384, 20480, 65536};
    for (int kind = 0; kind < 2; kind++) {
        int fd = kind ? new_file(REGION) : -1;
        uint8_t *base = aligned_region(REGION, ALIGN, fd);
        printf("   %s (base %p)\n", kind ? "shared file mapping" : "anonymous private", base);
        printf("   %-8s", "off\\len");
        for (size_t j = 0; j < sizeof lens / sizeof *lens; j++) printf(" %8zuK", lens[j] / 1024);
        printf("\n");
        for (size_t i = 0; i < sizeof offs / sizeof *offs; i++) {
            printf("   %6zuK ", offs[i] / 1024);
            for (size_t j = 0; j < sizeof lens / sizeof *lens; j++) {
                uint8_t *p = base + offs[i];
                size_t len = lens[j];
                uint32_t n = (uint32_t)(len / 4);
                uint32_t pa = 0x10000000u + (uint32_t)(i << 20) + (uint32_t)(j << 16);
                pattern((uint32_t *)p, pa, n);
                id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:p length:len
                                                        options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                    deallocator:nil];
                if (!b) { printf(" %9s", "nil"); continue; }
                // GPU reads what the CPU wrote, then writes; the CPU checks it.
                id<MTLBuffer> r = gpu_read(b, 0, n);
                BOOL rd = r && matching(r.contents, pa, n) == n;
                BOOL wr = gpu_fill(b, 0, pa ^ 0x0F000000u, n) && matching((uint32_t *)p, pa ^ 0x0F000000u, n) == n;
                printf(" %9s", rd && wr ? "ok" : rd ? "ok/w-bad" : wr ? "r-bad/ok" : "bad");
                b = nil;
            }
            printf("\n");
        }
        munmap(base, REGION);
        if (fd >= 0) close(fd);
    }
}

// ---------------------------------------------------------------- remap
enum { RN = (256 << 10) / 4 };  // 256 KiB of words

static void remap_report(const char *what, id<MTLBuffer> buf, uint8_t *va, int fd_a, int fd_b) {
    uint32_t *w = (uint32_t *)va;
    id<MTLBuffer> r = gpu_read(buf, 0, RN);
    const uint32_t *g = r ? r.contents : NULL;
    printf("   %s\n", what);
    printf("      CPU at VA: A %u, B %u, C %u of %u   GPU via old buffer: A %u, B %u, C %u%s\n",
           matching(w, 0xA0000000u, RN), matching(w, 0xB0000000u, RN), matching(w, 0xC0000000u, RN), RN,
           g ? matching(g, 0xA0000000u, RN) : 0, g ? matching(g, 0xB0000000u, RN) : 0,
           g ? matching(g, 0xC0000000u, RN) : 0, g ? "" : " (read failed)");
    // Where does a GPU write through the old buffer land?
    if (gpu_fill(buf, 0, 0xD0000000u, RN)) {
        static uint32_t fa[RN], fb[RN];
        uint32_t in_a = 0, in_b = 0;
        if (fd_a >= 0 && pread(fd_a, fa, sizeof fa, 0) == sizeof fa) in_a = matching(fa, 0xD0000000u, RN);
        if (fd_b >= 0 && pread(fd_b, fb, sizeof fb, 0) == sizeof fb) in_b = matching(fb, 0xD0000000u, RN);
        printf("      GPU write via old buffer: seen at VA %u, in file A %u, in file B %u\n",
               matching(w, 0xD0000000u, RN), in_a, in_b);
    }
}

static void probe_remap(void) {
    printf("\n== remap: replacing the pages under a live NoCopy buffer (%u KiB)\n", RN * 4 / 1024);
    const size_t SZ = RN * 4, ALIGN = 1 << 16;
    MTLResourceOptions opt = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    // Case 1: section A mapped, then section B MAP_FIXED over it (no unmap in between).
    // Case 2: section A mapped, munmap, section B mapped at the same VA.
    for (int c = 1; c <= 2; c++) {
        int fa = new_file(SZ), fb = new_file(SZ);
        uint8_t *va = aligned_region(SZ, ALIGN, fa);
        pattern((uint32_t *)va, 0xA0000000u, RN);
        void *tmp = mmap(NULL, SZ, PROT_READ | PROT_WRITE, MAP_SHARED, fb, 0);
        pattern(tmp, 0xB0000000u, RN);
        munmap(tmp, SZ);
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:va length:SZ options:opt deallocator:nil];
        printf(" case %d: %s\n", c, c == 1 ? "section B MAP_FIXED over section A" : "munmap section A, then map section B at the same VA");
        remap_report("before (section A mapped)", buf, va, fa, fb);
        pattern((uint32_t *)va, 0xA0000000u, RN);
        if (c == 2 && munmap(va, SZ) != 0) printf("      munmap: %s\n", strerror(errno));
        void *m = mmap(va, SZ, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fb, 0);
        if (m != va) { printf("      mmap B at VA: %s\n", strerror(errno)); continue; }
        remap_report("after (section B at the VA)", buf, va, fa, fb);
        id<MTLBuffer> fresh = [dev newBufferWithBytesNoCopy:va length:SZ options:opt deallocator:nil];
        remap_report("a new buffer made after the remap", fresh, va, fa, fb);
        buf = nil; fresh = nil;
        munmap(va, SZ); close(fa); close(fb);
    }
    // Case 3: anonymous memory decommitted and recommitted the way Wine does
    // it (MAP_FIXED anonymous PROT_NONE over it, then mprotect RW), then refilled.
    {
        uint8_t *va = aligned_region(SZ, ALIGN, -1);
        pattern((uint32_t *)va, 0xA0000000u, RN);
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:va length:SZ options:opt deallocator:nil];
        printf(" case 3: anonymous memory, decommit (MAP_FIXED PROT_NONE) + recommit (mprotect RW), refilled with C\n");
        remap_report("before", buf, va, -1, -1);
        pattern((uint32_t *)va, 0xA0000000u, RN);
        void *m = mmap(va, SZ, PROT_NONE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0);
        if (m != va) printf("      decommit: %s\n", strerror(errno));
        if (mprotect(va, SZ, PROT_READ | PROT_WRITE) != 0) printf("      recommit: %s\n", strerror(errno));
        pattern((uint32_t *)va, 0xC0000000u, RN);
        remap_report("after", buf, va, -1, -1);
        id<MTLBuffer> fresh = [dev newBufferWithBytesNoCopy:va length:SZ options:opt deallocator:nil];
        remap_report("a new buffer made after the recommit", fresh, va, -1, -1);
        buf = nil; fresh = nil;
        munmap(va, SZ);
    }
    // Case 4: decommit with madvise only (MADV_FREE_REUSABLE then REUSE), pages kept.
    {
        uint8_t *va = aligned_region(SZ, ALIGN, -1);
        pattern((uint32_t *)va, 0xA0000000u, RN);
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:va length:SZ options:opt deallocator:nil];
        printf(" case 4: anonymous memory, madvise(MADV_FREE_REUSABLE) + MADV_FREE_REUSE, refilled with C\n");
        if (madvise(va, SZ, MADV_FREE_REUSABLE) != 0) printf("      madvise reusable: %s\n", strerror(errno));
        if (madvise(va, SZ, MADV_FREE_REUSE) != 0) printf("      madvise reuse: %s\n", strerror(errno));
        pattern((uint32_t *)va, 0xC0000000u, RN);
        remap_report("after", buf, va, -1, -1);
        buf = nil;
        munmap(va, SZ);
    }
}

// ---------------------------------------------------------------- poll
// Spin iterations that take about `ms` on the GPU, 1024 threads.
static uint32_t calibrate(double ms) {
    id<MTLBuffer> sink = [dev newBufferWithLength:1 << 16 options:MTLResourceStorageModePrivate];
    uint32_t iters = 1 << 16;
    for (int round = 0; round < 8; round++) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setBuffer:sink offset:0 atIndex:0];
        [e setBytes:&iters length:4 atIndex:1];
        dispatch1d(e, p_spin, 1024);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double t = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        if (t > ms * 0.8 && t < ms * 1.25) return iters;
        double f = ms / (t > 0.01 ? t : 0.01);
        if (f > 16) f = 16;
        iters = (uint32_t)MIN(iters * f, 1e9);
    }
    return iters;
}

typedef struct {
    double seen_ms, done_ms;  // from commit
    double gpu_start_ms;      // GPU start of the first command buffer, from commit
    BOOL seen_before_done;
    const char *status_when_seen;
} Poll;

// mode 0: store and spin in one dispatch
// mode 1: store dispatch, then a spin dispatch in the same encoder
// mode 2: store encoder, then a spin encoder in the same command buffer
// mode 3: store command buffer, then a spin command buffer (two commits)
static Poll poll_once(int mode, id<MTLBuffer> flagbuf, NSUInteger flag_off, uint32_t value, uint32_t iters,
                      id<MTLBuffer> sink) {
    volatile _Atomic uint32_t *flag = (volatile _Atomic uint32_t *)((uint8_t *)flagbuf.contents + flag_off);
    atomic_store(flag, 0);
    __block _Atomic int done = 0;
    __block double done_at = 0;
    id<MTLCommandBuffer> cb = [queue commandBuffer], cb2 = nil;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setBuffer:flagbuf offset:flag_off atIndex:0];
    [e setBytes:&value length:4 atIndex:1];
    if (mode == 0) {
        [e setBuffer:sink offset:0 atIndex:2];
        [e setBytes:&iters length:4 atIndex:3];
        dispatch1d(e, p_store_spin, 1024);
    } else {
        dispatch1d(e, p_store, 1);
        if (mode == 2) { [e endEncoding]; e = [cb computeCommandEncoder]; }
        if (mode == 3) { [e endEncoding]; cb2 = [queue commandBuffer]; e = [cb2 computeCommandEncoder]; }
        [e setBuffer:sink offset:0 atIndex:0];
        [e setBytes:&iters length:4 atIndex:1];
        dispatch1d(e, p_spin, 1024);
    }
    [e endEncoding];
    id<MTLCommandBuffer> last = cb2 ? cb2 : cb;
    [last addCompletedHandler:^(id<MTLCommandBuffer> b) { done_at = now_ms(); atomic_store(&done, 1); }];
    double t0 = now_ms();
    double h0 = CACurrentMediaTime();
    [cb commit];
    if (cb2) [cb2 commit];
    Poll p = {.seen_ms = -1, .done_ms = -1, .gpu_start_ms = 0, .seen_before_done = NO, .status_when_seen = "never"};
    for (;;) {
        if (atomic_load(flag) == value) {
            p.seen_ms = now_ms() - t0;
            p.seen_before_done = !atomic_load(&done) && last.status != MTLCommandBufferStatusCompleted;
            p.status_when_seen = status_name(last.status);
            break;
        }
        if (atomic_load(&done)) {
            // Completed without the CPU seeing it first: one last look.
            p.seen_ms = atomic_load(flag) == value ? now_ms() - t0 : -1;
            p.status_when_seen = "completed";
            break;
        }
        if (now_ms() - t0 > 5000) break;
    }
    [last waitUntilCompleted];
    while (!atomic_load(&done)) usleep(50);
    p.done_ms = done_at - t0;
    p.gpu_start_ms = (cb.GPUStartTime - h0) * 1e3;
    return p;
}

static void probe_poll(void) {
    printf("\n== poll: does the CPU see a GPU store before the command buffer completes?\n");
    uint32_t iters = calibrate(40.0);
    id<MTLBuffer> sink = [dev newBufferWithLength:1 << 16 options:MTLResourceStorageModePrivate];
    printf("   spin after the store: ~40 ms of GPU work (%u iterations x 1024 threads)\n", iters);
    // Flag in a plain shared buffer and in a NoCopy buffer over anonymous memory.
    size_t SZ = 1 << 16;
    uint8_t *mem = aligned_region(SZ, 1 << 16, -1);
    id<MTLBuffer> shared = [dev newBufferWithLength:SZ options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    id<MTLBuffer> nocopy = [dev newBufferWithBytesNoCopy:mem length:SZ
                                                 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                             deallocator:nil];
    const char *modes[] = {"store + spin, one dispatch", "store dispatch, spin dispatch", "store encoder, spin encoder",
                           "store cmdbuf, spin cmdbuf"};
    printf("   %-30s %-8s %6s %10s %10s %10s %10s\n", "where the store is", "buffer", "early", "GPU start", "seen ms", "done ms", "seen at");
    for (int mode = 0; mode < 4; mode++) {
        for (int b = 0; b < 2; b++) {
            id<MTLBuffer> fb = b ? nocopy : shared;
            int early = 0, runs = 8;
            double seen = 0, done = 0, seen_max = 0, start = 0;
            const char *st = "";
            for (int r = 0; r < runs; r++) {
                Poll p = poll_once(mode, fb, 256, 0x5EED0000u + r + 1, iters, sink);
                early += p.seen_before_done;
                seen += p.seen_ms; done += p.done_ms; start += p.gpu_start_ms;
                if (p.seen_ms > seen_max) seen_max = p.seen_ms;
                st = p.status_when_seen;
            }
            printf("   %-30s %-8s %3d/%-2d %10.2f %10.2f %10.2f %10s\n", modes[mode], b ? "NoCopy" : "shared", early, runs,
                   start / runs, seen / runs, done / runs, st);
        }
    }
    munmap(mem, SZ);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal device\n"); return 1; }
        queue = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:KERNELS options:nil error:&err];
        if (!lib) { fprintf(stderr, "kernels: %s\n", err.description.UTF8String); return 1; }
        p_copy = pipe_named(lib, @"copy_words");
        p_fill = pipe_named(lib, @"fill_words");
        p_store = pipe_named(lib, @"store_value");
        p_store_spin = pipe_named(lib, @"store_then_spin");
        p_spin = pipe_named(lib, @"spin");
        int translated = 0;
        size_t sz = sizeof translated;
        sysctlbyname("sysctl.proc_translated", &translated, &sz, NULL, 0);
        printf("nocopy_probe on %s, %s\n", dev.name.UTF8String, translated ? "x86_64 under Rosetta" : "native arm64");
        BOOL all = argc < 2;
        for (int i = 1; i < argc || all; i++) {
            const char *w = all ? NULL : argv[i];
            if (all || !strcmp(w, "align")) probe_align();
            if (all || !strcmp(w, "remap")) probe_remap();
            if (all || !strcmp(w, "poll")) probe_poll();
            if (all) break;
        }
    }
    return 0;
}
