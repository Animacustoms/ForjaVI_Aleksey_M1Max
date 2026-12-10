#!/bin/sh
# Measures how D3DMetal sizes the outputs of mesh shaders: the probe in
# crates/victory-shader/src/emit/mesh_probe_tests.rs, run under Wine. It
# needs no game and no game data, and opens no window.
# Usage: tools/macos/mesh-probe.sh [file of signature lines]
# Without a file it measures the probe's built-in sweep. The table goes to
# standard output and to target/mesh-probe/table.txt; the probe's output
# with D3DMetal's own messages is kept in target/mesh-probe/output.log.
# WINE names the wine binary (one with D3DMetal, as for victory.sh) and
# WINEPREFIX the prefix (default target/wineprefix-probe).
# VICTORY_MESH_PROBE_DRAW=1 also draws with each line's pipeline.
#
# tools/macos/mesh-probe.sh cost [frames]
# What a mesh draw costs this Mac's GPU against a vertex draw of the same
# triangles, in Metal itself: no Wine, no game, no window (the program is
# built here from the source below, into target/mesh-probe/mesh-cost). A
# frame is 30 render passes of 1280x720, each after a small compute encoder
# and ordered by one fence, as the native backend orders its encoders
# (tools/macos/metal-bridge.sh). Each pass draws D draws of G thread groups
# of 128 threads, 42 small triangles a group, as: vertex draws; mesh draws
# whose program asks for its declared maxima (128 primitives, the ones past
# 42 with all indices 0, as victory-shader's mesh_prologue does) or for the
# 42 it writes; and both again through indirect arguments. Per pass, the
# median over the frames (default 120): the GPU time from the compute
# encoder's end to the pass's vertex stage start (the gap the backend's
# VICTORY_METAL_GPU_TIMES lines show before mesh passes), the vertex stage,
# the time between the stages, the fragment stage, and the command buffer's
# GPU time divided by its passes (which needs no stage timestamps). The
# table goes to standard output and target/mesh-probe/cost.txt.
#
# tools/macos/mesh-probe.sh gap [frames]
# The same program, one thing changed at a time from 32 indirect mesh draws
# of 16 groups a pass, to find what moves the gap before a mesh pass: the
# indirect arguments written by a kernel in the encoder before the pass (in
# a buffer Metal tracks, or one it does not, after a memory barrier, as the
# backend's clamp writes its scratch); eight mesh pipelines taking turns;
# more draws of fewer groups; draws with no group; five colour targets and
# a depth target, loaded and stored; an object and mesh pipeline (as the
# converter's geometry emulation); and 64 or 512 rounds of arithmetic a
# thread, against vertex draws doing the same. The compute column is the
# encoder before the pass. The table: target/mesh-probe/gap.txt.
#
# tools/macos/mesh-probe.sh pull [frames]
# The same program again: the mesh draws against the same triangles made by
# a kernel of ours in the compute encoder before the pass (a thread a vertex,
# its position into a scratch buffer and its primitive's three indices into
# another, both untracked as the backend's scratch) and drawn as indexed
# vertex draws whose vertex program only reads the position. The kernel runs
# as a dispatch a draw (in a serial or a concurrent encoder) or as one
# dispatch for all the draws of the pass. The
# compute column holds the kernel's time. The table: target/mesh-probe/pull.txt.
#
# tools/macos/mesh-probe.sh payload [frames]
# The mesh draws against the kernel and indexed vertex draws with vertices
# of a title's size: a position and 6 or 12 more float4 a vertex (112 and
# 208 bytes; the translated mesh programs of the title declare 16 to 272,
# half of them 104 or less, nine in ten 200 or less) and a draw number a
# primitive (the only per-primitive output they have), which the kernel
# writes into each vertex (16 bytes more in the scratch) for a flat input of
# the fragment program. Every output reaches the fragment program. The
# table: target/mesh-probe/payload.txt.
set -e
cd "$(dirname "$0")/../.."
ROOT="$PWD"
if [ "$1" = cost ] || [ "$1" = gap ] || [ "$1" = pull ] || [ "$1" = payload ]; then
    OUT="$ROOT/target/mesh-probe"
    mkdir -p "$OUT"
    /usr/bin/clang -O2 -fobjc-arc -Wall -o "$OUT/mesh-cost" -x objective-c - -framework Metal -framework Foundation <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// One Metal library: a vertex program and mesh programs that draw the same small triangles (42 a group of 128
// threads, each thread a vertex and a primitive, as victory-shader's mesh programs), with `work` rounds of
// arithmetic a thread to stand for a title's vertex work; eight mesh programs that differ by a constant (so they
// are eight pipelines); an object and mesh pair (the converter's geometry emulation runs both stages); a kernel
// that writes indirect arguments as the backend's clamp does; a small kernel for the encoder before each pass.
static NSString *const source = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Params { uint real; uint tris; uint draw; uint work; };\n"
// `payload` puts definitions of ATTRS (float4 a vertex beside the position) and the A_ lists before this source.
"#ifndef ATTRS\n"
"#define ATTRS 0\n"
"#define A_FIELDS\n"
"#define A_FILL(v, pos)\n"
"#define A_SUM(in) float4(0.0)\n"
"#define A_STORE(verts, at, pos)\n"
"#define A_LOAD(v, verts, at)\n"
"#endif\n"
"#define STRIDE (ATTRS > 0 ? ATTRS + 2 : 1)\n"
"struct V { float4 pos [[position]]; A_FIELDS };\n"
"struct VP { float4 pos [[position]]; A_FIELDS uint draw [[flat]]; };\n"
"#if ATTRS > 0\n"
"struct Prim { float4 shade; uint draw; };\n"
"#else\n"
"struct Prim { float4 shade; };\n"
"#endif\n"
"struct Payload { uint group; };\n"
"static float4 corner(uint group, uint draw, uint tri, uint k, uint work) {\n"
"    uint cell = (group * 131u + draw * 977u + tri * 7u) & 0xffffu;\n"
"    float x = float(cell & 255u) / 128.0 - 1.0, y = float(cell >> 8) / 128.0 - 1.0, a = 0.0;\n"
"    for (uint i = 0; i < work; i++) a += sin(float(i + tri) * 0.37 + a);\n"
"    return float4(x + (k == 1 ? 0.005 : 0.0), y + (k == 2 ? 0.008 : 0.0), 0.5 + a * 1e-9, 1.0);\n"
"}\n"
"static V vert_of(float4 pos) { V v; v.pos = pos; A_FILL(v, pos) return v; }\n"
"static Prim prim_of(uint draw) {\n"
"    Prim pr; pr.shade = float4(1.0);\n"
"#if ATTRS > 0\n"
"    pr.draw = draw;\n"
"#endif\n"
"    return pr;\n"
"}\n"
"[[vertex]] V vs(uint vid [[vertex_id]], uint iid [[instance_id]], constant Params &p [[buffer(0)]]) {\n"
"    return vert_of(corner(iid, p.draw, vid / 3, vid % 3, p.work));\n"
"}\n"
"using Mesh = metal::mesh<V, Prim, 128, 128, topology::triangle>;\n"
"#define BODY(GROUP, SALT) \\\n"
"    if (tid == 0) out.set_primitive_count(p.real ? p.tris : 128); \\\n"
"    out.set_vertex(tid, vert_of(corner(GROUP, p.draw + SALT, tid / 3, tid % 3, p.work))); \\\n"
"    out.set_primitive(tid, prim_of(p.draw)); \\\n"
"    bool live = tid < p.tris; \\\n"
"    out.set_index(3 * tid, live ? 3 * tid : 0); \\\n"
"    out.set_index(3 * tid + 1, live ? 3 * tid + 1 : 0); \\\n"
"    out.set_index(3 * tid + 2, live ? 3 * tid + 2 : 0);\n"
"#define MS(N) [[mesh]] void ms##N(Mesh out, uint tid [[thread_index_in_threadgroup]], \\\n"
"    uint3 at [[threadgroup_position_in_grid]], constant Params &p [[buffer(0)]]) { BODY(at.x, N##u) }\n"
"MS(0) MS(1) MS(2) MS(3) MS(4) MS(5) MS(6) MS(7)\n"
"[[object]] void os(object_data Payload &pl [[payload]], mesh_grid_properties grid,\n"
"                   uint3 at [[threadgroup_position_in_grid]]) {\n"
"    pl.group = at.x; grid.set_threadgroups_per_grid(uint3(1, 1, 1));\n"
"}\n"
"[[mesh]] void ms_after_object(Mesh out, const object_data Payload &pl [[payload]], uint tid [[thread_index_in_threadgroup]],\n"
"                              constant Params &p [[buffer(0)]]) { BODY(pl.group, 0u) }\n"
"[[fragment]] float4 fs() { return float4(1.0); }\n"
"#if ATTRS > 0\n"
"struct MeshIn { V v; Prim p; };\n"
"[[fragment]] float4 fs_mesh(MeshIn in [[stage_in]]) { return float4(1.0) + A_SUM(in.v) * 1e-6 + float(in.p.draw & 1u) * 1e-6; }\n"
"[[fragment]] float4 fs_pull(VP in [[stage_in]]) { return float4(1.0) + A_SUM(in) * 1e-6 + float(in.draw & 1u) * 1e-6; }\n"
"#endif\n"
"[[kernel]] void tick(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = i; }\n"
"[[kernel]] void clamp_args(device const uint *asked [[buffer(0)]], device uint *args [[buffer(1)]],\n"
"                           uint i [[thread_position_in_grid]]) {\n"
"    args[5 * i] = min(asked[5 * i], 65535u); args[5 * i + 1] = 1; args[5 * i + 2] = 1;\n"
"}\n"
// `pull`: the mesh program's work as a kernel (a thread a vertex and a primitive, as BODY), into scratch buffers;
// `groups` parts one dispatch's groups into draws (one dispatch a pass), `vbase` is the first group slot of a
// dispatch of one draw, `istride` the indices a group has (its maxima, or the ones it writes).
"struct PullParams { uint real; uint tris; uint draw; uint work; uint groups; uint vbase; uint istride; uint pad; };\n"
"[[kernel]] void mesh_k(device float4 *verts [[buffer(0)]], device uint *idx [[buffer(1)]], constant PullParams &p [[buffer(2)]],\n"
"                       uint3 at [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
"    uint slot = p.vbase + at.x, v0 = slot * 128u;\n"
"    float4 pos = corner(at.x % p.groups, p.draw + at.x / p.groups, tid / 3, tid % 3, p.work);\n"
"    uint va = (v0 + tid) * STRIDE;\n"
"    verts[va] = pos; A_STORE(verts, va, pos)\n"
"#if ATTRS > 0\n"
"    verts[va + ATTRS + 1] = float4(float(p.draw + at.x / p.groups));\n"
"#endif\n"
"    if (3u * tid < p.istride) {\n"
"        bool live = tid < p.tris; uint o = slot * p.istride + 3u * tid;\n"
"        idx[o] = live ? v0 + 3u * tid : v0; idx[o + 1] = live ? v0 + 3u * tid + 1u : v0; idx[o + 2] = live ? v0 + 3u * tid + 2u : v0;\n"
"    }\n"
"}\n"
"[[vertex]] V vsp(uint vid [[vertex_id]], const device float4 *verts [[buffer(1)]]) { V v; v.pos = verts[vid]; return v; }\n"
"#if ATTRS > 0\n"
"[[vertex]] VP vspf(uint vid [[vertex_id]], const device float4 *verts [[buffer(1)]]) {\n"
"    VP v; uint va = vid * STRIDE; v.pos = verts[va]; A_LOAD(v, verts, va) v.draw = uint(verts[va + ATTRS + 1].x); return v;\n"
"}\n"
"#endif\n";

enum { PASSES = 30, TRIS = 42, THREADS = 128, MAX_DRAWS = 512 };

// A case: how each pass's draws are drawn.
struct probe {
    const char *name;
    int mesh;      // 0 vertex draws, 1 mesh draws
    int indirect;  // the groups come from an indirect buffer
    int written;   // the mesh program asks for the primitives it writes, not its maxima
    int draws, groups;
    int work;      // rounds of arithmetic a thread
    int gpu_args;  // 0 arguments written once by the CPU; 1 by a kernel in the encoder before each pass (a buffer Metal
                   // tracks); 2 the same in a buffer it does not track, after a memory barrier, as the backend's scratch
    int pipelines; // mesh pipelines the draws take turns with (1 to 8)
    int targets;   // colour targets (1, or 5 with a depth target), all loaded and stored
    int object;    // the object and mesh pipeline
    int empty;     // every n-th draw has no group (0: none)
    int pull;      // the triangles by a kernel of ours and indexed vertex draws: 1 a dispatch a draw, 2 one dispatch a pass,
                   // 3 a dispatch a draw in a concurrent encoder (the dispatches write apart)
    int attrs;     // float4 a vertex beside the position, and a draw number a primitive (0: the position only)
};

static int by_value(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double median(double *v, int n) { if (n <= 0) return 0; qsort(v, (size_t)n, sizeof *v, by_value); return v[n / 2]; }

static id<MTLDevice> device;
static id<MTLLibrary> lib;
static id<MTLCounterSet> stamps;
static double ns_per_tick = 1.0;

static void formats(MTLRenderPipelineColorAttachmentDescriptorArray *colors, int targets)
{
    for (int i = 0; i < targets; i++) colors[i].pixelFormat = MTLPixelFormatRGBA8Unorm;
}

static void run(const struct probe *q, int frames, int header)
{
    NSError *error = nil;
    // The library: the one made at the start, or with `attrs` one whose vertices carry that many float4 more.
    id<MTLLibrary> L = lib;
    const NSUInteger stride = q->attrs > 0 ? (NSUInteger)q->attrs + 2 : 1;
    if (q->attrs > 0) {
        NSMutableString *fields = [NSMutableString string], *fill = [NSMutableString string], *sum = [NSMutableString string];
        NSMutableString *store = [NSMutableString string], *load = [NSMutableString string];
        for (int k = 0; k < q->attrs; k++) {
            [fields appendFormat:@"float4 a%d; ", k];
            [fill appendFormat:@"v.a%d = (pos) * %d.0 * 0.01; ", k, k + 1];
            [sum appendFormat:@"%s(in).a%d", k ? " + " : "", k];
            [store appendFormat:@"verts[(at) + %d] = (pos) * %d.0 * 0.01; ", k + 1, k + 1];
            [load appendFormat:@"v.a%d = verts[(at) + %d]; ", k, k + 1];
        }
        NSString *head = [NSString stringWithFormat:@"#define ATTRS %d\n#define A_FIELDS %@\n#define A_FILL(v, pos) %@\n#define A_SUM(in) (%@)\n"
                          "#define A_STORE(verts, at, pos) %@\n#define A_LOAD(v, verts, at) %@\n", q->attrs, fields, fill, sum, store, load];
        L = [device newLibraryWithSource:[head stringByAppendingString:source] options:nil error:&error];
        if (!L) { printf("%-44s library: %s\n", q->name, error.localizedDescription.UTF8String); return; }
    }
    const int targets = q->targets > 1 ? q->targets : 1, depth = targets > 1;
    id<MTLRenderPipelineState> pipes[8] = {nil};
    const int npipes = !q->mesh || q->object ? 1 : q->pipelines > 1 ? (q->pipelines > 8 ? 8 : q->pipelines) : 1;
    if (!q->mesh) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [L newFunctionWithName:q->pull ? (q->attrs > 0 ? @"vspf" : @"vsp") : @"vs"];
        d.fragmentFunction = [L newFunctionWithName:q->pull && q->attrs > 0 ? @"fs_pull" : @"fs"];
        formats(d.colorAttachments, targets);
        if (depth) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        pipes[0] = [device newRenderPipelineStateWithDescriptor:d error:&error];
    } else for (int i = 0; i < npipes; i++) {
        MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
        if (q->object) {
            d.objectFunction = [L newFunctionWithName:@"os"];
            d.meshFunction = [L newFunctionWithName:@"ms_after_object"];
            d.payloadMemoryLength = 16;
            d.maxTotalThreadsPerObjectThreadgroup = 1;
        } else d.meshFunction = [L newFunctionWithName:[NSString stringWithFormat:@"ms%d", i]];
        d.fragmentFunction = [L newFunctionWithName:q->attrs > 0 ? @"fs_mesh" : @"fs"];
        formats(d.colorAttachments, targets);
        if (depth) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        d.maxTotalThreadsPerMeshThreadgroup = THREADS;
        pipes[i] = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
    }
    for (int i = 0; i < npipes; i++) if (!pipes[i]) { printf("%-44s pipeline: %s\n", q->name, error.localizedDescription.UTF8String); return; }
    id<MTLComputePipelineState> tick = [device newComputePipelineStateWithFunction:[L newFunctionWithName:@"tick"] error:&error];
    id<MTLComputePipelineState> clamp = [device newComputePipelineStateWithFunction:[L newFunctionWithName:@"clamp_args"] error:&error];
    id<MTLTexture> color[8] = {nil}, zbuf = nil;
    for (int i = 0; i < targets; i++) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1280 height:720 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget; td.storageMode = MTLStorageModePrivate;
        color[i] = [device newTextureWithDescriptor:td];
    }
    if (depth) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:1280 height:720 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget; td.storageMode = MTLStorageModePrivate;
        zbuf = [device newTextureWithDescriptor:td];
    }
    const int draws = q->draws > MAX_DRAWS ? MAX_DRAWS : q->draws;
    id<MTLBuffer> scratch = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> asked = [device newBufferWithLength:20 * MAX_DRAWS options:MTLResourceStorageModeShared];
    id<MTLBuffer> args = [device newBufferWithLength:20 * MAX_DRAWS
                                             options:MTLResourceStorageModeShared | (q->gpu_args == 2 ? MTLResourceHazardTrackingModeUntracked : 0)];
    for (int d = 0; d < MAX_DRAWS; d++) {
        const uint32_t g = q->empty && d % q->empty == 0 ? 0 : (uint32_t)q->groups;
        uint32_t *a = (uint32_t *)asked.contents + 5 * d, *b = (uint32_t *)args.contents + 5 * d;
        a[0] = g; a[1] = 1; a[2] = 1; b[0] = g; b[1] = 1; b[2] = 1;
    }
    // `pull`: a group slot a (draw, group), reused by every pass (the fence orders them).
    const NSUInteger istride = q->written ? 3 * TRIS : 3 * THREADS, slots = (NSUInteger)draws * (NSUInteger)q->groups;
    id<MTLComputePipelineState> meshk = nil;
    id<MTLBuffer> pverts = nil, pidx = nil, iargs = nil;
    if (q->pull) {
        meshk = [device newComputePipelineStateWithFunction:[L newFunctionWithName:@"mesh_k"] error:&error];
        if (!meshk) { printf("%-44s kernel: %s\n", q->name, error.localizedDescription.UTF8String); return; }
        pverts = [device newBufferWithLength:slots * THREADS * 16 * stride options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        pidx = [device newBufferWithLength:slots * istride * 4 options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        iargs = [device newBufferWithLength:20 * MAX_DRAWS options:MTLResourceStorageModeShared];
        for (int d = 0; d < draws; d++) {
            uint32_t *a = (uint32_t *)iargs.contents + 5 * d;
            a[0] = (uint32_t)((NSUInteger)q->groups * istride); a[1] = 1; a[2] = (uint32_t)((NSUInteger)d * (NSUInteger)q->groups * istride); a[3] = 0; a[4] = 0;
        }
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLFence> fence = [device newFence];
    const int total = frames * PASSES;
    double *gap = calloc((size_t)total, sizeof(double)), *vtx = calloc((size_t)total, sizeof(double)), *mid = calloc((size_t)total, sizeof(double));
    double *frag = calloc((size_t)total, sizeof(double)), *comp = calloc((size_t)total, sizeof(double)), *whole = calloc((size_t)frames, sizeof(double));
    int n = 0, nw = 0;
    for (int f = 0; f < frames + 10; f++) @autoreleasepool {
        id<MTLCounterSampleBuffer> sb = nil;
        if (stamps) {
            MTLCounterSampleBufferDescriptor *sd = [MTLCounterSampleBufferDescriptor new];
            sd.counterSet = stamps; sd.storageMode = MTLStorageModeShared; sd.sampleCount = 6 * PASSES;
            sb = [device newCounterSampleBufferWithDescriptor:sd error:nil];
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        for (int p = 0; p < PASSES; p++) {
            // The encoder before the pass: a small dispatch, and with `gpu_args` the kernel that writes the pass's
            // indirect arguments (after a memory barrier where Metal does not track the buffer).
            MTLComputePassDescriptor *cd = [MTLComputePassDescriptor computePassDescriptor];
            cd.dispatchType = q->pull == 3 ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
            if (sb) {
                cd.sampleBufferAttachments[0].sampleBuffer = sb;
                cd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 6 * p;
                cd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 6 * p + 1;
            }
            id<MTLComputeCommandEncoder> c = [cb computeCommandEncoderWithDescriptor:cd];
            [c waitForFence:fence];
            [c setComputePipelineState:tick];
            [c setBuffer:scratch offset:0 atIndex:0];
            [c dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            if (q->gpu_args) {
                if (q->gpu_args == 2) [c memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [c setComputePipelineState:clamp];
                [c setBuffer:asked offset:0 atIndex:0];
                [c setBuffer:args offset:0 atIndex:1];
                [c dispatchThreadgroups:MTLSizeMake((NSUInteger)(draws + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            if (q->pull) {
                [c setComputePipelineState:meshk];
                [c setBuffer:pverts offset:0 atIndex:0];
                [c setBuffer:pidx offset:0 atIndex:1];
                if (q->pull == 2) {
                    uint32_t pp[8] = {(uint32_t)q->written, TRIS, (uint32_t)(p * 64), (uint32_t)q->work, (uint32_t)q->groups, 0, (uint32_t)istride, 0};
                    [c setBytes:pp length:sizeof pp atIndex:2];
                    [c dispatchThreadgroups:MTLSizeMake(slots, 1, 1) threadsPerThreadgroup:MTLSizeMake(THREADS, 1, 1)];
                } else for (int d = 0; d < draws; d++) {
                    uint32_t pp[8] = {(uint32_t)q->written, TRIS, (uint32_t)(p * 64 + d), (uint32_t)q->work, ~0u, (uint32_t)(d * q->groups), (uint32_t)istride, 0};
                    [c setBytes:pp length:sizeof pp atIndex:2];
                    [c dispatchThreadgroups:MTLSizeMake((NSUInteger)q->groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(THREADS, 1, 1)];
                }
            }
            [c updateFence:fence];
            [c endEncoding];
            MTLRenderPassDescriptor *rd = [MTLRenderPassDescriptor renderPassDescriptor];
            for (int i = 0; i < targets; i++) {
                rd.colorAttachments[i].texture = color[i];
                rd.colorAttachments[i].loadAction = p ? MTLLoadActionLoad : MTLLoadActionClear;
                rd.colorAttachments[i].storeAction = MTLStoreActionStore;
            }
            if (depth) {
                rd.depthAttachment.texture = zbuf;
                rd.depthAttachment.loadAction = p ? MTLLoadActionLoad : MTLLoadActionClear;
                rd.depthAttachment.storeAction = MTLStoreActionStore;
                rd.depthAttachment.clearDepth = 1.0;
            }
            if (sb) {
                rd.sampleBufferAttachments[0].sampleBuffer = sb;
                rd.sampleBufferAttachments[0].startOfVertexSampleIndex = 6 * p + 2;
                rd.sampleBufferAttachments[0].endOfVertexSampleIndex = 6 * p + 3;
                rd.sampleBufferAttachments[0].startOfFragmentSampleIndex = 6 * p + 4;
                rd.sampleBufferAttachments[0].endOfFragmentSampleIndex = 6 * p + 5;
            }
            id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:rd];
            const MTLRenderStages all = MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh;
            [r waitForFence:fence beforeStages:all];
            if (q->gpu_args == 2) [r useResource:args usage:MTLResourceUsageRead stages:MTLRenderStageMesh | MTLRenderStageFragment];
            int bound = -1;
            for (int d = 0; d < draws; d++) {
                const int pi = d % npipes;
                if (pi != bound) { [r setRenderPipelineState:pipes[pi]]; bound = pi; }
                uint32_t prm[4] = {(uint32_t)q->written, TRIS, (uint32_t)(p * 64 + d), (uint32_t)q->work};
                const NSUInteger groups = q->empty && d % q->empty == 0 ? 0 : (NSUInteger)q->groups;
                if (q->pull) {
                    if (!d) [r setVertexBuffer:pverts offset:0 atIndex:1];
                    if (q->indirect)
                        [r drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32 indexBuffer:pidx indexBufferOffset:0
                                  indirectBuffer:iargs indirectBufferOffset:20 * (NSUInteger)d];
                    else
                        [r drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:groups * istride indexType:MTLIndexTypeUInt32
                                     indexBuffer:pidx indexBufferOffset:(NSUInteger)d * groups * istride * 4];
                } else if (!q->mesh) {
                    if (!groups) continue;
                    [r setVertexBytes:prm length:sizeof prm atIndex:0];
                    [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 * TRIS instanceCount:groups];
                } else {
                    [r setMeshBytes:prm length:sizeof prm atIndex:0];
                    if (q->indirect)
                        [r drawMeshThreadgroupsWithIndirectBuffer:args indirectBufferOffset:20 * (NSUInteger)d
                                      threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1) threadsPerMeshThreadgroup:MTLSizeMake(THREADS, 1, 1)];
                    else if (groups)
                        [r drawMeshThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                          threadsPerMeshThreadgroup:MTLSizeMake(THREADS, 1, 1)];
                }
            }
            [r updateFence:fence afterStages:all];
            [r endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { printf("%-44s a command buffer failed: %s\n", q->name, cb.error.localizedDescription.UTF8String); return; }
        if (f < 10) continue; // warm-up
        whole[nw++] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / PASSES;
        if (!sb) continue;
        NSData *data = [sb resolveCounterRange:NSMakeRange(0, 6 * PASSES)];
        if (!data || data.length < 8 * 6 * PASSES) continue;
        const uint64_t *t = data.bytes;
        for (int p = 0; p < PASSES; p++) {
            const uint64_t cs = t[6 * p], ce = t[6 * p + 1], vs = t[6 * p + 2], ve = t[6 * p + 3], fs = t[6 * p + 4], fe = t[6 * p + 5];
            if (!cs || !ce || !vs || !ve || !fs || !fe || ce == ~0ull || vs == ~0ull || ve == ~0ull || fs == ~0ull || fe == ~0ull) continue;
            comp[n] = ce > cs ? (double)(ce - cs) * ns_per_tick / 1e3 : 0;
            gap[n] = vs > ce ? (double)(vs - ce) * ns_per_tick / 1e3 : 0;
            vtx[n] = ve > vs ? (double)(ve - vs) * ns_per_tick / 1e3 : 0;
            mid[n] = fs > ve ? (double)(fs - ve) * ns_per_tick / 1e3 : 0;
            frag[n] = fe > fs ? (double)(fe - fs) * ns_per_tick / 1e3 : 0;
            n++;
        }
    }
    if (header) printf("%-44s %5s %6s %8s %8s %8s %8s %8s %11s\n", "case", "draws", "groups", "compute", "gap", "vertex", "between", "fragment", "buffer/pass");
    printf("%-44s %5d %6d %8.1f %8.1f %8.1f %8.1f %8.1f %11.1f\n", q->name, draws, q->groups, median(comp, n), median(gap, n), median(vtx, n),
           median(mid, n), median(frag, n), median(whole, nw));
    fflush(stdout);
    free(gap); free(vtx); free(mid); free(frag); free(comp); free(whole);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        const int gap_cases = argc > 1 && !strcmp(argv[1], "gap");
        const int pull_cases = argc > 1 && !strcmp(argv[1], "pull");
        const int payload_cases = argc > 1 && !strcmp(argv[1], "payload");
        int frames = argc > 2 ? atoi(argv[2]) : 120;
        if (frames < 20) frames = 20;
        device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "no Metal device\n"); return 1; }
        if ([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
            for (id<MTLCounterSet> cs in device.counterSets) if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) stamps = cs;
        NSError *error = nil;
        lib = [device newLibraryWithSource:source options:nil error:&error];
        if (!lib) { fprintf(stderr, "library: %s\n", error.localizedDescription.UTF8String); return 1; }
        // GPU timestamps to nanoseconds, from two samples of both clocks.
        MTLTimestamp cpu0 = 0, gpu0 = 0, cpu1 = 0, gpu1 = 0;
        [device sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
        usleep(300000);
        [device sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
        if (gpu1 > gpu0) ns_per_tick = (double)(cpu1 - cpu0) / (double)(gpu1 - gpu0);
        printf("%s; %d frames of %d passes of 1280x720; %d triangles a group of %d threads; microseconds a pass (medians): the encoder before the "
               "pass, from its end to the pass's vertex stage start, the vertex stage, between the stages, the fragment stage, and the command "
               "buffer's GPU time by its passes\n", device.name.UTF8String, frames, PASSES, TRIS, THREADS);
        if (!stamps) printf("no stage timestamps on this device: only the command buffers' GPU time\n");
        int header = 1;
        if (payload_cases) {
            // Three shapes of a pass, each with the position only, 112-byte and 208-byte vertices: mesh draws, the
            // kernel as a dispatch a draw in a concurrent encoder, and as one dispatch a pass (the fields of `pull`'s
            // cases, then `attrs`).
            static const int attrs_of[3] = {0, 6, 12};
            static const struct probe shapes[3] = {
                {"32x16",                 0, 1, 0,  32,  16,  0, 0, 1, 1, 0, 0, 0, 0},
                {"32x128",                0, 1, 0,  32, 128,  0, 0, 1, 1, 0, 0, 0, 0},
                {"128x4, 5 targets, w64", 0, 1, 0, 128,   4, 64, 0, 1, 5, 0, 0, 0, 0},
            };
            static const char *const ways[3] = {"mesh indirect", "pull, concurrent", "pull, one dispatch"};
            static char names[27][64];
            int k = 0;
            for (int sh = 0; sh < 3; sh++) for (int a = 0; a < 3; a++) for (int w = 0; w < 3; w++, k++) {
                struct probe q = shapes[sh];
                snprintf(names[k], sizeof names[k], "%s, %d B, %s", ways[w], 16 + 16 * attrs_of[a], shapes[sh].name);
                q.name = names[k]; q.mesh = w == 0; q.pull = w == 1 ? 3 : w == 2 ? 2 : 0; q.attrs = attrs_of[a];
                run(&q, frames, header); header = 0;
            }
            return 0;
        }
        if (pull_cases) {
            // Mesh draws against the kernel and indexed vertex draws, the same triangles (the fields of `gap`'s
            // cases, then `pull`).
            static const struct probe pulls[] = {
                {"vertex",                                      0, 0, 0,  32,  16,   0, 0, 1, 1, 0, 0, 0},
                {"mesh indirect (the base)",                    1, 1, 0,  32,  16,   0, 0, 1, 1, 0, 0, 0},
                {"pull, a dispatch a draw",                     0, 0, 0,  32,  16,   0, 0, 1, 1, 0, 0, 1},
                {"pull, a dispatch a draw, indirect draws",     0, 1, 0,  32,  16,   0, 0, 1, 1, 0, 0, 1},
                {"pull, one dispatch a pass",                   0, 0, 0,  32,  16,   0, 0, 1, 1, 0, 0, 2},
                {"pull, one dispatch a pass, written counts",   0, 0, 1,  32,  16,   0, 0, 1, 1, 0, 0, 2},
                {"mesh indirect, 1 draw of 1 group",            1, 1, 0,   1,   1,   0, 0, 1, 1, 0, 0, 0},
                {"pull, 1 draw of 1 group",                     0, 1, 0,   1,   1,   0, 0, 1, 1, 0, 0, 1},
                {"mesh indirect, 128 draws of 4 groups",        1, 1, 0, 128,   4,   0, 0, 1, 1, 0, 0, 0},
                {"pull, 128 draws of 4, a dispatch a draw",     0, 1, 0, 128,   4,   0, 0, 1, 1, 0, 0, 1},
                {"pull, 128 draws of 4, one dispatch",          0, 1, 0, 128,   4,   0, 0, 1, 1, 0, 0, 2},
                {"mesh indirect, 512 draws of 1 group",         1, 1, 0, 512,   1,   0, 0, 1, 1, 0, 0, 0},
                {"pull, 512 draws of 1, a dispatch a draw",     0, 1, 0, 512,   1,   0, 0, 1, 1, 0, 0, 1},
                {"pull, 512 draws of 1, one dispatch",          0, 1, 0, 512,   1,   0, 0, 1, 1, 0, 0, 2},
                {"mesh indirect, 32 draws of 128 groups",       1, 1, 0,  32, 128,   0, 0, 1, 1, 0, 0, 0},
                {"pull, 32 draws of 128, a dispatch a draw",    0, 1, 0,  32, 128,   0, 0, 1, 1, 0, 0, 1},
                {"pull, 32 draws of 128, one dispatch",         0, 1, 0,  32, 128,   0, 0, 1, 1, 0, 0, 2},
                {"pull, 32 draws of 128, one, written counts",  0, 1, 1,  32, 128,   0, 0, 1, 1, 0, 0, 2},
                {"mesh indirect, 512 rounds of work",           1, 1, 0,  32,  16, 512, 0, 1, 1, 0, 0, 0},
                {"pull, 512 rounds, a dispatch a draw",         0, 1, 0,  32,  16, 512, 0, 1, 1, 0, 0, 1},
                {"pull, 512 rounds, one dispatch",              0, 1, 0,  32,  16, 512, 0, 1, 1, 0, 0, 2},
                {"mesh indirect, 5 colour targets and depth",   1, 1, 0,  32,  16,   0, 0, 1, 5, 0, 0, 0},
                {"pull, 5 colour targets and depth",            0, 1, 0,  32,  16,   0, 0, 1, 5, 0, 0, 1},
                {"mesh: 128 draws of 4, 5 targets, work 64",    1, 1, 0, 128,   4,  64, 0, 1, 5, 0, 0, 0},
                {"pull: the same, a dispatch a draw",           0, 1, 0, 128,   4,  64, 0, 1, 5, 0, 0, 1},
                {"pull: the same, one dispatch",                0, 1, 0, 128,   4,  64, 0, 1, 5, 0, 0, 2},
                {"pull: the same, a dispatch a draw, concurrent", 0, 1, 0, 128, 4,  64, 0, 1, 5, 0, 0, 3},
                {"pull, 512 draws of 1, concurrent",            0, 1, 0, 512,   1,   0, 0, 1, 1, 0, 0, 3},
                {"pull, 512 rounds, a dispatch a draw, concurrent", 0, 1, 0, 32, 16, 512, 0, 1, 1, 0, 0, 3},
                {"pull, one dispatch a pass (again)",           0, 0, 0,  32,  16,   0, 0, 1, 1, 0, 0, 2},
                {"pull, one dispatch a pass, written (again)",  0, 0, 1,  32,  16,   0, 0, 1, 1, 0, 0, 2},
            };
            for (size_t i = 0; i < sizeof pulls / sizeof pulls[0]; i++) { run(&pulls[i], frames, header); header = 0; }
            return 0;
        }
        if (!gap_cases) {
            static const char *const names[5] = {"vertex", "mesh, maxima", "mesh, written", "mesh indirect, maxima", "mesh indirect, written"};
            static const int draws_of[] = {1, 4, 32}, groups_of[] = {1, 16, 128};
            for (int mode = 0; mode < 5; mode++) for (int di = 0; di < 3; di++) for (int gi = 0; gi < 3; gi++) {
                struct probe q = { names[mode], mode != 0, mode >= 3, mode == 2 || mode == 4, draws_of[di], groups_of[gi], 0, 0, 1, 1, 0, 0 };
                run(&q, frames, header); header = 0;
            }
            return 0;
        }
        // One thing changed at a time from "mesh indirect, maxima, 32 draws of 16 groups" (name, mesh, indirect, written,
        // draws, groups, work, gpu_args, pipelines, targets, object, empty).
        static const struct probe cases[] = {
            {"vertex",                                      0, 0, 0,  32, 16,   0, 0, 1, 1, 0, 0},
            {"mesh indirect (the base)",                    1, 1, 0,  32, 16,   0, 0, 1, 1, 0, 0},
            {"base, arguments by a kernel, tracked",        1, 1, 0,  32, 16,   0, 1, 1, 1, 0, 0},
            {"base, arguments by a kernel, untracked",      1, 1, 0,  32, 16,   0, 2, 1, 1, 0, 0},
            {"base, 8 pipelines in turn",                   1, 1, 0,  32, 16,   0, 0, 8, 1, 0, 0},
            {"base, 128 draws of 4 groups",                 1, 1, 0, 128,  4,   0, 0, 1, 1, 0, 0},
            {"base, 512 draws of 1 group",                  1, 1, 0, 512,  1,   0, 0, 1, 1, 0, 0},
            {"base, 512 draws, 8 pipelines, kernel args",   1, 1, 0, 512,  1,   0, 2, 8, 1, 0, 0},
            {"base, every 3rd draw empty",                  1, 1, 0,  32, 16,   0, 0, 1, 1, 0, 3},
            {"base, 5 colour targets and depth",            1, 1, 0,  32, 16,   0, 0, 1, 5, 0, 0},
            {"vertex, 5 colour targets and depth",          0, 0, 0,  32, 16,   0, 0, 1, 5, 0, 0},
            {"object and mesh pipeline, direct",            1, 0, 0,  32, 16,   0, 0, 1, 1, 1, 0},
            {"vertex, 64 rounds of work",                   0, 0, 0,  32, 16,  64, 0, 1, 1, 0, 0},
            {"base, 64 rounds of work",                     1, 1, 0,  32, 16,  64, 0, 1, 1, 0, 0},
            {"vertex, 512 rounds of work",                  0, 0, 0,  32, 16, 512, 0, 1, 1, 0, 0},
            {"base, 512 rounds of work",                    1, 1, 0,  32, 16, 512, 0, 1, 1, 0, 0},
            {"base, 512 rounds, written counts",            1, 1, 1,  32, 16, 512, 0, 1, 1, 0, 0},
            {"all: 128 draws, 8 pipes, kernel, 5 targets, work 64", 1, 1, 0, 128, 4, 64, 2, 8, 5, 0, 3},
        };
        for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) { run(&cases[i], frames, header); header = 0; }
    }
    return 0;
}
OBJC
    "$OUT/mesh-cost" "$1" ${2:+"$2"} | tee "$OUT/$1.txt"
    exit 0
fi
# Homebrew's rustup is keg-only (see test-wine.sh).
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
WINE="${WINE:-$HOME/Library/Caches/victory-macos/target/wine-cx/bin/wine}"
[ -x "$WINE" ] || { echo "set WINE to a wine binary with D3DMetal" >&2; exit 1; }
TARGET=x86_64-pc-windows-gnullvm
OUT="$ROOT/target/mesh-probe"
mkdir -p "$OUT"
# The test binary, from the line cargo prints for it.
EXE="$(cargo test --no-run -p victory-shader --lib --target "$TARGET" 2>&1 |
    sed -n 's/^ *Executable unittests src\/lib.rs (\(.*\))$/\1/p')"
[ -f "$ROOT/$EXE" ] || { echo "the test binary did not build: cargo test --no-run -p victory-shader --lib --target $TARGET" >&2; exit 1; }
# A game running on the same GPU needs most of the memory: wait for it.
while pgrep -f 'release/victory\.exe' > /dev/null; do
    echo "mesh-probe.sh: victory.exe is running; waiting for it to end" >&2
    sleep 60
done
windows() { printf 'Z:%s' "$1" | tr / '\\'; }
export WINEPREFIX="${WINEPREFIX:-$ROOT/target/wineprefix-probe}"
export WINEDEBUG="${WINEDEBUG:--all}"
# No Mono or Gecko install prompts and no crash dialog (as test-wine.sh),
# and D3DMetal's D3D12 (as victory.sh).
export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d;d3d12,d3d12core,dxgi=b${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
: > "$OUT/output.log"
rm -f "$OUT/table.txt"
# D3DMetal prints its messages on the Unix standard output: the probe
# reads them back from this file.
VICTORY_MESH_PROBE_LOG="$(windows "$OUT/output.log")"
VICTORY_MESH_PROBE_OUT="$(windows "$OUT/table.txt")"
export VICTORY_MESH_PROBE_LOG VICTORY_MESH_PROBE_OUT
if [ -n "$1" ]; then
    VICTORY_MESH_PROBE_SIGS="$(windows "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")")"
    export VICTORY_MESH_PROBE_SIGS
fi
"$WINE" "$ROOT/$EXE" --ignored --exact \
    emit::mesh_probe_tests::gpu::mesh_output_sizes_as_d3dmetal_counts_them \
    --test-threads=1 --nocapture >> "$OUT/output.log" 2>&1 || {
    # D3DMetal does not survive every signature: the rows before it, and
    # the line it was at.
    [ -f "$OUT/table.txt" ] && cat "$OUT/table.txt"
    echo "mesh-probe.sh: the probe stopped at \"$(grep '^measuring: ' "$OUT/output.log" | tail -1 | cut -c12-)\"; see $OUT/output.log" >&2
    exit 1
}
[ -f "$OUT/table.txt" ] || { echo "mesh-probe.sh: no table; see $OUT/output.log" >&2; exit 1; }
cat "$OUT/table.txt"
