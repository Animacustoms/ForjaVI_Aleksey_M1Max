// Probes 2 and 6 of docs/metal/BINDING_SYNC.md §4, through Metal Shader
// Converter in this process (the libmetalirconverter.dylib D3DMetal ships, the
// one the bridge dlopens; same settings as crates/victory-metal-host/src/msc.rs:
// Apple9, macOS 26, explicit root signature, entry victory_main).
//
//   typed  probe 2: typed buffers (Buffer<float4>, Buffer<float>, RWBuffer<uint>)
//          through the directly indexed heap, the heap entry being a
//          texture-buffer view over a NoCopy buffer, at aligned and unaligned
//          offsets (bit 63 = typed, bits 32-39 = misalignment in elements).
//   stages probe 6: root constants at b0 space0 twice, one visible to vertex
//          and one to pixel; where each lands in the top-level argument
//          buffer, and a draw showing each stage reads its own. Static samplers:
//          where the converter puts them.
//
// The HLSL in hlsl/ is compiled to DXIL by run.sh (D3DMetal's dxcompiler).
// Build and run: tools/metal/msc-probes/run.sh [typed] [stages]
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include <sys/mman.h>
#include <stdlib.h>
#include <string.h>

typedef void *P;

// ---------------------------------------------------------------- MSC API
typedef struct {
    uint32_t kind, _pad;
    uint32_t u[4];  // constants: register, space, count; descriptor: register, space, flags
    uint32_t visibility, _pad2;
} RootParameter1;
typedef struct {
    uint32_t num_parameters;
    const RootParameter1 *parameters;
    uint32_t num_static_samplers;
    const uint32_t (*static_samplers)[13];
    uint32_t flags;
} RootSignatureDescriptor1;
typedef struct {
    uint32_t version;
    RootSignatureDescriptor1 desc;
} Versioned;
typedef struct {
    uint32_t type, space, slot, top_level_offset;
    uint64_t size;
    const char *name;
} ResourceLocation;
_Static_assert(sizeof(RootParameter1) == 32 && sizeof(Versioned) == 48, "layout");

static struct {
    P (*object_from_dxil)(const uint8_t *, size_t, uint32_t);
    void (*object_destroy)(P);
    P (*compiler_create)(void);
    void (*compiler_destroy)(P);
    void (*set_root_signature)(P, P);
    void (*set_gpu_family)(P, uint32_t);
    void (*set_deployment)(P, uint32_t, const char *);
    void (*set_entry)(P, const char *);
    void (*set_compat)(P, uint64_t);
    P (*compile)(P, const char *, P, P *);
    P (*root_signature)(const Versioned *, P *);
    void (*root_signature_destroy)(P);
    size_t (*root_resource_count)(P);
    void (*root_resource_locations)(P, ResourceLocation *);
    P (*metallib_create)(void);
    void (*metallib_destroy)(P);
    bool (*get_metallib)(P, uint32_t, P);
    size_t (*metallib_size)(P);
    size_t (*metallib_bytes)(P, uint8_t *);
    uint32_t (*error_code)(P);
    P (*reflection_create)(void);
    void (*reflection_destroy)(P);
    bool (*get_reflection)(P, uint32_t, P);
    const char *(*reflection_json)(P);
    size_t (*reflection_resource_count)(P);
    void (*reflection_resource_locations)(P, ResourceLocation *);
} msc;

enum { STAGE_VERTEX = 1, STAGE_FRAGMENT = 2, STAGE_COMPUTE = 8 };
enum { VIS_ALL = 0, VIS_VERTEX = 1, VIS_PIXEL = 5 };
enum { KIND_CONSTANTS = 1 };
enum { HEAP_DIRECT = 0x400 | 0x800 };  // CBV_SRV_UAV and SAMPLER heaps directly indexed

static void load_msc(void) {
    const char *path = getenv("MSC_LIB");
    void *h = dlopen(path ? path : "libmetalirconverter.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); exit(1); }
#define SYM(field, name) do { *(void **)&msc.field = dlsym(h, name); if (!msc.field) { fprintf(stderr, "missing %s\n", name); exit(1); } } while (0)
    SYM(object_from_dxil, "IRObjectCreateFromDXIL");
    SYM(object_destroy, "IRObjectDestroy");
    SYM(compiler_create, "IRCompilerCreate");
    SYM(compiler_destroy, "IRCompilerDestroy");
    SYM(set_root_signature, "IRCompilerSetGlobalRootSignature");
    SYM(set_gpu_family, "IRCompilerSetMinimumGPUFamily");
    SYM(set_deployment, "IRCompilerSetMinimumDeploymentTarget");
    SYM(set_entry, "IRCompilerSetEntryPointName");
    SYM(set_compat, "IRCompilerSetCompatibilityFlags");
    SYM(compile, "IRCompilerAllocCompileAndLink");
    SYM(root_signature, "IRRootSignatureCreateFromDescriptor");
    SYM(root_signature_destroy, "IRRootSignatureDestroy");
    SYM(root_resource_count, "IRRootSignatureGetResourceCount");
    SYM(root_resource_locations, "IRRootSignatureGetResourceLocations");
    SYM(metallib_create, "IRMetalLibBinaryCreate");
    SYM(metallib_destroy, "IRMetalLibBinaryDestroy");
    SYM(get_metallib, "IRObjectGetMetalLibBinary");
    SYM(metallib_size, "IRMetalLibGetBytecodeSize");
    SYM(metallib_bytes, "IRMetalLibGetBytecode");
    SYM(error_code, "IRErrorGetCode");
    SYM(reflection_create, "IRShaderReflectionCreate");
    SYM(reflection_destroy, "IRShaderReflectionDestroy");
    SYM(get_reflection, "IRObjectGetReflection");
    SYM(reflection_json, "IRShaderReflectionCopyJSONString");
    SYM(reflection_resource_count, "IRShaderReflectionGetResourceCount");
    SYM(reflection_resource_locations, "IRShaderReflectionGetResourceLocations");
#undef SYM
}

static P make_root(const RootParameter1 *params, uint32_t n, const uint32_t (*samplers)[13], uint32_t ns, uint32_t flags) {
    Versioned v = {2, {n, params, ns, samplers, flags}};
    P err = NULL;
    P root = msc.root_signature(&v, &err);
    if (!root) printf("   root signature refused (error %u)\n", err ? msc.error_code(err) : 0);
    return root;
}

static void print_root_locations(P root) {
    size_t n = msc.root_resource_count(root);
    ResourceLocation *l = calloc(n, sizeof *l);
    msc.root_resource_locations(root, l);
    for (size_t i = 0; i < n; i++)
        printf("      root resource %zu: type %u, space %u, slot %u, top-level offset %u, size %llu%s%s\n", i, l[i].type,
               l[i].space, l[i].slot, l[i].top_level_offset, (unsigned long long)l[i].size, l[i].name ? ", " : "",
               l[i].name ? l[i].name : "");
    free(l);
}

static NSData *read_file(const char *dir, const char *name) {
    NSString *p = [NSString stringWithFormat:@"%s/%s", dir, name];
    NSData *d = [NSData dataWithContentsOfFile:p];
    if (!d) { fprintf(stderr, "missing %s\n", p.UTF8String); exit(1); }
    return d;
}

// DXIL to metallib with root signature `root`. Prints the reflection JSON if asked.
static NSData *convert(NSData *dxil, uint32_t stage, P root, BOOL show_reflection, ResourceLocation **locs, size_t *nlocs) {
    P input = msc.object_from_dxil(dxil.bytes, dxil.length, 0);
    P c = msc.compiler_create();
    if (root) msc.set_root_signature(c, root);
    msc.set_gpu_family(c, 1009);
    msc.set_deployment(c, 0, "26.0.0");
    msc.set_entry(c, "victory_main");
    if (getenv("MSC_COMPAT")) msc.set_compat(c, strtoull(getenv("MSC_COMPAT"), NULL, 0));
    P err = NULL;
    P out = msc.compile(c, NULL, input, &err);
    NSData *result = nil;
    if (!out) {
        printf("   conversion refused (error %u)\n", err ? msc.error_code(err) : 0);
    } else {
        P lib = msc.metallib_create();
        if (msc.get_metallib(out, stage, lib)) {
            NSMutableData *d = [NSMutableData dataWithLength:msc.metallib_size(lib)];
            msc.metallib_bytes(lib, d.mutableBytes);
            result = d;
        }
        msc.metallib_destroy(lib);
        P refl = msc.reflection_create();
        if (msc.get_reflection(out, stage, refl)) {
            if (show_reflection) {
                const char *j = msc.reflection_json(refl);
                if (j) printf("%s\n", j);
            }
            if (locs) {
                *nlocs = msc.reflection_resource_count(refl);
                *locs = calloc(*nlocs ? *nlocs : 1, sizeof **locs);
                msc.reflection_resource_locations(refl, *locs);
            }
        }
        msc.reflection_destroy(refl);
        msc.object_destroy(out);
    }
    msc.compiler_destroy(c);
    msc.object_destroy(input);
    return result;
}

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;

static id<MTLFunction> function(NSData *metallib) {
    NSError *e = nil;
    dispatch_data_t dd = dispatch_data_create(metallib.bytes, metallib.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id<MTLLibrary> lib = [dev newLibraryWithData:dd error:&e];
    if (!lib) { printf("   metallib refused: %s\n", e.localizedDescription.UTF8String); return nil; }
    return [lib newFunctionWithName:@"victory_main"];
}

// IRDescriptorTableEntry
typedef struct { uint64_t gpu_va, texture_view_id, metadata; } Entry;

static Entry raw_entry(id<MTLBuffer> b, NSUInteger offset, uint32_t bytes) {
    return (Entry){b.gpuAddress + offset, 0, bytes};
}

// ---------------------------------------------------------------- typed
typedef struct {
    const char *name, *file;
    MTLPixelFormat format;
    uint32_t bpe;     // bytes per element
    BOOL write;       // RWBuffer: the shader writes the typed view
} Typed;

static void probe_typed(const char *dxil_dir) {
    printf("\n== typed: typed buffers through texture-buffer views (probe 2)\n");
    RootParameter1 rp = {KIND_CONSTANTS, 0, {0, 0, 4, 0}, VIS_ALL, 0};
    P root = make_root(&rp, 1, NULL, 0, HEAP_DIRECT);
    if (!root) return;
    print_root_locations(root);
    Typed kinds[] = {
        {"Buffer<float4>", "typed_f4.dxil", MTLPixelFormatRGBA32Float, 16, NO},
        {"Buffer<float>", "typed_f1.dxil", MTLPixelFormatR32Float, 4, NO},
        {"RWBuffer<uint>", "rw_u1.dxil", MTLPixelFormatR32Uint, 4, YES},
    };
    const uint32_t N = 256;
    const size_t REGION = 1 << 20;
    uint8_t *mem = mmap(NULL, REGION, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    id<MTLBuffer> title = [dev newBufferWithBytesNoCopy:mem length:REGION
                                                options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                            deallocator:nil];
    id<MTLBuffer> out = [dev newBufferWithLength:N * 16 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    id<MTLBuffer> heap = [dev newBufferWithLength:64 * sizeof(Entry) options:MTLResourceStorageModeShared];
    id<MTLBuffer> samplers = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    for (int k = 0; k < 3; k++) {
        Typed t = kinds[k];
        NSData *lib = convert(read_file(dxil_dir, t.file), STAGE_COMPUTE, root, NO, NULL, NULL);
        id<MTLFunction> f = lib ? function(lib) : nil;
        if (!f) continue;
        NSError *e = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&e];
        NSUInteger align = [dev minimumTextureBufferAlignmentForPixelFormat:t.format];
        printf("   %s (%s, %u bytes an element): minimumTextureBufferAlignment %lu bytes\n", t.name,
               t.format == MTLPixelFormatRGBA32Float ? "RGBA32Float" : t.format == MTLPixelFormatR32Float ? "R32Float" : "R32Uint",
               t.bpe, (unsigned long)align);
        // Element offsets of the view's start into title memory; "control"
        // sets the misalignment field to 0 although the view starts early, to
        // show the field is what moves the reads.
        struct { uint32_t elems; BOOL control; } cases[] = {{0, NO}, {1, NO}, {3, NO}, {17, NO}, {64, NO}, {1, YES}, {3, YES}};
        for (size_t ci = 0; ci < sizeof cases / sizeof *cases; ci++) {
            uint32_t start = 4096 + cases[ci].elems * t.bpe;      // byte offset of element 0 in title memory
            NSUInteger base = start & ~(align - 1);               // the view starts here
            uint32_t mis = (uint32_t)((start - base) / t.bpe);    // elements between them
            if (mis > 255) { printf("      offset %u elements: misalignment %u > 255, can't encode\n", cases[ci].elems, mis); continue; }
            // Title data: element i (from `start`) holds recognisable values.
            for (uint32_t i = 0; i < (N + 8) * t.bpe / 4; i++) ((uint32_t *)(mem + base))[i] = 0xDEAD0000u + i;
            for (uint32_t i = 0; i < N; i++) {
                if (t.bpe == 16) for (int c = 0; c < 4; c++) ((float *)(mem + start))[i * 4 + c] = (float)(i * 4 + c) + 0.5f;
                else ((float *)(mem + start))[i] = (float)i + 0.25f;
            }
            memset(out.contents, 0xEE, N * 16);
            NSUInteger width = N + mis;
            NSUInteger row = (width * t.bpe + align - 1) & ~(align - 1);
            MTLTextureDescriptor *td = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:t.format width:width
                                                                                    resourceOptions:title.resourceOptions
                                                                                              usage:MTLTextureUsageShaderRead | (t.write ? MTLTextureUsageShaderWrite : 0)];
            id<MTLTexture> view = [title newTextureWithDescriptor:td offset:base bytesPerRow:row];
            if (!view) { printf("      offset %u: texture-buffer view nil\n", cases[ci].elems); continue; }
            Entry *h = heap.contents;
            memset(h, 0, heap.length);
            uint32_t field = cases[ci].control ? 0 : mis;
            int fshift = getenv("FIELD_SHIFT") ? atoi(getenv("FIELD_SHIFT")) : 32;
            uint64_t fval = getenv("FIELD_BYTES") ? field * t.bpe : field;
            h[1] = (Entry){getenv("VA_BASE") ? title.gpuAddress + base : title.gpuAddress + start,
                           getenv("NO_VIEW_ID") ? 0 : view.gpuResourceID._impl,
                           (uint64_t)(N * t.bpe) | ((fval & 0xff) << fshift) | (getenv("NO_TYPED_BIT") ? 0 : (1ull << 63))};
            h[2] = raw_entry(out, 0, N * 16);
            uint32_t consts[4] = {1, t.write ? 1 : 2, N, 0};
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:heap offset:0 atIndex:0];
            [enc setBuffer:samplers offset:0 atIndex:1];
            [enc setBytes:consts length:sizeof consts atIndex:2];
            [enc useResource:title usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:view usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:out usage:MTLResourceUsageWrite];
            [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                printf("      offset %u: command buffer failed: %s\n", cases[ci].elems, cb.error.localizedDescription.UTF8String);
                continue;
            }
            uint32_t ok = 0, shifted = -1;
            if (t.write) {
                for (uint32_t i = 0; i < N; i++) ok += ((uint32_t *)(mem + start))[i] == i * 7 + 1;
                // Where did element 0 land, relative to `start`?
                for (int s = -8; s <= 8 && shifted == (uint32_t)-1; s++)
                    if (((uint32_t *)(mem + start))[s] == 1 && ((uint32_t *)(mem + start))[s + 1] == 8) shifted = (uint32_t)s;
            } else {
                const float *o = out.contents;
                for (uint32_t i = 0; i < N; i++) {
                    if (t.bpe == 16) { BOOL all = YES; for (int c = 0; c < 4; c++) all &= o[i * 4 + c] == (float)(i * 4 + c) + 0.5f; ok += all; }
                    else ok += o[i] == (float)i + 0.25f;
                }
            }
            if (getenv("DUMP") && !t.write) printf("      out[0..3] = %08x %08x %08x %08x, want %08x\n", ((uint32_t *)out.contents)[0], ((uint32_t *)out.contents)[1], ((uint32_t *)out.contents)[2], ((uint32_t *)out.contents)[3], *(uint32_t *)(mem + start));
            printf("      view at %+5ld bytes, start %u elements in, field %3u%s: %3u of %u elements right%s\n",
                   (long)base - 4096, cases[ci].elems, field, cases[ci].control ? " (control: field left 0)" : "", ok, N,
                   t.write && ok != N && shifted != (uint32_t)-1 ? [NSString stringWithFormat:@", writes landed %d elements off", (int)shifted].UTF8String : "");
        }
    }
    msc.root_signature_destroy(root);
    printf("   RGB32 (R32G32B32_FLOAT/UINT/SINT): Metal has no 96-bit pixel format, so no texture-buffer view can be made for it.\n");
}

// ---------------------------------------------------------------- stages
static void probe_stages(const char *dxil_dir) {
    printf("\n== stages: root constants at b0 space0 for vertex and for pixel; static samplers (probe 6)\n");
    RootParameter1 rp[2] = {
        {KIND_CONSTANTS, 0, {0, 0, 4, 0}, VIS_VERTEX, 0},
        {KIND_CONSTANTS, 0, {0, 0, 4, 0}, VIS_PIXEL, 0},
    };
    P root = make_root(rp, 2, NULL, 0, HEAP_DIRECT);
    if (!root) return;
    printf("   root signature with b0 space0 twice (vertex, pixel): accepted\n");
    print_root_locations(root);
    ResourceLocation *vl = NULL, *pl = NULL;
    size_t nv = 0, np = 0;
    NSData *vs = convert(read_file(dxil_dir, "vs_b0.dxil"), STAGE_VERTEX, root, NO, &vl, &nv);
    NSData *ps = convert(read_file(dxil_dir, "ps_b0.dxil"), STAGE_FRAGMENT, root, NO, &pl, &np);
    for (size_t i = 0; i < nv; i++) printf("      vertex stage reflection lists: type %u space %u slot %u at top-level offset %u\n", vl[i].type, vl[i].space, vl[i].slot, vl[i].top_level_offset);
    for (size_t i = 0; i < np; i++) printf("      pixel stage reflection lists:  type %u space %u slot %u at top-level offset %u\n", pl[i].type, pl[i].space, pl[i].slot, pl[i].top_level_offset);
    if (vs && ps) {
        id<MTLFunction> vf = function(vs), pf = function(ps);
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = vf;
        d.fragmentFunction = pf;
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
        NSError *e = nil;
        id<MTLRenderPipelineState> rps = [dev newRenderPipelineStateWithDescriptor:d error:&e];
        if (!rps) printf("   render pipeline: %s\n", e.localizedDescription.UTF8String);
        else {
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:4 height:4 mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget;
            td.storageMode = MTLStorageModeShared;
            id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
            // Top-level argument buffer: each parameter at the offset the root signature gave.
            float tl[16] = {0};
            size_t n = msc.root_resource_count(root);
            ResourceLocation *l = calloc(n, sizeof *l);
            msc.root_resource_locations(root, l);
            uint32_t off_v = n > 0 ? l[0].top_level_offset : 0, off_p = n > 1 ? l[1].top_level_offset : 16;
            free(l);
            float vv[4] = {0.25f, 0, 0, 0}, pv[4] = {0, 0.5f, 0, 1};
            memcpy((uint8_t *)tl + off_v, vv, 16);
            memcpy((uint8_t *)tl + off_p, pv, 16);
            uint32_t draw_args[16] = {3, 1, 0, 0};  // IRRuntimeDrawArgument: count, instances, first vertex, first instance
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(9, 9, 9, 9);
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
            [re setRenderPipelineState:rps];
            [re setVertexBytes:tl length:sizeof tl atIndex:2];
            [re setFragmentBytes:tl length:sizeof tl atIndex:2];
            [re setVertexBytes:draw_args length:sizeof draw_args atIndex:4];
            [re setVertexBytes:draw_args length:sizeof draw_args atIndex:5];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [re endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            float px[4];
            [rt getBytes:px bytesPerRow:16 * 4 fromRegion:MTLRegionMake2D(1, 1, 1, 1) mipmapLevel:0];
            printf("   draw: vertex b0 = (0.25,0,0,0) at offset %u, pixel b0 = (0,0.5,0,1) at offset %u -> pixel (%.2f, %.2f, %.2f, %.2f), expected (0.25, 0.50, 0.00, 1.00)%s\n",
                   off_v, off_p, px[0], px[1], px[2], px[3], cb.status == MTLCommandBufferStatusCompleted ? "" : " (command buffer failed)");
        }
    }
    msc.root_signature_destroy(root);

    // Static samplers.
    uint32_t sampler[13] = {0x15 /* MIN_MAG_MIP_LINEAR */, 3, 3, 3 /* CLAMP */, 0, 1, 8 /* ALWAYS */, 0, 0, 0x7f7fffff /* FLT_MAX */, 0, 0, VIS_PIXEL};
    P root2 = make_root(NULL, 0, &sampler, 1, HEAP_DIRECT);
    if (root2) {
        printf("   root signature with a static sampler s0 space0 (pixel): accepted\n");
        print_root_locations(root2);
        ResourceLocation *sl = NULL;
        size_t ns = 0;
        NSData *sp = convert(read_file(dxil_dir, "ps_static_sampler.dxil"), STAGE_FRAGMENT, root2, getenv("SHOW_REFLECTION") != NULL, &sl, &ns);
        printf("   pixel stage with the static sampler: %s, %zu resource locations in its reflection\n", sp ? "converted" : "refused", ns);
        for (size_t i = 0; i < ns; i++) printf("      type %u space %u slot %u top-level offset %u\n", sl[i].type, sl[i].space, sl[i].slot, sl[i].top_level_offset);
        // Draw with it: a 2x2 texture whose red channel is 0 on the left and 1 on the
        // right, sampled at u = 0.375. Linear filtering (the static sampler) gives
        // 0.25, point filtering 0. The top-level argument buffer's one entry is a
        // pointer to a one-entry table holding the sampler.
        NSData *vs = convert(read_file(dxil_dir, "vs_uv.dxil"), STAGE_VERTEX, root2, NO, NULL, NULL);
        if (sp && vs) {
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = function(vs);
            d.fragmentFunction = function(sp);
            d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
            NSError *e = nil;
            id<MTLRenderPipelineState> rps = [dev newRenderPipelineStateWithDescriptor:d error:&e];
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:2 height:2 mipmapped:NO];
            td.storageMode = MTLStorageModeShared;
            id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
            float texels[16] = {0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1};
            [tex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:texels bytesPerRow:32];
            td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:4 height:4 mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget;
            td.storageMode = MTLStorageModeShared;
            id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
            MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
            sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
            sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
            sd.supportArgumentBuffers = YES;
            id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
            id<MTLBuffer> heap = [dev newBufferWithLength:4 * sizeof(Entry) options:MTLResourceStorageModeShared];
            ((Entry *)heap.contents)[0] = (Entry){0, tex.gpuResourceID._impl, 0};
            const char *variants[] = {"sampler id in gpuVA", "sampler id in textureViewID", "no table (pointer 0)"};
            for (int v = 0; v < 3; v++) {
                id<MTLBuffer> table = [dev newBufferWithLength:sizeof(Entry) options:MTLResourceStorageModeShared];
                Entry *t = table.contents;
                *t = v == 0 ? (Entry){smp.gpuResourceID._impl, 0, 0} : (Entry){0, smp.gpuResourceID._impl, 0};
                uint64_t tl[2] = {v == 2 ? 0 : table.gpuAddress, 0};
                uint32_t draw_args[16] = {3, 1, 0, 0};
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = rt;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(9, 9, 9, 9);
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                [re setRenderPipelineState:rps];
                [re setFragmentBuffer:heap offset:0 atIndex:0];
                [re setFragmentBytes:tl length:sizeof tl atIndex:2];
                [re setVertexBytes:tl length:sizeof tl atIndex:2];
                [re setVertexBytes:draw_args length:sizeof draw_args atIndex:4];
                [re setVertexBytes:draw_args length:sizeof draw_args atIndex:5];
                [re useResource:tex usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                [re useResource:table usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [re endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                float px[4];
                [rt getBytes:px bytesPerRow:64 fromRegion:MTLRegionMake2D(1, 1, 1, 1) mipmapLevel:0];
                printf("   draw with the static sampler, %s: red %.3f (linear 0.250, point 0.000)%s\n", variants[v], px[0],
                       cb.status == MTLCommandBufferStatusCompleted ? "" : " (command buffer failed)");
            }
        }
        msc.root_signature_destroy(root2);
    }
}

// Static sampler order: which table entry each register reads, when the root
// signature declares its static samplers out of register order and one is
// unused. Entry i gets a linear sampler and the others point samplers; the
// channel that reads 0.25 is the register that entry belongs to.
static void probe_sampler_order(const char *dxil_dir) {
    printf("\n== static sampler order: three static samplers declared s3, s5 (unused), s0; red reads s3, green s0\n");
    uint32_t smp[3][13] = {
        {0x15, 3, 3, 3, 0, 1, 8, 0, 0, 0x7f7fffff, 3, 0, VIS_PIXEL},
        {0x15, 3, 3, 3, 0, 1, 8, 0, 0, 0x7f7fffff, 5, 0, VIS_PIXEL},
        {0x15, 3, 3, 3, 0, 1, 8, 0, 0, 0x7f7fffff, 0, 0, VIS_PIXEL},
    };
    P root = make_root(NULL, 0, smp, 3, HEAP_DIRECT);
    if (!root) { printf("   root signature refused\n"); return; }
    print_root_locations(root);
    ResourceLocation *sl = NULL;
    size_t ns = 0;
    NSData *sp = convert(read_file(dxil_dir, "ps_two_samplers.dxil"), STAGE_FRAGMENT, root, getenv("SHOW_REFLECTION") != NULL, &sl, &ns);
    NSData *vs = convert(read_file(dxil_dir, "vs_uv.dxil"), STAGE_VERTEX, root, NO, NULL, NULL);
    printf("   pixel stage: %s, %zu resource locations\n", sp ? "converted" : "refused", ns);
    for (size_t i = 0; i < ns; i++) printf("      type %u space %u slot %u top-level offset %u\n", sl[i].type, sl[i].space, sl[i].slot, sl[i].top_level_offset);
    if (!sp || !vs) { msc.root_signature_destroy(root); return; }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = function(vs);
    d.fragmentFunction = function(sp);
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
    NSError *e = nil;
    id<MTLRenderPipelineState> rps = [dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!rps) { printf("   render pipeline: %s\n", e.localizedDescription.UTF8String); msc.root_signature_destroy(root); return; }
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:2 height:2 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    float texels[16] = {0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1};
    [tex replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:texels bytesPerRow:32];
    td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:4 height:4 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
    id<MTLSamplerState> states[2];
    for (int k = 0; k < 2; k++) {
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        sd.minFilter = sd.magFilter = k ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
        sd.supportArgumentBuffers = YES;
        states[k] = [dev newSamplerStateWithDescriptor:sd];
    }
    id<MTLBuffer> heap = [dev newBufferWithLength:4 * sizeof(Entry) options:MTLResourceStorageModeShared];
    ((Entry *)heap.contents)[0] = (Entry){0, tex.gpuResourceID._impl, 0};
    for (int lin = 0; lin < 3; lin++) {
        id<MTLBuffer> table = [dev newBufferWithLength:3 * sizeof(Entry) options:MTLResourceStorageModeShared];
        Entry *t = table.contents;
        for (int i = 0; i < 3; i++) t[i] = (Entry){states[i == lin].gpuResourceID._impl, 0, 0};
        uint64_t tl[2] = {table.gpuAddress, 0};
        uint32_t draw_args[16] = {3, 1, 0, 0};
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(9, 9, 9, 9);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        [re setRenderPipelineState:rps];
        [re setFragmentBuffer:heap offset:0 atIndex:0];
        [re setFragmentBytes:tl length:sizeof tl atIndex:2];
        [re setVertexBytes:tl length:sizeof tl atIndex:2];
        [re setVertexBytes:draw_args length:sizeof draw_args atIndex:4];
        [re setVertexBytes:draw_args length:sizeof draw_args atIndex:5];
        [re useResource:tex usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        [re useResource:table usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [re endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        float px[4];
        [rt getBytes:px bytesPerRow:64 fromRegion:MTLRegionMake2D(1, 1, 1, 1) mipmapLevel:0];
        printf("   linear sampler in table entry %d: s3 (red) %.3f, s0 (green) %.3f%s\n", lin, px[0], px[1],
               cb.status == MTLCommandBufferStatusCompleted ? "" : " (command buffer failed)");
    }
    msc.root_signature_destroy(root);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        load_msc();
        const char *dir = getenv("DXIL_DIR") ? getenv("DXIL_DIR") : ".";
        printf("msc_probes on %s, converter %s\n", dev.name.UTF8String, getenv("MSC_LIB") ? getenv("MSC_LIB") : "libmetalirconverter.dylib");
        BOOL all = argc < 2;
        for (int i = all ? 0 : 1; i < (all ? 1 : argc); i++) {
            if (all || !strcmp(argv[i], "typed")) probe_typed(dir);
            if (all || !strcmp(argv[i], "stages")) probe_stages(dir);
            if (all || !strcmp(argv[i], "samplers")) probe_sampler_order(dir);
        }
    }
    return 0;
}
