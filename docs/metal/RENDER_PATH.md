# Render path: whole submissions on the native queue (M3)

Status: design. The measurements it rests on are in PROGRESS.md and PERFORMANCE.md. This file says what the native backend records for a title list, and where VIctory has that state today.

## Why whole submissions
Every GTA VI submission mixes draws and dispatches: 22,468 of them in the prison cell, about 148 dispatches each, and none compute-only (N5).

D3DMetal's results reach title memory only through VIctory's CPU copy-back. So native work can't consume D3D12 results inside a submission, and the reverse is the same.

A submission therefore runs **all native or all D3D12**, chosen per submission, behind `VICTORY_METAL_SUBMIT=1`. D3D12 remains the fallback for anything the native side refuses: a pipeline not made, a texture not supported, an unknown command. Ordering between the two queues uses D10: `BeforeD3D`/`AfterD3D` at submission boundaries only.

## Measured: passes and clears (N17, prison cell, 69 frame lines of 5 s)
- 159,696 render target changes that reach the host list (after the bind cache).
- 40,367 colour clears and 8,661 depth clears.
- Submissions: 7,763 empty, 3 compute only (6 dispatches), 2,632 draws only, 24,724 with both (3,542,121 dispatches).

Each target change is a Metal render pass. Clears that come before a pass's first draw become load actions, so they cost no pass of their own.

## Recording: where VIctory has the state
| What | Where VIctory has it | Native |
|---|---|---|
| Pipeline | `draw::State::bind` → `pipeline::host_pipeline` (`HostPipeline`) | Compute pipeline or render pipeline id from `native_metal` (made alongside the host PSO) |
| Root arguments (user data, root CBV/SRV/UAV, view marks) | `draw.rs` `bind`, the values passed to `Set*Root*` | Written into a bump-allocated top-level argument buffer in shared memory, laid out as MSC reflects it: constants, then 8 bytes per root view (BINDING_SYNC §5). Bound at index 2. |
| Descriptor heap | `descriptor::host` slots (`make_marked`) | A mirror heap of 24-byte MSC entries in shared memory, written in `make_marked`. Buffers `{gpuVA, 0, length}` from the registry (71 % of slots today); textures after M3 textures. Bound at index 0; samplers at 1. |
| Render targets and depth | `draw::State::set_targets` (title resources → host textures) | Native textures (M3 textures). A target change ends the render encoder and starts a pass. |
| Clears | `list.rs` `ClearRenderTargetView`/`ClearDepthStencilView` | When it comes before a pass's first draw: the pass's load action (clear colour, depth). Otherwise a pass of its own. |
| Viewport, scissor, stencil ref, blend factor | `draw.rs` (`RSSetViewports`, …) | `setViewport`, `setScissorRect`, `setStencilReferenceValue`, `setBlendColor` on the render encoder |
| Depth and stencil state | in the host PSO (`GraphicsState.depth`) | `MTLDepthStencilState`, made once per distinct description |
| Rasterizer (cull, fill, depth bias) | `GraphicsState.rasterizer` | encoder state (`setCullMode`, `setFrontFacingWinding`, `setDepthBias`, `setTriangleFillMode`) |
| Index buffer | `draw::State::set_index_buffer` (a title GPU address) | Registry → (canonical buffer, offset), `drawIndexedPrimitives` |
| Vertex buffers (input layout) | `set_vertex_buffers` | Registry → `setVertexBuffer` at the stage-in slots (workstream A) |
| Draws | `draw`, `draw_indexed`, `dispatch_mesh` | `drawPrimitives`, `drawIndexedPrimitives`, `drawMeshThreadgroups`, through MSC's runtime draw parameters (index 4/5) |
| Indirect (`ExecuteIndirect`) | `list.rs`, `indirect.rs` | A compute pass that turns the arguments into Metal indirect arguments, or `IRRuntime` helpers |
| Barriers (UAV, global) | `list.rs` (one global UAV barrier) | Compute: `memoryBarrierWithScope`. Render: `memoryBarrierWithScope:afterStages:beforeStages:`, or a pass break |
| Title copies on title memory | today CPU steps (`Step::Copy`, …) | Blit or compute on the canonical buffers, with no CPU work |
| Bottom-of-pipe writes, fences | `Host::finish` (CPU) | A small dispatch storing into the canonical buffer; then the ring fence |

## What the native path removes
Per native submission:
- shadow refresh;
- guard faults;
- copy-back;
- heap upload;
- D3DMetal's commit.

Measured today, those cost about 150 ms of a 186 ms frame (ARCHITECTURE.md).

What remains:
- recording into the ring: about 0.1 µs a command;
- the Mac thread's encoding: about 2 µs a command under Rosetta (bridge benchmark);
- the GPU's own time.

## Order of work
1. Textures (workstream C) and the two missing pipeline kinds (A, B).
2. The mirror heap and the top-level argument buffer, filled beside the D3D12 path, checked against what the D3D12 path binds (census: entries per draw that resolve).
3. A recorder: `draw.rs` calls feed a native command list as well as the host list (`VICTORY_METAL_RECORD=1`). It counts how many submissions could go native whole, and why the others can't.
4. `VICTORY_METAL_SUBMIT=1`: such submissions execute natively and skip the D3D12 list. Correctness is checked by frame capture against the D3D12 path in the prison cell and the opening. Then frame time, pacing and loading are benchmarked.

## Measured: the count-only recorder (step 3), 16 GB M4, prison cell
`VICTORY_METAL=1 VICTORY_METAL_PIPELINES=1 VICTORY_METAL_RECORD=1`, Series S at 1280x720. This was the second session, with converted stages from a disk cache (#17), so the pipelines were made: compute 1,215/1,215, render 1,775/1,782 by the end. About 9 minutes of play.

- **0 of 12,641 submissions with work could run natively whole.**
- The reasons, as "submissions it is in / submissions it alone stops":

  | Reason | In | Alone stops |
  |---|---:|---:|
  | Immediate or bottom-of-pipe writes | 12,091 (96 %) | 1,011 |
  | Texture or sampler descriptors | 11,509 | 0 |
  | Render targets | 7,824 | 0 |
  | Indirect | 7,004 | 0 |
  | Title copies | 6,013 | 0 |
  | Pipeline (not made yet) | 3,517 | 0 |
  | UAV clears | 0 | 0 |

- Per bind:
  - draws: 0 of 2.05 M are clear. All have render targets, about half read textures, and 1.29 M had no render pipeline yet when bound.
  - dispatches: 1.09 M of 1.93 M are clear (56 %); textures hold up the rest.
- What this says about the order of work:
  1. GPU-side value writes (BINDING_SYNC §2.3: a tiny dispatch storing the value into title memory) come first. They are in nearly every submission, and on their own they free 8 % of submissions.
  2. Then native textures, which every draw needs (as render targets) and which 44 % of dispatches read.

## Native draw lists (step 4, first half: encode and validate; nothing pushed)
`VICTORY_METAL_NATIVE_DRAWS=1` (needs `VICTORY_METAL_NATIVE_EXEC=1`; off by default). `=census` is the same with texture and sampler descriptors not stopping a list, to see how far the encoder gets on real lists: encode only, never to be used with execution.

What exists:
- **Encoder** (`victory_metal_proto::native::records`, host tests under x86_64-apple-darwin). A list is `ListOp`s: `Targets`, `ClearColor`, `ClearDepth`, `Draw` (direct, indexed, mesh, and the single-record indirect ones), plus the dispatches and barriers of #37. Passes are cut here the way the pass plan counted them:
  - a clear before a pass's first draw is its load action; a clear of a target after a draw ends the pass and is the next one's load action;
  - a clear of another texture, a clear still held at a barrier, a dispatch, a target change or the list's end is a pass of its own, in order;
  - a barrier or dispatch ends the pass; `RenderState` is set once a pass and again only when a draw's state differs;
  - a draw binds the heap (0), sampler heap (1) and top-level buffer (2), and vertex slot `s` at `VERTEX_BUFFER_INDEX + s` (6, `kIRVertexBufferBindPoint`);
  - indirect draws are clamped by the run at the segment's start, scratch 16 bytes a record (32 for indexed).
- **Mac side fixes found by running it** (`render_pass` test 15): a draw bound its argument buffers to the vertex stage only, so a converted pixel shader read nothing; and a render encoder never marked the resident buffers in use (compute encoders did), so anything an argument buffer reaches by GPU address was unmapped in a pass. Indices 0-2 now go to the fragment stage too, and `BeginPass` and `Resident` call `useResource` for every stage.
- **Game side** (`draw.rs`, `list.rs`, `native_metal.rs`): targets, whole-target clears and draws are recorded beside the D3D12 calls as `NativeOp::Render`. Render pipelines now register their native id. Render state comes from what the title set (first viewport, first scissor clamped to the smallest target, stencil reference, blend factor) and from the host pipeline (`native_raster`, `native_depth`).
- **Tests:** 8 encoder tests (host); `tools/metal/writes/run.sh native_draws` (Wine, M5 Pro: 11 cases checked by pixels (the last two mesh dispatches): clear as load action, a pixel stage reading the top-level buffer, two states in one pass, load without clear, a barrier between passes, a clear in the middle, a clear of another texture, indexed, indirect clamped); `render_pass` case 15.

What still stops a draw list being whole (each has a reason bit in the recorder line):
1. **Textures and samplers** (`TEXTURES`): the mirror needs a native entry for every slot a draw reads (`HostHeap::native_slot_written`), checked per bind instead of the stage-level test. This is #29's texture views, another agent's area. Native render passes also need the sampled textures made resident on the render encoder (`useResource` on the bridge textures); only buffers are today.
2. ~~**Mesh draws**~~ (done, verified on DXC's and the emitter's DXIL, 30 Nov 2026, below): the converter's reflection of a mesh stage (`IRShaderReflectionCopyMeshInfo`, `num_threads`; amplification stages through `...CopyAmplificationInfo`) now fills `Converted::threads` for stages 5 and 6 (`victory_metal_host::msc`, conversion cache settings 2), the render pipeline keeps its mesh stage's threads (`mesh_threads`, set when `MakeRender` makes a mesh pipeline) and a mesh draw whose mesh threads are 0 runs the pipeline bound by the last `RenderState` (object threads 0 are 1: Metal ignores them without an object stage). The game records `DispatchMesh` and single indirect mesh dispatches (`ExecuteIndirect` of kind mesh) as `Geometry::Mesh` / `MeshIndirect` with object and mesh 0, so a list with them is no longer stopped (the `render state` reason now means the other items of this list); a mesh pipeline has no input topology, so `primitive` 0 is taken. The host pipeline of a mesh draw has no amplification stage (`HostPipeline::new` refuses titles' amplification shaders), so the native pipeline needs none either; `STAGE_MESH` and `STAGE_AMPLIFICATION` name the converter's stages. Tests: `mesh_sizes` unit tests (host), `native_draws` cases 10 and 11 (Wine: direct and indirect mesh dispatch with explicit sizes, Metal-source pipelines).
   - **Verified on real DXIL** (30 Nov 2026, M5 Pro, MSC 4.0.3; none of it with game shaders):
     - *Reflection:* DXC mesh stages of `numthreads` 1, 32, 128, (8, 4, 2) and (16, 2, 1) give exactly those sizes through `IRShaderReflectionCopyMeshInfo`, with root signature flags 0xc00 and the game's 0xc01; an amplification stage gives its `numthreads` (16, 2, 1) and a payload size (at least the 52 bytes declared) that the mesh stage reading it reflects the same. The emitter's own mesh DXIL (hand-made bitcode, `emit::msc_tests`) gives its 32, 64, 96 and 128. Tests `the_mesh_threadgroup_size_comes_from_the_reflection`, `the_amplification_stage_reflects_its_threads_and_payload` (host) and `the_converter_reflects_the_mesh_threads_the_emitter_wrote` (victory-shader). They find DXC by themselves (`target/dxc-d3dmetal` and D3DMetal's library next to `WINE`) and run in `cargo test`; `VICTORY_REQUIRE_MSC=1` turns a missing converter or compiler into a failure instead of a note.
     - *The draw:* `tools/metal/msc-smoke/run-mesh.sh` (Wine; `examples/native_mesh.rs` there, not in the proto crate) converts a DXC mesh stage (64 threads: a corner written by thread 63 only) and pixel stage and the emitter's one-triangle mesh program, makes the mesh pipelines, and draws them from lists whose mesh dispatches carry sizes 0, as the game records them: one group, two groups and an indirect dispatch clamped by the list's clamp run all draw what the shader draws, and the emitter's triangle covers all 4096 pixels. Asking for 32 threads (below the shader's 64) draws nothing; so does 128 (`msc-probes mesh`): the reflected size is what has to be run.
   - **Open:** payload memory for a pipeline with an amplification stage (`render::make_once` sets no `payloadMemoryLength`; the reflection above has the size to set it from, `Stage::emulation.payload_bytes`), and the title's amplification shaders (`HostPipeline::new` refuses them).
   - **Known limits, as measured:** the converter refuses `WaveSize(64)` and takes 32 (test `a_wave_size_of_64_is_refused_and_32_is_taken`); a mesh pipeline's outputs over 32 KiB are refused by Metal when the pipeline is made (measured through D3DMetal with `tools/macos/mesh-probe.sh`, handled in the emitter by `mesh_size`; not re-run against the converter's own pipelines here).
3. **Render targets without a bridge texture** (`render targets`): only textures matched in a key window (`VICTORY_METAL_TEXTURES=1`), whole 2D single-sample views of mip 0. Array, mip and MSAA views are not attached.
4. **Unverified on real shaders:** vertex slot index 6 + slot and stage-in; the only DXIL draws that have run on the Mac side are the mesh ones above (DXC's and the emitter's), vertex pipelines have none yet (the other Wine tests use Metal source).
5. **Step 2 (shadow compare, memory coherence) is still open** for any push: the native copy would write title memory beside D3DMetal's.
6. Depth bounds (no Metal counterpart), partial clears, adjacency and patch topologies, rectangles (`render state`).
