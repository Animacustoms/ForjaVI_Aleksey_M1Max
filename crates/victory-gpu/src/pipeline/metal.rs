//! mac: a title pipeline as a Metal pipeline (`VICTORY_GPU=metal`).
//!
//! The same stages and root signature as the D3D12 path (`super::layout`);
//! each stage's part of the root signature goes into that stage's DXIL
//! container, and Apple's shader converter turns the containers into Metal
//! programs (`crate::metal`). The render state becomes Metal's: target
//! formats and blending in the pipeline, depth and stencil in a state of
//! their own, and the rasterizer state the recorder sets with each draw.
//!
//! Rectangle lists take the geometry shader the D3D12 path gives them
//! (`victory_shader::emit::rectangle_gs`), run through the converter's
//! geometry emulation: the vertex shader as an object program, the geometry
//! shader as a mesh program. Quads are drawn as triangle lists, as on the
//! D3D12 path.
//!
//! Input layouts are Metal's vertex fetch (`metal-bridge.sh`): each element
//! by its semantic, the title's slot at buffer 6 + slot, strides with each
//! draw's buffers. Not yet: input layouts in rectangle lists; such
//! pipelines are refused and counted ([`refused`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::emit::root::{Visibility, with_root_signature};
use windows::Win32::Graphics::Direct3D12::*;

use super::Shader;
use super::host::{GraphicsState, QUADS, RECTANGLES, host_blend};
use super::layout::{Layout, layout};
use crate::metal::format::{self, mtl};
use crate::metal::stream::GeometrySizes;
use crate::metal::{DepthArgs, Handle, Program, RenderTargets, VertexInput, blend_word};

/// What a draw sets besides the pipeline: `MTLCullMode`, `MTLWinding`,
/// `MTLTriangleFillMode`, depth bias, slope and clamp, `MTLDepthClipMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Raster {
    pub(crate) cull: u64,
    pub(crate) winding: u64,
    pub(crate) fill: u64,
    pub(crate) bias: [f32; 3],
    pub(crate) clip: u64,
}

/// A title pipeline on Metal.
pub(crate) struct MetalPipeline {
    pub(crate) compute: bool,
    pub(crate) mesh: bool,
    /// The compute or render pipeline.
    pub(crate) handle: Handle,
    /// A compute program's or a mesh program's thread-group size.
    pub(crate) threads: [u64; 3],
    /// The depth-stencil state (0: none, for compute).
    pub(crate) depth: Handle,
    pub(crate) raster: Raster,
    /// Where each stage's bindings are (the stages in `stages`' order).
    pub(crate) layout: Layout,
    pub(crate) stages: Vec<(Arc<Shader>, Visibility)>,
    /// A pipeline with a geometry program: its draw sizes. Its vertex
    /// program's arguments go to the object stage.
    pub(crate) geometry: Option<GeometrySizes>,
    /// The title's vertex buffer slots its input layout reads (bit per slot).
    pub(crate) vertex_slots: u32,
    /// Per-vertex input elements `(slot, byte_offset, dxgi_format)` when this
    /// is a rectangle-list pipeline with an input layout (expanded to triangles
    /// by `crate::primitive::expand_rects` on `DrawInstanced`).
    pub(crate) rect_inputs: Vec<(u32, u32, u32)>,
    /// Per-stage GPU address of its static samplers' table (in `stages` order,
    /// matching `layout.root.for_stage(v).samplers`), which the converter reads
    /// after that stage's root arguments (0: none).
    pub(crate) static_samplers: Vec<u64>,
}

/// An input layout as the bridge takes it, its slots, and per-vertex
/// `(slot, byte_offset, dxgi_format)` descriptors for rectangle expansion;
/// `None` for one Metal's vertex fetch cannot read (a format, more than 16
/// elements or slots past 15).
fn vertex_inputs(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Option<(Vec<VertexInput>, u32, Vec<(u32, u32, u32)>)> {
    if inputs.len() > 16 {
        return None;
    }
    let mut ends = [0u64; 16];
    let mut slots = 0u32;
    let mut out = Vec::new();
    let mut rect_elems = Vec::new();
    for e in inputs {
        let slot = e.InputSlot as usize;
        if slot >= 16 {
            return None;
        }
        let format = format::vertex(e.Format.0 as u32)?;
        let bytes = crate::resource::element(e.Format.0 as u32)?.0;
        // D3D12_APPEND_ALIGNED_ELEMENT: after the slot's last element.
        let offset = if e.AlignedByteOffset == u32::MAX { ends[slot] } else { u64::from(e.AlignedByteOffset) };
        ends[slot] = offset + bytes;
        // SAFETY: the element's name points into the state's own strings.
        let semantic = unsafe { e.SemanticName.to_string() }.ok()?;
        let name = format!("{}{}", semantic.to_ascii_lowercase(), e.SemanticIndex);
        let instanced = e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
        if !instanced {
            rect_elems.push((slot as u32, offset as u32, e.Format.0 as u32));
        }
        let mut input = VertexInput {
            format,
            offset,
            slot: slot as u64,
            instanced: u64::from(instanced),
            step_rate: u64::from(e.InstanceDataStepRate),
            ..Default::default()
        };
        let n = name.len().min(39);
        input.name[..n].copy_from_slice(&name.as_bytes()[..n]);
        out.push(input);
        slots |= 1 << slot;
    }
    Some((out, slots, rect_elems))
}

impl Drop for MetalPipeline {
    // Lists recorded or running may still use it (command buffers keep no
    // references): released frames on (`metal::memory::bury`).
    fn drop(&mut self) {
        for h in [self.handle, self.depth] {
            if h != 0 {
                crate::metal::memory::bury(h);
            }
        }
    }
}

/// Pipelines made: compute, vertex, mesh, geometry.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// (compute, vertex, mesh, geometry) pipelines made so far.
pub(crate) fn made() -> [u64; 4] {
    MADE.each_ref().map(|r| r.load(Ordering::Relaxed))
}

fn refuse(_why: usize, text: &str, shaders: &[Arc<Shader>]) -> Option<MetalPipeline> {
    tracing::debug!(?shaders, "metal: pipeline refused: {text}");
    None
}

/// `D3D12_BLEND` as `MTLBlendFactor`.
fn blend_factor(b: D3D12_BLEND) -> u64 {
    match b.0 {
        1 => 0,
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        6 => 5,
        7 => 8,
        8 => 9,
        9 => 6,
        10 => 7,
        11 => 10,
        14 => 11,
        15 => 12,
        16 => 15,
        17 => 16,
        18 => 17,
        19 => 18,
        20 => 13,
        21 => 14,
        _ => 1,
    }
}

/// `D3D12_BLEND_OP` as `MTLBlendOperation`.
fn blend_op(o: D3D12_BLEND_OP) -> u64 {
    (o.0 as u64).saturating_sub(1).min(4)
}

/// `D3D12_COMPARISON_FUNC` as `MTLCompareFunction` (0, none, as always).
pub(crate) fn compare(c: D3D12_COMPARISON_FUNC) -> u64 {
    match c.0 {
        1..=8 => c.0 as u64 - 1,
        _ => 7,
    }
}

/// `D3D12_STENCIL_OP` as `MTLStencilOperation`.
fn stencil_op(o: D3D12_STENCIL_OP) -> u64 {
    (o.0 as u64).saturating_sub(1).min(7)
}

/// The D3D12 write mask (red 1, green 2, blue 4, alpha 8) as Metal's
/// (red 8, green 4, blue 2, alpha 1).
fn write_mask(m: u8) -> u64 {
    u64::from(m & 1) << 3 | u64::from(m & 2) << 1 | u64::from(m & 4) >> 1 | u64::from(m & 8) >> 3
}

/// The targets, blending, depth state and raster state of `g`.
fn graphics(g: &GraphicsState) -> Result<(RenderTargets, DepthArgs, bool, Raster), &'static str> {
    let mut t = RenderTargets { samples: u64::from(g.samples.Count.max(1)), ..Default::default() };
    let blend = host_blend(&g.blend, &g.targets);
    let independent = blend.IndependentBlendEnable.as_bool();
    for i in 0..(g.targets.NumRenderTargets as usize).min(8) {
        let format = format::pixel(g.targets.RTFormats[i].0 as u32);
        if format == mtl::INVALID && g.targets.RTFormats[i].0 != 0 {
            return Err("a target format Metal has not");
        }
        t.colors[i] = format;
        let b = &blend.RenderTarget[if independent { i } else { 0 }];
        t.blend[i] = blend_word(
            b.BlendEnable.as_bool(),
            [blend_factor(b.SrcBlend), blend_factor(b.DestBlend), blend_op(b.BlendOp)],
            [blend_factor(b.SrcBlendAlpha), blend_factor(b.DestBlendAlpha), blend_op(b.BlendOpAlpha)],
            write_mask(b.RenderTargetWriteMask),
        );
    }
    t.alpha_to_coverage = blend.AlphaToCoverageEnable.as_bool();
    let depth_format = format::pixel(g.depth_format.0 as u32);
    if format::has_depth(depth_format) {
        t.depth = depth_format;
    }
    let stencil_target = format::has_stencil(depth_format);
    if stencil_target {
        t.stencil = depth_format;
    }
    t.topology = match g.topology.0 {
        0..=3 => g.topology.0 as u64,
        QUADS | RECTANGLES => 3,
        _ => return Err("a topology Metal has not"),
    };
    let d = &g.depth;
    let depth_on = d.DepthEnable.as_bool() && t.depth != 0;
    let stencil_on = d.StencilEnable.as_bool() && stencil_target;
    let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
        [stencil_op(f.StencilFailOp), stencil_op(f.StencilDepthFailOp), stencil_op(f.StencilPassOp), compare(f.StencilFunc)]
    };
    let depth = DepthArgs {
        compare: if depth_on { compare(d.DepthFunc) } else { 7 },
        write: u64::from(depth_on && d.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL),
        stencil: u64::from(stencil_on),
        front: face(&d.FrontFace),
        back: face(&d.BackFace),
        read_mask: u64::from(d.StencilReadMask),
        write_mask: u64::from(d.StencilWriteMask),
        ..Default::default()
    };
    let r = &g.rasterizer;
    let raster = Raster {
        cull: match r.CullMode.0 {
            2 => 1,
            3 => 2,
            _ => 0,
        },
        winding: u64::from(r.FrontCounterClockwise.as_bool()),
        fill: u64::from(r.FillMode == D3D12_FILL_MODE_WIREFRAME),
        bias: [r.DepthBias as f32, r.SlopeScaledDepthBias, r.DepthBiasClamp],
        clip: u64::from(!r.DepthClipEnable.as_bool()),
    };
    Ok((t, depth, depth_on || stencil_on, raster))
}

impl MetalPipeline {
    /// A Metal pipeline for one compute shader, or vertex (or mesh) and
    /// pixel shaders with the graphics state `g`; `None` (said once per
    /// reason, counted in [`refused`]) when it cannot be made.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<MetalPipeline> {
        Self::build(shaders, g, false)
    }

    /// `VICTORY_MERGE_DRAWS`: a mesh pipeline's variant for merged runs of
    /// draws (`super::translate_merged`); `None` for other pipelines.
    pub(crate) fn new_merged(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<MetalPipeline> {
        Self::build(shaders, g, true)
    }

    fn build(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, merged: bool) -> Option<MetalPipeline> {
        let m = crate::metal::metal()?;
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none() && shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return refuse(2, "only vertex, mesh, pixel and compute stages are translated", shaders);
        }
        let mesh = find("mesh");
        let mut stages: Vec<(Arc<Shader>, Visibility)> = if let Some(cs) = compute {
            vec![(cs.clone(), Visibility::All)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms.clone(), Visibility::Mesh),
                (None, Some(vs)) => (vs.clone(), Visibility::Vertex),
                (None, None) => return refuse(2, "no vertex or mesh shader", shaders),
            };
            let mut v = vec![first];
            v.extend(find("pixel").map(|ps| (ps.clone(), Visibility::Pixel)));
            v
        };
        if stages.iter().any(|(s, _)| s.translated().is_none()) {
            return refuse(3, "a stage not translated", shaders);
        }
        if merged {
            let (ms, ps) = super::translate_merged(mesh?, find("pixel").map(Arc::as_ref))?;
            stages = vec![(ms, Visibility::Mesh)];
            stages.extend(ps.map(|ps| (ps, Visibility::Pixel)));
        } else
        // Mesh outputs over Metal's 32 KiB: translated again together with
        // the pixel shader, as the D3D12 path does.
        if let Some(ms) = mesh.filter(|_| super::link_mesh_outputs())
            && let Some(bytes) = victory_shader::emit::mesh_outputs(&ms.translated()?.host.dxil).map(|o| o.bytes())
            && bytes > super::link_mesh_over()
            && let Some((ms, ps)) = super::translate_linked(ms, find("pixel").map(Arc::as_ref))
        {
            stages = vec![(ms, Visibility::Mesh)];
            stages.extend(ps.map(|ps| (ps, Visibility::Pixel)));
        }
        let host: Vec<(&victory_shader::emit::HostShader, Visibility)> =
            stages.iter().map(|(s, v)| Some((&s.translated()?.host, *v))).collect::<Option<_>>()?;
        let layout = layout(&host, compute.is_some(), true);
        let stage_samplers = |v: Visibility| {
            let s = layout.root.for_stage(v).samplers;
            if s.is_empty() { 0 } else { crate::descriptor::metal::static_sampler_table(&s).unwrap_or(0) }
        };
        let container = |shader: &victory_shader::emit::HostShader, v: Visibility| {
            with_root_signature(&shader.dxil, &layout.root.for_stage(v).serialize())
        };
        if compute.is_some() {
            let c = match container(host[0].0, Visibility::All) {
                Ok(c) => c,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: a translated container would not take its root signature");
                    return refuse(2, "container", shaders);
                }
            };
            let compute_samplers = vec![stage_samplers(Visibility::All)];
            let made = m.compute_pipeline(&c);
            if let (Ok(p), Some(cs)) = (&made, compute) {
                note_compute(&cs.hash, p.handle, &c, p.threads);
            }
            return match made {
                Ok(p) => Some(count_made(0, MetalPipeline {
                    compute: true,
                    mesh: false,
                    handle: p.handle,
                    threads: p.threads,
                    depth: 0,
                    raster: Raster::default(),
                    layout,
                    stages,
                    geometry: None,
                    vertex_slots: 0,
                    rect_inputs: Vec::new(),
                    static_samplers: compute_samplers,
                })),
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: compute pipeline refused");
                    refuse(2, "compute pipeline", shaders)
                }
            };
        }
        let Some(g) = g else {
            return refuse(2, "a graphics pipeline without its state", shaders);
        };
        let Some((inputs, vertex_slots, rect_elems)) = vertex_inputs(&g.inputs) else {
            return refuse(0, "an input layout Metal's vertex fetch cannot read", shaders);
        };
        let rect_inputs = if !inputs.is_empty() && g.topology.0 == RECTANGLES { rect_elems } else { Vec::new() };
        // Rectangle lists without input layouts: the geometry shader that adds
        // each rectangle's fourth corner, as on the D3D12 path (which refuses
        // those whose pixel shader reads non-provoking vertex values too).
        // Rectangle lists with input layouts run as plain vertex pipelines and
        // expand rectangles into triangles at submission (`primitive::expand_rects`).
        let geometry = if inputs.is_empty() && g.topology.0 == RECTANGLES {
            if stages[0].1 != Visibility::Vertex {
                return refuse(1, "a rectangle list without a vertex shader", shaders);
            }
            if host.get(1).is_some_and(|(ps, _)| victory_shader::emit::needs_vertex_deltas(&ps.dxil)) {
                return refuse(1, "non-provoking vertex values in a rectangle list", shaders);
            }
            match victory_shader::emit::rectangle_gs(&host[0].0.dxil) {
                Ok(gs) => Some(gs),
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: no rectangle geometry shader");
                    return refuse(1, "no rectangle geometry shader", shaders);
                }
            }
        } else {
            None
        };
        let (targets, depth_args, depth_used, raster) = match graphics(g) {
            Ok(t) => t,
            Err(why) => return refuse(2, why, shaders),
        };
        let containers: Option<Vec<Vec<u8>>> = host.iter().map(|&(s, v)| container(s, v).ok()).collect();
        let Some(containers) = containers else {
            return refuse(2, "container", shaders);
        };
        let is_mesh = stages[0].1 == Visibility::Mesh;
        let fragment = (containers.len() > 1).then(|| containers[1].as_slice());
        let first = match &geometry {
            Some(gs) => Program::Geometry { vertex: &containers[0], geometry: gs },
            None if is_mesh => Program::Mesh(&containers[0]),
            None => Program::Vertex(&containers[0]),
        };
        // The system's shader compiler can drop its connection under load
        // (XPC_ERROR_CONNECTION_INTERRUPTED, seen while merged-draw variants
        // are made beside the pipelines): such a pipeline is tried again, three
        // times at most. A few merged variants crash the compiler every time;
        // those are refused, and their runs are drawn one by one.
        let mut tries = 0u64;
        let pipeline = loop {
            match m.render_pipeline(first, fragment, &targets, &inputs) {
                Ok(p) => break p,
                Err(e) if tries < 3 && e.contains("XPC_ERROR") => {
                    tries += 1;
                    tracing::info!(error = %e, tries, ?shaders, "metal: render pipeline compile interrupted; trying again");
                    std::thread::sleep(std::time::Duration::from_millis(250 * tries));
                }
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: render pipeline refused");
                    return refuse(2, "render pipeline", shaders);
                }
            }
        };
        note_graphics(shaders, pipeline.handle, if geometry.is_some() { "geometry" } else if is_mesh { "mesh" } else { "vertex" }, merged);
        let depth = if depth_used { m.depth_state(depth_args).unwrap_or(0) } else { 0 };
        let static_samplers = stages.iter().map(|&(_, v)| stage_samplers(v)).collect();
        Some(count_made(if geometry.is_some() { 3 } else if is_mesh { 2 } else { 1 }, MetalPipeline {
            compute: false,
            mesh: is_mesh,
            handle: pipeline.handle,
            threads: pipeline.threads,
            depth,
            raster,
            layout,
            stages,
            geometry: geometry.map(|_| pipeline.threads),
            vertex_slots,
            rect_inputs,
            static_samplers,
        }))
    }
}

/// `VICTORY_METAL_MESH_PULL` (`super::mesh_pull`): a mesh pipeline's pull
/// variant. Its mesh draws run as `compute` before their pass, which writes
/// each thread's vertex and its primitive's indices to the bridge's scratch
/// ring, and as an indexed draw of `render` in the pass.
pub(crate) struct PullPipeline {
    /// The mesh program as a compute pipeline, with its own layout (one
    /// stage, visible to all; its arguments are made from the graphics
    /// roots, as the mesh stage's are).
    pub(crate) compute: MetalPipeline,
    /// The vertex program that reads the ring (its one root argument, the
    /// ring's address, is the bridge's to bind) with the title pipeline's
    /// pixel program (its container and arguments unchanged) and targets.
    pub(crate) render: Handle,
    /// Where the compute program's root arguments hold the address of the
    /// draw's record and of the scratch ring (bytes in), which the bridge
    /// writes.
    pub(crate) record_at: u64,
    pub(crate) ring_at: u64,
    /// The bytes of a vertex in the ring.
    pub(crate) stride: u64,
}

impl Drop for PullPipeline {
    fn drop(&mut self) {
        if self.render != 0 {
            crate::metal::memory::bury(self.render);
        }
    }
}

/// Pull variants made and refused (by the compute pipeline, the render
/// pipeline).
static PULL_MADE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `VICTORY_METAL_MESH_PULL`: (made, compute pipeline refused, render
/// pipeline refused) pull variants so far.
pub(crate) fn pull_made() -> [u64; 3] {
    PULL_MADE.each_ref().map(|r| r.load(Ordering::Relaxed))
}

/// Mesh pipelines left without a pull variant, by reason (log only):
/// geometry emulation, a linked pair, then the mesh program's outputs as
/// `victory_shader`'s `pull_refused` reads them (per-primitive outputs, no
/// position, a clip distance, another system value), and the rest (no
/// translation, no record or ring, a root signature not taken). Pipelines
/// the bridge refused are in [`PULL_MADE`].
static PULL_NONE: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const NONE_GEOMETRY: usize = 0;
const NONE_LINKED: usize = 1;
const NONE_PRIMITIVE: usize = 2;
const NONE_NO_POSITION: usize = 3;
const NONE_CLIP: usize = 4;
const NONE_SYSTEM: usize = 5;
const NONE_OTHER: usize = 6;

/// `VICTORY_METAL_MESH_PULL`: mesh pipelines without a pull variant so far,
/// by reason ([`PULL_NONE`]).
pub(crate) fn pull_none() -> [u64; 7] {
    PULL_NONE.each_ref().map(|r| r.load(Ordering::Relaxed))
}

/// Why the mesh program in translated container `dxil` has no compute form
/// (a `NONE_*`), by the rules and in the order of `victory_shader`'s
/// `pull_refused`, read from the container's own signature parts (`OSG1`,
/// `PSG1`: the element count, the elements' offset, then 32 bytes an
/// element, its system value at 12 as a D3D_NAME and its register at 20,
/// all ones for none). Log only: `victory_shader::emit::mesh_pullable`
/// decides.
fn pull_reason(dxil: &[u8]) -> usize {
    use victory_shader::{Container, FourCC};
    let Ok(c) = Container::parse(dxil) else { return NONE_OTHER };
    let elements = |fourcc: FourCC| -> Vec<(u32, u32)> {
        let Some(part) = c.part(fourcc) else { return Vec::new() };
        let word = |at: usize| part.data.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let (Some(n), Some(first)) = (word(0), word(4)) else { return Vec::new() };
        (0..n as usize).filter_map(|i| Some((word(first as usize + 32 * i + 12)?, word(first as usize + 32 * i + 20)?))).collect()
    };
    let (outputs, prims) = (elements(FourCC::OSG1), elements(FourCC::PSG1));
    // D3D_NAME: 0 none, 1 position, 2 clip distance.
    if !prims.is_empty() {
        NONE_PRIMITIVE
    } else if !outputs.iter().any(|&(name, register)| name == 1 && register != u32::MAX) {
        NONE_NO_POSITION
    } else if outputs.iter().any(|&(name, _)| name == 2) {
        NONE_CLIP
    } else if outputs.iter().any(|&(name, _)| !matches!(name, 0 | 1)) {
        NONE_SYSTEM
    } else {
        NONE_OTHER
    }
}

impl PullPipeline {
    /// The pull variant of mesh pipeline `base` (made from `shaders` and
    /// `g`); `None` for a mesh program whose outputs have no compute form
    /// yet (clip distances), for a pipeline made of a linked pair (its
    /// pixel program reads pruned outputs), and where a pipeline is refused.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, base: &MetalPipeline) -> Option<PullPipeline> {
        let m = crate::metal::metal()?;
        let g = g?;
        if !base.mesh {
            return None;
        }
        let none = |why: usize| {
            PULL_NONE[why].fetch_add(1, Ordering::Relaxed);
            None
        };
        if base.geometry.is_some() {
            return none(NONE_GEOMETRY);
        }
        let Some(ms) = shaders.iter().find(|s| s.stage == "mesh") else { return none(NONE_OTHER) };
        if !base.stages.first().is_some_and(|(s, _)| Arc::ptr_eq(s, ms)) {
            return none(NONE_LINKED);
        }
        let Some(pulled) = super::translate_pull(ms) else {
            return none(ms.translated().map_or(NONE_OTHER, |t| pull_reason(&t.host.dxil)));
        };
        let pull = pulled.compute.clone();
        let host = &pull.translated()?.host;
        let layout = layout(&[(host, Visibility::All)], true, true);
        let (mut off, mut record_at, mut ring_at) = (0u64, None, None);
        for (index, param) in layout.root.params.iter().enumerate() {
            let index = index as u32;
            match param.kind {
                victory_shader::emit::root::ParamKind::Constants { dwords } => off += u64::from(dwords) * 4,
                kind => {
                    off = off.next_multiple_of(8);
                    let binding = &layout.stages[0];
                    let slot = |list: &[(u8, u32)]| list.iter().find(|(_, at)| *at == index).map(|(slot, _)| *slot);
                    use victory_shader::emit::root::ParamKind;
                    if matches!(kind, ParamKind::Srv) && slot(&binding.root_srvs) == Some(victory_shader::emit::PULL_RECORD) {
                        record_at = Some(off);
                    }
                    if matches!(kind, ParamKind::Uav) && slot(&binding.root_uavs) == Some(victory_shader::emit::PULL_RING) {
                        ring_at = Some(off);
                    }
                    off += 8;
                }
            }
        }
        let (Some(record_at), Some(ring_at)) = (record_at, ring_at) else {
            tracing::warn!(?shaders, "metal: mesh pull: the compute form binds no record or ring");
            return none(NONE_OTHER);
        };
        let container = match with_root_signature(&host.dxil, &layout.root.for_stage(Visibility::All).serialize()) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "metal: mesh pull: the compute form would not take its root signature");
                return none(NONE_OTHER);
            }
        };
        let compute = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) => {
                PULL_MADE[1].fetch_add(1, Ordering::Relaxed);
                tracing::warn!(error = %e, ?shaders, "metal: mesh pull: compute pipeline refused");
                return None;
            }
        };
        note_compute(&ms.hash, compute.handle, &container, compute.threads);
        let static_samplers = {
            let s = layout.root.for_stage(Visibility::All).samplers;
            vec![if s.is_empty() { 0 } else { crate::descriptor::metal::static_sampler_table(&s).unwrap_or(0) }]
        };
        let compute = MetalPipeline {
            compute: true,
            mesh: false,
            handle: compute.handle,
            threads: compute.threads,
            depth: 0,
            raster: Raster::default(),
            layout,
            stages: vec![(pull, Visibility::All)],
            geometry: None,
            vertex_slots: 0,
            rect_inputs: Vec::new(),
            static_samplers,
        };
        // The title pipeline's pixel program as that pipeline has it.
        let fragment = match base.stages.iter().find(|(_, v)| *v == Visibility::Pixel) {
            Some((ps, v)) => Some(with_root_signature(&ps.translated()?.host.dxil, &base.layout.root.for_stage(*v).serialize()).ok()?),
            None => None,
        };
        let (mut targets, ..) = graphics(g).ok()?;
        // Triangles, whatever the mesh pipeline's state names.
        targets.topology = 3;
        // The vertex program binds the ring alone.
        use victory_shader::emit::root::{Param, ParamKind, RootLayout};
        let ring = Param {
            kind: ParamKind::Srv,
            register: u32::from(victory_shader::emit::PULL_RING),
            space: victory_shader::emit::ROOT_CBV_SPACE,
            visibility: Visibility::Vertex,
        };
        let vertex_root = RootLayout { params: vec![ring], samplers: Vec::new(), flags: RootLayout::flags_for(false) };
        let vertex = match with_root_signature(&pulled.vertex, &vertex_root.serialize()) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "metal: mesh pull: the vertex program would not take its root signature");
                return none(NONE_OTHER);
            }
        };
        let render = match m.render_pipeline(Program::Vertex(&vertex), fragment.as_deref(), &targets, &[]) {
            Ok(p) => p.handle,
            Err(e) => {
                PULL_MADE[2].fetch_add(1, Ordering::Relaxed);
                tracing::info!(error = %e, ?shaders, "metal: mesh pull: render pipeline refused; mesh draws as before");
                return None;
            }
        };
        PULL_MADE[0].fetch_add(1, Ordering::Relaxed);
        note_graphics(shaders, render, "mesh pull", false);
        Some(PullPipeline { compute, render, record_at, ring_at, stride: u64::from(pulled.stride) })
    }
}

/// mac: with `VICTORY_METAL_GPU_TIMES` set, a line per compute pipeline made
/// naming its shader: the console hash (as "shader translated" gives it), the
/// handle and the hash of the container the bridge's lines give ("compute
/// pipeline <handle> ... fnv ... max threads"), and the group size the
/// converter read. A group larger than the bridge's "max threads" is bound by
/// registers. Log only.
fn note_compute(hash: &str, handle: Handle, container: &[u8], threads: [u64; 3]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_METAL_GPU_TIMES").is_some()) {
        return;
    }
    tracing::info!(
        hash,
        handle = format_args!("{handle:#x}"),
        fnv = format_args!("{:016x}", bridge_fnv(container)),
        threads = ?threads,
        dxil_bytes = container.len(),
        "metal compute pipeline"
    );
}

/// mac: with `VICTORY_METAL_GPU_TIMES` set, a line per render pipeline made
/// naming its shaders' console hashes and its handle, which the bridge's
/// "gpu by render pipeline" lines give (a pass's time goes by the first
/// pipeline it sets); `kind` is how it draws (vertex, mesh, the geometry
/// emulation), `merged` a merged run's variant. Log only.
fn note_graphics(shaders: &[Arc<Shader>], handle: Handle, kind: &str, merged: bool) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_METAL_GPU_TIMES").is_some()) {
        return;
    }
    let hashes: Vec<&str> = shaders.iter().map(|s| s.hash.as_str()).collect();
    tracing::info!(hashes = ?hashes, handle = format_args!("{handle:#x}"), kind, merged, "metal render pipeline");
}

/// The bridge's hash of a pipeline's container: FNV-1a's 64-bit prime, but
/// started from 1469598103934665603 (FNV's offset basis without its last
/// digit, `metal-bridge.sh` `make_pipeline`), which this keeps so that the
/// hashes match the bridge's lines and `VICTORY_METAL_CONCURRENT_PIPES`.
fn bridge_fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(1_469_598_103_934_665_603, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(1_099_511_628_211)
    })
}

/// Counts a pipeline made of kind `kind` (compute, vertex, mesh, geometry).
fn count_made(kind: usize, p: MetalPipeline) -> MetalPipeline {
    MADE[kind].fetch_add(1, Ordering::Relaxed);
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv_is_the_bridges() {
        // The bridge's loop over these bytes gives these.
        assert_eq!(bridge_fnv(b""), 0x1465_0fb0_739d_0383);
        assert_eq!(bridge_fnv(b"a"), 0x44bd_8ad4_73cd_9906);
        assert_eq!(bridge_fnv(b"foobar"), 0x88fa_d7c0_a8ff_07f2);
    }

    #[test]
    fn d3d12_render_state_values_become_metals() {
        // ZERO, ONE, SRC_ALPHA, INV_SRC_ALPHA, DEST_COLOR, BLEND_FACTOR.
        let got: Vec<u64> = [1, 2, 5, 6, 9, 14].iter().map(|&b| blend_factor(D3D12_BLEND(b))).collect();
        assert_eq!(got, [0, 1, 4, 5, 6, 11]);
        assert_eq!(blend_op(D3D12_BLEND_OP_REV_SUBTRACT), 2);
        assert_eq!(compare(D3D12_COMPARISON_FUNC_LESS_EQUAL), 3);
        assert_eq!(compare(D3D12_COMPARISON_FUNC(0)), 7);
        assert_eq!(stencil_op(D3D12_STENCIL_OP_REPLACE), 2);
        assert_eq!(write_mask(0xf), 0xf);
        assert_eq!(write_mask(1), 8, "red");
        assert_eq!(write_mask(8), 1, "alpha");
    }

    #[test]
    fn graphics_state_becomes_targets_depth_and_raster() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(28);
        g.targets.RTFormats[1] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(10);
        g.depth_format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(20);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.rasterizer.FrontCounterClockwise = true.into();
        let (t, d, used, r) = graphics(&g).unwrap();
        assert_eq!(t.colors[..3], [mtl::RGBA8_UNORM, mtl::RGBA16_FLOAT, 0]);
        assert_eq!((t.depth, t.stencil), (mtl::DEPTH32_FLOAT_STENCIL8, mtl::DEPTH32_FLOAT_STENCIL8));
        assert_eq!(t.topology, 3);
        assert!(used);
        assert_eq!((d.compare, d.write, d.stencil), (1, 1, 0), "less, written, no stencil");
        assert_eq!((r.cull, r.winding, r.clip), (0, 1, 0));
        // D3D12's default blend: one, zero, add, every channel.
        assert_eq!(t.blend[0], blend_word(false, [1, 0, 0], [1, 0, 0], 15));
    }
}
