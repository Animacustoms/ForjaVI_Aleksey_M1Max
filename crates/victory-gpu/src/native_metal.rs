//! The native Metal backend's bridge (docs/metal/): with `VICTORY_METAL=1`,
//! a connection to `victory-metal-host`, the Mac-side dylib that
//! `tools/macos/victory.sh` injects into Wine's process, and the title's
//! physical memory as Metal buffers there.
//!
//! Each physical section (`xmem`) gets one canonical buffer, made without a
//! copy over `xmem`'s own view of the whole section and kept resident; the
//! title's views of it are recorded, so any title address in them resolves
//! to (canonical buffer, section offset) (`victory_metal_proto::registry`;
//! DECISIONS D7). The D3D12 path stays the one drawing; nothing is routed
//! here yet (MIGRATION_PLAN M2).

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Duration;
use victory_metal_proto::registry::{Registry, Resolved};
use victory_metal_proto::{Client, Record};

const WAIT: Duration = Duration::from_secs(10);

struct State {
    client: Client,
    registry: Registry,
    next: u32,
    /// Where the Mac side answers each canonical buffer's GPU address.
    gpu: HashMap<u32, Box<u64>>,
    bytes: usize,
}

static STATE: OnceLock<Option<Mutex<State>>> = OnceLock::new();

/// Connects once, when `VICTORY_METAL=1`; a failure is logged and leaves the
/// bridge off. Called from the first memory hook or from host start-up,
/// whichever is first (the title maps physical memory before it makes a
/// device).
pub(crate) fn connect() {
    STATE.get_or_init(|| {
        if !crate::switch::on("VICTORY_METAL") {
            return None;
        }
        match Client::connect(Duration::from_secs(5)) {
            Ok(client) => {
                tracing::info!(device = %client.shared().device(), "native Metal bridge connected");
                Some(Mutex::new(State {
                    client,
                    registry: Registry::default(),
                    next: 1,
                    gpu: HashMap::new(),
                    bytes: 0,
                }))
            }
            Err(e) => {
                tracing::warn!("native Metal bridge off: {e}");
                None
            }
        }
    });
}

fn state() -> Option<MutexGuard<'static, State>> {
    connect();
    STATE
        .get()?
        .as_ref()
        .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Whether the bridge is on (connecting the first time).
pub fn on() -> bool {
    connect();
    STATE.get().is_some_and(Option::is_some)
}

/// `xmem` made section `key` of `size` bytes, and maps all of it at `whole`
/// for itself while the section lives.
pub fn section_made(key: usize, whole: usize, size: usize) {
    let Some(mut s) = state() else { return };
    let id = s.next;
    s.next += 1;
    let reply = Box::new(0u64);
    let reply_at = &*reply as *const u64 as u64;
    s.client.push(&Record::make_buffer_reply(
        id,
        whole as u64,
        size as u64,
        reply_at,
    ));
    s.client.push(&Record::resident(id, true));
    s.gpu.insert(id, reply);
    s.registry.add_section(key, size, id);
    s.bytes += size;
    let (sections, _) = s.registry.counts();
    tracing::info!(
        size,
        whole = format_args!("{whole:#x}"),
        sections,
        total_mb = s.bytes >> 20,
        "native Metal: canonical buffer for a physical section"
    );
}

/// `xmem` is dropping section `key` (its views are gone): its buffer goes,
/// and the GPU is done with it before `xmem` unmaps the memory.
pub fn section_dropped(key: usize) {
    let Some(mut s) = state() else { return };
    let Some(id) = s.registry.remove_section(key) else {
        return;
    };
    s.client.push(&Record::resident(id, false));
    s.client.push(&Record::free_buffer(id));
    s.gpu.remove(&id);
    let fence = s.client.commit();
    if let Err(e) = s.client.wait(fence, WAIT) {
        tracing::warn!("native Metal: freeing a section's buffer: {e}");
    }
}

/// The title committed `[at, at + len)` of private memory (read-write,
/// whole 64 KiB pages): a buffer over it, replacing those over earlier
/// commits it overlaps (which may have been decommitted in between: a
/// buffer keeps the pages it was made over).
pub fn private_committed(at: usize, len: usize) {
    let Some(mut s) = state() else { return };
    let id = s.next;
    s.next += 1;
    let reply = Box::new(0u64);
    let reply_at = &*reply as *const u64 as u64;
    let gone = s.registry.add_region(at, len, id);
    if !gone.is_empty() {
        // The old and the new buffer over the same pages must not meet in one
        // command buffer (DECISIONS D6).
        s.client.commit();
        for old in gone {
            s.client.push(&Record::resident(old, false));
            s.client.push(&Record::free_buffer(old));
            s.gpu.remove(&old);
        }
    }
    s.client.push(&Record::make_buffer_reply(
        id, at as u64, len as u64, reply_at,
    ));
    s.client.push(&Record::resident(id, true));
    s.gpu.insert(id, reply);
    let (regions, bytes) = s.registry.region_counts();
    if regions.is_power_of_two() {
        tracing::info!(
            regions,
            mb = bytes >> 20,
            "native Metal: private regions as buffers"
        );
    }
}

/// The title released the reservation at `at`.
pub fn private_released(at: usize) {
    let Some(mut s) = state() else { return };
    if let Some(id) = s.registry.remove_region(at) {
        s.client.push(&Record::resident(id, false));
        s.client.push(&Record::free_buffer(id));
        s.gpu.remove(&id);
    }
}

/// The title mapped `[at, at + len)` to `section`'s bytes from `offset`.
pub(crate) fn view_mapped(at: usize, len: usize, section: usize, offset: usize) {
    if let Some(mut s) = state()
        && !s.registry.add_view(at, len, section, offset)
    {
        tracing::debug!(
            at = format_args!("{at:#x}"),
            len,
            "native Metal: view of an unknown section"
        );
    }
}

/// The title unmapped the view at `at`.
pub(crate) fn view_unmapped(at: usize) {
    if let Some(mut s) = state() {
        s.registry.remove_view(at);
    }
}

/// `[at, at + len)` of title memory as a canonical buffer, an offset, and the
/// GPU address of that byte; `None` outside physical memory.
#[allow(dead_code)] // M2: bindings and heap entries resolve through it
pub(crate) fn resolve(at: usize, len: usize) -> Option<(Resolved, u64)> {
    let mut s = state()?;
    let r = s.registry.resolve(at, len)?;
    let read = |s: &State| {
        s.gpu.get(&r.buffer).map_or(0, |g| {
            // SAFETY: the Mac side writes the answer once, before the
            // commit after it completes.
            unsafe { std::ptr::read_volatile(&**g) }
        })
    };
    let mut gpu = read(&s);
    if gpu == 0 {
        let fence = s.client.commit();
        s.client.wait(fence, WAIT).ok()?;
        gpu = read(&s);
    }
    (gpu != 0).then_some((r, gpu + r.offset))
}

/// Compute pipelines sent to the Mac side, with where each answers
/// (1 made, 2 refused): counted in the census line.
static PIPELINES: Mutex<Vec<Box<u64>>> = Mutex::new(Vec::new());

/// Has the Mac side convert and make compute pipeline `dxil` with the host
/// root signature (`pipeline::host`), when the bridge is on.
pub(crate) fn compute_pipeline(
    params: &[windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER1],
    samplers: &[windows::Win32::Graphics::Direct3D12::D3D12_STATIC_SAMPLER_DESC],
    dxil: &[u8],
) {
    let Some(mut s) = state() else { return };
    let (params, samplers) = root_signature(params, samplers);
    let id = s.next;
    s.next += 1;
    let answer = Box::new(0u64);
    // The heap flags, as the host root signature sets them (compute: no input layout).
    s.client.push(&Record::make_compute_dxil(
        id,
        0xc00,
        &params,
        &samplers,
        dxil,
        &*answer as *const u64 as u64,
    ));
    PIPELINES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(answer);
}

/// Graphics stages sent to the Mac side, by `IRShaderStage`, with their
/// answers: counted in the census line.
static STAGES: Mutex<Vec<(u32, Box<u64>)>> = Mutex::new(Vec::new());

/// Has the Mac side convert graphics stage `dxil` (D3D12's `visibility`
/// names the stage) with the host root signature (M3; counted only).
pub(crate) fn graphics_stage(
    visibility: windows::Win32::Graphics::Direct3D12::D3D12_SHADER_VISIBILITY,
    params: &[windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER1],
    samplers: &[windows::Win32::Graphics::Direct3D12::D3D12_STATIC_SAMPLER_DESC],
    dxil: &[u8],
) {
    use windows::Win32::Graphics::Direct3D12::*;
    let stage = match visibility {
        D3D12_SHADER_VISIBILITY_VERTEX => 1,
        D3D12_SHADER_VISIBILITY_PIXEL => 2,
        D3D12_SHADER_VISIBILITY_MESH => 5,
        D3D12_SHADER_VISIBILITY_AMPLIFICATION => 6,
        _ => return,
    };
    let Some(mut s) = state() else { return };
    let (params, samplers) = root_signature(params, samplers);
    let id = s.next;
    s.next += 1;
    let answer = Box::new(0u64);
    // The host root signature's flags for graphics: input layout and both heaps.
    s.client.push(&Record::make_stage_dxil(
        id,
        stage,
        0xc01,
        &params,
        &samplers,
        dxil,
        &*answer as *const u64 as u64,
    ));
    STAGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((stage, answer));
}

/// Per stage (vertex, pixel, mesh, amplification): sent, made, refused.
fn stage_counts() -> [(usize, usize, usize); 4] {
    let list = STAGES.lock().unwrap_or_else(|e| e.into_inner());
    std::array::from_fn(|k| {
        let stage = [1, 2, 5, 6][k];
        let of: Vec<u64> = list
            .iter()
            .filter(|(s, _)| *s == stage)
            // SAFETY: the Mac side writes each answer once.
            .map(|(_, a)| unsafe { std::ptr::read_volatile(&**a) })
            .collect();
        (
            of.len(),
            of.iter().filter(|&&v| v == 1).count(),
            of.iter().filter(|&&v| v == 2).count(),
        )
    })
}

/// The host root signature (`pipeline::host`) as the ring carries it.
fn root_signature(
    params: &[windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER1],
    samplers: &[windows::Win32::Graphics::Direct3D12::D3D12_STATIC_SAMPLER_DESC],
) -> (Vec<victory_metal_proto::RootParam>, Vec<[u32; 13]>) {
    use victory_metal_proto::RootParam;
    use windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    let params: Vec<RootParam> = params
        .iter()
        .map(|p| {
            // SAFETY: the union member the parameter's type names.
            let (register, space, value) = unsafe {
                if p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS {
                    let c = p.Anonymous.Constants;
                    (c.ShaderRegister, c.RegisterSpace, c.Num32BitValues)
                } else {
                    let d = p.Anonymous.Descriptor;
                    (d.ShaderRegister, d.RegisterSpace, d.Flags.0 as u32)
                }
            };
            RootParam {
                kind: p.ParameterType.0 as u32,
                register,
                space,
                value,
                visibility: p.ShaderVisibility.0 as u32,
            }
        })
        .collect();
    let samplers: Vec<[u32; 13]> = samplers
        .iter()
        // SAFETY: D3D12's static sampler description is 13 four-byte fields.
        .map(|d| unsafe { std::ptr::from_ref(d).cast::<[u32; 13]>().read() })
        .collect();
    (params, samplers)
}

/// Compute pipelines sent, made and refused on the Mac side so far.
fn pipeline_counts() -> (usize, usize, usize) {
    let list = PIPELINES.lock().unwrap_or_else(|e| e.into_inner());
    let answered = |v: u64| {
        list.iter()
            // SAFETY: the Mac side writes each answer once.
            .filter(|a| unsafe { std::ptr::read_volatile(&***a) } == v)
            .count()
    };
    (list.len(), answered(1), answered(2))
}

/// The bridge, when connected.
#[allow(dead_code)] // M2
pub(crate) fn with_client<T>(f: impl FnOnce(&mut Client) -> T) -> Option<T> {
    state().map(|mut s| f(&mut s.client))
}

/// What the title's descriptor slots hold, as the native backend would see
/// them (MIGRATION_PLAN M2): raw and structured buffers it can serve from the
/// registry now, typed buffers and textures it needs Metal textures for (M3),
/// and buffers outside every registered range. Counted per slot made, and
/// logged every 5 s while slots are made.
pub(crate) mod census {
    use crate::descriptor::View;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    #[derive(Clone, Copy)]
    enum C {
        BufferResolved,
        BufferUnresolved,
        Typed,
        Texture,
        DefaultView,
        Sampler,
        Other,
    }
    const NAMES: [&str; 7] = [
        "buffers resolved",
        "buffers outside the registry",
        "typed buffers",
        "textures",
        "buffers in their own default view",
        "samplers",
        "other",
    ];
    static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);

    /// A buffer description's raw flag and structure stride, from its words
    /// (D3D12's layout): shader resource or unordered access.
    fn raw_or_structured(desc: &[u32; 10], unordered: bool) -> bool {
        let (stride, flags) = if unordered {
            (desc[5], desc[8])
        } else {
            (desc[6], desc[7])
        };
        flags & 1 != 0 || stride != 0
    }

    fn buffer(at: u64, len: u64) -> C {
        if super::resolves(at as usize, len as usize) {
            C::BufferResolved
        } else {
            C::BufferUnresolved
        }
    }

    fn classify(view: &View) -> C {
        let resource_view = |resource: usize, desc: &Option<[u32; 10]>, unordered: bool| {
            let this = resource as crate::object::This;
            if crate::resource::host_copy(this).is_some() {
                return C::Texture;
            }
            match (crate::resource::buffer_bytes(this), desc) {
                (Some((data, len)), Some(d)) if raw_or_structured(d, unordered) => {
                    buffer(data as u64, len)
                }
                (Some(_), Some(_)) => C::Typed,
                (Some(_), None) => C::DefaultView,
                _ => C::Other,
            }
        };
        match view {
            &View::Constant(at, size) => buffer(at, u64::from(size)),
            View::Shader(r, d) => resource_view(*r, d, false),
            View::Unordered(r, _, d) => resource_view(*r, d, true),
            View::Sampler(_) | View::ConsoleSampler(_) => C::Sampler,
            // A view of memory with a resource description: a texture, or a
            // buffer whose width and address the words hold
            // (`descriptor::host::make`).
            View::Placed(unordered, resource, desc) => {
                if resource[0] != 1 {
                    return C::Texture;
                }
                let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                match <&[u32; 10]>::try_from(&desc[..10]) {
                    Ok(words) if raw_or_structured(words, *unordered) => buffer(at, len),
                    Ok(_) => C::Typed,
                    Err(_) => C::Other,
                }
            }
        }
    }

    static SUBMISSIONS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static WORK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    /// Counts a submission by its lists' (draws, dispatches): nothing,
    /// compute only, draws only, or both; with the dispatches in each kind.
    /// Compute-only submissions can go to the native queue whole, without
    /// any ordering against D3DMetal's (MIGRATION_PLAN M2).
    pub(crate) fn submission(lists: impl Iterator<Item = (u64, u64)>) {
        if !super::on() {
            return;
        }
        let (draws, dispatches) = lists.fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let kind = match (draws, dispatches) {
            (0, 0) => 0,
            (0, _) => 1,
            (_, 0) => 2,
            _ => 3,
        };
        SUBMISSIONS[kind].fetch_add(1, Relaxed);
        WORK[kind].fetch_add(dispatches, Relaxed);
    }

    /// Counts slot `view` (when the bridge is on).
    pub(crate) fn note(view: &View) {
        if !super::on() {
            return;
        }
        COUNTS[classify(view) as usize].fetch_add(1, Relaxed);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_none_or(|t| t.elapsed().as_secs() >= 5) {
            *last = Some(Instant::now());
            let counts: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
            let total: u64 = counts.iter().sum();
            let text = NAMES
                .iter()
                .zip(&counts)
                .filter(|(_, n)| **n > 0)
                .map(|(name, n)| format!("{name} {n}"))
                .collect::<Vec<_>>()
                .join(", ");
            tracing::info!("native Metal census of descriptor slots made, {total} in all: {text}");
            let s: Vec<u64> = SUBMISSIONS.iter().map(|c| c.load(Relaxed)).collect();
            let w: Vec<u64> = WORK.iter().map(|c| c.load(Relaxed)).collect();
            tracing::info!(
                "native Metal census of submissions: {} empty, {} compute only ({} dispatches), {} draws only, {} both ({} dispatches)",
                s[0],
                s[1],
                w[1],
                s[2],
                s[3],
                w[3]
            );
            let (sent, made, refused) = super::pipeline_counts();
            tracing::info!(
                "native Metal compute pipelines from DXIL: {sent} sent, {made} made, {refused} refused"
            );
            let st = super::stage_counts();
            tracing::info!(
                "native Metal graphics stages from DXIL (sent, made, refused): vertex {:?}, pixel {:?}, mesh {:?}, amplification {:?}",
                st[0],
                st[1],
                st[2],
                st[3]
            );
        }
    }
}

/// Whether `[at, at + len)` lies in one registered buffer.
fn resolves(at: usize, len: usize) -> bool {
    state().is_some_and(|s| s.registry.resolve(at, len).is_some())
}
