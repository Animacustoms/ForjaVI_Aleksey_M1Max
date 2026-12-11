//! mac: title textures as Metal textures (`VICTORY_GPU=metal`).
//!
//! One Metal texture per texture memory (`crate::resource::memory_key`), as
//! the D3D12 path has one host texture per memory: title textures at the
//! same memory with the same shape share it, each viewing it in its own
//! format. Render targets, depth targets and textures shaders write live
//! on the GPU only. What the title writes into a texture's memory itself
//! (streamed pages, glyph atlases) is detiled from its console layout into
//! staging memory of ours, wrapped for the GPU, and copied in by a blit:
//! at first use, and again when the memory changed ([`MetalTexture::refresh`],
//! looked at once a frame): as the write watch says (`crate::watch`, as the
//! D3D12 path's staging asks it), which costs nothing while nobody writes,
//! else, for memory it does not track, as a sampled checksum says.
//!
//! shortcut: textures are kept for the run; a change the sampled checksum
//! misses (untracked memory) is not uploaded.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use rayon::prelude::*;

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::format::{self, mtl};
use super::upload_stats::C as Stat;
use super::{Handle, Object, Stream, TextureArgs, ViewArgs};
use crate::object::This;
use crate::resource::{MemoryKey, ResourceDesc};

/// `D3D12_RESOURCE_FLAGS` the texture's uses come from.
const RENDER_TARGET: u32 = 1;
const DEPTH_FLAG: u32 = 2;
const UNORDERED: u32 = 4;

/// D3D12 resource dimensions.
const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;

/// `MTLTextureType` values.
#[allow(dead_code)]
pub(crate) mod kind {
    pub(crate) const ONE: u64 = 0;
    pub(crate) const ONE_ARRAY: u64 = 1;
    pub(crate) const TWO: u64 = 2;
    pub(crate) const TWO_ARRAY: u64 = 3;
    pub(crate) const TWO_MULTISAMPLE: u64 = 4;
    pub(crate) const CUBE: u64 = 5;
    pub(crate) const CUBE_ARRAY: u64 = 6;
    pub(crate) const THREE: u64 = 7;
    pub(crate) const TWO_MULTISAMPLE_ARRAY: u64 = 8;
}

/// A view's place in its texture: format, `MTLTextureType`, first level,
/// levels, first slice, slices, and packed `ViewArgs.swizzle` (0: identity).
pub(crate) type ViewKey = (u64, u64, u32, u32, u32, u32, u64);

/// Which side of a depth/stencil texture and its compute twin is newer.
pub(crate) const BOTH: u8 = 0;
pub(crate) const DEPTH: u8 = 1;
pub(crate) const TWIN: u8 = 2;

/// Compute-writable colour planes for a depth/stencil texture that shaders
/// write via UAV (matching `crate::twin` on D3D12): plane 0 holds 16-bit or
/// 32-bit raw depth bits (`R16_UINT` / `R32_UINT`), and plane 1 (when stencil
/// is present) holds 8-bit stencil (`R8_UINT`).
pub(crate) struct DepthTwin {
    pub(crate) planes: Vec<Arc<MetalTexture>>,
    pub(crate) is_u16: bool,
    pub(crate) newer: AtomicU8,
}

/// A title texture memory on Metal.
pub(crate) struct MetalTexture {
    pub(crate) handle: Handle,
    pub(crate) resource_id: u64,
    pub(crate) format: u64,
    pub(crate) console_format: u32,
    pub(crate) kind: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Depth of a 3D texture, else array slices.
    pub(crate) depth_or_layers: u32,
    pub(crate) mips: u32,
    pub(crate) samples: u32,
    /// The GPU writes it (render target, depth, unordered access): never
    /// uploaded from title memory.
    pub(crate) target: bool,
    /// Set if an aliased resource later uses this texture as a GPU target/UAV.
    gpu_written: AtomicBool,
    /// Its `MTLTextureUsage`: render targets and shader writes need theirs.
    pub(crate) usage: u64,
    pub(crate) memory: usize,
    layout: Option<victory_formats::texture::Layout>,
    /// Per-subresource byte spans `(start, end)` in tiled memory (`slice * mips + mip`).
    spans: Vec<(usize, usize)>,
    /// The memory a look asks the write watch about (or sums), start and
    /// length: all of the layout's, or less of it with
    /// `VICTORY_METAL_DETILE_FAST=1` ([`watched_span`]). Length 0 without a layout.
    watched: (usize, usize),
    /// Per-subresource content hash last uploaded (0: never, 1: all zeros) and
    /// 64 KiB page numbers known unmapped from `take_split`.
    state: Mutex<RefreshState>,
    /// Frame of the last change check, and the checksum of the memory last
    /// uploaded (0: not yet).
    checked: AtomicU64,
    sum: AtomicU64,
    uploading: AtomicBool,
    /// In [`VIEWED`], and how many live descriptor-heap slots currently name it.
    listed: AtomicBool,
    /// mac (`VICTORY_METAL_UPLOAD_QUEUE=1`): in [`UNTRIED`] now, so that the
    /// other slots that name it do not queue it again.
    queued_untried: AtomicBool,
    live_slots: AtomicUsize,
    /// Last frame this texture was looked up or bound (`evict_unused` LRU).
    last_used: AtomicU64,
    /// Estimated GPU memory footprint in bytes (for cache budgeting).
    est_bytes: u64,
    /// The write watch on its memory, attached lazily while viewed (detached
    /// when `live_slots == 0` or `gpu_written` so dead textures leave `GUARDS`).
    tracked: Mutex<Option<crate::watch::Tracked>>,
    /// `0` = unattached, `1` = attached to write watch, `2` = untracked memory.
    tracked_state: AtomicU8,
    /// Dense dirty bit in `crate::watch` (`u32::MAX` if none).
    tracked_bit: AtomicU32,
    /// An upload was tried (made, or failed: not tried again until the
    /// memory changes).
    tried: AtomicBool,
    /// Lowest mip level viewed by any SRV (or 0 once copied/default-viewed;
    /// `u8::MAX` before any view). Mips finer than this are skipped until viewed.
    min_viewed_mip: AtomicU8,
    /// Set when a new SRV lowers `min_viewed_mip` after initial upload so the
    /// newly exposed finer mips upload without waiting for a memory write.
    needs_mip_upload: AtomicBool,
    views: RwLock<HashMap<ViewKey, Object>>,
    /// Finest mip levels the title has that this texture leaves out
    /// (`VICTORY_METAL_TEX_MIP_DROP`, memory on small Macs): level `n` of the
    /// title is level `n - drop` here. `width`, `height` and `mips` stay the
    /// title's.
    pub(crate) drop: u32,
    /// Compute-writable twin for depth/stencil textures written through UAVs.
    twin: OnceLock<Option<DepthTwin>>,
    /// The frame the GPU last wrote it in, as a target or a copy's
    /// destination (`u64::MAX`: never).
    pub(crate) written: AtomicU64,
    /// mac (`VICTORY_METAL_MESH_PULL`, [`MetalTexture::depth_alone`]): how
    /// passes have used it as their depth attachment: 0 never, `u64::MAX`
    /// in a pass with a colour target, else one more than the frame of the
    /// first pass without.
    depth_use: AtomicU64,
    /// mac: its bits in the census of render targets that could go without
    /// shader write and pixel format views (`super::rt_usage`).
    pub(crate) census: AtomicU8,
    /// mac (`VICTORY_METAL_RT_LAZY_USAGE`): made without shader write and
    /// pixel format views, to be promoted at the first use that needs
    /// either ([`promote`]).
    lazy: Option<Lazy>,
    /// The texture it was promoted to: its views are that one's from then on.
    successor: OnceLock<Arc<MetalTexture>>,
}

#[cfg(test)]
thread_local! {
    /// Tests make lazy render targets on their own thread without the switch.
    static TEST_LAZY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests leave out mip levels on their own thread without `VICTORY_METAL_TEX_MIP_DROP`.
    static TEST_DROP: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Whether candidates are made lazily (`super::rt_usage::lazy`).
fn lazy_on() -> bool {
    #[cfg(test)]
    if TEST_LAZY.with(|c| c.get()) {
        return true;
    }
    super::rt_usage::lazy()
}

/// Where a lazily made texture is in `TEXTURES`, and the description its
/// promoted texture is made from.
struct Lazy {
    key: (MemoryKey, u64),
    desc: ResourceDesc,
}

#[derive(Default)]
struct RefreshState {
    hashes: Vec<u64>,
    /// Per-64 KiB page content hash within `[memory, memory + len)` (0: unknown,
    /// 1: all zeros / unmapped, >= 4: non-zero `hash_bytes`).
    page_hashes: Vec<u64>,
    unmapped: BTreeSet<usize>,
}

// SAFETY: the texture's memory address is only read; the handles are
// retained Metal objects.
unsafe impl Send for MetalTexture {}
// SAFETY: as above.
unsafe impl Sync for MetalTexture {}

impl MetalTexture {
    /// mac (`VICTORY_METAL_MESH_PULL`): notes a pass with this texture as its
    /// depth attachment, with colour targets (`colours`) or without, and
    /// says whether the pass's mesh draws may be pulled: only where the
    /// texture has never been the depth of a pass with a colour target, and
    /// was first a depth attachment two frames ago or more (a frame's
    /// depth-only pass comes before its colour passes).
    ///
    /// A pulled draw's positions are computed by a compute program, a mesh
    /// draw's by a mesh program converted with position invariance
    /// (`metal-bridge.sh` `msc_compat_flags`, 16), which on an M1 Max fuses
    /// a multiply and its add where the compute program rounds both: the
    /// depths differ by a unit in the last place (measured: 25,183 of
    /// 65,536 pixels of one triangle). A depth pre-pass drawn one way and
    /// its colour passes the other fail their depth tests in stripes. A
    /// depth target that only depth-only passes draw to (a shadow map) is
    /// read with a bias and takes either.
    pub(crate) fn depth_alone(&self, colours: bool) -> bool {
        if colours {
            self.depth_use.store(u64::MAX, Ordering::Relaxed);
            return false;
        }
        let now = crate::frame::current() + 1;
        match self.depth_use.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) | Err(u64::MAX) => false,
            Err(first) => now >= first + 2,
        }
    }
}

impl Drop for MetalTexture {
    fn drop(&mut self) {
        if self.census.load(Ordering::Relaxed) & super::rt_usage::CANDIDATE != 0 {
            super::rt_usage::note_gone(self.handle);
        }
        if let Ok(mut views) = self.views.write() {
            for (_, v) in views.drain() {
                if v.handle != 0 {
                    super::memory::bury(v.handle);
                }
            }
        }
        if self.handle != 0 {
            super::memory::bury(self.handle);
        }
    }
}

/// Textures by memory key and, for compressed ones, the format class: the
/// title reads one memory in block formats Metal makes no views between.
///
/// mac (from macbox-gdk 68188b2): in [`TEXTURE_SHARDS`] maps, each with a
/// lock of its own, by the 64 KiB page the memory starts in
/// ([`texture_shard`]). A key holds its memory's address, so every key is in
/// one map only, and what is in the maps together is what the one map held.
/// The threads syncing a heap look textures up side by side
/// ([`texture_of`]); with one lock each of them wrote the same lock word.
static TEXTURES: [RwLock<Option<TextureMap>>; TEXTURE_SHARDS] = [const { RwLock::new(None) }; TEXTURE_SHARDS];
const TEXTURE_SHARDS: usize = 64;
type TextureMap = HashMap<(MemoryKey, u64), Arc<MetalTexture>>;
/// Secondary index from base memory address to `TEXTURES` keys for O(1) eviction.
static BY_MEMORY: Mutex<Option<HashMap<usize, Vec<(MemoryKey, u64)>>>> = Mutex::new(None);

/// The map of [`TEXTURES`] with the textures of the memory at `memory`.
#[inline]
fn texture_shard(memory: usize) -> &'static RwLock<Option<TextureMap>> {
    &TEXTURES[(memory >> 16) & (TEXTURE_SHARDS - 1)]
}

/// Evicts non-target `MetalTexture`s at `memory` from `TEXTURES` when no live
/// title `Resource` or placed texture remains at that address. Any live
/// descriptor heap slot or in-flight command buffer keeps its `Arc<MetalTexture>`
/// alive until overwritten or finished, and `Drop` defers Metal handle release
/// via `memory::bury`.
pub(crate) fn forget_at(memory: u64) {
    let keys = {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.as_mut().and_then(|m| m.remove(&(memory as usize)))
    };
    let Some(keys) = keys else {
        return;
    };
    let mut kept = Vec::new();
    let mut evicted = Vec::new();
    {
        let mut map = texture_shard(memory as usize).write().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = map.as_mut() {
            for k in keys {
                if m.get(&k).is_some_and(|t| t.target) {
                    kept.push(k);
                } else if let Some(t) = m.remove(&k) {
                    evicted.push(t);
                }
            }
        }
    }
    if !kept.is_empty() {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::new).entry(memory as usize).or_default().extend(kept);
    }
    drop(evicted);
}

/// Evicts cold, unreferenced non-target `MetalTexture`s (`live_slots == 0`) from
/// `TEXTURES`, releasing their backing slots in `tex_heaps` back to Metal.
pub(crate) fn evict_unused(frame: u64) {
    const UNUSED_HIGH: u64 = 256 << 20;
    const UNUSED_LOW: u64 = 64 << 20;
    const TOTAL_HIGH: u64 = 3 << 30;
    const MIN_AGE: u64 = 30;
    let (live_b, unused_b, mut cands) = {
        let (mut lb, mut ub) = (0u64, 0u64);
        let mut cands: Vec<(u64, (MemoryKey, u64), usize, u64)> = Vec::new();
        // Map by map: a texture made or dropped meanwhile is counted in the next call.
        let mut any = false;
        for shard in &TEXTURES {
            let map = shard.read().unwrap_or_else(|e| e.into_inner());
            let Some(m) = map.as_ref() else { continue };
            any = true;
            for (&k, t) in m {
                if t.target {
                    continue;
                }
                if t.live_slots.load(Ordering::Acquire) > 0 {
                    lb += t.est_bytes;
                } else {
                    ub += t.est_bytes;
                    let lu = t.last_used.load(Ordering::Relaxed);
                    if frame.saturating_sub(lu) >= MIN_AGE {
                        cands.push((lu, k, t.memory, t.est_bytes));
                    }
                }
            }
        }
        if !any {
            return;
        }
        (lb, ub, cands)
    };
    if std::env::var_os("VICTORY_METAL_MEMLOG").is_some() && frame.is_multiple_of(60) {
        tracing::info!(frame, live_mb = live_b >> 20, unused_mb = unused_b >> 20, cold = cands.len(), "metal textures: live slots / unused (evict_unused)");
    }
    if (unused_b > UNUSED_HIGH || live_b + unused_b > TOTAL_HIGH) && !cands.is_empty() {
        cands.sort_unstable_by_key(|&(lu, _, _, _)| lu);
        let mut rem_unused = unused_b;
        let mut evicted = Vec::new();
        let mut by_remove: Vec<(usize, (MemoryKey, u64))> = Vec::new();
        // In the order of their last use, each under the lock of its memory's map.
        for (_, k, mem, sz) in cands {
            if rem_unused <= UNUSED_LOW && live_b + rem_unused <= TOTAL_HIGH {
                break;
            }
            let mut map = texture_shard(mem).write().unwrap_or_else(|e| e.into_inner());
            let Some(m) = map.as_mut() else { continue };
            let ok = m.get(&k).is_some_and(|t| {
                !t.target
                    && t.live_slots.load(Ordering::Acquire) == 0
                    && frame.saturating_sub(t.last_used.load(Ordering::Relaxed)) >= MIN_AGE
            });
            if ok && let Some(t) = m.remove(&k) {
                rem_unused = rem_unused.saturating_sub(sz);
                by_remove.push((mem, k));
                evicted.push(t);
            }
        }
        if !by_remove.is_empty() {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bm) = by.as_mut() {
                for (mem, k) in by_remove {
                    if let Some(v) = bm.get_mut(&mem) {
                        v.retain(|x| *x != k);
                        if v.is_empty() {
                            bm.remove(&mem);
                        }
                    }
                }
            }
        }
        drop(evicted);
    }
}
/// A viewed texture's place in [`VIEWED`].
///
/// mac (`VICTORY_METAL_VIEWED_FAST=1`, from macbox-gdk 9344fd0): with a copy
/// of its tracker's write-watch bit, kept while a look may pass the texture
/// over as long as the bit is clean: it was uploaded before, no finer mip
/// waits, and its memory has a tracker with a bit. A look then asks the bit
/// alone ([`ViewedEntry::kept_clean`]) and reads nothing of the texture (each
/// is somewhere else in memory; the reference counts over 30,000 viewed). The
/// bit is forgotten ([`ViewedEntry::keep`]) at the next look that reads the
/// texture and finds one of the three no longer so; a look reads it when the
/// kept bit says written, when none is kept, and every texture in the walk
/// that takes entries out ([`scan_all`]).
struct ViewedEntry {
    tex: Arc<MetalTexture>,
    /// `u32::MAX`: none kept.
    bit: AtomicU32,
}

impl ViewedEntry {
    fn new(tex: Arc<MetalTexture>) -> Self {
        Self { tex, bit: AtomicU32::new(u32::MAX) }
    }

    /// Keeps `bit` (its texture's tracker's now, `u32::MAX` for none) if a
    /// look may pass the entry over while it is clean (`passable`), else
    /// forgets the one kept.
    fn keep(&self, passable: bool, bit: u32) {
        let bit = if passable { bit } else { u32::MAX };
        if self.bit.load(Ordering::Relaxed) != bit {
            self.bit.store(bit, Ordering::Relaxed);
        }
    }

    /// What the kept bit says, asked of `clean` (`crate::watch::clean_bit`):
    /// `Some(true)` to pass the entry over, `Some(false)` written since its
    /// pages were taken, `None` with no bit kept.
    fn kept_clean(&self, clean: impl Fn(u32) -> bool) -> Option<bool> {
        match self.bit.load(Ordering::Relaxed) {
            u32::MAX => None,
            bit => Some(clean(bit)),
        }
    }
}

/// Textures a heap views: brought up to date before the frame's first
/// submission ([`refresh_viewed`]).
static VIEWED: RwLock<Vec<ViewedEntry>> = RwLock::new(Vec::new());
/// mac (`VICTORY_METAL_VIEWED_FAST=1`): the frame of the last walk through
/// [`VIEWED`] that took entries out, and the frames from one to the next.
static VIEWED_SWEPT: AtomicU64 = AtomicU64::new(0);
const SWEEP_FRAMES: u64 = 8;
/// mac (`VICTORY_METAL_VIEWED_FAST=1`, from macbox-gdk 9344fd0, c6b97b8): the
/// frames a texture no slot views keeps its place in [`VIEWED`] and its
/// tracker after its last use (a texture that leaves the heaps and comes back
/// within them costs no tracker made again and no first take of all its
/// pages), and the trackers dropped in one frame at most
/// ([`PENDING_DETACH`]).
const DETACH_AGE: u64 = 30;
const DETACHES_A_FRAME: usize = 32;
/// mac (`VICTORY_METAL_VIEWED_FAST=1`, from macbox-gdk c6b97b8): the trackers
/// of textures taken out of [`VIEWED`], waiting to be dropped
/// ([`DETACHES_A_FRAME`] a frame: each drop holds the guard lock and gives
/// its pages write access back, which the title's write faults wait for).
static PENDING_DETACH: Mutex<VecDeque<crate::watch::Tracked>> = Mutex::new(VecDeque::new());

/// Puts the drop of the trackers of `gone` (textures taken out of
/// [`VIEWED`]) off, and drops the [`DETACHES_A_FRAME`] waiting longest: how
/// many were put off and how many dropped.
fn detach_paced(gone: Vec<Arc<MetalTexture>>) -> (usize, usize) {
    let taken: Vec<crate::watch::Tracked> = gone.iter().filter_map(|t| t.take_tracked()).collect();
    // The textures go now (their Metal objects are buried); only the trackers wait.
    drop(gone);
    let deferred = taken.len();
    let dropping: Vec<crate::watch::Tracked> = {
        let mut waiting = PENDING_DETACH.lock().unwrap_or_else(|e| e.into_inner());
        waiting.extend(taken);
        let n = waiting.len().min(DETACHES_A_FRAME);
        waiting.drain(..n).collect()
    };
    let dropped = dropping.len();
    // With the queue's lock let go: each drop takes the guard lock.
    drop(dropping);
    super::streaming::add(super::streaming::C::DetachDeferred, deferred as u64);
    super::streaming::add(super::streaming::C::DetachDropped, dropped as u64);
    (deferred, dropped)
}
/// Newly bound CPU-fed textures that have not been uploaded yet, so a mid-frame
/// `sync_heaps` uploads them before the submission that first references them.
static HAS_UNTRIED: AtomicBool = AtomicBool::new(false);
static UNTRIED: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());
/// mac (from macbox-gdk 960466e; `VICTORY_METAL_UPLOAD_QUEUE=1`, off by
/// default, `super::streaming`): textures a slot views for the first time,
/// to join [`VIEWED`] at the next look through it ([`list_new_viewed`]), so
/// that the threads syncing a heap do not take `VIEWED`'s lock for writing
/// (which a look holds while it goes through the list).
static HAS_NEW_VIEWED: AtomicBool = AtomicBool::new(false);
static NEW_VIEWED: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// Whether newly bound CPU-fed textures are waiting for their first upload.
pub(crate) fn has_untried() -> bool {
    HAS_UNTRIED.load(Ordering::Acquire)
}

/// Queues `t` for the upload before the next submission ([`refresh_untried`]).
/// With `VICTORY_METAL_UPLOAD_QUEUE=1` once, however many slots ask: a
/// texture the world streams in is named by several slots in one sync, and
/// each took the queue's lock and a place in it.
fn queue_untried(t: &Arc<MetalTexture>) {
    use super::streaming::{self, C, Switch};
    if streaming::on(Switch::UploadQueue) && t.queued_untried.swap(true, Ordering::AcqRel) {
        streaming::tick(C::QueuedAlready);
        return;
    }
    streaming::tick(C::Queued);
    UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
    HAS_UNTRIED.store(true, Ordering::Release);
}

/// The queue's textures are taken (or given up for a whole look): each may
/// be queued again from here on. One queued between the taking and this is
/// in `taken` too, and is looked at with it.
fn unqueued(taken: &[Arc<MetalTexture>]) {
    for t in taken {
        t.queued_untried.store(false, Ordering::Release);
    }
}

/// `VICTORY_METAL_UPLOAD_QUEUE=1`: the textures viewed for the first time
/// since the last look join `viewed` (the caller holds its lock).
fn list_new_viewed(viewed: &mut Vec<ViewedEntry>) {
    if HAS_NEW_VIEWED.swap(false, Ordering::AcqRel) {
        viewed.extend(NEW_VIEWED.lock().unwrap_or_else(|e| e.into_inner()).drain(..).map(ViewedEntry::new));
    }
}

/// Records that an SRV (or copy/default view, `level = 0`) views mip `level`
/// and coarser on `t`. If a previously uploaded texture gains a finer viewed
/// mip, queues it for immediate upload before the next submission.
pub(crate) fn note_viewed_mip(t: &Arc<MetalTexture>, level: u32) {
    if t.target || t.gpu_written.load(Ordering::Relaxed) {
        return;
    }
    let lvl = level.min(255) as u8;
    let prev = t.min_viewed_mip.fetch_min(lvl, Ordering::AcqRel);
    if prev != u8::MAX && lvl < prev && t.tried.load(Ordering::Acquire) {
        t.needs_mip_upload.store(true, Ordering::Release);
        t.checked.store(u64::MAX, Ordering::Relaxed);
        queue_untried(t);
    }
}

/// Records that a live descriptor-heap slot now views `t` (and lists `t` in
/// [`VIEWED`] once if it is CPU-fed).
pub(crate) fn add_slot(t: &Arc<MetalTexture>) {
    if !t.target {
        let f = crate::frame::current();
        if t.last_used.load(Ordering::Relaxed) != f {
            t.last_used.store(f, Ordering::Relaxed);
        }
        t.live_slots.fetch_add(1, Ordering::Relaxed);
        // mac (`VICTORY_METAL_UPLOAD_QUEUE=1`): a listed texture's flag is only
        // read, and one newly viewed waits for the next look in `NEW_VIEWED`.
        let later = super::streaming::on(super::streaming::Switch::UploadQueue);
        if !(later && t.listed.load(Ordering::Relaxed)) && !t.listed.swap(true, Ordering::Relaxed) {
            // mac: how long after its view was made (`super::upload_stats`, log only).
            if !t.tried.load(Ordering::Relaxed) && !t.gpu_written.load(Ordering::Relaxed) {
                super::upload_stats::first_bound(t.memory);
            }
            if later {
                NEW_VIEWED.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
                HAS_NEW_VIEWED.store(true, Ordering::Release);
                super::streaming::add(super::streaming::C::ListedAtLook, 1);
            } else {
                VIEWED.write().unwrap_or_else(|e| e.into_inner()).push(ViewedEntry::new(t.clone()));
                super::streaming::add(super::streaming::C::ListedAtSlot, 1);
            }
        }
        if !t.tried.load(Ordering::Relaxed) && !t.gpu_written.load(Ordering::Relaxed) {
            queue_untried(t);
        }
    }
}

/// Records that a live descriptor-heap slot stopped viewing `t`.
pub(crate) fn remove_slot(t: &MetalTexture) {
    if !t.target {
        let f = crate::frame::current();
        if t.last_used.load(Ordering::Relaxed) != f {
            t.last_used.store(f, Ordering::Relaxed);
        }
        t.live_slots.fetch_sub(1, Ordering::Relaxed);
    }
}

struct UploadCmd {
    buf: Handle,
    offset: u64,
    row: u64,
    image: u64,
    tex: Handle,
    mip: u32,
    slice: u32,
    origin: [u32; 3],
    size: [u32; 3],
}

/// Dirty pages/checksum taken for one texture in Phase 1 before parallel detiling.
struct DirtyWork {
    tex: Arc<MetalTexture>,
    tracked: bool,
    tried: bool,
    copy: Vec<(usize, usize)>,
    zero: Vec<(usize, usize)>,
    sum: u64,
}

/// Viewed textures of untracked memory whose checksum is taken in one
/// frame, in turn.
const CHECKS_PER_FRAME: usize = 64;
static NEXT_CHECK: AtomicU64 = AtomicU64::new(0);

/// What a look at a texture's memory begins with
/// ([`MetalTexture::look_begin`]): the memory, whether an upload was tried
/// before, and whether a finer mip waits for its upload.
#[derive(Clone, Copy)]
struct Look {
    memory: usize,
    len: usize,
    tried: bool,
    mip_needed: bool,
}

/// mac (from macbox-gdk 25076a8, 60c3ac4; `VICTORY_METAL_TAKE_DIRTY_BATCH=1`,
/// off by default, `super::streaming`): [`MetalTexture::take_dirty`] of the
/// textures `todo` in frame `frame`, the work in `todo`'s order, with the
/// dirty pages of the tracked ones taken together
/// (`crate::watch::Tracked::take_many`): one hold of the guard lock for up to
/// 1,024 pages, a page several textures hold guarded once, and pages next to
/// each other in one protection call, where each texture's take holds the
/// lock and protects its pages on its own (in the world 400-900 textures a
/// frame, 8-10 microseconds each).
///
/// Each texture goes through its own take's steps in their order: the look
/// begun, its tracker made, nothing for a tracker that is clean, its pages
/// taken, nothing if none changed, then `uploading` claimed, the pages put
/// back if another upload of it runs. Only the takes are made in one call.
///
/// Taken one by one all the same (counted, `streaming::C::TakeAlone`):
///
/// - every texture, where another switch decides something per take
///   (`crate::watch::take_many_allowed`: `VICTORY_HOT_OPEN`,
///   `VICTORY_NMT_PAGES`), or the look is of one texture;
/// - a texture of memory with no write watch (its checksum is taken);
/// - a texture whose tracker another thread holds now (a copy's source
///   refreshed while a list records, [`MetalTexture::refresh_now`]): this
///   thread holds the trackers of the batch until its takes are made, and
///   never waits for one more with them held, so that two looks cannot wait
///   for each other. It is taken after the batch.
fn take_dirty_batch(frame: u64, todo: &[&Arc<MetalTexture>]) -> Vec<DirtyWork> {
    use super::streaming::{self, C};
    let alone = |reason: C| -> Vec<DirtyWork> {
        streaming::add(C::TakeAlone, todo.len() as u64);
        streaming::add(reason, todo.len() as u64);
        todo.iter().filter_map(|t| t.take_dirty(frame)).collect()
    };
    if !crate::watch::take_many_allowed() {
        return alone(C::TakeAloneSwitch);
    }
    if todo.len() < 2 {
        return alone(C::TakeAloneOne);
    }
    // Each look begun and its tracker made with no texture's lock held.
    let looks: Vec<Option<(Look, bool)>> = todo
        .iter()
        .map(|t| {
            let look = t.look_begin(frame, false)?;
            Some((look, t.ensure_tracked()))
        })
        .collect();
    let mut work: Vec<Option<DirtyWork>> = todo.iter().map(|_| None).collect();
    let mut later: Vec<(usize, C)> = Vec::new();
    {
        let mut asked: Vec<(usize, Look, std::sync::MutexGuard<'_, Option<crate::watch::Tracked>>)> = Vec::new();
        for (at, looked) in looks.iter().enumerate() {
            let Some((look, tracked)) = *looked else { continue };
            if !tracked {
                later.push((at, C::TakeAloneUntracked));
                continue;
            }
            let guard = match todo[at].tracked.try_lock() {
                Ok(guard) => guard,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    later.push((at, C::TakeAloneBusy));
                    continue;
                }
            };
            // As its own take: nothing with no tracker (detached since), or with a clean one.
            let Some(tracker) = guard.as_ref() else { continue };
            if look.tried && !look.mip_needed && tracker.clean() {
                continue;
            }
            asked.push((at, look, guard));
        }
        let mut reqs: Vec<(&crate::watch::Tracked, usize, usize)> = Vec::with_capacity(asked.len());
        let mut which: Vec<usize> = Vec::with_capacity(asked.len());
        for (k, (_, look, guard)) in asked.iter().enumerate() {
            // (There: seen above under this lock, held since.)
            if let Some(tracker) = guard.as_ref() {
                reqs.push((tracker, look.memory, look.memory + look.len));
                which.push(k);
            }
        }
        if !reqs.is_empty() {
            let taken = crate::watch::Tracked::take_many(&reqs);
            streaming::add(C::TakeBatches, 1);
            streaming::add(C::TakeBatched, reqs.len() as u64);
            for (k, (copy, zero)) in which.into_iter().zip(taken) {
                let (at, look, guard) = &asked[k];
                let t = todo[*at];
                if look.tried && !look.mip_needed && copy.is_empty() && zero.is_empty() {
                    continue;
                }
                if t.uploading.swap(true, Ordering::Acquire) {
                    if look.mip_needed {
                        t.needs_mip_upload.store(true, Ordering::Release);
                    }
                    if let Some(tracker) = guard.as_ref() {
                        tracker.retry(&copy);
                        tracker.retry(&zero);
                    }
                    continue;
                }
                work[*at] = Some(DirtyWork { tex: t.clone(), tracked: true, tried: look.tried, copy, zero, sum: 0 });
            }
        }
    }
    // The rest with no tracker held: a wait for one is a wait for its holder alone.
    for (at, reason) in later {
        streaming::add(C::TakeAlone, 1);
        streaming::add(reason, 1);
        let Some((look, _)) = &looks[at] else { continue };
        if let Some((tracked, tried, copy, zero, sum)) = todo[at].take_dirty_looked(look) {
            work[at] = Some(DirtyWork { tex: todo[at].clone(), tracked, tried, copy, zero, sum });
        }
    }
    work.into_iter().flatten().collect()
}

/// Records into `stream` the uploads viewed textures need in frame `frame`:
/// every currently-bound texture never tried, every one the write watch saw
/// written, and of the rest (untracked memory) the next [`CHECKS_PER_FRAME`]
/// in turn whose checksum changed; the staging memory to keep until the GPU
/// has run it.
/// Uploads any newly bound CPU-fed textures queued by mid-frame `sync_heaps`
/// that have not been tried yet in `frame`.
pub(crate) fn refresh_untried(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    if !HAS_UNTRIED.swap(false, Ordering::AcqRel) {
        return Vec::new();
    }
    // mac: its time and textures, for the upload split's line (`super::upload_stats`).
    let started = std::time::Instant::now();
    let stagings = refresh_untried_taken(frame, stream);
    super::upload_stats::since(Stat::UntriedNs, started);
    stagings
}

fn refresh_untried_taken(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    let todo: Vec<Arc<MetalTexture>> = {
        let mut q = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *q)
    };
    if super::streaming::on(super::streaming::Switch::UploadQueue) {
        unqueued(&todo);
    }
    let mut work: Vec<DirtyWork> = Vec::new();
    if super::streaming::on(super::streaming::Switch::TakeDirtyBatch) {
        // mac (`VICTORY_METAL_TAKE_DIRTY_BATCH=1`): the same textures, their dirty pages taken together.
        let picked: Vec<&Arc<MetalTexture>> = todo
            .iter()
            .filter(|t| {
                (!t.tried.load(Ordering::Relaxed) || t.needs_mip_upload.load(Ordering::Acquire))
                    && !t.gpu_written.load(Ordering::Relaxed)
            })
            .collect();
        work = take_dirty_batch(frame, &picked);
    } else {
        for t in todo {
            if (!t.tried.load(Ordering::Relaxed) || t.needs_mip_upload.load(Ordering::Acquire)) && !t.gpu_written.load(Ordering::Relaxed) {
                if let Some(dw) = t.take_dirty(frame) {
                    work.push(dw);
                }
            }
        }
    }
    if work.is_empty() {
        return Vec::new();
    }
    super::upload_stats::add(Stat::UntriedTextures, work.len() as u64);
    if work.len() >= 2 {
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 8));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        for (i, dw) in work.iter().enumerate() {
            buckets[i % workers].push(dw);
        }
        let results: Vec<(Vec<UploadCmd>, Option<Staging>)> = buckets
            .into_par_iter()
            .map(|slice| {
                let mut cmds = Vec::new();
                let mut batch = StagingBatch::default();
                detile_bucket(&slice, &mut cmds, &mut batch);
                (cmds, batch.finish())
            })
            .collect();
        let mut stagings = Vec::new();
        for (cmds, staging) in results {
            super::upload_stats::add(Stat::Commands, cmds.len() as u64);
            for c in cmds {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
            }
            if let Some(s) = staging {
                stagings.push(s);
            }
        }
        stagings
    } else {
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        detile_bucket(&work.iter().collect::<Vec<_>>(), &mut cmds, &mut batch);
        super::upload_stats::add(Stat::Commands, cmds.len() as u64);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish().into_iter().collect()
    }
}

/// The second phase for the textures one of its threads goes through
/// (`works`): each detiled into `batch`, its uploads added to `cmds`.
///
/// mac (`VICTORY_METAL_DIRECT_READ=1`, from macbox-gdk 9344fd0, 960466e,
/// `detile_dirty_with_map` and `wrapped_spans_batch`): inside one
/// `crate::watch::with_metal_physical_read` for all of them, the
/// reservations looked up once and the wraps over the textures that lie in
/// one taken under one hold of the wraps' lock; each texture then reads
/// itself what a wrap holds ([`copy_title_bytes`]). A texture outside every
/// reservation gets no wraps: all of it is read through the kernel.
fn detile_bucket(works: &[&DirtyWork], cmds: &mut Vec<UploadCmd>, batch: &mut StagingBatch) {
    if !super::streaming::on(super::streaming::Switch::DirectRead) {
        for dw in works {
            dw.tex.detile_dirty(dw, cmds, batch);
        }
        return;
    }
    crate::watch::with_metal_physical_read(|reserved| {
        let ranges: Vec<(usize, usize)> = works
            .iter()
            .map(|dw| {
                let len = dw.tex.layout.as_ref().map_or(0, |l| l.size as usize);
                if reserved.holds(dw.tex.memory, len) { (dw.tex.memory, dw.tex.memory + len) } else { (0, 0) }
            })
            .collect();
        let wraps = super::memory::wrapped_spans_batch(&ranges);
        for (dw, wraps) in works.iter().zip(&wraps) {
            dw.tex.detile_dirty_inner(dw.tracked, dw.tried, &dw.copy, &dw.zero, dw.sum, cmds, batch, Some(wraps));
        }
    });
}

/// `VICTORY_METAL_UPLOAD_BUDGET_MB` in bytes; 0 when unset.
fn upload_budget() -> u64 {
    static B: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        let mb = std::env::var("VICTORY_METAL_UPLOAD_BUDGET_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        if mb > 0 {
            tracing::info!(mb, "metal: texture uploads looked at a frame capped (VICTORY_METAL_UPLOAD_BUDGET_MB)");
        }
        mb << 20
    })
}

/// The walk through the viewed textures (`viewed`, its lock held for
/// writing) in frame `frame` that takes out the entries no slot views and
/// those the GPU writes (`detach`: the ones with a tracker to drop), and
/// adds to `out` the textures to look at: never tried, written as the write
/// watch says, and of those with no write watch the next
/// [`CHECKS_PER_FRAME`] in turn.
///
/// mac (`fast`: `VICTORY_METAL_VIEWED_FAST=1`): a texture no slot views
/// keeps its place for [`DETACH_AGE`] frames after its last use (not looked
/// at meanwhile; its tracker goes on marking what the title writes), unless
/// only this list still holds it; and each entry's bit is kept or forgotten
/// as the texture is found ([`ViewedEntry::keep`]).
fn scan_all(viewed: &mut Vec<ViewedEntry>, frame: u64, fast: bool, out: &mut Vec<Arc<MetalTexture>>, detach: &mut Vec<Arc<MetalTexture>>) {
    let mut untracked_indices = Vec::new();
    let mut i = 0usize;
    while i < viewed.len() {
        let t = &viewed[i].tex;
        let unviewed = t.live_slots.load(Ordering::Relaxed) == 0;
        let gpu_written = t.gpu_written.load(Ordering::Relaxed);
        if fast
            && unviewed
            && !gpu_written
            && frame.saturating_sub(t.last_used.load(Ordering::Relaxed)) < DETACH_AGE
            && Arc::strong_count(t) > 1
        {
            i += 1;
            continue;
        }
        if unviewed || gpu_written {
            let t = viewed.swap_remove(i).tex;
            t.listed.store(false, Ordering::Release);
            // Re-check in case `add_slot` raced before `listed` cleared.
            if t.live_slots.load(Ordering::Acquire) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                if !t.listed.swap(true, Ordering::AcqRel) {
                    viewed.push(ViewedEntry::new(t));
                }
            } else if t.tracked_state.load(Ordering::Relaxed) == 1 {
                detach.push(t);
            }
            continue;
        }
        let e = &viewed[i];
        let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
        match t.tracked_state.load(Ordering::Relaxed) {
            0 => {
                e.keep(false, u32::MAX);
                out.push(t.clone());
            }
            1 => {
                let bit = t.tracked_bit.load(Ordering::Relaxed);
                let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                e.keep(fast && tried, bit);
                if !tried || !clean {
                    out.push(t.clone());
                }
            }
            _ => {
                e.keep(false, u32::MAX);
                if !tried {
                    out.push(t.clone());
                } else {
                    untracked_indices.push(i);
                }
            }
        }
        i += 1;
    }
    check_untracked(viewed, &untracked_indices, out);
}

/// mac (`VICTORY_METAL_VIEWED_FAST=1`, from macbox-gdk 9344fd0): the walk
/// through the viewed textures (`viewed`, its lock held for reading) between
/// two of [`scan_all`]: an entry whose kept bit is clean is passed over,
/// nothing of its texture read; the others are read as [`scan_all`] reads
/// them, but that none is taken out: a texture no slot views or the GPU
/// writes is left where it is, not looked at.
fn scan_kept(viewed: &[ViewedEntry], out: &mut Vec<Arc<MetalTexture>>) {
    let mut untracked_indices = Vec::new();
    let mut passed = 0u64;
    for (i, e) in viewed.iter().enumerate() {
        if e.kept_clean(|bit| crate::watch::clean_bit(Some(bit))) == Some(true) {
            passed += 1;
            continue;
        }
        let t = &e.tex;
        if t.live_slots.load(Ordering::Relaxed) == 0 || t.gpu_written.load(Ordering::Relaxed) {
            continue;
        }
        let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
        match t.tracked_state.load(Ordering::Relaxed) {
            0 => {
                e.keep(false, u32::MAX);
                out.push(t.clone());
            }
            1 => {
                let bit = t.tracked_bit.load(Ordering::Relaxed);
                let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                e.keep(tried, bit);
                if !tried || !clean {
                    out.push(t.clone());
                }
            }
            _ => {
                e.keep(false, u32::MAX);
                if !tried {
                    out.push(t.clone());
                } else {
                    untracked_indices.push(i);
                }
            }
        }
    }
    super::streaming::add(super::streaming::C::ViewedPassed, passed);
    check_untracked(viewed, &untracked_indices, out);
}

/// Of the viewed textures with no write watch (`untracked`, their places in
/// `viewed`), the next [`CHECKS_PER_FRAME`] in turn join `out`: their
/// checksum is taken this frame.
fn check_untracked(viewed: &[ViewedEntry], untracked: &[usize], out: &mut Vec<Arc<MetalTexture>>) {
    if untracked.is_empty() {
        return;
    }
    let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
    for k in 0..CHECKS_PER_FRAME.min(untracked.len()) {
        out.push(viewed[untracked[(start + k) % untracked.len()]].tex.clone());
    }
}

pub(crate) fn refresh_viewed(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    refresh_viewed_as(frame, stream, false)
}

/// [`refresh_viewed`]; `background` for the look begun at a present
/// (`VICTORY_METAL_BG_REFRESH=1`, [`background`]): the textures bound since
/// stay listed for the next submission's own look ([`refresh_untried`]), which
/// a thread syncing the heaps meanwhile adds to.
fn refresh_viewed_as(frame: u64, stream: &mut Stream, background: bool) -> Vec<Staging> {
    let queue_once = super::streaming::on(super::streaming::Switch::UploadQueue);
    // mac (`VICTORY_METAL_VIEWED_FAST=1`, `super::streaming`).
    let fast = super::streaming::on(super::streaming::Switch::ViewedFast);
    // mac (`VICTORY_METAL_VIEWED_FAST=1`): the textures of the queue given up
    // below that a walk by the kept bits may pass over.
    let mut waiting: Vec<Arc<MetalTexture>> = Vec::new();
    if !background && HAS_UNTRIED.swap(false, Ordering::AcqRel) {
        if queue_once || fast {
            // Before the newly viewed are listed below: a texture queued before
            // this was listed (or set to be) before it was queued (`add_slot`),
            // so the look finds it in `VIEWED`.
            let given_up = std::mem::take(&mut *UNTRIED.lock().unwrap_or_else(|e| e.into_inner()));
            if queue_once {
                unqueued(&given_up);
            }
            if fast {
                // But a texture uploaded before that waits for a finer mip
                // (`note_viewed_mip`): its entry may keep a clean bit, and the
                // walk reads nothing more of it. It is looked at from here. (One
                // never uploaded has no bit kept: the walk reads it.)
                waiting = given_up
                    .into_iter()
                    .filter(|t| {
                        t.tried.load(Ordering::Relaxed)
                            && t.needs_mip_upload.load(Ordering::Acquire)
                            && !t.gpu_written.load(Ordering::Relaxed)
                    })
                    .collect();
            }
        } else {
            UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
    // mac: its parts' times and counts, for the upload split's line (`super::upload_stats`).
    let scanned = std::time::Instant::now();
    // mac (`VICTORY_METAL_VIEWED_FAST=1`): every `SWEEP_FRAMES` frames the walk
    // that takes entries out, under the list's lock for writing as without the
    // switch; in the frames between, the walk by the kept bits under the lock
    // for reading, which the threads syncing a heap do not wait for.
    let sweep = !fast || {
        let last = VIEWED_SWEPT.load(Ordering::Relaxed);
        let due = frame < last || frame - last >= SWEEP_FRAMES;
        if due {
            VIEWED_SWEPT.store(frame, Ordering::Relaxed);
        }
        due
    };
    let (todo, to_detach): (Vec<Arc<MetalTexture>>, Vec<Arc<MetalTexture>>) = if sweep {
        let mut viewed = VIEWED.write().unwrap_or_else(|e| e.into_inner());
        if queue_once {
            list_new_viewed(&mut viewed);
        }
        // (With the switch the look goes on: trackers may wait to be dropped.)
        if viewed.is_empty() && !fast {
            return Vec::new();
        }
        let mut out = waiting;
        let mut detach = Vec::new();
        scan_all(&mut viewed, frame, fast, &mut out, &mut detach);
        (out, detach)
    } else {
        if queue_once && HAS_NEW_VIEWED.load(Ordering::Acquire) {
            list_new_viewed(&mut VIEWED.write().unwrap_or_else(|e| e.into_inner()));
        }
        let viewed = VIEWED.read().unwrap_or_else(|e| e.into_inner());
        let mut out = waiting;
        scan_kept(&viewed, &mut out);
        (out, Vec::new())
    };
    if fast {
        // mac (`VICTORY_METAL_VIEWED_FAST=1`): their trackers wait their turn,
        // and those waiting longest are dropped (every frame, not only the
        // ones that took entries out).
        detach_paced(to_detach);
    } else {
        // Drop write-watch trackers for textures no longer viewed or now GPU-written
        // outside all descriptor/VIEWED locks so dead textures leave `GUARDS`.
        for t in to_detach {
            t.detach_tracked();
        }
    }
    super::upload_stats::since(Stat::ScanNs, scanned);
    super::upload_stats::add(Stat::Looked, todo.len() as u64);
    let taking = std::time::Instant::now();
    // Phase 1 (single-threaded): attach trackers and take dirty pages without
    // spawning a multi-thread convoy on `watch::PROTECT_SYSCALL`.
    let mut work: Vec<DirtyWork> = Vec::with_capacity(todo.len());
    // mac: `VICTORY_METAL_UPLOAD_BUDGET_MB=<n>`: at most about n MB of texture memory is looked at a frame (whole
    // textures counted, at least one); the rest stay dirty for the next frames, taken from a rotating start so none
    // waits for ever. Spreads streaming bursts that made single frames last 300 ms or more. Off when unset.
    let budget = upload_budget();
    let start = if budget > 0 && !todo.is_empty() { (frame as usize).wrapping_mul(7) % todo.len() } else { 0 };
    let mut spent = 0u64;
    // mac (`VICTORY_METAL_TAKE_DIRTY_BATCH=1`): the same textures in the same turn, their dirty pages taken together
    // once all are picked ([`take_dirty_batch`]).
    let together = super::streaming::on(super::streaming::Switch::TakeDirtyBatch);
    let mut picked: Vec<&Arc<MetalTexture>> = Vec::new();
    for k in 0..todo.len() {
        let t = &todo[(start + k) % todo.len()];
        if budget > 0 {
            let bytes = t.layout.as_ref().map_or(0, |l| l.size as u64);
            if spent > 0 && spent + bytes > budget {
                continue;
            }
            spent += bytes;
        }
        if together {
            picked.push(t);
        } else if let Some(dw) = t.take_dirty(frame) {
            work.push(dw);
        }
    }
    if together {
        work = take_dirty_batch(frame, &picked);
    }
    super::upload_stats::since(Stat::Phase1Ns, taking);
    let first = work.iter().filter(|dw| !dw.tried).count() as u64;
    super::upload_stats::add(Stat::Work, work.len() as u64);
    super::upload_stats::add(Stat::First, first);
    super::upload_stats::add(Stat::Again, work.len() as u64 - first);
    let detiling = std::time::Instant::now();
    // Phase 2 (parallel): read memory, hash/detile dirty subresources/rows with
    // zero `watch` locks held.
    let stagings: Vec<Staging> = if work.is_empty() {
        Vec::new()
    } else if work.len() >= 2 {
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 8));
        // LPT greedy bin-packing by estimated pixel count so large streamed
        // textures balance across workers instead of stacking on one core.
        // mac (`VICTORY_METAL_DETILE_FAST=1`): by the bytes to read ([`detile_weight`]).
        let by_bytes = super::streaming::on(super::streaming::Switch::DetileFast);
        let mut order: Vec<(usize, u64)> = work.iter().enumerate().map(|(i, dw)| (i, detile_weight(dw, by_bytes))).collect();
        order.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        let mut loads = vec![0u64; workers];
        for (idx, weight) in order {
            let best = loads
                .iter()
                .enumerate()
                .min_by_key(|&(_, &l)| l)
                .map_or(0, |(b, _)| b);
            buckets[best].push(&work[idx]);
            loads[best] = loads[best].saturating_add(weight);
        }
        let results: Vec<(Vec<UploadCmd>, Option<Staging>)> = buckets
            .into_par_iter()
            .map(|slice| {
                let mut cmds = Vec::new();
                let mut batch = StagingBatch::default();
                detile_bucket(&slice, &mut cmds, &mut batch);
                (cmds, batch.finish())
            })
            .collect();
        let mut stagings = Vec::new();
        for (cmds, staging) in results {
            super::upload_stats::add(Stat::Commands, cmds.len() as u64);
            for c in cmds {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
            }
            if let Some(s) = staging {
                stagings.push(s);
            }
        }
        stagings
    } else {
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        detile_bucket(&work.iter().collect::<Vec<_>>(), &mut cmds, &mut batch);
        super::upload_stats::add(Stat::Commands, cmds.len() as u64);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish().into_iter().collect()
    };
    super::upload_stats::since(Stat::DetileNs, detiling);
    stagings
}

/// mac: `VICTORY_METAL_BG_REFRESH=1` (off by default): the frame's whole look
/// through the viewed textures ([`refresh_viewed`]) is begun at the present
/// before, on a thread of its own, and the next submission takes what it
/// recorded instead of looking itself.
///
/// Why: the look runs on the thread that calls `ExecuteCommandLists`, before
/// the frame's first submission, and costs 7.5-10 ms a frame with nothing
/// streaming (the city run of 2026-12-08, 1080p): time the GPU has nothing
/// new to run whenever the CPU side is the slower one. Between a present and
/// the next submission the title simulates and records; the look fits there.
///
/// What stays as it was: a submission still never goes before the uploads of
/// the textures it may read. Every submission first takes the background
/// look ([`background::take`], waiting for one still running) and queues its
/// uploads, then looks at the textures bound since on its own thread
/// ([`refresh_untried`]): a texture never uploaded is never left to a look
/// that has not finished. With no look to take (none asked, or one the
/// thread had not begun: it is called off), the frame's first submission
/// looks itself, as without the switch.
///
/// What changes: memory the title writes between the present and the next
/// submission is seen by the next frame's look, not this one's (a texture
/// the title fills with the CPU every frame shows a frame later). The
/// second phase runs on a pool of the look's own, so a heap sync on the
/// title's thread meanwhile keeps rayon's.
pub(crate) mod background {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Condvar, Mutex, OnceLock};

    use super::{Staging, Stat, Stream};

    /// Whether the switch is on (read once, said once).
    pub(crate) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = crate::switch::on("VICTORY_METAL_BG_REFRESH");
            if on {
                tracing::info!(
                    "VICTORY_METAL_BG_REFRESH=1: the viewed textures are looked at from each present on, on a thread of \
                     its own; the next submission takes the uploads (the frame line's \"metal upload split\")"
                );
            }
            on
        })
    }

    enum Look {
        /// None asked for, or the last one taken.
        Idle,
        /// Asked for frame `.0`; the thread has not begun it.
        Asked(u64),
        Running,
        Done(Stream, Vec<Staging>),
    }

    static LOOK: Mutex<Look> = Mutex::new(Look::Idle);
    static CHANGED: Condvar = Condvar::new();
    /// Whether [`LOOK`] is anything but idle: [`take`]'s check without the lock.
    static PENDING: AtomicBool = AtomicBool::new(false);

    fn look() -> std::sync::MutexGuard<'static, Look> {
        LOOK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The second phase's threads: not rayon's own, which the heap sync on
    /// the title's thread uses meanwhile.
    fn pool() -> Option<&'static rayon::ThreadPool> {
        static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
        POOL.get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .thread_name(|i| format!("victory metal refresh {i}"))
                .build()
                .ok()
        })
        .as_ref()
    }

    fn run() {
        loop {
            let frame = {
                let mut state = look();
                loop {
                    if let Look::Asked(frame) = *state {
                        *state = Look::Running;
                        break frame;
                    }
                    state = CHANGED.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            };
            let started = std::time::Instant::now();
            let mut stream = Stream::default();
            let stagings = match pool() {
                Some(pool) => pool.install(|| super::refresh_viewed_as(frame, &mut stream, true)),
                None => super::refresh_viewed_as(frame, &mut stream, true),
            };
            crate::metal::upload_stats::since(Stat::BgNs, started);
            crate::metal::upload_stats::add(Stat::BgLooks, 1);
            *look() = Look::Done(stream, stagings);
            CHANGED.notify_all();
        }
    }

    /// At a present: asks for the look of frame `frame` (the one to come),
    /// unless one is still asked for, running or not yet taken.
    pub(crate) fn start(frame: u64) {
        if !on() {
            return;
        }
        static THREAD: OnceLock<bool> = OnceLock::new();
        let spawned = *THREAD.get_or_init(|| {
            std::thread::Builder::new().name("victory metal refresh".into()).spawn(run).is_ok()
        });
        if !spawned {
            return;
        }
        let mut state = look();
        if matches!(*state, Look::Idle) {
            *state = Look::Asked(frame);
            PENDING.store(true, Ordering::Release);
            CHANGED.notify_all();
        }
    }

    /// Before a submission: the uploads a background look recorded, waiting
    /// for one that is running; `None` with no look (one only asked for is
    /// called off: the caller looks itself).
    pub(crate) fn take() -> Option<(Stream, Vec<Staging>)> {
        if !PENDING.load(Ordering::Acquire) {
            return None;
        }
        let waited = std::time::Instant::now();
        let mut state = look();
        loop {
            match std::mem::replace(&mut *state, Look::Idle) {
                Look::Idle | Look::Asked(_) => {
                    PENDING.store(false, Ordering::Release);
                    return None;
                }
                Look::Running => {
                    *state = Look::Running;
                    state = CHANGED.wait(state).unwrap_or_else(|e| e.into_inner());
                }
                Look::Done(stream, stagings) => {
                    PENDING.store(false, Ordering::Release);
                    drop(state);
                    crate::metal::upload_stats::since(Stat::BgWaitNs, waited);
                    return Some((stream, stagings));
                }
            }
        }
    }
}

#[cfg(test)]
static TEST_UPLOADS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static TEST_DETILE_FAILS: AtomicU64 = AtomicU64::new(0);

/// The Metal pixel format a texture of `desc` is made in: its host format's,
/// with a depth target's typeless family as Metal's depth format.
fn pixel(desc: &ResourceDesc) -> u64 {
    let host = crate::resource::pc_format(desc.format);
    if desc.flags & DEPTH_FLAG != 0 {
        return match host {
            39 | 40 | 41 => mtl::DEPTH32_FLOAT,
            53 | 55 | 56 => mtl::DEPTH16_UNORM,
            19..=22 | 44..=47 => mtl::DEPTH32_FLOAT_STENCIL8,
            f => format::pixel(f),
        };
    }
    format::pixel(host)
}

/// The Metal texture for title texture `resource`, made on first use.
pub(crate) fn texture(resource: This) -> Option<Arc<MetalTexture>> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    texture_of(memory as usize, &desc)
}

/// The Metal texture of title texture `resource` read in DXGI format
/// `dxgi`: its own where Metal views it so, else one of its memory in that
/// format (block formats of another class), made on first use.
pub(crate) fn texture_as(resource: This, dxgi: u32) -> Option<Arc<MetalTexture>> {
    let (memory, mut desc) = crate::resource::texture_memory(resource)?;
    let own = texture_of(memory as usize, &desc)?;
    let wanted = format::pixel(crate::resource::pc_format(dxgi));
    if dxgi == 0 || wanted == mtl::INVALID || format::view_compatible(own.format, wanted) {
        return Some(own);
    }
    desc.format = dxgi;
    texture_of(memory as usize, &desc)
}

fn texture_of(memory: usize, desc: &ResourceDesc) -> Option<Arc<MetalTexture>> {
    let class = match pixel(desc) {
        f if format::compressed(f) => format::view_class(f),
        _ => 0,
    };
    let key = (crate::resource::memory_key(memory as u64, desc)?, class);
    let needed = usage_for(desc);
    // What `t` lacks of it: a lazily made texture gets pixel format views
    // only when a view needs them (`MetalTexture::view`).
    let missing = |t: &MetalTexture| needed & !t.usage & if t.lazy.is_some() { !0x10 } else { !0 };
    // The key's memory is `memory`: its map.
    let shard = texture_shard(memory);
    // Read-only fast path: parallel heap-sync threads avoid serializing on TEXTURES.
    {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = map.as_ref().and_then(|m| m.get(&key))
            && missing(t) == 0
        {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            if desc.flags & UNORDERED != 0 && super::rt_usage::on() {
                super::rt_usage::note_need(t.handle, &t.census, super::rt_usage::Need::AliasedUav);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
    }
    let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    let mut more = 0;
    // mac: a lazily made texture a resource needs more of is promoted, its
    // texels kept (it would have had that usage from the start).
    if let Some(t) = map.get(&key).filter(|t| t.lazy.is_some() && missing(t) != 0).cloned() {
        let need = if desc.flags & UNORDERED != 0 { super::rt_usage::Need::AliasedUav } else { super::rt_usage::Need::Remade };
        if super::rt_usage::on() {
            super::rt_usage::note_need(t.handle, &t.census, need);
        }
        promote_in(map, &t, need);
    }
    if let Some(t) = map.get(&key) {
        // Resources at the same memory share its texture, but Metal fixes
        // a texture's usage when it is made: a resource rendering into it
        // or writing it in shaders where an earlier one did not needs one
        // made with that usage too (rendering into one without faulted the
        // GPU). Its contents are the title's to set first, as for any
        // resource placed over others' memory.
        if missing(t) == 0 {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            if desc.flags & UNORDERED != 0 && super::rt_usage::on() {
                super::rt_usage::note_need(t.handle, &t.census, super::rt_usage::Need::AliasedUav);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
        more = t.usage;
        if super::rt_usage::on() {
            super::rt_usage::note_need(t.handle, &t.census, super::rt_usage::Need::Remade);
        }
    }
    let t = Arc::new(make(memory, desc, more, Some(key))?);
    let inserted_new = map.insert(key, t.clone());
    if let Some(old) = inserted_new {
        static LOG_REMAKE: AtomicU64 = AtomicU64::new(0);
        if LOG_REMAKE.fetch_add(1, Ordering::Relaxed) < 5 {
            tracing::warn!(
                memory = format_args!("{memory:#x}"),
                old_format = old.format,
                new_format = t.format,
                w = t.width,
                h = t.height,
                d = t.depth_or_layers,
                old_samples = old.samples,
                new_samples = t.samples,
                old_usage = old.usage,
                new_usage = t.usage,
                flags = desc.flags,
                "metal: texture remade"
            );
        }
        // Heap slots made from it may still name it: kept.
        REMADE.lock().unwrap_or_else(|e| e.into_inner()).push(old);
    } else if !t.target {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::new).entry(memory).or_default().push(key);
    }
    Some(t)
}

/// Textures replaced by one with more usage (heap slots may still name them).
static REMADE: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// `MTLTextureUsage` for a resource: shader read and pixel-format views,
/// render target for render targets and depth, shader write for unordered
/// access.
fn usage_for(desc: &ResourceDesc) -> u64 {
    let raw = pixel(desc);
    let writable = format::shader_writable(raw) || (raw == mtl::RGB9E5_FLOAT && desc.sample_count.max(1) == 1);
    1 | 0x10
        | if desc.flags & (RENDER_TARGET | DEPTH_FLAG) != 0 { 4 } else { 0 }
        | if desc.flags & UNORDERED != 0 && writable { 2 } else { 0 }
}

/// A texture for `desc` at `memory`, with `more` usage than it needs; made
/// without shader write and pixel format views where it is a candidate of
/// `super::rt_usage` and `VICTORY_METAL_RT_LAZY_USAGE` is on, when its place
/// in `TEXTURES` (`key`) is given.
fn make(memory: usize, desc: &ResourceDesc, more: u64, key: Option<(MemoryKey, u64)>) -> Option<MetalTexture> {
    let m = super::metal()?;
    let raw_format = pixel(desc);
    if raw_format == mtl::INVALID {
        return None;
    }
    let samples = desc.sample_count.max(1);
    // Apple GPUs do not allow `MTLTextureUsageShaderWrite` on RGB9E5Float,
    // so titles alias RGB9E5 textures as R32_UINT UAVs. Allocate single-sample
    // RGB9E5 textures as R32_UINT upfront so UAVs work without remaking the
    // backing texture; SRVs view them as RGB9E5Float.
    let format = if raw_format == mtl::RGB9E5_FLOAT && samples == 1 { mtl::R32_UINT } else { raw_format };
    let layers = if desc.dimension == TEXTURE_3D { 1 } else { u32::from(desc.depth_or_array_size).max(1) };
    // Apple's Metal Shader Converter lowers DXIL Texture1D / Texture1DArray to
    // texture2d / texture2d_array (matching D3DMetal), and Apple GPUs silently
    // return zeros when reading MTLTextureType1D / 1DArray through a 2D view.
    // Back 1D textures with 2D / 2DArray of height 1 (which also supports mips
    // > 1 and shader writes).
    let kind = match desc.dimension {
        TEXTURE_1D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_1D => kind::TWO,
        TEXTURE_2D if samples > 1 && layers > 1 => kind::TWO_MULTISAMPLE_ARRAY,
        TEXTURE_2D if samples > 1 => kind::TWO_MULTISAMPLE,
        TEXTURE_2D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_2D => kind::TWO,
        TEXTURE_3D => kind::THREE,
        _ => return None,
    };
    // Shader read, pixel-format views; render target; shader write.
    // Give single-sample render/UAV/RGB9E5 textures `MTLTextureUsageShaderWrite`
    // upfront so aliased UAVs never force a remake, while leaving depth/stencil
    // and read-only sampled textures without ShaderWrite so Apple Silicon keeps
    // lossless compression (and never requests invalid depth ShaderWrite).
    let target = desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 || more & 4 != 0;
    let upfront_write = if samples == 1
        && (target || raw_format == mtl::RGB9E5_FLOAT)
        && format::shader_writable(format)
    {
        2
    } else {
        0
    };
    let mut usage = usage_for(desc) | more | upfront_write;
    if !format::shader_writable(format) {
        usage &= !2;
    }
    let candidate = super::rt_usage::candidate(desc.flags, samples, raw_format, more);
    let lazy = key.filter(|_| candidate && lazy_on()).map(|key| Lazy { key, desc: *desc });
    if lazy.is_some() {
        usage &= !(2 | 0x10);
    }
    let layout = if target { None } else { crate::resource::texture_layout(desc).map(|t| t.planes[0].layout.clone()) };
    let mips = crate::resource::mip_count(desc);
    let depth = if desc.dimension == TEXTURE_3D { u32::from(desc.depth_or_array_size) } else { 1 };
    let slices = if desc.dimension == TEXTURE_3D { 1 } else { layers };
    let spans = layout.as_ref().map(|l| subresource_spans(l, slices, mips)).unwrap_or_default();
    let est_bytes = spans
        .iter()
        .map(|&(_, e)| e as u64)
        .max()
        .unwrap_or_else(|| {
            desc.width
                .saturating_mul(u64::from(desc.height.max(1)))
                .saturating_mul(u64::from(depth))
                .saturating_mul(u64::from(layers))
                .saturating_mul(u64::from(samples))
                .saturating_mul(4)
        })
        .max(4096);
    let drop = mip_drop(memory, desc, kind, samples, more, target, mips);
    let est_bytes = est_bytes >> (2 * drop);
    let watched = match layout.as_ref() {
        Some(l) if drop > 0 && super::streaming::on(super::streaming::Switch::DetileFast) => {
            watched_span(memory, l.size as usize, &spans, slices, mips.min(l.mips.len() as u32), drop)
        }
        Some(l) => (memory, l.size as usize),
        None => (memory, 0),
    };
    let made = m.texture(TextureArgs {
        kind,
        format,
        width: (desc.width >> drop).max(1),
        height: u64::from(desc.height.max(1) >> drop).max(1),
        depth: u64::from(depth),
        layers: u64::from(layers),
        levels: u64::from(mips - drop),
        samples: u64::from(samples),
        usage,
        // Private: the GPU's memory only; uploads come by blit.
        storage: 2,
        ..Default::default()
    })?;
    if lazy.is_some() {
        let width = (desc.width >> drop).max(1) as u32;
        super::rt_usage::note_lazy(super::rt_usage::bytes_of(width, desc.height.max(1), layers, format));
    }
    let census = if candidate && super::rt_usage::on() {
        let width = (desc.width >> drop).max(1) as u32;
        super::rt_usage::note_made(made.handle, width, desc.height.max(1), layers, format);
        super::rt_usage::CANDIDATE
    } else {
        0
    };
    Some(MetalTexture {
        handle: made.handle,
        resource_id: made.resource_id,
        format,
        console_format: desc.format,
        kind,
        width: desc.width as u32,
        height: desc.height.max(1),
        depth_or_layers: if desc.dimension == TEXTURE_3D { depth } else { layers },
        mips,
        samples,
        target,
        gpu_written: AtomicBool::new(target),
        usage,
        memory,
        layout,
        spans,
        watched,
        state: Mutex::new(RefreshState::default()),
        tracked: Mutex::new(None),
        tracked_state: AtomicU8::new(0),
        tracked_bit: AtomicU32::new(u32::MAX),
        tried: AtomicBool::new(false),
        min_viewed_mip: AtomicU8::new(u8::MAX),
        needs_mip_upload: AtomicBool::new(false),
        checked: AtomicU64::new(u64::MAX),
        sum: AtomicU64::new(0),
        uploading: AtomicBool::new(false),
        listed: AtomicBool::new(false),
        queued_untried: AtomicBool::new(false),
        live_slots: AtomicUsize::new(0),
        last_used: AtomicU64::new(crate::frame::current()),
        est_bytes,
        views: RwLock::new(HashMap::new()),
        drop,
        twin: OnceLock::new(),
        written: AtomicU64::new(u64::MAX),
        depth_use: AtomicU64::new(0),
        census: AtomicU8::new(census),
        lazy,
        successor: OnceLock::new(),
    })
}

/// How many of the finest mip levels a new texture leaves out: 0 unless
/// `VICTORY_METAL_TEX_MIP_DROP=<n>` is set and the texture is a plain sampled
/// 2D one of at least 1024 texels with at least 4 levels left after the drop.
/// Each level dropped takes 3/4 of its memory.
fn mip_drop(memory: usize, desc: &ResourceDesc, kind: u64, samples: u32, more: u64, target: bool, mips: u32) -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    let n = *N.get_or_init(|| std::env::var("VICTORY_METAL_TEX_MIP_DROP").ok().and_then(|v| v.parse().ok()).unwrap_or(0).min(3));
    #[cfg(test)]
    let n = n.max(TEST_DROP.with(|c| c.get()));
    if n == 0 || target || more != 0 || samples != 1 || !matches!(kind, kind::TWO | kind::TWO_ARRAY) {
        return 0;
    }
    if desc.width.max(u64::from(desc.height)) < 1024 {
        return 0;
    }
    if KEEP_MIPS.lock().unwrap_or_else(|e| e.into_inner()).contains(&memory) {
        return 0;
    }
    n.min(mips.saturating_sub(4))
}

/// Memory whose texture a GPU copy named a level of that `MIP_DROP` left out
/// (water and other textures the title copies between): made again with
/// every level.
static KEEP_MIPS: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

/// Called when a copy names a level `t` leaves out: `t`'s memory keeps all its
/// levels from now on, and `t` is dropped so the next use makes it whole.
pub(crate) fn keep_all_mips(t: &MetalTexture) {
    let fresh = KEEP_MIPS.lock().unwrap_or_else(|e| e.into_inner()).insert(t.memory);
    if fresh {
        tracing::info!(memory = format_args!("{:#x}", t.memory), width = t.width, height = t.height, drop = t.drop, "metal: texture made again with every mip level (a copy named a left-out level)");
        forget_at(t.memory as u64);
    }
}

/// `t` for a write of ours through shaders (a render target cleared in
/// rectangles, by compute): its promoted texture if it was made without
/// shader write (`VICTORY_METAL_RT_LAZY_USAGE`), else itself.
pub(crate) fn with_shader_write(t: Arc<MetalTexture>) -> Arc<MetalTexture> {
    if t.lazy.is_none() {
        return t;
    }
    if super::rt_usage::on() {
        super::rt_usage::note_need(t.handle, &t.census, super::rt_usage::Need::Uav);
    }
    promote(&t, super::rt_usage::Need::Uav).unwrap_or(t)
}

/// Marks `t` as GPU-written when an unordered-access view is created for
/// it (or it is cleared as one); promotes it if it was made without shader
/// write (its views and handles are the promoted texture's then).
pub(crate) fn note_unordered(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
    if super::rt_usage::on() {
        super::rt_usage::note_need(t.handle, &t.census, super::rt_usage::Need::Uav);
    }
    if t.lazy.is_some() {
        promote(t, super::rt_usage::Need::Uav);
    }
}

/// Marks `t` as GPU-written when a render pass targets it.
pub(crate) fn note_target(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
}

/// Standard pooled staging chunk size (8 MiB) and maximum chunks retained
/// in the free pool (256 MiB across parallel detile workers). Chunks are
/// suballocated from Metal's shared `buf_heaps` (`make_buffer`), avoiding
/// per-upload `VirtualAlloc` / `newBufferWithBytesNoCopy` / residency-set churn.
const CHUNK_BYTES: usize = 8 << 20;
const MAX_POOLED_CHUNKS: usize = 32;

struct RawChunk {
    at: *mut u8,
    len: usize,
    handle: Handle,
    /// True if `at` came from `VirtualAlloc` (must be freed on drop); false
    /// when backed by `m.make_buffer` (owned by the Metal buffer).
    virtual_alloc: bool,
}

// SAFETY: plain memory of ours and a retained Metal buffer.
unsafe impl Send for RawChunk {}
// SAFETY: as above.
unsafe impl Sync for RawChunk {}

static FREE_CHUNKS: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());

struct StagingChunk {
    raw: Option<RawChunk>,
}

impl StagingChunk {
    fn acquire(min_bytes: usize) -> Option<Self> {
        let size = if min_bytes <= CHUNK_BYTES {
            if let Some(raw) = FREE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner()).pop() {
                return Some(Self { raw: Some(raw) });
            }
            CHUNK_BYTES
        } else {
            min_bytes.next_multiple_of(1 << 16)
        };
        let m = super::metal()?;
        if let Some(b) = m.new_buffer(size) {
            return Some(Self {
                raw: Some(RawChunk { at: b.cpu as *mut u8, len: size, handle: b.handle, virtual_alloc: false }),
            });
        }
        // SAFETY: fallback allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        if at.is_null() {
            return None;
        }
        let Some(w) = m.wrap(at, size) else {
            // SAFETY: ours, unused.
            unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
            return None;
        };
        Some(Self { raw: Some(RawChunk { at, len: size, handle: w.handle, virtual_alloc: true }) })
    }

    fn raw(&self) -> &RawChunk {
        self.raw.as_ref().expect("live staging chunk")
    }
}

impl Drop for StagingChunk {
    fn drop(&mut self) {
        let Some(raw) = self.raw.take() else { return };
        if raw.len == CHUNK_BYTES {
            let mut pool = FREE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < MAX_POOLED_CHUNKS {
                pool.push(raw);
                return;
            }
        }
        if let Some(m) = super::metal() {
            m.release(raw.handle);
        }
        if raw.virtual_alloc {
            // SAFETY: ours, no longer read by the GPU.
            unsafe { VirtualFree(raw.at.cast(), 0, MEM_RELEASE) };
        }
    }
}

#[derive(Default)]
struct StagingBatch {
    done: Vec<StagingChunk>,
    current: Option<(StagingChunk, usize)>,
}

impl StagingBatch {
    fn alloc(&mut self, bytes: usize) -> Option<(Handle, u64, *mut u8, usize)> {
        let aligned = bytes.next_multiple_of(256).max(256);
        let need_new = match &self.current {
            Some((chunk, used)) => used.checked_add(aligned).is_none_or(|end| end > chunk.raw().len),
            None => true,
        };
        if need_new {
            if let Some((old, _)) = self.current.take() {
                self.done.push(old);
            }
            let chunk = StagingChunk::acquire(aligned)?;
            self.current = Some((chunk, 0));
        }
        let (chunk, used) = self.current.as_mut()?;
        let offset = *used;
        *used += aligned;
        let raw = chunk.raw();
        // SAFETY: `offset + bytes <= offset + aligned <= raw.len`.
        let ptr = unsafe { raw.at.add(offset) };
        Some((raw.handle, offset as u64, ptr, offset))
    }

    fn rewind(&mut self, prev_used: usize) {
        if let Some((_, used)) = self.current.as_mut() {
            *used = prev_used;
        }
    }

    fn finish(mut self) -> Option<Staging> {
        if let Some((chunk, used)) = self.current.take() {
            if used > 0 {
                self.done.push(chunk);
            }
        }
        (!self.done.is_empty()).then_some(Staging { _chunks: self.done })
    }
}

/// Staging memory of ours holding detiled texels, wrapped for the GPU;
/// returned to the pool (or freed) when dropped, which must come after the
/// GPU copied from it.
pub(crate) struct Staging {
    _chunks: Vec<StagingChunk>,
}

// SAFETY: plain memory of ours and retained Metal buffers.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

thread_local! {
    /// Reusable tiled-read scratch buffer to avoid allocating/zeroing per texture.
    static TILED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    /// mac (`VICTORY_METAL_DIRECT_READ=1`, from macbox-gdk 60c3ac4): one page,
    /// for a written page's copy through the kernel when it is hashed again,
    /// so that a look that finds nothing changed does not grow [`TILED`] to
    /// its texture's size.
    static PAGE_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// A look's reads of title memory, counted for the frame line's "metal
/// streaming split" when dropped: those made in place
/// (`VICTORY_METAL_DIRECT_READ=1`) and those through the kernel, with their
/// bytes.
#[derive(Default)]
struct Reads {
    direct: (u64, u64),
    kernel: (u64, u64),
}

impl Drop for Reads {
    fn drop(&mut self) {
        use super::streaming::{C, add};
        if self.direct.0 != 0 {
            add(C::DirectReads, self.direct.0);
            add(C::DirectBytes, self.direct.1);
        }
        if self.kernel.0 != 0 {
            add(C::KernelReads, self.kernel.0);
            add(C::KernelBytes, self.kernel.1);
        }
    }
}

/// Whether one of `wraps` (byte runs in order, apart: `crate::metal::memory::
/// wrapped_spans_batch`) holds all of `[lo, hi)`.
fn covered(wraps: &[(usize, usize)], lo: usize, hi: usize) -> bool {
    let k = wraps.partition_point(|&(start, _)| start <= lo);
    lo < hi && k > 0 && hi <= wraps[k - 1].1
}

/// Copies the `len` bytes of title memory at `src` to `dst`.
///
/// mac (`VICTORY_METAL_DIRECT_READ=1`, from macbox-gdk 60c3ac4): `direct`
/// are the wraps over the texture's memory, for a texture inside a
/// direct-mapped Metal physical reservation and a caller inside
/// `crate::watch::with_metal_physical_read`. Bytes one of them holds all of
/// are copied as our own. Everything else (no `direct`, memory outside every
/// wrap, a run that leaves its wrap) is read through the kernel as before
/// (`crate::host::copy_mapped`), which gives zeros for what is not mapped
/// where a read of our own would fault.
fn copy_title_bytes(dst: *mut u8, src: usize, len: usize, direct: Option<&[(usize, usize)]>, reads: &mut Reads) {
    if len == 0 {
        return;
    }
    if direct.is_some_and(|wraps| covered(wraps, src, src + len)) {
        reads.direct = (reads.direct.0 + 1, reads.direct.1 + len as u64);
        // SAFETY: inside a reservation that is committed and readable until it
        // is released, which waits for this read (`with_metal_physical_read`);
        // the caller vouches for `dst`. The title may write the bytes
        // meanwhile, as during a copy through the kernel: the page is then
        // marked written again, and the next look takes it.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst, len) };
    } else {
        reads.kernel = (reads.kernel.0 + 1, reads.kernel.1 + len as u64);
        crate::host::copy_mapped(dst, src as *const u8, len, false);
    }
}

/// [`page_hash_again`] of the `len` bytes of a page of title memory at `at`
/// (`len` a page at most), for a look with `VICTORY_METAL_DIRECT_READ=1`:
/// hashed where they are if one of `wraps` holds them all (as
/// [`copy_title_bytes`] copies them), else from a copy through the kernel
/// into this thread's page.
fn hash_title_page(at: usize, len: usize, wraps: &[(usize, usize)], previous: u64, fast: bool, hits: &mut u64, reads: &mut Reads) -> u64 {
    if covered(wraps, at, at + len) {
        reads.direct = (reads.direct.0 + 1, reads.direct.1 + len as u64);
        // SAFETY: as in `copy_title_bytes`: readable until the reservation is
        // released, which waits for this. If the title writes the page
        // meanwhile the hash is of bytes in between, and the page is marked
        // written again.
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
        return page_hash_again(bytes, previous, fast, hits);
    }
    reads.kernel = (reads.kernel.0 + 1, reads.kernel.1 + len as u64);
    PAGE_SCRATCH.with(|page| {
        let mut page = page.borrow_mut();
        if page.len() < len {
            page.resize(len, 0);
        }
        crate::host::copy_mapped(page.as_mut_ptr(), at as *const u8, len, false);
        page_hash_again(&page[..len], previous, fast, hits)
    })
}

/// Per subresource of `layout` (`mips` per array slice; 3D textures have 1
/// slice), the byte span `[from, to)` in tiled memory rounded out to tile
/// alignment.
fn subresource_spans(layout: &victory_formats::texture::Layout, slices: u32, mips: u32) -> Vec<(usize, usize)> {
    use victory_formats::texture::Dimension;
    let d = &layout.desc;
    let block = layout.alignment.max(256);
    let count = slices.saturating_mul(mips);
    (0..count)
        .map(|i| {
            let (slice, mip) = (i / mips, i % mips);
            let m = layout.mips.get(mip as usize)?;
            let (z0, z1) = if d.dimension == Dimension::Tex3d { (0, m.depth.max(1) - 1) } else { (slice, slice) };
            let first = layout.offset(mip, 0, 0, z0).ok()?;
            let last = layout.offset(mip, m.width.max(1) - 1, m.height.max(1) - 1, z1).ok()? + u64::from(d.element_bytes);
            let (from, to) = (first / block * block, last.div_ceil(block) * block);
            Some((from as usize, (to.min(layout.size)) as usize))
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

/// Fast content hash of a subresource's tiled bytes: `1` if every byte is 0,
/// else `(hash | 2)` (never 0 or 1).
fn hash_bytes(bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut h0 = 0xcbf2_9ce4_8422_2325u64;
    let mut h1 = 0xaf63_dc4c_8601_ec8cu64;
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
    let mut h3 = 0x517c_c1b7_2722_0a95u64;
    let mut nz = 0u64;
    let mut blocks = bytes.chunks_exact(32);
    for b in &mut blocks {
        let w0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(b[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(b[24..32].try_into().unwrap());
        nz |= w0 | w1 | w2 | w3;
        h0 = (h0 ^ w0).wrapping_mul(PRIME);
        h1 = (h1 ^ w1).wrapping_mul(PRIME);
        h2 = (h2 ^ w2).wrapping_mul(PRIME);
        h3 = (h3 ^ w3).wrapping_mul(PRIME);
    }
    let mut h = ((h0 ^ h1.rotate_left(17)).wrapping_mul(PRIME) ^ h2.rotate_left(31)).wrapping_mul(PRIME) ^ h3.rotate_left(47);
    let mut tail = blocks.remainder().chunks_exact(8);
    for c in &mut tail {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        nz |= w;
        h = (h ^ w).wrapping_mul(PRIME);
    }
    for &b in tail.remainder() {
        nz |= u64::from(b);
        h = (h ^ u64::from(b)).wrapping_mul(PRIME);
    }
    if nz == 0 { 1 } else { h | 4 }
}

/// [`hash_bytes`]' four lanes over whole 32-byte blocks.
#[derive(Clone, Copy)]
struct HashLanes {
    h: [u64; 4],
    nz: u64,
}

impl HashLanes {
    const PRIME: u64 = 0x0100_0000_01b3;
    const NEW: Self =
        Self { h: [0xcbf2_9ce4_8422_2325, 0xaf63_dc4c_8601_ec8c, 0x9e37_79b9_7f4a_7c15, 0x517c_c1b7_2722_0a95], nz: 0 };

    #[inline]
    fn block(&mut self, w: [u64; 4]) {
        self.nz |= w[0] | w[1] | w[2] | w[3];
        for (h, w) in self.h.iter_mut().zip(w) {
            *h = (*h ^ w).wrapping_mul(Self::PRIME);
        }
    }

    /// The lanes as one word, before any bytes past the last whole block.
    #[inline]
    fn folded(&self) -> u64 {
        let [h0, h1, h2, h3] = self.h;
        ((h0 ^ h1.rotate_left(17)).wrapping_mul(Self::PRIME) ^ h2.rotate_left(31)).wrapping_mul(Self::PRIME) ^ h3.rotate_left(47)
    }
}

#[inline]
fn hash_words(b: &[u8; 32]) -> [u64; 4] {
    std::array::from_fn(|i| u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap()))
}

/// mac (from macbox-gdk 960466e; `VICTORY_METAL_HASH_ONE_PASS=1`, off by
/// default, `super::streaming`): [`hash_bytes`] of a subresource's bytes
/// `sub`, and in the same pass over them [`hash_bytes`] of each of `pages`
/// (a page's index and its bytes' range in `sub`; ascending, apart, each
/// range a multiple of 32 bytes from `sub`'s start), added to `out` with the
/// index. The same values as a call per range gives, without reading the
/// subresource twice; ranges that do not fit the blocks are hashed apart.
fn hash_sub_and_pages(sub: &[u8], pages: &[(usize, usize, usize)], out: &mut Vec<(usize, u64)>) -> u64 {
    let fits = pages.iter().all(|&(_, lo, hi)| lo % 32 == 0 && hi % 32 == 0 && lo <= hi && hi <= sub.len())
        && pages.windows(2).all(|w| w[0].2 <= w[1].1);
    if !fits {
        let whole = hash_bytes(sub);
        out.extend(pages.iter().map(|&(index, lo, hi)| (index, if whole == 1 { 1 } else { hash_bytes(&sub[lo..hi]) })));
        return whole;
    }
    let mut whole = HashLanes::NEW;
    let mut at = 0;
    for &(index, lo, hi) in pages {
        for b in sub[at..lo].as_chunks::<32>().0 {
            whole.block(hash_words(b));
        }
        let mut page = HashLanes::NEW;
        for b in sub[lo..hi].as_chunks::<32>().0 {
            let w = hash_words(b);
            whole.block(w);
            page.block(w);
        }
        out.push((index, if page.nz == 0 { 1 } else { page.folded() | 4 }));
        at = hi;
    }
    let (blocks, rest) = sub[at..].as_chunks::<32>();
    for b in blocks {
        whole.block(hash_words(b));
    }
    let (mut h, mut nz) = (whole.folded(), whole.nz);
    let (words, bytes) = rest.as_chunks::<8>();
    for &c in words {
        let w = u64::from_le_bytes(c);
        nz |= w;
        h = (h ^ w).wrapping_mul(HashLanes::PRIME);
    }
    for &b in bytes {
        nz |= u64::from(b);
        h = (h ^ u64::from(b)).wrapping_mul(HashLanes::PRIME);
    }
    if nz == 0 { 1 } else { h | 4 }
}

/// [`hash_bytes`] of a page's bytes looked at again, `previous` its hash at
/// the look before. mac (`fast`: `VICTORY_METAL_DETILE_FAST=1`, from
/// macbox-gdk 5fc4f60): a page that was all zeros is compared with zeros
/// first, and one that still is is not hashed (counted in `hits`). The
/// value is [`hash_bytes`]' either way.
#[inline]
fn page_hash_again(bytes: &[u8], previous: u64, fast: bool, hits: &mut u64) -> u64 {
    static ZERO: [u8; crate::watch::PAGE] = [0; crate::watch::PAGE];
    if fast && previous == 1 && ZERO.get(..bytes.len()) == Some(bytes) {
        *hits += 1;
        return 1;
    }
    hash_bytes(bytes)
}

/// The memory a look asks the write watch about, start and length, for a
/// texture at `memory` of `full_len` bytes that leaves out its `drop` finest
/// levels (`VICTORY_METAL_TEX_MIP_DROP`), with `VICTORY_METAL_DETILE_FAST=1`
/// (from macbox-gdk f69e6ff, `tracked_span`): from the first byte to the last
/// of the levels it has (`drop..mips`, in every slice; `spans` by
/// `slice * mips + mip`). Nothing is uploaded from the levels left out, so
/// their pages are not guarded and the title's writes to them cost no fault
/// and no look. All of the memory with nothing left out, or where the spans
/// do not say.
fn watched_span(memory: usize, full_len: usize, spans: &[(usize, usize)], slices: u32, mips: u32, drop: u32) -> (usize, usize) {
    if full_len == 0 || mips == 0 || slices == 0 {
        return (memory, 0);
    }
    if drop == 0 || spans.is_empty() {
        return (memory, full_len);
    }
    let (mut lo, mut hi) = (usize::MAX, 0usize);
    for sub in 0..slices.saturating_mul(mips) as usize {
        if sub as u32 % mips >= drop
            && let Some(&(a, b)) = spans.get(sub)
            && a < b
        {
            lo = lo.min(a);
            hi = hi.max(b);
        }
    }
    if lo < hi && hi <= full_len { (memory + lo, hi - lo) } else { (memory, full_len) }
}

/// What a texture's second phase weighs when a look's work is shared out
/// among its threads (largest first, each to the thread with the least so
/// far): its texels, or with `by_bytes` (`VICTORY_METAL_DETILE_FAST=1`, from
/// macbox-gdk 68188b2) the bytes it has to read: the pages the title wrote
/// for a texture uploaded before, all of it for a first upload or memory
/// with no write watch. A large texture with one page written weighed as
/// much as one streamed in whole, and the others piled up beside it.
fn detile_weight(dw: &DirtyWork, by_bytes: bool) -> u64 {
    if !by_bytes {
        return u64::from(dw.tex.width.max(1)) * u64::from(dw.tex.height.max(1)) * u64::from(dw.tex.depth_or_layers.max(1));
    }
    if dw.tried && dw.tracked {
        dw.copy.iter().map(|&(a, b)| b.saturating_sub(a) as u64).sum::<u64>().max(4096)
    } else {
        dw.tex.est_bytes.max(4096)
    }
}

fn all_pages_unmapped(unmapped: &BTreeSet<usize>, a0: usize, b0: usize) -> bool {
    if a0 >= b0 {
        return true;
    }
    if unmapped.is_empty() {
        return false;
    }
    let page = crate::watch::PAGE;
    (a0 / page..b0.div_ceil(page)).all(|p| unmapped.contains(&p))
}

fn read_span(dst: &mut [u8], start: usize, a: usize, b: usize, unmapped: &BTreeSet<usize>, direct: Option<&[(usize, usize)]>, reads: &mut Reads) {
    if a >= b {
        return;
    }
    let page = crate::watch::PAGE;
    let (a0, b0) = (start + a, start + b);
    if unmapped.is_empty() || unmapped.range(a0 / page..b0.div_ceil(page)).next().is_none() {
        copy_title_bytes(dst[a..b].as_mut_ptr(), a0, b - a, direct, reads);
        return;
    }
    let mut cursor = a0;
    while cursor < b0 {
        if unmapped.contains(&(cursor / page)) {
            let end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            dst[cursor - start..end - start].fill(0);
            cursor = end;
        } else {
            let mut end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            while end < b0 && !unmapped.contains(&(end / page)) {
                end = ((end / page) + 1).saturating_mul(page).min(b0);
            }
            copy_title_bytes(dst[cursor - start..end - start].as_mut_ptr(), cursor, end - cursor, direct, reads);
            cursor = end;
        }
    }
}

/// A checksum of `len` bytes at `at`: a word every 256 bytes of a kernel
/// copy of them (the title may unmap the memory meanwhile; the copy fails
/// instead of faulting; reading word by word through the kernel cost tens
/// of ms per texture); 1 for memory not all there. Only for memory the
/// write watch does not track.
fn sampled_sum(at: usize, len: usize) -> u64 {
    TILED.with(|buf| {
        let mut bytes = buf.borrow_mut();
        if bytes.len() < len {
            bytes.resize(len, 0);
        }
        let slice = &mut bytes[..len];
        if !crate::host::read_into(at as *const u8, slice) {
            return 1;
        }
        let mut sum = 0x9e37_79b9_7f4a_7c15u64;
        for offset in (0..len.saturating_sub(8)).step_by(256) {
            let word = u64::from_le_bytes(slice[offset..offset + 8].try_into().unwrap());
            sum = (sum ^ word).wrapping_mul(0x100_0000_01b3).rotate_left(5);
        }
        sum | 1
    })
}

/// The arguments of `texture`'s view at `key` (levels and slices as ours).
fn view_args(texture: Handle, key: ViewKey) -> ViewArgs {
    let (format, kind, level, levels, slice, slices, swizzle) = key;
    ViewArgs {
        texture,
        format,
        kind,
        level: u64::from(level),
        levels: u64::from(levels),
        slice: u64::from(slice),
        slices: u64::from(slices),
        swizzle,
        ..Default::default()
    }
}

/// mac (`VICTORY_METAL_RT_LAZY_USAGE`): held for writing while a texture
/// is promoted, for reading by every submission (`super::Metal::submit`),
/// so that a submission either comes before a promotion, or after it with
/// its slots rewritten ([`repoint_promoted`]).
pub(crate) static PROMOTING: RwLock<()> = RwLock::new(());

/// Promotions whose slots are still to be rewritten: the serial of each
/// one's copy and its texture ids, old and new (its own and its views').
static REPOINTS: Mutex<Vec<(u64, Vec<[u64; 2]>)>> = Mutex::new(Vec::new());
static REPOINTS_WAITING: AtomicUsize = AtomicUsize::new(0);

/// Whether promotions wait for their slots to be rewritten.
pub(crate) fn repoints_waiting() -> bool {
    REPOINTS_WAITING.load(Ordering::Acquire) != 0
}

/// Promotes lazily made texture `t` for `need` ([`promote_in`]): its
/// successor, the texture already made for it, or `None` if it cannot be.
fn promote(t: &MetalTexture, need: super::rt_usage::Need) -> Option<Arc<MetalTexture>> {
    if let Some(n) = t.successor.get() {
        return Some(n.clone());
    }
    let lazy = t.lazy.as_ref()?;
    // Its key was made for its memory (`texture_of`): that memory's map.
    let mut guard = texture_shard(t.memory).write().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    match map.get(&lazy.key).filter(|c| std::ptr::eq(Arc::as_ptr(c), t)).cloned() {
        Some(own) => promote_in(map, &own, need),
        None => t.successor.get().cloned(),
    }
}

/// Promotes lazily made texture `old`, its memory's map of `TEXTURES` (`map`) locked: a
/// texture of its shape with shader write and pixel format views takes its
/// place there, with a view for each of its views; the bridge copies its
/// texels into that one after everything submitted so far and has every
/// stream submitted after it name that one where it names `old` or one of
/// its views (`Metal::promote`). From then on `old`'s views are the new
/// one's, and the next submission first rewrites the heap slots that name
/// `old`'s texture ids ([`repoint_promoted`]). The new texture is made
/// with more usage than it needs, so it is no candidate and is never
/// promoted again. `None` if a texture or view cannot be made or the copy
/// is refused (the caller then makes one as before, without the texels).
fn promote_in(
    map: &mut TextureMap,
    old: &Arc<MetalTexture>,
    need: super::rt_usage::Need,
) -> Option<Arc<MetalTexture>> {
    if let Some(n) = old.successor.get() {
        return Some(n.clone());
    }
    let lazy = old.lazy.as_ref()?;
    let m = super::metal()?;
    let refuse = |why: &str| {
        super::rt_usage::note_refused();
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 5 {
            tracing::warn!(memory = format_args!("{:#x}", old.memory), w = old.width, h = old.height, format = old.format, ?need, why, "metal: a render target made without shader write and pixel format views was not promoted");
        }
        None
    };
    let full = old.usage | 0x10 | if format::shader_writable(old.format) { 2 } else { 0 };
    let Some(new) = make(old.memory, &lazy.desc, full, None) else {
        return refuse("no texture");
    };
    let shape = |t: &MetalTexture| (t.format, t.kind, t.width, t.height, t.depth_or_layers, t.mips, t.samples, t.drop);
    if shape(&new) != shape(old) || new.usage & (2 | 0x10) == 0 {
        return refuse("another shape");
    }
    new.gpu_written.store(old.gpu_written.load(Ordering::Relaxed), Ordering::Relaxed);
    new.written.store(old.written.load(Ordering::Relaxed), Ordering::Relaxed);
    new.min_viewed_mip.store(old.min_viewed_mip.load(Ordering::Relaxed), Ordering::Relaxed);
    let new = Arc::new(new);
    let _promoting = PROMOTING.write().unwrap_or_else(|e| e.into_inner());
    // No view of `old` is made from here on (`MetalTexture::view` checks
    // its successor under this lock).
    let views = old.views.write().unwrap_or_else(|e| e.into_inner());
    let mut handles = vec![[old.handle, new.handle]];
    let mut ids = vec![[old.resource_id, new.resource_id]];
    {
        let mut new_views = new.views.write().unwrap_or_else(|e| e.into_inner());
        for (&key, v) in views.iter() {
            let Some(nv) = m.texture_view(view_args(new.handle, key)) else {
                return refuse("no view");
            };
            handles.push([v.handle, nv.handle]);
            ids.push([v.resource_id, nv.resource_id]);
            new_views.insert(key, nv);
        }
    }
    let serial = match m.promote(old.handle, new.handle, &handles) {
        Ok(serial) => serial,
        Err(e) => return refuse(&e),
    };
    let _ = old.successor.set(new.clone());
    drop(views);
    map.insert(lazy.key, new.clone());
    {
        let mut repoints = REPOINTS.lock().unwrap_or_else(|e| e.into_inner());
        repoints.push((serial, ids));
        REPOINTS_WAITING.store(repoints.len(), Ordering::Release);
    }
    let width = (old.width >> old.drop).max(1);
    let layers = if old.kind == kind::THREE { 1 } else { old.depth_or_layers };
    super::rt_usage::note_promoted(need, super::rt_usage::bytes_of(width, old.height, layers, old.format));
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 5 {
        tracing::info!(memory = format_args!("{:#x}", old.memory), w = old.width, h = old.height, format = old.format, views = handles.len() - 1, ?need, serial, "metal: render target promoted to shader write and pixel format views");
    }
    Some(new)
}

/// Before a submission (`super::Metal::submit`): waits until the GPU has
/// copied each promoted texture, then rewrites the heap slots naming its old
/// texture ids. Earlier submissions read those slots until then, so they
/// must be done first; the copy comes after all of them on the one queue.
/// Called with no slot lock held.
pub(crate) fn repoint_promoted(m: &super::Metal) {
    let taken = {
        let mut repoints = REPOINTS.lock().unwrap_or_else(|e| e.into_inner());
        REPOINTS_WAITING.store(0, Ordering::Release);
        std::mem::take(&mut *repoints)
    };
    let Some(serial) = taken.iter().map(|(s, _)| *s).max() else { return };
    let start = std::time::Instant::now();
    if m.wait(serial, std::time::Duration::from_secs(10)) < serial {
        tracing::warn!(serial, "metal: a promoted render target's copy did not finish in 10 s; its slots are rewritten anyway");
    }
    let wait_ns = start.elapsed().as_nanos() as u64;
    let ids: HashMap<u64, u64> = taken.iter().flat_map(|(_, ids)| ids.iter().map(|&[a, b]| (a, b))).collect();
    let slots = crate::descriptor::metal::repoint(&ids);
    super::rt_usage::note_repointed(slots, wait_ns);
}

impl MetalTexture {
    /// A view of it in `format` (a Metal pixel format) as `kind`, over
    /// levels `[level, level + levels)` and slices `[slice, slice + slices)`,
    /// with optional channel `swizzle` (0: identity); the texture itself when
    /// that is all of it in its own format with identity swizzle.
    pub(crate) fn view(&self, key: ViewKey) -> Option<Object> {
        let title_key = key;
        // mac: a promoted texture's views are its successor's.
        if let Some(n) = self.successor.get() {
            return n.view(title_key);
        }
        let (format, kind, level, levels, slice, slices, swizzle) = key;
        // Metal stops the process on a view it does not make.
        if !format::view_compatible(self.format, format) {
            return None;
        }
        // mac: a view in another layout of a texture made without pixel
        // format views promotes it first (`VICTORY_METAL_RT_LAZY_USAGE`).
        if self.lazy.is_some() && super::rt_usage::layout_view(self.format, format) {
            if super::rt_usage::on() {
                super::rt_usage::note_need(self.handle, &self.census, super::rt_usage::Need::View);
            }
            return promote(self, super::rt_usage::Need::View).and_then(|n| n.view(title_key));
        }
        let full_slices = if self.kind == kind::THREE { 1 } else { self.depth_or_layers };
        // The title's levels `[level, level + levels)` as ours, never empty.
        let (level, levels) = if self.drop == 0 {
            (level, levels)
        } else {
            let (first, end) = (level.max(self.drop) - self.drop, (level + levels).max(self.drop + 1) - self.drop);
            (first, end - first)
        };
        let key = (format, kind, level, levels, slice, slices, swizzle);
        if format == self.format
            && kind == self.kind
            && level == 0
            && levels == self.mips - self.drop
            && slice == 0
            && slices == full_slices
            && swizzle == 0
        {
            super::streaming::tick(super::streaming::C::ViewWhole);
            return Some(Object { handle: self.handle, resource_id: self.resource_id });
        }
        if let Some(v) = self.views.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            super::streaming::tick(super::streaming::C::ViewKept);
            return Some(*v);
        }
        let mut views = self.views.write().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = views.get(&key) {
            super::streaming::tick(super::streaming::C::ViewKept);
            return Some(*v);
        }
        // Promoted meanwhile: no view of it is made after its views were
        // copied to its successor's (`promote_in` holds this lock then).
        if let Some(n) = self.successor.get() {
            drop(views);
            return n.view(title_key);
        }
        if super::rt_usage::on() && super::rt_usage::layout_view(self.format, format) {
            super::rt_usage::note_need(self.handle, &self.census, super::rt_usage::Need::View);
        }
        let v = super::metal()?.texture_view(view_args(self.handle, key))?;
        views.insert(key, v);
        super::streaming::tick(super::streaming::C::ViewMade);
        Some(v)
    }

    /// The texture it was promoted to, if it was (`VICTORY_METAL_RT_LAZY_USAGE`).
    pub(crate) fn promoted(&self) -> Option<Arc<MetalTexture>> {
        self.successor.get().cloned()
    }

    /// Lazily creates a compute-writable twin (colour textures for the depth
    /// and optional stencil planes) so compute UAV writes of 16-bit/32-bit
    /// depth and 8-bit stencil can be converted cleanly into this depth texture.
    pub(crate) fn depth_twin(&self) -> Option<&DepthTwin> {
        self.twin
            .get_or_init(|| {
                if self.samples != 1 || !format::has_depth(self.format) || self.kind == kind::THREE {
                    return None;
                }
                let (formats, is_u16): (&[u64], bool) = match self.console_format {
                    53 | 55 => (&[mtl::R16_UINT], true),
                    39..=41 => (&[mtl::R32_UINT], false),
                    118..=120 => (&[mtl::R16_UINT, mtl::R8_UINT], true),
                    19..=22 | 44..=47 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ if self.format == mtl::DEPTH16_UNORM => (&[mtl::R16_UINT], true),
                    _ if self.format == mtl::DEPTH32_FLOAT => (&[mtl::R32_UINT], false),
                    _ if self.format == mtl::DEPTH32_FLOAT_STENCIL8 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ => return None,
                };
                let m = super::metal()?;
                let mut planes = Vec::with_capacity(formats.len());
                for &fmt in formats {
                    let made = m.texture(TextureArgs {
                        kind: self.kind,
                        format: fmt,
                        width: u64::from(self.width),
                        height: u64::from(self.height),
                        depth: 1,
                        layers: u64::from(self.depth_or_layers.max(1)),
                        levels: u64::from(self.mips.max(1)),
                        samples: 1,
                        usage: 1 | 2 | 0x10,
                        storage: 2,
                        ..Default::default()
                    })?;
                    planes.push(Arc::new(MetalTexture {
                        handle: made.handle,
                        resource_id: made.resource_id,
                        format: fmt,
                        console_format: 0,
                        kind: self.kind,
                        width: self.width,
                        height: self.height,
                        depth_or_layers: self.depth_or_layers,
                        mips: self.mips,
                        samples: 1,
                        target: true,
                        gpu_written: AtomicBool::new(true),
                        usage: 1 | 2 | 0x10,
                        memory: 0,
                        layout: None,
                        spans: Vec::new(),
                        watched: (0, 0),
                        state: Mutex::new(RefreshState::default()),
                        tracked: Mutex::new(None),
                        tracked_state: AtomicU8::new(2),
                        tracked_bit: AtomicU32::new(u32::MAX),
                        tried: AtomicBool::new(true),
                        min_viewed_mip: AtomicU8::new(0),
                        needs_mip_upload: AtomicBool::new(false),
                        checked: AtomicU64::new(u64::MAX),
                        sum: AtomicU64::new(0),
                        uploading: AtomicBool::new(false),
                        listed: AtomicBool::new(false),
                        queued_untried: AtomicBool::new(false),
                        live_slots: AtomicUsize::new(0),
                        last_used: AtomicU64::new(0),
                        est_bytes: 0,
                        views: RwLock::new(HashMap::new()),
                        drop: 0,
                        twin: OnceLock::new(),
                        written: AtomicU64::new(u64::MAX),
                        depth_use: AtomicU64::new(0),
                        census: AtomicU8::new(0),
                        lazy: None,
                        successor: OnceLock::new(),
                    }));
                }
                tracing::info!(
                    console = self.console_format,
                    format = self.format,
                    w = self.width,
                    h = self.height,
                    layers = self.depth_or_layers,
                    mips = self.mips,
                    is_u16,
                    planes = planes.len(),
                    "metal: created writable depth twin"
                );
                Some(DepthTwin { planes, is_u16, newer: AtomicU8::new(DEPTH) })
            })
            .as_ref()
    }

    pub(crate) fn twin_newer(&self) -> Option<&AtomicU8> {
        self.twin.get().and_then(Option::as_ref).map(|t| &t.newer)
    }

    /// Records compute conversions between this depth/stencil texture and its
    /// writable twin (`to_depth`: twin -> depth/stencil, else depth/stencil -> twin).
    pub(crate) fn record_twin_sync(&self, to_depth: bool, stream: &mut Stream) -> bool {
        let Some(twin) = self.twin.get().and_then(Option::as_ref) else {
            return false;
        };
        let layers = self.depth_or_layers.max(1);
        let mips = self.mips.max(1);
        let depth_mode = match (twin.is_u16, to_depth) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        };
        let twin_fmt = if twin.is_u16 { mtl::R16_UINT } else { mtl::R32_UINT };
        let mut any = false;
        for slice in 0..layers {
            for level in 0..mips {
                let w = (self.width >> level).max(1);
                let h = (self.height >> level).max(1);
                if let (Some(tv), Some(dv)) = (
                    twin.planes[0].view((twin_fmt, kind::TWO, level, 1, slice, 1, 0)),
                    self.view((self.format, kind::TWO, level, 1, slice, 1, 0)),
                ) {
                    let (src, dst) = if to_depth { (tv.handle, dv.handle) } else { (dv.handle, tv.handle) };
                    stream.sync_depth(depth_mode, src, dst, w, h);
                    any = true;
                }
                if let Some(st_plane) = twin.planes.get(1)
                    && format::has_stencil(self.format)
                    && let (Some(tv), Some(sv)) = (
                        st_plane.view((mtl::R8_UINT, kind::TWO, level, 1, slice, 1, 0)),
                        self.view((mtl::X32_STENCIL8, kind::TWO, level, 1, slice, 1, 0)),
                    )
                {
                    let (src, dst) = if to_depth { (tv.handle, sv.handle) } else { (sv.handle, tv.handle) };
                    stream.sync_depth(if to_depth { 4 } else { 5 }, src, dst, w, h);
                    any = true;
                }
            }
        }
        any
    }

    /// Attaches a write-watch tracker for this texture if eligible (`tracked_state == 0`).
    fn ensure_tracked(&self) -> bool {
        match self.tracked_state.load(Ordering::Acquire) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        if self.layout.is_none() {
            self.tracked_state.store(2, Ordering::Release);
            return false;
        }
        // All of its memory, or with `VICTORY_METAL_DETILE_FAST=1` what it uploads from ([`watched_span`]).
        let (start, len) = self.watched;
        let made = crate::watch::track(start, len, true).filter(|t| t.untracked(start, start + len).is_empty());
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        if self.tracked_state.load(Ordering::Relaxed) != 0 {
            let st = self.tracked_state.load(Ordering::Relaxed);
            drop(g);
            drop(made);
            return st == 1;
        }
        match made {
            Some(t) => {
                self.tracked_bit.store(t.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                *g = Some(t);
                self.tracked_state.store(1, Ordering::Release);
                true
            }
            None => {
                self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                self.tracked_state.store(2, Ordering::Release);
                false
            }
        }
    }

    /// Drops this texture's write-watch tracker (called outside `VIEWED` / descriptor locks).
    fn detach_tracked(&self) {
        drop(self.take_tracked());
    }

    /// Takes this texture's write-watch tracker from it, for the caller to
    /// drop ([`MetalTexture::detach_tracked`] at once; [`detach_paced`] in
    /// its turn).
    fn take_tracked(&self) -> Option<crate::watch::Tracked> {
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
        if self.tracked_state.load(Ordering::Relaxed) == 1 {
            self.tracked_state.store(0, Ordering::Release);
        }
        g.take()
    }

    /// The GPU wrote the texture (a copy into it): mark it GPU-written so
    /// stale CPU memory is never uploaded over it (matching D3D12's `host_written`).
    pub(crate) fn gpu_wrote(&self) {
        self.written.store(crate::frame::current(), Ordering::Relaxed);
        self.gpu_written.store(true, Ordering::Relaxed);
        self.tried.store(true, Ordering::Relaxed);
    }

    /// Records into `stream` the upload of what the title wrote into the
    /// memory, if it was never uploaded or changed since (looked at once in
    /// frame `frame`); the staging memory to keep until the GPU has run the
    /// stream.
    #[cfg(test)]
    pub(crate) fn refresh(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch, None);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish()
    }

    /// Like [`refresh`], without the once-per-frame `checked` short-circuit,
    /// for copy sources (`CopyTextureRegion`) whose memory may have been
    /// written again later in the same frame.
    pub(crate) fn refresh_now(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let prev = self.min_viewed_mip.swap(0, Ordering::AcqRel);
        if prev != 0 {
            self.needs_mip_upload.store(true, Ordering::Release);
        }
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, true)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        // (Read through the kernel, with `VICTORY_METAL_DIRECT_READ=1` too: one texture, on a recording thread.)
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch, None);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish()
    }

    fn take_dirty(self: &Arc<Self>, frame: u64) -> Option<DirtyWork> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        Some(DirtyWork { tex: self.clone(), tracked, tried, copy, zero, sum })
    }

    fn take_dirty_inner(&self, frame: u64, force_check: bool) -> Option<(bool, bool, Vec<(usize, usize)>, Vec<(usize, usize)>, u64)> {
        let look = self.look_begin(frame, force_check)?;
        self.take_dirty_looked(&look)
    }

    /// The start of a look at the texture's memory in frame `frame`: none
    /// for a texture the GPU writes, one looked at in this frame already
    /// (unless `force_check`), or one with nothing to upload. Takes the
    /// frame's look and the wait of a finer mip
    /// ([`MetalTexture::take_dirty_looked`] goes on from it; apart for
    /// [`take_dirty_batch`]).
    fn look_begin(&self, frame: u64, force_check: bool) -> Option<Look> {
        if self.target || self.gpu_written.load(Ordering::Relaxed) {
            return None;
        }
        let prev_frame = self.checked.swap(frame, Ordering::Relaxed);
        if !force_check && prev_frame == frame {
            return None;
        }
        let layout = self.layout.as_ref()?;
        // What the write watch is asked about (the tracker's own memory).
        let (memory, len) = self.watched;
        if len == 0 {
            return None;
        }
        let tried = self.tried.load(Ordering::Relaxed);
        let mip_needed = self.needs_mip_upload.swap(false, Ordering::AcqRel);
        let slices = if layout.desc.dimension == victory_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        if slices.saturating_mul(mips) == 0 {
            return None;
        }
        Some(Look { memory, len, tried, mip_needed })
    }

    /// The rest of a look begun ([`MetalTexture::look_begin`]): the dirty
    /// pages taken (or the checksum of memory with no write watch) and the
    /// upload claimed.
    fn take_dirty_looked(&self, look: &Look) -> Option<(bool, bool, Vec<(usize, usize)>, Vec<(usize, usize)>, u64)> {
        let Look { memory, len, tried, mip_needed } = *look;
        let is_tracked = self.ensure_tracked();
        let (copy, zero, sum) = if is_tracked {
            let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
            let Some(t) = g.as_ref() else { return None };
            if tried && !mip_needed && t.clean() {
                return None;
            }
            let (copy, zero) = t.take_split(memory, memory + len);
            if tried && !mip_needed && copy.is_empty() && zero.is_empty() {
                return None;
            }
            (copy, zero, 0)
        } else {
            // mac: a whole copy of the memory each time (`super::upload_stats`, log only).
            let summing = std::time::Instant::now();
            let sum = sampled_sum(memory, len);
            super::upload_stats::since(Stat::SumNs, summing);
            super::upload_stats::add(Stat::Sums, 1);
            super::upload_stats::add(Stat::SumBytes, len as u64);
            if tried && !mip_needed && self.sum.load(Ordering::Relaxed) == sum {
                return None;
            }
            (Vec::new(), Vec::new(), sum)
        };
        if self.uploading.swap(true, Ordering::Acquire) {
            if mip_needed {
                self.needs_mip_upload.store(true, Ordering::Release);
            }
            if is_tracked {
                let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(t) = g.as_ref() {
                    t.retry(&copy);
                    t.retry(&zero);
                }
            }
            return None;
        }
        Some((is_tracked, tried, copy, zero, sum))
    }

    fn detile_dirty(&self, dw: &DirtyWork, cmds: &mut Vec<UploadCmd>, batch: &mut StagingBatch) {
        self.detile_dirty_inner(dw.tracked, dw.tried, &dw.copy, &dw.zero, dw.sum, cmds, batch, None);
    }

    /// mac (`VICTORY_METAL_DIRECT_READ=1`): `direct` for a caller inside
    /// `crate::watch::with_metal_physical_read`: the wraps over the
    /// texture's memory if a reservation holds all of it, none if not
    /// ([`detile_bucket`]). `None` reads everything through the kernel, as
    /// without the switch.
    #[allow(clippy::too_many_arguments)]
    fn detile_dirty_inner(
        &self,
        is_tracked: bool,
        tried: bool,
        copy: &[(usize, usize)],
        zero: &[(usize, usize)],
        sum: u64,
        cmds: &mut Vec<UploadCmd>,
        batch: &mut StagingBatch,
        direct: Option<&[(usize, usize)]>,
    ) {
        let Some(layout) = self.layout.as_ref() else {
            self.uploading.store(false, Ordering::Release);
            return;
        };
        // Counted when it goes, at whichever return.
        let mut reads = Reads::default();
        let (memory, len) = (self.memory, layout.size as usize);
        let slices = if layout.desc.dimension == victory_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        let sub_count = slices.saturating_mul(mips) as usize;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.hashes.len() != sub_count {
            st.hashes.resize(sub_count, 0);
        }
        let span = |sub: usize| self.spans.get(sub).copied().unwrap_or((0, len));
        let page = crate::watch::PAGE;
        let first_page = memory / page;
        let num_pages = (memory + len).div_ceil(page).saturating_sub(first_page);
        if is_tracked && st.page_hashes.len() != num_pages {
            st.page_hashes.resize(num_pages, 0);
        }
        let page_range = |pi: usize| -> (usize, usize) {
            let p = first_page + pi;
            ((p * page).max(memory) - memory, ((p + 1) * page).min(memory + len) - memory)
        };
        let mut tiled_vec = TILED.with(|buf| buf.take());
        let ensure_tiled = |v: &mut Vec<u8>| {
            if v.len() < len {
                v.resize(len, 0);
            }
        };
        type Band = Option<(std::ops::Range<u32>, std::ops::Range<usize>)>;
        // mac (`VICTORY_METAL_DETILE_FAST=1`, `super::streaming`).
        let fast = super::streaming::on(super::streaming::Switch::DetileFast);
        let mut changed_pages: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut plan: Vec<(usize, Band)> = Vec::new();
        let mut first_upload_subs: Vec<usize> = Vec::new();
        if is_tracked {
            for &(f, e) in copy {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.remove(&p);
                }
            }
            for &(f, e) in zero {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.insert(p);
                }
            }
            if !tried && copy.is_empty() {
                st.hashes.fill(1);
                st.page_hashes.fill(1);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                TILED.with(|buf| {
                    let mut slot = buf.borrow_mut();
                    if tiled_vec.capacity() > slot.capacity() {
                        *slot = tiled_vec;
                    }
                });
                return;
            }
            let min_mip = {
                let v = self.min_viewed_mip.load(Ordering::Acquire);
                if v == u8::MAX || u32::from(v) >= mips { 0 } else { u32::from(v) }
            };
            // On re-uploads, hash each touched 64 KiB page slice belonging to this
            // texture first so false-dirty, shared-page and unchanged re-faults
            // skip detiling and GPU blits altogether.
            let real_changed: Vec<(usize, usize)> = if tried {
                let mut dirty_pis: Vec<usize> = Vec::new();
                for &(f, e) in copy.iter().chain(zero) {
                    let lo = f.max(memory) / page;
                    let hi = e.min(memory + len).div_ceil(page);
                    for p in lo..hi {
                        if p >= first_page && p - first_page < num_pages {
                            dirty_pis.push(p - first_page);
                        }
                    }
                }
                dirty_pis.sort_unstable();
                dirty_pis.dedup();
                if !dirty_pis.is_empty() {
                    if direct.is_none() {
                        ensure_tiled(&mut tiled_vec);
                    }
                    // mac (`VICTORY_METAL_DETILE_FAST=1`): the pages found all zeros as before, without a hash.
                    let mut zero_pages = 0u64;
                    for pi in dirty_pis {
                        let p = first_page + pi;
                        let (off_lo, off_hi) = page_range(pi);
                        if off_lo >= off_hi {
                            continue;
                        }
                        let new_hash = if st.unmapped.contains(&p) {
                            1
                        } else if let Some(wraps) = direct {
                            // mac (`VICTORY_METAL_DIRECT_READ=1`): where it is, or from a page's copy.
                            hash_title_page(memory + off_lo, off_hi - off_lo, wraps, st.page_hashes[pi], fast, &mut zero_pages, &mut reads)
                        } else {
                            let tiled = &mut tiled_vec[..len];
                            reads.kernel = (reads.kernel.0 + 1, reads.kernel.1 + (off_hi - off_lo) as u64);
                            crate::host::copy_mapped(
                                tiled[off_lo..off_hi].as_mut_ptr(),
                                (memory + off_lo) as *const u8,
                                off_hi - off_lo,
                                false,
                            );
                            page_hash_again(&tiled[off_lo..off_hi], st.page_hashes[pi], fast, &mut zero_pages)
                        };
                        if st.page_hashes[pi] == new_hash {
                            continue;
                        }
                        changed_pages.push((pi, off_lo, off_hi, new_hash));
                    }
                    super::streaming::add(super::streaming::C::ZeroPages, zero_pages);
                }
                let mut merged: Vec<(usize, usize)> = Vec::with_capacity(changed_pages.len());
                for &(_, a, b, _) in &changed_pages {
                    match merged.last_mut() {
                        Some((_, end)) if *end >= a => *end = (*end).max(b),
                        _ => merged.push((a, b)),
                    }
                }
                merged
            } else {
                Vec::new()
            };
            let overlaps = |runs: &[(usize, usize)], a: usize, b: usize| {
                runs.iter().any(|&(f, e)| f < b && a < e)
            };
            // mac (`VICTORY_METAL_DETILE_FAST=1`, from macbox-gdk 5fc4f60): no page's
            // bytes changed since the last look, and every subresource the texture
            // uploads was hashed at an earlier one: the walk below would plan
            // nothing, and is left out. (A subresource of a level left out,
            // `VICTORY_METAL_TEX_MIP_DROP`, is never planned: it does not count.)
            let nothing_to_plan = fast
                && tried
                && changed_pages.is_empty()
                && (0..sub_count).all(|sub| sub as u32 % mips < min_mip.max(self.drop) || st.hashes[sub] != 0);
            if nothing_to_plan {
                super::streaming::add(super::streaming::C::CleanLooks, 1);
            }
            let walked = if nothing_to_plan { 0 } else { sub_count };
            for sub in 0..walked {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                if mip < min_mip {
                    continue;
                }
                let (a, b) = span(sub);
                let unmapped_all = all_pages_unmapped(&st.unmapped, memory + a, memory + b);
                if !tried || st.hashes[sub] == 0 {
                    if unmapped_all {
                        st.hashes[sub] = 1;
                        let p0 = (memory + a) / page;
                        let p1 = (memory + b).div_ceil(page);
                        for p in p0..p1 {
                            if p >= first_page && p - first_page < num_pages {
                                let (olo, ohi) = page_range(p - first_page);
                                if olo >= a && ohi <= b {
                                    st.page_hashes[p - first_page] = 1;
                                }
                            }
                        }
                        continue;
                    }
                    first_upload_subs.push(sub);
                    plan.push((sub, None));
                    continue;
                }
                if real_changed.is_empty() || !overlaps(&real_changed, a, b) {
                    continue;
                }
                if st.hashes[sub] == 1 && unmapped_all {
                    continue;
                }
                let depth = layout.subresource_depth(mip);
                let info = &layout.mips[mip as usize];
                if depth == 1
                    && let Some(bands) = layout.touched_row_bands(mip, slice, &real_changed, 16)
                {
                    if bands.is_empty() {
                        continue;
                    }
                    let band_rows_total: usize = bands.iter().map(|(r, _)| r.len()).sum();
                    if band_rows_total < info.height as usize {
                        for (rows, tiled_range) in bands {
                            plan.push((sub, Some((rows, tiled_range))));
                        }
                        continue;
                    }
                }
                plan.push((sub, None));
            }
        } else {
            // (The memory the sum was taken of.)
            if sum == 1 && !crate::texture::committed(self.watched.0 as *const u8, self.watched.1) {
                self.sum.store(1, Ordering::Relaxed);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                TILED.with(|buf| {
                    let mut slot = buf.borrow_mut();
                    if tiled_vec.capacity() > slot.capacity() {
                        *slot = tiled_vec;
                    }
                });
                return;
            }
            for sub in 0..sub_count {
                plan.push((sub, None));
            }
        }
        if self.drop > 0 {
            plan.retain(|&(sub, _)| sub as u32 % mips >= self.drop);
            first_upload_subs.retain(|&sub| sub as u32 % mips >= self.drop);
        }
        if plan.is_empty() {
            if is_tracked && tried {
                for &(pi, _, _, h) in &changed_pages {
                    st.page_hashes[pi] = h;
                }
            }
            self.tried.store(true, Ordering::Relaxed);
            self.sum.store(sum, Ordering::Relaxed);
            self.uploading.store(false, Ordering::Release);
            TILED.with(|buf| {
                let mut slot = buf.borrow_mut();
                if tiled_vec.capacity() > slot.capacity() {
                    *slot = tiled_vec;
                }
            });
            return;
        }
        ensure_tiled(&mut tiled_vec);
        {
            let tiled = &mut tiled_vec[..len];
            // Read only the tiled bytes actually needed by the plan.
            let mut read_spans: Vec<(usize, usize)> = Vec::new();
            for &(sub, ref band) in &plan {
                let (a, b) = match band {
                    Some((_, tr)) => (tr.start.min(len), tr.end.min(len)),
                    None => span(sub),
                };
                if a < b && !read_spans.contains(&(a, b)) {
                    read_span(tiled, memory, a, b, &st.unmapped, direct, &mut reads);
                    read_spans.push((a, b));
                }
            }
            let element = layout.desc.element_bytes;
            let block_h = if format::compressed(self.format) { 4u32 } else { 1u32 };
            let level = |n: u32, mip: u32| (n >> mip).max(1);
            let mut uploaded_any = false;
            let mut failed_subs: Vec<usize> = Vec::new();
            // mac (`VICTORY_METAL_HASH_ONE_PASS=1`): a first upload's page hashes
            // (subresource, page, hash), taken while the subresource is hashed.
            let one_pass = super::streaming::on(super::streaming::Switch::HashOnePass);
            let mut first_page_hashes: Vec<(usize, usize, u64)> = Vec::new();
            let mut sub_pages: Vec<(usize, usize, usize)> = Vec::new();
            let mut sub_hashes: Vec<(usize, u64)> = Vec::new();
            for (sub, band) in plan {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                let info = &layout.mips[mip as usize];
                let row = u64::from(info.width) * u64::from(element);
                let rows_total = u64::from(info.height);
                let depth = layout.subresource_depth(mip);
                let image = row * rows_total;
                let sub_bytes = (image * u64::from(depth)) as usize;
                let mip_w = level(self.width, mip);
                let mip_h = level(self.height, mip);
                if let Some((rows, _)) = band {
                    let y_px = rows.start.saturating_mul(block_h);
                    let h_px = rows.end.saturating_mul(block_h).min(mip_h).saturating_sub(y_px);
                    let band_rows = rows.len();
                    let band_bytes = band_rows * row as usize;
                    if h_px > 0 && band_bytes > 0 {
                        let Some((handle, offset, ptr, saved)) = batch.alloc(band_bytes) else {
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            failed_subs.push(sub);
                            continue;
                        };
                        // SAFETY: `batch.alloc(band_bytes)` returned a unique slice of at least `band_bytes`.
                        let band_lin = unsafe { std::slice::from_raw_parts_mut(ptr, band_bytes) };
                        if let Err(e) = layout.detile_rows_band(tiled, mip, slice, band_lin, row as usize, rows.clone()) {
                            batch.rewind(saved);
                            tracing::debug!(?e, mip, slice, "metal: texture rows not detiled");
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            failed_subs.push(sub);
                            continue;
                        }
                        cmds.push(UploadCmd {
                            buf: handle,
                            offset,
                            row,
                            image: band_bytes as u64,
                            tex: self.handle,
                            mip: mip - self.drop,
                            slice,
                            origin: [0, y_px, 0],
                            size: [mip_w, h_px, 1],
                        });
                        // Sentinel 2: uploaded via partial rows, so `st.hashes[sub] == 0`
                        // ("never uploaded") does not re-upload clean subresources, while
                        // a later full-subresource touch still re-uploads rather than hash-skipping.
                        st.hashes[sub] = 2;
                        uploaded_any = true;
                        continue;
                    }
                }
                let (a, b) = span(sub);
                // The subresources uploaded for the first time, ascending as planned.
                let first_sub = is_tracked && first_upload_subs.binary_search(&sub).is_ok();
                if first_sub {
                    super::streaming::add(super::streaming::C::FirstSubs, 1);
                    super::streaming::add(super::streaming::C::FirstBytes, (b - a) as u64);
                }
                let hash = if first_sub && one_pass {
                    // Its pages wholly inside it, as the pass after the uploads takes them.
                    sub_pages.clear();
                    sub_hashes.clear();
                    for p in (memory + a) / page..(memory + b).div_ceil(page) {
                        if p >= first_page && p - first_page < num_pages {
                            let pi = p - first_page;
                            let (olo, ohi) = page_range(pi);
                            if olo >= a && ohi <= b {
                                if st.unmapped.contains(&p) {
                                    sub_hashes.push((pi, 1));
                                } else {
                                    sub_pages.push((pi, olo - a, ohi - a));
                                }
                            }
                        }
                    }
                    super::streaming::add(super::streaming::C::PagesOnePass, sub_pages.len() as u64);
                    hash_sub_and_pages(&tiled[a..b], &sub_pages, &mut sub_hashes)
                } else {
                    hash_bytes(&tiled[a..b])
                };
                if tried && st.hashes[sub] != 2 && st.hashes[sub] == hash {
                    continue;
                }
                if !tried && hash == 1 {
                    // Fresh Metal private textures already contain zeros.
                    st.hashes[sub] = 1;
                    if first_sub && one_pass {
                        for &(pi, h) in &sub_hashes {
                            st.page_hashes[pi] = h;
                        }
                    }
                    continue;
                }
                if first_sub && one_pass {
                    first_page_hashes.extend(sub_hashes.iter().map(|&(pi, h)| (sub, pi, h)));
                }
                let Some((handle, offset, ptr, saved)) = batch.alloc(sub_bytes) else {
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    failed_subs.push(sub);
                    break;
                };
                // SAFETY: `batch.alloc(sub_bytes)` returned a unique slice of at least `sub_bytes`.
                let linear = unsafe { std::slice::from_raw_parts_mut(ptr, sub_bytes) };
                let detile_res = if depth == 1 && sub_bytes >= (512 << 10) && info.height >= 128 && row > 0 {
                    // Split large 2D frames (e.g. 1920x1088 video textures) across rayon workers.
                    // mac (`VICTORY_METAL_DETILE_MACRO=1`): each band begins on a micro tile
                    // (16 rows at most), so that it is detiled block by block (64 KiB blocks
                    // only: smaller ones are walked, and split, as without the switch).
                    let band_rows = if layout.alignment >= victory_formats::texture::MACROTILE_BLOCK_LEAST
                        && super::streaming::on(super::streaming::Switch::DetileMacro)
                    {
                        info.height.div_ceil(4).next_multiple_of(16)
                    } else {
                        (info.height.div_ceil(4) + 1) & !1
                    };
                    let chunk_bytes = band_rows as usize * row as usize;
                    linear
                        .par_chunks_mut(chunk_bytes)
                        .enumerate()
                        .try_for_each(|(bi, dst)| {
                            let r0 = bi as u32 * band_rows;
                            let r1 = (r0 + band_rows).min(info.height);
                            layout.detile_rows_band(tiled, mip, slice, dst, row as usize, r0..r1)
                        })
                } else {
                    layout.detile(tiled, mip, slice, linear, row as usize, image as usize)
                };
                if let Err(e) = detile_res {
                    batch.rewind(saved);
                    tracing::debug!(?e, mip, slice, "metal: texture not detiled");
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    failed_subs.push(sub);
                    continue;
                }
                cmds.push(UploadCmd {
                    buf: handle,
                    offset,
                    row,
                    image,
                    tex: self.handle,
                    mip: mip - self.drop,
                    slice,
                    origin: [0; 3],
                    size: [mip_w, mip_h, depth],
                });
                st.hashes[sub] = hash;
                uploaded_any = true;
            }
            if is_tracked && one_pass {
                // mac: the page hashes taken with their subresources' (above), but
                // for the subresources that were not detiled or staged.
                for (sub, pi, h) in first_page_hashes {
                    if !failed_subs.contains(&sub) {
                        st.page_hashes[pi] = h;
                    }
                }
            } else if is_tracked {
                // Record page hashes for newly uploaded full subresources (only pages
                // wholly contained inside that subresource's span).
                let (mut again, mut again_bytes) = (0u64, 0u64);
                for sub in first_upload_subs {
                    if failed_subs.contains(&sub) {
                        continue;
                    }
                    let (a, b) = span(sub);
                    let p0 = (memory + a) / page;
                    let p1 = (memory + b).div_ceil(page);
                    for p in p0..p1 {
                        if p >= first_page && p - first_page < num_pages {
                            let pi = p - first_page;
                            let (olo, ohi) = page_range(pi);
                            if olo >= a && ohi <= b {
                                st.page_hashes[pi] = if st.unmapped.contains(&p) {
                                    1
                                } else {
                                    again += 1;
                                    again_bytes += (ohi - olo) as u64;
                                    hash_bytes(&tiled[olo..ohi])
                                };
                            }
                        }
                    }
                }
                super::streaming::add(super::streaming::C::PagesAgain, again);
                super::streaming::add(super::streaming::C::PagesAgainBytes, again_bytes);
            }
            if is_tracked {
                // Commit changed page hashes unless an overlapping subresource failed.
                for &(pi, olo, ohi, h) in &changed_pages {
                    let failed = failed_subs.iter().any(|&sub| {
                        let (a, b) = span(sub);
                        olo < b && a < ohi
                    });
                    st.page_hashes[pi] = if failed { 0 } else { h };
                }
            }
            #[cfg(test)]
            if uploaded_any {
                TEST_UPLOADS.fetch_add(1, Ordering::Relaxed);
            }
            let _ = uploaded_any;
        }
        TILED.with(|buf| {
            let mut slot = buf.borrow_mut();
            if tiled_vec.capacity() > slot.capacity() {
                *slot = tiled_vec;
            }
        });
        self.tried.store(true, Ordering::Relaxed);
        self.sum.store(sum, Ordering::Relaxed);
        self.uploading.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sampled_checksum_sees_a_changed_sample_and_is_never_zero() {
        let mut bytes = vec![0u8; 8192];
        let a = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        bytes[256] = 1;
        let b = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        assert_ne!(a, b);
        assert_ne!(a, 0);
        assert_ne!(b, 0);
    }

    /// mac (`VICTORY_METAL_DETILE_FAST=1`, from macbox-gdk f69e6ff): the
    /// memory watched is from the first to the last byte of the levels a
    /// texture has, in every slice, and all of it where nothing is left out
    /// or the spans do not say.
    #[test]
    fn the_watched_span_is_the_levels_a_texture_has_in_every_slice() {
        let base = 0x1000_0000usize;
        let kib = |n: usize| n << 10;
        // One slice, four levels: 1 MiB, 256 KiB, 64 KiB, 64 KiB.
        let one = [(0, kib(1024)), (kib(1024), kib(1280)), (kib(1280), kib(1344)), (kib(1344), kib(1408))];
        let full = kib(1408);
        assert_eq!(watched_span(base, full, &one, 1, 4, 0), (base, full), "nothing left out");
        assert_eq!(watched_span(base, full, &one, 1, 4, 1), (base + kib(1024), kib(384)));
        assert_eq!(watched_span(base, full, &one, 1, 4, 2), (base + kib(1280), kib(128)));
        // Two slices, three levels each, slice after slice: from the first slice's level 1 to the
        // end of the second slice (its level 0 lies between).
        let two = [(0, kib(512)), (kib(512), kib(640)), (kib(640), kib(704)), (kib(704), kib(1216)), (kib(1216), kib(1344)), (kib(1344), kib(1408))];
        assert_eq!(watched_span(base, full, &two, 2, 3, 1), (base + kib(512), kib(896)));
        // No spans, a span past the memory, no level left: all of it; no memory: none.
        assert_eq!(watched_span(base, full, &[], 1, 4, 1), (base, full));
        assert_eq!(watched_span(base, kib(1344), &one, 1, 4, 1), (base, kib(1344)));
        assert_eq!(watched_span(base, full, &one, 1, 4, 4), (base, full));
        assert_eq!(watched_span(base, 0, &one, 1, 4, 1), (base, 0));
    }

    /// mac (`VICTORY_METAL_DETILE_FAST=1`, from macbox-gdk 5fc4f60): a page
    /// looked at again has [`hash_bytes`]' value whether it is compared with
    /// zeros first or not, and only a page that was and is all zeros is
    /// counted as not hashed.
    #[test]
    fn a_page_looked_at_again_has_the_hash_of_its_bytes_with_and_without_the_compare() {
        let page = crate::watch::PAGE;
        for n in (0..=96).chain([4095, 4096, 4097, page - 1, page, page + 1]) {
            let mut data = vec![0u8; n];
            let mut hits = 0;
            assert_eq!(page_hash_again(&data, 1, true, &mut hits), hash_bytes(&data));
            assert_eq!(hits, u64::from(n <= page), "{n} bytes of zeros that were zeros");
            assert_eq!(page_hash_again(&data, 1, false, &mut hits), 1);
            assert_eq!(page_hash_again(&data, 0x1234, true, &mut hits), 1, "zeros that were not");
            assert_eq!(hits, u64::from(n <= page), "counted without the switch, or for a page that was not zeros");
            for i in [0, n / 2, n.saturating_sub(1)] {
                if i < n {
                    data[i] = 128;
                    let expected = hash_bytes(&data);
                    assert_ne!(expected, 1);
                    assert_eq!(page_hash_again(&data, 1, true, &mut hits), expected, "{n} bytes, byte {i} written");
                    assert_eq!(page_hash_again(&data, expected, true, &mut hits), expected);
                    data[i] = 0;
                }
            }
            assert_eq!(hits, u64::from(n <= page));
        }
    }

    /// mac (`VICTORY_METAL_HASH_ONE_PASS=1`, from macbox-gdk 960466e): one
    /// pass gives a subresource's hash and its pages' as a call each gives
    /// them: pages of data and of zeros, a start and an end that are no
    /// pages, a tail that is no block, nothing but zeros, and ranges that do
    /// not fit the blocks.
    #[test]
    fn one_pass_hashes_a_subresource_and_its_pages_as_a_call_each_does() {
        let page = crate::watch::PAGE;
        let noise = |i: usize| ((i.wrapping_mul(2_654_435_761) >> 11) ^ i) as u8 | 1;
        for (head, pages, tail) in [(64, 3, 77), (0, 2, 0), (32, 1, 8), (256, 4, 31), (0, 0, 500), (96, 0, 0)] {
            let mut sub: Vec<u8> = (0..head + pages * page + tail).map(noise).collect();
            // Its second page all zeros.
            if pages >= 2 {
                sub[head + page..head + 2 * page].fill(0);
            }
            let ranges: Vec<(usize, usize, usize)> = (0..pages).map(|k| (10 + k, head + k * page, head + (k + 1) * page)).collect();
            let mut out = vec![(99, 7)];
            assert_eq!(hash_sub_and_pages(&sub, &ranges, &mut out), hash_bytes(&sub), "{head}+{pages} pages+{tail}");
            let apart: Vec<(usize, u64)> =
                std::iter::once((99, 7)).chain(ranges.iter().map(|&(index, lo, hi)| (index, hash_bytes(&sub[lo..hi])))).collect();
            assert_eq!(out, apart, "{head}+{pages} pages+{tail}: added to what was there");
            if pages >= 2 {
                assert_eq!(out[2], (11, 1), "a page of zeros");
            }
            // Every other page only: what lies between is hashed with the rest.
            let some: Vec<(usize, usize, usize)> = ranges.iter().copied().step_by(2).collect();
            let mut out = Vec::new();
            assert_eq!(hash_sub_and_pages(&sub, &some, &mut out), hash_bytes(&sub));
            assert!(out.iter().zip(&some).all(|(&(i, h), &(index, lo, hi))| i == index && h == hash_bytes(&sub[lo..hi])));
        }
        let zeros = vec![0u8; 2 * page + 128];
        let mut out = Vec::new();
        assert_eq!(hash_sub_and_pages(&zeros, &[(0, 64, 64 + page)], &mut out), 1);
        assert_eq!(out, [(0, 1)]);
        // Ranges that are no whole blocks from the start, or out of order: hashed apart.
        let sub: Vec<u8> = (0..3 * page).map(noise).collect();
        for ranges in [vec![(0, 13, 13 + page)], vec![(1, page, 2 * page), (0, 0, page)], vec![(0, 0, page), (1, page - 32, 2 * page)]] {
            let mut out = Vec::new();
            assert_eq!(hash_sub_and_pages(&sub, &ranges, &mut out), hash_bytes(&sub));
            let apart: Vec<(usize, u64)> = ranges.iter().map(|&(index, lo, hi)| (index, hash_bytes(&sub[lo..hi]))).collect();
            assert_eq!(out, apart);
        }
    }

    /// A texture of the tests' own, with no Metal object behind it.
    fn bare_texture() -> Arc<MetalTexture> {
        Arc::new(MetalTexture {
            handle: 0,
            resource_id: 0,
            format: mtl::R32_UINT,
            console_format: 0,
            kind: kind::TWO,
            width: 4,
            height: 4,
            depth_or_layers: 1,
            mips: 1,
            samples: 1,
            target: false,
            gpu_written: AtomicBool::new(false),
            usage: 1,
            memory: 0x1234_0000,
            layout: None,
            spans: Vec::new(),
            watched: (0x1234_0000, 0),
            state: Mutex::new(RefreshState::default()),
            checked: AtomicU64::new(u64::MAX),
            sum: AtomicU64::new(0),
            uploading: AtomicBool::new(false),
            listed: AtomicBool::new(false),
            queued_untried: AtomicBool::new(false),
            live_slots: AtomicUsize::new(0),
            last_used: AtomicU64::new(0),
            est_bytes: 0,
            tracked: Mutex::new(None),
            tracked_state: AtomicU8::new(2),
            tracked_bit: AtomicU32::new(u32::MAX),
            tried: AtomicBool::new(false),
            min_viewed_mip: AtomicU8::new(u8::MAX),
            needs_mip_upload: AtomicBool::new(false),
            views: RwLock::new(HashMap::new()),
            drop: 0,
            twin: OnceLock::new(),
            written: AtomicU64::new(u64::MAX),
            depth_use: AtomicU64::new(0),
            census: AtomicU8::new(0),
            lazy: None,
            successor: OnceLock::new(),
        })
    }

    /// mac (`VICTORY_METAL_UPLOAD_QUEUE=1`, from macbox-gdk 960466e): a texture
    /// its slots ask a first upload for is queued once until the queue is
    /// taken, and one viewed for the first time waits for the next look
    /// instead of taking the viewed list's lock.
    #[test]
    fn with_the_upload_queue_a_texture_is_queued_once_and_listed_at_the_look() {
        use crate::metal::streaming::{Switch, test_set};
        let _on = test_set(Switch::UploadQueue, true);
        let t = bare_texture();
        let of_mine = |list: &[Arc<MetalTexture>]| list.iter().filter(|x| Arc::ptr_eq(x, &t)).count();
        add_slot(&t);
        add_slot(&t);
        add_slot(&t);
        assert_eq!(t.live_slots.load(Ordering::Relaxed), 3);
        assert!(t.queued_untried.load(Ordering::Acquire) && t.listed.load(Ordering::Acquire));
        // Tests beside this one may take the queue: never more than one of it there.
        assert!(of_mine(&UNTRIED.lock().unwrap_or_else(|e| e.into_inner())) <= 1, "queued once for three slots");
        assert_eq!(of_mine(&NEW_VIEWED.lock().unwrap_or_else(|e| e.into_inner())), 1, "to be listed once");
        let entries_of_mine = |list: &[ViewedEntry]| list.iter().filter(|e| Arc::ptr_eq(&e.tex, &t)).count();
        assert_eq!(entries_of_mine(&VIEWED.read().unwrap_or_else(|e| e.into_inner())), 0, "not listed at the slot");
        // The queue is taken: the next slot queues it again.
        UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).retain(|x| !Arc::ptr_eq(x, &t));
        unqueued(std::slice::from_ref(&t));
        assert!(!t.queued_untried.load(Ordering::Acquire));
        add_slot(&t);
        assert!(t.queued_untried.load(Ordering::Acquire));
        assert_eq!(of_mine(&NEW_VIEWED.lock().unwrap_or_else(|e| e.into_inner())), 1, "listed already: not again");
        // The look lists it (into a list of the test's own).
        let mut viewed = Vec::new();
        list_new_viewed(&mut viewed);
        assert_eq!(entries_of_mine(&viewed), 1);
        assert_eq!(of_mine(&NEW_VIEWED.lock().unwrap_or_else(|e| e.into_inner())), 0);
        UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).retain(|x| !Arc::ptr_eq(x, &t));
    }

    /// mac (`VICTORY_METAL_TAKE_DIRTY_BATCH=1`, from macbox-gdk 25076a8,
    /// 60c3ac4): the textures of a look taken together give the work each
    /// gives taken on its own, look after look: the first look, nothing while
    /// nothing is written, the title's writes (into textures that share a
    /// 64 KiB page with others, and into memory with no write watch), a
    /// texture whose upload still runs (not taken, its pages put back), a
    /// tracker another thread holds (taken after the batch), and every
    /// texture one by one where another switch decides per take.
    #[test]
    fn dirty_pages_taken_together_are_what_each_texture_takes_on_its_own() {
        let name = "dirty_pages_taken_together_are_what_each_texture_takes_on_its_own";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        }
        use crate::metal::streaming::{C, counted};
        const N: usize = 6;
        const RGBA8_UNORM: u32 = 28;
        let (_, desc) = crate::resource::texture_memory(crate::resource::test_texture(64, 64, RGBA8_UNORM, 1)).expect("desc");
        let size = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.size as usize;
        // A texture every 16 KiB at least: textures of 16 KiB share a 64 KiB page in fours.
        let step = size.next_multiple_of(0x4000);
        let page = crate::watch::PAGE;
        // The group's pool (write-watched, as the title's), its memory with no write watch, and its
        // textures: `N` in the pool, one more in the other memory.
        type Group = (usize, usize, Vec<Arc<MetalTexture>>);
        let group = || -> Group {
            let pool = crate::watch::tests::pool((N * step).div_ceil(page));
            let plain_len = size.next_multiple_of(page);
            // SAFETY: a fresh allocation of ours.
            let plain = unsafe { VirtualAlloc(std::ptr::null(), plain_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
            assert_ne!(plain, 0);
            for (at, len) in [(pool, N * step), (plain, size)] {
                // SAFETY: inside the allocations above, which nothing guards yet.
                let bytes = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, len) };
                for (i, b) in bytes.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
                }
            }
            let mut textures: Vec<Arc<MetalTexture>> =
                (0..N).map(|i| Arc::new(make(pool + i * step, &desc, 0, None).expect("a texture in the pool"))).collect();
            textures.push(Arc::new(make(plain, &desc, 0, None).expect("a texture of other memory")));
            (pool, plain, textures)
        };
        // A look's work: which texture, tracked, tried, the runs to copy and of zeros from the
        // start of the texture's allocation, the checksum.
        type Taken = (usize, bool, bool, Vec<(usize, usize)>, Vec<(usize, usize)>, u64);
        let described = |work: &[DirtyWork], g: &Group| -> Vec<Taken> {
            work.iter()
                .map(|dw| {
                    let which = g.2.iter().position(|t| Arc::ptr_eq(t, &dw.tex)).expect("one of the group's textures");
                    let base = if which == N { g.1 } else { g.0 };
                    let from_base = |runs: &[(usize, usize)]| runs.iter().map(|&(a, b)| (a - base, b - base)).collect::<Vec<_>>();
                    (which, dw.tracked, dw.tried, from_base(&dw.copy), from_base(&dw.zero), dw.sum)
                })
                .collect()
        };
        let alone = |g: &Group, frame: u64| -> Vec<DirtyWork> { g.2.iter().filter_map(|t| t.take_dirty(frame)).collect() };
        let together = |g: &Group, frame: u64| -> Vec<DirtyWork> {
            let todo: Vec<&Arc<MetalTexture>> = g.2.iter().collect();
            take_dirty_batch(frame, &todo)
        };
        // The uploads made (not submitted): each texture is tried, and may be taken again.
        let finish = |work: Vec<DirtyWork>| {
            let mut cmds = Vec::new();
            let mut batch = StagingBatch::default();
            for dw in &work {
                dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
            }
            drop(batch.finish());
        };
        let write = |g: &Group, which: usize, at: usize, value: u8| {
            let base = if which == N { g.1 } else { g.0 + which * step };
            // SAFETY: inside the texture's memory; a guarded page faults, and the handler opens it.
            unsafe { ((base + at) as *mut u8).write_volatile(value) };
        };
        let (a, b) = (group(), group());
        // Both ways, and the same work asked of both.
        let both = |frame: u64, what: &str| -> Vec<Taken> {
            let (wa, wb) = (alone(&a, frame), together(&b, frame));
            let (da, db) = (described(&wa, &a), described(&wb, &b));
            assert_eq!(db, da, "{what}: together, and one by one");
            finish(wa);
            finish(wb);
            da
        };

        let before = (counted(C::TakeBatched), counted(C::TakeBatches), counted(C::TakeAloneUntracked));
        let first = both(1, "the first look");
        assert_eq!(first.len(), N + 1, "every texture has its first upload");
        assert!(first[..N].iter().all(|w| w.1 && !w.2 && !w.3.is_empty()), "the pool's textures are tracked: {first:?}");
        assert!(!first[N].1 && first[N].5 != 0, "the other memory has no write watch: its checksum");
        assert!(counted(C::TakeBatched) >= before.0 + N as u64 && counted(C::TakeBatches) > before.1, "taken together");
        assert!(counted(C::TakeAloneUntracked) > before.2, "the untracked one by itself");

        assert!(both(2, "nothing written").is_empty(), "nothing changed");

        for g in [&a, &b] {
            write(g, 1, 8, 0x5a);
            write(g, 4, 100, 0x5b);
            write(g, N, 256, 0x5c);
        }
        let written = both(3, "the title wrote");
        for which in [1, 4, N] {
            assert!(written.iter().any(|w| w.0 == which && w.2), "texture {which} is taken again: {written:?}");
        }

        // An upload of texture 2 still runs: it is not taken, and its pages are put back.
        for g in [&a, &b] {
            g.2[2].uploading.store(true, Ordering::Release);
            write(g, 2, 16, 0x5d);
        }
        let running = both(4, "an upload still runs");
        assert!(running.iter().all(|w| w.0 != 2), "taken while its upload runs: {running:?}");
        for g in [&a, &b] {
            g.2[2].uploading.store(false, Ordering::Release);
        }
        let put_back = both(5, "the pages put back");
        assert!(put_back.iter().any(|w| w.0 == 2 && !w.3.is_empty()), "its pages were not put back: {put_back:?}");

        // Another thread holds texture 3's tracker while the batch is made: taken after it.
        let busy = counted(C::TakeAloneBusy);
        for g in [&a, &b] {
            write(g, 3, 32, 0x5e);
        }
        let wa = alone(&a, 6);
        let wb = std::thread::scope(|s| {
            let (locked, is_locked) = std::sync::mpsc::channel();
            let held = &b.2[3];
            s.spawn(move || {
                let _tracker = held.tracked.lock().unwrap_or_else(|e| e.into_inner());
                let _ = locked.send(());
                std::thread::sleep(std::time::Duration::from_millis(300));
            });
            is_locked.recv().expect("the other thread holds the tracker");
            together(&b, 6)
        });
        let (da, db) = (described(&wa, &a), described(&wb, &b));
        assert_eq!(db, da, "a tracker another thread held");
        assert!(da.iter().any(|w| w.0 == 3), "texture 3 is taken: {da:?}");
        assert!(counted(C::TakeAloneBusy) > busy, "not counted as taken after the batch");
        finish(wa);
        finish(wb);

        // `VICTORY_NMT_PAGES` decides per take: every texture is taken one by one.
        let by_switch = counted(C::TakeAloneSwitch);
        for g in [&a, &b] {
            write(g, 0, 64, 0x5f);
        }
        crate::nmt_pages::tests::set(Some("views"));
        let wa = alone(&a, 7);
        let wb = together(&b, 7);
        crate::nmt_pages::tests::set(None);
        let (da, db) = (described(&wa, &a), described(&wb, &b));
        assert_eq!(db, da, "another switch decides per take");
        assert!(da.iter().any(|w| w.0 == 0), "texture 0 is taken: {da:?}");
        assert!(counted(C::TakeAloneSwitch) > by_switch + N as u64, "every texture of the look, one by one");
        finish(wa);
        finish(wb);

        // A look of one texture has nothing to take together.
        let one = counted(C::TakeAloneOne);
        assert!(take_dirty_batch(8, &[&b.2[0]]).is_empty(), "nothing written since");
        assert!(counted(C::TakeAloneOne) > one);

        for (pool, plain, textures) in [a, b] {
            drop(textures);
            crate::watch::tests::free(pool);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(plain as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// mac (`VICTORY_METAL_DETILE_FAST=1`, from macbox-gdk 68188b2): a look's
    /// work is weighed by the bytes to read (the pages written of a texture
    /// uploaded before, all of a first upload or of memory with no write
    /// watch), and by the texels without the switch.
    #[test]
    fn a_looks_work_is_weighed_by_the_bytes_to_read_with_detile_fast() {
        let tex = bare_texture();
        let work = |tracked: bool, tried: bool, copy: Vec<(usize, usize)>| DirtyWork { tex: tex.clone(), tracked, tried, copy, zero: Vec::new(), sum: 0 };
        let page = crate::watch::PAGE;
        let again = work(true, true, vec![(0, page), (3 * page, 5 * page)]);
        assert_eq!(detile_weight(&again, false), 16, "4x4 texels");
        assert_eq!(detile_weight(&again, true), 3 * page as u64, "the pages written");
        assert_eq!(detile_weight(&work(true, true, Vec::new()), true), 4096, "never nothing");
        // A first upload and memory with no write watch: the texture's bytes (none known here).
        assert_eq!(detile_weight(&work(true, false, vec![(0, page)]), true), tex.est_bytes.max(4096));
        assert_eq!(detile_weight(&work(false, true, vec![(0, page)]), true), tex.est_bytes.max(4096));
    }

    /// mac (from macbox-gdk 68188b2): a texture is in the map of its memory's
    /// 64 KiB page and no other, is found there again, and is forgotten there
    /// with the textures of other memory left.
    #[test]
    fn a_texture_is_kept_in_the_map_of_its_memory_alone() {
        let name = "a_texture_is_kept_in_the_map_of_its_memory_alone";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        }
        let (_, desc) = crate::resource::texture_memory(crate::resource::test_texture(64, 64, 28, 0)).expect("desc");
        // SAFETY: a fresh allocation of ours (64 KiB pages next to each other).
        let at = unsafe { VirtualAlloc(std::ptr::null(), 2 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let (a, b) = (at, at + (1 << 16));
        assert!(!std::ptr::eq(texture_shard(a), texture_shard(b)), "pages next to each other share a map");
        assert!(std::ptr::eq(texture_shard(a), texture_shard(a + 0xfff0)), "one page, two maps");
        assert!(std::ptr::eq(texture_shard(a), texture_shard(a + (TEXTURE_SHARDS << 16))));
        let (ta, tb) = (texture_of(a, &desc).expect("a texture"), texture_of(b, &desc).expect("a texture"));
        assert!(!Arc::ptr_eq(&ta, &tb));
        assert!(Arc::ptr_eq(&texture_of(a, &desc).expect("a texture"), &ta), "made again");
        // The maps that hold `t`.
        let held = |t: &Arc<MetalTexture>| -> Vec<usize> {
            (0..TEXTURE_SHARDS)
                .filter(|&i| {
                    let map = TEXTURES[i].read().unwrap_or_else(|e| e.into_inner());
                    map.as_ref().is_some_and(|m| m.values().any(|x| Arc::ptr_eq(x, t)))
                })
                .collect()
        };
        let index = |memory: usize| (memory >> 16) & (TEXTURE_SHARDS - 1);
        assert_eq!(held(&ta), [index(a)]);
        assert_eq!(held(&tb), [index(b)]);
        forget_at(a as u64);
        assert!(held(&ta).is_empty(), "not forgotten");
        assert_eq!(held(&tb), [index(b)], "the other memory's texture went with it");
        let again = texture_of(a, &desc).expect("a texture");
        assert!(!Arc::ptr_eq(&again, &ta), "the forgotten texture was found");
        assert_eq!(held(&again), [index(a)]);
        // The look for cold textures goes through every map (nothing is cold or over the marks here).
        evict_unused(crate::frame::current());
        assert_eq!((held(&again), held(&tb)), (vec![index(a)], vec![index(b)]));
        forget_at(a as u64);
        forget_at(b as u64);
        assert!(held(&again).is_empty() && held(&tb).is_empty());
        drop((ta, tb, again));
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// mac (`VICTORY_METAL_DETILE_FAST=1`, from macbox-gdk f69e6ff, 5fc4f60):
    /// a texture that leaves out its finest level is write-watched over the
    /// levels it has: the title's write to the level left out is no look,
    /// where without the switch it is one that uploads nothing. A written
    /// page whose bytes did not change plans nothing, a page of zeros among
    /// them found so without a hash, and a changed page is uploaded as
    /// without the switch.
    #[test]
    fn with_detile_fast_only_the_levels_a_texture_has_are_watched_and_a_clean_look_plans_nothing() {
        let name = "with_detile_fast_only_the_levels_a_texture_has_are_watched_and_a_clean_look_plans_nothing";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        }
        use crate::metal::streaming::{C, Switch, counted, test_set};
        const RGBA8_UNORM: u32 = 28;
        let (_, mut desc) = crate::resource::texture_memory(crate::resource::test_texture(1024, 1024, RGBA8_UNORM, 1)).expect("desc");
        desc.mip_levels = 6;
        let size = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.size as usize;
        let page = crate::watch::PAGE;
        // A texture in a pool of its own (write-watched, as the title's), one level left out.
        let made = |fast: bool| -> (usize, Arc<MetalTexture>) {
            let pool = crate::watch::tests::pool(size.div_ceil(page));
            // SAFETY: the pool, which nothing guards yet.
            let bytes = unsafe { std::slice::from_raw_parts_mut(pool as *mut u8, size) };
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
            }
            let _switch = test_set(Switch::DetileFast, fast);
            TEST_DROP.with(|c| c.set(1));
            let t = make(pool, &desc, 0, None).expect("a texture in the pool");
            TEST_DROP.with(|c| c.set(0));
            assert_eq!(t.drop, 1, "no level left out");
            (pool, Arc::new(t))
        };
        // The uploads recorded for `work` (not submitted).
        let detiled = |work: DirtyWork| -> usize {
            let mut cmds = Vec::new();
            let mut batch = StagingBatch::default();
            work.tex.detile_dirty(&work, &mut cmds, &mut batch);
            drop(batch.finish());
            cmds.len()
        };
        let write = |at: usize, value: u8| {
            // SAFETY: inside a pool; a guarded page faults, and the handler opens it.
            unsafe { (at as *mut u8).write_volatile(value) }
        };

        let on = test_set(Switch::DetileFast, true);
        let (pool, t) = made(true);
        let (start, len) = t.watched;
        let levels: Vec<(usize, usize)> = (1..t.mips as usize).map(|mip| t.spans[mip]).collect();
        let (lo, hi) = (levels.iter().map(|s| s.0).min().expect("levels"), levels.iter().map(|s| s.1).max().expect("levels"));
        assert_eq!((start, len), (pool + lo, hi - lo), "watched: the levels it has");
        assert!(len < size, "all of it is watched");
        // A page of level 0 that holds nothing of the levels it has, and a page wholly in level 1.
        let (zero_lo, zero_hi) = t.spans[0];
        let left_out = (pool + zero_lo).div_ceil(page) * page;
        assert!(left_out + page <= pool + zero_hi && (left_out + page <= start || left_out >= start + len), "no such page");
        let (one_lo, one_hi) = t.spans[1];
        let kept = (pool + one_lo).div_ceil(page) * page;
        assert!(kept + 2 * page <= pool + one_hi, "level 1 holds no two whole pages");
        // The second of them all zeros from the start.
        // SAFETY: inside the pool, which nothing guards yet.
        unsafe { std::slice::from_raw_parts_mut((kept + page) as *mut u8, page) }.fill(0);

        let first = t.take_dirty(1).expect("the first look");
        assert!(first.tracked && !first.tried);
        assert!(first.copy.iter().all(|&(a, b)| a >= start && b <= start + len), "pages that are not watched were taken: {:?}", first.copy);
        assert!(detiled(first) > 0, "nothing uploaded at the first look");
        assert!(t.take_dirty(2).is_none(), "nothing was written");
        // The title writes the level left out: not seen.
        write(left_out + 8, 0x5a);
        assert!(t.take_dirty(3).is_none(), "a write to the level left out was taken");
        // It writes what is there already, into a page of data and into the page of zeros.
        // SAFETY: inside the pool.
        let there = unsafe { ((kept + 16) as *const u8).read_volatile() };
        write(kept + 16, there);
        write(kept + page + 16, 0);
        let (zeros, clean) = (counted(C::ZeroPages), counted(C::CleanLooks));
        let same = t.take_dirty(4).expect("the pages written are taken");
        assert!(same.tried && !same.copy.is_empty());
        assert_eq!(detiled(same), 0, "the same bytes were uploaded again");
        assert!(counted(C::CleanLooks) > clean, "the look planned its uploads");
        assert!(counted(C::ZeroPages) > zeros, "the page of zeros was hashed");
        // It writes other bytes into both: uploaded.
        write(kept + 16, there ^ 0x80);
        write(kept + page + 16, 0x5b);
        let clean = counted(C::CleanLooks);
        let changed = t.take_dirty(5).expect("the pages written are taken");
        assert!(detiled(changed) > 0, "changed pages were not uploaded");
        assert_eq!(counted(C::CleanLooks), clean, "a look with changed pages counted as clean");
        assert!(t.take_dirty(6).is_none(), "nothing was written since");
        drop(on);

        // Without the switch: all of the memory is watched, and the write to the level left
        // out is a look, which uploads nothing; the same bytes written again upload nothing,
        // and nothing is counted.
        let _off = test_set(Switch::DetileFast, false);
        let (pool_off, u) = made(false);
        assert_eq!(u.watched, (pool_off, size));
        let first = u.take_dirty(1).expect("the first look");
        assert!(detiled(first) > 0);
        write(pool_off + (left_out - pool) + 8, 0x5a);
        let seen = u.take_dirty(2).expect("without the switch a write to the level left out is taken");
        let (zeros, clean) = (counted(C::ZeroPages), counted(C::CleanLooks));
        assert_eq!(detiled(seen), 0, "a level left out was uploaded");
        let kept_off = pool_off + (kept - pool);
        // SAFETY: inside the pool.
        let there = unsafe { ((kept_off + 16) as *const u8).read_volatile() };
        write(kept_off + 16, there);
        let same = u.take_dirty(3).expect("the page written is taken");
        assert_eq!(detiled(same), 0, "the same bytes were uploaded again");
        assert_eq!((counted(C::ZeroPages), counted(C::CleanLooks)), (zeros, clean), "counted without the switch");

        drop((t, u));
        crate::watch::tests::free(pool);
        crate::watch::tests::free(pool_off);
    }

    #[test]
    fn bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails() {
        let name = "bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        };
        // BC7_UNORM (98), BC1_UNORM (71), BC3_UNORM (77) including non-power-of-two and 1x1/2x2 mips.
        for &(dxgi, width, height, mips) in &[(98u32, 32u64, 32u32, 6u16), (71, 20, 12, 5), (77, 16, 16, 5)] {
            let res = crate::resource::test_texture(width, height, dxgi, 0);
            let (_, mut desc) = crate::resource::texture_memory(res).expect("test texture desc");
            desc.mip_levels = mips;
            let layout = crate::resource::texture_layout(&desc).expect("BC layout").planes[0].layout.clone();
            let len = (layout.size as usize).next_multiple_of(1 << 16);
            // SAFETY: a fresh allocation of ours.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!mem.is_null());
            // Fill with non-zero pattern so every mip uploads.
            // SAFETY: inside `mem`.
            unsafe {
                let s = std::slice::from_raw_parts_mut(mem, layout.size as usize);
                for (i, b) in s.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
                }
            }
            let tex = make(mem as usize, &desc, 0, None).expect("Metal BC texture");
            let mut stream = Stream::default();
            let before_fail = TEST_DETILE_FAILS.load(Ordering::Relaxed);
            let before_ok = TEST_UPLOADS.load(Ordering::Relaxed);
            let staging = tex.refresh(1, &mut stream);
            assert!(staging.is_some(), "dxgi={dxgi} {width}x{height} mips={mips} should produce staging");
            assert_eq!(TEST_DETILE_FAILS.load(Ordering::Relaxed), before_fail, "dxgi={dxgi} had detile failures");
            assert!(TEST_UPLOADS.load(Ordering::Relaxed) > before_ok, "dxgi={dxgi} should record upload");
            let errors_before = m.errors();
            let serial = m.submit(&mut stream).expect("submit BC upload");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "BC upload timed out");
            assert_eq!(m.errors(), errors_before, "Metal rejected BC upload for dxgi={dxgi}");
            drop(staging);
            drop(tex);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
        }
    }

    /// `VICTORY_METAL_RT_LAZY_USAGE`: a colour render target is made without
    /// shader write and pixel format views; a view in its own format does
    /// not promote it, an unordered use does, once, keeping its texels and
    /// handing its views and its place in `TEXTURES` to the promoted
    /// texture; a view in another layout promotes another; the next
    /// submission rewrites the slots first.
    #[test]
    fn a_lazy_render_target_is_promoted_once_with_its_texels_and_views() {
        let name = "a_lazy_render_target_is_promoted_once_with_its_texels_and_views";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let alloc = || {
            // SAFETY: a fresh allocation of ours (left to the process: the textures keep its address).
            let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            assert!(!at.is_null());
            at as usize
        };
        // R8G8B8A8_UNORM, 64x64, a render target.
        let (_, mut desc) = crate::resource::texture_memory(crate::resource::test_texture(64, 64, 28, 0)).expect("desc");
        desc.flags = RENDER_TARGET;
        let (mem, mem2) = (alloc(), alloc());
        TEST_LAZY.with(|c| c.set(true));
        let t = texture_of(mem, &desc).expect("target");
        let t2 = texture_of(mem2, &desc).expect("target");
        TEST_LAZY.with(|c| c.set(false));
        assert!(t.lazy.is_some(), "not made lazily");
        assert_eq!(t.usage & (2 | 0x10), 0, "made with shader write or pixel format views");
        let same: ViewKey = (t.format, kind::TWO_ARRAY, 0, 1, 0, 1, 0);
        let old_view = t.view(same).expect("a view in its own format");
        assert!(t.promoted().is_none(), "a view in its own format promoted it");
        let mut s = Stream::default();
        let clear = super::super::stream::Attachment { texture: t.handle, load: 1, ..Default::default() };
        s.pass(&[(clear, [0.25, 0.5, 0.75, 1.0])], None, None, (64, 64), 1, 1);
        s.end_pass();
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the clear timed out");
        note_unordered(&t);
        let n = t.promoted().expect("an unordered use did not promote it");
        assert_eq!(n.usage & (2 | 0x10), 2 | 0x10, "promoted without both flags");
        assert!(n.lazy.is_none());
        assert!(Arc::ptr_eq(&texture_of(mem, &desc).expect("target"), &n), "TEXTURES still has the old texture");
        note_unordered(&n);
        assert!(n.promoted().is_none(), "promoted twice");
        let new_view = t.view(same).expect("view");
        assert_ne!(new_view.handle, old_view.handle, "the old texture's view");
        assert_eq!(new_view.handle, n.view(same).expect("view").handle, "not the promoted texture's view");
        assert!(repoints_waiting());
        let out = alloc();
        let w = m.wrap(out as *const u8, 1 << 16).expect("wrap");
        let mut s = Stream::default();
        s.download(n.handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
        let serial = m.submit(&mut s).expect("submit");
        assert!(!repoints_waiting(), "the submission did not rewrite the slots first");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the download timed out");
        // SAFETY: the GPU is done with it.
        let texels = unsafe { std::slice::from_raw_parts(out as *const u8, 64 * 64 * 4) };
        for px in texels.chunks(4) {
            assert!(px[0].abs_diff(64) <= 1 && px[1].abs_diff(128) <= 1 && px[2].abs_diff(191) <= 1 && px[3] == 255, "texels lost: {px:?}");
        }
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        // A view in another layout promotes the other one.
        assert!(t2.view((mtl::R32_UINT, kind::TWO, 0, 1, 0, 1, 0)).is_some());
        assert!(t2.promoted().is_some(), "a view in another layout did not promote it");
        m.release(w.handle);
    }

    /// mac (`VICTORY_METAL_DIRECT_READ=1`, from macbox-gdk 60c3ac4): title
    /// memory is read in place only where one wrap holds all of the bytes
    /// asked for. A run that leaves its wrap, memory no wrap holds, and a
    /// look with no wraps go through the kernel, which gives zeros for memory
    /// that is not there, where a read of our own would fault.
    #[test]
    fn title_memory_is_read_in_place_only_where_a_wrap_holds_all_of_it() {
        let wraps = [(0x1_0000, 0x3_0000), (0x5_0000, 0x6_0000)];
        for (lo, hi) in [(0x1_0000, 0x3_0000), (0x1_fff0, 0x2_0010), (0x5_0000, 0x5_0001), (0x5_ffff, 0x6_0000)] {
            assert!(covered(&wraps, lo, hi), "{lo:#x}..{hi:#x} lies in a wrap");
        }
        // Begins before a wrap, runs past one, lies in the gap, crosses the gap, lies after the
        // last and before the first, and nothing at all.
        for (lo, hi) in [(0xffff, 0x1_0010), (0x2_fff0, 0x3_0001), (0x3_0000, 0x4_0000), (0x2_ffff, 0x5_0001), (0x6_0000, 0x6_0001), (0, 1), (0x2_0000, 0x2_0000)] {
            assert!(!covered(&wraps, lo, hi), "{lo:#x}..{hi:#x} is not in one wrap");
        }
        assert!(!covered(&[], 0, 1));

        let page = crate::watch::PAGE;
        // Two pages reserved, the first there (and held by a wrap); the second is not.
        // SAFETY: a fresh reservation of ours, and its first page committed.
        let at = unsafe {
            let at = VirtualAlloc(std::ptr::null(), 2 * page, MEM_RESERVE, PAGE_READWRITE);
            assert!(!at.is_null() && !VirtualAlloc(at, page, MEM_COMMIT, PAGE_READWRITE).is_null());
            at as usize
        };
        let noise = |i: usize| ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
        // SAFETY: the committed page.
        let first = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, page) };
        for (i, b) in first.iter_mut().enumerate() {
            *b = noise(i);
        }
        let wraps = [(at, at + page)];
        let mut reads = Reads::default();
        let mut dst = vec![0xeeu8; 2 * page];
        // Inside the wrap: in place.
        copy_title_bytes(dst.as_mut_ptr(), at + 16, 4096, Some(&wraps), &mut reads);
        assert_eq!((reads.direct, reads.kernel), ((1, 4096), (0, 0)));
        assert!(dst[..4096].iter().enumerate().all(|(i, &b)| b == noise(i + 16)));
        // Past the wrap's end: through the kernel, which copies what is there and gives zeros
        // for the rest.
        dst.fill(0xee);
        copy_title_bytes(dst.as_mut_ptr(), at + page - 32, 64, Some(&wraps), &mut reads);
        assert_eq!((reads.direct.0, reads.kernel), (1, (1, 64)), "read in place past its wrap's end");
        assert!(dst[..32].iter().enumerate().all(|(i, &b)| b == noise(page - 32 + i)), "what is there");
        assert!(dst[32..64].iter().all(|&b| b == 0), "zeros for what is not");
        // No wrap over it (a texture outside every reservation), and a look with no wraps.
        copy_title_bytes(dst.as_mut_ptr(), at, 256, Some(&[]), &mut reads);
        copy_title_bytes(dst.as_mut_ptr(), at, 256, None, &mut reads);
        assert_eq!((reads.direct.0, reads.kernel.0), (1, 3));
        assert!(dst[..256].iter().enumerate().all(|(i, &b)| b == noise(i)));

        // A page hashed where it is and from its copy: the same hash; a page that is not
        // there hashes as zeros.
        let own = hash_bytes(first);
        let mut hits = 0;
        assert_eq!(hash_title_page(at, page, &wraps, 0, false, &mut hits, &mut reads), own);
        assert_eq!((reads.direct.0, reads.kernel.0), (2, 3), "not hashed in place");
        assert_eq!(hash_title_page(at, page, &[], 0, false, &mut hits, &mut reads), own);
        assert_eq!(hash_title_page(at + page, page, &wraps, 0, false, &mut hits, &mut reads), 1, "a page that is not there");
        assert_eq!((reads.direct.0, reads.kernel.0), (2, 5), "a page outside the wrap hashed in place");

        // A span's read: inside the wrap in place; across its end through the kernel.
        let mut tiled = vec![0xeeu8; 2 * page];
        read_span(&mut tiled, at, 256, 512, &BTreeSet::new(), Some(&wraps), &mut reads);
        assert_eq!((reads.direct.0, reads.kernel.0), (3, 5));
        assert!(tiled[256..512].iter().enumerate().all(|(i, &b)| b == noise(256 + i)));
        read_span(&mut tiled, at, 0, 2 * page, &BTreeSet::new(), Some(&wraps), &mut reads);
        assert_eq!((reads.direct.0, reads.kernel.0), (3, 6), "a span past its wrap's end read in place");
        assert!(tiled[..page].iter().enumerate().all(|(i, &b)| b == noise(i)) && tiled[page..].iter().all(|&b| b == 0));

        // Counted for the frame's line when the look's reads go.
        use crate::metal::streaming::{C, counted};
        let before = (counted(C::DirectReads), counted(C::KernelReads));
        drop(reads);
        assert!(counted(C::DirectReads) >= before.0 + 3 && counted(C::KernelReads) >= before.1 + 6);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// mac (`VICTORY_METAL_DIRECT_READ=1`, from macbox-gdk 60c3ac4, 68188b2,
    /// 9344fd0, 960466e): a texture inside a direct-mapped reservation whose
    /// memory a wrap holds is read in place by the second phase, first upload
    /// and written page alike, and its uploads and hashes are those of the
    /// same texture read through the kernel. Once the wrap is gone (the view
    /// unmapped) it is read through the kernel again, the switch still on.
    #[test]
    fn with_direct_read_a_wrapped_texture_in_a_reservation_uploads_what_the_kernels_copy_uploads() {
        let name = "with_direct_read_a_wrapped_texture_in_a_reservation_uploads_what_the_kernels_copy_uploads";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        }
        use crate::metal::streaming::{C, Switch, counted, test_set};
        const RGBA8_UNORM: u32 = 28;
        let (_, mut desc) = crate::resource::texture_memory(crate::resource::test_texture(256, 256, RGBA8_UNORM, 1)).expect("desc");
        desc.mip_levels = 3;
        let size = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.size as usize;
        let page = crate::watch::PAGE;
        let pool_len = size.next_multiple_of(page);
        // The same bytes in two pools (write-watched, as the title's), a texture in each.
        let made = || -> (usize, Arc<MetalTexture>) {
            let pool = crate::watch::tests::pool(pool_len / page);
            // SAFETY: the pool, which nothing guards yet.
            let bytes = unsafe { std::slice::from_raw_parts_mut(pool as *mut u8, size) };
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
            }
            (pool, Arc::new(make(pool, &desc, 0, None).expect("a texture in the pool")))
        };
        let (pool_a, a) = made();
        let (pool_b, b) = made();
        // The first pool is a reservation, and one wrap holds it (a mapped view's).
        crate::watch::metal_physical_reserved(pool_a, pool_len);
        super::super::memory::wrap(pool_a, pool_len);
        assert_eq!(super::super::memory::wrapped_spans_batch(&[(pool_a, pool_a + size)]), [vec![(pool_a, pool_a + size)]], "not wrapped");
        // A look at both in frame `frame`: the first through `detile_bucket` with the switch
        // on, the second with it off; their uploads (level, slice, origin, size, row, bytes).
        type Uploads = Vec<(u32, u32, [u32; 3], [u32; 3], u64, u64)>;
        let look = |frame: u64| -> Option<(Uploads, Uploads)> {
            let (wa, wb) = (a.take_dirty(frame), b.take_dirty(frame));
            assert_eq!(wa.is_some(), wb.is_some(), "one of the two has nothing to look at");
            let (wa, wb) = (wa?, wb?);
            let uploads = |work: &DirtyWork, direct: bool| -> Uploads {
                let _switch = test_set(Switch::DirectRead, direct);
                let mut cmds = Vec::new();
                let mut batch = StagingBatch::default();
                detile_bucket(&[work], &mut cmds, &mut batch);
                drop(batch.finish());
                cmds.iter().map(|c| (c.mip, c.slice, c.origin, c.size, c.row, c.image)).collect()
            };
            Some((uploads(&wa, true), uploads(&wb, false)))
        };
        let hashes = |t: &MetalTexture| {
            let st = t.state.lock().unwrap_or_else(|e| e.into_inner());
            (st.hashes.clone(), st.page_hashes.clone())
        };
        let write = |offset: usize, value: u8| {
            for pool in [pool_a, pool_b] {
                // SAFETY: inside a pool; a guarded page faults, and the handler opens it.
                unsafe { ((pool + offset) as *mut u8).write_volatile(value) };
            }
        };
        let counts = || (counted(C::DirectReads), counted(C::KernelReads));

        let before = counts();
        let (ua, ub) = look(1).expect("the first look");
        assert!(!ua.is_empty(), "nothing uploaded at the first look");
        assert_eq!(ua, ub, "the first upload read in place, and through the kernel");
        assert_eq!(hashes(&a), hashes(&b));
        let first = counts();
        assert!(first.0 > before.0, "nothing was read in place");
        assert!(first.1 > before.1, "the other texture is read through the kernel");
        assert!(look(2).is_none(), "nothing was written");

        // The title writes a page of each: hashed in place, and uploaded the same.
        write(4 * 64 + 5, 0x5a);
        let (ua, ub) = look(3).expect("the written page is taken");
        assert!(!ua.is_empty(), "the written page was not uploaded");
        assert_eq!(ua, ub, "a written page read in place, and through the kernel");
        assert_eq!(hashes(&a), hashes(&b));
        let second = counts();
        assert!(second.0 > first.0, "the written page was not read in place");

        // The wrap goes: through the kernel, with the switch on still.
        super::super::memory::unwrap(pool_a, pool_len);
        write(4 * 64 + 6, 0x5b);
        let (ua, ub) = look(4).expect("the written page is taken");
        assert_eq!(ua, ub, "read through the kernel both ways");
        assert_eq!(hashes(&a), hashes(&b));
        let third = counts();
        assert_eq!(third.0, second.0, "memory no wrap holds was read in place");
        assert!(third.1 > second.1);

        crate::watch::metal_physical_released(pool_a);
        drop((a, b));
        crate::watch::tests::free(pool_a);
        crate::watch::tests::free(pool_b);
    }

    /// mac (`VICTORY_METAL_VIEWED_FAST=1`, from macbox-gdk 9344fd0): an
    /// entry's kept bit is asked alone, and is forgotten when its texture is
    /// found no longer passable: never uploaded or waiting for a finer mip,
    /// with a tracker that has no bit, or with another tracker.
    #[test]
    fn a_viewed_entrys_kept_bit_is_asked_alone_and_forgotten_when_its_texture_is_not_passable() {
        let e = ViewedEntry::new(bare_texture());
        assert_eq!(e.kept_clean(|_| true), None, "a bit kept from the start");
        e.keep(true, 7);
        let asked = std::cell::Cell::new(u32::MAX);
        assert_eq!(e.kept_clean(|bit| { asked.set(bit); true }), Some(true));
        assert_eq!(asked.get(), 7, "another bit asked");
        assert_eq!(e.kept_clean(|_| false), Some(false), "written: not passed over");
        assert_eq!(e.kept_clean(|_| true), Some(true), "kept until its texture is read");
        // Its texture read and found waiting for a finer mip (or never uploaded): forgotten.
        e.keep(false, 7);
        assert_eq!(e.kept_clean(|_| true), None, "the kept bit of a texture that is not passable");
        // A tracker with no bit (memory it tracks in part): none kept.
        e.keep(true, 7);
        e.keep(true, u32::MAX);
        assert_eq!(e.kept_clean(|_| true), None);
        // Another tracker's bit takes the kept one's place.
        e.keep(true, 7);
        e.keep(true, 9);
        assert_eq!(e.kept_clean(|bit| bit == 9), Some(true));
    }

    /// mac (`VICTORY_METAL_VIEWED_FAST=1`, from macbox-gdk 9344fd0, c6b97b8):
    /// between two walks that take entries out, the entries with a clean kept
    /// bit are passed over, a write to a texture's memory brings it back, and
    /// a texture waiting for a finer mip loses its kept bit at the next walk
    /// that reads it. A texture no slot views keeps its place and its tracker
    /// for `DETACH_AGE` frames (taken out at once without the switch, and
    /// when only the list still holds it), and the trackers of those taken
    /// out are dropped `DETACHES_A_FRAME` a frame.
    #[test]
    fn with_viewed_fast_clean_entries_are_passed_over_and_detaches_are_paced() {
        use crate::metal::streaming::{C, counted};
        let page = crate::watch::PAGE;
        let pool = crate::watch::tests::pool(3);
        // A texture (no Metal object behind it) with a tracker of `[at, at + page)`, its pages
        // taken, uploaded before, a slot viewing it.
        let tracked = |at: usize| -> Arc<MetalTexture> {
            let t = bare_texture();
            let tracker = crate::watch::track(at, page, true).expect("pool memory is tracked");
            assert!(!tracker.take(at, at + page).is_empty() && tracker.clean());
            t.tracked_bit.store(tracker.bit().expect("a tracker of whole pages has a bit"), Ordering::Relaxed);
            *t.tracked.lock().unwrap_or_else(|e| e.into_inner()) = Some(tracker);
            t.tracked_state.store(1, Ordering::Release);
            t.tried.store(true, Ordering::Relaxed);
            t.live_slots.store(1, Ordering::Relaxed);
            t
        };
        let take = |t: &MetalTexture, at: usize| {
            let g = t.tracked.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!g.as_ref().expect("a tracker").take(at, at + page).is_empty(), "nothing was written");
        };
        // SAFETY: inside the pool; a guarded page faults, and the handler opens it.
        let write = |at: usize| unsafe { (at as *mut u8).write_volatile(0x5a) };
        let textures = [tracked(pool), tracked(pool + page), tracked(pool + 2 * page)];
        let mut viewed: Vec<ViewedEntry> = textures.iter().cloned().map(ViewedEntry::new).collect();
        let (mut out, mut detach) = (Vec::new(), Vec::new());
        let frame = 1000;

        // The walk that takes entries out reads every texture, and keeps the bits.
        scan_all(&mut viewed, frame, true, &mut out, &mut detach);
        assert!(out.is_empty() && detach.is_empty() && viewed.len() == 3, "clean textures looked at or taken out");
        assert!(viewed.iter().all(|e| e.kept_clean(|_| true) == Some(true)), "bits not kept");
        // Between two of them every entry is passed over.
        let passed = counted(C::ViewedPassed);
        scan_kept(&viewed, &mut out);
        assert!(out.is_empty());
        assert!(counted(C::ViewedPassed) >= passed + 3, "not counted as passed over");
        // The title writes the second texture's memory: looked at, until its pages are taken.
        write(pool + page + 8);
        scan_kept(&viewed, &mut out);
        assert!(out.len() == 1 && Arc::ptr_eq(&out[0], &textures[1]), "the written texture is not the one looked at");
        take(&textures[1], pool + page);
        out.clear();
        scan_kept(&viewed, &mut out);
        assert!(out.is_empty(), "looked at again with its pages taken");

        // A finer mip waits for the first texture: its kept bit still passes it over (the
        // look takes it from the queue of first uploads instead), and the walk that reads
        // every texture looks at it and forgets the bit.
        textures[0].needs_mip_upload.store(true, Ordering::Release);
        scan_kept(&viewed, &mut out);
        assert!(out.is_empty());
        scan_all(&mut viewed, frame + 1, true, &mut out, &mut detach);
        assert!(out.len() == 1 && Arc::ptr_eq(&out[0], &textures[0]));
        let entry = |t: &Arc<MetalTexture>, viewed: &[ViewedEntry]| viewed.iter().position(|e| Arc::ptr_eq(&e.tex, t)).expect("listed");
        assert_eq!(viewed[entry(&textures[0], &viewed)].kept_clean(|_| true), None, "the kept bit of a texture waiting for a mip");
        out.clear();
        scan_kept(&viewed, &mut out);
        assert!(out.len() == 1 && Arc::ptr_eq(&out[0], &textures[0]), "passed over while a finer mip waits");
        // The mip uploaded: read once more, its bit kept again, then passed over.
        textures[0].needs_mip_upload.store(false, Ordering::Release);
        out.clear();
        scan_kept(&viewed, &mut out);
        scan_kept(&viewed, &mut out);
        assert!(out.is_empty());
        assert_eq!(viewed[entry(&textures[0], &viewed)].kept_clean(|_| true), Some(true));

        // No slot views the third texture: it keeps its place and its tracker, and is not
        // looked at though the title writes it.
        textures[2].live_slots.store(0, Ordering::Relaxed);
        textures[2].last_used.store(frame, Ordering::Relaxed);
        write(pool + 2 * page + 8);
        scan_kept(&viewed, &mut out);
        scan_all(&mut viewed, frame + DETACH_AGE - 1, true, &mut out, &mut detach);
        assert!(out.is_empty() && detach.is_empty() && viewed.len() == 3, "taken out or looked at within its hold");
        // A slot views it again within the hold: what the title wrote meanwhile is seen.
        textures[2].live_slots.store(1, Ordering::Relaxed);
        scan_kept(&viewed, &mut out);
        assert!(out.len() == 1 && Arc::ptr_eq(&out[0], &textures[2]), "a write while no slot viewed it was lost");
        take(&textures[2], pool + 2 * page);
        out.clear();
        // No slot again, and the hold passes: taken out, its tracker to be dropped.
        textures[2].live_slots.store(0, Ordering::Relaxed);
        textures[2].last_used.store(frame, Ordering::Relaxed);
        scan_all(&mut viewed, frame + DETACH_AGE, true, &mut out, &mut detach);
        assert!(viewed.len() == 2 && detach.len() == 1 && Arc::ptr_eq(&detach[0], &textures[2]));
        assert_eq!(detach_paced(std::mem::take(&mut detach)), (1, 1));
        assert_eq!(textures[2].tracked_state.load(Ordering::Relaxed), 0, "still tracked");
        assert!(textures[2].tracked.lock().unwrap_or_else(|e| e.into_inner()).is_none());

        // A texture only the list still holds goes at the next such walk, though it was
        // used a moment ago.
        let lone = bare_texture();
        lone.last_used.store(frame + DETACH_AGE, Ordering::Relaxed);
        viewed.push(ViewedEntry::new(lone));
        scan_all(&mut viewed, frame + DETACH_AGE + 1, true, &mut out, &mut detach);
        assert!(viewed.len() == 2 && detach.is_empty(), "kept with nothing else holding it");
        // Without the switch a texture no slot views goes at once.
        textures[1].live_slots.store(0, Ordering::Relaxed);
        textures[1].last_used.store(frame + DETACH_AGE + 2, Ordering::Relaxed);
        scan_all(&mut viewed, frame + DETACH_AGE + 2, false, &mut out, &mut detach);
        assert!(viewed.len() == 1 && detach.len() == 1 && Arc::ptr_eq(&detach[0], &textures[1]) && out.is_empty());
        detach.pop().expect("one").detach_tracked();

        // Forty trackers to drop: the frame's share now, the rest at the next look.
        let many: Vec<Arc<MetalTexture>> = (0..DETACHES_A_FRAME + 8).map(|_| tracked(pool + page)).collect();
        assert_eq!(detach_paced(many), (DETACHES_A_FRAME + 8, DETACHES_A_FRAME));
        assert_eq!(PENDING_DETACH.lock().unwrap_or_else(|e| e.into_inner()).len(), 8);
        assert_eq!(detach_paced(Vec::new()), (0, 8));
        assert!(PENDING_DETACH.lock().unwrap_or_else(|e| e.into_inner()).is_empty());

        drop(viewed);
        textures[0].detach_tracked();
        drop(textures);
        crate::watch::tests::free(pool);
    }

    /// mac (`VICTORY_METAL_VIEWED_FAST=1`): a texture uploaded before whose
    /// entry keeps a clean bit, and for which a finer mip then waits, is
    /// looked at by the frame's look all the same: taken from the queue of
    /// first uploads, which the look gives up otherwise.
    #[test]
    fn with_viewed_fast_a_finer_mip_is_uploaded_though_the_kept_bit_is_clean() {
        let name = "with_viewed_fast_a_finer_mip_is_uploaded_though_the_kept_bit_is_clean";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        }
        use crate::metal::streaming::{Switch, test_set};
        let _on = test_set(Switch::ViewedFast, true);
        let (_, mut desc) = crate::resource::texture_memory(crate::resource::test_texture(64, 64, 28, 1)).expect("desc");
        desc.mip_levels = 3;
        let size = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.size as usize;
        let page = crate::watch::PAGE;
        let pool = crate::watch::tests::pool(size.div_ceil(page));
        // SAFETY: the pool, which nothing guards yet.
        let bytes = unsafe { std::slice::from_raw_parts_mut(pool as *mut u8, size) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
        }
        let t = Arc::new(make(pool, &desc, 0, None).expect("a texture in the pool"));
        let kept = || {
            let viewed = VIEWED.read().unwrap_or_else(|e| e.into_inner());
            viewed.iter().find(|e| Arc::ptr_eq(&e.tex, &t)).map(|e| e.kept_clean(|_| true))
        };
        let hash_of = |sub: usize| t.state.lock().unwrap_or_else(|e| e.into_inner()).hashes.get(sub).copied().unwrap_or(0);
        // Frames far past the last walk that took entries out, whichever test made it.
        let frame = VIEWED_SWEPT.load(Ordering::Relaxed) + 1000;
        let mut stream = Stream::default();
        // A view of level 1 and coarser, a slot: uploaded at the frame's look without level 0.
        note_viewed_mip(&t, 1);
        add_slot(&t);
        let first = refresh_viewed_as(frame, &mut stream, false);
        assert!(t.tried.load(Ordering::Relaxed) && hash_of(1) != 0 && hash_of(0) == 0, "levels 1 and 2 alone uploaded");
        // The next look reads it once more and keeps its bit.
        let second = refresh_viewed_as(frame + 1, &mut stream, false);
        assert_eq!(kept(), Some(Some(true)), "no clean bit kept");
        // A view of level 0: the bit is clean still, and the look uploads the level.
        note_viewed_mip(&t, 0);
        assert!(t.needs_mip_upload.load(Ordering::Acquire) && has_untried());
        let third = refresh_viewed_as(frame + 2, &mut stream, false);
        assert!(!third.is_empty() && hash_of(0) != 0, "the finer mip was passed over with its kept bit");
        assert!(!t.needs_mip_upload.load(Ordering::Acquire));

        // No slot views it: taken out at the next walk that takes entries out, its tracker
        // dropped in its turn.
        remove_slot(&t);
        t.last_used.store(0, Ordering::Relaxed);
        drop(refresh_viewed_as(frame + 2 + SWEEP_FRAMES, &mut stream, false));
        assert_eq!(kept(), None, "still listed");
        assert_eq!(t.tracked_state.load(Ordering::Relaxed), 0, "its tracker was not taken from it");
        assert!(t.tracked.lock().unwrap_or_else(|e| e.into_inner()).is_none());
        // (Other tests' textures may wait too: all dropped before the pool goes.)
        while !PENDING_DETACH.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
            detach_paced(Vec::new());
        }
        drop((first, second, third));
        drop(t);
        crate::watch::tests::free(pool);
    }
}
