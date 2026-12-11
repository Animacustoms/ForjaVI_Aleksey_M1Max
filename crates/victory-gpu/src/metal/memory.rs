//! mac: title memory as Metal buffers, with no copy (`VICTORY_GPU=metal`).
//!
//! Each committed range of GPU-visible title memory is wrapped once as a
//! shared, untracked Metal buffer over the same pages
//! (`newBufferWithBytesNoCopy`), and stays resident. Metal refuses a wrap
//! over pages that are not committed (Wine maps them with no access), so a
//! wrap covers one commit: the title's `XMemVirtualAlloc` commits, our own
//! allocations the GPU reads, and mapped physical-page views. A wrap goes
//! before its memory is released or unmapped.
//!
//! The GPU address of title address `va` is its wrap's GPU address plus its
//! offset there ([`translate`]); a range that runs past its wrap's end has
//! no single GPU address, and is counted ([`crossings`]). Shaders that read
//! memory at addresses they compute find its wrap through the page table
//! (`super::pages`), which wraps enter as they come and go.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

use super::Handle;

/// One wrapped range.
#[derive(Debug)]
pub(crate) struct Wrap {
    pub(crate) len: usize,
    pub(crate) handle: Handle,
    /// Byte offset of this wrap's start within `handle` (0 for standalone
    /// wraps, non-zero for mapped views backed by a physical-section buffer).
    pub(crate) base_offset: usize,
    pub(crate) gpu: u64,
    /// Its id in the page tables (none: they had no room).
    pub(crate) id: Option<u32>,
    /// Unique wrap instance id (used by `descriptor::metal::USES` and `TYPED`
    /// so unmapping one mapped view of a shared section invalidates only that
    /// view's heap slots and typed views).
    pub(crate) wrap_id: u64,
    /// True if this wrap owns `handle` and must bury it on unwrap; false for
    /// views/virtual spans sharing a `PhysicalHeap` backing buffer.
    pub(crate) owned: bool,
    /// True once `translate` or `span` handed out this wrap to GPU work.
    pub(crate) touched: AtomicBool,
}

/// Monotonic unique id for every wrap and span instance.
static NEXT_WRAP_ID: AtomicU64 = AtomicU64::new(1);

fn next_wrap_id() -> u64 {
    NEXT_WRAP_ID.fetch_add(1, Ordering::Relaxed)
}

/// mac (from macbox-gdk f69e6ff; `VICTORY_METAL_WRAP_DIR=1`, off by default,
/// `super::streaming`): the directory's pages are 64 KiB, as the title's
/// physical pages and Wine's allocations are, in chunks of 1,024 (64 MiB of
/// addresses) made when a wrap first reaches into them.
const DIR_PAGE_SHIFT: usize = 16;
const DIR_CHUNK_SHIFT: usize = 10;
const DIR_CHUNK_PAGES: usize = 1 << DIR_CHUNK_SHIFT;
/// Chunks the directory may hold (64 KiB each: 64 MiB in all, for wraps in
/// 64 GiB of addresses). Wraps scattered over more than that would cost more
/// memory than the lookups are worth: the directory is given up for the run,
/// and the tree is walked as without the switch.
const DIR_CHUNKS_MOST: usize = if cfg!(test) { 16 } else { 1024 };

/// What [`WrapsTable::holding`] gives of a wrap: its start and what a
/// [`Place`] in it is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    start: usize,
    len: usize,
    handle: Handle,
    base_offset: usize,
    gpu: u64,
    id: Option<u32>,
    wrap_id: u64,
}

impl Held {
    fn of(start: usize, w: &Wrap) -> Self {
        Self { start, len: w.len, handle: w.handle, base_offset: w.base_offset, gpu: w.gpu, id: w.id, wrap_id: w.wrap_id }
    }

    const NONE: Self = Self { start: 0, len: 0, handle: 0, base_offset: 0, gpu: 0, id: None, wrap_id: 0 };
}

/// One page of the directory: no wrap reaches into it, one does (`held`,
/// a copy of what a lookup needs of it: nothing of a wrap in the table
/// changes but `touched`), or more than one (wraps smaller than a page: the
/// tree says which).
struct DirSlot {
    wraps: DirWraps,
    /// Whether a lookup through this page marked the wrap as handed out
    /// (`Wrap::touched`): the tree is walked for that once a page.
    touched: AtomicBool,
    held: Held,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DirWraps {
    None,
    One,
    Many,
}

struct DirChunk {
    /// Pages a wrap reaches into: the chunk goes with its last.
    live: u32,
    slots: Box<[DirSlot]>,
}

impl DirChunk {
    fn new() -> Self {
        let slots = (0..DIR_CHUNK_PAGES)
            .map(|_| DirSlot { wraps: DirWraps::None, touched: AtomicBool::new(false), held: Held::NONE })
            .collect();
        Self { live: 0, slots }
    }
}

/// A chunk number's hash: the numbers are few and near each other, so one
/// multiplication spreads them (the default hasher costs more than the tree
/// walk the directory saves).
#[derive(Clone, Copy, Default)]
struct ChunkHash(u64);

impl std::hash::Hasher for ChunkHash {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn write_usize(&mut self, n: usize) {
        self.0 = (n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

type Dir = std::collections::HashMap<usize, DirChunk, std::hash::BuildHasherDefault<ChunkHash>>;

/// The wraps by their start, and with `VICTORY_METAL_WRAP_DIR=1` the
/// directory of the pages they reach into, kept with them under one lock
/// ([`WRAPS`]). Read as the tree it holds; changed only through
/// [`WrapsTable::insert`] and [`WrapsTable::remove`], which keep the
/// directory.
struct WrapsTable {
    map: BTreeMap<usize, Wrap>,
    /// None without the switch (and before the first wrap).
    dir: Option<Dir>,
    /// The directory was given up ([`DIR_CHUNKS_MOST`]).
    given_up: bool,
}

impl std::ops::Deref for WrapsTable {
    type Target = BTreeMap<usize, Wrap>;

    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

impl WrapsTable {
    const fn new() -> Self {
        Self { map: BTreeMap::new(), dir: None, given_up: false }
    }

    /// Adds wrap `w` at `at`. Wraps do not overlap: the callers remove what
    /// overlaps it first.
    fn insert(&mut self, at: usize, w: Wrap) {
        if self.dir.is_none() && !self.given_up && super::streaming::on(super::streaming::Switch::WrapDir) {
            // With the wraps there are already (none in a run: the switch is read once).
            self.dir = Some(Dir::default());
            let wraps: Vec<Held> = self.map.iter().map(|(&start, w)| Held::of(start, w)).collect();
            for held in wraps {
                self.entered(held);
            }
        }
        if let Some(old) = self.map.remove(&at) {
            self.left(at, old.len);
        }
        let held = Held::of(at, &w);
        self.map.insert(at, w);
        self.entered(held);
    }

    /// Removes the wrap that starts at `start`.
    fn remove(&mut self, start: &usize) -> Option<Wrap> {
        let w = self.map.remove(start)?;
        self.left(*start, w.len);
        Some(w)
    }

    /// The directory's pages `[start, start + len)` reaches into, by chunk:
    /// the chunk's number and its first and last page there.
    fn chunks(start: usize, len: usize) -> impl Iterator<Item = (usize, usize, usize)> {
        let (first, last) = (start >> DIR_PAGE_SHIFT, start.saturating_add(len.max(1) - 1) >> DIR_PAGE_SHIFT);
        (first >> DIR_CHUNK_SHIFT..=last >> DIR_CHUNK_SHIFT).map(move |chunk| {
            let (lo, hi) = (chunk << DIR_CHUNK_SHIFT, (chunk << DIR_CHUNK_SHIFT) + DIR_CHUNK_PAGES - 1);
            (chunk, first.max(lo), last.min(hi))
        })
    }

    /// The wrap `held`, now in the tree, enters the directory.
    fn entered(&mut self, held: Held) {
        let Some(dir) = self.dir.as_mut() else { return };
        if held.len == 0 {
            return;
        }
        for (number, first, last) in Self::chunks(held.start, held.len) {
            if dir.len() >= DIR_CHUNKS_MOST && !dir.contains_key(&number) {
                tracing::warn!(
                    chunks = dir.len(),
                    wraps = self.map.len(),
                    "metal: the wraps' page directory is given up for this run (VICTORY_METAL_WRAP_DIR): the wraps are \
                     scattered over more 64 MiB chunks of addresses than it may hold; they are found through the tree"
                );
                self.dir = None;
                self.given_up = true;
                return;
            }
            let chunk = dir.entry(number).or_insert_with(DirChunk::new);
            for page in first..=last {
                let slot = &mut chunk.slots[page & (DIR_CHUNK_PAGES - 1)];
                match slot.wraps {
                    DirWraps::None => {
                        *slot = DirSlot { wraps: DirWraps::One, touched: AtomicBool::new(false), held };
                        chunk.live += 1;
                    }
                    _ => slot.wraps = DirWraps::Many,
                }
            }
        }
    }

    /// The wrap of `len` bytes at `start`, no longer in the tree, leaves the
    /// directory: a page it shared is looked up in the tree again.
    fn left(&mut self, start: usize, len: usize) {
        let Some(dir) = self.dir.as_mut() else { return };
        if len == 0 {
            return;
        }
        for (number, first, last) in Self::chunks(start, len) {
            let Some(chunk) = dir.get_mut(&number) else { continue };
            for page in first..=last {
                let slot = &mut chunk.slots[page & (DIR_CHUNK_PAGES - 1)];
                let empty = match slot.wraps {
                    DirWraps::None => false,
                    DirWraps::One => slot.held.start == start,
                    DirWraps::Many => {
                        // Wraps do not overlap: back from the page's end, the first that
                        // ends before the page ends the ones reaching into it.
                        let (lo, hi) = (page << DIR_PAGE_SHIFT, (page + 1) << DIR_PAGE_SHIFT);
                        let mut rest = self.map.range(..hi).rev().take_while(|&(&s, w)| s + w.len > lo);
                        match (rest.next(), rest.next()) {
                            (None, _) => true,
                            (Some((&s, w)), None) => {
                                let touched = AtomicBool::new(w.touched.load(Ordering::Acquire));
                                *slot = DirSlot { wraps: DirWraps::One, touched, held: Held::of(s, w) };
                                false
                            }
                            _ => false,
                        }
                    }
                };
                if empty {
                    *slot = DirSlot { wraps: DirWraps::None, touched: AtomicBool::new(false), held: Held::NONE };
                    chunk.live = chunk.live.saturating_sub(1);
                }
            }
            if chunk.live == 0 {
                dir.remove(&number);
            }
        }
    }

    /// The wrap holding `va`; marked as handed out to GPU work with `touch`.
    fn holding(&self, va: usize, touch: bool) -> Option<Held> {
        use super::streaming::{self, C};
        if let Some(dir) = &self.dir {
            let page = va >> DIR_PAGE_SHIFT;
            let slot = dir.get(&(page >> DIR_CHUNK_SHIFT)).map(|chunk| &chunk.slots[page & (DIR_CHUNK_PAGES - 1)]);
            match slot.map_or(DirWraps::None, |s| s.wraps) {
                DirWraps::None => return None,
                DirWraps::One => {
                    let slot = slot?;
                    let held = slot.held;
                    if va < held.start || va - held.start >= held.len {
                        return None;
                    }
                    if touch && !slot.touched.load(Ordering::Relaxed) {
                        if let Some(w) = self.map.get(&held.start)
                            && !w.touched.load(Ordering::Relaxed)
                        {
                            w.touched.store(true, Ordering::Release);
                        }
                        slot.touched.store(true, Ordering::Release);
                    }
                    streaming::tick(C::WrapDir);
                    return Some(held);
                }
                DirWraps::Many => {}
            }
        }
        let (&start, w) = self.map.range(..=va).next_back()?;
        if va - start >= w.len {
            return None;
        }
        if touch && !w.touched.load(Ordering::Relaxed) {
            w.touched.store(true, Ordering::Release);
        }
        streaming::tick(C::WrapTree);
        Some(Held::of(start, w))
    }

    /// The length of the wrap that starts at `at`, if one does.
    fn starts(&self, at: usize) -> Option<usize> {
        if let Some(dir) = &self.dir {
            let page = at >> DIR_PAGE_SHIFT;
            let slot = dir.get(&(page >> DIR_CHUNK_SHIFT)).map(|chunk| &chunk.slots[page & (DIR_CHUNK_PAGES - 1)]);
            match slot.map_or(DirWraps::None, |s| s.wraps) {
                DirWraps::None => return None,
                DirWraps::One => return slot.filter(|s| s.held.start == at).map(|s| s.held.len),
                DirWraps::Many => {}
            }
        }
        self.map.get(&at).map(|w| w.len)
    }
}

/// Wraps by their start.
static WRAPS: RwLock<WrapsTable> = RwLock::new(WrapsTable::new());
/// mac (`VICTORY_METAL_WRAP_CACHE=1`): counts the calls that released a wrap
/// or a span ([`remove_in`], under `BUILDING`'s write lock), so that a
/// thread's kept cache of wraps knows that none went since it was filled.
static UNMAP_EPOCH: AtomicU64 = AtomicU64::new(1);
/// Ranges asked for that ran past their wrap, and lookups that found none.
static CROSSINGS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Bytes wrapped now, wraps Metal refused, and wrap-addition epoch (for
/// descriptor heaps to retry forgotten slots only after new memory arrives).
static WRAPPED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static WRAP_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Incremented whenever any touched wrap or span is removed/replaced, or a new
/// wrap lands immediately adjacent to a touched wrap (so an existing segment's
/// resolved addresses or root-view spans could change).
static MOVE_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Incremented each time a new wrap is added.
pub(crate) fn wrap_epoch() -> u64 {
    WRAP_EPOCH.load(Ordering::Acquire)
}

/// Epoch bumped only when an active mapping/span could change out from under a
/// recorded segment (letting `queue::pump` skip `stream.resolved` otherwise).
pub(crate) fn move_epoch() -> u64 {
    MOVE_EPOCH.load(Ordering::Acquire)
}

/// Where `va` is: its wrap's handle, its offset in that buffer (`offset`), its
/// offset from the wrap's start (`wrap_offset`, matching `pages::Table` pairs),
/// its GPU address, and the bytes left in the wrap from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub(crate) handle: Handle,
    pub(crate) offset: u64,
    pub(crate) wrap_offset: u64,
    pub(crate) gpu: u64,
    pub(crate) left: usize,
    /// The wrap's page-table id (`super::pages`).
    pub(crate) id: Option<u32>,
    /// Unique instance id of the wrap or span that produced this place.
    pub(crate) wrap_id: u64,
}

fn find(table: &WrapsTable, va: usize) -> Option<Place> {
    let w = table.holding(va, true)?;
    let offset = va - w.start;
    Some(Place {
        handle: w.handle,
        offset: (w.base_offset + offset) as u64,
        wrap_offset: offset as u64,
        gpu: w.gpu + offset as u64,
        left: w.len - offset,
        id: w.id,
        wrap_id: w.wrap_id,
    })
}

/// Where title address `va` (`len` bytes from it) is now, for a recorded
/// command submitted again (`stream::Stream::resolved`): its buffer, the
/// offset in it, the GPU address, and its page-table id; memory no wrap
/// holds, our scratch. Pins the wrap if called inside [`collecting`].
pub(crate) fn resolve(va: u64, len: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate(va, len) {
        Some(p) => {
            if (p.left as u64) < len {
                note_short(va, len, p.left as u64);
            }
            (p.handle, p.offset, p.wrap_offset, p.gpu, p.id)
        }
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// mac, with `VICTORY_METAL_ERROR_DETAIL=1` (log only): a recorded command
/// names `len` bytes of title memory at `va` (a draw's vertex or index
/// buffer, a copy's range, an indirect command's arguments) and the buffer
/// that holds `va` ends `left` bytes on: the GPU reads or writes the rest
/// past that buffer's end, where nothing checks (a vertex fetch, an index
/// fetch and the indirect clamp take no length), which is one way to a GPU
/// address fault. The first 16 are logged, then every 4096th, with a count.
fn note_short(va: u64, len: u64, left: u64) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("VICTORY_METAL_ERROR_DETAIL").is_ok_and(|v| v.trim() == "1")) {
        return;
    }
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let n = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_multiple_of(4096) {
        tracing::warn!(
            va = format_args!("{va:#x}"),
            len,
            left,
            n,
            frame = crate::frame::current(),
            "metal: a command's title memory range runs past the end of the buffer holding its start"
        );
    }
}

/// Resolves a root SRV/UAV read through a heap pair slot (`ROOT_SRV_VIEW` /
/// `ROOT_UAV_VIEW` / `ROOT_VIEW_OFFSET`), spanning contiguous mapped wraps so
/// shaders reading past a single 64 KiB physical-page view stay in bounds.
pub(crate) fn resolve_root_view(va: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate_root_view(va) {
        Some(p) => (p.handle, p.offset, p.wrap_offset, p.gpu, p.id),
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// Translates `va` for a root SRV/UAV bound through a descriptor-heap pair:
/// if adjacent mapped wraps continue past `va`'s wrap (e.g. 64 KiB XMem
/// physical-page views of a larger vertex/compute buffer), spans the
/// contiguous mapped run (up to the enclosing title buffer or a 16–32 MiB
/// aligned window, stopping at any unmapped gap) and ensures the span has a
/// heap pair slot (`Place::id`).
pub(crate) fn translate_root_view(va: u64) -> Option<Place> {
    const CHUNK: u64 = 16 << 20;
    const MAX_BUF: u64 = 32 << 20;
    let buf = crate::shadow::buffer_holding(va, 1);
    let (lo_limit, hi_limit) = match buf {
        Some((start, len)) if len <= MAX_BUF => (start as usize, start.saturating_add(len) as usize),
        Some((start, len)) => {
            let end = start.saturating_add(len);
            let lo = (va & !(CHUNK - 1)).max(start);
            let hi = lo.saturating_add(2 * CHUNK).min(end);
            (lo as usize, hi as usize)
        }
        None => {
            let lo = va & !(CHUNK - 1);
            (lo as usize, lo.saturating_add(2 * CHUNK) as usize)
        }
    };
    let va_u = va as usize;
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(Held { start: first, len: first_len, .. }) = map.holding(va_u, false) else {
        MISSES.fetch_add(1, Ordering::Relaxed);
        super::streaming::tick(super::streaming::C::WrapMiss);
        note_miss();
        return None;
    };
    let first_end = first + first_len;
    // Fast path: this single wrap already reaches `hi_limit`, or no adjacent
    // wrap follows it. Use its existing wrap + page-table pair directly.
    let found = if first_end >= hi_limit || map.starts(first_end).is_none() {
        find(&map, va_u)
    } else {
        // Fast path for multi-wrap root views: if an existing span with a pair
        // id already covers `va` and reaches `hi_limit` (or ends at a gap),
        // use it directly without walking hundreds of 64 KiB wraps.
        let fast_span = {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
            let lowest = va_u.saturating_sub(max_len);
            spans
                .range((lowest, 0)..=(va_u, usize::MAX))
                .rev()
                .find(|&(&(s, l), w)| {
                    s + l > va_u && w.id.is_some() && (s + l >= hi_limit || map.starts(s + l).is_none())
                })
                .map(|(&(s, _), w)| {
                    let offset = va_u - s;
                    Place {
                        handle: w.handle,
                        offset: (w.base_offset + offset) as u64,
                        wrap_offset: offset as u64,
                        gpu: w.gpu + offset as u64,
                        left: w.len - offset,
                        id: w.id,
                        wrap_id: w.wrap_id,
                    }
                })
        };
        if let Some(p) = fast_span {
            Some(p)
        } else {
            // Walk forward over contiguous mapped wraps up to `hi_limit`, stopping
            // cleanly at the first unmapped gap rather than failing.
            let mut run_end = first_end;
            while run_end < hi_limit {
                let Some(next_len) = map.starts(run_end) else { break };
                run_end += next_len;
            }
            span_for_root_view(&map, va_u, first, run_end, lo_limit).or_else(|| find(&map, va_u))
        }
    };
    if let Some(p) = found {
        collect(p.handle);
    }
    found
}

/// Finds or builds a span covering `[va, run_end)` with an allocated heap pair
/// id, extending backward to contiguous wraps down to `lo_limit` so all root
/// views in the same chunk share one span. Under `WRAPS`' read lock (`map`).
fn span_for_root_view(map: &BTreeMap<usize, Wrap>, va: usize, first: usize, run_end: usize, lo_limit: usize) -> Option<Place> {
    let place_of = |start: usize, w: &Wrap| {
        let offset = va - start;
        Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        }
    };
    let find_key = |spans: &BTreeMap<(usize, usize), Wrap>, end: usize| -> Option<(usize, usize)> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if end.saturating_sub(va) > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end).map(|(&k, _)| k)
    };
    // Read fast path: existing span already covers `[va, run_end)`.
    let need_pair_upgrade = {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, run_end) {
            let w = &spans[&key];
            if w.id.is_some() {
                return Some(place_of(key.0, w));
            }
            true
        } else {
            false
        }
    };
    if need_pair_upgrade {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, run_end) {
            let w = spans.get_mut(&key).unwrap();
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            return Some(place_of(key.0, w));
        }
    }
    // Extend backward to contiguous wraps down to `lo_limit` so nearby meshes
    // share one span.
    let mut run_start = first;
    while run_start > lo_limit {
        let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
        if prev_start + prev.len != run_start || prev_start < lo_limit {
            break;
        }
        run_start = prev_start;
    }
    let first_wrap = map.get(&run_start)?;
    if !first_wrap.touched.load(Ordering::Relaxed) {
        first_wrap.touched.store(true, Ordering::Release);
    }
    let (first_handle, first_base, first_gpu) = (first_wrap.handle, first_wrap.base_offset, first_wrap.gpu);
    let mut same_section = true;
    let mut next_base = first_base + first_wrap.len;
    let mut cur = run_start + first_wrap.len;
    while cur < run_end {
        let Some(next) = map.get(&cur) else { break };
        if !next.touched.load(Ordering::Relaxed) {
            next.touched.store(true, Ordering::Release);
        }
        if next.handle != first_handle || next.base_offset != next_base {
            same_section = false;
        }
        next_base = next.base_offset + next.len;
        cur += next.len;
    }
    let run_len = cur - run_start;
    if cur <= va {
        return None;
    }
    let (mut wrap, new_handle) = if same_section {
        (
            Wrap {
                len: run_len,
                handle: first_handle,
                base_offset: first_base,
                gpu: first_gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: false,
                touched: AtomicBool::new(true),
            },
            None,
        )
    } else {
        let m = super::metal()?;
        let made = wrap_writable(m, run_start, run_len)?;
        (
            Wrap {
                len: run_len,
                handle: made.handle,
                base_offset: 0,
                gpu: made.gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: true,
                touched: AtomicBool::new(true),
            },
            Some((m, made.handle)),
        )
    };
    let existing = {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, cur) {
            let w = spans.get_mut(&key).unwrap();
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            Some(place_of(key.0, w))
        } else if let Some(w) = spans.get_mut(&(run_start, run_len)) {
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            Some(place_of(run_start, w))
        } else {
            wrap.id = super::pages::add_pair(wrap.gpu, run_len as u64);
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
            let p = place_of(run_start, &wrap);
            spans.insert((run_start, run_len), wrap);
            return Some(p);
        }
    };
    if let Some((m, handle)) = new_handle {
        m.release(handle);
    }
    existing
}

/// Spans: one wrap over a run of adjacent wraps, made for ranges that cross
/// wraps (the title's GPU heaps are physical pages the runtime maps one
/// 64 KiB view at a time, each its own wrap, so a buffer there spans many;
/// Metal takes one wrap over adjacent mapped views). Keyed by `(start, len)`
/// so a longer span from the same start never orphans a shorter one;
/// released with the first of their wraps that goes. Changed under `WRAPS`'
/// lock.
static SPANS: RwLock<BTreeMap<(usize, usize), Wrap>> = RwLock::new(BTreeMap::new());
/// The longest span made: one starting further below an address cannot hold it.
static SPAN_MAX: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Default)]
struct CachedWrap {
    start: u64,
    end: u64,
    base_offset: u64,
    base_gpu: u64,
    handle: Handle,
    id: Option<u32>,
    wrap_id: u64,
}

impl CachedWrap {
    /// The place of `[va, end_need)` if this wrap holds all of it.
    #[inline]
    fn place(&self, va: u64, end_need: u64) -> Option<Place> {
        (self.end != 0 && va >= self.start && end_need <= self.end).then(|| {
            let d = va - self.start;
            Place {
                handle: self.handle,
                offset: self.base_offset + d,
                wrap_offset: d,
                gpu: self.base_gpu + d,
                left: (self.end - va) as usize,
                id: self.id,
                wrap_id: self.wrap_id,
            }
        })
    }
}

/// mac (from macbox-gdk f69e6ff; `VICTORY_METAL_WRAP_CACHE=1`, off by
/// default, `super::streaming`): sets of a thread's kept cache, by the 64 KiB
/// page of the address looked up, two wraps each.
const WRAP_CACHE_SETS: usize = 256;

/// A wrap of the kept cache and the generation it was found in.
#[derive(Clone, Copy, Default)]
struct KeptWrap {
    stamp: u64,
    wrap: CachedWrap,
}

/// A thread's kept cache: the wrap found last and [`WRAP_CACHE_SETS`] sets
/// of two, the one found later first. An entry counts while its stamp is the
/// cache's, which changes when a wrap or span went since the cache was last
/// entered ([`UNMAP_EPOCH`]) or the frame is another: wraps only come
/// meanwhile, and one that comes changes no place in another.
struct KeptWraps {
    stamp: u64,
    epoch: u64,
    frame: u64,
    last: KeptWrap,
    sets: Box<[[KeptWrap; 2]]>,
}

impl KeptWraps {
    fn new() -> Self {
        Self {
            stamp: 0,
            epoch: 0,
            frame: u64::MAX,
            last: KeptWrap::default(),
            sets: vec![[KeptWrap::default(); 2]; WRAP_CACHE_SETS].into_boxed_slice(),
        }
    }

    /// Before a thread's lookups: what it holds counts on if no wrap went
    /// and the frame is the same.
    fn enter(&mut self, epoch: u64, frame: u64) {
        if self.stamp == 0 || self.epoch != epoch || self.frame != frame {
            (self.epoch, self.frame) = (epoch, frame);
            self.stamp += 1;
        }
    }

    fn find(&mut self, va: u64, end_need: u64) -> Option<Place> {
        let stamp = self.stamp;
        let of = |e: &KeptWrap| if e.stamp == stamp { e.wrap.place(va, end_need) } else { None };
        if let Some(p) = of(&self.last) {
            return Some(p);
        }
        let set = &mut self.sets[(va >> 16) as usize & (WRAP_CACHE_SETS - 1)];
        if let Some(p) = of(&set[0]) {
            self.last = set[0];
            return Some(p);
        }
        if let Some(p) = of(&set[1]) {
            set.swap(0, 1);
            self.last = set[0];
            return Some(p);
        }
        None
    }

    /// Keeps `wrap`, found for address `va`.
    fn keep(&mut self, va: u64, wrap: CachedWrap) {
        let entry = KeptWrap { stamp: self.stamp, wrap };
        let set = &mut self.sets[(va >> 16) as usize & (WRAP_CACHE_SETS - 1)];
        if !(set[0].stamp == entry.stamp && set[0].wrap.start == wrap.start) {
            set[1] = set[0];
        }
        set[0] = entry;
        self.last = entry;
    }
}

struct WrapCache {
    active: u32,
    next: usize,
    entries: [CachedWrap; 8],
    /// `VICTORY_METAL_WRAP_CACHE=1`: the kept cache, in place of `entries`.
    kept: Option<Box<KeptWraps>>,
}

impl WrapCache {
    const fn new() -> Self {
        Self {
            active: 0,
            next: 0,
            entries: [CachedWrap {
                start: 0,
                end: 0,
                base_offset: 0,
                base_gpu: 0,
                handle: 0,
                id: None,
                wrap_id: 0,
            }; 8],
            kept: None,
        }
    }
}

thread_local! {
    static WRAP_CACHE: std::cell::RefCell<WrapCache> = const { std::cell::RefCell::new(WrapCache::new()) };
}

/// Scoped guard activating the thread-local 8-entry wrap translation cache.
/// Caller MUST hold `BUILDING.read()` for the entire lifetime of this guard
/// (drop this guard before dropping `BUILDING.read()`).
pub(crate) struct WrapCacheGuard;

impl WrapCacheGuard {
    pub(crate) fn enter() -> Self {
        // mac (`VICTORY_METAL_WRAP_CACHE=1`): the kept cache in place of the
        // eight entries. The caller holds `BUILDING`'s read lock, so no wrap
        // goes between this look at `UNMAP_EPOCH` and the guard's end.
        let kept = super::streaming::on(super::streaming::Switch::WrapCache);
        WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if c.active == 0 {
                if kept {
                    let (epoch, frame) = (UNMAP_EPOCH.load(Ordering::Acquire), crate::frame::current());
                    c.kept.get_or_insert_with(|| Box::new(KeptWraps::new())).enter(epoch, frame);
                } else {
                    c.kept = None;
                    c.next = 0;
                    for e in &mut c.entries {
                        e.end = 0;
                    }
                }
            }
            c.active += 1;
        });
        Self
    }
}

impl Drop for WrapCacheGuard {
    fn drop(&mut self) {
        let ended = WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            c.active = c.active.saturating_sub(1);
            if c.active == 0 {
                for e in &mut c.entries {
                    e.end = 0;
                }
            }
            c.active == 0
        });
        if ended {
            // mac: this thread's lookups, for the frame line (`super::streaming`).
            super::streaming::flush();
        }
    }
}

/// The place of `va`, if it is in a wrap; `len` bytes from it lie in one
/// wrap, or in a span made over the run of adjacent wraps holding them
/// (else counted in [`crossings`], and the place in the first wrap given).
/// When called inside [`collecting`], pins the returned wrap while holding
/// `WRAPS`' read lock so a concurrent `unwrap` cannot bury it first.
pub(crate) fn translate(va: u64, len: u64) -> Option<Place> {
    translate_checked(va, len).map(|(p, _)| p)
}

/// Like [`translate`], also reporting whether the returned `Place` is a single
/// contiguous wrap (safe to range-cache for smaller sub-ranges while
/// `move_epoch` is unchanged) rather than a multi-wrap span.
pub(crate) fn translate_checked(va: u64, len: u64) -> Option<(Place, bool)> {
    if va == 0 {
        MISSES.fetch_add(1, Ordering::Relaxed);
        note_miss();
        return None;
    }
    if let Some(hit) = WRAP_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.active == 0 {
            return None;
        }
        let end_need = va.checked_add(len.max(1))?;
        if let Some(kept) = c.kept.as_mut() {
            return kept.find(va, end_need);
        }
        c.entries.iter().find_map(|e| e.place(va, end_need))
    }) {
        super::streaming::tick(super::streaming::C::WrapCached);
        collect(hit.handle);
        return Some((hit, true));
    }
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let place = find(&map, va as usize);
    let mut is_single = true;
    let found = match place {
        Some(p) if (p.left as u64) < len => match span(&map, va as usize, len as usize) {
            Some(span) => {
                is_single = false;
                Some(span)
            }
            None => {
                CROSSINGS.fetch_add(1, Ordering::Relaxed);
                note_miss();
                place
            }
        },
        None => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            super::streaming::tick(super::streaming::C::WrapMiss);
            note_miss();
            None
        }
        other => other,
    };
    if let Some(p) = found {
        collect(p.handle);
        if is_single && (p.left as u64) >= len && p.wrap_offset <= va && p.wrap_offset <= p.offset && p.wrap_offset <= p.gpu {
            WRAP_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                if c.active > 0 {
                    let start = va - p.wrap_offset;
                    let end = va.saturating_add(p.left as u64);
                    let wrap = CachedWrap {
                        start,
                        end,
                        base_offset: p.offset - p.wrap_offset,
                        base_gpu: p.gpu - p.wrap_offset,
                        handle: p.handle,
                        id: p.id,
                        wrap_id: p.wrap_id,
                    };
                    if let Some(kept) = c.kept.as_mut() {
                        kept.keep(va, wrap);
                    } else {
                        let idx = c.next;
                        c.entries[idx] = wrap;
                        c.next = (idx + 1) & 7;
                    }
                }
            });
        }
    }
    found.map(|p| (p, is_single))
}

/// A span holding `[va, va + len)`: one made already, else one made now
/// over the run of adjacent wraps from the one holding `va` (`None` where a
/// gap breaks the run, or Metal refuses it). Under `WRAPS`' lock (`map`).
fn span(map: &BTreeMap<usize, Wrap>, va: usize, len: usize) -> Option<Place> {
    let end = va.checked_add(len)?;
    let find_span = |spans: &BTreeMap<(usize, usize), Wrap>| -> Option<Place> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if len > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        let (&(start, _), w) = spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end)?;
        let offset = va - start;
        Some(Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        })
    };
    {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = find_span(&spans) {
            return Some(p);
        }
    }
    // The run: wraps each starting where the last ended, up to `end`.
    let (&first, w) = map.range(..=va).next_back()?;
    if !w.touched.load(Ordering::Relaxed) {
        w.touched.store(true, Ordering::Release);
    }
    let first_handle = w.handle;
    let first_base = w.base_offset;
    let first_gpu = w.gpu;
    let mut same_section = true;
    let mut next_base = w.base_offset + w.len;
    let mut run_end = first + w.len;
    while run_end < end {
        match map.get(&run_end) {
            Some(next) => {
                if !next.touched.load(Ordering::Relaxed) {
                    next.touched.store(true, Ordering::Release);
                }
                if next.handle != first_handle || next.base_offset != next_base {
                    same_section = false;
                }
                next_base = next.base_offset + next.len;
                run_end += next.len;
            }
            None => return None,
        }
    }
    let run_len = run_end - first;
    // Fast path: all views in the run are consecutive slices of the same
    // physical-section MTLBuffer. Record a virtual span (zero Metal wrap, zero
    // residency churn) so unmapping any constituent view still invalidates
    // slots/typed views made from it.
    let (wrap, new_handle) = if same_section {
        (
            Wrap {
                len: run_len,
                handle: first_handle,
                base_offset: first_base,
                gpu: first_gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: false,
                touched: AtomicBool::new(true),
            },
            None,
        )
    } else {
        let m = super::metal()?;
        let made = wrap_writable(m, first, run_len)?;
        (
            Wrap {
                len: run_len,
                handle: made.handle,
                base_offset: 0,
                gpu: made.gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: true,
                touched: AtomicBool::new(true),
            },
            Some((m, made.handle)),
        )
    };
    let (w_handle, w_base, w_gpu, w_len, w_wrap_id) = (wrap.handle, wrap.base_offset, wrap.gpu, wrap.len, wrap.wrap_id);
    let existing = {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = find_span(&spans) {
            Some(p)
        } else if let Some(w) = spans.get(&(first, run_len)) {
            let offset = va - first;
            Some(Place {
                handle: w.handle,
                offset: (w.base_offset + offset) as u64,
                wrap_offset: offset as u64,
                gpu: w.gpu + offset as u64,
                left: w.len - offset,
                id: None,
                wrap_id: w.wrap_id,
            })
        } else {
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
            spans.insert((first, run_len), wrap);
            None
        }
    };
    if let Some(p) = existing {
        // Another thread raced and inserted a covering span first; nobody
        // has seen `made.handle` yet, so release it immediately.
        if let Some((m, handle)) = new_handle {
            m.release(handle);
        }
        return Some(p);
    }
    let offset = va - first;
    Some(Place {
        handle: w_handle,
        offset: (w_base + offset) as u64,
        wrap_offset: offset as u64,
        gpu: w_gpu + offset as u64,
        left: w_len - offset,
        id: None,
        wrap_id: w_wrap_id,
    })
}

/// Registers a mapped physical-page view `[at, at + len)` backed by slice
/// `base_offset..base_offset + len` of an already-resident shared Metal buffer
/// `handle` (`gpu` is the slice's GPU address). No `newBufferWithBytesNoCopy`
/// call and no residency-set mutation occur.
pub(crate) fn wrap_slice(at: usize, len: usize, handle: Handle, base_offset: usize, gpu: u64) {
    if super::metal().is_none() || len == 0 || handle == 0 {
        return;
    }
    loop {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if map
            .get(&at)
            .is_some_and(|w| w.len == len && w.handle == handle && w.base_offset == base_offset && w.gpu == gpu)
        {
            return;
        }
        let removed = remove_in(&mut map, at, len);
        if !removed.is_empty() {
            drop(map);
            drop(_building);
            finish_removed(removed);
            continue;
        }
        let adj_touched = map.range(..at).next_back().is_some_and(|(&s, w)| s + w.len == at && w.touched.load(Ordering::Acquire))
            || map.get(&at.saturating_add(len)).is_some_and(|w| w.touched.load(Ordering::Acquire));
        let id = super::pages::added(at as u64, len as u64, gpu);
        map.insert(
            at,
            Wrap {
                len,
                handle,
                base_offset,
                gpu,
                id,
                wrap_id: next_wrap_id(),
                owned: false,
                touched: AtomicBool::new(false),
            },
        );
        WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
        WRAP_EPOCH.fetch_add(1, Ordering::Release);
        if adj_touched {
            MOVE_EPOCH.fetch_add(1, Ordering::AcqRel);
        }
        drop(map);
        drop(_building);
        crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        return;
    }
}

/// Wraps `len` bytes of committed memory at `at` (page-aligned), unless a
/// wrap already starts there with that length. Ranges overlapping older
/// wraps replace them (the memory was released and committed again).
pub(crate) fn wrap(at: usize, len: usize) {
    let Some(m) = super::metal() else { return };
    if len == 0 {
        return;
    }
    loop {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if map.get(&at).is_some_and(|w| w.len == len) {
            return;
        }
        // Remove any overlapping wraps before waiting for the GPU so no new
        // submission or heap mirror can pick them up while we drain.
        let removed = remove_in(&mut map, at, len);
        if !removed.is_empty() {
            drop(map);
            drop(_building);
            finish_removed(removed);
            continue;
        }
        let wrapped = match wrap_writable(m, at, len) {
            Some(w) => {
                let adj_touched = map.range(..at).next_back().is_some_and(|(&s, prev)| s + prev.len == at && prev.touched.load(Ordering::Acquire))
                    || map.get(&at.saturating_add(len)).is_some_and(|next| next.touched.load(Ordering::Acquire));
                let id = super::pages::added(at as u64, len as u64, w.gpu);
                map.insert(
                    at,
                    Wrap {
                        len,
                        handle: w.handle,
                        base_offset: 0,
                        gpu: w.gpu,
                        id,
                        wrap_id: next_wrap_id(),
                        owned: true,
                        touched: AtomicBool::new(false),
                    },
                );
                WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
                WRAP_EPOCH.fetch_add(1, Ordering::Release);
                if adj_touched {
                    MOVE_EPOCH.fetch_add(1, Ordering::AcqRel);
                }
                true
            }
            None => {
                if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::warn!(at = format_args!("{at:#x}"), len, "metal: title memory could not be wrapped");
                }
                false
            }
        };
        drop(map);
        drop(_building);
        if wrapped {
            crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        }
        return;
    }
}

/// Releases every wrap that overlaps `[at, at + len)` (`len` 0: the wrap
/// starting at `at`). Before the memory is released or unmapped.
///
/// The GPU runs behind the title: work submitted before the title unmaps
/// memory may not have run yet, and it reaches the memory's physical pages
/// through the wrap, which the title may map elsewhere next for its own
/// data. So everything submitted runs first. On the D3D12 path such writes
/// land in copies of title memory instead.
/// Wraps `[at, at + len)` of title memory for the GPU with every page
/// temporarily writable so Metal maps the pages read-write in the GPU MMU
/// even when the write watch currently guards them read-only.
fn wrap_writable(m: &super::Metal, at: usize, len: usize) -> Option<super::Wrapped> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualProtect, VirtualQuery,
    };
    let end = at.saturating_add(len);
    let mut changed = Vec::new();
    let mut here = at;
    while here < end {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe { VirtualQuery(here as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let region_end = (info.BaseAddress as usize + info.RegionSize).min(end);
        if info.State == MEM_COMMIT && info.Protect != PAGE_READWRITE && info.Protect != PAGE_EXECUTE_READWRITE {
            let mut old = 0;
            // SAFETY: committed title memory, given its protection back below.
            if unsafe { VirtualProtect(here as *const _, region_end - here, PAGE_READWRITE, &mut old) } != 0 {
                changed.push((here, region_end - here, old));
            }
        }
        here = region_end.max(here + 1);
    }
    let made = m.wrap(at as *const u8, len);
    for (from, bytes, old) in changed {
        let mut was = 0;
        // SAFETY: as above.
        unsafe { VirtualProtect(from as *const _, bytes, old, &mut was) };
        // Any CPU write that landed while the page was temporarily read-write
        // did not fault into `watch`; mark trackers over the range dirty.
        crate::watch::notify_written(from, bytes);
    }
    made
}

/// Taken shared while a heap slot is built from title memory (the wrap
/// found, its texture buffer made or reused, the slot noted as made from
/// it: `descriptor::metal`), and exclusively before wraps are released, so
/// that a release cannot fall between those steps. One did: it left a slot
/// with a texture buffer whose buffer had left the residency set, and the
/// GPU faulted on it (deterministic per run, never alone in a test).
pub(crate) static BUILDING: RwLock<()> = RwLock::new(());

/// Metal objects over title memory that went (wraps, spans, their texture
/// buffers), with the frame they went in: lists the title recorded before
/// and submits after may still name them (copies, root views, vertex and
/// index buffers, indirect arguments take their GPU addresses when
/// recorded), so they are released only a few frames on, once the GPU has
/// run everything submitted by then.
static GRAVE: Mutex<VecDeque<(u64, Gone)>> = Mutex::new(VecDeque::new());

/// What [`GRAVE`] keeps: a Metal object, or memory of ours to free.
enum Gone {
    Object(super::Handle),
    Memory(usize),
}

/// Frames a gone object waits before its release.
const GRAVE_FRAMES: u64 = 4;

/// Releases `handle` once no list may still name it ([`GRAVE`]).
pub(crate) fn bury(handle: super::Handle) {
    // Named by a recorded segment or in-flight submission: released once none does.
    {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        if state.counts.contains_key(&handle) {
            state.buried.insert(handle);
            return;
        }
    }
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Object(handle)));
}

/// Releases a texture buffer view over title memory once no list may still name it.
pub(crate) fn bury_view(handle: super::Handle) {
    bury(handle);
}

/// Releases a wrap or span once no list may still name it.
fn bury_wrap(w: &Wrap) {
    bury(w.handle);
}

/// Frees memory of ours at `at` (a `VirtualAlloc`) once no list may still
/// read it, as [`bury`] releases objects.
pub(crate) fn bury_memory(at: *mut u8) {
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Memory(at as usize)));
}

/// Objects lists or in-flight submissions still name, under one lock so
/// `bury`, `Pins::drop` and `reap` cannot race between pin counts and the
/// buried set.
#[derive(Default)]
struct PinState {
    counts: std::collections::HashMap<super::Handle, u32>,
    buried: std::collections::HashSet<super::Handle>,
}

static PIN_STATE: Mutex<Option<PinState>> = Mutex::new(None);

/// The objects one recorded segment or in-flight submission names (wraps
/// and spans), each pinned once until dropped.
#[derive(Default)]
pub(crate) struct Pins {
    handles: std::collections::HashSet<super::Handle>,
    /// True if any `translate` / `translate_root_view` missed or crossed a gap
    /// during this `collecting` scope.
    pub(crate) had_miss: bool,
}

impl Pins {
    /// Merges pins already acquired in `other` into `self`, releasing
    /// duplicate pin counts.
    pub(crate) fn extend_from(&mut self, mut other: Pins) {
        self.had_miss |= other.had_miss;
        if other.handles.is_empty() {
            return;
        }
        let mut duplicates = Vec::new();
        for h in other.handles.drain() {
            if !self.handles.insert(h) {
                duplicates.push(h);
            }
        }
        if !duplicates.is_empty() {
            unpin_handles(duplicates);
        }
    }
}

fn unpin_handles(handles: impl IntoIterator<Item = super::Handle>) {
    let mut to_grave = Vec::new();
    {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        for h in handles {
            if let Some(n) = state.counts.get_mut(&h) {
                *n -= 1;
                if *n == 0 {
                    state.counts.remove(&h);
                    if state.buried.remove(&h) {
                        to_grave.push(h);
                    }
                }
            }
        }
    }
    if to_grave.is_empty() {
        return;
    }
    let frame = crate::frame::current();
    let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
    for h in to_grave {
        grave.push_back((frame, Gone::Object(h)));
    }
}

impl Drop for Pins {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            unpin_handles(self.handles.drain());
        }
    }
}

thread_local! {
    /// Wraps `translate` pinned while a list records or resolves (`collecting`).
    static SINK: std::cell::RefCell<Option<Pins>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f`, returning with its result the wraps and spans `translate`
/// found and pinned meanwhile on this thread.
pub(crate) fn collecting<R>(f: impl FnOnce() -> R) -> (R, Pins) {
    let mut pins = Pins::default();
    let r = collecting_into(&mut pins, f);
    (r, pins)
}

/// Runs `f`, pinning wraps and spans `translate` finds directly into `pins`
/// so handles already pinned by the current segment skip `PIN_STATE` entirely.
pub(crate) fn collecting_into<R>(pins: &mut Pins, f: impl FnOnce() -> R) -> R {
    struct Guard<'a> {
        dst: &'a mut Pins,
        outer: Option<Pins>,
    }
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            if let Some(p) = SINK.with(|s| std::mem::replace(&mut *s.borrow_mut(), self.outer.take())) {
                *self.dst = p;
            }
        }
    }
    let taken = std::mem::take(pins);
    let outer = SINK.with(|s| s.borrow_mut().replace(taken));
    let _guard = Guard { dst: pins, outer };
    f()
}

fn note_miss() {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            pins.had_miss = true;
        }
    });
}

fn collect(handle: super::Handle) {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut()
            && pins.handles.insert(handle)
        {
            let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
            let state = state.get_or_insert_with(PinState::default);
            *state.counts.entry(handle).or_default() += 1;
        }
    });
}

/// Each present's frame and the serial submitted by then, oldest first.
static PRESENTS: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

/// Page-table ids removed from unmapped wraps whose GPU work has not yet
/// completed: freed once their submission token has finished on the GPU so no
/// in-flight shader can read a reused pair slot.
static DEFERRED_IDS: Mutex<VecDeque<(u64, Vec<u32>)>> = Mutex::new(VecDeque::new());

fn drain_deferred_ids() {
    super::queue::advance_finished_tokens();
    let mut ready = Vec::new();
    {
        let mut q = DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|(token, _)| super::queue::token_finished(*token)) {
            if let Some((_, ids)) = q.pop_front() {
                ready.extend(ids);
            }
        }
    }
    if !ready.is_empty() {
        super::pages::free_ids(&ready);
    }
}

/// Once a frame: releases what went [`GRAVE_FRAMES`] frames or more before
/// a frame whose submitted work the GPU has run (it runs frames behind:
/// waiting for all of it to be done, the grave never emptied).
pub(crate) fn reap(frame: u64, last_serial: u64) {
    if frame.is_multiple_of(15) && frame > 0 {
        super::texture::evict_unused(frame);
    }
    let Some(m) = super::metal() else { return };
    let done = m.completed();
    drain_deferred_ids();
    // The newest present whose work has all run.
    let mut finished = None;
    {
        let mut presents = PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
        presents.push_back((frame, last_serial));
        while presents.front().is_some_and(|&(_, serial)| serial <= done) {
            finished = presents.pop_front().map(|(f, _)| f);
        }
    }
    let Some(finished) = finished else { return };
    let mut popped = Vec::new();
    {
        let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
        while grave.front().is_some_and(|&(at, _)| at + GRAVE_FRAMES <= finished) {
            if let Some((_, item)) = grave.pop_front() {
                popped.push(item);
            }
        }
    }
    if popped.is_empty() {
        return;
    }
    let mut objects = Vec::new();
    let mut memories = Vec::new();
    for item in popped {
        match item {
            Gone::Object(h) => objects.push(h),
            Gone::Memory(at) => memories.push(at),
        }
    }
    // Never release a handle that is still pinned; move it to `buried` so
    // it returns to the grave once its last pin drops.
    if !objects.is_empty() {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        objects.retain(|&h| {
            if state.counts.contains_key(&h) {
                state.buried.insert(h);
                false
            } else {
                true
            }
        });
    }
    for handle in objects {
        m.release(handle);
    }
    for at in memories {
        // SAFETY: memory of ours, no longer read.
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(at as *mut _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
    }
}

/// Waits for the GPU to finish the work submitted so far, however long it
/// takes: the title reuses unmapped pages for its own data, so work still
/// to run there would write over it. Stops early only once the GPU has failed
/// a command buffer since it began (a queue in an error state may not move).
fn wait_for_gpu() {
    let started = std::time::Instant::now();
    wait_for_serial(super::queue::pending_token());
    super::waits::add(super::waits::Wait::Drain, started.elapsed());
}

/// Waits until the GPU has finished submission token `token` (with the same
/// error-state bailout as [`wait_for_gpu`]).
pub(crate) fn wait_for_serial(token: u64) {
    let Some(serial) = super::queue::serial_for_token(token) else { return };
    let Some(m) = super::metal() else { return };
    if m.completed() >= serial {
        super::queue::advance_finished_tokens();
        return;
    }
    let (started, errors) = (std::time::Instant::now(), m.errors());
    while m.completed() < serial {
        if m.errors() > 0 {
            // Once Metal enters an error state, encodeSignalEvent does not fire
            // on ignored command buffers even though completion handlers still
            // advance `m.completed()`. Avoid stalling 2 s per unmap.
            std::thread::sleep(std::time::Duration::from_millis(1));
            if m.errors() != errors || started.elapsed() > std::time::Duration::from_millis(200) {
                break;
            }
            continue;
        }
        if m.wait(serial, std::time::Duration::from_secs(2)) >= serial {
            break;
        }
        if m.errors() != errors {
            break;
        }
    }
    super::queue::advance_finished_tokens();
    let waited = started.elapsed();
    if waited > std::time::Duration::from_secs(2) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 10 {
            tracing::warn!(ms = waited.as_secs_f64() * 1e3, "metal: an unmapping waited over 2 s for the GPU");
        }
    }
}

#[derive(Default)]
struct Removed {
    any_unmapped: bool,
    /// True if any removed wrap or span was ever handed out via `translate`
    /// or exposed in a page table, so in-flight GPU work may still access its
    /// physical pages or page-table id.
    needs_wait: bool,
    wraps: Vec<Wrap>,
    ids: Vec<u32>,
    views: Vec<Handle>,
}

impl Removed {
    fn is_empty(&self) -> bool {
        !self.any_unmapped && self.wraps.is_empty() && self.ids.is_empty() && self.views.is_empty()
    }
}

fn finish_removed(removed: Removed) {
    // Wait for every command buffer submitted before removal only when a
    // removed wrap/span was ever exposed to GPU work (`translate` or page table).
    // Wraps that were never referenced by the GPU (e.g. CPU-detiled textures
    // and unused streaming pages) cannot be touched by in-flight commands.
    if removed.needs_wait {
        wait_for_gpu();
    }
    super::pages::free_ids(&removed.ids);
    for v in removed.views {
        bury_view(v);
    }
    for w in &removed.wraps {
        bury_wrap(w);
    }
}

pub(crate) fn unwrap(at: usize, len: usize) {
    if super::metal().is_none() {
        return;
    }
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let len = if len == 0 { map.get(&at).map_or(1, |w| w.len) } else { len };
        remove_in(&mut map, at, len)
    };
    if !removed.is_empty() {
        // The title gives the pages to other data once its unmapping returns:
        // remove first so no newly submitted work can resolve them, then drain
        // everything already submitted before returning.
        finish_removed(removed);
    }
}

/// Unmaps a physical-section-backed view without draining the GPU pipeline:
/// its backing `MetalPhysicalHeap` buffer stays live and resident until freed,
/// page-table ids are deferred until in-flight work finishes, and the caller
/// records the returned serial so any later reuse of the same physical page
/// waits only if that serial is still running.
pub(crate) fn unwrap_deferred(at: usize, len: usize) -> Option<u64> {
    super::metal()?;
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let len = if len == 0 { map.get(&at).map_or(1, |w| w.len) } else { len };
        remove_in(&mut map, at, len)
    };
    if removed.is_empty() {
        return None;
    }
    let wait_token = if removed.needs_wait {
        // Lock-free FIFO token: never stalls the streaming thread on `flush_submits()`.
        let token = super::queue::pending_token();
        if super::queue::token_finished(token) {
            super::pages::free_ids(&removed.ids);
            None
        } else {
            if !removed.ids.is_empty() {
                DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner()).push_back((token, removed.ids));
            }
            Some(token)
        }
    } else {
        super::pages::free_ids(&removed.ids);
        None
    };
    for v in removed.views {
        bury_view(v);
    }
    for w in &removed.wraps {
        bury_wrap(w);
    }
    wait_token
}

fn remove_in(map: &mut WrapsTable, at: usize, len: usize) -> Removed {
    let mut removed = Removed::default();
    // Spans over any of it go first (with their typed views).
    {
        let end = at.saturating_add(len.max(1));
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        let gone: Vec<(usize, usize)> = spans.range(..(end, 0)).filter(|&(&(s, l), _)| s + l > at).map(|(&k, _)| k).collect();
        for key in gone {
            if let Some(w) = spans.remove(&key) {
                removed.any_unmapped = true;
                removed.needs_wait = true;
                if let Some(id) = w.id
                    && super::pages::unmap_pair(id)
                {
                    removed.ids.push(id);
                }
                removed.views.extend(crate::descriptor::metal::wrap_gone(w.wrap_id));
                if w.owned {
                    removed.wraps.push(w);
                }
            }
        }
    }
    // Wraps never overlap: walking back from the end, the ones that reach
    // past `at` come first, and the first that ends before it ends the run.
    let end = at.saturating_add(len);
    let overlapping: Vec<usize> =
        map.range(..end).rev().take_while(|&(&start, w)| start + w.len > at).map(|(&start, _)| start).collect();
    for start in overlapping {
        if let Some(w) = map.remove(&start) {
            removed.any_unmapped = true;
            let mut exposed = false;
            if let Some(id) = w.id {
                let left = &map.map;
                let (live, was_exposed) =
                    super::pages::unmap(id, start as u64, w.len as u64, |lo, hi| most_of(left, lo as usize, hi as usize));
                if live {
                    removed.ids.push(id);
                }
                exposed = was_exposed;
            }
            let views = crate::descriptor::metal::wrap_gone(w.wrap_id);
            let touched = w.touched.load(Ordering::Acquire);
            if touched || exposed || !views.is_empty() {
                removed.needs_wait = true;
            }
            removed.views.extend(views);
            let w_len = w.len;
            if w.owned {
                removed.wraps.push(w);
            }
            WRAPPED.fetch_sub(w_len as u64, Ordering::Relaxed);
        }
    }
    if removed.needs_wait {
        MOVE_EPOCH.fetch_add(1, Ordering::AcqRel);
    }
    if removed.any_unmapped {
        // mac (`VICTORY_METAL_WRAP_CACHE=1`): the threads' kept caches may hold what went.
        UNMAP_EPOCH.fetch_add(1, Ordering::AcqRel);
    }
    removed
}

/// The wrap holding most of `[lo, hi)`: its page-table id and the bytes it
/// holds there.
fn most_of(map: &BTreeMap<usize, Wrap>, lo: usize, hi: usize) -> Option<(u32, u32)> {
    map.range(..hi)
        .rev()
        .take_while(|&(&start, w)| start + w.len > lo)
        .filter_map(|(&start, w)| Some((w.id?, ((start + w.len).min(hi) - start.max(lo)) as u32)))
        .max_by_key(|&(_, bytes)| bytes)
}

/// The bytes of `[lo, hi)` a wrap holds, as runs in order, cut to it, wraps
/// that touch joined into one run.
fn wrapped_spans_in(map: &BTreeMap<usize, Wrap>, lo: usize, hi: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    if lo >= hi {
        return out;
    }
    // Wraps never overlap: the one that starts at or before `lo` may reach into it.
    let first = map.range(..=lo).next_back().map_or(lo, |(&start, _)| start);
    for (&start, w) in map.range(first..hi) {
        let (a, b) = (start.max(lo), start.saturating_add(w.len).min(hi));
        if a >= b {
            continue;
        }
        match out.last_mut() {
            Some((_, end)) if *end == a => *end = b,
            _ => out.push((a, b)),
        }
    }
    out
}

/// mac (`VICTORY_METAL_DIRECT_READ=1`, from macbox-gdk 68188b2, 960466e): for
/// each of `ranges` (`[lo, hi)`; an empty one gives none) the bytes a wrap
/// holds now ([`wrapped_spans_in`]), all under one hold of the wraps' lock:
/// one for the textures a thread of a look's second phase goes through,
/// where a hold per texture had its threads take the lock in turn.
pub(crate) fn wrapped_spans_batch(ranges: &[(usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    if ranges.iter().all(|&(lo, hi)| lo >= hi) {
        return ranges.iter().map(|_| Vec::new()).collect();
    }
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    ranges.iter().map(|&(lo, hi)| wrapped_spans_in(&map, lo, hi)).collect()
}

/// (bytes wrapped now, wraps, wraps refused, ranges past their wrap,
/// lookups outside every wrap) so far.
pub(crate) fn counts() -> (u64, usize, u64, u64, u64) {
    let wraps = WRAPS.read().unwrap_or_else(|e| e.into_inner()).len();
    (
        WRAPPED.load(Ordering::Relaxed),
        wraps,
        REFUSED.load(Ordering::Relaxed),
        CROSSINGS.load(Ordering::Relaxed),
        MISSES.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_wrap(at: usize, len: usize, gpu: u64) -> Wrap {
        Wrap {
            len,
            handle: at as u64,
            base_offset: 0,
            gpu,
            id: Some(at as u32 >> 16),
            wrap_id: at as u64,
            owned: true,
            touched: AtomicBool::new(false),
        }
    }

    /// A table of its own (with the page directory where this thread's
    /// `VICTORY_METAL_WRAP_DIR` is on).
    fn map(wraps: &[(usize, usize, u64)]) -> WrapsTable {
        let mut table = WrapsTable::new();
        for &(at, len, gpu) in wraps {
            table.insert(at, a_wrap(at, len, gpu));
        }
        table
    }

    /// mac (`VICTORY_METAL_DIRECT_READ=1`, from macbox-gdk 68188b2): the bytes
    /// of a range that wraps hold are runs cut to the range, wraps that touch
    /// joined, a gap between wraps left out, and none where no wrap is.
    #[test]
    fn the_wrapped_spans_of_a_range_are_its_wraps_joined_and_cut_to_it() {
        const P: usize = 0x1_0000;
        // Three pages wrapped one by one, a gap of a page, a page more, and one far on.
        let table = map(&[(P, P, 1), (2 * P, P, 2), (3 * P, P, 3), (5 * P, P, 4), (9 * P, 2 * P, 5)]);
        assert_eq!(wrapped_spans_in(&table, P, 4 * P), [(P, 4 * P)], "wraps that touch are one run");
        assert_eq!(wrapped_spans_in(&table, P + 0x100, 3 * P + 0x200), [(P + 0x100, 3 * P + 0x200)], "cut to the range");
        assert_eq!(wrapped_spans_in(&table, 0, 7 * P), [(P, 4 * P), (5 * P, 6 * P)], "the gap is left out");
        assert_eq!(wrapped_spans_in(&table, 3 * P + 0x800, 5 * P + 0x800), [(3 * P + 0x800, 4 * P), (5 * P, 5 * P + 0x800)]);
        assert!(wrapped_spans_in(&table, 4 * P, 5 * P).is_empty(), "nothing wrapped");
        assert!(wrapped_spans_in(&table, 6 * P, 9 * P).is_empty());
        assert_eq!(wrapped_spans_in(&table, 10 * P, 12 * P), [(10 * P, 11 * P)], "a wrap that begins before the range");
        assert!(wrapped_spans_in(&table, 2 * P, 2 * P).is_empty(), "an empty range");
        assert!(wrapped_spans_in(&table, 3 * P, 2 * P).is_empty());
    }

    /// mac (`VICTORY_METAL_WRAP_DIR=1`, from macbox-gdk f69e6ff): through the
    /// page directory every address finds the wrap the tree finds, and every
    /// start the wrap that starts there: wraps of whole pages, of several,
    /// smaller than a page and sharing one, across a chunk's end; and again
    /// after wraps went, a shared page's last wrap found without the tree.
    #[test]
    fn the_page_directory_finds_what_the_tree_finds() {
        use crate::metal::streaming::{Switch, test_set};
        const PAGE: usize = 1 << DIR_PAGE_SHIFT;
        let chunk = DIR_CHUNK_PAGES * PAGE;
        let wraps = [
            (PAGE, 2 * PAGE, 0x9000_0000),
            // Two wraps on one page, and one that begins on it and runs on.
            (5 * PAGE, 0x4000, 0x7000_0000),
            (5 * PAGE + 0x8000, 0x4000, 0x7100_0000),
            (5 * PAGE + 0xc000, PAGE, 0x7200_0000),
            // Not page-aligned, a page and a half.
            (9 * PAGE + 0x1000, PAGE + 0x8000, 0x6000_0000),
            // Across the end of a chunk, and far away.
            (chunk - PAGE, 3 * PAGE, 0x5000_0000),
            (7 * chunk + 3 * PAGE, PAGE, 0x4000_0000),
        ];
        let same = |tree: &WrapsTable, paged: &WrapsTable, what: &str| {
            assert!(tree.dir.is_none() && paged.dir.is_some());
            let mut ends: Vec<usize> = wraps.iter().flat_map(|&(at, len, _)| [at, at + len]).collect();
            ends.extend([0, PAGE, 4 * PAGE, chunk, 8 * chunk]);
            for &edge in &ends {
                for va in [edge.saturating_sub(PAGE), edge.saturating_sub(1), edge, edge + 1, edge + 0x7fff, edge + PAGE] {
                    assert_eq!(paged.holding(va, false), tree.holding(va, false), "{what}: the wrap holding {va:#x}");
                    assert_eq!(paged.starts(va), tree.starts(va), "{what}: the wrap starting at {va:#x}");
                }
            }
        };
        let tree = {
            let _off = test_set(Switch::WrapDir, false);
            map(&wraps)
        };
        let paged = {
            let _on = test_set(Switch::WrapDir, true);
            map(&wraps)
        };
        same(&tree, &paged, "all wraps");
        assert_eq!(paged.holding(5 * PAGE + 0x9000, false).map(|w| w.gpu), Some(0x7100_0000), "a shared page, by the tree");
        assert_eq!(paged.holding(5 * PAGE + 0x5000, false), None, "a gap in a shared page");
        let (mut tree, mut paged) = (tree, paged);
        for gone in [5 * PAGE, 5 * PAGE + 0xc000, chunk - PAGE, PAGE] {
            assert_eq!(tree.remove(&gone).map(|w| w.gpu), paged.remove(&gone).map(|w| w.gpu));
            same(&tree, &paged, "after a wrap went");
        }
        let dir = paged.dir.as_ref().unwrap();
        let slot = &dir[&0].slots[5];
        assert!(slot.wraps == DirWraps::One && slot.held.start == 5 * PAGE + 0x8000, "the shared page holds one wrap again");
        assert!(!dir.contains_key(&((chunk / PAGE) >> DIR_CHUNK_SHIFT)), "a chunk goes with its last wrap");
        for (at, ..) in wraps {
            let _ = (tree.remove(&at), paged.remove(&at));
        }
        assert!(paged.dir.as_ref().unwrap().is_empty() && paged.is_empty(), "nothing is left of the directory");
    }

    /// Wraps scattered over more chunks of addresses than the directory may
    /// hold: it is given up, and every wrap is found through the tree.
    #[test]
    fn a_page_directory_of_too_many_chunks_is_given_up() {
        use crate::metal::streaming::{Switch, test_set};
        let _on = test_set(Switch::WrapDir, true);
        let chunk = DIR_CHUNK_PAGES << DIR_PAGE_SHIFT;
        let wraps: Vec<(usize, usize, u64)> = (1..=DIR_CHUNKS_MOST + 1).map(|k| (k * chunk, 0x1_0000, (k as u64) << 32)).collect();
        let mut m = map(&wraps[..DIR_CHUNKS_MOST]);
        assert_eq!(m.dir.as_ref().map(|d| d.len()), Some(DIR_CHUNKS_MOST));
        let (at, len, gpu) = wraps[DIR_CHUNKS_MOST];
        m.insert(at, a_wrap(at, len, gpu));
        assert!(m.dir.is_none() && m.given_up, "one chunk too many");
        for &(at, _, gpu) in &wraps {
            assert_eq!(find(&m, at + 0x8000).map(|p| p.gpu), Some(gpu + 0x8000));
        }
        m.insert(0x1_0000, a_wrap(0x1_0000, 0x1_0000, 7));
        assert!(m.dir.is_none(), "and not begun again");
        assert_eq!(m.starts(0x1_0000), Some(0x1_0000));
    }

    /// A lookup that hands a wrap out marks it (`Wrap::touched`, what an
    /// unmapping waits for the GPU by), through the page directory too.
    #[test]
    fn a_lookup_through_the_directory_marks_its_wrap_as_handed_out() {
        use crate::metal::streaming::{Switch, test_set};
        let _on = test_set(Switch::WrapDir, true);
        let m = map(&[(0x1_0000, 0x2_0000, 0x9000_0000)]);
        assert!(m.holding(0x1_8000, false).is_some());
        assert!(!m[&0x1_0000].touched.load(Ordering::Acquire), "looked at only");
        assert_eq!(find(&m, 0x2_8000).map(|p| (p.gpu, p.left)), Some((0x9001_8000, 0x8000)));
        assert!(m[&0x1_0000].touched.load(Ordering::Acquire), "handed out");
        assert_eq!(find(&m, 0x2_8000).map(|p| p.wrap_offset), Some(0x1_8000), "and again, the page marked");
    }

    /// mac (`VICTORY_METAL_WRAP_CACHE=1`, from macbox-gdk f69e6ff): the kept
    /// cache gives a wrap's places while its generation lasts: the wrap found
    /// last, two wraps a set (a third puts out the one found first), nothing
    /// once a wrap went or the frame is another.
    #[test]
    fn the_kept_cache_holds_two_wraps_a_set_until_a_wrap_goes() {
        let wrap = |start: u64, gpu: u64| CachedWrap {
            start,
            end: start + 0x1_0000,
            base_offset: 0x100,
            base_gpu: gpu,
            handle: start,
            id: Some(7),
            wrap_id: start,
        };
        let stride = (WRAP_CACHE_SETS as u64) << 16;
        let (a, b, c) = (0x1000_0000u64, 0x1000_0000 + stride, 0x1000_0000 + 2 * stride);
        let mut kept = KeptWraps::new();
        kept.enter(5, 100);
        assert!(kept.find(a + 0x400, a + 0x500).is_none(), "empty");
        kept.keep(a + 0x400, wrap(a, 0x9000_0000));
        let p = kept.find(a + 0x400, a + 0x500).expect("the wrap found last");
        assert_eq!((p.gpu, p.offset, p.wrap_offset, p.left, p.id), (0x9000_0400, 0x500, 0x400, 0xfc00, Some(7)));
        assert!(kept.find(a + 0xff00, a + 0x1_0100).is_none(), "a range past the wrap's end");
        kept.keep(b, wrap(b, 0x8000_0000));
        assert_eq!(kept.find(a, a + 1).map(|p| p.gpu), Some(0x9000_0000), "the set's second");
        assert_eq!(kept.find(b + 8, b + 9).map(|p| p.gpu), Some(0x8000_0008));
        // A third wrap of the set puts out the one found first of the two (a: b was found after it).
        kept.keep(c, wrap(c, 0x7000_0000));
        assert_eq!(kept.find(b, b + 1).map(|p| p.gpu), Some(0x8000_0000));
        assert_eq!(kept.find(c, c + 1).map(|p| p.gpu), Some(0x7000_0000));
        assert!(kept.find(a, a + 1).is_none(), "put out");
        // The same wrap found again takes its own entry.
        kept.keep(c + 0x10, wrap(c, 0x7000_0000));
        assert_eq!(kept.find(b, b + 1).map(|p| p.gpu), Some(0x8000_0000), "the other stays");
        kept.enter(5, 100);
        assert_eq!(kept.find(c, c + 1).map(|p| p.gpu), Some(0x7000_0000), "kept from one entry to the next");
        kept.enter(6, 100);
        assert!(kept.find(c, c + 1).is_none() && kept.find(b, b + 1).is_none(), "a wrap went");
        kept.keep(b, wrap(b, 0x8000_0000));
        kept.enter(6, 101);
        assert!(kept.find(b, b + 1).is_none(), "another frame");
    }

    #[test]
    fn an_address_finds_its_wrap_its_offset_and_what_is_left() {
        let m = map(&[(0x1_0000, 0x2_0000, 0x9000_0000), (0x5_0000, 0x1_0000, 0x7000_0000)]);
        assert_eq!(
            find(&m, 0x1_8000),
            Some(Place {
                handle: 0x1_0000,
                offset: 0x8000,
                wrap_offset: 0x8000,
                gpu: 0x9000_8000,
                left: 0x1_8000,
                id: Some(1),
                wrap_id: 0x1_0000,
            })
        );
        assert_eq!(find(&m, 0x5_0000).map(|p| p.gpu), Some(0x7000_0000));
        assert_eq!(find(&m, 0x3_0000), None, "past the first wrap's end");
        assert_eq!(find(&m, 0x8000), None, "before every wrap");
    }

    #[test]
    fn a_page_goes_to_the_wrap_holding_most_of_it() {
        let m = map(&[(0x1_0000, 0x1_8000, 0), (0x2_c000, 0x4000, 0), (0x3_0000, 0x1_0000, 0)]);
        assert_eq!(most_of(&m, 0x2_0000, 0x3_0000), Some((0x1, 0x8000)), "32 KiB of the page beats 16 KiB");
        assert_eq!(most_of(&m, 0x3_0000, 0x4_0000), Some((0x3, 0x1_0000)));
        assert_eq!(most_of(&m, 0x5_0000, 0x6_0000), None);
    }

    #[test]
    fn a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one() {
        let name = "a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: three contiguous 64 KiB pages we wrap separately.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        for k in 0..3 {
            wrap(base + (k << 16), 1 << 16);
        }
        let short = translate(base as u64, 2 << 16).expect("2-page span");
        let long = translate(base as u64, 3 << 16).expect("3-page span");
        assert_ne!(short.handle, long.handle, "longer range made a second span");
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(spans.contains_key(&(base, 2 << 16)), "shorter span stays tracked");
            assert!(spans.contains_key(&(base, 3 << 16)), "longer span is tracked");
        }
        unwrap(base, 3 << 16);
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(!spans.contains_key(&(base, 2 << 16)), "shorter span removed on unwrap");
            assert!(!spans.contains_key(&(base, 3 << 16)), "longer span removed on unwrap");
        }
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps() {
        let name = "metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        if !crate::watch::rosetta() {
            println!("SKIPPED {name}: requires Rosetta mach_vm_remap");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 64 << 10;
        let heap = crate::alias::MetalPhysicalHeap::new(4 * PAGE).expect("MetalPhysicalHeap");
        // SAFETY: fresh 4-page VA range to remap onto `heap`.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // SAFETY: fresh output buffer to receive GPU blit.
        let dst = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(dst, 0);
        wrap(dst, 4 * PAGE);

        for k in 0..4 {
            // SAFETY: `base + k * PAGE` is our committed view, `heap` outlives it.
            assert!(unsafe { heap.alias_view(base + k * PAGE, k * PAGE, PAGE) }, "alias_view page {k}");
            let (handle, off, gpu) = heap.slice(k * PAGE);
            wrap_slice(base + k * PAGE, PAGE, handle, off, gpu);
            // Write distinct sentinel into each page through title VA.
            // SAFETY: inside `base`.
            unsafe { ((base + k * PAGE) as *mut u32).write_volatile(0xa500_0000 | k as u32) };
        }

        // Translating across all 4 contiguous slices of one section must coalesce
        // into a virtual span without creating a new Metal buffer wrap.
        let whole = translate(base as u64, (4 * PAGE) as u64).expect("coalesced virtual span");
        assert!(
            SPANS.read().unwrap().get(&(base, 4 * PAGE)).is_some_and(|w| !w.owned),
            "virtual span must not create an owned Metal span"
        );
        let (sec_handle, _, sec_gpu) = heap.slice(0);
        assert_eq!(whole.handle, sec_handle);
        assert_eq!(whole.offset, 0);
        assert_eq!(whole.gpu, sec_gpu);
        assert_eq!(whole.left, 4 * PAGE);

        // GPU blit from the coalesced virtual span must see CPU writes across all 4 pages.
        let dst_place = translate(dst as u64, (4 * PAGE) as u64).expect("dst wrap");
        let mut s = super::super::Stream::default();
        s.copy((whole.handle, whole.offset), (dst_place.handle, dst_place.offset), (4 * PAGE) as u64);
        let serial = m.submit(&mut s).expect("submit blit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        for k in 0..4 {
            // SAFETY: inside `dst`, GPU finished.
            let got = unsafe { ((dst + k * PAGE) as *const u32).read_volatile() };
            assert_eq!(got, 0xa500_0000 | k as u32, "page {k} GPU readback mismatch");
        }

        // Unmapping page 0 must remove page 0 and the virtual span, while leaving
        // page 1..3 intact and still readable on the GPU.
        let p1_before = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 before");
        unwrap(base, PAGE);
        assert!(translate(base as u64, PAGE as u64).is_none(), "page 0 unmapped");
        let p1_after = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 stays mapped");
        assert_eq!(p1_after.wrap_id, p1_before.wrap_id, "page 1 wrap_id preserved");
        assert_eq!(p1_after.offset, PAGE as u64);
        assert_eq!(p1_after.wrap_offset, 0, "slice wrap_offset is relative to slice start, not section");

        // Detaching page 0 via `metal_detach_view` replaces it with zeroed private
        // pages without disturbing the backing Metal heap or sibling page 1.
        // SAFETY: `base..base + PAGE` is inside our committed allocation.
        assert!(unsafe { crate::alias::metal_detach_view(base, PAGE) }, "metal_detach_view");
        // SAFETY: `base`, `base + PAGE`, and `heap.cpu_address()` are live readable memory.
        unsafe {
            assert_eq!((base as *const u32).read_volatile(), 0, "detached page is zeroed");
            (base as *mut u32).write_volatile(0xdead_beef);
            assert_eq!((heap.cpu_address() as *const u32).read_volatile(), 0xa500_0000, "heap isolated after detach");
            assert_eq!(((base + PAGE) as *const u32).read_volatile(), 0xa500_0001, "sibling page still aliased");
        }

        unwrap(base + PAGE, 3 * PAGE);
        unwrap(dst, 4 * PAGE);
        drop(heap);
        // SAFETY: ours, no longer used.
        unsafe {
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
            VirtualFree(dst as *mut _, 0, MEM_RELEASE);
        }
    }
}
