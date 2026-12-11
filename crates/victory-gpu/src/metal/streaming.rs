//! mac: what the CPU side of a frame pays while the world streams in
//! (`VICTORY_GPU=metal`), made cheaper the way macbox-gdk does it, each part
//! behind a switch of its own, off by default, and a line that counts what
//! the parts touch whether they are on or not.
//!
//! The switches (`=1` on, `=0` off; unset: what `VICTORY_METAL_STREAM_FAST`
//! says, which turns on every one that is not named itself):
//!
//! - `VICTORY_METAL_WRAP_DIR` (from macbox-gdk f69e6ff): the wrap holding a
//!   title address is found through a directory of 64 KiB pages
//!   (`super::memory::WrapsTable`), one hashed look and one slot, where the
//!   tree of wraps by their start is walked otherwise (in the world over
//!   100,000 wraps of one physical page each).
//! - `VICTORY_METAL_WRAP_CACHE` (f69e6ff): a thread's cache of the wraps it
//!   found lately holds 513 of them (one last used, 256 sets of two) and is
//!   kept from one heap sync or recording to the next while no wrap went and
//!   the frame is the same, where it holds 8 and is emptied each time.
//! - `VICTORY_METAL_UPLOAD_QUEUE` (960466e): a texture waiting for its first
//!   upload is queued once however many slots name it, and a texture newly
//!   viewed joins the list of viewed textures at the frame's look, so that
//!   the threads syncing a heap take neither list's lock for writing per slot
//!   (`super::texture::add_slot`).
//! - `VICTORY_METAL_HASH_ONE_PASS` (960466e): a subresource uploaded for the
//!   first time is hashed once, the hashes of its 64 KiB pages taken in the
//!   same pass (`super::texture::hash_sub_and_pages`), where the pages are
//!   hashed again after the upload otherwise.
//! - `VICTORY_METAL_DETILE_MACRO` (84d59a6): in layouts of 64 KiB blocks,
//!   rows made of whole micro tiles are detiled block by block
//!   (`victory_formats::texture::set_macrotiles`), and a large subresource's
//!   parallel bands begin on a micro tile. Smaller blocks are walked by rows
//!   as without the switch (they measured slower block by block).
//!
//! Four switches more that `VICTORY_METAL_STREAM_FAST` does not turn on (they
//! came after that one was measured): only their own variables do.
//!
//! - `VICTORY_METAL_TAKE_DIRTY_BATCH` (from macbox-gdk 25076a8, 60c3ac4): the
//!   dirty pages of the textures a look goes through are taken together
//!   (`super::texture::take_dirty_batch`, `crate::watch::Tracked::take_many`:
//!   one hold of the guard lock for up to 1,024 pages, a page several
//!   textures hold guarded once, pages next to each other in one protection
//!   call), where each texture's take holds the lock and protects its pages
//!   on its own otherwise.
//! - `VICTORY_METAL_DETILE_FAST` (from macbox-gdk f69e6ff, 5fc4f60, 68188b2):
//!   three parts of a look at the viewed textures (`super::texture`). A
//!   texture that leaves out its finest mip levels
//!   (`VICTORY_METAL_TEX_MIP_DROP`) is write-watched over the levels it has
//!   only (`watched_span`), where all of its memory is guarded otherwise. A
//!   written page that was all zeros at the last look is compared with zeros
//!   before it is hashed (`page_hash_again`), and a look that finds no page
//!   changed, every subresource hashed before, leaves out the walk that
//!   plans the uploads. The second phase's work is shared out among its
//!   threads by the bytes each texture has to read (`detile_weight`), by its
//!   texels otherwise.
//! - `VICTORY_METAL_DIRECT_READ` (from macbox-gdk 60c3ac4, 68188b2, 7a267fd,
//!   9344fd0, 960466e): a look's second phase reads the title's memory
//!   itself where it lies in a direct-mapped Metal physical reservation
//!   (`crate::watch::with_metal_physical_read`) and a wrap holds it: a
//!   written page is hashed where it is, and the bytes to detile are copied
//!   by a plain copy, where every read goes through the kernel otherwise
//!   (`crate::host::copy_mapped`, which reports an unmapped page instead of
//!   faulting, and stays the way for everything else). The reservations and
//!   the wraps are looked up once for the textures a thread goes through.
//! - `VICTORY_METAL_VIEWED_FAST` (from macbox-gdk 9344fd0, c6b97b8): the list
//!   of viewed textures is walked under its lock for reading, an entry whose
//!   kept write-watch bit is clean passed over without its texture being
//!   read; every eighth frame it is walked for writing as otherwise, and the
//!   entries no slot views are taken out. A texture no slot views keeps its
//!   place and its tracker for 30 frames, and the trackers of those taken
//!   out are dropped 32 a frame at most.
//!
//! The line, "metal streaming split", beside "metal upload split" and "metal
//! heap sync split" (`super::upload_stats`), per frame: the wrap lookups by
//! how they were answered, the texture views by how they were found, the
//! upload queue's entries, the first uploads' hashing, the subresources
//! and bands detiled block by block, and with
//! `VICTORY_METAL_TAKE_DIRTY_BATCH=1` the textures whose dirty pages were
//! taken together (`batch_used`) and those taken one by one all the same
//! (`batch_fallback`, by the reason), and with `VICTORY_METAL_DETILE_FAST=1`
//! the pages found all zeros without a hash and the looks that planned
//! nothing; the second phase's reads of title memory, made in place
//! (`VICTORY_METAL_DIRECT_READ=1`) and through the kernel (counted without
//! the switch too); and with `VICTORY_METAL_VIEWED_FAST=1` the entries passed
//! over by their kept bit and the trackers whose drop was put off and made.
//! Log only; plain std.

use std::cell::Cell;
use std::ffi::OsStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The switches, in [`NAMES`]' order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Switch {
    WrapDir,
    WrapCache,
    UploadQueue,
    HashOnePass,
    DetileMacro,
    /// Not one of [`ALL`]'s ([`PARTS`]): on by its own variable only.
    TakeDirtyBatch,
    /// As `TakeDirtyBatch`: on by its own variable only.
    DetileFast,
    DirectRead,
    ViewedFast,
}

const SWITCHES: usize = Switch::ViewedFast as usize + 1;

/// Each switch's variable.
pub(crate) const NAMES: [&str; SWITCHES] = [
    "VICTORY_METAL_WRAP_DIR",
    "VICTORY_METAL_WRAP_CACHE",
    "VICTORY_METAL_UPLOAD_QUEUE",
    "VICTORY_METAL_HASH_ONE_PASS",
    "VICTORY_METAL_DETILE_MACRO",
    "VICTORY_METAL_TAKE_DIRTY_BATCH",
    "VICTORY_METAL_DETILE_FAST",
    "VICTORY_METAL_DIRECT_READ",
    "VICTORY_METAL_VIEWED_FAST",
];

/// The variable that turns on every one of the first [`PARTS`] switches not
/// named itself.
pub(crate) const ALL: &str = "VICTORY_METAL_STREAM_FAST";

/// The switches [`ALL`] stands for: the ones before `TakeDirtyBatch`.
const PARTS: usize = Switch::DetileMacro as usize + 1;

/// Switch `index` as the environment's variables `own` (its own) and `all`
/// ([`ALL`]'s) set it.
fn said(index: usize, own: Option<&OsStr>, all: Option<&OsStr>) -> bool {
    rule(own, if index < PARTS { all } else { None })
}

/// Whether a switch is on: as its own variable says where it is set (`0`
/// off, anything else on), else as the one for all of them says.
fn rule(own: Option<&OsStr>, all: Option<&OsStr>) -> bool {
    match own {
        Some(value) => value != "0",
        None => crate::switch::value_is_on(all),
    }
}

/// The switches as the environment sets them (read once, said once).
fn states() -> &'static [bool; SWITCHES] {
    static ON: OnceLock<[bool; SWITCHES]> = OnceLock::new();
    ON.get_or_init(|| {
        let all = std::env::var_os(ALL);
        let on: [bool; SWITCHES] =
            std::array::from_fn(|i| said(i, std::env::var_os(NAMES[i]).as_deref(), all.as_deref()));
        // The detiler's switch is `victory_formats`' own.
        victory_formats::texture::set_macrotiles(on[Switch::DetileMacro as usize]);
        if on[Switch::TakeDirtyBatch as usize] {
            tracing::info!(
                together = crate::watch::take_many_allowed(),
                "VICTORY_METAL_TAKE_DIRTY_BATCH=1 (from macbox-gdk 25076a8, 60c3ac4): the dirty pages of the textures a \
                 look goes through are taken together, in one hold of the guard lock (`together` false: \
                 VICTORY_HOT_OPEN or VICTORY_NMT_PAGES decides per take, so every texture is taken one by one as \
                 without the switch); the frame line's \"metal streaming split\" counts them (batch_used, batch_fallback)"
            );
        }
        if on[Switch::DetileFast as usize] {
            tracing::info!(
                "VICTORY_METAL_DETILE_FAST=1 (from macbox-gdk f69e6ff, 5fc4f60, 68188b2): a texture that leaves out mip \
                 levels (VICTORY_METAL_TEX_MIP_DROP) is write-watched over the levels it has only; a written page that \
                 was all zeros is compared with zeros before it is hashed, and a look that finds no page changed plans \
                 nothing; the second phase's work is shared out by the bytes to read; the frame line's \"metal streaming \
                 split\" counts them (zero pages not hashed, looks that planned nothing)"
            );
        }
        if on[Switch::DirectRead as usize] {
            tracing::info!(
                "VICTORY_METAL_DIRECT_READ=1 (from macbox-gdk 60c3ac4, 68188b2, 7a267fd, 9344fd0, 960466e): a look's second \
                 phase reads title memory itself where it lies in a direct-mapped Metal physical reservation and a wrap \
                 holds it (a written page hashed in place, the bytes to detile copied plainly), and through the kernel \
                 everywhere else; the reservations and wraps are looked up once per thread of the phase; the frame line's \
                 \"metal streaming split\" counts both kinds of read (direct read: in place, through the kernel)"
            );
        }
        if on[Switch::ViewedFast as usize] {
            tracing::info!(
                "VICTORY_METAL_VIEWED_FAST=1 (from macbox-gdk 9344fd0, c6b97b8): the viewed textures are walked under \
                 their list's lock for reading, entries with a clean kept write-watch bit passed over, and every eighth \
                 frame for writing with the dead entries taken out; a texture no slot views keeps its tracker for 30 \
                 frames, and trackers are dropped 32 a frame at most; the frame line's \"metal streaming split\" counts \
                 them (viewed fast: passed over, detaches put off and made)"
            );
        }
        if all.is_some() || on[..PARTS].contains(&true) {
            tracing::info!(
                wrap_dir = on[Switch::WrapDir as usize],
                wrap_cache = on[Switch::WrapCache as usize],
                upload_queue = on[Switch::UploadQueue as usize],
                hash_one_pass = on[Switch::HashOnePass as usize],
                detile_macro = on[Switch::DetileMacro as usize],
                "VICTORY_METAL_STREAM_FAST and its parts (from macbox-gdk f69e6ff, 960466e, 84d59a6): wraps found through \
                 a page directory (VICTORY_METAL_WRAP_DIR) and a larger kept cache (VICTORY_METAL_WRAP_CACHE), first \
                 uploads queued once and newly viewed textures listed at the frame's look (VICTORY_METAL_UPLOAD_QUEUE), \
                 first uploads hashed in one pass (VICTORY_METAL_HASH_ONE_PASS), micro tiles detiled block by block \
                 (VICTORY_METAL_DETILE_MACRO); the frame line's \"metal streaming split\" counts them"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// Tests: this thread's switches, whatever the environment says.
    static TEST: Cell<[Option<bool>; SWITCHES]> = const { Cell::new([None; SWITCHES]) };
}

/// Tests: `switch` is `on` on this thread until the returned guard is dropped.
#[cfg(test)]
pub(crate) fn test_set(switch: Switch, on: bool) -> TestSwitch {
    let before = TEST.with(|t| {
        let mut all = t.get();
        let before = all[switch as usize].replace(on);
        t.set(all);
        before
    });
    TestSwitch(switch, before)
}

#[cfg(test)]
pub(crate) struct TestSwitch(Switch, Option<bool>);

#[cfg(test)]
impl Drop for TestSwitch {
    fn drop(&mut self) {
        TEST.with(|t| {
            let mut all = t.get();
            all[self.0 as usize] = self.1;
            t.set(all);
        });
    }
}

/// Whether `switch` is on.
pub(crate) fn on(switch: Switch) -> bool {
    #[cfg(test)]
    if let Some(on) = TEST.with(|t| t.get()[switch as usize]) {
        return on;
    }
    states()[switch as usize]
}

/// Reads the switches, so that the detiler knows its own before the first
/// texture is detiled.
pub(crate) fn init() {
    let _ = states();
}

/// The line's counters, in this order.
#[derive(Clone, Copy)]
pub(crate) enum C {
    /// Wrap lookups (`super::memory::translate` and the root views') answered
    /// by the thread's cache, by the page directory, by the tree of wraps,
    /// and those that found no wrap.
    WrapCached,
    WrapDir,
    WrapTree,
    WrapMiss,
    /// Texture views asked of a texture (`MetalTexture::view`): the texture
    /// itself, a view made before, a view made now.
    ViewWhole,
    ViewKept,
    ViewMade,
    /// Slots that asked for a first upload: queued, and left out because the
    /// texture was queued already (`VICTORY_METAL_UPLOAD_QUEUE`).
    Queued,
    QueuedAlready,
    /// Textures listed as viewed: at their slot, and at the frame's look.
    ListedAtSlot,
    ListedAtLook,
    /// First uploads: subresources hashed, their bytes, the page hashes taken
    /// in the same pass and those taken in a pass of their own, with its bytes.
    FirstSubs,
    FirstBytes,
    PagesOnePass,
    PagesAgain,
    PagesAgainBytes,
    /// Subresources and bands detiled block by block (`victory_formats`).
    Macro,
    /// `VICTORY_METAL_TAKE_DIRTY_BATCH=1` (`super::texture::take_dirty_batch`):
    /// textures whose dirty pages were taken together, and the batches they
    /// were taken in.
    TakeBatched,
    TakeBatches,
    /// With the switch on, textures looked at one by one all the same, and
    /// of them by the reason: another switch decides per take
    /// (`crate::watch::take_many_allowed`: every texture of the look),
    /// memory with no write watch (its checksum), a tracker another thread
    /// held, a look of one texture.
    TakeAlone,
    TakeAloneSwitch,
    TakeAloneUntracked,
    TakeAloneBusy,
    TakeAloneOne,
    /// `VICTORY_METAL_DETILE_FAST=1`: written pages found all zeros as at
    /// the look before by a compare, with no hash
    /// (`super::texture::page_hash_again`), and looks at a texture that
    /// found no page changed and left out the walk that plans its uploads.
    ZeroPages,
    CleanLooks,
    /// A look's second phase (`super::texture`): its reads of title memory
    /// made in place (`VICTORY_METAL_DIRECT_READ=1`: a page hashed where it
    /// is, a run copied plainly) and their bytes, and those made through the
    /// kernel (`crate::host::copy_mapped`) and theirs, with the switch or
    /// without.
    DirectReads,
    DirectBytes,
    KernelReads,
    KernelBytes,
    /// Frees of memory in a direct-mapped reservation that waited for a
    /// thread reading there (`crate::watch::metal_physical_freeing`), and
    /// the microseconds they waited.
    DirectFreeWaits,
    DirectFreeWaitUs,
    /// `VICTORY_METAL_VIEWED_FAST=1`: entries of the viewed list passed over
    /// by their kept bit, trackers of entries taken out whose drop was put
    /// off, and trackers dropped from those put off.
    ViewedPassed,
    DetachDeferred,
    DetachDropped,
}

const COUNTERS: usize = C::DetachDropped as usize + 1;
static N: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

pub(crate) fn add(c: C, n: u64) {
    N[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// Tests: what `c` holds now (other tests and a frame line may add to it or take it meanwhile).
#[cfg(test)]
pub(crate) fn counted(c: C) -> u64 {
    N[c as usize].load(Ordering::Relaxed)
}

/// The counters of what happens per slot (wrap lookups, texture views,
/// first uploads asked for) are a thread's own until [`flush`]: each costs
/// tens of nanoseconds, less than a counter shared by six threads.
const LOCALS: usize = C::QueuedAlready as usize + 1;
/// What a thread counts before it adds it to the shared counters.
const FLUSH_AT: u32 = 256;

thread_local! {
    static LOCAL: Cell<([u32; LOCALS], u32)> = const { Cell::new(([0; LOCALS], 0)) };
}

/// Counts one of `c`, one of the first [`LOCALS`] counters (the others are
/// counted with [`add`]).
#[inline]
pub(crate) fn tick(c: C) {
    debug_assert!((c as usize) < LOCALS);
    LOCAL.with(|l| {
        let (mut counts, mut held) = l.get();
        counts[c as usize] += 1;
        held += 1;
        if held >= FLUSH_AT {
            for (shared, n) in N.iter().zip(counts) {
                shared.fetch_add(u64::from(n), Ordering::Relaxed);
            }
            (counts, held) = ([0; LOCALS], 0);
        }
        l.set((counts, held));
    });
}

/// Adds what this thread counted with [`tick`] to the shared counters (at
/// the end of a heap sync's or a recording's lookups).
pub(crate) fn flush() {
    LOCAL.with(|l| {
        let (counts, held) = l.get();
        if held != 0 {
            for (shared, n) in N.iter().zip(counts) {
                shared.fetch_add(u64::from(n), Ordering::Relaxed);
            }
            l.set(([0; LOCALS], 0));
        }
    });
}

/// The counters since the last call.
fn take() -> [u64; COUNTERS] {
    let mut taken: [u64; COUNTERS] = std::array::from_fn(|i| N[i].swap(0, Ordering::Relaxed));
    taken[C::Macro as usize] += victory_formats::texture::take_macrotile_count();
    taken
}

/// The line's text for `frames` frames of `taken`.
fn line(t: &[u64; COUNTERS], frames: f64) -> String {
    let frames = frames.max(1.0);
    let n = |c: C| t[c as usize] as f64 / frames;
    format!(
        "wrap lookups {:.0} (cache {:.0}, page directory {:.0}, tree {:.0}, no wrap {:.0}); texture views {:.0} (the \
         texture {:.0}, kept {:.0}, made {:.2}); first uploads queued {:.1} (already queued {:.1}), viewed listed at \
         the slot {:.2}, at the look {:.2}; first hashes {:.1} subresources, {:.2} MB, page hashes in the same pass \
         {:.1}, again {:.1} ({:.2} MB); detiled block by block {:.1}; dirty pages taken together: batch_used {:.1} \
         textures in {:.2} batches, batch_fallback {:.1} (other switches {:.1}, untracked {:.1}, busy {:.1}, a look of \
         one {:.1}); detile fast: zero pages not hashed {:.1}, looks that planned nothing {:.1}; direct read: in place \
         {:.1} reads, {:.2} MB, through the kernel {:.1} reads, {:.2} MB, frees that waited {:.3} ({:.3} ms); viewed \
         fast: passed over {:.0}, detaches put off {:.2}, made {:.2}",
        n(C::WrapCached) + n(C::WrapDir) + n(C::WrapTree) + n(C::WrapMiss),
        n(C::WrapCached),
        n(C::WrapDir),
        n(C::WrapTree),
        n(C::WrapMiss),
        n(C::ViewWhole) + n(C::ViewKept) + n(C::ViewMade),
        n(C::ViewWhole),
        n(C::ViewKept),
        n(C::ViewMade),
        n(C::Queued),
        n(C::QueuedAlready),
        n(C::ListedAtSlot),
        n(C::ListedAtLook),
        n(C::FirstSubs),
        n(C::FirstBytes) / 1048576.0,
        n(C::PagesOnePass),
        n(C::PagesAgain),
        n(C::PagesAgainBytes) / 1048576.0,
        n(C::Macro),
        n(C::TakeBatched),
        n(C::TakeBatches),
        n(C::TakeAlone),
        n(C::TakeAloneSwitch),
        n(C::TakeAloneUntracked),
        n(C::TakeAloneBusy),
        n(C::TakeAloneOne),
        n(C::ZeroPages),
        n(C::CleanLooks),
        n(C::DirectReads),
        n(C::DirectBytes) / 1048576.0,
        n(C::KernelReads),
        n(C::KernelBytes) / 1048576.0,
        n(C::DirectFreeWaits),
        n(C::DirectFreeWaitUs) / 1000.0,
        n(C::ViewedPassed),
        n(C::DetachDeferred),
        n(C::DetachDropped),
    )
}

/// Logs the line for the `frames` frames since the last call.
pub(crate) fn log(frames: f64) {
    tracing::info!("metal streaming split (per frame): {}", line(&take(), frames));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_switch_named_itself_wins_over_the_one_for_all() {
        let (zero, one, empty) = (OsStr::new("0"), OsStr::new("1"), OsStr::new(""));
        assert!(!rule(None, None), "off by default");
        assert!(rule(None, Some(one)), "the one for all turns it on");
        assert!(!rule(None, Some(zero)));
        assert!(!rule(Some(zero), Some(one)), "its own 0 turns it off");
        assert!(rule(Some(one), Some(zero)), "its own 1 turns it on");
        assert!(rule(Some(one), None));
        assert!(rule(Some(empty), None), "set to anything but 0 is on, as the other switches are");
        // The one for all stands for the first five only.
        let batch = Switch::TakeDirtyBatch as usize;
        assert!(said(Switch::DetileMacro as usize, None, Some(one)));
        assert!(!said(batch, None, Some(one)), "not turned on by the one for all");
        assert!(said(batch, Some(one), None) && said(batch, Some(one), Some(zero)), "by its own variable");
        assert!(!said(batch, Some(zero), Some(one)));
        let detile = Switch::DetileFast as usize;
        assert_eq!(NAMES[detile], "VICTORY_METAL_DETILE_FAST");
        assert!(!said(detile, None, Some(one)), "not turned on by the one for all");
        assert!(!said(detile, None, None) && said(detile, Some(one), None), "off unless its own variable says");
        for (switch, name) in [(Switch::DirectRead, "VICTORY_METAL_DIRECT_READ"), (Switch::ViewedFast, "VICTORY_METAL_VIEWED_FAST")] {
            let index = switch as usize;
            assert_eq!(NAMES[index], name);
            assert!(!said(index, None, Some(one)), "{name}: not turned on by the one for all");
            assert!(!said(index, None, None) && said(index, Some(one), None), "{name}: off unless its own variable says");
        }
    }

    /// What the run's switches are is what the environment's variables say
    /// (and is printed, to see what a test run was made with).
    #[test]
    fn the_switches_are_what_the_environment_says() {
        let all = std::env::var_os(ALL);
        for (i, name) in NAMES.iter().enumerate() {
            let said = said(i, std::env::var_os(name).as_deref(), all.as_deref());
            assert_eq!(states()[i], said, "{name}");
            println!("{name}: {}", if said { "on" } else { "off" });
        }
    }

    #[test]
    fn a_test_switch_holds_until_its_guard_goes() {
        let before = on(Switch::WrapDir);
        {
            let _on = test_set(Switch::WrapDir, !before);
            assert_eq!(on(Switch::WrapDir), !before);
        }
        assert_eq!(on(Switch::WrapDir), before);
    }

    #[test]
    fn the_line_gives_each_part_per_frame() {
        let mut t = [0u64; COUNTERS];
        t[C::WrapCached as usize] = 300;
        t[C::WrapDir as usize] = 80;
        t[C::WrapTree as usize] = 20;
        t[C::ViewKept as usize] = 50;
        t[C::Queued as usize] = 10;
        t[C::QueuedAlready as usize] = 30;
        t[C::FirstBytes as usize] = 4 << 20;
        t[C::Macro as usize] = 6;
        t[C::TakeBatched as usize] = 900;
        t[C::TakeBatches as usize] = 2;
        t[C::TakeAlone as usize] = 12;
        t[C::TakeAloneUntracked as usize] = 8;
        t[C::TakeAloneBusy as usize] = 2;
        t[C::TakeAloneOne as usize] = 2;
        t[C::ZeroPages as usize] = 40;
        t[C::CleanLooks as usize] = 14;
        t[C::DirectReads as usize] = 600;
        t[C::DirectBytes as usize] = 32 << 20;
        t[C::KernelReads as usize] = 24;
        t[C::KernelBytes as usize] = 1 << 20;
        t[C::DirectFreeWaits as usize] = 1;
        t[C::DirectFreeWaitUs as usize] = 3000;
        t[C::ViewedPassed as usize] = 5000;
        t[C::DetachDeferred as usize] = 80;
        t[C::DetachDropped as usize] = 64;
        let text = line(&t, 2.0);
        assert!(text.starts_with("wrap lookups 200 (cache 150, page directory 40, tree 10, no wrap 0); "), "{text}");
        assert!(text.contains("texture views 25 (the texture 0, kept 25, made 0.00)"), "{text}");
        assert!(text.contains("first uploads queued 5.0 (already queued 15.0)"), "{text}");
        assert!(text.contains("2.00 MB, page hashes in the same pass 0.0"), "{text}");
        assert!(text.contains("detiled block by block 3.0; "), "{text}");
        assert!(
            text.contains(
                "batch_used 450.0 textures in 1.00 batches, batch_fallback 6.0 (other switches 0.0, untracked 4.0, busy \
                 1.0, a look of one 1.0); "
            ),
            "{text}"
        );
        assert!(text.contains("detile fast: zero pages not hashed 20.0, looks that planned nothing 7.0; "), "{text}");
        assert!(
            text.contains(
                "direct read: in place 300.0 reads, 16.00 MB, through the kernel 12.0 reads, 0.50 MB, frees that waited \
                 0.500 (1.500 ms); "
            ),
            "{text}"
        );
        assert!(text.ends_with("viewed fast: passed over 2500, detaches put off 40.00, made 32.00"), "{text}");
    }

    #[test]
    fn what_a_thread_counts_reaches_the_shared_counters_when_flushed() {
        // Other tests' lookups may be counted meanwhile: at least these.
        let before = N[C::WrapTree as usize].load(Ordering::Relaxed);
        for _ in 0..3 {
            tick(C::WrapTree);
        }
        flush();
        assert!(N[C::WrapTree as usize].load(Ordering::Relaxed) >= before + 3);
        for _ in 0..FLUSH_AT {
            tick(C::WrapTree);
        }
        assert!(N[C::WrapTree as usize].load(Ordering::Relaxed) >= before + 3 + u64::from(FLUSH_AT), "flushed by itself");
    }
}
