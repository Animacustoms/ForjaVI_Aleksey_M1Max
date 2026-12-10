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
//! The line, "metal streaming split", beside "metal upload split" and "metal
//! heap sync split" (`super::upload_stats`), per frame: the wrap lookups by
//! how they were answered, the texture views by how they were found, the
//! upload queue's entries, the first uploads' hashing, and the subresources
//! and bands detiled block by block. Log only; plain std.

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
}

const SWITCHES: usize = Switch::DetileMacro as usize + 1;

/// Each switch's variable.
pub(crate) const NAMES: [&str; SWITCHES] = [
    "VICTORY_METAL_WRAP_DIR",
    "VICTORY_METAL_WRAP_CACHE",
    "VICTORY_METAL_UPLOAD_QUEUE",
    "VICTORY_METAL_HASH_ONE_PASS",
    "VICTORY_METAL_DETILE_MACRO",
];

/// The variable that turns on every switch not named itself.
pub(crate) const ALL: &str = "VICTORY_METAL_STREAM_FAST";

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
        let on = NAMES.map(|name| rule(std::env::var_os(name).as_deref(), all.as_deref()));
        // The detiler's switch is `victory_formats`' own.
        victory_formats::texture::set_macrotiles(on[Switch::DetileMacro as usize]);
        if all.is_some() || on.contains(&true) {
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
}

const COUNTERS: usize = C::Macro as usize + 1;
static N: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

pub(crate) fn add(c: C, n: u64) {
    N[c as usize].fetch_add(n, Ordering::Relaxed);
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
         {:.1}, again {:.1} ({:.2} MB); detiled block by block {:.1}",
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
    }

    /// What the run's switches are is what the environment's variables say
    /// (and is printed, to see what a test run was made with).
    #[test]
    fn the_switches_are_what_the_environment_says() {
        let all = std::env::var_os(ALL);
        for (i, name) in NAMES.iter().enumerate() {
            let said = rule(std::env::var_os(name).as_deref(), all.as_deref());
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
        let text = line(&t, 2.0);
        assert!(text.starts_with("wrap lookups 200 (cache 150, page directory 40, tree 10, no wrap 0); "), "{text}");
        assert!(text.contains("texture views 25 (the texture 0, kept 25, made 0.00)"), "{text}");
        assert!(text.contains("first uploads queued 5.0 (already queued 15.0)"), "{text}");
        assert!(text.contains("2.00 MB, page hashes in the same pass 0.0"), "{text}");
        assert!(text.ends_with("detiled block by block 3.0"), "{text}");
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
