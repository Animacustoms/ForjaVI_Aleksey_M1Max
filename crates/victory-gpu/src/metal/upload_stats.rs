//! mac: what the frame line's `upload_ms` and `heap_sync` are made of
//! (`VICTORY_GPU=metal`). Both run on the thread that calls
//! `ExecuteCommandLists` (`super::queue::execute`), before a submission, so
//! their time is the GPU's idle time whenever the CPU side is the slower
//! one. Two info lines beside "metal frame summary", per frame:
//!
//! - "metal upload split": the look through the viewed textures, the first
//!   phase (trackers, dirty pages, and inside it the checksums of untracked
//!   memory, whole copies), the second (hashing and detiling, the wall time
//!   of the parallel part), the later looks of a frame for textures bound
//!   since (`refresh_untried`); the textures looked at, those with work, a
//!   first upload or an upload again, the upload commands; how many frames
//!   after its view was made a texture was first bound in a heap (what a
//!   background upload begun at the view's making would have had); and with
//!   `VICTORY_METAL_BG_REFRESH=1` the background look's own time and what
//!   the first submission of a frame waited for it.
//! - "metal heap sync split": the takings of told slots, the slots told,
//!   those whose record had changed (made again: to no view, to a view), and
//!   the time taking the marks, finding the mapped ranges, comparing and
//!   writing the changed ones (the wall time of the parallel part).
//!
//! Plain std; log only. A few clock reads a frame, so always on.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// The counters, in this order.
#[derive(Clone, Copy)]
pub(crate) enum C {
    /// `refresh_viewed`: its look through `VIEWED` (ns).
    ScanNs,
    /// Its first phase, `take_dirty` of each (ns), the checksums included.
    Phase1Ns,
    /// `sampled_sum` of untracked memory (ns), their number and bytes.
    SumNs,
    Sums,
    SumBytes,
    /// Its second phase, the parallel hashing and detiling (wall ns).
    DetileNs,
    /// `refresh_untried` whole (ns) and the textures it had work for.
    UntriedNs,
    UntriedTextures,
    /// Textures `refresh_viewed` looked at, those with work, of them never
    /// uploaded before and uploaded again.
    Looked,
    Work,
    First,
    Again,
    /// Upload commands recorded (a subresource or a band of rows each).
    Commands,
    /// `VICTORY_METAL_BG_REFRESH=1`: the background look's time (ns), the
    /// looks, and what a frame's first submission waited for one (ns).
    BgNs,
    BgLooks,
    BgWaitNs,
    /// Frames from a texture's view being made to its first slot in a heap:
    /// the same frame, the next, 2-3, 4-15, 16 or more later, and no view
    /// call seen for its memory (a placed view, or made before the table).
    Lead0,
    Lead1,
    Lead2,
    Lead4,
    Lead16,
    LeadUnknown,
    /// Heap syncs: takings of told slots, slots told (in mapped ranges),
    /// slots whose record changed, of them made no view and made a view.
    Takings,
    Told,
    Changed,
    Cleared,
    Written,
    /// Heap syncs: taking the marks, the mapped ranges, the comparing and
    /// the writing of the changed (wall ns of the parallel part).
    TakeNs,
    RangesNs,
    SyncNs,
    /// Of `SyncNs`, summed over the workers: the changed slots' writing.
    ChangedNs,
}

const COUNTERS: usize = C::ChangedNs as usize + 1;
static N: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

pub(crate) fn add(c: C, n: u64) {
    N[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// Adds the time since `since` to `c`.
pub(crate) fn since(c: C, since: std::time::Instant) {
    add(c, since.elapsed().as_nanos() as u64);
}

/// Texture memory whose shader resource view a call made, and the frame of
/// the (latest) call; taken at the texture's first slot in a heap.
static VIEWS_MADE: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);
/// Entries the table keeps: views made and never bound are forgotten past it.
const VIEWS_KEPT: usize = 1 << 16;

/// A shader resource view of the texture at `memory` was made by a call.
pub(crate) fn view_made(memory: usize) {
    let mut made = VIEWS_MADE.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(HashMap::new);
    if made.len() >= VIEWS_KEPT {
        made.clear();
    }
    made.insert(memory, crate::frame::current());
}

/// The texture at `memory`, never uploaded, takes its first slot in a heap.
pub(crate) fn first_bound(memory: usize) {
    let at = VIEWS_MADE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|m| m.remove(&memory));
    add(lead_bucket(at.map(|at| crate::frame::current().saturating_sub(at))), 1);
}

fn lead_bucket(frames: Option<u64>) -> C {
    match frames {
        None => C::LeadUnknown,
        Some(0) => C::Lead0,
        Some(1) => C::Lead1,
        Some(2..=3) => C::Lead2,
        Some(4..=15) => C::Lead4,
        Some(_) => C::Lead16,
    }
}

/// The counters since the last call.
fn take() -> [u64; COUNTERS] {
    std::array::from_fn(|i| N[i].swap(0, Ordering::Relaxed))
}

/// The two lines' texts for `frames` frames of `taken`.
fn lines(t: &[u64; COUNTERS], frames: f64) -> (String, String) {
    let frames = frames.max(1.0);
    let ms = |c: C| t[c as usize] as f64 / 1e6 / frames;
    let n = |c: C| t[c as usize] as f64 / frames;
    let upload = format!(
        "scan {:.2} ms, phase 1 {:.2} ms (of it checksums {:.2} ms: {:.1} textures, {:.2} MB), detile {:.2} ms, later looks {:.2} ms \
         ({:.1} textures); looked at {:.1}, with work {:.1} (first {:.1}, again {:.1}), commands {:.1}; first bound frames after \
         the view: same {:.2}, next {:.2}, 2-3 {:.2}, 4-15 {:.2}, 16+ {:.2}, no view call {:.2}; background look {:.2} ms/{:.2}, \
         waited for {:.2} ms",
        ms(C::ScanNs),
        ms(C::Phase1Ns),
        ms(C::SumNs),
        n(C::Sums),
        n(C::SumBytes) / 1048576.0,
        ms(C::DetileNs),
        ms(C::UntriedNs),
        n(C::UntriedTextures),
        n(C::Looked),
        n(C::Work),
        n(C::First),
        n(C::Again),
        n(C::Commands),
        n(C::Lead0),
        n(C::Lead1),
        n(C::Lead2),
        n(C::Lead4),
        n(C::Lead16),
        n(C::LeadUnknown),
        ms(C::BgNs),
        n(C::BgLooks),
        ms(C::BgWaitNs),
    );
    let heap = format!(
        "takings {:.1}, told {:.0}, changed {:.0} (to no view {:.0}, to a view {:.0}); take {:.2} ms, ranges {:.2} ms, compare and \
         write {:.2} ms (the changed ones {:.2} ms over the workers)",
        n(C::Takings),
        n(C::Told),
        n(C::Changed),
        n(C::Cleared),
        n(C::Written),
        ms(C::TakeNs),
        ms(C::RangesNs),
        ms(C::SyncNs),
        ms(C::ChangedNs),
    );
    (upload, heap)
}

/// Logs both lines for the `frames` frames since the last call.
pub(crate) fn log(frames: f64) {
    let (upload, heap) = lines(&take(), frames);
    tracing::info!("metal upload split (per frame): {upload}");
    tracing::info!("metal heap sync split (per frame): {heap}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lead_goes_to_its_bucket() {
        let bucket = |f| lead_bucket(f) as usize;
        assert_eq!(bucket(None), C::LeadUnknown as usize);
        assert_eq!(bucket(Some(0)), C::Lead0 as usize);
        assert_eq!(bucket(Some(1)), C::Lead1 as usize);
        assert_eq!(bucket(Some(3)), C::Lead2 as usize);
        assert_eq!(bucket(Some(15)), C::Lead4 as usize);
        assert_eq!(bucket(Some(16)), C::Lead16 as usize);
    }

    #[test]
    fn the_lines_give_each_part_per_frame() {
        let mut t = [0u64; COUNTERS];
        t[C::ScanNs as usize] = 4_000_000;
        t[C::Looked as usize] = 10;
        t[C::Told as usize] = 200;
        t[C::Changed as usize] = 50;
        t[C::SyncNs as usize] = 3_000_000;
        let (upload, heap) = lines(&t, 2.0);
        assert!(upload.starts_with("scan 2.00 ms, phase 1 0.00 ms"), "{upload}");
        assert!(upload.contains("looked at 5.0, with work 0.0"), "{upload}");
        assert!(heap.starts_with("takings 0.0, told 100, changed 25 "), "{heap}");
        assert!(heap.contains("compare and write 1.50 ms"), "{heap}");
    }
}
