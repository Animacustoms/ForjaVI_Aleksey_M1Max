//! mac: where the CPU side of a frame waits or works outside the GPU's
//! command buffers (`VICTORY_GPU=metal`), summed per kind for the frame
//! line ("metal frame summary", [`super::Metal::present`]). Together with
//! the bridge's `VICTORY_METAL_CPU_TIMES=1` line (present GPU time, GPU idle,
//! submit, residency commits per frame) it splits `frame_ms - gpu_ms`.
//! Plain std, so its tests run everywhere; log only.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// What a span of CPU time was spent on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    /// `descriptor::sync_heaps` in `queue::execute`, on the submitting thread.
    HeapSync,
    /// A draw or dispatch waiting for a pipeline still being made
    /// (`pipeline::make`, within `VICTORY_PIPELINE_WAIT_MS`).
    Pipeline,
    /// A present waiting for the one before it to be handed to the bridge
    /// (`queue::present`, at most one pending).
    PresentQueue,
    /// The present that checks the drawable's size (every `REFIT` frames, or
    /// with no layer yet) draining the submit worker first (`flush_submits`).
    RefitFlush,
    /// An unmapping waiting for all submitted GPU work (`memory::wait_for_gpu`).
    Drain,
    /// The title's memory calls (`xmem`) waiting for a serial
    /// (`victory_gpu::metal_wait_serial`).
    Xmem,
    /// The bridge's present waiting for a drawable (`[layer nextDrawable]`).
    Drawable,
}

const KINDS: usize = 7;

/// The kinds in the order [`take`] gives them, with their names in the frame line.
pub(crate) const NAMES: [&str; KINDS] = [
    "heap_sync",
    "pipeline_wait",
    "present_queue",
    "refit_flush",
    "drain",
    "xmem_wait",
    "drawable_wait",
];

static NS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static COUNT: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// Adds one span of `kind`.
pub(crate) fn add(kind: Wait, spent: Duration) {
    let i = kind as usize;
    NS[i].fetch_add(spent.as_nanos() as u64, Ordering::Relaxed);
    COUNT[i].fetch_add(1, Ordering::Relaxed);
}

/// Each kind's (time in ns, spans) since the last call, in [`NAMES`] order.
pub(crate) fn take() -> [(u64, u64); KINDS] {
    std::array::from_fn(|i| {
        (
            NS[i].swap(0, Ordering::Relaxed),
            COUNT[i].swap(0, Ordering::Relaxed),
        )
    })
}

/// The frame line's part: per frame, each kind's milliseconds and spans.
pub(crate) fn line(taken: &[(u64, u64); KINDS], frames: f64) -> String {
    let frames = frames.max(1.0);
    let mut out = String::new();
    for (name, &(ns, n)) in NAMES.iter().zip(taken) {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&format!(
            "{name} {:.2} ms/{:.2}",
            ns as f64 / 1e6 / frames,
            n as f64 / frames
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_are_summed_per_kind() {
        // A GPU test running beside this one may add spans too: at least these.
        add(Wait::Drain, Duration::from_millis(3));
        add(Wait::Drain, Duration::from_millis(1));
        add(Wait::Drawable, Duration::from_micros(500));
        let taken = take();
        let (ns, n) = taken[Wait::Drain as usize];
        assert!(ns >= 4_000_000 && n >= 2, "{ns} ns in {n}");
        let (ns, n) = taken[Wait::Drawable as usize];
        assert!(ns >= 500_000 && n >= 1, "{ns} ns in {n}");
    }

    #[test]
    fn the_line_gives_each_kind_per_frame() {
        let mut taken = [(0, 0); KINDS];
        taken[Wait::Pipeline as usize] = (6_000_000, 4);
        let text = line(&taken, 2.0);
        assert!(
            text.starts_with("heap_sync 0.00 ms/0.00 pipeline_wait 3.00 ms/2.00 "),
            "{text}"
        );
        assert!(text.ends_with("drawable_wait 0.00 ms/0.00"), "{text}");
    }
}
