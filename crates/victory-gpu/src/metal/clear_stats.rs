//! mac: why deferred clears were flushed (`VICTORY_METAL_GPU_TIMES` set, log
//! only): every 5 s an info line "metal clear flushes" with, per reason, the
//! deferred full-target clears flushed and the render passes they took
//! (`crate::list::metal`: clears of one size go into one pass), the clears
//! a draw's pass took as its load action instead (no pass of their own).
//! For telling what keeps clears from reaching their pass. (Leaving clears
//! deferred across compute dispatches, tried on 9 December, saved next to
//! nothing: a barrier with no resource flushes most of them.)

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Why a list flushed deferred clears.
#[derive(Clone, Copy)]
pub(crate) enum Why {
    /// The list closed (clears do not cross lists).
    Close,
    /// A compute dispatch.
    Dispatch,
    /// An indirect compute dispatch (the same).
    IndirectDispatch,
    /// A barrier with no resource.
    GlobalBarrier,
    /// A barrier on the cleared resource.
    ResourceBarrier,
    /// A clear of part of the same resource.
    PartialClear,
    /// A copy or resolve from or to the resource.
    Copy,
    /// A clear of the resource through an unordered view.
    UavClear,
    /// The console's pipeline sync.
    Sync,
    /// A pass began that does not draw to the cleared target.
    OtherPass,
}
const WHYS: usize = 10;
const NAMES: [&str; WHYS] = [
    "close",
    "dispatch",
    "indirect_dispatch",
    "global_barrier",
    "resource_barrier",
    "partial_clear",
    "copy",
    "uav_clear",
    "sync",
    "other_pass",
];

static CLEARS: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];
static PASSES: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];
static TAKEN: AtomicU64 = AtomicU64::new(0);

/// Whether the counts are kept and logged.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_METAL_GPU_TIMES").is_some())
}

/// `clears` deferred clears flushed for `why` in `passes` render passes.
pub(crate) fn flushed(why: Why, clears: u64, passes: u64) {
    if !on() {
        return;
    }
    CLEARS[why as usize].fetch_add(clears, Ordering::Relaxed);
    PASSES[why as usize].fetch_add(passes, Ordering::Relaxed);
    maybe_log();
}

/// A deferred clear became the load action of a pass that draws to its target.
pub(crate) fn taken() {
    if on() {
        TAKEN.fetch_add(1, Ordering::Relaxed);
    }
}

fn maybe_log() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let Ok(mut last) = LAST.try_lock() else { return };
    let now = Instant::now();
    match *last {
        None => {
            *last = Some(now);
            return;
        }
        Some(t) if now.duration_since(t) < Duration::from_secs(5) => return,
        Some(_) => *last = Some(now),
    }
    let mut line = String::new();
    for (i, name) in NAMES.iter().enumerate() {
        let (c, p) = (CLEARS[i].swap(0, Ordering::Relaxed), PASSES[i].swap(0, Ordering::Relaxed));
        if c != 0 {
            line.push_str(&format!(" {name} {c}/{p}"));
        }
    }
    tracing::info!(
        "metal clear flushes (5 s; clears/passes by reason):{}; taken by a draw's pass {}",
        if line.is_empty() { " none" } else { &line },
        TAKEN.swap(0, Ordering::Relaxed),
    );
}
