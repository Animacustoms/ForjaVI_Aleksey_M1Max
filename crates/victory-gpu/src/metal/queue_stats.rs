//! mac: `VICTORY_METAL_QUEUE_STATS=1`, how the title's work splits across its
//! queues (`VICTORY_GPU=metal`): every 5 s an info line "metal queue stats"
//! with, by queue type (graphics 0, compute 2, any other), the lists and
//! segments executed, their dispatches (indirect ones apart), draws, render
//! passes and barriers, the queue's fence Signals and Waits (those not met
//! when made apart), and the pieces the pump submits: by queue, joined
//! across queues, and the command buffers they became. For measuring what
//! the one Metal queue serialises (`super::queue`). Off by default; log only.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::stream::Kind;

/// Queue types the counts go by: graphics, compute, any other.
const TYPES: usize = 3;
const TYPE_NAMES: [&str; TYPES] = ["gfx", "compute", "other"];

/// Counts per queue type, in this order.
#[derive(Clone, Copy)]
enum C {
    Lists,
    Segments,
    Dispatches,
    IndirectDispatches,
    Draws,
    IndirectDraws,
    Passes,
    Barriers,
    Signals,
    Waits,
    WaitsHeld,
    Pieces,
}
const COUNTS: usize = 12;
const COUNT_NAMES: [&str; COUNTS] = [
    "lists",
    "segments",
    "dispatches",
    "indirect_dispatches",
    "draws",
    "indirect_draws",
    "passes",
    "barriers",
    "signals",
    "waits",
    "waits_held",
    "pieces",
];

static BY_TYPE: [[AtomicU64; COUNTS]; TYPES] = [const { [const { AtomicU64::new(0) }; COUNTS] }; TYPES];
/// Pieces of several queues' segments (`run_joined` with no one queue), and
/// command buffers made from pieces.
static JOINED: AtomicU64 = AtomicU64::new(0);
static COMMAND_BUFFERS: AtomicU64 = AtomicU64::new(0);

/// Whether the counts are kept and logged.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_METAL_QUEUE_STATS").is_ok_and(|v| !v.is_empty() && v != "0");
        if on {
            tracing::info!("VICTORY_METAL_QUEUE_STATS=1: a \"metal queue stats\" line every 5 s, by queue type");
        }
        on
    })
}

/// The counts' row for a queue of type `kind` (0 graphics, 2 compute).
fn row(kind: u32) -> usize {
    match kind {
        0 => 0,
        2 => 1,
        _ => 2,
    }
}

fn add(kind: u32, c: C, n: u64) {
    if n != 0 {
        BY_TYPE[row(kind)][c as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// The commands of one segment's stream words: dispatches, indirect
/// dispatches, draws, indirect draws, render passes, barriers.
pub(crate) fn tally(words: &[u64]) -> [u64; 6] {
    let mut out = [0u64; 6];
    let mut at = 0usize;
    while at < words.len() {
        let header = words[at];
        let (kind, len) = (header & 0xffff, ((header >> 16) & 0xffff) as usize);
        if len == 0 {
            break;
        }
        match kind {
            k if k == Kind::Dispatch as u64 => out[0] += 1,
            // Its first operand: 2 a dispatch, else a draw of a kind.
            k if k == Kind::Indirect as u64 => {
                if words.get(at + 1) == Some(&2) {
                    out[1] += 1;
                } else {
                    out[3] += 1;
                }
            }
            k if k == Kind::Draw as u64
                || k == Kind::DrawIndexed as u64
                || k == Kind::DrawMesh as u64
                || k == Kind::DrawGeometry as u64 =>
            {
                out[2] += 1;
            }
            k if k == Kind::Pass as u64 => out[4] += 1,
            k if k == Kind::Barrier as u64 => out[5] += 1,
            _ => {}
        }
        at += len;
    }
    out
}

/// `ExecuteCommandLists` on a queue of type `kind`: `lists` lists, whose
/// segments' stream words `segments` gives.
pub(crate) fn executed<'a>(kind: u32, lists: usize, segments: impl Iterator<Item = &'a [u64]>) {
    add(kind, C::Lists, lists as u64);
    let mut n = 0;
    let mut sum = [0u64; 6];
    for words in segments {
        n += 1;
        for (a, b) in sum.iter_mut().zip(tally(words)) {
            *a += b;
        }
    }
    add(kind, C::Segments, n);
    let counts = [C::Dispatches, C::IndirectDispatches, C::Draws, C::IndirectDraws, C::Passes, C::Barriers];
    for (c, x) in counts.into_iter().zip(sum) {
        add(kind, c, x);
    }
    maybe_log();
}

/// A fence Signal on a queue of type `kind`.
pub(crate) fn signal(kind: u32) {
    add(kind, C::Signals, 1);
}

/// A fence Wait on a queue of type `kind`: `held` when the value was not
/// there yet (the queue's later work waits).
pub(crate) fn wait(kind: u32, held: bool) {
    add(kind, C::Waits, 1);
    if held {
        add(kind, C::WaitsHeld, 1);
    }
}

/// A piece the pump submits: of one queue of type `kind`, or (`None`)
/// joined across queues.
pub(crate) fn piece(kind: Option<u32>) {
    match kind {
        Some(kind) => add(kind, C::Pieces, 1),
        None => {
            JOINED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// A command buffer made from a piece's segments.
pub(crate) fn command_buffer() {
    COMMAND_BUFFERS.fetch_add(1, Ordering::Relaxed);
}

/// The line, every 5 s, from whichever thread executes lists then.
fn maybe_log() {
    static LAST: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    let now = Instant::now();
    let frame = crate::frame::current();
    let frames = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let (since, first) = *last.get_or_insert((now, frame));
        if now.duration_since(since) < Duration::from_secs(5) {
            return;
        }
        *last = Some((now, frame));
        frame.saturating_sub(first)
    };
    tracing::info!("{}", line(frames));
}

/// "metal queue stats (5 s, N frames): gfx lists=.. ...; compute ...; other
/// ...; pieces joined=.. command_buffers=..", taking the counts.
fn line(frames: u64) -> String {
    let mut out = format!("metal queue stats (5 s, {frames} frames):");
    for (t, name) in TYPE_NAMES.iter().enumerate() {
        out.push_str(&format!(" {name}"));
        for (c, cname) in COUNT_NAMES.iter().enumerate() {
            out.push_str(&format!(" {cname}={}", BY_TYPE[t][c].swap(0, Ordering::Relaxed)));
        }
        out.push(';');
    }
    out.push_str(&format!(
        " pieces joined={} command_buffers={}",
        JOINED.swap(0, Ordering::Relaxed),
        COMMAND_BUFFERS.swap(0, Ordering::Relaxed)
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_is_tallied_by_command() {
        let h = |k: Kind, len: u64| k as u64 | (len << 16);
        let mut words = vec![h(Kind::Dispatch, 2), 0, h(Kind::Barrier, 1)];
        words.extend([h(Kind::Indirect, 3), 2, 0]);
        words.extend([h(Kind::Indirect, 3), 3, 0]);
        words.extend([h(Kind::Pass, 1), h(Kind::Draw, 2), 0, h(Kind::DrawMesh, 1)]);
        assert_eq!(tally(&words), [1, 1, 2, 1, 1, 1]);
    }
}
