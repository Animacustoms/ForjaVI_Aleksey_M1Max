//! mac: the title's `DiscardResource` calls counted per frame
//! (`VICTORY_GPU=metal` with `VICTORY_METAL_GPU_TIMES` set), by the
//! resource's size and kind (render target, depth, other) and by whether a
//! call names whole subresources (no rectangles). The bridge loads and
//! stores every render pass attachment (store is never DontCare, and the
//! discard itself is ignored, `crate::list::discard_resource`): this says
//! how many passes' loads or stores a discard could spare. Log only.

use std::collections::HashMap;
use std::sync::Mutex;

/// What a discarded resource is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Kind {
    Target,
    Depth,
    Other,
}

impl Kind {
    /// From `D3D12_RESOURCE_FLAGS`: depth-stencil first, then render target.
    pub(crate) fn of_flags(flags: u32) -> Kind {
        if flags & 2 != 0 {
            Kind::Depth
        } else if flags & 1 != 0 {
            Kind::Target
        } else {
            Kind::Other
        }
    }

    fn name(self) -> &'static str {
        match self {
            Kind::Target => "target",
            Kind::Depth => "depth",
            Kind::Other => "other",
        }
    }
}

/// (width, height, kind) -> [calls, calls naming whole subresources].
type Counts = HashMap<(u64, u32, Kind), [u64; 2]>;

static COUNTS: Mutex<Option<Counts>> = Mutex::new(None);

/// Whether discards are counted: the Metal backend with GPU timing asked for.
#[cfg(windows)]
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::on() && std::env::var_os("VICTORY_METAL_GPU_TIMES").is_some())
}

#[cfg(not(windows))]
pub(crate) fn on() -> bool {
    false
}

/// Counts one `DiscardResource(resource, region)` of the title's.
#[cfg(windows)]
pub(crate) fn note_call(resource: crate::object::This, region: *const u32) {
    if !crate::resource::is_resource(resource) {
        note(0, 0, Kind::Other, region.is_null());
        return;
    }
    let (_, width, height, _, flags) = crate::resource::brief(resource);
    // D3D12_DISCARD_REGION starts with NumRects; none means whole subresources.
    // SAFETY: the title passes a whole region when it passes one.
    let whole = region.is_null() || unsafe { region.read_unaligned() } == 0;
    note(width, height, Kind::of_flags(flags), whole);
}

/// Counts a discard of a `width` x `height` resource of `kind`.
pub(crate) fn note(width: u64, height: u32, kind: Kind, whole: bool) {
    let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let c = counts
        .get_or_insert_with(HashMap::new)
        .entry((width, height, kind))
        .or_default();
    c[0] += 1;
    c[1] += u64::from(whole);
}

/// The counts since the last call, as a line: per frame, all discards and
/// those naming whole subresources, then the six most discarded sizes.
pub(crate) fn line(frames: f64) -> String {
    let counts = COUNTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_default();
    let frames = frames.max(1.0);
    let (all, whole) = counts
        .values()
        .fold((0, 0), |(a, w), c| (a + c[0], w + c[1]));
    let mut sizes: Vec<_> = counts.into_iter().collect();
    sizes.sort_by(|a, b| b.1[0].cmp(&a.1[0]).then(a.0.cmp(&b.0)));
    let mut out = format!(
        "{:.2}/frame, whole subresources {:.2}/frame",
        all as f64 / frames,
        whole as f64 / frames
    );
    for ((w, h, kind), c) in sizes.iter().take(6) {
        out.push_str(&format!(
            "; {w}x{h} {} {:.2} (whole {:.2})",
            kind.name(),
            c[0] as f64 / frames,
            c[1] as f64 / frames
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_come_from_the_flags() {
        assert_eq!(Kind::of_flags(0x1), Kind::Target);
        assert_eq!(Kind::of_flags(0x2), Kind::Depth);
        assert_eq!(Kind::of_flags(0x3), Kind::Depth);
        assert_eq!(Kind::of_flags(0x4), Kind::Other);
    }

    #[test]
    fn the_line_gives_sizes_per_frame_most_first() {
        // One test owns COUNTS: the line takes them all.
        let _ = line(1.0);
        for _ in 0..4 {
            note(853, 480, Kind::Target, true);
        }
        note(853, 480, Kind::Depth, false);
        note(853, 480, Kind::Depth, true);
        let text = line(2.0);
        assert_eq!(
            text,
            "3.00/frame, whole subresources 2.50/frame; 853x480 target 2.00 (whole 2.00); \
             853x480 depth 1.00 (whole 0.50)"
        );
        assert_eq!(line(1.0), "0.00/frame, whole subresources 0.00/frame");
    }
}
