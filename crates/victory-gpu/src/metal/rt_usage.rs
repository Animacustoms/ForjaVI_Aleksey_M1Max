//! mac: a census of the render targets that could be made without
//! `MTLTextureUsageShaderWrite` and `MTLTextureUsagePixelFormatView`
//! (`VICTORY_GPU=metal` with `VICTORY_METAL_GPU_TIMES` set). Apple GPUs
//! compress a texture losslessly only when its usage has neither, and the
//! backend gives every single-sample colour render target both
//! (`texture::make`, `texture::usage_for`). A candidate is a single-sample
//! colour render target made for a resource without unordered access; what
//! would have needed either flag is counted per texture, once: a resource
//! with unordered access over the same memory (aliasing), an unordered view
//! or clear of it, a view in another format than its own or its sRGB twin
//! (Metal's validation refuses even RGBA8 as BGRA8 without pixel format
//! views on an M1 Max; another type, levels, slices or swizzle need
//! neither), or a remake for more usage.
//!
//! With `VICTORY_METAL_RT_LAZY_USAGE=1` (off until measured) candidates are
//! made without both flags, and the first of those needs promotes one
//! (`texture::promote`): [`lazy`], and the counts [`lazy_line`] gives.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use super::format::mtl;

/// What would have needed shader write or pixel format views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Need {
    AliasedUav = 0,
    Uav = 1,
    View = 2,
    Remade = 3,
}

const NEEDS: usize = 4;
const NAMES: [&str; NEEDS] = [
    "aliased UAV",
    "UAV view or clear",
    "a view of another layout",
    "remade",
];
/// A texture's census bits: this one marks a candidate, the low ones its needs.
pub(crate) const CANDIDATE: u8 = 0x80;

struct Rt {
    width: u32,
    height: u32,
    format: u64,
    bytes: u64,
    needs: u8,
}

/// Live candidates by texture handle.
static RTS: Mutex<Option<HashMap<u64, Rt>>> = Mutex::new(None);
/// Candidates' first needs since the last line, by need.
static FIRST: [AtomicU64; NEEDS] = [const { AtomicU64::new(0) }; NEEDS];

/// Whether the census runs: the Metal backend with GPU timing asked for.
#[cfg(windows)]
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::on() && std::env::var_os("VICTORY_METAL_GPU_TIMES").is_some())
}

#[cfg(not(windows))]
pub(crate) fn on() -> bool {
    false
}

/// Whether a texture made for a resource with D3D12 `flags`, `samples`
/// samples, in Metal format `format`, with no usage taken over from an
/// earlier texture of its memory (`more`), is a candidate.
pub(crate) fn candidate(flags: u32, samples: u32, format: u64, more: u64) -> bool {
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    flags & RENDER_TARGET != 0
        && flags & (DEPTH | UNORDERED) == 0
        && samples <= 1
        && more == 0
        && format != mtl::RGB9E5_FLOAT
        && !super::format::compressed(format)
}

/// Whether a view in `view` of a texture in `of` needs pixel format views:
/// any format but its own and its sRGB twin (RGBA8 as BGRA8 too).
pub(crate) fn layout_view(of: u64, view: u64) -> bool {
    const TWINS: [(u64, u64); 2] = [
        (mtl::RGBA8_UNORM, mtl::RGBA8_UNORM_SRGB),
        (mtl::BGRA8_UNORM, mtl::BGRA8_UNORM_SRGB),
    ];
    if of == view || TWINS.iter().any(|&(a, b)| (of, view) == (a, b) || (of, view) == (b, a)) {
        return false;
    }
    !(super::format::compressed(of)
        && super::format::view_class(of) == super::format::view_class(view))
}

/// Bytes per pixel of an uncompressed Metal format, by the ranges
/// `MTLPixelFormat` numbers its formats in (8, 16, 32, 64 and 128 bits); 0
/// for others.
fn pixel_bytes(format: u64) -> u64 {
    match format {
        1..=19 => 1,
        20..=49 => 2,
        50..=99 => 4,
        100..=119 => 8,
        120..=129 => 16,
        _ => 0,
    }
}

/// Whether candidates are made without shader write and pixel format views
/// and promoted at their first need (`VICTORY_METAL_RT_LAZY_USAGE=1`).
#[cfg(windows)]
pub(crate) fn lazy() -> bool {
    super::on() && crate::mac_switches::rt_lazy_usage()
}

#[cfg(not(windows))]
pub(crate) fn lazy() -> bool {
    false
}

/// Since the start: candidates made lazily (count, bytes), promoted
/// (count, bytes, and count by need), promotions refused, and the slots
/// rewritten after promotions with the time spent waiting for their copies.
static LAZY_MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PROMOTED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PROMOTED_BY: [AtomicU64; NEEDS] = [const { AtomicU64::new(0) }; NEEDS];
static REFUSED: AtomicU64 = AtomicU64::new(0);
static REPOINTED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The memory of `width` x `height` x `layers` texels of `format`.
pub(crate) fn bytes_of(width: u32, height: u32, layers: u32, format: u64) -> u64 {
    u64::from(width) * u64::from(height) * u64::from(layers.max(1)) * pixel_bytes(format)
}

/// Counts a candidate of `bytes` made without both flags.
pub(crate) fn note_lazy(bytes: u64) {
    LAZY_MADE[0].fetch_add(1, Ordering::Relaxed);
    LAZY_MADE[1].fetch_add(bytes, Ordering::Relaxed);
}

/// Counts a promotion of a texture of `bytes` for `need`.
pub(crate) fn note_promoted(need: Need, bytes: u64) {
    PROMOTED[0].fetch_add(1, Ordering::Relaxed);
    PROMOTED[1].fetch_add(bytes, Ordering::Relaxed);
    PROMOTED_BY[need as usize].fetch_add(1, Ordering::Relaxed);
}

/// Counts a promotion that could not be made.
pub(crate) fn note_refused() {
    REFUSED.fetch_add(1, Ordering::Relaxed);
}

/// Counts `slots` rewritten after promotions, `wait_ns` spent waiting for
/// their copies first.
pub(crate) fn note_repointed(slots: u64, wait_ns: u64) {
    REPOINTED[0].fetch_add(slots, Ordering::Relaxed);
    REPOINTED[1].fetch_add(wait_ns, Ordering::Relaxed);
}

/// The lazy candidates as a line, since the start.
pub(crate) fn lazy_line() -> String {
    let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
    let mut out = format!(
        "made without both {} ({:.0} MB), promoted {} ({:.0} MB:",
        LAZY_MADE[0].load(Ordering::Relaxed),
        mb(LAZY_MADE[1].load(Ordering::Relaxed)),
        PROMOTED[0].load(Ordering::Relaxed),
        mb(PROMOTED[1].load(Ordering::Relaxed)),
    );
    for (n, by) in PROMOTED_BY.iter().enumerate() {
        out.push_str(&format!(" {} {},", NAMES[n], by.load(Ordering::Relaxed)));
    }
    out.pop();
    out.push_str(&format!(
        "), refused {}; slots rewritten {} after {:.1} ms waiting for the copies",
        REFUSED.load(Ordering::Relaxed),
        REPOINTED[0].load(Ordering::Relaxed),
        REPOINTED[1].load(Ordering::Relaxed) as f64 / 1e6,
    ));
    out
}

/// Lists candidate `handle`, `width` x `height` x `layers` in `format`.
pub(crate) fn note_made(handle: u64, width: u32, height: u32, layers: u32, format: u64) {
    let bytes = bytes_of(width, height, layers, format);
    let mut rts = RTS.lock().unwrap_or_else(|e| e.into_inner());
    rts.get_or_insert_with(HashMap::new).insert(
        handle,
        Rt {
            width,
            height,
            format,
            bytes,
            needs: 0,
        },
    );
}

/// Takes texture `handle` off the list (released).
pub(crate) fn note_gone(handle: u64) {
    let mut rts = RTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = rts.as_mut() {
        m.remove(&handle);
    }
}

/// Counts `need` of texture `handle` whose census bits are `bits`: once per
/// candidate and need.
pub(crate) fn note_need(handle: u64, bits: &AtomicU8, need: Need) {
    let bit = 1u8 << need as u8;
    let old = bits.fetch_or(bit, Ordering::Relaxed);
    if old & CANDIDATE == 0 || old & bit != 0 {
        return;
    }
    FIRST[need as usize].fetch_add(1, Ordering::Relaxed);
    let mut rts = RTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rt) = rts.as_mut().and_then(|m| m.get_mut(&handle)) {
        rt.needs |= bit;
    }
}

/// The live candidates as a line: how many and their memory, those with no
/// need and with each, the first needs since the last line, and the eight
/// sizes and formats with the most memory.
pub(crate) fn line() -> String {
    let rts = RTS.lock().unwrap_or_else(|e| e.into_inner());
    let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
    let (mut all, mut all_b, mut none, mut none_b) = (0u64, 0u64, 0u64, 0u64);
    let mut by_need = [(0u64, 0u64); NEEDS];
    // (width, height, format) -> [textures, bytes, textures with no need].
    let mut sizes: HashMap<(u32, u32, u64), [u64; 3]> = HashMap::new();
    for rt in rts.iter().flat_map(|m| m.values()) {
        all += 1;
        all_b += rt.bytes;
        if rt.needs == 0 {
            none += 1;
            none_b += rt.bytes;
        }
        for (n, b) in by_need.iter_mut().enumerate() {
            if rt.needs & (1 << n) != 0 {
                b.0 += 1;
                b.1 += rt.bytes;
            }
        }
        let s = sizes.entry((rt.width, rt.height, rt.format)).or_default();
        s[0] += 1;
        s[1] += rt.bytes;
        s[2] += u64::from(rt.needs == 0);
    }
    drop(rts);
    let mut out = format!(
        "candidates {all} ({:.0} MB), without a need {none} ({:.0} MB); with",
        mb(all_b),
        mb(none_b)
    );
    for (n, (count, bytes)) in by_need.iter().enumerate() {
        out.push_str(&format!(" {} {count} ({:.0} MB),", NAMES[n], mb(*bytes)));
    }
    out.push_str(" first in this window:");
    for (n, first) in FIRST.iter().enumerate() {
        out.push_str(&format!(
            " {} {},",
            NAMES[n],
            first.swap(0, Ordering::Relaxed)
        ));
    }
    out.pop();
    let mut sizes: Vec<_> = sizes.into_iter().collect();
    sizes.sort_by(|a, b| b.1[1].cmp(&a.1[1]).then(a.0.cmp(&b.0)));
    out.push_str("; most memory:");
    for ((w, h, f), s) in sizes.iter().take(8) {
        out.push_str(&format!(
            " {w}x{h} format {f} {} ({:.1} MB, without a need {});",
            s[0],
            mb(s[1]),
            s[2]
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidates_are_plain_colour_targets() {
        assert!(candidate(1, 1, mtl::RGBA16_FLOAT, 0));
        assert!(
            !candidate(1 | 4, 1, mtl::RGBA16_FLOAT, 0),
            "unordered access"
        );
        assert!(!candidate(2, 1, mtl::DEPTH32_FLOAT, 0), "depth");
        assert!(!candidate(1, 4, mtl::RGBA16_FLOAT, 0), "multisample");
        assert!(!candidate(1, 1, mtl::RGBA16_FLOAT, 1 | 0x10), "remade");
        assert!(!candidate(0, 1, mtl::RGBA16_FLOAT, 0), "not a target");
        assert!(!candidate(1, 1, mtl::RGB9E5_FLOAT, 0));
    }

    #[test]
    fn views_of_another_layout_need_the_flag() {
        assert!(!layout_view(mtl::RGBA16_FLOAT, mtl::RGBA16_FLOAT));
        assert!(!layout_view(mtl::RGBA8_UNORM, mtl::RGBA8_UNORM_SRGB));
        assert!(!layout_view(mtl::BGRA8_UNORM_SRGB, mtl::BGRA8_UNORM));
        // Metal's validation: "texture usage (0x05) doesn't specify
        // MTLTextureUsagePixelFormatView" for RGBA8 viewed as BGRA8.
        assert!(layout_view(mtl::RGBA8_UNORM, mtl::BGRA8_UNORM));
        assert!(layout_view(mtl::RGBA8_UNORM, mtl::BGRA8_UNORM_SRGB));
        assert!(!layout_view(mtl::BC1_RGBA, mtl::BC1_RGBA_SRGB));
        assert!(layout_view(mtl::RGBA16_FLOAT, mtl::RG32_UINT));
        assert!(layout_view(mtl::R32_FLOAT, mtl::R32_UINT));
        assert!(layout_view(mtl::RGBA8_UNORM, mtl::R32_UINT));
    }

    #[test]
    fn the_lazy_line_counts_promotions_by_need() {
        note_lazy(4 << 20);
        note_promoted(Need::Uav, 1 << 20);
        let text = lazy_line();
        assert!(text.contains("promoted 1 (1 MB: aliased UAV 0, UAV view or clear 1, a view of another layout 0, remade 0)"), "{text}");
        assert!(text.contains("refused 0"), "{text}");
    }

    #[test]
    fn the_line_counts_each_need_once() {
        // One test owns the statics.
        let bits = [
            AtomicU8::new(CANDIDATE),
            AtomicU8::new(CANDIDATE),
            AtomicU8::new(0),
        ];
        note_made(1, 853, 480, 1, mtl::RGBA16_FLOAT);
        note_made(2, 1280, 720, 1, mtl::RGBA8_UNORM);
        note_need(1, &bits[0], Need::View);
        note_need(1, &bits[0], Need::View);
        note_need(3, &bits[2], Need::Uav);
        let text = line();
        assert!(
            text.starts_with(
                "candidates 2 (7 MB), without a need 1 (4 MB); with aliased UAV 0 (0 MB),"
            ),
            "{text}"
        );
        assert!(
            text.contains("a view of another layout 1 (3 MB),"),
            "{text}"
        );
        assert!(text.contains("first in this window: aliased UAV 0, UAV view or clear 0, a view of another layout 1, remade 0;"), "{text}");
        assert!(text.ends_with("most memory: 1280x720 format 70 1 (3.5 MB, without a need 1); 853x480 format 115 1 (3.1 MB, without a need 0);"), "{text}");
        assert!(
            line().contains("a view of another layout 0, remade 0;"),
            "first needs are counted once"
        );
        note_gone(1);
        note_gone(2);
        assert!(line().starts_with("candidates 0 (0 MB)"));
    }
}
