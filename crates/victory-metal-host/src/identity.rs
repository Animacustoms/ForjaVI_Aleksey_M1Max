//! Texture identity, step 1: a probe that counts only
//! (`VICTORY_METAL_TEXTURES=1`, ottco-dev#29 item 1).
//!
//! D3DMetal makes its textures with `newTextureWithDescriptor:` (the spy's
//! hooks see every call). Native draws can use those `MTLTexture`s if each
//! is matched to the host texture it backs. Around each host texture it
//! makes, the PE side opens a key window in the ring header
//! ([`Shared::open_texture_window`]): a key and the D3D12 description. A
//! texture made while a window is open, whose descriptor matches that
//! description, belongs to that key. This counts how well that works: keys
//! with exactly one matching texture, with several, with only textures that
//! do not match, and textures made outside any window. The PE side counts
//! the windows it opened, so windows that got no texture are the
//! difference. Nothing is retained or changed.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use objc2::msg_send;
use objc2::runtime::AnyObject;
use victory_metal_proto::{Shared, TextureDesc};

/// Whether the probe is on.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_METAL_TEXTURES").is_ok_and(|v| v == "1"))
}

/// The shared memory's base, once the ring is served (0 before).
static BASE: AtomicUsize = AtomicUsize::new(0);

/// What an `MTLTextureDescriptor` asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Made {
    pub texture_type: usize,
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub array: usize,
    pub mips: usize,
    pub samples: usize,
    pub format: usize,
}

/// `MTLTextureType` values.
const CUBE: usize = 5;
const CUBE_ARRAY: usize = 6;
const TYPE_3D: usize = 7;

/// Whether `m` is a texture for host texture `d`: the same size, mips and
/// samples, and depth (3D) or layers (cubes count six each). The formats
/// are not compared (D3DMetal maps DXGI's its own way; they are counted).
pub fn matches(d: &TextureDesc, m: &Made) -> bool {
    let full_chain = |w: u32, h: u32| 32 - (w.max(h).max(1)).leading_zeros();
    let mips = if d.mips == 0 {
        full_chain(d.width, d.height)
    } else {
        d.mips
    };
    let layers = match m.texture_type {
        TYPE_3D => m.depth,
        CUBE | CUBE_ARRAY => 6 * m.array,
        _ => m.array,
    };
    m.width == d.width as usize
        && m.height == d.height.max(1) as usize
        && m.mips == mips as usize
        && m.samples == d.samples.max(1) as usize
        && layers == d.depth_or_array.max(1) as usize
}

#[derive(Default)]
struct Census {
    /// By key: textures made in its window that match, and that do not.
    keys: HashMap<u64, (u32, u32)>,
    /// Textures made with no window open, by creation kind.
    outside: [u64; 4],
    /// Made before the ring was served (the title's own start-up).
    before: u64,
    /// Matched (host DXGI format, `MTLPixelFormat`) pairs.
    formats: BTreeMap<(u32, usize), u64>,
    /// Mismatches logged so far.
    logged: u32,
    /// The highest key a texture was made in: keys are numbered from 1,
    /// so the windows that got none are about this less `keys.len()`.
    highest: u64,
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);
static MADE: AtomicU64 = AtomicU64::new(0);

/// The ring is served from `shared`: windows can be read now.
pub fn serve(shared: &Shared) {
    if !enabled() {
        return;
    }
    BASE.store(shared.base() as usize, Relaxed);
    eprintln!("victory-metal: texture identity probe on");
    let _ = std::thread::Builder::new()
        .name("victory-metal-identity".into())
        .spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(10));
                report();
            }
        });
}

/// D3DMetal is making a texture (`kind`: device, heap and offset, heap,
/// buffer) of descriptor `descriptor`.
pub fn made(kind: usize, descriptor: *mut c_void) {
    if !enabled() || descriptor.is_null() {
        return;
    }
    MADE.fetch_add(1, Relaxed);
    // SAFETY: a live MTLTextureDescriptor passed to the call being observed.
    let m = unsafe {
        let o = &*(descriptor as *const AnyObject);
        Made {
            texture_type: msg_send![o, textureType],
            width: msg_send![o, width],
            height: msg_send![o, height],
            depth: msg_send![o, depth],
            array: msg_send![o, arrayLength],
            mips: msg_send![o, mipmapLevelCount],
            samples: msg_send![o, sampleCount],
            format: msg_send![o, pixelFormat],
        }
    };
    let base = BASE.load(Relaxed);
    let window = (base != 0)
        .then(|| {
            // SAFETY: the base of the served shared memory, mapped for the
            // process's life.
            unsafe { Shared::new(base as *mut u8) }.texture_window()
        })
        .flatten();
    let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = census.get_or_insert_default();
    let Some((key, d)) = window else {
        if base == 0 {
            c.before += 1;
        } else {
            c.outside[kind.min(3)] += 1;
        }
        return;
    };
    c.highest = c.highest.max(key);
    let entry = c.keys.entry(key).or_default();
    if matches(&d, &m) {
        entry.0 += 1;
        *c.formats.entry((d.format, m.format)).or_default() += 1;
    } else {
        entry.1 += 1;
        if c.logged < 20 {
            c.logged += 1;
            eprintln!("victory-metal: texture identity: in window {key}, {d:?} but made {m:?}");
        }
    }
}

/// The census line.
fn report() {
    let census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = census.as_ref() else { return };
    let (mut one, mut several, mut wrong) = (0, 0, 0);
    for &(good, bad) in c.keys.values() {
        match (good, bad) {
            (1, _) => one += 1,
            (0, _) => wrong += 1,
            _ => several += 1,
        }
    }
    let mut formats: Vec<_> = c.formats.iter().collect();
    formats.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    let formats: Vec<String> = formats
        .iter()
        .take(24)
        .map(|((dxgi, mtl), n)| format!("{dxgi}->{mtl}: {n}"))
        .collect();
    eprintln!(
        "victory-metal: texture identity: {} made; windows with textures {}: one matching {one}, several matching {several}, only mismatches {wrong}; windows that got none {} (up to the last that got one); outside windows (device, heap+offset, heap, buffer) {:?}, before the ring {}; formats (DXGI->Metal) {}",
        MADE.load(Relaxed),
        c.keys.len(),
        c.highest.saturating_sub(c.keys.len() as u64),
        c.outside,
        c.before,
        formats.join(", ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(dimension: u32, w: u32, h: u32, layers: u32, mips: u32) -> TextureDesc {
        TextureDesc {
            dimension,
            width: w,
            height: h,
            depth_or_array: layers,
            mips,
            format: 28,
            samples: 1,
            flags: 0,
        }
    }

    fn made(
        texture_type: usize,
        w: usize,
        h: usize,
        depth: usize,
        array: usize,
        mips: usize,
    ) -> Made {
        Made {
            texture_type,
            width: w,
            height: h,
            depth,
            array,
            mips,
            samples: 1,
            format: 70,
        }
    }

    /// Size, mips (0: the full chain), layers (3D depth, cubes six each)
    /// and samples must agree; the format is not compared.
    #[test]
    fn descriptors_match_their_host_texture() {
        let d = desc(3, 1920, 1080, 1, 0);
        assert!(matches(&d, &made(2, 1920, 1080, 1, 1, 11)));
        assert!(!matches(&d, &made(2, 1920, 1080, 1, 1, 1)));
        assert!(!matches(&d, &made(2, 960, 540, 1, 1, 11)));
        // A cube is an array of six on the D3D12 side.
        assert!(matches(
            &desc(3, 256, 256, 6, 1),
            &made(CUBE, 256, 256, 1, 1, 1)
        ));
        assert!(matches(
            &desc(3, 256, 256, 12, 1),
            &made(CUBE_ARRAY, 256, 256, 1, 2, 1)
        ));
        assert!(matches(&desc(3, 64, 64, 4, 1), &made(3, 64, 64, 1, 4, 1)));
        assert!(matches(
            &desc(4, 32, 32, 16, 1),
            &made(TYPE_3D, 32, 32, 16, 1, 1)
        ));
        assert!(!matches(
            &desc(4, 32, 32, 16, 1),
            &made(TYPE_3D, 32, 32, 8, 1, 1)
        ));
        // A 1D texture has height 1 on both sides.
        assert!(matches(&desc(2, 512, 1, 1, 1), &made(0, 512, 1, 1, 1, 1)));
        let mut ms = desc(3, 1280, 720, 1, 1);
        ms.samples = 4;
        assert!(!matches(&ms, &made(4, 1280, 720, 1, 1, 1)));
    }
}
