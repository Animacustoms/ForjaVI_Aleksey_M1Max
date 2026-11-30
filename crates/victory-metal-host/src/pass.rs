//! Render passes on the native side ([`victory_metal_proto::Cmd::BeginPass`]
//! and the commands after it): the pass plan's targets, load and store
//! actions and clear values as an `MTLRenderPassDescriptor`, and the render
//! encoder's state before a draw (#30's depth and stencil states and
//! rasterizer settings, viewport, scissor). Targets are the bridge's own
//! textures ([`victory_metal_proto::Cmd::MakeTexture`]) until title textures
//! have native identity (#29).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLClearColor, MTLCullMode, MTLDepthClipMode, MTLDevice, MTLLibrary, MTLLoadAction,
    MTLMeshRenderPipelineDescriptor, MTLPipelineOption,
    MTLPixelFormat, MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLScissorRect, MTLStoreAction, MTLStorageMode, MTLTexture, MTLTextureDescriptor,
    MTLTextureType, MTLTextureUsage, MTLTriangleFillMode, MTLViewport, MTLWinding,
};
use std::collections::HashMap;
use victory_metal_proto::{PassColors, PassDepth, RenderState};

pub type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
pub type RenderEncoder = Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>;

/// A DXGI format as Metal's, color or depth, and whether it is depth.
fn format(dxgi: u32) -> Option<(MTLPixelFormat, bool)> {
    if let Some(f) = crate::render::color_format(dxgi) {
        return Some((f, false));
    }
    crate::render::depth_format(dxgi)
        .filter(|(d, _)| *d != MTLPixelFormat::Invalid)
        .map(|(d, _)| (d, true))
}

/// A 2D private texture of DXGI `dxgi`, usable as a render target and read
/// by shaders.
pub fn make_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    dxgi: u32,
    width: u32,
    height: u32,
) -> Result<Texture, String> {
    let (f, _) = format(dxgi).ok_or_else(|| format!("format {dxgi}"))?;
    let d = MTLTextureDescriptor::new();
    d.setTextureType(MTLTextureType::Type2D);
    d.setPixelFormat(f);
    // SAFETY: plain sizes.
    unsafe {
        d.setWidth(width as usize);
        d.setHeight(height as usize);
    }
    d.setStorageMode(MTLStorageMode::Private);
    d.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
    device
        .newTextureWithDescriptor(&d)
        .ok_or_else(|| "refused by Metal".to_string())
}

fn load(l: u32) -> MTLLoadAction {
    match l {
        1 => MTLLoadAction::Clear,
        2 => MTLLoadAction::DontCare,
        _ => MTLLoadAction::Load,
    }
}

fn store(s: u32) -> MTLStoreAction {
    if s == 1 {
        MTLStoreAction::DontCare
    } else {
        MTLStoreAction::Store
    }
}

/// The pass descriptor of `colors` and `depth` over `textures`.
pub fn descriptor(
    colors: PassColors<'_>,
    depth: Option<PassDepth>,
    textures: &HashMap<u32, Texture>,
) -> Result<Retained<MTLRenderPassDescriptor>, String> {
    if colors.len() > 8 {
        return Err(format!("{} color targets", colors.len()));
    }
    let get = |id: u32| textures.get(&id).ok_or_else(|| format!("unknown texture {id}"));
    let d = MTLRenderPassDescriptor::new();
    for (i, c) in colors.iter().enumerate() {
        let t = get(c.texture)?;
        // SAFETY: an index below 8.
        let a = unsafe { d.colorAttachments().objectAtIndexedSubscript(i) };
        a.setTexture(Some(t));
        a.setLoadAction(load(c.load));
        a.setStoreAction(store(c.store));
        let [red, green, blue, alpha] = c.clear.map(f64::from);
        a.setClearColor(MTLClearColor { red, green, blue, alpha });
    }
    if let Some(z) = depth {
        let t = get(z.texture)?;
        let a = d.depthAttachment();
        a.setTexture(Some(t));
        a.setLoadAction(load(z.load));
        a.setStoreAction(store(z.store));
        a.setClearDepth(f64::from(z.clear));
        if matches!(t.pixelFormat(), MTLPixelFormat::Depth32Float_Stencil8) {
            let s = d.stencilAttachment();
            s.setTexture(Some(t));
            s.setLoadAction(load(z.stencil_load));
            s.setStoreAction(store(z.store));
            s.setClearStencil(z.stencil_clear);
        }
    }
    Ok(d)
}

/// Render pipeline of `library`'s `vertex` and `fragment` for color
/// targets of DXGI `formats` (4 bytes each) and depth `depth` (0: none).
pub fn make_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    mesh: bool,
    formats: &[u8],
    depth: u32,
    vertex: &str,
    fragment: &str,
) -> Result<crate::render::RenderPipeline, String> {
    let f = |n: &str| {
        library
            .newFunctionWithName(&NSString::from_str(n))
            .ok_or_else(|| format!("no function {n}"))
    };
    let (z, s) = crate::render::depth_format(depth).ok_or_else(|| format!("depth format {depth}"))?;
    if mesh {
        let d = MTLMeshRenderPipelineDescriptor::new();
        let (m, fr) = (f(vertex)?, f(fragment)?);
        // SAFETY: live functions; attachment indices below 8.
        unsafe {
            d.setMeshFunction(Some(&m));
            d.setFragmentFunction(Some(&fr));
            for (i, c) in formats.as_chunks::<4>().0.iter().enumerate() {
                let dxgi = u32::from_le_bytes(*c);
                let pf = crate::render::color_format(dxgi).ok_or_else(|| format!("format {dxgi}"))?;
                d.colorAttachments().objectAtIndexedSubscript(i).setPixelFormat(pf);
            }
            d.setDepthAttachmentPixelFormat(z);
            d.setStencilAttachmentPixelFormat(s);
        }
        return device
            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(&d, MTLPipelineOption::None, None)
            .map_err(|e| e.localizedDescription().to_string());
    }
    let d = MTLRenderPipelineDescriptor::new();
    let (v, fr) = (f(vertex)?, f(fragment)?);
    d.setVertexFunction(Some(&v));
    d.setFragmentFunction(Some(&fr));
    for (i, c) in formats.as_chunks::<4>().0.iter().enumerate() {
        let dxgi = u32::from_le_bytes(*c);
        let pf = crate::render::color_format(dxgi).ok_or_else(|| format!("format {dxgi}"))?;
        // SAFETY: an index below 8 (checked by Metal when made).
        unsafe { d.colorAttachments().objectAtIndexedSubscript(i) }.setPixelFormat(pf);
    }
    d.setDepthAttachmentPixelFormat(z);
    d.setStencilAttachmentPixelFormat(s);
    device
        .newRenderPipelineStateWithDescriptor_error(&d)
        .map_err(|e| e.localizedDescription().to_string())
}

/// Sets `s` on `enc` (the pipeline and depth state looked up by the caller).
pub fn set_state(
    enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    s: &RenderState,
    pipeline: &crate::render::RenderPipeline,
    depth: Option<&crate::depth::State>,
) {
    enc.setRenderPipelineState(pipeline);
    if let Some(d) = depth {
        enc.setDepthStencilState(Some(d));
    }
    let r = &s.raster;
    enc.setTriangleFillMode(MTLTriangleFillMode(r.fill as usize));
    enc.setCullMode(MTLCullMode(r.cull as usize));
    enc.setFrontFacingWinding(MTLWinding(r.winding as usize));
    enc.setDepthClipMode(MTLDepthClipMode(r.clip as usize));
    enc.setDepthBias_slopeScale_clamp(r.bias, r.slope, r.clamp);
    let v = s.viewport.map(f64::from);
    enc.setViewport(MTLViewport {
        originX: v[0],
        originY: v[1],
        width: v[2],
        height: v[3],
        znear: v[4],
        zfar: v[5],
    });
    let [x, y, width, height] = s.scissor.map(|v| v as usize);
    enc.setScissorRect(MTLScissorRect { x, y, width, height });
    enc.setStencilReferenceValue(s.stencil_ref);
    let [red, green, blue, alpha] = s.blend;
    enc.setBlendColorRed_green_blue_alpha(red, green, blue, alpha);
}
