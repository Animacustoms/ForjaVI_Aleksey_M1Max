//! DXIL to metallib with Apple's Metal Shader Converter, in this process
//! (`libmetalirconverter.dylib`, loaded when first needed, so the dylib still
//! loads where it is not installed). Settings as measured on GTA VI's whole
//! shader cache (docs/metal/DECISIONS.md D8): macOS 26, Apple9.

use std::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;
use victory_metal_proto::RootParam;

/// The entry point every converted shader gets.
pub const ENTRY: &str = "victory_main";
const ENTRY_C: &CStr = c"victory_main";
const GPU_APPLE9: u32 = 1009; // IRGPUFamilyApple9
const OS_MACOS: u32 = 0; // IROperatingSystem_macOS
const ROOT_SIGNATURE_1_1: u32 = 2; // IRRootSignatureVersion_1_1

#[repr(C)]
struct RootParameter1 {
    kind: u32,
    _pad: u32,
    /// The union: constants (register, space, count) or a descriptor
    /// (register, space, flags); VIctory uses no tables.
    u: [u32; 4],
    visibility: u32,
    _pad2: u32,
}

#[repr(C)]
struct RootSignatureDescriptor1 {
    num_parameters: u32,
    parameters: *const RootParameter1,
    num_static_samplers: u32,
    static_samplers: *const [u32; 13],
    flags: u32,
}

#[repr(C)]
struct Versioned {
    version: u32,
    desc: RootSignatureDescriptor1,
}

const _: () =
    assert!(std::mem::size_of::<RootParameter1>() == 32 && std::mem::size_of::<Versioned>() == 48);

type P = *mut c_void;

struct Api {
    object_from_dxil: unsafe extern "C" fn(*const u8, usize, u32) -> P,
    object_destroy: unsafe extern "C" fn(P),
    compiler_create: unsafe extern "C" fn() -> P,
    compiler_destroy: unsafe extern "C" fn(P),
    set_root_signature: unsafe extern "C" fn(P, P),
    set_gpu_family: unsafe extern "C" fn(P, u32),
    set_deployment: unsafe extern "C" fn(P, u32, *const c_char),
    set_entry: unsafe extern "C" fn(P, *const c_char),
    compile: unsafe extern "C" fn(P, *const c_char, P, *mut P) -> P,
    root_signature: unsafe extern "C" fn(*const Versioned, *mut P) -> P,
    root_signature_destroy: unsafe extern "C" fn(P),
    metallib_create: unsafe extern "C" fn() -> P,
    metallib_destroy: unsafe extern "C" fn(P),
    get_metallib: unsafe extern "C" fn(P, u32, P) -> bool,
    metallib_size: unsafe extern "C" fn(P) -> usize,
    metallib_bytes: unsafe extern "C" fn(P, *mut u8) -> usize,
    error_code: unsafe extern "C" fn(P) -> u32,
    error_destroy: unsafe extern "C" fn(P),
}

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> P;
    fn dlsym(handle: P, name: *const c_char) -> P;
}

#[allow(clippy::missing_transmute_annotations)] // each field names its signature
fn api() -> Result<&'static Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let mut handle = std::ptr::null_mut();
        for path in [
            c"libmetalirconverter.dylib",
            c"/usr/local/lib/libmetalirconverter.dylib",
        ] {
            // SAFETY: plain dlopen of Apple's library (RTLD_NOW | RTLD_LOCAL).
            handle = unsafe { dlopen(path.as_ptr(), 0x2 | 0x4) };
            if !handle.is_null() {
                break;
            }
        }
        if handle.is_null() {
            return Err(
                "libmetalirconverter.dylib not found (install Metal Shader Converter)".into(),
            );
        }
        macro_rules! sym {
            ($name:literal) => {{
                // SAFETY: looks up a function of the library just opened.
                let f = unsafe { dlsym(handle, $name.as_ptr()) };
                if f.is_null() {
                    return Err(format!("{:?} missing from libmetalirconverter", $name));
                }
                // SAFETY: the symbol is that C function; the field's type is its signature.
                unsafe { std::mem::transmute::<P, _>(f) }
            }};
        }
        Ok(Api {
            object_from_dxil: sym!(c"IRObjectCreateFromDXIL"),
            object_destroy: sym!(c"IRObjectDestroy"),
            compiler_create: sym!(c"IRCompilerCreate"),
            compiler_destroy: sym!(c"IRCompilerDestroy"),
            set_root_signature: sym!(c"IRCompilerSetGlobalRootSignature"),
            set_gpu_family: sym!(c"IRCompilerSetMinimumGPUFamily"),
            set_deployment: sym!(c"IRCompilerSetMinimumDeploymentTarget"),
            set_entry: sym!(c"IRCompilerSetEntryPointName"),
            compile: sym!(c"IRCompilerAllocCompileAndLink"),
            root_signature: sym!(c"IRRootSignatureCreateFromDescriptor"),
            root_signature_destroy: sym!(c"IRRootSignatureDestroy"),
            metallib_create: sym!(c"IRMetalLibBinaryCreate"),
            metallib_destroy: sym!(c"IRMetalLibBinaryDestroy"),
            get_metallib: sym!(c"IRObjectGetMetalLibBinary"),
            metallib_size: sym!(c"IRMetalLibGetBytecodeSize"),
            metallib_bytes: sym!(c"IRMetalLibGetBytecode"),
            error_code: sym!(c"IRErrorGetCode"),
            error_destroy: sym!(c"IRErrorDestroy"),
        })
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// The metallib of shader `dxil` for `stage` (`IRShaderStage`) with this
/// root signature.
pub fn convert(
    dxil: &[u8],
    stage: u32,
    flags: u32,
    params: impl Iterator<Item = RootParam>,
    samplers: &[u8],
) -> Result<Vec<u8>, String> {
    let api = api()?;
    let params: Vec<RootParameter1> = params
        .map(|p| RootParameter1 {
            kind: p.kind,
            _pad: 0,
            u: [p.register, p.space, p.value, 0],
            visibility: p.visibility,
            _pad2: 0,
        })
        .collect();
    let samplers: Vec<[u32; 13]> = samplers
        .as_chunks::<52>()
        .0
        .iter()
        .map(|c| {
            std::array::from_fn(|i| u32::from_le_bytes(c[4 * i..4 * i + 4].try_into().unwrap()))
        })
        .collect();
    let desc = Versioned {
        version: ROOT_SIGNATURE_1_1,
        desc: RootSignatureDescriptor1 {
            num_parameters: params.len() as u32,
            parameters: params.as_ptr(),
            num_static_samplers: samplers.len() as u32,
            static_samplers: samplers.as_ptr(),
            flags,
        },
    };
    // SAFETY: the converter's documented calls, each result checked, each
    // object destroyed once; the input arrays outlive the calls using them.
    unsafe {
        let mut err = std::ptr::null_mut();
        let root = (api.root_signature)(&desc, &mut err);
        if root.is_null() {
            let code = if err.is_null() {
                0
            } else {
                (api.error_code)(err)
            };
            if !err.is_null() {
                (api.error_destroy)(err);
            }
            return Err(format!("root signature refused (error {code})"));
        }
        let input = (api.object_from_dxil)(dxil.as_ptr(), dxil.len(), 0);
        let compiler = (api.compiler_create)();
        (api.set_root_signature)(compiler, root);
        (api.set_gpu_family)(compiler, GPU_APPLE9);
        (api.set_deployment)(compiler, OS_MACOS, c"26.0.0".as_ptr());
        (api.set_entry)(compiler, ENTRY_C.as_ptr());
        let mut err = std::ptr::null_mut();
        let out = (api.compile)(compiler, std::ptr::null(), input, &mut err);
        let result = if out.is_null() {
            let code = if err.is_null() {
                0
            } else {
                (api.error_code)(err)
            };
            Err(format!("conversion refused (error {code})"))
        } else {
            let lib = (api.metallib_create)();
            let r = if (api.get_metallib)(out, stage, lib) {
                let mut bytes = vec![0u8; (api.metallib_size)(lib)];
                (api.metallib_bytes)(lib, bytes.as_mut_ptr());
                Ok(bytes)
            } else {
                Err(format!(
                    "no metallib for stage {stage} in the converted object"
                ))
            };
            (api.metallib_destroy)(lib);
            (api.object_destroy)(out);
            r
        };
        if !err.is_null() {
            (api.error_destroy)(err);
        }
        (api.compiler_destroy)(compiler);
        (api.object_destroy)(input);
        (api.root_signature_destroy)(root);
        result
    }
}
