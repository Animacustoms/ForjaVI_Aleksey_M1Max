//! The first end-to-end shader through Metal Shader Converter (docs/metal/BINDING_SYNC.md,
//! "Measured: first end-to-end shader"), Mac side:
//!
//! 1. a GFX10 compute program (wave32, 64 threads) that reads a raw SRV and writes a raw
//!    UAV, both taken from a descriptor table, is emitted as DXIL by victory-shader with the
//!    Wine-mode options that matter here (write marks on, 32-lane host waves);
//! 2. the host root signature victory-gpu would make for it (pipeline/host.rs:565-690,
//!    :1039-1083) is written as MSC's JSON;
//! 3. `metal-shaderconverter` turns the DXIL into a metallib plus reflection;
//! 4. `smoke.desc` describes what the PE side needs: the entry point, the threadgroup size,
//!    the top-level argument buffer's size and each root parameter's offset there.
//!
//!   msc-smoke <out dir>
use std::fmt::Write as _;
use std::process::Command;

use victory_shader::emit::{HostShader, Options, emit_with};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::{Container, io, ir, resource, structure};

/// The program. s0 is the table's byte offset in the heap (user data 0), so the SRV is heap
/// slot 1 (table +0x20) and the UAV slot 2 (table +0x40). out[i] = 3 * in[i] + i.
const PROGRAM: [u32; 19] = [
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0502,
    0xFA00_0020, // s_load_dwordx4 s[20:23], s[4:5], 0x20
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    0x3420_0082, // v_lshlrev_b32 v16, 2, v0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE030_1000,
    0x8005_0210, // buffer_load_dword v2, v16, s[20:23], 0 offen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x1606_0483, // v_mul_u32_u24 v3, 3, v2
    0x4A06_0103, // v_add_nc_u32 v3, v3, v0
    0xE070_1000,
    0x800A_0310, // buffer_store_dword v3, v16, s[40:43], 0 offen
    0xBF81_0000, // s_endpgm
    0xBF80_0000, // s_nop (padding, never reached)
    0xBF80_0000,
    0xBF80_0000,
];
const THREADS: u32 = 64;

fn native() -> NativeProgram {
    let range = |kind, table_offset_dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![range(ResourceType::Srv, 8), range(ResourceType::Uav, 16)],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
            threads: [THREADS, 1, 1],
        }),
        code: PROGRAM.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn emit(native: &NativeProgram, options: Options) -> Result<HostShader, String> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).map_err(|e| e.to_string())?;
    let st = structure::structure(&p).map_err(|e| e.to_string())?;
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).map_err(|e| e.to_string())?;
    let io = io::raise(&p, native).map_err(|e| e.to_string())?;
    // An empty console container: the program arrives as a NativeProgram.
    let mut container = b"DXBC".to_vec();
    container.extend([0u8; 16]);
    container.extend(1u32.to_le_bytes());
    container.extend(32u32.to_le_bytes());
    container.extend(0u32.to_le_bytes());
    let c = Container::parse(&container).map_err(|e| e.to_string())?;
    emit_with(&c, native, &p, &st, &io, &res, options).map_err(|e| e.to_string())
}

/// A root parameter as victory-gpu declares it, in its order (pipeline/host.rs:565-690).
struct Param {
    /// What the PE side fills: "user_data", "root_cbv:<i>", "memory", "marks"...
    name: String,
    kind: &'static str,
    register: u32,
    space: u32,
    /// Root constants: their count.
    dwords: u32,
}

fn params(t: &HostShader) -> Vec<Param> {
    use victory_shader::emit::{
        MEMORY_SPACE, ROOT_CBV_SPACE, USER_DATA_SPACE, VIEW_MARKS, VIEW_WRITES,
    };
    let mut v = Vec::new();
    let d = t.user_data_dwords();
    if d > 0 {
        v.push(Param {
            name: "user_data".into(),
            kind: "IRRootParameterType32BitConstants",
            register: 0,
            space: USER_DATA_SPACE,
            dwords: d,
        });
    }
    for (slots, kind, n) in [
        (&t.root_cbvs, "IRRootParameterTypeCBV", "root_cbv"),
        (&t.root_srvs, "IRRootParameterTypeSRV", "root_srv"),
        (&t.root_uavs, "IRRootParameterTypeUAV", "root_uav"),
    ] {
        for &s in slots {
            v.push(Param {
                name: format!("{n}:{s}"),
                kind,
                register: u32::from(s),
                space: ROOT_CBV_SPACE,
                dwords: 0,
            });
        }
    }
    for (used, kind, register, n) in [
        (t.memory, "IRRootParameterTypeSRV", 0, "memory"),
        (
            t.memory_writes,
            "IRRootParameterTypeUAV",
            0,
            "memory_writes",
        ),
        (
            t.view_addresses,
            "IRRootParameterTypeSRV",
            1,
            "view_addresses",
        ),
    ] {
        if used {
            v.push(Param {
                name: n.into(),
                kind,
                register,
                space: MEMORY_SPACE,
                dwords: 0,
            });
        }
    }
    if t.view_marks {
        v.push(Param {
            name: "view_marks".into(),
            kind: "IRRootParameterTypeSRV",
            register: VIEW_MARKS,
            space: MEMORY_SPACE,
            dwords: 0,
        });
        v.push(Param {
            name: "view_writes".into(),
            kind: "IRRootParameterTypeUAV",
            register: VIEW_WRITES,
            space: MEMORY_SPACE,
            dwords: 0,
        });
    }
    v
}

fn root_signature_json(ps: &[Param]) -> String {
    let mut s = String::from("{\n  \"RootSignature\": {\n");
    // MSC 4.0b3 segfaults on "A | B" (and on a quoted number) here; a list of names works.
    s += "    \"Flags\": [\"IRRootSignatureFlagCBVSRVUAVHeapDirectlyIndexed\", \"IRRootSignatureFlagSamplerHeapDirectlyIndexed\"],\n";
    let _ = writeln!(
        s,
        "    \"NumParameters\": {},\n    \"NumStaticSamplers\": 0,\n    \"Parameters\": [",
        ps.len()
    );
    for (i, p) in ps.iter().enumerate() {
        let body = if p.dwords > 0 {
            format!(
                "\"Constants\": {{ \"Num32BitValues\": {}, \"RegisterSpace\": {}, \"ShaderRegister\": {} }}",
                p.dwords, p.space, p.register
            )
        } else {
            // DATA_VOLATILE, as victory-gpu declares its root views.
            format!(
                "\"Descriptor\": {{ \"Flags\": \"IRRootDescriptorFlagDataVolatile\", \"RegisterSpace\": {}, \"ShaderRegister\": {} }}",
                p.space, p.register
            )
        };
        let _ = writeln!(
            s,
            "      {{ {body}, \"ParameterType\": \"{}\", \"ShaderVisibility\": \"IRShaderVisibilityAll\" }}{}",
            p.kind,
            if i + 1 < ps.len() { "," } else { "" }
        );
    }
    s += "    ],\n    \"StaticSamplers\": []\n  },\n  \"version\": \"IRRootSignatureVersion_1_1\"\n}\n";
    s
}

/// The top-level argument buffer as MSC documents it (UM "Explicit layout via Root
/// Signatures"): root constants first (4-byte aligned), then 8 bytes per root argument
/// (8-byte aligned), in parameter order. Checked against the reflection's offsets below.
fn layout(ps: &[Param]) -> (Vec<u32>, u32) {
    let mut at = 0u32;
    let mut offsets = Vec::new();
    for p in ps {
        if p.dwords > 0 {
            at = at.next_multiple_of(4);
            offsets.push(at);
            at += 4 * p.dwords;
        } else {
            at = at.next_multiple_of(8);
            offsets.push(at);
            at += 8;
        }
    }
    (offsets, at.next_multiple_of(8))
}

/// `"key": value` numbers in the reflection's resource list, in order of appearance.
fn json_numbers(json: &str, key: &str) -> Vec<u64> {
    let pat = format!("\"{key}\"");
    json.match_indices(&pat)
        .filter_map(|(i, _)| {
            let rest = json[i + pat.len()..]
                .trim_start()
                .strip_prefix(':')?
                .trim_start();
            let n: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            n.parse().ok()
        })
        .collect()
}
fn json_string(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let i = json.find(&pat)?;
    let rest = json[i + pat.len()..]
        .trim_start()
        .strip_prefix(':')?
        .trim_start()
        .strip_prefix('"')?;
    Some(rest[..rest.find('"')?].to_string())
}

fn main() {
    let out = std::env::args().nth(1).expect("usage: msc-smoke <out dir>");
    std::fs::create_dir_all(&out).unwrap();
    // The Wine-mode options that change this program's bindings (shader_cache.rs:483-518):
    // write marks, and a host of 32-lane waves.
    let options = Options {
        view_marks: true,
        host_wave32: true,
        narrow_waves: true,
        ..Options::default()
    };
    let t = emit(&native(), options).unwrap_or_else(|e| panic!("not translated: {e}"));
    assert!(
        t.static_samplers.is_empty(),
        "static samplers are not handled by this smoke test"
    );
    std::fs::write(format!("{out}/smoke.dxil"), &t.dxil).unwrap();
    println!("DXIL: {} bytes; user data {:?}", t.dxil.len(), t.user_data);
    println!(
        "binds: root cbvs {:?} srvs {:?} uavs {:?} memory {} memory_writes {} view_addresses {} heap {} heap_writes {} view_marks {}",
        t.root_cbvs,
        t.root_srvs,
        t.root_uavs,
        t.memory,
        t.memory_writes,
        t.view_addresses,
        t.heap,
        t.heap_writes,
        t.view_marks
    );
    let ps = params(&t);
    std::fs::write(format!("{out}/rootsig.json"), root_signature_json(&ps)).unwrap();

    let msc = std::env::var("MSC").unwrap_or_else(|_| "metal-shaderconverter".into());
    let status = Command::new(&msc)
        .arg(format!("{out}/smoke.dxil"))
        .arg(format!("--root-signature={out}/rootsig.json"))
        .args([
            "--deployment-os=macOS",
            "--minimum-os-build-version=26.0.0",
            "--minimum-gpu-family=Apple9",
        ])
        .arg(format!("-o={out}/smoke.metallib"))
        .arg(format!(
            "--output-reflection-file={out}/smoke.reflection.json"
        ))
        .status()
        .expect("metal-shaderconverter");
    assert!(status.success(), "metal-shaderconverter failed: {status}");
    let refl = std::fs::read_to_string(format!("{out}/smoke.reflection.json")).unwrap();
    let entry = json_string(&refl, "EntryPoint").expect("no EntryPoint in the reflection");

    let (offsets, size) = layout(&ps);
    // The reflection lists top-level offsets; ours must be among them, in order.
    let reflected = json_numbers(&refl, "EltOffset");
    println!("reflection top-level offsets: {reflected:?}; ours: {offsets:?}");
    assert_eq!(
        reflected.iter().map(|&o| o as u32).collect::<Vec<_>>(),
        offsets,
        "the documented layout and the reflection disagree"
    );
    let tg: Vec<u64> = refl
        .find("\"tg_size\":[")
        .map(|i| &refl[i + 11..])
        .and_then(|r| r.split(']').next())
        .map(|r| r.split(',').filter_map(|n| n.trim().parse().ok()).collect())
        .unwrap_or_default();
    assert_eq!(
        tg.first().copied(),
        Some(u64::from(THREADS)),
        "threadgroup size in the reflection"
    );
    let mut desc = format!("entry {entry}\nthreads {THREADS} 1 1\ntop_level_bytes {size}\n");
    for (p, o) in ps.iter().zip(&offsets) {
        let _ = writeln!(
            desc,
            "param {} {o} {}",
            p.name,
            if p.dwords > 0 { p.dwords * 4 } else { 8 }
        );
    }
    // Heap slots the program reads and writes (its table at user data 0 = byte offset 0).
    desc += "slot srv 1\nslot uav 2\n";
    std::fs::write(format!("{out}/smoke.desc"), &desc).unwrap();
    print!("{desc}");
}
