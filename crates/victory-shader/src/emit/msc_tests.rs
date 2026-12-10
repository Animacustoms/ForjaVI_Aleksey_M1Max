//! macOS port: the emitter's own DXIL through Apple's Metal Shader Converter
//! (`victory_metal_host::msc`, the code the native path converts with), where
//! the converter is installed (`/usr/local/lib/libmetalirconverter.dylib`, or
//! the copy D3DMetal ships on the library path); each test passes with a note
//! where it is not (`VICTORY_REQUIRE_MSC=1` makes that a failure, so a run
//! that has to check can say so). No game and no game data: the programs are
//! the emitter's own test fixtures.
//!
//! What the native path takes from the converter besides the metallib is its
//! reflection: a mesh draw whose group size the title recorded as 0 runs the
//! mesh stage's `numthreads` (`Converted::threads`, docs/metal/RENDER_PATH.md).
//! The emitter writes that number into its own hand-made DXIL metadata, so
//! the check is that the converter reads back what the emitter wrote.

use victory_metal_host::msc::{self, Converted};
use victory_metal_proto::{RootParam, STAGE_COMPUTE, STAGE_MESH};

/// The flags the game converts its graphics stages with
/// (`native_metal::send_stage`).
const GRAPHICS_FLAGS: u32 = 0xc01;

/// Whether the converter is installed; where it is not, a note, or with
/// `VICTORY_REQUIRE_MSC=1` a failure (a skipped test checks nothing).
fn installed() -> bool {
    let there = msc::library_path().is_some();
    if !there {
        assert!(
            std::env::var_os("VICTORY_REQUIRE_MSC").is_none(),
            "VICTORY_REQUIRE_MSC is set and Metal Shader Converter is not installed"
        );
        eprintln!("Metal Shader Converter is not installed: not checked");
    }
    there
}

/// Converts `dxil` as `stage` without root parameters, or `None` (and a
/// note) where the converter is not installed.
fn convert(dxil: &[u8], stage: u32) -> Option<Result<Converted, String>> {
    if !installed() {
        return None;
    }
    Some(msc::convert(
        dxil,
        stage,
        GRAPHICS_FLAGS,
        std::iter::empty(),
        &[],
        &[],
        false,
    ))
}

/// The converter reflects the emitter's mesh group size, whatever it is: the
/// native path draws a mesh dispatch of size 0 with it.
#[test]
fn the_converter_reflects_the_mesh_threads_the_emitter_wrote() {
    for threads in [32, 64, 96, 128] {
        let ms = super::tests::triangle_mesh_threads(super::tests::TRIANGLE, threads).unwrap();
        let Some(made) = convert(&ms.dxil, STAGE_MESH) else {
            return;
        };
        let made = made.unwrap_or_else(|e| panic!("{threads} threads: {e}"));
        assert_eq!(
            made.threads,
            Some([threads, 1, 1]),
            "{threads} threads: the converter's reflection"
        );
        assert!(!made.metallib.is_empty(), "{threads} threads: no metallib");
        // A mesh stage declares no payload (the amplification stage's).
        assert_eq!(made.emulation.payload_bytes, 0, "{threads} threads");
    }
}

/// The root parameters the host root signature declares for a translation
/// (`pipeline::host`, as `tools/metal/msc-smoke` lists them): its user data
/// as root constants, then its root SRVs, volatile.
fn root_params(l: &super::lower::Lowered) -> Vec<RootParam> {
    let dwords = l
        .user_data
        .iter()
        .map(|u| u.index + 1)
        .max()
        .unwrap_or(0)
        .next_multiple_of(4);
    let mut params = Vec::new();
    if dwords > 0 {
        params.push(RootParam {
            kind: RootParam::CONSTANTS,
            register: 0,
            space: super::USER_DATA_SPACE,
            value: dwords,
            visibility: 0,
        });
    }
    for &slot in &l.root_srvs {
        params.push(RootParam {
            kind: RootParam::SRV,
            register: u32::from(slot),
            space: super::ROOT_CBV_SPACE,
            value: 2, // D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
            visibility: 0,
        });
    }
    params
}

/// The converter takes the programs `Options::typed_gap` makes (the table
/// reads, shifts, masks, adds and the size subtract are plain DXIL) and
/// reflects their group; the GPU run of the same programs on folded views is
/// `tools/metal/msc-probes/run.sh fold`.
#[test]
fn the_converter_takes_the_typed_gap_programs() {
    for (typed, size) in [(true, true), (true, false), (false, true)] {
        let l = super::typed_buffer_tests::read_lowered(typed, size, true);
        if !installed() {
            return;
        }
        let made = msc::convert(
            &l.dxil,
            STAGE_COMPUTE,
            0xc00,
            root_params(&l).into_iter(),
            &[],
            &[],
            false,
        )
        .unwrap_or_else(|e| panic!("typed {typed}, size {size}: {e}"));
        assert_eq!(made.threads, Some([32, 1, 1]), "typed {typed}, size {size}");
    }
}

/// The converter takes a mesh program's compute form (`Options::mesh_pull`,
/// `VICTORY_METAL_MESH_PULL`) with the draw's record as a root SRV and the
/// scratch ring as a root UAV, reflecting the mesh program's thread group,
/// and its vertex program with the ring as a root SRV. With
/// `VICTORY_DXIL_OUT=<folder>` the metallibs are written there
/// (`pull_cs.metallib` and `pull_vs.metallib` of the triangle,
/// `pull_attr_cs.metallib` and `pull_attr_vs.metallib` of the one with an
/// attribute), for a run of them on the GPU with the bridge's own prep
/// kernel.
#[test]
fn the_converter_takes_a_pulled_mesh_program_and_its_vertex_program() {
    use super::tests::{TRIANGLE, half_output_mesh_with, triangle_mesh_with};
    use victory_metal_proto::STAGE_VERTEX;
    let options = super::Options { mesh_pull: true, ..Default::default() };
    let param = |kind, slot: u8| RootParam {
        kind,
        register: u32::from(slot),
        space: super::ROOT_CBV_SPACE,
        value: 2, // D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
        visibility: 0,
    };
    let programs = [
        ("pull", triangle_mesh_with(TRIANGLE, 128, options).unwrap(), 128, 16),
        ("pull_attr", half_output_mesh_with(options).unwrap(), 32, 32),
    ];
    for (name, pulled, threads, bytes) in programs {
        let (stride, vertex, compute) = super::pull_parts(&pulled.dxil).unwrap();
        assert_eq!(stride, bytes, "{name}");
        if !installed() {
            return;
        }
        let params = [param(RootParam::SRV, super::PULL_RECORD), param(RootParam::UAV, super::PULL_RING)];
        let cs = msc::convert(&compute, STAGE_COMPUTE, 0xc00, params.into_iter(), &[], &[], false)
            .unwrap_or_else(|e| panic!("{name}: the compute form: {e}"));
        assert_eq!(cs.threads, Some([threads, 1, 1]), "{name}");
        assert!(!cs.metallib.is_empty(), "{name}: no metallib");
        let params = [param(RootParam::SRV, super::PULL_RING)];
        let vs = msc::convert(&vertex, STAGE_VERTEX, GRAPHICS_FLAGS, params.into_iter(), &[], &[], false)
            .unwrap_or_else(|e| panic!("{name}: the vertex program: {e}"));
        assert!(!vs.metallib.is_empty(), "{name}: no vertex metallib");
        if let Some(dir) = std::env::var_os("VICTORY_DXIL_OUT") {
            let dir = std::path::Path::new(&dir);
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join(format!("{name}_cs.metallib")), &cs.metallib).unwrap();
            std::fs::write(dir.join(format!("{name}_vs.metallib")), &vs.metallib).unwrap();
        }
    }
}

/// With `VICTORY_DXIL_OUT=<folder>`: writes the emitter's one-triangle mesh
/// program (32 threads) as `emitted_ms.dxil`, for
/// `tools/metal/msc-smoke/run-mesh.sh`, which draws it through the native
/// path with the pixel stage of `tools/metal/msc-probes/hlsl/ps_flat.hlsl`. The triangle covers the
/// whole target. Without the variable the test checks nothing and passes.
#[test]
fn writes_the_emitters_mesh_program_for_the_wine_test() {
    let Some(dir) = std::env::var_os("VICTORY_DXIL_OUT") else {
        return;
    };
    let ms = super::tests::triangle_mesh_threads(super::tests::TRIANGLE, 32).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(std::path::Path::new(&dir).join("emitted_ms.dxil"), &ms.dxil).unwrap();
}

/// The converter takes the title-memory programs `Options::memory_quiet`,
/// `Options::memory_reuse` and `Options::memory_guard` make (a second
/// lookup in a block of its own, its entry's two dwords joined with the
/// first one's in phis and the handle made from the joined heap index; an
/// offset chosen by the miss), with the page table as a root SRV.
#[test]
fn the_converter_takes_the_shared_title_memory_lookups() {
    use super::lower::Mac;
    let quiet = Mac { memory_quiet: true, ..Default::default() };
    for (what, mac) in [
        ("quiet", quiet),
        ("reuse", Mac { memory_reuse: true, ..quiet }),
        ("guard", Mac { memory_guard: true, ..quiet }),
        ("all", Mac { memory_reuse: true, memory_guard: true, ..quiet }),
    ] {
        let l = super::lower::tests::two_title_memory_reads(0x10, mac);
        if !installed() {
            return;
        }
        let mut params = root_params(&l);
        params.push(RootParam {
            kind: RootParam::SRV,
            register: 0,
            space: super::MEMORY_SPACE,
            value: 2,
            visibility: 0,
        });
        let made = msc::convert(&l.dxil, STAGE_COMPUTE, 0xc00, params.into_iter(), &[], &[], false)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(made.threads, Some([1, 1, 1]), "{what}");
    }
}
