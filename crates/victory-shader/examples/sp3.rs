//! A console shader container's native GFX10 programs as SP3 text, to read
//! what a costly pipeline runs (`VICTORY_METAL_GPU_TIMES`' "metal compute
//! pipeline" line names its container's hash):
//!
//! ```text
//! cargo run -p victory-shader --example sp3 -- <container>
//! ```
//!
//! The container is one the title passed, as `VICTORY_SPILL_SHADERS=1` keeps
//! it: `<folder>/<hash[..2]>/<hash>.bin`, whose first 16 hex digits are the
//! hash in the log. Its text is game data: it goes to the terminal, never
//! into the repository (`docs/asset-policy.md`).

use victory_shader::native::StageIo;
use victory_shader::{Container, FourCC, gfx10, native_programs};

fn main() {
    let Some(path) = std::env::args_os().nth(1) else {
        eprintln!("usage: sp3 <shader container>");
        std::process::exit(2);
    };
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) => fail(&format!("{}: {e}", path.to_string_lossy())),
    };
    let container =
        Container::parse(&bytes).unwrap_or_else(|e| fail(&format!("not a container: {e}")));
    let Some(part) = container
        .part(FourCC::DXIL)
        .or(container.part(FourCC::ACCC))
    else {
        fail("no DXIL part");
    };
    let programs =
        native_programs(part.data).unwrap_or_else(|e| fail(&format!("no native programs: {e}")));
    if programs.is_empty() {
        fail("no native programs");
    }
    for p in &programs {
        let mut header = format!(
            "; {:?} wave{} vgprs {} code {} bytes",
            p.stage,
            if p.wave64 { 64 } else { 32 },
            p.vgprs,
            p.code.len()
        );
        if let StageIo::Cs(cs) = &p.io {
            let [x, y, z] = cs.threads;
            header += &format!(" threads {x}x{y}x{z} rsrc2 {:#010x}", cs.rsrc2);
        }
        println!("{header}");
        match gfx10::decode(&p.patched_code()) {
            Ok(code) => {
                for i in &code {
                    println!("label_{:04x}: {}", i.offset, i.text(p.wave64));
                }
            }
            Err(e) => println!("; not decoded: {e}"),
        }
        println!();
    }
}

fn fail(why: &str) -> ! {
    eprintln!("sp3: {why}");
    std::process::exit(1);
}
