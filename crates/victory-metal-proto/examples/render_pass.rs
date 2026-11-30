//! End-to-end test of native render passes under Wine (`Cmd::BeginPass`,
//! `RenderState`, `Draw`, `DrawIndirect`): `victory-metal-host` injected,
//! textures and pipelines of the bridge's own (Metal source), the pixels
//! read back into private memory (NoCopy) and checked from the CPU.
//!   render_pass.exe
//! Built and run by tools/metal/writes/run.sh.

#[cfg(not(windows))]
fn main() {
    eprintln!("render_pass runs under Wine (x86_64-pc-windows-gnullvm)");
}

#[cfg(windows)]
fn main() {
    std::process::exit(win::main());
}

#[cfg(windows)]
mod win {
    use std::time::{Duration, Instant};
    use victory_metal_proto::{Binding, Client, PassColor, PassDepth, Raster, Record, RenderState};
    use windows_sys::Win32::System::Memory::*;

    const T: Duration = Duration::from_secs(20);
    const LEN: usize = 1 << 20;
    const SIDE: u32 = 64;
    const ROW: u32 = SIDE * 4;
    const VERTS: usize = 0;
    const PIXELS: usize = 0x10000;
    const ARGS: usize = 0x20000;
    const DEST: usize = 0x20100;
    const COLOR: u32 = 1;
    const DEPTH: u32 = 2;
    const PLAIN: u32 = 1;
    const DEPTHED: u32 = 2;
    const LESS: u32 = 1;
    /// RGBA8_UNORM and D32_FLOAT.
    const RGBA8: u32 = 28;
    const D32: u32 = 40;

    const SHADERS: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; float4 color; };
vertex V victory_test_vs(uint vid [[vertex_id]], device const float4 *v [[buffer(0)]]) {
    V o;
    o.pos = v[2 * vid];
    o.color = v[2 * vid + 1];
    return o;
}
fragment float4 victory_test_fs(V in [[stage_in]]) { return in.color; }
kernel void victory_test_nothing(device uint *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) { x[0] += 1; }
}
"#;

    pub fn main() -> i32 {
        match run() {
            Ok(0) => {
                println!("\nRENDER PASS PASS");
                0
            }
            Ok(n) => {
                println!("\nRENDER PASS FAIL: {n} case(s)");
                1
            }
            Err(e) => {
                println!("\nRENDER PASS ERROR: {e}");
                2
            }
        }
    }

    struct Run {
        c: Client,
        mem: *mut u8,
        failures: u32,
    }

    impl Run {
        fn at(&self, offset: usize, index: u32) -> Binding {
            Binding { buffer: 1, index, offset: offset as u64 }
        }
        /// A triangle of `color` at depth `z` covering the lower left half.
        fn triangle(&mut self, z: f32, color: [f32; 4]) {
            self.triangle_at(VERTS, 1.0, z, color);
        }
        /// The same at `at`, its sides `side` long in clip space (3: the
        /// whole target).
        fn triangle_at(&mut self, at: usize, side: f32, z: f32, color: [f32; 4]) {
            let e = 2.0 * side - 1.0;
            let v: [[f32; 4]; 6] = [[-1.0, -1.0, z, 1.0], color, [e, -1.0, z, 1.0], color, [-1.0, e, z, 1.0], color];
            // SAFETY: inside the committed memory, 4-byte aligned.
            let dst = unsafe { std::slice::from_raw_parts_mut(self.mem.add(at) as *mut [f32; 4], 6) };
            dst.copy_from_slice(&v);
        }
        fn state(&mut self, pipeline: u32, depth_stencil: u32) {
            self.c.push(&Record::render_state(&RenderState {
                pipeline,
                depth_stencil,
                raster: Raster::default(),
                viewport: [0.0, 0.0, SIDE as f32, SIDE as f32, 0.0, 1.0],
                scissor: [0, 0, SIDE, SIDE],
                stencil_ref: 0,
                blend: [0.0; 4],
            }));
        }
        fn draw(&mut self) {
            self.c.push(&Record::draw(3, [3, 1, 0, 0], &[self.at(VERTS, 0)]));
        }
        /// Reads the color target back; its pixels and the time to commit and wait.
        fn read(&mut self) -> Result<(Vec<[u8; 4]>, f64), String> {
            let t = Instant::now();
            self.c.push(&Record::read_texture(COLOR, 1, PIXELS as u64, ROW));
            let f = self.c.commit();
            self.c.wait(f, T)?;
            // SAFETY: what the GPU wrote, inside the committed memory.
            let p = unsafe { std::slice::from_raw_parts(self.mem.add(PIXELS) as *const [u8; 4], (SIDE * SIDE) as usize) };
            Ok((p.to_vec(), t.elapsed().as_secs_f64() * 1e6))
        }
        fn check(&mut self, name: &str, ok: bool, detail: String, us: f64) {
            println!("{} {name}: {detail} ({us:.0} µs commit and wait)", if ok { "ok  " } else { "FAIL" });
            if !ok {
                self.failures += 1;
            }
        }
    }

    fn color(c: PassColor) -> PassColor {
        c
    }

    /// (column, row) of a pixel the triangle covers and of one it doesn't.
    const INSIDE: usize = (SIDE as usize - 4) * SIDE as usize + 4;
    const OUTSIDE: usize = 4 * SIDE as usize + (SIDE as usize - 4);

    fn run() -> Result<u32, String> {
        let c = Client::connect(Duration::from_secs(15))?;
        println!("connected to {}\n", c.shared().device());
        // SAFETY: plain allocation, checked.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as *mut u8;
        if mem.is_null() {
            return Err("no memory".into());
        }
        let mut r = Run { c, mem, failures: 0 };
        r.c.push(&Record::make_buffer(1, mem as u64, LEN as u64));
        r.c.push(&Record::make_texture(COLOR, RGBA8, SIDE, SIDE));
        r.c.push(&Record::make_texture(DEPTH, D32, SIDE, SIDE));
        r.c.push(&Record::make_library_source(1, SHADERS));
        r.c.push(&Record::make_render_source(PLAIN, 1, &[RGBA8], 0, "victory_test_vs", "victory_test_fs"));
        r.c.push(&Record::make_render_source(DEPTHED, 1, &[RGBA8], D32, "victory_test_vs", "victory_test_fs"));
        r.c.push(&Record::make_compute(1, 1, "victory_test_nothing"));
        // Depth on, writes, LESS (D3D12's 2), no stencil (#30's words).
        r.c.push(&Record::make_depth_stencil(LESS, &[1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 0));
        let clear = |c: [f32; 4]| color(PassColor { texture: COLOR, load: 1, store: 0, clear: c });
        let blue = [0.25, 0.5, 0.75, 1.0];

        // 1. A clear before any draw is the pass's load action.
        r.c.push(&Record::begin_pass(&[clear(blue)], None));
        r.c.push(&Record::end_pass());
        let (p, us) = r.read()?;
        let want = [64, 128, 191, 255];
        let wrong = p.iter().filter(|&&x| x != want).count();
        r.check("clear as the load action", wrong == 0, format!("{wrong} of {} pixels wrong", p.len()), us);

        // 2. A triangle over the lower left half.
        r.triangle(0.5, [1.0, 0.0, 0.0, 1.0]);
        r.c.push(&Record::begin_pass(&[clear(blue)], None));
        r.state(PLAIN, 0);
        r.draw();
        r.c.push(&Record::end_pass());
        let (p, us) = r.read()?;
        let red = p.iter().filter(|&&x| x == [255, 0, 0, 255]).count();
        let ok = p[INSIDE] == [255, 0, 0, 255] && p[OUTSIDE] == want && (1900..2300).contains(&red);
        r.check("a triangle", ok, format!("{red} red pixels of {}", p.len()), us);

        // 3. Depth cleared to 0.5, LESS: a triangle at 0.75 fails, one at 0.25 passes.
        let depth = PassDepth { texture: DEPTH, load: 1, store: 0, clear: 0.5, stencil_load: 2, stencil_clear: 0 };
        for (name, z, want) in [("depth test fails (0.75 vs 0.5)", 0.75, [64, 128, 191, 255]), ("depth test passes (0.25 vs 0.5)", 0.25, [0, 255, 0, 255])] {
            r.triangle(z, [0.0, 1.0, 0.0, 1.0]);
            r.c.push(&Record::begin_pass(&[clear(blue)], Some(depth)));
            r.state(DEPTHED, LESS);
            r.draw();
            r.c.push(&Record::end_pass());
            let (p, us) = r.read()?;
            r.check(name, p[INSIDE] == want && p[OUTSIDE] == [64, 128, 191, 255], format!("inside {:?}", p[INSIDE]), us);
        }

        // 4. An indirect draw of a record the clamp passed through (#32).
        r.triangle(0.5, [1.0, 1.0, 0.0, 1.0]);
        // SAFETY: inside the committed memory.
        unsafe { std::slice::from_raw_parts_mut(mem.add(ARGS) as *mut u32, 4) }.copy_from_slice(&[3, 1, 0, 0]);
        r.c.push(&Record::clamp_indirect(0, 16, 1, 0, r.at(ARGS, 0), None, r.at(DEST, 0)));
        r.c.push(&Record::begin_pass(&[clear(blue)], None));
        r.state(PLAIN, 0);
        r.c.push(&Record::draw_indirect(3, r.at(DEST, 0), &[r.at(VERTS, 0)]));
        r.c.push(&Record::end_pass());
        let (p, us) = r.read()?;
        r.check("an indirect draw after the clamp", p[INSIDE] == [255, 255, 0, 255] && p[OUTSIDE] == [64, 128, 191, 255], format!("inside {:?}", p[INSIDE]), us);

        // 5. A dispatch ends the pass; the next one loads what the first drew.
        r.triangle(0.5, [1.0, 0.0, 1.0, 1.0]);
        r.c.push(&Record::begin_pass(&[clear(blue)], None));
        r.state(PLAIN, 0);
        r.draw();
        r.c.push(&Record::dispatch(1, [1, 1, 1], [1, 1, 1], &[r.at(ARGS + 0x80, 0)], 0, &[]));
        r.c.push(&Record::begin_pass(&[PassColor { texture: COLOR, load: 0, store: 0, clear: [0.0; 4] }], None));
        r.c.push(&Record::end_pass());
        let (p, us) = r.read()?;
        r.check("a pass after a dispatch loads the first's pixels", p[INSIDE] == [255, 0, 255, 255] && p[OUTSIDE] == [64, 128, 191, 255], format!("inside {:?}", p[INSIDE]), us);

        // 6. Stencil (#30's states, D24S8 as 32-bit float depth and 8-bit
        //    stencil): a triangle writes 1 (always, replace), then one over
        //    the whole target draws where the stencil is not 1.
        const D24S8: u32 = 45;
        r.c.push(&Record::make_texture(3, D24S8, SIDE, SIDE));
        r.c.push(&Record::make_render_source(3, 1, &[RGBA8], D24S8, "victory_test_vs", "victory_test_fs"));
        let face = |pass, func| [1, 1, pass, func];
        let stencil = |pass, func| {
            let f = face(pass, func);
            [0, 0, 0, 1, 0xff, 0xff, f[0], f[1], f[2], f[3], f[0], f[1], f[2], f[3]]
        };
        r.c.push(&Record::make_depth_stencil(2, &stencil(3, 8), 0));
        r.c.push(&Record::make_depth_stencil(3, &stencil(1, 6), 0));
        r.triangle_at(VERTS, 1.0, 0.5, [1.0, 0.0, 0.0, 1.0]);
        r.triangle_at(VERTS + 0x100, 3.0, 0.5, [0.0, 1.0, 0.0, 1.0]);
        let ds = PassDepth { texture: 3, load: 1, store: 0, clear: 1.0, stencil_load: 1, stencil_clear: 0 };
        r.c.push(&Record::begin_pass(&[clear(blue)], Some(ds)));
        let mut st = RenderState {
            pipeline: 3,
            depth_stencil: 2,
            raster: Raster::default(),
            viewport: [0.0, 0.0, SIDE as f32, SIDE as f32, 0.0, 1.0],
            scissor: [0, 0, SIDE, SIDE],
            stencil_ref: 1,
            blend: [0.0; 4],
        };
        r.c.push(&Record::render_state(&st));
        r.c.push(&Record::draw(3, [3, 1, 0, 0], &[r.at(VERTS, 0)]));
        st.depth_stencil = 3;
        r.c.push(&Record::render_state(&st));
        r.c.push(&Record::draw(3, [3, 1, 0, 0], &[r.at(VERTS + 0x100, 0)]));
        r.c.push(&Record::end_pass());
        let (p, us) = r.read()?;
        r.check("stencil: replace, then not equal", p[INSIDE] == [255, 0, 0, 255] && p[OUTSIDE] == [0, 255, 0, 255], format!("inside {:?}, outside {:?}", p[INSIDE], p[OUTSIDE]), us);

        // 7. Cost: 1000 draws in one pass.
        r.triangle(0.5, [1.0, 0.0, 0.0, 1.0]);
        let t = Instant::now();
        r.c.push(&Record::begin_pass(&[clear(blue)], None));
        r.state(PLAIN, 0);
        for _ in 0..1000 {
            r.draw();
        }
        r.c.push(&Record::end_pass());
        let (p, _) = r.read()?;
        let us = t.elapsed().as_secs_f64() * 1e6;
        r.check(&format!("1000 draws in one pass ({:.2} µs a draw)", us / 1000.0), p[INSIDE] == [255, 0, 0, 255], format!("inside {:?}", p[INSIDE]), us);
        Ok(r.failures)
    }
}
