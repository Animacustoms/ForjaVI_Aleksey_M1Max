# Tech stack

ForjaVI runs an Xbox Series title's original x86-64 code on an Apple Silicon Mac. The code isn't recompiled: it runs as-is inside a Windows program, which runs under Wine, which runs under Rosetta 2. The graphics go a different way: they leave Wine and reach Metal directly.

## The layers, top to bottom

| Layer | What it does | Built with |
|---|---|---|
| **The title's code** | The console executable, x86-64, loaded and run inside our own process | Your copy; never modified on disk |
| **`victory.exe`** | Loads the title, implements the console's system calls, translates its GPU command streams and shaders | Rust, built as a Windows program |
| **Wine** | Runs `victory.exe` on macOS | Built from CodeWeavers' CrossOver source, x86-64, with SDL2 for controllers |
| **Rosetta 2** | Translates x86-64 into arm64 at run time | macOS |
| **Metal bridge** | A Mac-side library inside the Wine process that takes rendering commands from `victory.exe` and issues them to Metal | Objective-C and Rust, linked against Metal, QuartzCore, Foundation, ImageIO and CoreGraphics |
| **Metal** | The GPU | macOS, Apple10 GPU family on M2 |

`victory.exe` and the bridge talk through a shared command ring (`victory-metal-proto`), so draws and dispatches cross from the Windows side to the Mac side without going through Wine's graphics stack.

## How graphics are translated

1. The title submits **D3D12.X command streams** (the console's Direct3D 12).
2. `victory-gpu` decodes them: draws, dispatches, barriers, descriptor heaps, GPU memory.
3. The console's **shaders** come as DXBC/DXIL plus precompiled GFX10 (AMD RDNA2) machine code. `victory-shader` turns them into standard **DXIL**.
4. Apple's **Metal Shader Converter** (`libmetalirconverter`, from the Game Porting Toolkit) turns DXIL into Metal libraries.
5. The bridge builds the Metal pipelines, keeps the title's memory resident on the GPU (Metal residency sets), and encodes the frame.
6. The frame is upscaled to the window and presented through a `CAMetalLayer`.

Translated shaders and pipelines are cached on disk, so only the first launch is slow.

## Codebase

About **334,000 lines of Rust** in 422 files, plus Objective-C test probes, shell scripts for macOS, and HLSL.

| Crate | Role |
|---|---|
| `apps/victory` | Command-line front end: inspect, census, convert, run |
| `victory-loader` | Loads and runs the title's original x86-64 image inside our process |
| `victory-hle` | Our implementation of the console system API the title imports: files, threads, memory, audio, input |
| `victory-gpu` | D3D12.X command streams and GPU memory, onto the host |
| `victory-shader` | Console shader containers to host shaders (DXIL) |
| `victory-metal-proto` | The command ring between `victory.exe` and the Metal bridge |
| `victory-metal-host` | The Mac side of the native Metal backend |
| `victory-formats` | Texture layouts, compressed textures, audio codecs |
| `victory-game` | Everything specific to the title: containers, build identities, patches |
| `victory-pe` | Read-only analysis of PE32+ images and COFF import libraries |
| `victory-pipeline` | Offline conversion of game data into host formats, with a content-addressed cache |
| `victory-alloc` | The global allocator under Wine: mimalloc or the Windows heap |
| `victory-core` | Configuration, paths, the asset-policy guard, logging |

## Toolchain

| Tool | Version / notes |
|---|---|
| Rust | 1.98.1, pinned in `rust-toolchain.toml` |
| Build target | `x86_64-pc-windows-gnullvm`, linked with the llvm-mingw clang (`tools/macos/gnullvm-cc.sh`) |
| Apple toolchain | Xcode Command Line Tools: `clang` for the Objective-C bridge |
| Homebrew | MinGW-w64, SDL2 and the libraries Wine needs |
| Apple Game Porting Toolkit | Source of the Metal Shader Converter and D3DMetal |

Main Rust libraries: `windows` / `windows-sys` (Win32 API), `object` (PE and COFF parsing), `rayon` (parallel work), `mimalloc` (allocator), `blake3` (cache keys), `miniz_oxide` (decompression), `opus-pure` (audio), `tracing` (logs), `clap` (command line), `serde` and `toml` (config).

## Why this design

- **Wine for the system, Metal for the GPU.** Wine already runs Windows programs well; its graphics path (D3DMetal) is the slow part on M1/M2. Sending rendering straight to Metal is what took the frame rate from 1–3 fps to 8–10 on an M2 Pro.
- **Original code, no recompiling.** Running the title's x86-64 code under Rosetta 2 means no translation step per game build and nothing derived from the game is stored. The cost is CPU time, which is today's second bottleneck (see [BENCHMARKS-M2PRO.md](BENCHMARKS-M2PRO.md)).
- **Nothing from the game in the repository.** Everything game-derived (shader caches, settings, saves) is generated locally from the player's own copy.
