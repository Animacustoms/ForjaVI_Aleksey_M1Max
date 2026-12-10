# ZverDVD_M1_Max 

>  **Morning of December 10 Update:** Extensive testing and development work took place across December 9 and overnight into December 10 with solid progress. It is now the morning of December 10 — I am heading to sleep while agents continue working, and once awake I will run tests and write a full, updated repository overview covering flags, recommendations, and benchmarks.

A performance-focused fork of [devkingsos/ForjaVI](https://github.com/devkingsos/ForjaVI) tuned, patched, and benchmarked specifically for **MacBook Pro 16" (Apple M1 Max, 32-core GPU, 32 GB RAM, macOS 27)**.

*Source code only.* Like the upstream project, this repository contains no game files — you need your own copy of the console build.

*Hardware Disclaimer:* All patches, micro-probes, and benchmarks below are measured strictly on **M1 Max (32-core GPU / 32 GB)**. Results may differ on M2 / M3 / M4 / M5 or smaller memory configurations. If you have an M1 Max, please test the `claude/optimistic-einstein-wgkmzi` branch and share your `metal frame summary` logs in Issues/Discussions!

---

## Highlights (December 8)

- **Up to `2.29x` FPS over initial baseline:** Pushed settled T0 performance from **`~7.9 FPS`** (`~126.6 ms`) to **`17.7–18.1 FPS`** (`54.4–55.6 ms` GPU) — a **`+16% to +18.6%`** jump on top of our previous `15.26 FPS` milestone.
- **1080p + High Textures Breakthrough:** Switching from 720p (`MIP_DROP=2`) to real **1080p** (`1920×1080` output, `1280×720` internal render) with **High Textures** (`MIP_DROP=1`) renders **2.25x more pixels** for only **`~1.6 FPS`** (`+8 ms` GPU) — a dramatic leap in image sharpness while preserving ~95% of performance.
- **New Primary Target:** Because 1080p scales so well on M1 Max, all upcoming optimization work is now focused directly on **1080p + High Textures**, aiming for smooth open-world driving and pushing toward 20+ FPS.

---

## What This Fork Adds (Code + Tuning)

### 1. Code-Level Optimizations
- **Fragment-Only Render-Pass Overlap (`VICTORY_METAL_RR_FRAG_WAIT=3`):** Adds a second `gfence` path so render passes wait only before fragment work where safe, cutting **`-5.5 ms`** total (`-3.6 ms` over `RR_FRAG_WAIT=1`) on T0 with clean visuals.
- **Fast Metal IR Conversion (`VICTORY_METAL_FAST_IR=1`):** Streamlines IR conversion flags for Apple7 GPUs, delivering **`-4.1 ms`** on T0 *(selective per-shader mode being finalized for the Dec 9 release)*.
- **Threadgroup-Uniform `execz` Skip (`VICTORY_HALVES_GROUP_SKIP=1`, `e5fca06d`):** Preserves `s_cbranch_execz` skip regions opened by `walk` under `VICTORY_HALVES_WHOLE_WAVE=1` as lockstep branches (`GroupCond::AnyTrueUnmasked(EXEC)`), cutting heavy ray/ambient shaders by **3.8x–3.9x** (`-4.5 ms/frame` total on T0, bit-for-bit verified on M1 Max Metal).
- **Indirect Mesh Draw Merging (`VICTORY_MERGE_DRAWS=1`):** Merges consecutive indirect mesh draws sharing the same pipeline and state into single calls (up to 128 draws per run, parallel prefix sums in `merge_runs`, 7-step binary search in `victory-shader`), cutting Metal's per-draw dispatch overhead on M1 GPUs.
- **Fast Zero-Multiply Path (`VICTORY_LEGACY_MUL=plain`):** Removes legacy zero-mul checks for extra shader throughput (visually clean in tested scenes).

### 2. Performance-Boosting Launch Flags
Combined with the patches above (plus upstream `VICTORY_METAL_CLAMP_NO_SPLIT=1`), these runtime flags unlock the full M1 Max stack:
- `VICTORY_OUTPUT=1920x1080` + `VICTORY_UI_SIZE=1920x1080` — crisp 1080p output with properly scaled HUD/subtitles.
- `VICTORY_METAL_TEX_MIP_DROP=1` — High-resolution textures (overrides the default `2` mip-drop on 32 GB Macs).
- `VICTORY_METAL_CLAMP_NO_SPLIT=1` — avoids splitting indirect clamp encoders (`-3` to `-8 ms` on T0).
- `VICTORY_METAL_SERIAL_COMPUTE=0` — removes forced serialization between compute dispatches.
- `VICTORY_F16_HOST=1` — enables host-side F16 handling (`~3 ms` / `+3–5%` frame time reduction).
- `VICTORY_TIME_STEP_MAX=0.05` — caps frame delta at 50 ms for consistent physics/animation pacing.
- `VICTORY_AUTO_DRIVE=0` — keeps manual KB/M or gamepad control consistent.

---

## Measured Performance (M1 Max, 32 GB, `recomendado`)

### Static Benchmark (Settled T0, 1280×720, pre-cinematic)

| Stage / Configuration | FPS (mean) | `gpu_ms` | Gain vs. Prev | Total vs. Initial |
| :--- | :---: | :---: | :---: | :---: |
| **Initial baseline test in this port** | `~7.9` | `~126.6 ms` | — | `1.00x` |
| **base-full** (`MERGE_DRAWS=1`, `F16_HOST=1`, `LEGACY_MUL=plain`, `SERIAL_COMPUTE=0`) | `12.5–13.2` (**12.82**) | `77.3 ms` | `~-49.3 ms` | **1.62x (+62%)** |
| **+ `VICTORY_METAL_CLAMP_NO_SPLIT=1`** | `14.19–14.49` (**14.33**) | `69.1 ms` | `-8.2 ms` | **1.81x (+81%)** |
| **+ `VICTORY_HALVES_GROUP_SKIP=1`** (`e5fca06d`) | `15.17–15.35` (**15.26**) | `64.6 ms` | `-4.5 ms` | **1.93x (+93%)** |
| **+ `VICTORY_METAL_FAST_IR=1` + `RR_FRAG_WAIT=1`** (`71e49fce`) | `~16.6` | `60.0 ms` | `-4.6 ms` | **2.10x (+110%)** |
| **+ `VICTORY_METAL_RR_FRAG_WAIT=3`** *(2nd `gfence`)* | `17.5–17.8` (**17.7**) | **`55.6 ms`** | **`-3.6 ms`** | **2.24x (+124%)** |
| **+ `VICTORY_METAL_INDIRECT_NO_CLAMP=1`** *(experimental probe)* | `18.0–18.3` (**18.1**) | **`54.4 ms`** | **`-2.0 ms`** | **2.29x (+129%)** |

### Live Open-World Driving: 720p vs. Real 1080p + High Textures

| Mode (Steady Gameplay, No Shader Compile) | Internal Render | Output | Median FPS (p10–p90) | Median `gpu_ms` | Peak GPU Memory |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **720p Performance** (`MIP_DROP=2`) | `853×480` | `1280×720` | **14.73** (`11.3–17.5`, max `19.9`) | `59.7 ms` | `15.0 / 28.0 GiB` |
| **1080p + High Textures** (`MIP_DROP=1`) | `1280×720` *(2.25x pixels)* | `1920×1080` | **13.12** (`11.8–15.7`, max `16.4`) | `67.7 ms` | `16.4 / 28.0 GiB` |

---

## Build & Launch (M1 Max)

### Requirements
- Apple Silicon Mac with **32 GB RAM** (16 GB runs out of GPU memory).
- Xcode Command Line Tools, `rustup`, Homebrew, and `MinGW-w64`.

### Build
```sh
./setup.sh  # dependencies and Wine
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
nice -n 10 cargo build --release -j4 -p victory --target x86_64-pc-windows-gnullvm
sh tools/macos/metal-bridge.sh target/metal-forja tools/macos/gnullvm-cc.sh
```

### Recommended Launch — 1080p + High Textures (New Default Target)
```sh
VICTORY_OUTPUT=1920x1080 \
VICTORY_UI_SIZE=1920x1080 \
VICTORY_METAL_TEX_MIP_DROP=1 \
VICTORY_TIME_STEP_MAX=0.05 \
VICTORY_AUTO_DRIVE=0 \
VICTORY_DATA_DIR='Z:\Users\<you>\forja-data' \
VICTORY_F16_HOST=1 \
VICTORY_LEGACY_MUL=plain \
VICTORY_METAL_SERIAL_COMPUTE=0 \
VICTORY_MERGE_DRAWS=1 \
VICTORY_METAL_CLAMP_NO_SPLIT=1 \
VICTORY_HALVES_GROUP_SKIP=1 \
VICTORY_METAL_RR_FRAG_WAIT=3 \
tools/macos/forjavi-play.sh recomendado 'game exe'
```

### Alternative Launch — 720p Max Performance
```sh
VICTORY_TIME_STEP_MAX=0.05 \
VICTORY_AUTO_DRIVE=0 \
VICTORY_DATA_DIR='Z:\Users\<you>\forja-data' \
VICTORY_F16_HOST=1 \
VICTORY_LEGACY_MUL=plain \
VICTORY_METAL_SERIAL_COMPUTE=0 \
VICTORY_MERGE_DRAWS=1 \
VICTORY_METAL_CLAMP_NO_SPLIT=1 \
VICTORY_HALVES_GROUP_SKIP=1 \
VICTORY_METAL_RR_FRAG_WAIT=3 \
tools/macos/forjavi-play.sh recomendado 'game exe'
```

---

## Roadmap (Next Up)
- **Morning of December 9 Push:** Publish the `RR_FRAG_WAIT=3` + 1080p-tuned build with selective `FAST_IR` for rock-solid open-world stability.
- **Async Texture Streaming (`upload_ms`):** Move CPU texture detiling off the main submission path to eliminate streaming stutters during fast driving.
- **1080p GPU Tuning:** Optimize the top-scaling compute dispatches, reduce redundant render-pass splits / empty clears, and pass exact `setMeshOutputCounts` in `lower/mesh.rs`.
- **Native HDR Output (`VICTORY_HDR=1`):** Enable EDR/PQ presentation on MacBook Pro XDR displays for cleaner lighting and tonemapping at near-zero GPU cost.

---

## Tested & Ruled Out on M1 Max (Not Included)
- **Async Compute (2nd `MTLCommandQueue` + `MTLSharedEvent`):** Clean visuals, `0.0 ms` real gain — the game's frame is a strict sequential `G -> C -> G -> C` dependency chain with no parallel overlap window.
- **`VICTORY_METAL_RT_LAZY_USAGE=1` (Lossless RT compression):** `0.0 ms` gain on M1 Max (memory bandwidth is not the bottleneck at ~11% utilization).
- **5-flag shader/batch pack** (`VICTORY_FAST_MATH=1`, `VICTORY_FAST_FLUSH=1`, `VICTORY_HALVES_FAST_FIRST=1`, `VICTORY_SHADER_CLEAN=1`, `VICTORY_DISPATCH_BATCH=1`): No gain on warm-cache T0.
- **Encoder overlap (`OVERLAP=1`):** 93% of encoders follow a title barrier anyway (`13.3 -> 13.1 fps`).
- **Object-stage mesh dispatch (`MESH_OBJECT=1`):** Net slowdown (`12.5 -> 11.9–12.1 fps`).
- **Lazy PSO restore in mesh passes / `FLOAT_EMU=plain`:** Negligible or zero measurable effect on M1 Max.
- **Sorting draws inside render passes / mid-frame `MTLTextureUsageShaderWrite` removal:** High risk of visual/stability regressions.

---

## Upstream Base, Controls & License

This fork builds on [devkingsos/ForjaVI](https://github.com/devkingsos/ForjaVI) (originally based on *ApplePickerVI* and *VIctory* by halfwave50, Marvis, Pragyaan Gaur, maxdp66, and contributors):
- **Architecture:** ~334k lines of Rust running under Wine + Rosetta 2, with a native Objective-C Metal bridge and Apple's Metal Shader Converter (see [docs/TECH-STACK.md](docs/TECH-STACK.md)).
- **Controls & Switches:** Full keyboard/mouse layout, profiles, and environment switches are documented in [docs/USAGE.md](docs/USAGE.md) and [docs/](docs/).
- **License:** Licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE)).
