# ZverDVD_M1_Max = ForjaVI — Apple M1 Max Fork (32 GB)

> **Evening December 8 Update **
Huge-huge success. Switched to high-texture and 1080p picture with saving 95% of performance. 
Hope to push update to repo closer to morning. 

> **December 8 Update **
> So, folks, a quick late-night update for December 8.
> Compared to the original ForjaVI, we've managed to gain practically 100%+ FPS on the M1 Max. The rough average FPS is now around 16, with frame times around 60 ms in the open world, and roughly 14 during chases, shootouts, and so on.
> *(Short update: current rough average will be lower, I decided not to merge some things after new tests.)*
> All in all, the game has become playable for undemanding gamers.
> I burn through AI agent quotas pretty fast, so I simply don't have enough tokens to format everything into a release here and write detailed descriptions of what was done and achieved using agents.
> The quotas will reset overnight—I'll run a couple more tests and post the next update.
> The agents will turn everything into clean write-ups, and I'll also post what we've found to the original repository.
> Thanks everyone!

A performance-focused fork of [devkingsos/ForjaVI](https://github.com/devkingsos/ForjaVI) tuned, patched, and benchmarked specifically for **MacBook Pro 16" (Apple M1 Max, 32-core GPU, 32 GB RAM, macOS 27)**.

*Source code only.* Like the upstream project, this repository contains no game files — you need your own copy of the Xbox Series build.

> **Hardware Disclaimer:** All patches, micro-probes, and numbers below are measured strictly on **M1 Max (32-core GPU / 32 GB)**. We do not guarantee the same gains on M2 / M3 / M4 / M5. If you have an M1 Max, please test the `claude/optimistic-einstein-wgkmzi` branch and share your `metal frame summary` logs in Issues/Discussions!

---

## What This Fork Adds (Code + Tuning)

### 1. Code-Level Optimizations
* **Threadgroup-Uniform `execz` Skip (`VICTORY_HALVES_GROUP_SKIP=1`, branch `claude/optimistic-einstein-wgkmzi`, `e5fca06d`):** Preserves `s_cbranch_execz` skip regions opened by `walk` under `VICTORY_HALVES_WHOLE_WAVE=1` as lockstep branches (`GroupCond::AnyTrueUnmasked(EXEC)`), skipping the region only when **zero lanes across the entire threadgroup** are active. Cuts `922e1d0ee1e19a85` and `be6ce5d849d51127` by **3.8x–3.9x** (`-4.5 ms/frame` total on T0, `-5.94 ms` compute, bit-for-bit verified on M1 Max Metal).
* **Indirect Mesh Draw Merging (`VICTORY_MERGE_DRAWS=1`):** Merges consecutive indirect mesh draws sharing the same pipeline and state into single calls (up to 128 draws per run, parallel prefix sums in `merge_runs`, 7-step binary search in `victory-shader`). Cuts Metal's per-draw dispatch overhead on Apple7 (M1) GPUs.
* **Fast Zero-Multiply Path (`VICTORY_LEGACY_MUL=plain`):** Local patch that removes legacy zero-mul checks for extra shader throughput (visually clean in tested scenes).

### 2. Performance-Boosting Launch Flags
Combined with the patches above (plus upstream `VICTORY_METAL_CLAMP_NO_SPLIT=1`), these runtime flags squeeze out significant extra FPS on M1 Max:
* `VICTORY_METAL_CLAMP_NO_SPLIT=1` — avoids splitting indirect clamp encoders (`-3` to `-8 ms` on T0).
* `VICTORY_METAL_SERIAL_COMPUTE=0` — removes forced serialization between compute dispatches.
* `VICTORY_F16_HOST=1` — enables host-side F16 handling (`~3 ms` / `+3–5%` frame time reduction).
* `VICTORY_TIME_STEP_MAX=0.05` — caps frame delta at 50 ms so animations don't run sped up at 12–16 fps.
* `VICTORY_AUTO_DRIVE=0` — disables automatic driving control switching for consistent KB/M input.

---

## Measured Performance (M1 Max, 32 GB, `recomendado`, 1280×720)

| Stage / Configuration (Settled T0, pre-cinematic) | FPS (mean) | `gpu_ms` | Gain vs. Prev | Total vs. Initial |
| :--- | :---: | :---: | :---: | :---: |
| **Initial baseline test in this port** | **~7.9** | **~126.6 ms** | — | — |
| **`base-full`** (`MERGE_DRAWS=1`, `F16_HOST=1`, `LEGACY_MUL=plain`, `SERIAL_COMPUTE=0`) | `12.5–13.2` (**12.82**) | `77.3 ms` | `~-49.3 ms` | **1.62x (+62%)** |
| **`+ VICTORY_METAL_CLAMP_NO_SPLIT=1`** | `14.19–14.49` (**14.33**) | `69.1 ms` | `-8.2 ms` | **1.81x (+81%)** |
| **`+ VICTORY_HALVES_GROUP_SKIP=1`** (`e5fca06d`) | `15.17–15.35` (**15.26**) | **`64.6 ms`** | **`-4.5 ms`** | **1.93x (+93% / ~-62 ms)** |

* **Live gameplay:** Real-world scenes range from **~11 FPS** in heavy spots up to **25+ FPS** in lighter areas, with `gpu_errors=0`. Next target: **20 FPS floor (`<= 50 ms`)**.

---

## Build & Launch (M1 Max)

### Requirements
* Apple Silicon Mac with **32 GB RAM** (16 GB runs out of GPU memory).
* Xcode Command Line Tools, `rustup`, Homebrew, and MinGW-w64.

### Build
```sh
./setup.sh # dependencies and Wine
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
nice -n 10 cargo build --release -j4 -p victory --target x86_64-pc-windows-gnullvm
sh tools/macos/metal-bridge.sh target/metal-forja tools/macos/gnullvm-cc.sh
```

### Recommended Launch Command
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
tools/macos/forjavi-play.sh recomendado '<Wine game.exe path to>'
```

---

## Tested & Ruled Out on M1 Max (Not Included)

* **5-flag shader/batch pack** (`VICTORY_FAST_MATH=1`, `VICTORY_FAST_FLUSH=1`, `VICTORY_HALVES_FAST_FIRST=1`, `VICTORY_SHADER_CLEAN=1`, `VICTORY_DISPATCH_BATCH=1`): Warm-cache T0 `69.0–70.9 ms` vs. `68.3–69.9 ms` baseline — no gain on M1 Max.
* **`VICTORY_METAL_RT_LAZY_USAGE=1`:** No improvement on T0.
* **Encoder overlap (`OVERLAP=1`):** 93% of encoders follow a title barrier anyway; `13.3 -> 13.1 fps`.
* **Object-stage mesh dispatch (`MESH_OBJECT=1`):** Cut bridge pre-pass compute by ~75%, but increased render → render idle (`~95 -> ~430 ms` per 5 s); net slowdown `12.5 -> 11.9–12.1 fps`.
* **Lazy PSO restore in mesh passes:** Native Metal probe on M1 Max confirmed PSO switching inside a pass has negligible cost.
* **Sorting draws inside render passes:** High risk of breaking decals/draw order for a `<= 1.5–2 ms` ceiling.
* **Mid-frame `MTLTextureUsageShaderWrite` removal:** Causes GPU faults and ~1 fps on M1 Max.
* **`FLOAT_EMU=plain`:** No measurable effect on M1.

---

## Upstream Base, Controls & License

This fork builds on [devkingsos/ForjaVI](https://github.com/devkingsos/ForjaVI) (originally based on *ApplePickerVI* and *VIctory* by halfwave50, Marvis, Pragyaan Gaur, maxdp66, and contributors):
* **Architecture:** ~334k lines of Rust running under Wine + Rosetta 2, with a native Objective-C Metal bridge and Apple's Metal Shader Converter (see [docs/TECH-STACK.md](https://github.com/Animacustoms/ForjaVI_Aleksey_M1Max/blob/development/docs/TECH-STACK.md)).
* **Controls & Switches:** Full keyboard/mouse layout, profiles, and environment switches are documented in [docs/USAGE.md](https://github.com/Animacustoms/ForjaVI_Aleksey_M1Max/blob/development/docs/USAGE.md) and [docs/](https://github.com/Animacustoms/ForjaVI_Aleksey_M1Max/blob/development/docs).
* **License:** Licensed under **GPL-3.0-or-later** (see [LICENSE](https://github.com/Animacustoms/ForjaVI_Aleksey_M1Max/blob/development/LICENSE)).
