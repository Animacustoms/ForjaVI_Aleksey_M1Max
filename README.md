# ForjaVI — Apple M1 Max Fork (32 GB)

So, folks, a quick late-night update for December 8.
Compared to the original ForjaVI, we've managed to gain practically 100%+ FPS on the M1 Max. The rough average FPS is now around 16, with frame times around 60 ms in the open world, and roughly 14 during chases, shootouts, and so on.
(Short update, current rough average will be lower, i decided to not merge some things after new tests. )
All in all, the game has become playable for undemanding gamers.

I burn through AI agent quotas pretty fast, so I simply don't have enough tokens to format everything into a release here and write detailed descriptions of what was done and achieved using agents.

The quotas will reset overnight—I'll run a couple more tests and post the next update.
The agents will turn everything into clean write-ups, and I'll also post what we've found to the original repository.

Thanks everyone!
______________________________________________________________________________________________
A performance-focused fork of [devkingsos/ForjaVI](https://github.com/devkingsos/ForjaVI) tuned, patched, and benchmarked specifically for **MacBook Pro 16" (Apple M1 Max, 32-core GPU, 32 GB RAM)**.

**Source code only.** Like the upstream project, this repository contains no game files — you need your own copy of the Xbox Series build.

---

## What This Fork Adds (Code + Tuning)

### 1. Code-Level Optimizations
* **Indirect Mesh Draw Merging (`VICTORY_MERGE_DRAWS=1`):** Merges consecutive indirect mesh draws sharing the same pipeline and state into single calls (up to 128 draws per run, parallel prefix sums in `merge_runs`, 7-step binary search in `victory-shader`). Cuts Metal's ~4.3 µs per-draw dispatch overhead on Apple7 (M1) GPUs.
* **Fast Zero-Multiply Path (`VICTORY_LEGACY_MUL=plain`):** Local patch that removes legacy zero-mul checks for extra shader throughput (visually clean in tested scenes).

### 2. Performance-Boosting Launch Flags
Combined with the patches above, these runtime flags squeeze out significant extra FPS on M1 Max:
* **`VICTORY_METAL_SERIAL_COMPUTE=0`** — removes forced serialization between compute dispatches, unlocking major GPU throughput gains.
* **`VICTORY_F16_HOST=1`** — enables host-side F16 handling (~3 ms / +3–5% frame time reduction).
* **`VICTORY_TIME_STEP_MAX=0.05`** — caps frame delta at 50 ms so animations don't run sped up at 12–16 fps.
* **`VICTORY_AUTO_DRIVE=0`** — disables automatic driving control switching for consistent KB/M input.

---

## Measured Performance (M1 Max, 32 GB, Recommended, 1280×720)

| Scenario | Baseline (no merge) | With `VICTORY_MERGE_DRAWS=1` + Flags | Gain |
|---|---|---|---|
| Standing still (A2/B2) | 10.57 fps (93.9 ms GPU) | **11.90 fps** (83.2 ms GPU) | **−10.7 ms (+12.6%)** |
| Standing still (tuned stack) | — | **12.4–13.3 fps** (~75–79 ms GPU) | — |
| Camera rotation | ~14.6 fps (~67.5 ms GPU) | **~16.2 fps** (~61.0 ms GPU) | **−6.5 ms (+11.0%)** |
| Live driving (open world) | — | **~12 fps avg** (10.5–14.5 fps) | 0 GPU errors |

* **Indirect mesh draw calls:** reduced **3.5×** standing (`~4,450 → ~1,270` per frame) and **3.8×** while driving (`~264k → ~70k` per 5 s, ~84% merged).

---

## Build & Launch (M1 Max)

### Requirements
* Apple Silicon Mac with **32 GB RAM** (16 GB runs out of GPU memory).
* Xcode Command Line Tools, `rustup`, Homebrew, and MinGW-w64.

### Build
```bash
./setup.sh                                   # dependencies and Wine
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
nice -n 10 cargo build --release -j4 -p victory --target x86_64-pc-windows-gnullvm
sh tools/macos/metal-bridge.sh target/metal-forja tools/macos/gnullvm-cc.sh
```

### Recommended Launch Command
```bash
VICTORY_MERGE_DRAWS=1 \
VICTORY_F16_HOST=1 \
VICTORY_LEGACY_MUL=plain \
VICTORY_METAL_SERIAL_COMPUTE=0 \
VICTORY_TIME_STEP_MAX=0.05 \
VICTORY_AUTO_DRIVE=0 \
VICTORY_DATA_DIR='Z:\Users\<you>\forja-data' \
tools/macos/forjavi-play.sh recomendado '<Wine game.exe path to>'
```

---

## Tested & Discarded on M1 Max (Not Included)
* **Encoder overlap (`OVERLAP=1`):** 93% of encoders follow a title barrier anyway; `13.3 → 13.1 fps`.
* **Object-stage mesh dispatch (`MESH_OBJECT=1`):** Cut bridge pre-pass compute by ~75%, but increased `render → render` idle (`~95 → ~430 ms` per 5 s); net slowdown `12.5 → 11.9–12.1 fps`.
* **Mid-frame `MTLTextureUsageShaderWrite` removal:** Causes GPU faults and ~1 fps on M1 Max.
* **`FLOAT_EMU=plain`:** No measurable effect on M1.

---

## Upstream Base, Controls & License
This fork builds on [devkingsos/ForjaVI](https://github.com/devkingsos/ForjaVI) (originally based on **ApplePickerVI** and **VIctory** by halfwave50, Marvis, Pragyaan Gaur, maxdp66, and contributors):
* **Architecture:** ~334k lines of Rust running under Wine + Rosetta 2, with a native Objective-C Metal bridge and Apple's Metal Shader Converter (see [docs/TECH-STACK.md](docs/TECH-STACK.md)).
* **Controls & Switches:** Full keyboard/mouse layout, profiles, and environment switches are documented in [docs/USAGE.md](docs/USAGE.md) and [docs/](docs/).
* **License:** Licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE)).
