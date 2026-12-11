# ZverDVD

**Console runtime for Apple Silicon, tuned and measured on the MacBook Pro M1 Max.**

Platform: macOS on Apple Silicon · Tested on: M1 Max, 32 GB · GPU: native Metal · Status: experimental · License: GPL-3.0-or-later

ZverDVD runs the Xbox Series build of a console title on Apple Silicon Macs. The title runs as a Windows program under Wine and Rosetta 2, and its GPU work goes through a native Metal bridge. This fork works on one machine: the **MacBook Pro 16" with M1 Max (32-core GPU, 32 GB)**. Everything below was measured there.

> **Source code only.** This repository contains no game files. You need your own copy of the console build.

---

## Status — 11 December 2026

- **What changed since the last front page.**
  - **The A/B series is done for the first group of switches:** 20 runs on one build (`9dabe448`). Every switch in the launch command was checked on its own against a shared base, and the base was then trimmed. The base is now final for v0.1.0.
  - **ZverDVD, the macOS app,** replaces hand-typed launch commands (see [ZverDVD](#zverdvd-the-launcher)).
  - **The A/B runs logged more**:
    - a frame-time histogram per 5 s window;
    - a dump of every switch at start;
    - a header with the commit and build times.
- **Where it stands.** The game is playable at 1080p output. In free play it averages **13.7 fps** on the current base. It is GPU-bound most of the time, and CPU-bound while the world streams in.
- **What is next (v0.1.1).**
  - Two switches turned out neutral (`RR_FRAG_WAIT`, `CLAMP_NO_SPLIT`). They will be taken out **together**, and only after two 25–30 minute runs without them show the same speed and no GPU fault.
  - Then the remaining suspects for speed and for the GPU page faults (see [Known limitations](#known-limitations)).

> [!IMPORTANT]
> **All earlier numbers are void.** The numbers on the previous front page (up to "18.1 FPS") came from older builds. Those builds had a different Metal bridge, a different pipeline wait and often a cold shader cache. They were measured on a fixed standing scene at 720p output, and some of them under a time step the loader silently threw away.
>
> The only numbers that count now are those from build **`9dabe448`** (`victory.exe` built 10 Dec 2026 23:57), measured as described in [How we measure](#how-we-measure).

---

## Current performance (M1 Max, 32 GB)

| | |
|---|---|
| **Machine** | MacBook Pro 16", Apple M1 Max (32-core GPU), 32 GB, macOS 27 |
| **Build** | `9dabe448`, native Metal bridge, Series S console profile |
| **Output** | 1920x1080 window. The title renders at its own 2/3: 1280x720 |
| **Textures** | High (`VICTORY_METAL_TEX_MIP_DROP=1`, the most detailed level of large textures left out) |
| **Game time** | Real time: `VICTORY_TIME_STEP_MAX=0.25`. Game time keeps up with the clock down to 4 fps. |
| **Runs** | 3 free-play runs of the base, 19.3 warm minutes, 15,876 frames |

| Metric | Value |
|---|---|
| **Average fps, all warm windows** | **13.7 fps** (73.0 ms a frame) |
| Average fps per run | 12.8 · 15.2 · 13.4 |
| GPU time a frame (`gpu_ms`) | 64.7 ms |
| p95 frame time | 111 ms (9.0 fps) |
| **1% low** (fps at the p99 frame time) | **6.8 fps** (p99 147 ms) |
| Frames of 100 ms or longer | 8.9 % |
| **Frames at 30 fps or faster** (33.3 ms or less) | **about 0.8 %** (between 0.1 % and 2.2 %) |
| Frames at 20 fps or faster (50 ms or less) | 9.8 % |
| **Highest 5-second window** | 23.2 fps |
| Lowest 5-second window | 7.9 fps |

**Heavy scenes.** The logs don't mark what happens on screen, so firefights and fast driving can't be picked out by name. As the heavy case we take the **third of the windows where the world streams in the most**: 16,525 or more heap slot changes a frame. That is what a fast drive into a new area does.

| Heavy windows (top third by streaming) | Value |
|---|---|
| Average fps | 11.6 fps (86.2 ms) |
| GPU time a frame | 71.6 ms |
| p95 / 1% low | 131 ms / 5.5 fps (p99 182 ms) |
| Frames of 100 ms or longer | 19.1 % |
| Frames at 30 fps or faster (33.3 ms or less) | about 0 % (0.04 % or less) |
| Frames at 20 fps or faster (50 ms or less) | 0.3 % |

**Stability.** This build ran **204.7 minutes** with the GPU in parallel mode across 19 runs. In that time there was **one GPU page fault (code 3)**, while the world loaded, in a test run with one switch of the base taken out (`CLAMP_NO_SPLIT`); the game went on. **The base itself has not faulted, and no run faulted during play.**
- The longest single run was 17.8 minutes.
- Three runs had one failed command buffer with code 9 (invalid resource). Two were while the world loaded, one during play at minute 11.4. Each time the game went on.
- The one serial-compute run had two code 3 faults, which is one more reason serial compute stays off.

---

## From 7 fps to now

These milestones are **not comparable with each other**. Scenes, output size, method and switches differ from row to row. The table only shows the direction of travel.

| Date | Output | What changed | fps | `gpu_ms` |
|---|---|---|---|---|
| 6 Dec | 1280x720 | First native Metal runs of this fork, standing scene | 7.1 → 7.9 | 139.7 → 125.7 |
| 7 Dec | 1280x720 | Standing reference scene | 11.4 | 83.7 |
| 8 Dec | 1280x720 | Indirect clamps keep the compute encoder (`CLAMP_NO_SPLIT`) | 14.3 | 69.1 |
| 8 Dec | 1280x720 | Shadow walkers skip as a whole group (`HALVES_GROUP_SKIP`) | 15.3 | 64.7 |
| 8 Dec | 1280x720 | Render passes wait only before their fragment stage (`RR_FRAG_WAIT`) | 16.0 | 60.1 |
| 10 Dec | **1920x1080** | 1080p output, mesh pull, f16 host maths; standing / driving | 16.3 / 15.1 | 60.7 / 61.9 |
| 11 Dec | **1920x1080** | Approved base, free play, **all** warm windows incl. streaming | **13.7** (average) | 64.7 |

The last row is lower than the 10 Dec row, but that does not mean the game got slower. The last row is an **average over all of free play**, heaviest streaming included. The 10 Dec row is a median over a calmer stretch of one long run.

---

## What this fork adds

The approved base after the A/B series. Δ is what the frame or GPU time **loses when the switch is taken out**, measured against two runs of the base.

| Switch | What it does | Without it | Verdict |
|---|---|---|---|
| `VICTORY_METAL_SERIAL_COMPUTE=0` | Compute dispatches run concurrently instead of one by one | frame +14.4 ms, `gpu_ms` +19.5 ms; 2 GPU faults | keep |
| `VICTORY_F16_HOST=1` + `VICTORY_LEGACY_MUL=plain` | Native half-precision maths; plain multiply | frame +10.0 ms, `gpu_ms` +12.1 ms | keep |
| `VICTORY_METAL_MESH_PULL=1` (+ `_AHEAD`) | Mesh draws run as compute before the pass (the M1 has no mesh shading) | frame +7.4 ms, `gpu_ms` +8.8 ms | keep |
| `VICTORY_METAL_DETILE_FAST=1` + `VICTORY_METAL_BG_REFRESH=1` | Texture streaming: faster detiling, background refresh | `upload_ms` +5.1 ms | keep |
| `VICTORY_METAL_STREAM_FAST=1` | Five parts of texture streaming: wrap directory and cache, upload queue, one-pass hashing, block-wise detiling | `upload_ms` +1.7 ms in comparable windows; frame time the same | keep |
| `VICTORY_HOST_DAZ=1`, `VICTORY_HALVES_GROUP_SKIP=1` | Denormals as zero; group-wide skips in the shadow walkers | measured on older builds only | keep, re-check |
| `VICTORY_METAL_CLAMP_NO_SPLIT=1` | No encoder split at indirect clamps | about 106 more encoder splits a frame, but frame +0.4 ms and `gpu_ms` −2.1 ms, both within the noise | neutral; kept, review in v0.1.1 |
| `VICTORY_METAL_RR_FRAG_WAIT=3` | Half the render passes wait only before the fragment stage | `gpu_ms` −4.3 ms in a day scene, +1.1 and +3.2 ms in night scenes: about 0 on average | neutral; kept, review in v0.1.1 |
| `VICTORY_MERGE_DRAWS=1` | Merges indirect mesh draws | no loss without it; 29% fewer graphics pipelines | **removed** |
| `VICTORY_METAL_BUDGET_GB=22` | Keeps a few empty Metal heaps | no change in CPU or GPU time | not raised |

The full approved launch set, the per-switch verdicts and the open questions are kept with the measurement notes. ZverDVD's **Recommended** preset is that set.

### Tested and ruled out on the M1 Max

| Idea | Result |
|---|---|
| Metal IR conversion without bounds checks (`FAST_IR`) | faster, but command buffers fail (code 4) on this GPU |
| Enhanced barrier groups (`METAL_ENHANCED_BARRIERS`) | 2.75 ms slower; the first version faulted the GPU at load |
| Extra shader optimisation passes (`SHADER_OPT=65`) | GPU time unchanged |
| `VICTORY_MEMORY_FAST` | 0.73 fps and GPU errors |

Still in the base but unproven: five small shader switches (`FAST_MINMAX`, `HALVES_FAST_FIRST`, `MSC_STAGE_FLAGS`, `MERGE_PASSES`, `RT_LAZY_USAGE`). Without them the frame was 3.1 ms longer and `gpu_ms` 0.2 ms shorter. Both are below what one run can tell apart.

---

## How we measure

- **Free runs.** Each run is ordinary play: walking, driving, cut-scenes. There is no fixed bench scene, and runs last 6–18 minutes.
- **Warm cache only.** The first run after a rebuild of the shaders or the bridge is a warm-up and is not counted. A window is used only if:
  - no shader was compiled in it;
  - the pipeline queue holds 8 or fewer;
  - it starts at least 1 minute after the game first reached full GPU load.
- **Load correction.** Scenes differ by up to 15 ms. Every comparison is corrected for the scene's load: a linear model on draws and dispatches a frame, fitted with a separate term for each run.
- **Run-to-run noise.** Three pairs of repeated runs put it at about **2.3 ms** of frame time and **3.2 ms** of `gpu_ms` per run.
  - So a single run against a single run can only show an effect of 5.5–6.4 ms or more.
  - Smaller effects need two runs per variant.
  - CPU counters such as `upload_ms` are steadier: 1 ms already shows.
- **Standing still is another load.** With the character standing, almost nothing streams in, the GPU is the only limit, and the frame looks several ms faster. Such stretches are compared separately.
- **Nothing else runs.** No builds or tests run on the Mac during a measured run. Two runs of this series were partly overlapped by builds, and those windows were cut out.
- **Logged switches.** Every log starts with the commit, the build times and a dump of all `VICTORY_*` switches. Each run is checked against the intended set before it is used.

---

## Known limitations

- **GPU-bound most of the time.** Of the 73.0 ms average frame, the GPU is busy for 64.7 ms. The frame is split between compute (tiled lighting, shadow cascades, the 1080p temporal resolve) and about 150 render passes a frame.
- **CPU-bound while streaming.** In the heavy streaming windows the frame runs 14.6 ms past the GPU time.
  - Texture streaming costs 3–5 ms a frame of uploads.
  - Heap synchronisation costs 7–10 ms a frame.
  - These are the largest CPU costs left.
- **GPU page faults (code 3).** In older builds a command buffer failed now and then. This happened at 13.8–18.2 GiB of GPU memory, always far below the 25.0 GiB working set. It is not a memory limit, but the GPU reading memory that is already gone.
  - The current build has not faulted during play in 204.7 minutes; one fault came while the world loaded, in a test run without `CLAMP_NO_SPLIT`.
  - A 25–30 minute run is still owed: earlier faults came as late as minute 16.
  - The remaining suspects are being taken out one at a time.
- **Code 9.** In 3 of 19 runs one command buffer failed: twice while the world loaded, once during play. The game went on each time.
- **Cold first start.** The first run with a new shader cache translates shaders for several minutes. In some runs pipelines are still being built in the background for the first 3–7 minutes.
- **Series X profile.** Never measured on the M1 Max: experimental.
- **Only one machine.** Everything here was measured on one M1 Max with 32 GB. Other chips and smaller memory have not been tried with this fork.

---

## ZverDVD, the launcher

**ZverDVD** is a native macOS app that sets everything this README talks about in one window and starts the run:
- the console profile and output;
- texture quality;
- the game-time slider;
- the paths to the game executable, saves and caches;
- the switch presets.

**Copy the command** gives the exact Terminal command, so a launcher run and a hand-typed run are the same.

- Interface in English, Russian and Portuguese (Brazil).
- Presets: **Recommended** (the approved base), Stable, Diagnostics, Custom. Each switch has a card with what it does and what was measured.
- Unsigned: macOS asks you once to allow it (*System Settings → Privacy & Security → Open Anyway*).

**Download:** [ZverDVD v0.1.0](https://github.com/Animacustoms/ZverDVD_M1_Max/releases/tag/zverdvd-v0.1.0) · Build and usage: [`tools/macos/zverdvd/README.md`](tools/macos/zverdvd/README.md)

---

## Build and run

Requirements:
- an Apple Silicon Mac with 32 GB and macOS 15 or newer;
- Rosetta 2, Xcode Command Line Tools, Homebrew, rustup;
- Apple's Game Porting Toolkit `.dmg` in Downloads.

```sh
./setup.sh                                   # once: tools, Wine, D3DMetal (about an hour)
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
nice -n 10 cargo build --release -j4 -p victory --target x86_64-pc-windows-gnullvm
sh tools/macos/metal-bridge.sh target/metal-forja tools/macos/gnullvm-cc.sh
tools/macos/zverdvd/build.sh && open tools/macos/zverdvd/build/ZverDVD.app
```

Step-by-step guide: [docs/USAGE.md](docs/USAGE.md). Every switch is documented under [docs/](docs/).

---

## Credits and origins

ZverDVD is a fork of [devkingsos/ForjaVI](https://github.com/devkingsos/ForjaVI), which builds on *VIctory* and *ApplePickerVI* by halfwave50, Marvis, Pragyaan Gaur, maxdp66 and their contributors.

This project is not affiliated with or endorsed by the publisher of any game, Microsoft or Apple.

## License

[GPL-3.0-or-later](LICENSE).
