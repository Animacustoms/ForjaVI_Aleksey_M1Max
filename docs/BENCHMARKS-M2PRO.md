# Benchmarks on an M2 Pro

**Machine:** MacBook Pro 14-inch, 2023 (Mac14,9), Apple M2 Pro (10-core CPU: 6 performance + 4 efficiency; 16-core GPU), 32 GB unified memory, macOS 27.2.1 (26B131).
**Shared by every run:** native Metal, Series S profile, 1280×720 output unless noted, warm shader cache.
**Dates:** 1–3 December 2026.

## Method

- From each run we take the `metal frame summary` lines (one every 5 s) **once in the world**: those with `gpu_ms >= 40`, which leaves out menus and loading screens.
- **fps** is the average over those windows; **min** is the worst 5-second window.
- **<8 / <5** is the share of windows whose average fell below 8 and 5 fps.
- **n** is how many 5-second windows count (n=100 is about 8 minutes of play).

**Caveat:** each run was played in a different place (the cell, the café, the city, the countryside). The city costs 1–2 fps more than interiors, so only compare rows from the same place. Rows with a small n are indicative only.

## Profiles

| Profile | n | fps | min | ms/frame | GPU ms | <8 | <5 | Notes |
|---|---|---|---|---|---|---|---|---|
| **Recommended v2** (3 Dec: high-priority submit threads, fast waited pipelines, background residency, a second effect in parallel) | 129 | **9.9** | 6.0 | 104 | 97 | 7% | **0%** | Still: 10.3 fps; moving: 9.6. Heavy areas with fast camera turns still dip to 3–7 fps (same with every build tried) |
| Recommended (with sleeping waits) | 164 | 8.5 | 5.3 | 122 | 109 | 34% | **0%** | Long run through the city and the café; no window below 5 fps |
| Recommended (before sleeping waits) | 18 | 9.3 | 6.0 | 113 | 93 | 33% | 0% | Light area |
| High, 1664×936 | 54 | 7.8 | 5.1 | 135 | 114 | 57% | 0% | |
| Ultra Quality, 1080p | 42 | 6.0 | 3.4 | 179 | 134 | 90% | 29% | Best image, too slow |
| Ultra FPS (everything at minimum) | 14 | 9.9 | 7.0 | 106 | 75 | 21% | 0% | GPU time drops to 75 ms but fps doesn't rise: the CPU is the limit |
| Balanced, first days | 103 | 4.1 | 1.5 | 314 | 143 | 92% | 70% | Before the wait fixes; kept for reference |

## Experiments (same scene, A/B)

| Test | n | fps | min | <5 | Outcome |
|---|---|---|---|---|---|
| Baseline | 60 | 8.8 | 3.1 | 12% | Reference |
| + the title's AMD waits as plain code (`VICTORY_PATCH_AMD=wait`) | 86 | **9.9** | 5.0 | **0%** | **Adopted:** +1 fps and no more drops below 5 |
| + textures one level sharper (`MIP_DROP=1`) | 27 | 9.5 | 6.6 | 0% | Adopted in Ultra Quality |
| + one ~10 ms effect run in parallel (`CONCURRENT_PIPES`) | 8 | 8.4 | 5.2 | 0% | Adopted in Recommended (few samples) |
| + sleeping waits (`MWAITX_WAKE=1`) | 164 | 8.5 | 5.3 | 0% | Adopted: equal or slightly better in the same area |
| 1080p instead of 720p | 123 | 7.6 | 3.2 | 6% | −1.2 fps |
| Fast cores (`VICTORY_METAL_QOS=1`) | 114 | 9.6 | 6.2 | 0% | No real effect: macOS refuses it (EPERM) |
| All compute in parallel (`SERIAL_COMPUTE=0`) | 108 | 7.1 | 2.2 | 26% | **Dropped:** worse |
| "Fast" shaders (`FAST_MATH` / `SHADER_CLEAN`) | 9 | 7.9 | 6.3 | 0% | **Dropped:** GPU memory faults and a black screen |
| High-priority submit and completion threads (`VICTORY_METAL_HIGH_PRIORITY=1`) + `PIPELINE_WAITED_FAST=1` + `ASYNC_RESIDENCY=1` + effect `e09a85fc9ec0122c` in parallel | 129 | 9.9 | 6.0 | 0% | **Adopted** in Recommended v2 |
| Also the texture pool at high priority (`VICTORY_METAL_HIGH_PRIORITY=2`) | — | 9.45 median | — | 11% | **Dropped:** 10 high-priority threads exceed the 6 performance cores; worse load-in |
| Hold released memory until the GPU is past it (`VICTORY_METAL_HOLD_RELEASE=1`, against a GPU page fault after ~45 min) | 65 | 8.0 | 3.7 | 5% | **Not adopted:** no leak in 2 h 15 min, but measured in a heavier area, so unproven either way; off by default |
| Spread-out texture uploads (`UPLOAD_BUDGET_MB=24` + `NMT_PAGES=1`) | 33 | 7.6 | 3.0 | 3% | **Dropped:** corrupted textures and slower loading |
| Asynchronous residency (`ASYNC_RESIDENCY`) | — | — | — | — | **Dropped:** the title quits |

## What limits it today

1. **GPU:** about 95–110 ms a frame in the city at 720p.
2. **CPU and waits:** a floor of about 100–106 ms a frame even when the GPU is faster (Ultra FPS shows it).
3. **Stutters:** single frames of 250–500 ms. They partly line up with texture uploads (17–33 ms), but capping uploads didn't remove them. This is next, starting with `VICTORY_METAL_TIMELINE=1` to see what happens inside each slow frame.
4. **Long sessions:** after about 45 minutes a GPU memory fault (`PageFault`) can appear and leave the image broken until a relaunch. GPU memory reaches about 15 GB.

## Other ports tried on this machine

| Port | Result |
|---|---|
| BareMetalVI (f45c0066, no Wine) | Lifted to arm64 (4.6 GB, about 40 min). Never reached the world: it stopped when the buildings pool filled up (its issue #28) while compiling shaders, and two more attempts quit while loading |
| 3r1 Graphics V5 | Can't be installed: the base code it downloads is no longer available |
