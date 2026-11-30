# ApplePickerVI: VIctory for Apple Silicon Macs

**ApplePickerVI** (formerly Halfwave) is the Apple Silicon port of [VIctory](https://github.com/Marvisak/VIctory), a runtime that runs the Xbox Series build of GTA VI as a Windows program. On a Mac the program runs under CrossOver Wine (x86-64 code through Rosetta 2), and Apple's D3DMetal turns the game's D3D12 calls into Metal. The port combines our own Mac fixes with fixes from the Windows forks of VIctory and from VIctory for macOS. An experimental native Metal path is being built beside it and is off by default.

**Source code only. Nothing from the game is in this repository, and no game data is distributed.** You need your own copy of the game. `cargo xtask policy` keeps game material out of every commit (pre-commit hook and CI): see [docs/asset-policy.md](docs/asset-policy.md).

**It is not playable yet.** Contents: [Status](#status-30-november-2026) | [Requirements](#requirements) | [Quick start](#quick-start) | [Controls](#controls) | [Performance notes](#performance-notes) | [Switch reference](#switch-reference) | [Native Metal path](#native-metal-path) | [Tested on](#tested-on) | [Repository layout](#repository-layout) | [Development](#development) | [Contributing and issues](#contributing-and-issues) | [Credits and licence](#credits-and-licence) | [Disclaimer](#disclaimer)

## Status (30 November 2026)

The game loads the world, draws a lit picture and takes input. In the best-measured scene it runs at about 5 frames a second.

### Speed

| Scene | Mac and settings | Frame | Speed | Run | Source |
|---|---|---|---|---|---|
| Prison cell, camera still | Mac mini M5 Pro, 24 GB, macOS 27.2.1; Series X profile, `play-24gb.sh` settings (1920x1080 output, render scale 0.5); plain release build, no native-Metal switch | 191 ms | 5.2 fps | 30 Nov | [COMPATIBILITY.md](docs/metal/COMPATIBILITY.md), run P0 on `78a1c25a`: one run, median of 30 frame lines, spread of one setting about 6 ms |
| Same | Earlier builds: 193 ms without the native bridge or ray skip, 178 ms with both | 178-193 ms | 5.2-5.6 fps | 28 Nov | [PROGRESS.md](docs/metal/PROGRESS.md), N14 and N22 |
| Same | Best older run, on another branch (`cherrypicker-ottco`) with different picks; it had a 12 s freeze in the opening | 163-164 ms | 6.1 fps | 28 Nov | [PERFORMANCE.md](docs/metal/PERFORMANCE.md) |

So a frame takes about 190 ms, about 5 fps. The 178 ms and 163 ms runs came from other trees and were not repeated on the current branch; the docs do not explain why 30 November is slower than N22. On a MacBook Pro M4 Pro (48 GB), another Mac with other settings, the prison checkpoint ran at 3.2-3.3 fps and the boat mission's opening cutscene at 5.1 fps (29 Nov), and driving the boat at about 2 fps (1080p output, 27 Nov): [docs/TESTED-ON.md](docs/TESTED-ON.md). Earlier dated status lines: [docs/STATUS-HISTORY.md](docs/STATUS-HISTORY.md).

- **The settings do not move it.** In the settings experiment of 30 November (prison cell, `integration` 80b586d1) no launcher or game setting beat the baseline by more than the run-to-run noise, except the Series S profile: about 7 % lower frame time, 8 % fewer draws, a different picture. `WINEMSYNC=1` gave nothing. Source: the project's working notes (`AUTONOMOUS_STATE.md`, not in this repository); the table behind it was not checked for this README.
- **The game is CPU-bound in our copy and coherence model.** In run P0 the 191 ms were about 82 ms of our preparing work, 60 ms of GPU time and 29 ms of copying results back (the rest is not itemised). The game's own thread spends 186 of 196 ms inside our calls ([ARCHITECTURE.md](docs/metal/ARCHITECTURE.md)): D3DMetal does not let the GPU read game memory in place, so a CPU copy has to be kept in step. A working-notes estimate of 30 November (not a measurement, not checked here) puts the realistic gain of tuning this model at 15-30 ms a frame and says 30 fps is out of reach with it.
- **The earlier goal was 15 fps** on the Series X profile at the game's own setting (2560x1440 render, upscaled to 3840x2160). The measurements so far show no route to it with the current design. The estimate for a design that shares game memory with the GPU is a floor of about 50-60 ms a frame (16-20 fps); it is not measured ([PERFORMANCE.md](docs/metal/PERFORMANCE.md)).
- **Native Metal path:** off by default, nothing is routed natively yet, and a census of the prison cell (30 Nov) found that only 0.14 % to 0.30 % of GPU submissions could be taken by a native list today. See [Native Metal path](#native-metal-path).

### What works

Carried over from the README of 30 November. Seen on the maintainers' M4 Pro (48 GB) and on testers' Macs; not re-checked by eye on the current head.

- The game loads the world and gives player control. Saved games load, free roam included.
- Sunlight and shadows are right, rooms have fill light, characters and clothes draw.
- Screen reflections reach the picture, and the water simulation runs (the boat's wake and spray show).
- Cutscenes are sharp up to the black bars. Night scenes have their coloured light.

What each fix was: [docs/MAIN-FIXES.md](docs/MAIN-FIXES.md). Recent changes: [WHATS-NEW.md](WHATS-NEW.md).

### What does not work, or is not verified

As reported in the README of 30 November (M4 Pro, 48 GB) unless another source is named; none of it was re-measured for this rebuild. The full earlier wording is in [docs/STATUS-HISTORY.md](docs/STATUS-HISTORY.md).

- **Speed:** about 5 fps at best, about 2 fps driving the boat.
- **A slow state in some runs:** about a third of the runs at the prison and the boat slow down partway and stay slow (25 of 84 runs on 28 November). Two macOS settings removed the two causes in the maintainers' tests; one needs `sudo`, and neither is tested on other Macs: [docs/SLOW-RUNS.md](docs/SLOW-RUNS.md).
- **A rare crash:** in about 1 run in 27 the game's own watchdog stops it, minutes into the world. The cause is not proven. A possible second cause has a fix since 29 November (VIctory for macOS [#434](https://github.com/pragyaangaur/VIctory-macOS/pull/434)); whether the crash is gone needs many more runs.
- **Controller input is not confirmed:** a wireless Xbox controller, a DualShock 4 and a DualSense were reported working, but two fork issues (#17, #21) reported a detected pad with no input, and the input-latch fixes ported since are unverified (working notes, 30 Nov).
- **Ray tracing is off by default.** The structures build on the Mac (`VICTORY_BVH_BUILDER=1`), but once the rays reach all their memory (`VICTORY_POINTER_PAGES=3`) the boat cutscene drops to about 1.1-1.3 fps.
- **Picture gaps:** some objects flicker black for one frame in free roam; distant trees and buildings appear 5 to 35 s late after a camera cut; after some cuts the picture stays white for 3 to 4 s (11 to 13 s without the launcher's exposure settings); walls get less cyan lamp light at night than on the console; one black patch on water; at 1920x1080 output the interface is drawn twice too large.
- **The newest commits are compile-checked only.** This README was written on `integration` `fd89ff85`. Its Wine tests and game runs are pending and no fps figure exists for it (working notes, 30 Nov). The speed figures above come from `78a1c25a` and earlier.

## Requirements

- **Mac:** Apple Silicon (M1 or newer) and macOS 15 or newer; `setup.sh` checks both. The maintainers' test Mac runs macOS 27.2.1.
- **Tools:** Rosetta 2 (`softwareupdate --install-rosetta`), the Xcode command line tools (`xcode-select --install`) and [Homebrew](https://brew.sh); `setup.sh` installs rustup, llvm, lld, mingw-w64, bison, flex and pkgconf with it.
- **Disk and time:** about 15 GB free for the first build. The first `setup.sh` run takes about an hour.
- **Apple's Game Porting Toolkit:** the `.dmg`, version 4.0 beta 3 or newer, from [Apple's developer downloads](https://developer.apple.com/download/all/?q=game%20porting%20toolkit) (a free Apple account works). `setup.sh` takes D3DMetal out of it; leave the `.dmg` unopened in `~/Downloads`, or name it with `GPTK_DMG=<path>`. D3DMetal 3.0, bundled with CrossOver, hit a game assert and gave wrong depth copies ([docs/macos.md](docs/macos.md#use-d3dmetal-40-beta-3)).
- **CrossOver Wine:** nothing to download. `setup.sh` builds CodeWeavers' CrossOver 26.3 Wine (Wine 11.0) from its published source, with the patches in `tools/macos/patches` and SDL2 for controllers.
- **The game:** your own copy, in its original folder layout (`pack/<name>/<name>.rpf`). Do not flatten or symlink it.
- **Native path only:** Apple's Metal Shader Converter (separate download; the helper loads `libmetalirconverter.dylib`) and the Xcode Metal toolchain. `setup.sh` installs neither.

Memory (from [docs/macos.md](docs/macos.md) and the launchers):

- **8 GB:** no reported run in [docs/TESTED-ON.md](docs/TESTED-ON.md). docs/macos.md describes host textures filling memory into swap on an 8 GB Mac ("Host textures on Macs with 8 or 16 GB").
- **16 GB:** the smallest size with reported runs (MacBook Air M5, MacBook Pro M1 Pro and an M4: 0.25 to 2.7 fps in TESTED-ON.md). `VICTORY_SET=16gb` holds the switches testers on 16 GB Macs used: earlier texture release, shader containers kept on disk, no hang watchdog. The 16 GB M1 Pro row that names it ran with `VICTORY_ALIAS_BUFFERS=0`; the launcher's default is 1.
- **24 GB:** `tools/macos/play-24gb.sh` holds the settings of the measured Mac mini M5 Pro: aliasing off, GPU texture budget 4500 MB, 1920x1080 output at render scale 0.5, because 3840x2160 ran this Mac out of memory (comments in the script).
- **48 GB and more:** no size-specific settings. The optional macOS wire limit in [docs/SLOW-RUNS.md](docs/SLOW-RUNS.md) was only tested at 48 GB and above.

## Quick start

1. Get the code, and put the Game Porting Toolkit `.dmg` into `~/Downloads`:
   ```bash
   git clone https://github.com/halfwave50/VIctory-macOS-halfwave50.git
   cd VIctory-macOS-halfwave50
   ```
2. Build everything. If it stops, fix what it says and run it again; finished steps are skipped. Run it again on older installs to pick up SDL2 and newer Wine patches:
   ```bash
   ./setup.sh
   ```
   It builds the x86-64 libraries and CrossOver Wine, adds D3DMetal, builds VIctory and copies `victory.example.toml` to `victory.toml`.
3. Point `game_dir` in `victory.toml` at your game folder; every path in it must be outside the repository. Wine sees the Mac's root as drive `Z:`, and the launchers pass the executable as `Z:\...`. `tools/macos/victory.sh config` prints what VIctory read and says "(does not exist)" for a path Wine cannot see. Unverified: the form `game_dir` itself takes; the older README did not spell it out.
4. Optional, without the game: `tools/macos/victory.sh gpu-check` makes the renderer's D3D12 device and reports its features.
5. Start the game. The launcher sets the measured defaults, and a switch you set yourself wins:
   ```bash
   tools/macos/play-main-mac.sh "Z:\Users\you\Games\gtavi\game_scarlett_master.exe"
   ```

Presets:

- **24 GB Mac:** `tools/macos/play-24gb.sh <game folder>` (the Mac folder that holds `game_scarlett_master.exe`). With `warmup` after the folder it fills the shader cache and pipeline library first; do that once and after a translator change.
- **16 GB Mac:** `VICTORY_SET=16gb tools/macos/play-main-mac.sh "<executable>"`. Only `16gb` exists in `tools/macos/sets/` on this branch; another name is refused with a list of what exists.
- **Series S profile:** `--console series-s` after the executable, or `VICTORY_SERIES_S=1 tools/macos/play-24gb.sh <game folder>`.

The first run is slow while shaders are translated. From launch to the prison cell took about 2 to 3.5 minutes on the 24 GB Mac (28 Nov, [PROGRESS.md](docs/metal/PROGRESS.md); it varied by more than a minute between identical runs). The launcher presses Enter at 20, 30 and 40 s to get past the first screens (`VICTORY_KEYS=` turns that off).

## Controls

Pads come from XInput (slots 0 to 3). While no pad is connected, the keyboard drives one stand-in pad, only while the game's window has focus:

| Key | Pad input |
|---|---|
| W / S, A / D | Left stick up / down, left / right |
| I / K, J / L | Right stick up / down, left / right |
| Z / C | Left / right trigger |
| Enter / Backspace | A / B |
| X / Y | X / Y |
| Arrow keys | D-pad |
| Q / E | Left / right shoulder |
| F / H | Left / right stick click |
| Esc / Tab | Menu / View |

Game controllers: Wine is built with SDL2, so pads reach XInput. Run `./setup.sh` again on an older install, reconnect the pad and restart the game; macOS must recognise the controller first. Reports: a wired Xbox 360 adapter on an M1 Max, a wireless Xbox controller, a DualShock 4 on an M4 Pro and a DualSense on an M4 Max (open reports: [Status](#what-does-not-work-or-is-not-verified)).

PlayStation pads (Sony, vendor 054C) also need one registry value in the game's Wine prefix, set with no game running. Wine's HID bus otherwise prefers the raw HID device, which XInput does not see as a gamepad:

```sh
WINEPREFIX=<the game's prefix> target/wine-cx/bin/wine reg add \
  "HKLM\System\CurrentControlSet\Services\winebus" /v DisableHidraw /t REG_DWORD /d 1 /f
```

`tools/macos/victory.sh` uses `target/wineprefix-play` unless `WINEPREFIX` is set. `DisableHidraw` turns the raw HID bus off for every device; undo it with `wine reg delete "HKLM\System\CurrentControlSet\Services\winebus" /v DisableHidraw /f`. Rumble on PlayStation pads was not tested, and the launcher sends no rumble to any pad (`VICTORY_PAD_RUMBLE=0`). Details: [docs/macos.md](docs/macos.md#controls).

## Performance notes

- **Where the time goes** (prison cell, M5 Pro 24 GB, [ARCHITECTURE.md](docs/metal/ARCHITECTURE.md)): refresh copies of game memory 72-80 ms, guard faults about 25 ms, `VirtualProtect` about 12 ms, copy-back about 28 ms, descriptor heap sync 13-27 ms; the GPU is busy about 25 % of the time.
- **Why:** D3DMetal refuses `OpenExistingHeapFromAddress*`, so the GPU cannot read game memory in place. Zero-copy buffers (`VICTORY_ALIAS_BUFFERS=1`) cover private memory only and saved 17 ms of copies; reserved buffers on section heaps (`VICTORY_PHYSICAL_TILES`) wired about 7.5 GB, too much for 24 GB.
- **Output size:** 3840x2160 ran the 24 GB Mac out of memory, so its launcher uses 1080p at render scale 0.5. An older figure from a 16 GB M4: 1280x720 output took the GPU time of a world frame from about 8.4 s to 0.86 s ([docs/macos.md](docs/macos.md), `VICTORY_OUTPUT`).
- **Slow runs and measuring:** [docs/SLOW-RUNS.md](docs/SLOW-RUNS.md); the rules for comparing runs are in [DEVELOPING.md](DEVELOPING.md). One recorded frame can be replayed without the game to try GPU changes in seconds ([docs/replay.md](docs/replay.md)); recordings contain game shaders, so keep them local. Benchmark method and native-path estimates: [PERFORMANCE.md](docs/metal/PERFORMANCE.md).

## Switch reference

Every behaviour that is not the default sits behind a `VICTORY_*` environment variable, off until measured. The launchers set defaults, and a variable you set wins. The full tables are in [docs/macos.md](docs/macos.md) ("Optional switches for slow storage, low memory and speed" and the sections above it) and [WHATS-NEW.md](WHATS-NEW.md). The ten most useful:

| Switch | What it does |
|---|---|
| `VICTORY_SET=<name>` | Reads `tools/macos/sets/<name>.txt` (only `16gb` exists on this branch) |
| `VICTORY_OUTPUT=<W>x<H>` | The game's output size: 1280x720, 1664x936, 1920x1080, 2560x1440 or 3840x2160. Patches the game only where its bytes match build 1.0.2.1 |
| `VICTORY_RENDER_SCALE=<s>` | 0.5 to 2.0: the game's own upscaler's render scale (`play-24gb.sh` sets 0.5) |
| `VICTORY_PRESENT_MAX=1280x720` | Caps the host presentation pass and swap chain at 720p |
| `VICTORY_ALIAS_BUFFERS=0` or `1` | Share game buffers with the GPU instead of copying them. Launcher default 1, `play-24gb.sh` 0; needs `VICTORY_COPY_ORDER=split` |
| `VICTORY_GPU_BUDGET_MB=<MB>` | The budget host textures are kept under, in place of the device's (`play-24gb.sh` sets 4500) |
| `VICTORY_RAY_SKIP=<parts>` | Leaves out ray passes that read structures never built: `resolve`, `activate`, `shadow`, comma-separated; `1` is `resolve,activate`, `0` puts them back. `play-main-mac.sh` sets `activate,shadow`, `play-24gb.sh` sets `1` |
| `VICTORY_NO_HANG_WATCHDOG=1` | Turns off the game's hang watchdog, which a slow world load can outlast |
| `VICTORY_DIAGNOSTICS=1` | Makes `tools/macos/victory.sh` build with the debugging switches (logs, frame capture) |
| `VICTORY_METAL=1` | The experimental native Metal path (below) |

## Native Metal path

The default path hands the game's D3D12 work to Wine's D3D12 and D3DMetal. The native path, behind `VICTORY_METAL=1`, adds a route to Metal with Wine's D3D12 out of the way, to remove the CPU copies that make the default path slow. It does not yet draw anything of the game.

```
 One Windows process under CrossOver Wine (x86-64 on Apple Silicon through Rosetta 2)
 +--------------------------------------------------------------------------------+
 |  game code (Xbox Series build), mapped by victory-loader                       |
 |      | console system calls               | D3D12.X GPU calls                  |
 |      v                                    v                                    |
 |  victory-hle (console runtime)        victory-gpu (to PC D3D12; shaders from   |
 |                                        victory-shader)                         |
 +----------------------------------------------+---------------+-----------------+
                                                |               |
                    default path                |               |  VICTORY_METAL=1
                                                v               v
                          Wine D3D12 -> D3DMetal -> Metal    command ring in shared memory
                                                              (victory-metal-proto, VERSION 17)
                                                                |
                                                                v
                                         Mac-side helper dylib (victory-metal-host), injected
                                         into the same process:
                                           - Metal Shader Converter: DXIL to metallib
                                           - game memory as NoCopy Metal buffers (address registry)
                                           - descriptor-heap mirror and census counters
                                                                |
                                                                v
                                                          native Metal queue
```

The Windows side writes commands into the ring and the dylib serves them (0.20 microseconds a round trip in the 28 Nov probe); both sides must agree on the VERSION or the Mac side refuses the ring. The mirror keeps the game's descriptor heaps in the entry layout the converted shaders read (`VICTORY_METAL_MIRROR=1`); the census counts how much of the game's work a native list could take (`VICTORY_METAL_CENSUS=1`). Both only count.

| Piece | State | Source |
|---|---|---|
| Bridge: helper dylib, command ring, fences | Works; no measurable cost (183 ms with it, 193 ms without, 28 Nov) | [PROGRESS.md](docs/metal/PROGRESS.md) |
| Game memory as NoCopy buffers (address registry) | Works in the game | [PROGRESS.md](docs/metal/PROGRESS.md) |
| DXIL to Metal through the converter | All 30,725 unique shaders accepted on a macOS 26 / Apple9 target; 1,192 of 1,192 compute pipelines made in a game run (28 Nov) | [SHADER_PIPELINE.md](docs/metal/SHADER_PIPELINE.md), [PROGRESS.md](docs/metal/PROGRESS.md) |
| Render passes, draws, mesh draws, textures | Encoder and recorder built (`VICTORY_METAL_NATIVE_DRAWS`); nothing executes in a game frame | [RENDER_PATH.md](docs/metal/RENDER_PATH.md) |
| Whole submissions a native list could take | 0.14 % (67 of 47,511, recorder only) to 0.30 % (124 of 41,197); 10.8 % upper bound if textures are ignored (30 Nov, M5 Pro 24 GB) | [COMPATIBILITY.md](docs/metal/COMPATIBILITY.md) |
| Native result against D3D12, ordering against D3DMetal's queue, `VICTORY_METAL_LIFT` in the game | Not run or not measured | [COMPATIBILITY.md](docs/metal/COMPATIBILITY.md), "Not measured" |

The census's top blockers are `format reads`, `textures` and `immediate writes`, and all three must fall before a whole submission can run natively. One short later run cut `format reads` from 80.4 % to 14.7 % of submissions, with no whole submission in it. The recording switches cost 39-46 ms of the 191 ms frame, and no fps gain from the native path is expected in the near term. More: [PROGRESS.md](docs/metal/PROGRESS.md) (dated log), [RENDER_PATH.md](docs/metal/RENDER_PATH.md), [COMPATIBILITY.md](docs/metal/COMPATIBILITY.md), [ARCHITECTURE.md](docs/metal/ARCHITECTURE.md), [DECISIONS.md](docs/metal/DECISIONS.md), [BINDING_SYNC.md](docs/metal/BINDING_SYNC.md), [MIGRATION_PLAN.md](docs/metal/MIGRATION_PLAN.md).

## Tested on

Eighteen rows from testers' and maintainers' Macs, from 16 GB MacBooks to a 512 GB Mac Studio M3 Ultra, run on 27 to 29 November 2026. Reported prison-cell speeds run from under 1 fps on some 16 GB MacBooks to 6.1 fps on the Mac mini M5 Pro (24 GB); builds, profiles and settings differ, so rows are not comparable. Every row, link and credit: [docs/TESTED-ON.md](docs/TESTED-ON.md). Tried it on your Mac? Post your Mac, memory and fps in [issue #1](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/1). Screenshots and videos: [docs/gallery.md](docs/gallery.md). Other public Mac efforts, as they describe themselves (snapshot of 29 November): [docs/MAC-EFFORTS.md](docs/MAC-EFFORTS.md).

## Repository layout

| Path | What it is |
|---|---|
| `crates/victory-core`, `victory-pe` | Config, asset-policy guard, logging; read-only PE32+ analysis |
| `crates/victory-loader` | Maps and patches the game image and starts it (the Rosetta store patches live here) |
| `crates/victory-hle` | The console runtime: stand-ins for the console's system libraries, input, memory |
| `crates/victory-gpu` | D3D12.X to PC D3D12, frame replay (`src/replay/`), native Metal glue (`native_metal.rs`) |
| `crates/victory-shader` | The shader recompiler: console GPU (RDNA 2) shaders to DXIL |
| `crates/victory-formats`, `victory-pipeline`, `victory-game` | Texture layouts, BCPack and audio codecs; converter trait and cache; game-specific formats and hooks |
| `crates/victory-metal-proto`, `victory-metal-host` | The native path: ring protocol and address registry; the Mac-side Metal helper dylib |
| `apps/victory`, `xtask` | The command-line front end (`victory.exe` under Wine); `cargo xtask` (`policy`, `install-hooks`, `wide-stores`, `gdk-slots`) |
| `tests/fixtures/hle-probe` | A stand-in title of our own for loader tests |
| `tools/macos` | Wine build and patches, launchers (`victory.sh`, `play-main-mac.sh`, `play-24gb.sh`), `test-wine.sh`, `replay.sh`, switch sets |
| `tools/metal`, `tools/fleet` | Probes and Wine-run Metal examples; the Mac test fleet's worker ([docs/fleet.md](docs/fleet.md)) |

Documents: [docs/macos.md](docs/macos.md) (every Mac problem and fix), [WHATS-NEW.md](WHATS-NEW.md), [DEVELOPING.md](DEVELOPING.md), [docs/architecture.md](docs/architecture.md) (VIctory's design), [docs/asset-policy.md](docs/asset-policy.md), [docs/replay.md](docs/replay.md), [docs/metal/](docs/metal/PROGRESS.md), [docs/SLOW-RUNS.md](docs/SLOW-RUNS.md), [docs/MAIN-FIXES.md](docs/MAIN-FIXES.md), [docs/STATUS-HISTORY.md](docs/STATUS-HISTORY.md). AI coding tools can start from [AGENTS.md](https://github.com/ottco-dev/VIctory-macOS-halfwave50/blob/native-integration-20261130/AGENTS.md).

## Development

### Running the tests

```bash
./setup.sh                                  # first time: Wine, D3DMetal, VIctory
cargo test --workspace                      # native tests
WINEDLLOVERRIDES="d3d12,d3d12core,dxgi=b" tools/macos/test-wine.sh --workspace --no-fail-fast   # GPU tests under Wine
cargo xtask policy                          # the asset check; it must pass
cargo xtask install-hooks                   # run it on every commit
```

`VICTORY_DIAGNOSTICS=1 tools/macos/victory.sh ...` builds with the debugging switches. CI (`.github/workflows/ci.yml`) runs clippy and `cargo test --workspace` on Windows for every pull request.

### Conventions

- **Nothing from the game goes into git:** no executables, shaders, textures, keys, dumps or screenshots. Never run prebuilt binaries from any fork.
- **One fix per commit,** with its source at the start of the message: `from <fork> <hash>:` for a commit taken from another fork, `mac:` for our own Mac changes.
- **New behaviour goes behind a `VICTORY_*` switch,** off by default until it has been measured.
- **Mac-only code stays in its own files or functions,** so fixes from the Windows forks still apply cleanly.
- **Look at the picture first, speed second.** Passing tests is not enough: one memory change passed every test and still drew wrong pictures.

`main-mac` is the working line and updates by fast-forward only. The fixed scenes to measure and how to compare runs are in [DEVELOPING.md](DEVELOPING.md).

## Contributing and issues

Read [CONTRIBUTING.md](CONTRIBUTING.md): the one rule (nothing from the game), how to get started, where help is needed, how to make a change. Results from your Mac go to [issue #1](https://github.com/halfwave50/VIctory-macOS-halfwave50/issues/1). When you report a problem, give your Mac model, macOS version, the Game Porting Toolkit version and the full output of the command that failed, and never post or link game files. The [Mac test fleet](docs/fleet.md) runs the project's own tests on volunteers' Macs.

## Credits and licence

ApplePickerVI builds on this chain:

- [VIctory](https://github.com/Marvisak/VIctory) by Marvisak
- [VIctory for macOS](https://github.com/pragyaangaur/VIctory-macOS) by pragyaangaur and its contributors. Its own README has more on how it works, testing and debugging switches.
- The forks by hyphennn, Belobug, DexNom, myokex, avatarmanz, 64bitMango, darkworldhm, trustno1-coder and paveledits (ScarlettMac)

Named for particular work: cgaspart (SDL2 controllers, [PR #20](https://github.com/halfwave50/VIctory-macOS-halfwave50/pull/20)) and AMRL-JV (the VIctory for macOS port it comes from, [#466](https://github.com/pragyaangaur/VIctory-macOS/pull/466)). Other contributors are credited where their change is described ([WHATS-NEW.md](WHATS-NEW.md), [docs/macos.md](docs/macos.md), [docs/MAIN-FIXES.md](docs/MAIN-FIXES.md)), and the testers in [docs/TESTED-ON.md](docs/TESTED-ON.md) and [docs/gallery.md](docs/gallery.md).

The licence is GPL-3.0 ([LICENSE](LICENSE); the workspace manifest declares `GPL-3.0-or-later`). One file is not covered by it: the BCPack constant tables in `crates/victory-formats`, kept by the project owner's decision as the only exception ([docs/asset-policy.md](docs/asset-policy.md)). D3DMetal and anything else from Apple's Game Porting Toolkit stay out of the repository because Apple's licence does not allow sharing them.

## Disclaimer

This project is not affiliated with or endorsed by any game publisher, console maker or Apple. It is source code only: it contains and distributes nothing from the game, and it needs a copy of the game that you own. It is experimental software, not playable, and comes with no warranty (see the GPL). Nothing here is legal advice; you are responsible for following the law where you live. The Mac test fleet's legal scope is in [docs/fleet-legal.md](docs/fleet-legal.md).
