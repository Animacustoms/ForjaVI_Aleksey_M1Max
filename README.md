# ForjaVI

ForjaVI is a build of ApplePickerVI tuned for playing on Apple Silicon Macs. It runs the title's Xbox Series build as a Windows program under Wine (through Rosetta 2) and renders with a **native Metal backend** that talks straight to the GPU, with no D3DMetal in the way.

**Source code only.** There are no game files in this repository: you need your own copy.

## What ForjaVI adds

- **Ready-to-play profiles**, from fastest to best-looking: Low, Balanced, Medium, High, Ultra Quality and Ultra FPS, plus **Recommended**, the best balance we measured on an M2 Pro.
- **PC-style keyboard and mouse controls**, which switch to a driving layout on their own (see below).
- **Metal fixes for M1/M2:** the Apple10 flags and the exposure fix, which cure a black 3D world and garbled text.
- **Smoothness metrics:** every 5 seconds the log reports fps, the slowest frame, and how many frames dropped below 5 and 8 fps.
- **Sleeping waits** (`VICTORY_MWAITX_WAKE=1`): the title sleeps while it waits on the GPU instead of spinning the CPU.

## Tech stack

**Rust** (about 334k lines) built as a Windows program, running under **Wine** (built from CrossOver's source) and **Rosetta 2**, with a **native Metal bridge** in Objective-C. Console shaders become DXIL and then Metal through Apple's **Metal Shader Converter**. The details, layer by layer: [docs/TECH-STACK.md](docs/TECH-STACK.md).

## Measured performance

MacBook Pro **M2 Pro, 32 GB**, macOS 27.2, Series S profile, 1280×720, native Metal:

| Profile | fps | Notes |
|---|---|---|
| Recommended | ~9.9 (10–11 in light areas) | 16× anisotropic filtering, no motion blur. The best balance. |
| Balanced | ~9–10 | Slightly worse image, same frame rate. |
| Ultra Quality | ~6 | Best image. |

Every test and how it was measured: [docs/BENCHMARKS-M2PRO.md](docs/BENCHMARKS-M2PRO.md). At these frame rates there are still **stutters down to 3–5 fps** while new textures and areas stream in; that is the next thing to fix.

## Requirements

- An Apple Silicon Mac with **32 GB** of memory (16 GB runs out of GPU memory).
- Xcode Command Line Tools, rustup, Homebrew and MinGW-w64.
- Your own copy of the title.

## Build and play

The full walkthrough is in [docs/USAGE.md](docs/USAGE.md). In short:

```bash
./setup.sh                                   # dependencies and Wine
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
nice -n 10 cargo build --release -j4 -p victory --target x86_64-pc-windows-gnullvm
sh tools/macos/metal-bridge.sh target/metal-sharp tools/macos/gnullvm-cc.sh   # Metal bridge
tools/macos/forjavi-play.sh recomendado '<Wine path to the executable>'
```

`play-main-mac.sh` supplies the measured defaults. Every switch is documented under [docs/](docs/).

## Controls

| Key | Action |
|---|---|
| WASD | move |
| mouse | camera |
| left / right click | shoot / aim |
| Shift | sprint |
| Space | jump |
| Ctrl | crouch |
| R | melee |
| E / F | interact, enter and exit |
| Q | take cover |
| Tab | weapon wheel |
| C or middle click | look behind |
| arrow keys | phone / D-pad |
| M | map |
| Esc or P | pause |

**Automatic driving (experimental):** when the title rumbles the triggers (a vehicle's engine and brakes), the controls switch on their own: W accelerates, S brakes, A/D steer, Shift or Space is the handbrake, F honks. They switch back 2.5 s after the rumble stops. If it isn't picked up, press `V` to toggle by hand; `VICTORY_AUTO_DRIVE=0` turns detection off.

## Credits and license

ForjaVI builds on **ApplePickerVI** (formerly Halfwave) and **VIctory**, the work of halfwave50, Marvis, Pragyaan Gaur, maxdp66 and every other author in the git history. ForjaVI's changes sit on top of that history, which is kept intact.

Licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE)). The original ApplePickerVI README is in [docs/README-ApplePickerVI.md](docs/README-ApplePickerVI.md).
