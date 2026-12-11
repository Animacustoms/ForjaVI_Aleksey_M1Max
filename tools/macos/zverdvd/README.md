# ZverDVD

ZverDVD is a native macOS app (SwiftUI) for starting the console runtime in this repository on an Apple Silicon Mac. It sets the switches, paths and profile in one window and then runs the repository's own launch script, `tools/macos/forjavi-play.sh`, from the repository root. A run started from ZverDVD is the same as one typed into Terminal: **Copy the command** gives you that exact command.

ZverDVD changes no scripts and no code. It only builds the environment the script is started with.

ZverDVD contains no game files, and none come with the repository. You need your own copy of a console build.

## Requirements

| What | Notes |
|---|---|
| Apple Silicon Mac (M1 or newer) | Measured on an M1 Max with 32 GB. 16 GB runs out of GPU memory in the world. |
| macOS 14 Sonoma or newer for ZverDVD itself | The runtime's one-step setup (`./setup.sh`) asks for macOS 15 Sequoia or newer. |
| Rosetta 2 | `softwareupdate --install-rosetta` |
| A built checkout of this repository | ZverDVD only starts what the checkout has built (see below). |
| Wine | Built by `./setup.sh` from CrossOver's source into `target/wine-cx/`. |
| Apple's Game Porting Toolkit | Free from developer.apple.com → Downloads. `./setup.sh` takes D3DMetal and the Metal shader converter from it. |
| Xcode Command Line Tools, Homebrew, rustup | Needed to build the runtime. `./setup.sh` installs the rest (llvm, lld, mingw-w64…). |
| Xcode (Swift 5.9+) | Only to build ZverDVD from source. |

### The checkout ZverDVD needs

ZverDVD checks for these before it lets you press **Play**, and says which one is missing:

```sh
./setup.sh                                   # once: Homebrew tools, Wine, D3DMetal (about an hour)
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
nice -n 10 cargo build --release -j4 -p victory --target x86_64-pc-windows-gnullvm
sh tools/macos/metal-bridge.sh target/metal-forja tools/macos/gnullvm-cc.sh
```

The full walk-through is in [docs/USAGE.md](../../../docs/USAGE.md).

## Installing a release build

1. Download `ZverDVD.zip` from the release page and check it against the `.sha256` file next to it:
   ```sh
   shasum -a 256 -c ZverDVD.zip.sha256
   ```
2. Unzip it and move `ZverDVD.app` to Applications (or anywhere you like).
3. Open it the first time as described in [Opening an unsigned app](#opening-an-unsigned-app).
4. In **ZverDVD → Settings… (⌘,)**, choose **Repository folder**: the built checkout from the previous section. ZverDVD remembers it.

## Building from source

```sh
cd <your checkout>
tools/macos/zverdvd/build.sh
open tools/macos/zverdvd/build/ZverDVD.app
```

`build.sh` does these steps:
1. Runs `swift build -c release --arch arm64`.
2. Puts the result together as `build/ZverDVD.app`: the app's `Info.plist`, a copy of `flags.json`, and the interface strings compiled with `xcrun xcstringstool` into `ru.lproj`, `pt-BR.lproj` and `en-GB.lproj`.
3. Signs the app ad hoc (`codesign -s -`). No developer account is needed.

There are no third-party dependencies, and `build/` and `.build/` are not tracked by git.

An app built inside the checkout finds the repository by itself: it walks up from the `.app` to the folder that holds `tools/macos/forjavi-play.sh`.

Tests:

```sh
cd tools/macos/zverdvd && swift test
```

The package has two parts:
- `ZverCore` is a library without SwiftUI: the flag catalogue, settings, the environment, numbers, languages and the time slider. The tests cover it.
- `ZverDVD` is the app.

## Opening an unsigned app

ZverDVD is not signed with an Apple Developer ID and not notarised, so the first time you open it macOS says it cannot check it for malicious software.

1. Double-click `ZverDVD.app`, and close the warning with **Done** (not **Move to Bin**).
2. Open **System Settings → Privacy & Security**.
3. Scroll to the **Security** section. You'll see a line saying ZverDVD was blocked. Click **Open Anyway**.
4. Confirm with your password or Touch ID, then click **Open Anyway** once more.

macOS remembers this choice. You only do it once for each copy of the app.

**Fallback.** If there is no **Open Anyway** button (it disappears after about an hour), remove the quarantine flag that the download put on the app. Then open it as usual:

```sh
xattr -dr com.apple.quarantine /Applications/ZverDVD.app
```

Only do this for a copy whose SHA-256 you have checked.

## The window

### This Mac

This panel shows the model, chip, CPU and GPU core counts, memory, the macOS version, and the Metal device with its `recommendedMaxWorkingSetSize`. All of it is read from the system.

### Console profile: Series S / Series X

The runtime can present itself as either console. The two differ in how much memory the title gets and how many GPU compute units it is told about.

| Profile | What is passed | Status |
|---|---|---|
| **Xbox Series S** (default) | Nothing: the script passes `--console series-s` itself. | All measured runs use it. |
| **Xbox Series X** | `VICTORY_CONSOLE=series-x` | More title memory (10 + 3.5 GiB) and 52 compute units. Not tested on the M1 Max, so treat it as experimental. |

**Script profile** is the script's first argument:
- `recomendado` is the default and the one measured.
- `balanceado`, `baja` and `ultra-calidad` each bring defaults of their own.

### Graphics

| Setting | Variable | Notes |
|---|---|---|
| Output | `VICTORY_OUTPUT` | Only the title's own modes: 1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160. |
| Interface | `VICTORY_UI_SIZE` | The size the HUD and subtitles are laid out for. Usually the same as the output. |
| Render | `VICTORY_RENDER_SIZE` | The same shape as the output, 0.5–2.0 times its size, at most 3840x2160. Experimental, not measured. |
| Textures | `VICTORY_METAL_TEX_MIP_DROP` | 0–3: large textures lose that many of their most detailed levels. 1 is "High". |

### Game-time slow-down

This slider sets `VICTORY_TIME_STEP_MAX`, the longest step of game time that one frame may count. While frames are shorter than the step, game time runs with the clock. When a frame takes longer than the step, game time slows down for that frame:

speed = min(1, step × fps)

| Position | Slows down below | Passed? |
|---|---|---|
| 0.25 s (default) | 4 fps | No, it's the script's own value. The command stays the same as the measured runs. |
| 0.2 s | 5 fps | `VICTORY_TIME_STEP_MAX=0.2` |
| 0.1 s | 10 fps | `VICTORY_TIME_STEP_MAX=0.1` |
| As on the console (1/15 s) | 15 fps | Not available yet: it needs a fix in the launch script first. |

- **Smaller steps** give smoother motion in heavy scenes. The catch is that timers, physics and AI fall behind the clock.
- **The ⓘ button** has a calculator: type your average fps to see the game-time speed at each position.

### Paths

| Field | Variable | Empty means |
|---|---|---|
| **Game executable** (required) | the script's second argument | — |
| **Data** (saves) | `VICTORY_DATA_DIR` | `%LOCALAPPDATA%\victory\data` in the Wine prefix `target/wineprefix-play` |
| **Caches** (shaders, pipelines) | `VICTORY_CACHE_DIR` | `%LOCALAPPDATA%\victory\cache` in the same prefix |

- **Path conversion.** You pick Mac paths. ZverDVD turns them into the paths Wine sees: `C:\…` inside the prefix's `drive_c`, `Z:\…` for anything else.
- **Saves.** The data folder keeps one `<title id>/{saves, storage, temp}` folder per title. ZverDVD shows how many saves it finds there.
- **Caches.** A new cache folder means the first run is cold: shaders are translated again.

### Flag preset and Extra flags

The switches ZverDVD knows are listed in `flags.json`, in Russian, Portuguese (Brazil) and English. For each one it gives:
- category and status;
- group and dependencies;
- what it does, what it gives, what it doesn't give, its risks and its source.

Presets:

| Preset | What it is |
|---|---|
| **Recommended** (default) | The final base of v0.1.0 from the A/B runs on the M1 Max: three runs, 13.7 fps on average at a 1080p output. |
| **Stable** | For now the same as Recommended. From v0.1.1 it will leave out the two switches that turned out neutral for speed (`RR_FRAG_WAIT`, `CLAMP_NO_SPLIT`), once long runs without them confirm it. |
| **Diagnostics** | Recommended plus the CPU/GPU timing lines the measurements are read from. |
| **Custom** | Whatever you set yourself. |

**Extra flags…** opens the full list:
- **ⓘ** on any switch shows its card;
- switches that are dead on Metal or empty are hidden until you tick **Show «dead on Metal» and «empty»**.

How a switch reaches the run:
- **No value in ZverDVD:** the switch is not passed. The script's value (shown in grey as "script: …") or the program's own default applies.
- **Turning off a switch the script sets:** ZverDVD passes `=0`, or an empty value for lists. The scripts treat an empty value as set.
- **Grouped switches:** a group with a main switch (`MESH_PULL`, `STREAM_FAST`, the heap sync) is switched as a whole. Parts of `STREAM_FAST` follow it unless set themselves.
- **Numbers:** they always go into the environment with a decimal point, whatever the interface language. `14,4` typed into a field is passed as `14.4`.

The catalogue is read from `tools/macos/zverdvd/flags.json` in the repository. To change it, edit the JSON and restart ZverDVD; no rebuild is needed. The copy inside the app is used only when the repository's file is not found.

### Launch

- **Checks.** Before a run ZverDVD checks for:
  - the repository and Wine (`target/wine-cx/bin/wine`);
  - the Metal shader converter;
  - the bridge (`victory_metal.dll` / `.so`) and `victory.exe`;
  - the game executable and the folders.

  If anything is missing, **Play** is disabled and the reason is shown.
- **A run still alive.** If an earlier `victory.exe` or `wineserver` is still running, ZverDVD only warns: the script itself waits for it for up to 180 s.
- **Stop** ends the prefix's Wine server (`wineserver -k`), then the script.
- **Copy the command** gives the same run as a Terminal command, to be run from the repository root.

## Logs

Every run writes one log to `runs/` in the repository, named `<yyyymmdd_hhmmss>_<profile>.log`. **Open the logs folder** opens it.

The log begins with a header:
- the commit;
- when `victory.exe` and the Metal bridge were built;
- the switches given from outside.

After the header come the runtime's lines. With the Diagnostics preset these include the per-frame CPU/GPU timing lines.

## Settings and languages

- **Settings file:** `~/Library/Application Support/ZverDVD/settings.json`. On first start, ZverDVD reads the settings of the older launcher folder if there are any.
- **Environment:** `VICTORY_*` variables from the environment ZverDVD was opened in are not passed to the run. Only what the command shows is passed.
- **Settings window (⌘,):**
  - **Interface language:** Russian, Portuguese (Brazil) or English (UK). The default follows the system: any Portuguese gives pt-BR, any English gives en-GB, anything else gives en-GB.
  - **Repository folder**.

## Screenshots without screen recording

The windows are drawn off screen, and no game is started:

```sh
tools/macos/zverdvd/build/ZverDVD.app/Contents/MacOS/ZverDVD --snapshot <folder> [--snapshot-exe <path>]
```

For each language it writes:
- the main window;
- the time slider's help;
- Extra flags;
- one switch's ⓘ card.

It also writes one Russian main window with a 0.1 s step, Series X and a budget typed as "14,4".

## Licence

GPL-3.0-or-later, like the rest of the repository.
