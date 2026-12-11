#!/bin/sh
# Plays with a ForjaVI profile (native Metal, Series S, 720p).
# Usage: tools/macos/forjavi-play.sh <profile> '<Windows path of the game executable>' [series-s|series-x]
#   profiles: recomendado (default), balanceado, baja, ultra-calidad
#   the console: the third argument, else VICTORY_CONSOLE, else series-s
# Run from the repository root after the build and bridge steps of docs/USAGE.md.
# Any switch you set yourself before running this wins over the profile's (set to nothing counts as set).
# The log is runs/<date>_<time>_<profile>[_<tag>].log, and runs/<profile>.log links to the newest one.
#   FORJA_LOG_DIR=<folder> writes the logs there instead of runs/; FORJA_TAG=<word> names the run in the file name.
# It begins with what was run: the commit, when victory.exe and the Metal bridge were built, the switches given
# from outside; the game then prints every VICTORY_ variable it was started with ("switch         NAME=value").
# FORJAVI_DRY_RUN=1 prints the game's environment and command and starts nothing. WINE, WINEPREFIX and
# FORJAVI_BRIDGE (the bridge's folder in target/, metal-forja) are taken from outside too.
set -e
R=$(cd "$(dirname "$0")/../.." && pwd)
profile=${1:-recomendado}; exe=$2
[ -n "$exe" ] || { sed -n 3,13p "$0"; exit 2; }
case "$profile" in recomendado|balanceado|baja|ultra-calidad) ;; *) echo "unknown profile: $profile"; exit 2 ;; esac
console=${3:-${VICTORY_CONSOLE:-series-s}}
case "$console" in series-s|series-x) ;; *) echo "unknown console: $console (series-s or series-x)"; exit 2 ;; esac
# The switches given from outside, for the log, before any default below is added.
given=$(env | grep '^VICTORY_' | sort | tr '\n' ' ')
# Sets a variable unless it is set already (as play-main-mac.sh does).
d() { eval "[ -n \"\${$1+x}\" ]" || export "$1=$2"; }
d WINEMSYNC 1
d VICTORY_PIPELINE_WAIT_MS 50;            d VICTORY_METAL_MSC_APPLE10_FLAGS 1
d VICTORY_EXPOSURE_REALTIME 0;            d VICTORY_METAL_RESIDENCY_BATCH 1
d VICTORY_METAL_WRITABLE_ALIAS 1;         d VICTORY_METAL_SERIAL_NO_BARRIER 1
d VICTORY_PATCH_AMD wait
# The console the game is told (its --console below), in the environment for the log and play-main-mac.sh.
export VICTORY_CONSOLE="$console"
B=${FORJAVI_BRIDGE:-metal-forja}
case "$profile" in
  recomendado)   d VICTORY_METAL_CONCURRENT_PIPES c52d2de583aa484a,e09a85fc9ec0122c
                 d VICTORY_MWAITX_WAKE 1;             d VICTORY_MWAITX_US 250
                 d VICTORY_METAL_HIGH_PRIORITY 1;     d VICTORY_PIPELINE_WAITED_FAST 1
                 d VICTORY_METAL_ASYNC_RESIDENCY 1 ;;
  baja)          d VICTORY_RENDER_SCALE 0.5;          d VICTORY_LOD_SCALE 0.5 ;;
  ultra-calidad) d VICTORY_OUTPUT 1920x1080;          d VICTORY_METAL_TEX_MIP_DROP 1
                 d VICTORY_METAL_CONCURRENT_PIPES c52d2de583aa484a ;;
esac
cd "$R"
d VICTORY_GPU metal
d VICTORY_OUTPUT 1280x720
d VICTORY_METAL_TEX_MIP_DROP 2
d VICTORY_METAL_DLL "Z:$(echo "$R" | tr '/' '\\')\\target\\$B\\x86_64-windows\\victory_metal.dll"
export WINEDLLPATH="$R/target/$B:${WINEDLLPATH:-}"
d VICTORY_MSC_LIB "$R/target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
d VICTORY_NATIVE_CLEAR_LOOPS 1;           d VICTORY_NATIVE_SSE4A 1

# FORJAVI_DRY_RUN=1: nothing is stopped, waited for, logged or started; tools/macos/victory.sh prints the environment
# and the command the game would get.
if [ "${FORJAVI_DRY_RUN:-0}" = 1 ]; then
    exec tools/macos/play-main-mac.sh "$exe" --console "$console"
fi
# The run before must be gone, not only told to go: a victory.exe still unloading keeps its GPU memory counted, and a
# game started beside it ran into the accelerator's limit and froze macOS (10 December). Its wineserver is told to
# end, then both are waited for (3 minutes at most; then nothing is started). The prefix and the Wine are the ones
# tools/macos/victory.sh will use (WINEPREFIX, WINE; a relative WINE is from the repository root, as there).
wine=${WINE:-$R/target/wine-cx/bin/wine}
WINEPREFIX="${WINEPREFIX:-$R/target/wineprefix-play}" "$(dirname "$wine")/wineserver" -k 2>/dev/null || true
alive() { pgrep -f 'victory\.exe run |wine-cx/.*bin/wineserver' 2>/dev/null | tr '\n' ' '; }
waited=0
while old=$(alive); [ -n "$old" ]; do
    [ "$waited" -lt 180 ] || { echo "forjavi-play: an earlier victory.exe or wineserver is still there after ${waited} s (pid $old): not starting beside it. End it (kill $old), or wait, and run this again." >&2; exit 1; }
    [ "$waited" -gt 0 ] || echo "forjavi-play: waiting for the run before to end (pid $old)..." >&2
    sleep 1; waited=$((waited + 1))
done

exe_built="$R/target/x86_64-pc-windows-gnullvm/release/victory.exe"
dll_built="$R/target/$B/x86_64-windows/victory_metal.dll"
so_built="$R/target/$B/x86_64-unix/victory_metal.so"
built() { [ -e "$1" ] && stat -f '%Sm' -t '%Y-%m-%d %H:%M:%S' "$1" || echo MISSING; }
dir=${FORJA_LOG_DIR:-$R/runs}
mkdir -p "$dir" "$R/runs"
stamp=$(date '+%Y%m%d_%H%M%S')
log="$dir/${stamp}_$profile${FORJA_TAG:+_$FORJA_TAG}.log"
commit=$(git -C "$R" rev-parse --short HEAD 2>/dev/null) || commit=
if [ -z "$commit" ]; then commit=unknown; elif ! git -C "$R" diff --quiet HEAD 2>/dev/null; then commit="$commit with uncommitted changes"; fi
{
    echo "forjavi-play: started $(date '+%Y-%m-%d %H:%M:%S %z') profile=$profile tag=${FORJA_TAG:-none} log=$log"
    echo "forjavi-play: commit $commit"
    echo "forjavi-play: built victory.exe $(built "$exe_built")"
    echo "forjavi-play: built victory_metal.dll $(built "$dll_built"), victory_metal.so $(built "$so_built")"
    [ ! "$R/tools/macos/metal-bridge.sh" -nt "$so_built" ] || echo "forjavi-play: WARNING: tools/macos/metal-bridge.sh is newer than the built bridge: build it again (docs/USAGE.md) before measuring"
    [ "$waited" -eq 0 ] || echo "forjavi-play: waited $waited s for the run before to end"
    echo "forjavi-play: switches given from outside: ${given:-none}"
} > "$log"
# runs/<profile>.log names the newest log. An older launcher wrote the log itself there: such a file is kept beside it.
latest="$R/runs/$profile.log"
if [ -e "$latest" ] && [ ! -L "$latest" ]; then mv "$latest" "$R/runs/$profile-before-$stamp.log"; fi
ln -sfn "$log" "$latest"
echo "ForjaVI ($profile). Log: $log"
exec tools/macos/play-main-mac.sh "$exe" --console "$console" >> "$log" 2>&1
