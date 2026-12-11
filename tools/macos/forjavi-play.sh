#!/bin/sh
# Plays with a ForjaVI profile (native Metal, Series S, 720p).
# Usage: tools/macos/forjavi-play.sh <profile> '<Windows path of the game executable>'
#   profiles: recomendado (default), balanceado, baja, ultra-calidad
# Run from the repository root after the build and bridge steps of docs/USAGE.md. Other VICTORY_* switches you set are passed on.
set -e
R=$(cd "$(dirname "$0")/../.." && pwd)
profile=${1:-recomendado}; exe=$2
[ -n "$exe" ] || { sed -n 3,5p "$0"; exit 2; }
case "$profile" in recomendado|balanceado|baja|ultra-calidad) ;; *) echo "unknown profile: $profile"; exit 2 ;; esac
export WINEMSYNC=1 VICTORY_PIPELINE_WAIT_MS="${VICTORY_PIPELINE_WAIT_MS:-50}" VICTORY_METAL_MSC_APPLE10_FLAGS=1 VICTORY_EXPOSURE_REALTIME=0
export VICTORY_METAL_RESIDENCY_BATCH=1 VICTORY_METAL_WRITABLE_ALIAS=1 VICTORY_METAL_SERIAL_NO_BARRIER=1 VICTORY_PATCH_AMD=wait
B=metal-forja
case "$profile" in
  recomendado)   export VICTORY_METAL_CONCURRENT_PIPES=c52d2de583aa484a,e09a85fc9ec0122c VICTORY_MWAITX_WAKE=1 VICTORY_MWAITX_US=250
                 export VICTORY_METAL_HIGH_PRIORITY=1 VICTORY_PIPELINE_WAITED_FAST=1 VICTORY_METAL_ASYNC_RESIDENCY=1 ;;
  baja)          export VICTORY_RENDER_SCALE=0.5 VICTORY_LOD_SCALE=0.5 ;;
  ultra-calidad) export VICTORY_OUTPUT=1920x1080 VICTORY_METAL_TEX_MIP_DROP=1 VICTORY_METAL_CONCURRENT_PIPES=c52d2de583aa484a ;;
esac
cd "$R"
WINEPREFIX="$R/target/wineprefix-play" "$R/target/wine-cx/bin/wineserver" -k 2>/dev/null || true
export VICTORY_GPU=metal
export VICTORY_OUTPUT="${VICTORY_OUTPUT:-1280x720}"
export VICTORY_METAL_TEX_MIP_DROP="${VICTORY_METAL_TEX_MIP_DROP:-2}"
export VICTORY_METAL_DLL="Z:$(echo "$R" | tr '/' '\\')\\target\\$B\\x86_64-windows\\victory_metal.dll"
export WINEDLLPATH="$R/target/$B:${WINEDLLPATH:-}"
export VICTORY_MSC_LIB="$R/target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
export VICTORY_NATIVE_CLEAR_LOOPS=1 VICTORY_NATIVE_SSE4A=1
mkdir -p "$R/runs"
echo "ForjaVI ($profile). Log: runs/$profile.log"
exec tools/macos/play-main-mac.sh "$exe" --console series-s > "$R/runs/$profile.log" 2>&1
