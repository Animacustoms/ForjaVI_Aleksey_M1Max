#!/bin/bash
# Probes 2 and 6 through the Metal Shader Converter that D3DMetal ships.
# Usage: tools/metal/msc-probes/run.sh [typed] [stages] [samplers]
# Needs WINE (CrossOver's wine) or MSC_LIB + DXC_LIB, and VICTORY_HELPER_DXC (dxc-d3dmetal).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="$HERE/../../../target/msc-probes"
mkdir -p "$OUT"
if pgrep -qf game_scarlett; then echo "the game is running; run this when it isn't" >&2; exit 1; fi
RES="$(dirname "${WINE:-/nonexistent/bin/wine}")/../lib/external/D3DMetal.framework/Versions/A/Resources"
export MSC_LIB="${MSC_LIB:-$RES/libmetalirconverter.dylib}"
export DXC_LIB="${DXC_LIB:-$RES/libdxcompiler.dylib}"
DXC="${VICTORY_HELPER_DXC:?set VICTORY_HELPER_DXC to the dxc-d3dmetal helper}"
for f in "$HERE"/hlsl/*.hlsl; do
    n=$(basename "$f" .hlsl)
    case $n in vs_*) p=vs_6_6;; ps_*) p=ps_6_6;; *) p=cs_6_6;; esac
    "$DXC" -T $p -E main -Fo "$OUT/$n.dxil" "$f"
done
clang -arch x86_64 -O2 -fobjc-arc -framework Metal -framework Foundation -o "$OUT/msc_probes" "$HERE/msc_probes.m"
DXIL_DIR="$OUT" exec "$OUT/msc_probes" "$@"
