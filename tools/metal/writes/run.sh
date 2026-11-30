#!/bin/bash
# Builds victory-metal-host (x86_64 Mac dylib) and the bridge's write_values,
# copy_buffers and indirect tests (PE), and runs them under VIctory's Wine with the
# dylib injected, in a Wine prefix of its own (it never touches the game's).
# No metallib needed. Arguments name the tests to run (default: all three).
set -eu
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$ROOT"
export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"
OUT=${WRITES_OUT:-$ROOT/target/metal-writes}; mkdir -p "$OUT"
cargo build -q --release -p victory-metal-host --target x86_64-apple-darwin
TESTS=${*:-write_values copy_buffers indirect}
for t in $TESTS; do
    cargo build -q --release -p victory-metal-proto --example "$t" --target x86_64-pc-windows-gnullvm
done
TD=$(cargo metadata --format-version 1 --no-deps | /usr/bin/plutil -extract target_directory raw -o - -)
HOST="$TD/x86_64-apple-darwin/release/libvictory_metal_host.dylib"
if [ -z "${WINE:-}" ]; then
    WINE="$ROOT/target/wine-cx/bin/wine"
    [ -x "$WINE" ] || WINE="$HOME/Library/Caches/victory-macos/target/wine-cx/bin/wine"
fi
export WINEPREFIX=${WINEPREFIX:-$ROOT/target/wineprefix-metal-tests}
export WINEDEBUG=-all WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d"
status=0
for t in $TESTS; do
    export VICTORY_METAL_BOX="$OUT/box.txt"; rm -f "$OUT"/box.*
    /usr/bin/env DYLD_INSERT_LIBRARIES="$HOST" "$WINE" "$TD/x86_64-pc-windows-gnullvm/release/examples/$t.exe" || status=1
done
exit $status
