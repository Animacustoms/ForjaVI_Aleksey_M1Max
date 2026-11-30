#!/bin/bash
# Builds victory-metal-host (x86_64 Mac dylib) and the write_values test
# (PE), and runs the test under VIctory's Wine with the dylib injected, in a
# Wine prefix of its own (it never touches the game's). No metallib needed.
set -eu
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$ROOT"
export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"
OUT=${WRITES_OUT:-$ROOT/target/metal-writes}; mkdir -p "$OUT"
cargo build -q --release -p victory-metal-host --target x86_64-apple-darwin
cargo build -q --release -p victory-metal-proto --example write_values --target x86_64-pc-windows-gnullvm
TD=$(cargo metadata --format-version 1 --no-deps | /usr/bin/plutil -extract target_directory raw -o - -)
HOST="$TD/x86_64-apple-darwin/release/libvictory_metal_host.dylib"
EXE="$TD/x86_64-pc-windows-gnullvm/release/examples/write_values.exe"
if [ -z "${WINE:-}" ]; then
    WINE="$ROOT/target/wine-cx/bin/wine"
    [ -x "$WINE" ] || WINE="$HOME/Library/Caches/victory-macos/target/wine-cx/bin/wine"
fi
export WINEPREFIX=${WINEPREFIX:-$ROOT/target/wineprefix-metal-tests}
export WINEDEBUG=-all WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d"
export VICTORY_METAL_BOX="$OUT/box.txt"; rm -f "$OUT"/box.*
/usr/bin/env DYLD_INSERT_LIBRARIES="$HOST" "$WINE" "$EXE"
