#!/bin/sh
# Builds ForjaLauncher.app (arm64, macOS 14+) into tools/macos/launcher/build/, signed ad-hoc (no developer account).
# Usage: tools/macos/launcher/build.sh        then: open tools/macos/launcher/build/ForjaLauncher.app
set -e
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
swift build -c release --arch arm64
bin=$(swift build -c release --arch arm64 --show-bin-path)/ForjaLauncher
app="$here/build/ForjaLauncher.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$bin" "$app/Contents/MacOS/ForjaLauncher"
# A copy of the catalog, used only if the repository's tools/macos/launcher/flags.json is not found.
cp "$here/flags.json" "$app/Contents/Resources/flags.json"
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key><string>ForjaLauncher</string>
    <key>CFBundleIdentifier</key><string>local.forjavi.launcher</string>
    <key>CFBundleName</key><string>ForjaVI Launcher</string>
    <key>CFBundleDisplayName</key><string>ForjaVI Launcher</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>0.1</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>LSMinimumSystemVersion</key><string>14.0</string>
    <key>LSArchitecturePriority</key><array><string>arm64</string></array>
    <key>NSHighResolutionCapable</key><true/>
    <key>NSPrincipalClass</key><string>NSApplication</string>
</dict>
</plist>
PLIST
codesign --force --sign - "$app"
echo "built $app"
