// swift-tools-version:5.9
// ForjaVI Launcher: a SwiftUI front end for tools/macos/forjavi-play.sh (see README.md).
import PackageDescription

let package = Package(
    name: "ForjaLauncher",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(name: "ForjaLauncher", path: "Sources/ForjaLauncher")
    ]
)
