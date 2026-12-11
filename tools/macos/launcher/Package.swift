// swift-tools-version:5.9
// ForjaVI Launcher: a SwiftUI front end for tools/macos/forjavi-play.sh (see README.md).
import PackageDescription

let package = Package(
    name: "ForjaLauncher",
    platforms: [.macOS(.v14)],
    targets: [
        // Everything that decides what the game gets (settings, Wine paths, numbers, the catalog), testable.
        .target(name: "ForjaCore", path: "Sources/ForjaCore"),
        .executableTarget(name: "ForjaLauncher", dependencies: ["ForjaCore"], path: "Sources/ForjaLauncher"),
        .testTarget(name: "ForjaCoreTests", dependencies: ["ForjaCore"], path: "Tests/ForjaCoreTests"),
    ]
)
