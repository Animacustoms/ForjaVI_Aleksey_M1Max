// swift-tools-version:5.9
// ZverDVD: a SwiftUI front end for tools/macos/forjavi-play.sh (see README.md).
import PackageDescription

let package = Package(
    name: "ZverDVD",
    platforms: [.macOS(.v14)],
    targets: [
        // Everything that decides what the game gets (settings, Wine paths, numbers, the catalog), testable.
        .target(name: "ZverCore", path: "Sources/ZverCore"),
        .executableTarget(name: "ZverDVD", dependencies: ["ZverCore"], path: "Sources/ZverDVD"),
        .testTarget(name: "ZverCoreTests", dependencies: ["ZverCore"], path: "Tests/ZverCoreTests"),
    ]
)
