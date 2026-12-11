import AppKit
import SwiftUI

@main
struct ForjaLauncherApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @State private var model = LauncherModel(snapshot: Snapshot.folder != nil)

    var body: some Scene {
        Window("ForjaVI Launcher", id: "main") {
            MainWithFlags(model: model)
        }
        .windowResizability(.contentSize)
        Window("Extra flags", id: "flags") {
            FlagsView(model: model)
        }
        .defaultSize(width: 980, height: 760)
    }
}

struct MainWithFlags: View {
    var model: LauncherModel
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        MainView(model: model) { openWindow(id: "flags") }
            .task {
                if let dir = Snapshot.folder { await Snapshot.take(model: model, into: dir) }
            }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

/// `--snapshot <folder>`: draws the main window and the Extra flags window into PNGs there and quits.
/// It draws the views offscreen (no screen recording permission needed) and saves no settings.
enum Snapshot {
    static var folder: String? {
        let args = CommandLine.arguments
        guard let i = args.firstIndex(of: "--snapshot"), i + 1 < args.count else { return nil }
        return args[i + 1]
    }

    /// `--snapshot-exe <path>` fills the exe field for the picture.
    static var exe: String? {
        let args = CommandLine.arguments
        guard let i = args.firstIndex(of: "--snapshot-exe"), i + 1 < args.count else { return nil }
        return args[i + 1]
    }

    @MainActor
    static func take(model: LauncherModel, into dir: String) async {
        if let exe { model.settings.exePath = exe }
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try? await Task.sleep(for: .milliseconds(400))
        render(MainView(model: model) {}.frame(width: 1060), to: dir + "/main.png")
        render(FlagsView(model: model).frame(width: 1000, height: 1500), to: dir + "/extra-flags.png")
        let hidden = model.settings.showHidden
        model.settings.showHidden = true
        render(FlagsView(model: model).frame(width: 1000, height: 2400), to: dir + "/extra-flags-all.png")
        model.settings.showHidden = hidden
        if let f = model.catalog?.flag("VICTORY_METAL_MESH_PULL") {
            render(FlagInfo(flag: f, model: model), to: dir + "/flag-info.png")
        }
        print("snapshot: wrote \(dir)/main.png, extra-flags.png, extra-flags-all.png, flag-info.png")
        NSApp.terminate(nil)
    }

    @MainActor
    static func render<V: View>(_ view: V, to path: String) {
        let host = NSHostingView(rootView: view.background(Color(nsColor: .windowBackgroundColor)))
        let size = host.fittingSize
        host.frame = NSRect(origin: .zero, size: size)
        let window = NSWindow(contentRect: host.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        host.display()
        guard let rep = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { return }
        host.cacheDisplay(in: host.bounds, to: rep)
        if let png = rep.representation(using: .png, properties: [:]) {
            try? png.write(to: URL(fileURLWithPath: path))
        }
    }
}
