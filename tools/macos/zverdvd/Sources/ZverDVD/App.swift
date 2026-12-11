import AppKit
import ZverCore
import SwiftUI

@main
struct ZverDVDApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @State private var model = LauncherModel(snapshot: Snapshot.folder != nil)

    var body: some Scene {
        Window("ZverDVD", id: "main") {
            MainWithFlags(model: model)
        }
        .windowResizability(.contentSize)
        Window(Text(model.t("flags.window")), id: "flags") {
            FlagsView(model: model)
        }
        .defaultSize(width: 1040, height: 780)
        Settings {
            AppSettingsView(model: model)
        }
    }
}

/// The app's settings (⌘,): the interface language, apart from the system's.
struct AppSettingsView: View {
    @Bindable var model: LauncherModel

    var body: some View {
        let t = model.t
        Form {
            Picker(t("settings.language"), selection: $model.settings.language) {
                Text(t("settings.language.system", Self.name(Lang.system()))).tag("system")
                ForEach(Lang.allCases, id: \.rawValue) { Text(Self.name($0)).tag($0.rawValue) }
            }
            Text(t("settings.language.note")).font(.caption).foregroundStyle(.secondary)
            // An app outside the checkout (a downloaded release in /Applications) cannot find the scripts by itself.
            LabeledContent(t("settings.repo")) {
                HStack {
                    Text(model.settings.repoRoot.isEmpty ? "—" : model.settings.repoRoot)
                        .font(.system(.caption, design: .monospaced)).lineLimit(1).truncationMode(.middle)
                    Button(t("paths.choose")) {
                        if let p = model.choose(file: false, start: model.settings.repoRoot) {
                            model.settings.repoRoot = p
                            model.reloadCatalog()
                        }
                    }
                }
            }
            Text(t("settings.repo.note")).font(.caption).foregroundStyle(.secondary)
        }
        .padding(20)
        .frame(width: 460)
    }

    /// Each language by its own name.
    static func name(_ l: Lang) -> String {
        switch l {
        case .ru: "Русский"
        case .ptBR: "Português (Brasil)"
        case .enGB: "English (UK)"
        }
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

/// `--snapshot <folder>`: draws the windows into PNGs there, in each language, and quits. It draws the views
/// offscreen (no screen recording permission needed) and saves no settings.
enum Snapshot {
    static func argument(_ name: String) -> String? {
        let args = CommandLine.arguments
        guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
        return args[i + 1]
    }

    static var folder: String? { argument("--snapshot") }
    /// `--snapshot-exe <path>` fills the exe field for the picture.
    static var exe: String? { argument("--snapshot-exe") }

    @MainActor
    static func take(model: LauncherModel, into dir: String) async {
        if let exe { model.settings.exePath = exe }
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try? await Task.sleep(for: .milliseconds(400))
        // What "Copy the command" gives for the default (Recommended) settings, to check against a dry run.
        try? (model.command + "\n").write(toFile: dir + "/command.txt", atomically: true, encoding: .utf8)
        var written: [String] = []
        for lang in Lang.allCases {
            model.settings.language = lang.rawValue
            let tag = lang.rawValue
            render(MainView(model: model) {}.frame(width: 1080), to: dir + "/main_\(tag).png")
            render(TimeStepHelp(model: model), to: dir + "/time-help_\(tag).png")
            render(FlagsView(model: model).frame(width: 1060, height: 1500), to: dir + "/extra-flags_\(tag).png")
            if let f = model.catalog?.flag("VICTORY_METAL_MESH_PULL") {
                render(FlagInfo(flag: f, model: model), to: dir + "/flag-info_\(tag).png")
            }
            written += ["main_\(tag)", "time-help_\(tag)", "extra-flags_\(tag)", "flag-info_\(tag)"]
        }
        // Russian with a decimal comma typed in: the command still gets points.
        model.settings.language = Lang.ru.rawValue
        model.settings.timeStep = "0.1"
        model.settings.console = "series-x"
        model.set("VICTORY_METAL_BUDGET_GB", "14,4")
        render(MainView(model: model) {}.frame(width: 1080), to: dir + "/main_ru_step-0.1_series-x.png")
        written.append("main_ru_step-0.1_series-x")
        print("snapshot: wrote \(written.count) pictures to \(dir)")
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
