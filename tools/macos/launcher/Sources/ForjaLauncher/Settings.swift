import Foundation

/// What the launcher keeps between runs (~/Library/Application Support/ForjaLauncher/settings.json).
struct Settings: Codable, Equatable {
    /// The ForjaVI checkout (the folder with tools/macos/forjavi-play.sh); empty: found from where the app is.
    var repoRoot: String = ""
    var console: String = "series-s"
    /// forjavi-play.sh's profile.
    var profile: String = "recomendado"
    /// VICTORY_OUTPUT; empty: the script's (1280x720, ultra-calidad 1920x1080).
    var output: String = "1920x1080"
    /// VICTORY_UI_SIZE; empty: not set (the interface is laid out for 3840x2160).
    var uiSize: String = "1920x1080"
    /// VICTORY_RENDER_SIZE; empty: the title's own 2/3.
    var renderSize: String = ""
    /// VICTORY_METAL_TEX_MIP_DROP; empty: the script's (2).
    var mipDrop: String = "1"
    /// The game's executable, as a macOS path.
    var exePath: String = ""
    var dataDir: String = ""
    var cacheDir: String = ""
    /// FORJA_LOG_DIR; empty: <repo>/runs.
    var logDir: String = ""
    /// FORJA_TAG.
    var tag: String = ""
    /// The preset last picked (the shown one is worked out from the values).
    var preset: String = "recommended"
    /// The switches the launcher sets, by name; one not here is left to the scripts.
    var flags: [String: String] = [:]
    var showHidden: Bool = false

    static var fileURL: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("ForjaLauncher", isDirectory: true).appendingPathComponent("settings.json")
    }

    static func load() -> Settings? {
        guard let data = try? Data(contentsOf: fileURL) else { return nil }
        return try? JSONDecoder().decode(Settings.self, from: data)
    }

    func save() {
        let url = Settings.fileURL
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? enc.encode(self) { try? data.write(to: url, options: .atomic) }
    }
}

enum Wine {
    /// A macOS path as Wine sees it: inside the prefix's drive_c it is C:, anything else Z: (Wine's view of /).
    static func path(_ mac: String, prefix: String? = nil) -> String {
        let p = (mac as NSString).standardizingPath
        if let prefix {
            let driveC = (prefix as NSString).appendingPathComponent("drive_c")
            if p == driveC || p.hasPrefix(driveC + "/") {
                return "C:" + String(p.dropFirst(driveC.count)).replacingOccurrences(of: "/", with: "\\")
            }
        }
        return "Z:" + p.replacingOccurrences(of: "/", with: "\\")
    }

    /// A value as the shell takes it, quoted only when it needs to be.
    static func shellQuote(_ s: String) -> String {
        if !s.isEmpty, s.allSatisfy({ $0.isLetter || $0.isNumber || ",._-:/=+@%".contains($0) }), s.allSatisfy(\.isASCII) {
            return s
        }
        return "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }
}
