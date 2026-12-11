import Foundation

/// What ZverDVD keeps between runs (~/Library/Application Support/ZverDVD/settings.json).
public struct Settings: Codable, Equatable, Sendable {
    /// The repository checkout (the folder with tools/macos/forjavi-play.sh); empty: found from where the app is.
    public var repoRoot: String = ""
    /// "system", "ru", "pt-BR" or "en-GB".
    public var language: String = "system"
    /// series-s (the scripts' default, not passed) or series-x (VICTORY_CONSOLE=series-x).
    public var console: String = "series-s"
    /// forjavi-play.sh's profile.
    public var profile: String = "recomendado"
    /// VICTORY_OUTPUT; empty: the script's (1280x720, ultra-calidad 1920x1080).
    public var output: String = "1920x1080"
    /// VICTORY_UI_SIZE; empty: not set (the interface is laid out for 3840x2160).
    public var uiSize: String = "1920x1080"
    /// VICTORY_RENDER_SIZE; empty: the title's own 2/3.
    public var renderSize: String = ""
    /// VICTORY_METAL_TEX_MIP_DROP; empty: the script's (2).
    public var mipDrop: String = "1"
    /// The game-time slider (`TimeStep.stops` id).
    public var timeStep: String = TimeStep.defaultID
    /// The game's executable, as a macOS path.
    public var exePath: String = ""
    public var dataDir: String = ""
    public var cacheDir: String = ""
    /// FORJA_LOG_DIR; empty: <repo>/runs.
    public var logDir: String = ""
    /// FORJA_TAG.
    public var tag: String = ""
    /// The preset last picked (the shown one is worked out from the values).
    public var preset: String = "recommended"
    /// The switches the launcher sets, by name; one not here is left to the scripts.
    public var flags: [String: String] = [:]
    public var showHidden: Bool = false

    public init() {}

    public init(from decoder: Decoder) throws {
        // Every field optional, so settings of an older launcher still load.
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = Settings()
        repoRoot = try c.decodeIfPresent(String.self, forKey: .repoRoot) ?? d.repoRoot
        language = try c.decodeIfPresent(String.self, forKey: .language) ?? d.language
        console = try c.decodeIfPresent(String.self, forKey: .console) ?? d.console
        profile = try c.decodeIfPresent(String.self, forKey: .profile) ?? d.profile
        output = try c.decodeIfPresent(String.self, forKey: .output) ?? d.output
        uiSize = try c.decodeIfPresent(String.self, forKey: .uiSize) ?? d.uiSize
        renderSize = try c.decodeIfPresent(String.self, forKey: .renderSize) ?? d.renderSize
        mipDrop = try c.decodeIfPresent(String.self, forKey: .mipDrop) ?? d.mipDrop
        timeStep = try c.decodeIfPresent(String.self, forKey: .timeStep) ?? d.timeStep
        exePath = try c.decodeIfPresent(String.self, forKey: .exePath) ?? d.exePath
        dataDir = try c.decodeIfPresent(String.self, forKey: .dataDir) ?? d.dataDir
        cacheDir = try c.decodeIfPresent(String.self, forKey: .cacheDir) ?? d.cacheDir
        logDir = try c.decodeIfPresent(String.self, forKey: .logDir) ?? d.logDir
        tag = try c.decodeIfPresent(String.self, forKey: .tag) ?? d.tag
        preset = try c.decodeIfPresent(String.self, forKey: .preset) ?? d.preset
        flags = try c.decodeIfPresent([String: String].self, forKey: .flags) ?? d.flags
        showHidden = try c.decodeIfPresent(Bool.self, forKey: .showHidden) ?? d.showHidden
        // The slider owns the time step now; an older launcher kept it among the flags.
        flags.removeValue(forKey: "VICTORY_TIME_STEP_MAX")
    }

    public static var fileURL: URL { file(in: "ZverDVD") }

    /// Where the launcher kept its settings before it was called ZverDVD; read only while fileURL does not exist.
    public static var oldFileURL: URL { file(in: "ForjaLauncher") }

    static func file(in folder: String) -> URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent(folder, isDirectory: true).appendingPathComponent("settings.json")
    }

    public static func load() -> Settings? {
        guard let data = (try? Data(contentsOf: fileURL)) ?? (try? Data(contentsOf: oldFileURL)) else { return nil }
        return try? JSONDecoder().decode(Settings.self, from: data)
    }

    public func save() {
        let url = Settings.fileURL
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? enc.encode(self) { try? data.write(to: url, options: .atomic) }
    }
}

public enum Wine {
    /// A macOS path as Wine sees it: inside the prefix's drive_c it is C:, anything else Z: (Wine's view of /).
    public static func path(_ mac: String, prefix: String? = nil) -> String {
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
    public static func shellQuote(_ s: String) -> String {
        if !s.isEmpty, s.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || ",._-:/=+@%".contains($0)) }) {
            return s
        }
        return "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }
}

/// The variables the launcher gives tools/macos/forjavi-play.sh.
public enum EnvBuilder {
    /// - numeric: the switches whose values are numbers (written with a point whatever was typed).
    /// - renderSizeOK: whether `renderSize` fits the output (else it is not passed).
    public static func build(_ s: Settings, prefix: String, numeric: Set<String>, renderSizeOK: Bool) -> [(String, String)] {
        var env: [String: String] = [:]
        for (k, v) in s.flags where k != "VICTORY_TIME_STEP_MAX" {
            env[k] = numeric.contains(k) ? EnvNumber.normalize(v) : v
        }
        if !s.output.isEmpty { env["VICTORY_OUTPUT"] = s.output }
        if !s.uiSize.isEmpty { env["VICTORY_UI_SIZE"] = s.uiSize }
        if !s.renderSize.isEmpty, renderSizeOK { env["VICTORY_RENDER_SIZE"] = s.renderSize }
        if !s.mipDrop.isEmpty { env["VICTORY_METAL_TEX_MIP_DROP"] = s.mipDrop }
        if let t = TimeStep.envValue(s.timeStep) { env["VICTORY_TIME_STEP_MAX"] = t }
        // series-s is the scripts' default: only another console is passed.
        if s.console != "series-s", !s.console.isEmpty { env["VICTORY_CONSOLE"] = s.console }
        if !s.dataDir.isEmpty { env["VICTORY_DATA_DIR"] = Wine.path(s.dataDir, prefix: prefix) }
        if !s.cacheDir.isEmpty { env["VICTORY_CACHE_DIR"] = Wine.path(s.cacheDir, prefix: prefix) }
        var out = env.sorted { $0.key < $1.key }
        if !s.logDir.isEmpty { out.insert(("FORJA_LOG_DIR", s.logDir), at: 0) }
        if !s.tag.isEmpty { out.insert(("FORJA_TAG", s.tag), at: 0) }
        return out
    }

    /// The terminal command, in the form the A/B runs are started with (from the repository root).
    public static func command(_ env: [(String, String)], profile: String, exe: String) -> String {
        var parts = env.map { "\($0.0)=\(Wine.shellQuote($0.1))" }
        parts.append("tools/macos/forjavi-play.sh")
        parts.append(profile)
        parts.append(Wine.shellQuote(exe))
        return parts.joined(separator: " ")
    }

    /// What tools/macos/play-main-mac.sh writes into VICTORY_METAL_BUDGET_GB on Macs with 32 GB or less, as it
    /// would with LC_ALL=C (45% of the memory, one decimal). In a Russian or Portuguese locale the script itself
    /// writes a comma today (legacy_cleanup.md B1).
    public static func scriptBudget(memoryBytes: UInt64) -> String? {
        guard memoryBytes > 0, memoryBytes <= 34_359_738_368 else { return nil }
        return String(format: "%.1f", locale: EnvNumber.posix, Double(memoryBytes) / 1_073_741_824 * 0.45)
    }
}
