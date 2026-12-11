import AppKit
import ForjaCore
import Foundation
import Observation
import UniformTypeIdentifiers

struct Check: Identifiable {
    var id: String { name }
    var name: String
    var ok: Bool
    var detail: String
    /// A failed check that does not stop the run.
    var warning: Bool = false
}

struct Warning: Identifiable, Hashable {
    var id: String { message }
    var message: String
    var info: Bool = false
}

@Observable
final class LauncherModel {
    var settings: Settings { didSet { if !snapshotMode, settings != oldValue { settings.save() } } }
    let mac = MacInfo.collect()
    var catalog: Catalog?
    var catalogURL: URL?
    var catalogError: String?
    var running = false
    var output: [String] = []
    var lastExit: String?
    var snapshotMode = false

    @ObservationIgnored private var process: Process?
    @ObservationIgnored private var pending = ""
    @ObservationIgnored private var locs: [Lang: Loc] = [:]

    static let profiles = ["recomendado", "balanceado", "baja", "ultra-calidad"]
    static let modes = ["1280x720", "1664x936", "1920x1080", "2560x1440", "3840x2160"]
    /// Sizes of the modes' 16:9 shape offered for the render size (each checked against the output below).
    static let renderSizes = ["960x540", "1024x576", "1152x648", "1280x720", "1440x810", "1600x900", "1664x936",
                              "1920x1080", "2240x1260", "2560x1440", "2880x1620", "3200x1800", "3840x2160"]

    init(snapshot: Bool = false) {
        snapshotMode = snapshot
        settings = (snapshot ? nil : Settings.load()) ?? Settings()
        if settings.repoRoot.isEmpty, let found = LauncherModel.findRepo() { settings.repoRoot = found }
        reloadCatalog()
        if Settings.load() == nil || snapshot, let catalog, settings.flags.isEmpty {
            apply(preset: "recommended", catalog: catalog)
        }
    }

    // MARK: - Language

    /// The interface language: the app's own setting, else the system's when it is one of the three, else en-GB.
    var lang: Lang { Lang.resolve(settings.language) }

    /// The strings of the interface language (the compiled Localizable.xcstrings in the app's Resources).
    var t: Loc {
        let l = lang
        if let loc = locs[l] { return loc }
        let loc = Loc(l, resources: LauncherModel.stringsFolder)
        locs[l] = loc
        return loc
    }

    /// Where the <lang>.lproj folders are: the app's Resources, else those of a build next to the sources.
    static var stringsFolder: URL? {
        if let r = Bundle.main.resourceURL, FileManager.default.fileExists(atPath: r.appendingPathComponent("en-GB.lproj").path) {
            return r
        }
        if let repo = findRepo() {
            let built = URL(fileURLWithPath: repo).appendingPathComponent("tools/macos/launcher/build/ForjaLauncher.app/Contents/Resources")
            if FileManager.default.fileExists(atPath: built.appendingPathComponent("en-GB.lproj").path) { return built }
        }
        return nil
    }

    // MARK: - Repository and files

    /// The checkout the app was built in: up from the app bundle (or the binary) to tools/macos/forjavi-play.sh.
    static func findRepo() -> String? {
        var url = Bundle.main.bundleURL
        for _ in 0..<8 {
            url = url.deletingLastPathComponent()
            if FileManager.default.fileExists(atPath: url.appendingPathComponent("tools/macos/forjavi-play.sh").path) {
                return url.path
            }
        }
        return nil
    }

    var repo: String { settings.repoRoot }
    func inRepo(_ rel: String) -> String { (repo as NSString).appendingPathComponent(rel) }
    var prefix: String { inRepo("target/wineprefix-play") }
    var scriptPath: String { inRepo("tools/macos/forjavi-play.sh") }
    var logFolder: String { settings.logDir.isEmpty ? inRepo("runs") : settings.logDir }

    var wine: String? {
        let own = inRepo("target/wine-cx/bin/wine")
        return FileManager.default.isExecutableFile(atPath: own) ? own : nil
    }

    /// Where the game keeps saves and caches when the fields are empty: %LOCALAPPDATA%\victory in the prefix.
    var defaultLocalAppData: String {
        let users = (prefix as NSString).appendingPathComponent("drive_c/users")
        let names = (try? FileManager.default.contentsOfDirectory(atPath: users))?.filter { $0 != "Public" && !$0.hasPrefix(".") } ?? []
        let user = names.contains("crossover") ? "crossover" : (names.first ?? "crossover")
        return (users as NSString).appendingPathComponent("\(user)/AppData/Local/victory")
    }

    func reloadCatalog() {
        let candidates = [repo.isEmpty ? nil : inRepo("tools/macos/launcher/flags.json"),
                          Bundle.main.url(forResource: "flags", withExtension: "json")?.path].compactMap { $0 }
        for path in candidates where FileManager.default.fileExists(atPath: path) {
            do {
                catalog = try Catalog.load(from: URL(fileURLWithPath: path))
                catalogURL = URL(fileURLWithPath: path)
                catalogError = nil
                return
            } catch {
                catalogError = "\(path): \(error)"
            }
        }
        if catalogError == nil { catalogError = "flags.json?" }
    }

    // MARK: - Switch values

    func profileSetsIt(_ f: Catalog.Flag) -> Bool {
        guard f.scriptDefault != nil else { return false }
        if let only = f.scriptProfiles { return only.contains(settings.profile) }
        return true
    }

    /// The value the scripts give a switch the launcher leaves alone (nil: not set at all).
    func scriptValue(_ f: Catalog.Flag) -> String? {
        guard profileSetsIt(f), let v = f.scriptDefault else { return nil }
        if f.name == "VICTORY_METAL_BUDGET_GB" { return EnvBuilder.scriptBudget(memoryBytes: mac.memoryBytes) }
        if f.name == "VICTORY_METAL_MEMLOG", mac.memoryBytes > 34_359_738_368 { return nil }
        return v
    }

    /// The value the run gets: the launcher's, else the scripts', else the parent switch's, else none.
    func effective(_ name: String) -> String? {
        if let v = settings.flags[name] { return v }
        guard let f = catalog?.flag(name) else { return nil }
        if let s = scriptValue(f) { return s }
        if let parent = f.inherits, isActive(parent) { return f.on ?? "1" }
        return nil
    }

    /// The value as the program reads it, with the program's own default for none.
    func programValue(_ name: String) -> String {
        if let v = effective(name) { return v }
        return catalog?.flag(name)?.defaultValue ?? ""
    }

    func isActive(_ name: String) -> Bool {
        guard let f = catalog?.flag(name) else { return false }
        guard let v = effective(name) else { return !f.defaultValue.isEmpty && f.defaultValue != "0" && f.type == "bool" }
        if f.offIsNull { return true }
        if let off = f.off, v == off { return false }
        return !v.isEmpty && v != "0"
    }

    /// Sets a switch; a number is kept as the environment takes it (a point, whatever was typed).
    func set(_ name: String, _ value: String?) {
        guard let value else { settings.flags.removeValue(forKey: name); return }
        let numeric = catalog?.flag(name)?.isNumeric ?? false
        settings.flags[name] = numeric ? EnvNumber.normalize(value) : value
    }

    /// Turns a switch on or off: off is "0" (or its off value) where the scripts set it, else not setting it.
    func toggle(_ f: Catalog.Flag, on: Bool) {
        if on {
            set(f.name, f.on ?? "1")
            return
        }
        if f.offIsNull {
            set(f.name, nil)
        } else if profileSetsIt(f) || (f.inherits.map(isActive) ?? false) || f.defaultValue == (f.on ?? "1") {
            set(f.name, f.off ?? "0")
        } else {
            set(f.name, nil)
        }
    }

    /// A group with a master: the master and its members that are not empty or dead, on or off together.
    func toggle(group: Catalog.Group, on: Bool) {
        guard let catalog else { return }
        for f in catalog.flags where f.group == group.id && !["empty", "dead"].contains(f.status) && f.inherits == nil {
            toggle(f, on: on)
        }
    }

    // MARK: - Presets

    func apply(preset id: String, catalog: Catalog? = nil) {
        guard let catalog = catalog ?? self.catalog else { return }
        settings.preset = id
        if id == "custom" { return }
        let r = catalog.resolved(id)
        settings.flags = r.values
        if let o = r.graphics["VICTORY_OUTPUT"] { settings.output = o }
        if let u = r.graphics["VICTORY_UI_SIZE"] { settings.uiSize = u }
        if let m = r.graphics["VICTORY_METAL_TEX_MIP_DROP"] { settings.mipDrop = m }
        if !settings.renderSize.isEmpty, !renderOptions.contains(settings.renderSize) { settings.renderSize = "" }
    }

    /// The preset the current values are, or "custom".
    var currentPreset: String {
        guard let catalog else { return "custom" }
        for p in catalog.presets where p.id != "custom" {
            let r = catalog.resolved(p.id)
            if r.values == settings.flags,
               (r.graphics["VICTORY_OUTPUT"] ?? settings.output) == settings.output,
               (r.graphics["VICTORY_UI_SIZE"] ?? settings.uiSize) == settings.uiSize,
               (r.graphics["VICTORY_METAL_TEX_MIP_DROP"] ?? settings.mipDrop) == settings.mipDrop {
                if settings.preset == p.id { return p.id }
                if catalog.resolved(settings.preset).values == r.values, settings.preset != "custom" { return settings.preset }
                return p.id
            }
        }
        return "custom"
    }

    // MARK: - Graphics

    /// The output the run gets (the scripts' when the field is empty).
    var effectiveOutput: String {
        if !settings.output.isEmpty { return settings.output }
        return settings.profile == "ultra-calidad" ? "1920x1080" : "1280x720"
    }

    static func size(_ s: String) -> (Int, Int)? {
        let parts = s.lowercased().split(separator: "x")
        guard parts.count == 2, let w = Int(parts[0]), let h = Int(parts[1]) else { return nil }
        return (w, h)
    }

    /// The sizes VICTORY_RENDER_SIZE takes for the output: the output's shape exactly, 0.5 to 2.0 of it, at most
    /// 3840x2160 (resolution.rs parse_render_size, with its f32 truncation).
    var renderOptions: [String] {
        guard let (ow, oh) = Self.size(effectiveOutput) else { return [] }
        return Self.renderSizes.filter { spec in
            guard let (w, h) = Self.size(spec), w <= 3840, h <= 2160 else { return false }
            let first: Float = Float(w) / Float(ow)
            let candidates: [Float] = [first, first.nextUp]
            return candidates.contains { (s: Float) -> Bool in
                Self.renders(ow, oh, s, w, h)
            }
        }
    }

    private static func renders(_ ow: Int, _ oh: Int, _ s: Float, _ w: Int, _ h: Int) -> Bool {
        guard s >= 0.5, s <= 2.0 else { return false }
        let rw: Float = Float(ow) * s
        let rh: Float = Float(oh) * s
        return Int(rw) == w && Int(rh) == h
    }

    // MARK: - Environment and command

    /// The variables the launcher gives the script, sorted, as the terminal runs set them.
    var environment: [(String, String)] {
        EnvBuilder.build(settings, prefix: prefix, numeric: catalog?.numericNames ?? [],
                         renderSizeOK: renderOptions.contains(settings.renderSize))
    }

    var exeWine: String { settings.exePath.isEmpty ? "" : Wine.path(settings.exePath, prefix: prefix) }

    /// The command for a terminal in the repository root, in the form the A/B runs are started with.
    var command: String {
        EnvBuilder.command(environment, profile: settings.profile, exe: exeWine.isEmpty ? t("command.exe_placeholder") : exeWine)
    }

    // MARK: - Checks

    var checks: [Check] {
        let fm = FileManager.default
        var out: [Check] = []
        let repoOK = !repo.isEmpty && fm.fileExists(atPath: scriptPath)
        out.append(Check(name: t("check.repo"), ok: repoOK, detail: repoOK ? repo : t("check.repo.missing")))
        guard repoOK else { return out }
        out.append(Check(name: "Wine", ok: wine != nil,
                         detail: wine != nil ? "target/wine-cx/bin/wine" : t("check.wine.missing")))
        let msc = "target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
        let mscOK = fm.fileExists(atPath: inRepo(msc))
        out.append(Check(name: "Metal Shader Converter", ok: mscOK, detail: mscOK ? "libmetalirconverter.dylib" : t("check.missing_file", msc)))
        let dll = "target/metal-forja/x86_64-windows/victory_metal.dll"
        let so = "target/metal-forja/x86_64-unix/victory_metal.so"
        let bridgeOK = fm.fileExists(atPath: inRepo(dll)) && fm.fileExists(atPath: inRepo(so))
        out.append(Check(name: "victory_metal.dll", ok: bridgeOK,
                         detail: bridgeOK ? t("check.built", modified(inRepo(dll))) : t("check.bridge.missing", dll, so)))
        let vexe = "target/x86_64-pc-windows-gnullvm/release/victory.exe"
        let vexeOK = fm.fileExists(atPath: inRepo(vexe))
        out.append(Check(name: "victory.exe", ok: vexeOK, detail: vexeOK ? t("check.built", modified(inRepo(vexe))) : t("check.missing_file", vexe)))
        if settings.exePath.isEmpty {
            out.append(Check(name: t("check.exe"), ok: false, detail: t("check.exe.none")))
        } else {
            let ok = fm.fileExists(atPath: settings.exePath)
            out.append(Check(name: t("check.exe"), ok: ok, detail: ok ? exeWine : t("check.missing_file", settings.exePath)))
        }
        for (label, path) in [(t("check.data_dir"), settings.dataDir), (t("check.cache_dir"), settings.cacheDir)] where !path.isEmpty {
            var dir: ObjCBool = false
            let ok = fm.fileExists(atPath: path, isDirectory: &dir) && dir.boolValue
            out.append(Check(name: label, ok: ok, detail: ok ? Wine.path(path, prefix: prefix) : t("check.missing_dir", path)))
        }
        if !running, let others = otherRun() {
            out.append(Check(name: t("check.previous"), ok: false, detail: t("check.previous.alive", others), warning: true))
        }
        return out
    }

    var blockers: [Check] { checks.filter { !$0.ok && !$0.warning } }
    var canPlay: Bool { !running && blockers.isEmpty }

    private func modified(_ path: String) -> String {
        guard let d = (try? FileManager.default.attributesOfItem(atPath: path))?[.modificationDate] as? Date else { return "?" }
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd HH:mm"
        return f.string(from: d)
    }

    /// The pids of a victory.exe run or Wine server still alive (as forjavi-play.sh looks for them).
    func otherRun() -> String? {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
        p.arguments = ["-f", "victory\\.exe run |wine-cx/.*bin/wineserver"]
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        guard (try? p.run()) != nil else { return nil }
        p.waitUntilExit()
        let s = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            .split(separator: "\n").joined(separator: " ")
        return s.isEmpty ? nil : s
    }

    // MARK: - Warnings

    var warnings: [Warning] {
        guard let catalog else { return [] }
        var out: [Warning] = []
        for rule in catalog.rules where rule.when.allSatisfy(holds) {
            out.append(Warning(message: rule.message(lang), info: rule.level == "info"))
        }
        for f in catalog.flags where isActive(f.name) && !["dead", "empty"].contains(f.status) {
            for r in f.requires {
                if let wv = r.whenValue, effective(f.name) != wv { continue }
                let v = programValue(r.flag)
                let ok = r.isValue.map { v == $0 } ?? r.notValue.map { v != $0 } ?? true
                if !ok {
                    let need = r.isValue.map { "=\($0)" } ?? r.notValue.map { " ≠ \($0)" } ?? ""
                    let short = catalog.flag(r.flag)?.shortName ?? r.flag
                    out.append(Warning(message: t("warning.requires", f.shortName, short + need, r.why(lang))))
                }
            }
        }
        if !settings.cacheDir.isEmpty { out.append(Warning(message: t("warning.cache_dir"))) }
        if settings.console == "series-x" { out.append(Warning(message: t("warning.series_x"), info: true)) }
        return out
    }

    private func holds(_ c: Catalog.Condition) -> Bool {
        if let any = c.anyActive { return any.contains(where: isActive) }
        guard let name = c.flag else { return true }
        let v = programValue(name)
        if let isV = c.isValue { return v == isV }
        if let notV = c.notValue { return v != notV }
        return true
    }

    // MARK: - Run

    func play() {
        guard canPlay else { return }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/sh")
        p.arguments = [scriptPath, settings.profile, exeWine]
        p.currentDirectoryURL = URL(fileURLWithPath: repo)
        var env = ProcessInfo.processInfo.environment.filter { !$0.key.hasPrefix("VICTORY_") && !$0.key.hasPrefix("FORJA_") }
        env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
        for (k, v) in environment { env[k] = v }
        p.environment = env
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        output = ["$ " + command]
        lastExit = nil
        pipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            let data = h.availableData
            guard !data.isEmpty else { return }
            let text = String(decoding: data, as: UTF8.self)
            DispatchQueue.main.async { self?.append(text) }
        }
        p.terminationHandler = { [weak self] proc in
            DispatchQueue.main.async {
                pipe.fileHandleForReading.readabilityHandler = nil
                guard let self else { return }
                self.running = false
                self.process = nil
                self.lastExit = self.t("run.exit", Int(proc.terminationStatus))
                self.append("\n[exit \(proc.terminationStatus)]\n")
            }
        }
        do {
            try p.run()
            process = p
            running = true
        } catch {
            output.append(t("run.failed", "\(error)"))
        }
    }

    private func append(_ text: String) {
        pending += text
        var lines = pending.components(separatedBy: "\n")
        pending = lines.removeLast()
        output.append(contentsOf: lines)
        if output.count > 400 { output.removeFirst(output.count - 400) }
    }

    /// Stops the run: tells the prefix's Wine server to end (that ends victory.exe and the game), then the script.
    func stop() {
        let server = inRepo("target/wine-cx/bin/wineserver")
        if FileManager.default.isExecutableFile(atPath: server) {
            let k = Process()
            k.executableURL = URL(fileURLWithPath: server)
            k.arguments = ["-k"]
            var env = ProcessInfo.processInfo.environment
            env["WINEPREFIX"] = prefix
            k.environment = env
            try? k.run()
        }
        process?.terminate()
        append("\n[wineserver -k: \(prefix)]\n")
    }

    func openLogs() {
        try? FileManager.default.createDirectory(atPath: logFolder, withIntermediateDirectories: true)
        NSWorkspace.shared.open(URL(fileURLWithPath: logFolder))
    }

    func copyCommand() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(command, forType: .string)
    }

    func choose(file: Bool, start: String, types: [String] = []) -> String? {
        let panel = NSOpenPanel()
        panel.canChooseFiles = file
        panel.canChooseDirectories = !file
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = !file
        if !start.isEmpty { panel.directoryURL = URL(fileURLWithPath: start).deletingLastPathComponent() }
        if file, !types.isEmpty { panel.allowedContentTypes = types.compactMap { .init(filenameExtension: $0) } }
        return panel.runModal() == .OK ? panel.url?.path : nil
    }
}
