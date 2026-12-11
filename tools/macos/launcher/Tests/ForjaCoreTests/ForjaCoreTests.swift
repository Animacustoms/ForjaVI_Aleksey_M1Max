import Foundation
import XCTest
@testable import ForjaCore

/// The launcher folder (tools/macos/launcher), found from this file.
private let launcher = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

/// The compiled Localizable.xcstrings in a temporary folder (as build.sh puts it into the app), or nil.
private let compiledStrings: URL? = {
    let out = FileManager.default.temporaryDirectory.appendingPathComponent("forja-launcher-tests-\(getpid())")
    try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
    p.arguments = ["xcstringstool", "compile", launcher.appendingPathComponent("Localizable.xcstrings").path, "--output-directory", out.path]
    guard (try? p.run()) != nil else { return nil }
    p.waitUntilExit()
    return p.terminationStatus == 0 ? out : nil
}()

final class EnvNumberTests: XCTestCase {
    /// Numbers for the environment always have a point, even with the process in a Russian C locale
    /// (what made play-main-mac.sh write METAL_BUDGET_GB=14,4).
    func testEnvNumbersAlwaysUseAPoint() {
        let old = String(cString: setlocale(LC_ALL, nil))
        defer { setlocale(LC_ALL, old) }
        for loc in ["ru_RU.UTF-8", "pt_BR.UTF-8", "en_GB.UTF-8", "C"] {
            setlocale(LC_ALL, loc)
            XCTAssertEqual(EnvNumber.string(14.4), "14.4", loc)
            XCTAssertEqual(EnvNumber.string(0.1), "0.1", loc)
            XCTAssertEqual(EnvNumber.string(0.25), "0.25", loc)
            XCTAssertEqual(EnvNumber.string(2), "2", loc)
            XCTAssertEqual(EnvBuilder.scriptBudget(memoryBytes: 34_359_738_368), "14.4", loc)
        }
    }

    func testNormalizeTurnsACommaIntoAPoint() {
        XCTAssertEqual(EnvNumber.normalize("14,4"), "14.4")
        XCTAssertEqual(EnvNumber.normalize(" 14.4 "), "14.4")
        XCTAssertEqual(EnvNumber.normalize("5"), "5")
        XCTAssertEqual(EnvNumber.normalize("0x487"), "0x487")
        XCTAssertEqual(EnvNumber.normalize("1,2,3"), "1,2,3")
        XCTAssertTrue(EnvNumber.hasDecimalComma("14,4"))
        XCTAssertFalse(EnvNumber.hasDecimalComma("14.4"))
    }

    /// The interface writes numbers its own way (a comma in ru and pt-BR) and reads them back either way.
    func testInterfaceNumbersFollowTheLanguage() {
        XCTAssertEqual(Loc(.ru, resources: nil).number(14.4, fraction: 1), "14,4")
        XCTAssertEqual(Loc(.ptBR, resources: nil).number(14.4, fraction: 1), "14,4")
        XCTAssertEqual(Loc(.enGB, resources: nil).number(14.4, fraction: 1), "14.4")
        for lang in Lang.allCases {
            let t = Loc(lang, resources: nil)
            XCTAssertEqual(t.parse(t.number(14.4, fraction: 1)), 14.4, lang.rawValue)
            XCTAssertEqual(t.parse("12,5"), 12.5)
            XCTAssertEqual(t.parse("12.5"), 12.5)
        }
    }

    /// Whatever the interface language, a number typed or shown its way reaches the game with a point.
    func testEnvironmentHasNoDecimalCommaInAnyLanguage() {
        let numeric: Set = ["VICTORY_METAL_BUDGET_GB", "VICTORY_PIPELINE_WAIT_MS"]
        for lang in Lang.allCases {
            let t = Loc(lang, resources: nil)
            for step in ["0.1", "0.2", "0.25", "console"] {
                var s = Settings()
                s.language = lang.rawValue
                s.timeStep = step
                s.flags["VICTORY_METAL_BUDGET_GB"] = t.number(14.4, fraction: 1)
                s.flags["VICTORY_PIPELINE_WAIT_MS"] = t.number(7.5, fraction: 1)
                s.flags["VICTORY_TIME_STEP_MAX"] = t.number(0.05, fraction: 2)
                let env = Dictionary(uniqueKeysWithValues: EnvBuilder.build(s, prefix: "/p", numeric: numeric, renderSizeOK: true))
                XCTAssertEqual(env["VICTORY_METAL_BUDGET_GB"], "14.4", lang.rawValue)
                XCTAssertEqual(env["VICTORY_PIPELINE_WAIT_MS"], "7.5", lang.rawValue)
                XCTAssertEqual(env["VICTORY_TIME_STEP_MAX"], TimeStep.envValue(step), "\(lang.rawValue) \(step)")
                for (k, v) in env {
                    XCTAssertFalse(EnvNumber.hasDecimalComma(v), "\(lang.rawValue): \(k)=\(v)")
                }
                let cmd = EnvBuilder.command(EnvBuilder.build(s, prefix: "/p", numeric: numeric, renderSizeOK: true),
                                             profile: "recomendado", exe: "C:\\g.exe")
                XCTAssertNil(cmd.range(of: #"=\d+,\d"#, options: .regularExpression), cmd)
            }
        }
    }
}

final class TimeStepTests: XCTestCase {
    func testSpeedAtTenFps() {
        let at10 = TimeStep.stops.map { TimeStep.speed(step: $0.seconds, fps: 10) }
        XCTAssertEqual(at10[0], 2.0 / 3.0, accuracy: 1e-9)
        XCTAssertEqual(Array(at10.dropFirst()), [1, 1, 1])
        XCTAssertEqual(Loc(.enGB, resources: nil).percent(at10[0]), "67%")
        XCTAssertEqual(TimeStep.speed(step: 0.1, fps: 5), 0.5, accuracy: 1e-9)
        XCTAssertEqual(TimeStep.speed(step: 0.25, fps: 3), 0.75, accuracy: 1e-9)
        XCTAssertEqual(TimeStep.slowsBelow(step: 0.2), 5, accuracy: 1e-9)
    }

    /// The loader refuses anything up to 1/15 (time_step.rs): "as on the console" is not passed at all and
    /// cannot be chosen yet; the scripts' 0.25 is not passed either.
    func testWhatIsPassed() {
        XCTAssertNil(TimeStep.envValue("console"))
        XCTAssertFalse(TimeStep.stop("console").available)
        XCTAssertEqual(TimeStep.envValue("0.1"), "0.1")
        XCTAssertEqual(TimeStep.envValue("0.2"), "0.2")
        XCTAssertNil(TimeStep.envValue("0.25"))
        for s in TimeStep.stops where s.passed { XCTAssertGreaterThan(s.seconds, 1.0 / 15.0) }
        XCTAssertEqual(Settings().timeStep, TimeStep.defaultID)
    }

    /// Only Series X is passed: Series S is the scripts' default, so the A/B command does not change.
    func testConsole() {
        var s = Settings()
        XCTAssertFalse(EnvBuilder.build(s, prefix: "/p", numeric: [], renderSizeOK: true).contains { $0.0 == "VICTORY_CONSOLE" })
        s.console = "series-x"
        XCTAssertTrue(EnvBuilder.build(s, prefix: "/p", numeric: [], renderSizeOK: true).contains { $0 == ("VICTORY_CONSOLE", "series-x") })
    }
}

final class LanguageTests: XCTestCase {
    func testSystemLanguage() {
        XCTAssertEqual(Lang.system(["ru-RU", "en-US"]), .ru)
        XCTAssertEqual(Lang.system(["pt-BR"]), .ptBR)
        XCTAssertEqual(Lang.system(["pt-PT"]), .ptBR)
        XCTAssertEqual(Lang.system(["en-US"]), .enGB)
        XCTAssertEqual(Lang.system(["de-DE", "ru-RU"]), .enGB)
        XCTAssertEqual(Lang.system([]), .enGB)
        XCTAssertEqual(Lang.resolve("system", preferred: ["ru"]), .ru)
        XCTAssertEqual(Lang.resolve("pt-BR", preferred: ["ru"]), .ptBR)
        XCTAssertEqual(Lang.resolve("xx", preferred: ["fr"]), .enGB)
    }

    /// Every string of the catalog is in all three languages, and every key the app asks for is there.
    func testStringCatalogIsComplete() throws {
        let data = try Data(contentsOf: launcher.appendingPathComponent("Localizable.xcstrings"))
        let root = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let strings = try XCTUnwrap(root["strings"] as? [String: [String: Any]])
        for (key, entry) in strings {
            let locs = entry["localizations"] as? [String: [String: Any]] ?? [:]
            for lang in Lang.allCases {
                let value = (locs[lang.rawValue]?["stringUnit"] as? [String: Any])?["value"] as? String ?? ""
                XCTAssertFalse(value.isEmpty, "\(key) has no \(lang.rawValue)")
            }
        }
        let sources = launcher.appendingPathComponent("Sources/ForjaLauncher")
        var used = Set<String>()
        for file in try FileManager.default.contentsOfDirectory(atPath: sources.path) where file.hasSuffix(".swift") {
            let text = try String(contentsOf: sources.appendingPathComponent(file), encoding: .utf8)
            for m in text.matches(of: #/\bt\("([a-z0-9_.]+)"/#) { used.insert(String(m.1)) }
        }
        XCTAssertGreaterThan(used.count, 50)
        XCTAssertEqual(used.subtracting(strings.keys), [], "keys used in the app but missing in Localizable.xcstrings")
    }

    /// The compiled strings load per language, and %-arguments are filled in.
    func testCompiledStrings() throws {
        let res = try XCTUnwrap(compiledStrings, "xcstringstool not available")
        XCTAssertEqual(Loc(.ru, resources: res)("run.play"), "Играть")
        XCTAssertEqual(Loc(.ptBR, resources: res)("run.play"), "Jogar")
        XCTAssertEqual(Loc(.enGB, resources: res)("run.play"), "Play")
        XCTAssertEqual(Loc(.ru, resources: res)("preset.count", 3), "задано флагов: 3")
        let ru = Loc(.ru, resources: res)
        XCTAssertEqual(ru("time.stop.default", ru.number(0.25, fraction: 2)), "0,25 с (по умолчанию)")
        XCTAssertEqual(ru("mac.cpu", 10, 8, 2), "CPU 10 ядер (8 произв. + 2 энергоэфф.)")
    }

    /// British spelling in en-GB.
    func testBritishSpelling() throws {
        var en: [String] = []
        let catalog = try Catalog.load(from: launcher.appendingPathComponent("flags.json"))
        en += catalog.flags.flatMap { f -> [String] in let x = f.text(.enGB); return [x.title, x.what, x.gives, x.notGives, x.risks] }
        let xc = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: launcher.appendingPathComponent("Localizable.xcstrings"))) as? [String: Any])
        for (_, e) in xc["strings"] as? [String: [String: Any]] ?? [:] {
            if let v = ((e["localizations"] as? [String: [String: Any]])?["en-GB"]?["stringUnit"] as? [String: Any])?["value"] as? String { en.append(v) }
        }
        let american = #/\b(color|optimiz\w*|behavior|license|catalog|gray|center|analyz\w*|initializ\w*)\b/#.ignoresCase()
        for s in en { XCTAssertNil(s.firstMatch(of: american), s) }
    }
}

final class CatalogTests: XCTestCase {
    /// flags.json: every flag and every text in all three languages; the time step is not a flag any more.
    func testCatalogIsCompleteInThreeLanguages() throws {
        let c = try Catalog.load(from: launcher.appendingPathComponent("flags.json"))
        XCTAssertNil(c.flag("VICTORY_TIME_STEP_MAX"))
        XCTAssertGreaterThan(c.flags.count, 50)
        XCTAssertTrue(c.provisionalNote.isComplete)
        for f in c.flags {
            for lang in Lang.allCases {
                XCTAssertTrue(f.texts[lang.rawValue]?.isComplete ?? false, "\(f.name) \(lang.rawValue)")
            }
            for o in f.values ?? [] { XCTAssertTrue(o.label.isComplete, "\(f.name) option \(o.value)") }
            for r in f.requires { XCTAssertTrue(r.why.isComplete, "\(f.name) requires \(r.flag)") }
        }
        for x in c.categories { XCTAssertTrue(x.title.isComplete, x.id) }
        for x in c.statuses { XCTAssertTrue(x.title.isComplete, x.id) }
        for g in c.groups { XCTAssertTrue(g.title.isComplete && g.note.isComplete, g.id) }
        for r in c.rules { XCTAssertTrue(r.message.isComplete) }
        for p in c.presets { XCTAssertTrue(p.title.isComplete && p.description.isComplete, p.id) }
        for p in c.presets {
            for name in c.resolved(p.id).values.keys { XCTAssertNotNil(c.flag(name), "\(p.id): \(name)") }
        }
    }

    /// The numbers of the presets are written with a point.
    func testPresetNumbersUseAPoint() throws {
        let c = try Catalog.load(from: launcher.appendingPathComponent("flags.json"))
        for p in c.presets {
            for (k, v) in c.resolved(p.id).values { XCTAssertFalse(EnvNumber.hasDecimalComma(v), "\(p.id): \(k)=\(v)") }
        }
    }

    /// Old settings (with the time step as a flag) still load; the flag is dropped.
    func testOldSettingsLoad() throws {
        let old = #"{"repoRoot":"/r","profile":"recomendado","output":"1920x1080","flags":{"VICTORY_TIME_STEP_MAX":"0.1","VICTORY_HOST_DAZ":"1"}}"#
        let s = try JSONDecoder().decode(Settings.self, from: Data(old.utf8))
        XCTAssertEqual(s.flags, ["VICTORY_HOST_DAZ": "1"])
        XCTAssertEqual(s.language, "system")
        XCTAssertEqual(s.timeStep, TimeStep.defaultID)
        XCTAssertEqual(s.console, "series-s")
    }
}
