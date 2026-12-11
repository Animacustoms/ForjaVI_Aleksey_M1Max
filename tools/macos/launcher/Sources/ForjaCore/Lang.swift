import Foundation

/// The launcher's languages. The interface language is the app's own setting, not the system's.
public enum Lang: String, CaseIterable, Codable, Sendable {
    case ru = "ru"
    case ptBR = "pt-BR"
    case enGB = "en-GB"

    public var locale: Locale { Locale(identifier: rawValue) }

    /// The system's first preferred language when it is one of the three (any Portuguese is pt-BR, any
    /// English en-GB), else en-GB.
    public static func system(_ preferred: [String] = Locale.preferredLanguages) -> Lang {
        guard let first = preferred.first?.lowercased() else { return .enGB }
        if first.hasPrefix("ru") { return .ru }
        if first.hasPrefix("pt") { return .ptBR }
        return .enGB
    }

    /// The setting's language: "system" (or anything unknown) follows the system.
    public static func resolve(_ setting: String, preferred: [String] = Locale.preferredLanguages) -> Lang {
        Lang(rawValue: setting) ?? system(preferred)
    }
}

/// Text of one language: the strings of the compiled Localizable.xcstrings (<lang>.lproj/Localizable.strings)
/// and numbers written as that language writes them. Numbers for the game's environment never come from
/// here: they come from `EnvNumber`.
public struct Loc {
    public let lang: Lang
    private let bundle: Bundle?

    /// `resources`: the folder holding the <lang>.lproj folders (the app's Contents/Resources).
    public init(_ lang: Lang, resources: URL?) {
        self.lang = lang
        bundle = resources.flatMap { Bundle(url: $0.appendingPathComponent("\(lang.rawValue).lproj")) }
    }

    /// The string for `key`; the key itself when the catalog has none (visible, so it gets noticed).
    public func callAsFunction(_ key: String) -> String {
        bundle?.localizedString(forKey: key, value: key, table: "Localizable") ?? key
    }

    /// The string for `key` with `%@` / `%d` filled in.
    public func callAsFunction(_ key: String, _ args: CVarArg...) -> String {
        String(format: self(key), locale: lang.locale, arguments: args)
    }

    /// A number as this language writes it (ru and pt-BR: decimal comma).
    public func number(_ x: Double, fraction: Int) -> String {
        let f = NumberFormatter()
        f.locale = lang.locale
        f.numberStyle = .decimal
        f.minimumFractionDigits = fraction
        f.maximumFractionDigits = fraction
        return f.string(from: NSNumber(value: x)) ?? String(x)
    }

    /// A share (0...1) as a whole percentage, as this language writes it.
    public func percent(_ share: Double) -> String {
        let f = NumberFormatter()
        f.locale = lang.locale
        f.numberStyle = .percent
        f.maximumFractionDigits = 0
        return f.string(from: NSNumber(value: share)) ?? "\(Int((share * 100).rounded()))%"
    }

    /// A number typed in this language (a comma or a point), or nil.
    public func parse(_ text: String) -> Double? {
        Double(EnvNumber.normalize(text))
    }
}
