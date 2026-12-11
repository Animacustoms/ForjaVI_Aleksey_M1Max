import Foundation

/// A text in the launcher's three languages (`{"ru": …, "pt-BR": …, "en-GB": …}`).
public struct LText: Decodable, Hashable, Sendable {
    public let byLang: [String: String]

    public init(from decoder: Decoder) throws {
        byLang = try decoder.singleValueContainer().decode([String: String].self)
    }

    public init(_ byLang: [String: String]) { self.byLang = byLang }

    /// The text in `lang`, else en-GB's, else Russian's.
    public func callAsFunction(_ lang: Lang) -> String {
        byLang[lang.rawValue] ?? byLang[Lang.enGB.rawValue] ?? byLang[Lang.ru.rawValue] ?? ""
    }

    public var isComplete: Bool { Lang.allCases.allSatisfy { !(byLang[$0.rawValue] ?? "").isEmpty } }
}

/// tools/macos/launcher/flags.json: the switches the launcher knows, with what is known of them.
public struct Catalog: Decodable, Sendable {
    public var version: Int
    public var updated: String
    public var provisionalNote: LText
    public var categories: [Category]
    public var statuses: [Status]
    public var groups: [Group]
    public var flags: [Flag]
    public var rules: [Rule]
    public var presets: [Preset]

    enum CodingKeys: String, CodingKey {
        case version, updated, categories, statuses, groups, flags, rules, presets
        case provisionalNote = "provisional_note"
    }

    public struct Category: Decodable, Hashable, Sendable { public var id: String; public var title: LText }
    public struct Status: Decodable, Hashable, Sendable { public var id: String; public var title: LText; public var hidden: Bool }

    public struct Group: Decodable, Hashable, Sendable {
        public var id: String
        public var title: LText
        public var master: String?
        public var masterOn: String?
        public var note: LText
        enum CodingKeys: String, CodingKey { case id, title, master, note; case masterOn = "master_on" }
    }

    public struct Option: Decodable, Hashable, Sendable { public var value: String; public var label: LText }

    public struct Requirement: Decodable, Hashable, Sendable {
        public var flag: String
        public var isValue: String?
        public var notValue: String?
        public var whenValue: String?
        public var why: LText
        enum CodingKeys: String, CodingKey {
            case flag, why
            case isValue = "is", notValue = "not", whenValue = "when_value"
        }
    }

    /// One language's description of a switch.
    public struct FlagText: Decodable, Hashable, Sendable {
        public var title: String
        public var what: String
        public var gives: String
        public var notGives: String
        public var risks: String
        public var source: String
        enum CodingKeys: String, CodingKey { case title, what, gives, risks, source; case notGives = "not_gives" }

        public var isComplete: Bool { ![title, what, gives, notGives, risks, source].contains(where: \.isEmpty) }
    }

    public struct Flag: Decodable, Hashable, Identifiable, Sendable {
        public var id: String { name }
        public var name: String
        public var type: String
        public var on: String?
        /// The value that turns it off: nil with `offIsNull` means it cannot be turned off but by not setting it.
        public var off: String?
        public var offIsNull: Bool
        public var defaultValue: String
        public var scriptDefault: String?
        public var scriptProfiles: [String]?
        public var values: [Option]?
        public var min: Double?
        public var max: Double?
        public var category: String
        public var status: String
        public var group: String?
        public var inherits: String?
        public var requires: [Requirement]
        public var texts: [String: FlagText]

        enum CodingKeys: String, CodingKey {
            case name, type, on, off, values, min, max, category, status, group, inherits, requires
            case defaultValue = "default", scriptDefault = "script_default", scriptProfiles = "script_profiles"
            case ru = "ru", ptBR = "pt-BR", enGB = "en-GB"
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            name = try c.decode(String.self, forKey: .name)
            type = try c.decode(String.self, forKey: .type)
            on = try c.decodeIfPresent(String.self, forKey: .on)
            if c.contains(.off) {
                off = try c.decodeIfPresent(String.self, forKey: .off)
                offIsNull = off == nil
            } else {
                off = type == "bool" ? "0" : nil
                offIsNull = false
            }
            defaultValue = try c.decodeIfPresent(String.self, forKey: .defaultValue) ?? ""
            scriptDefault = try c.decodeIfPresent(String.self, forKey: .scriptDefault)
            scriptProfiles = try c.decodeIfPresent([String].self, forKey: .scriptProfiles)
            values = try c.decodeIfPresent([Option].self, forKey: .values)
            min = try c.decodeIfPresent(Double.self, forKey: .min)
            max = try c.decodeIfPresent(Double.self, forKey: .max)
            category = try c.decode(String.self, forKey: .category)
            status = try c.decode(String.self, forKey: .status)
            group = try c.decodeIfPresent(String.self, forKey: .group)
            inherits = try c.decodeIfPresent(String.self, forKey: .inherits)
            requires = try c.decodeIfPresent([Requirement].self, forKey: .requires) ?? []
            var t: [String: FlagText] = [:]
            for (lang, key) in [(Lang.ru, CodingKeys.ru), (.ptBR, .ptBR), (.enGB, .enGB)] {
                if let text = try c.decodeIfPresent(FlagText.self, forKey: key) { t[lang.rawValue] = text }
            }
            texts = t
        }

        /// The description in `lang`, else en-GB's, else Russian's.
        public func text(_ lang: Lang) -> FlagText {
            texts[lang.rawValue] ?? texts[Lang.enGB.rawValue] ?? texts[Lang.ru.rawValue]
                ?? FlagText(title: shortName, what: "", gives: "", notGives: "", risks: "", source: "")
        }

        public var shortName: String {
            name.replacingOccurrences(of: "VICTORY_METAL_", with: "").replacingOccurrences(of: "VICTORY_", with: "")
        }

        /// Numbers are written with a point in the environment.
        public var isNumeric: Bool { type == "int" || type == "float" }
    }

    public struct Condition: Decodable, Hashable, Sendable {
        public var flag: String?
        public var isValue: String?
        public var notValue: String?
        public var anyActive: [String]?
        enum CodingKeys: String, CodingKey {
            case flag
            case isValue = "is", notValue = "not", anyActive = "any_active"
        }
    }

    public struct Rule: Decodable, Hashable, Sendable {
        public var when: [Condition]
        public var level: String?
        public var message: LText
    }

    public struct Preset: Decodable, Hashable, Identifiable, Sendable {
        public var id: String
        public var title: LText
        public var description: LText
        public var provisional: Bool
        public var base: String?
        public var graphics: [String: String]?
        public var values: [String: String]
    }

    public func flag(_ name: String) -> Flag? { flags.first { $0.name == name } }
    public func group(_ id: String) -> Group? { groups.first { $0.id == id } }
    public func status(_ id: String) -> Status? { statuses.first { $0.id == id } }
    public func preset(_ id: String) -> Preset? { presets.first { $0.id == id } }

    /// The switches whose values are numbers.
    public var numericNames: Set<String> { Set(flags.filter(\.isNumeric).map(\.name)) }

    /// A preset's values with its base's under them.
    public func resolved(_ id: String) -> (values: [String: String], graphics: [String: String]) {
        guard let p = preset(id) else { return ([:], [:]) }
        var values: [String: String] = [:]
        var graphics: [String: String] = [:]
        if let base = p.base {
            (values, graphics) = resolved(base)
        }
        values.merge(p.values) { _, new in new }
        graphics.merge(p.graphics ?? [:]) { _, new in new }
        return (values, graphics)
    }

    public static func load(from url: URL) throws -> Catalog {
        try JSONDecoder().decode(Catalog.self, from: Data(contentsOf: url))
    }
}
