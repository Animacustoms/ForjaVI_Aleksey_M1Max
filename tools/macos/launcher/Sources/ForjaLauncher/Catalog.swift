import Foundation

/// tools/macos/launcher/flags.json: the switches the launcher knows, with what is known of them.
struct Catalog: Decodable {
    var version: Int
    var updated: String
    var provisionalNote: String
    var categories: [Category]
    var statuses: [Status]
    var groups: [Group]
    var flags: [Flag]
    var rules: [Rule]
    var presets: [Preset]

    enum CodingKeys: String, CodingKey {
        case version, updated, categories, statuses, groups, flags, rules, presets
        case provisionalNote = "provisional_note"
    }

    struct Category: Decodable, Hashable { var id: String; var title: String }
    struct Status: Decodable, Hashable { var id: String; var title: String; var hidden: Bool }

    struct Group: Decodable, Hashable {
        var id: String
        var title: String
        var master: String?
        var masterOn: String?
        var note: String
        enum CodingKeys: String, CodingKey { case id, title, master, note; case masterOn = "master_on" }
    }

    struct Option: Decodable, Hashable { var value: String; var label: String }

    struct Requirement: Decodable, Hashable {
        var flag: String
        var isValue: String?
        var notValue: String?
        var whenValue: String?
        var why: String
        enum CodingKeys: String, CodingKey {
            case flag, why
            case isValue = "is", notValue = "not", whenValue = "when_value"
        }
    }

    struct Flag: Decodable, Hashable, Identifiable {
        var id: String { name }
        var name: String
        var type: String
        var on: String?
        /// The value that turns it off: nil with `offIsNull` means it cannot be turned off but by not setting it.
        var off: String?
        var offIsNull: Bool
        var defaultValue: String
        var scriptDefault: String?
        var scriptProfiles: [String]?
        var values: [Option]?
        var min: Double?
        var max: Double?
        var category: String
        var status: String
        var group: String?
        var inherits: String?
        var requires: [Requirement]
        var what: String
        var gives: String
        var notGives: String
        var risks: String
        var source: String

        enum CodingKeys: String, CodingKey {
            case name, type, on, off, values, min, max, category, status, group, inherits, requires, what, gives, risks, source
            case defaultValue = "default", scriptDefault = "script_default", scriptProfiles = "script_profiles"
            case notGives = "not_gives"
        }

        init(from decoder: Decoder) throws {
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
            what = try c.decodeIfPresent(String.self, forKey: .what) ?? ""
            gives = try c.decodeIfPresent(String.self, forKey: .gives) ?? ""
            notGives = try c.decodeIfPresent(String.self, forKey: .notGives) ?? ""
            risks = try c.decodeIfPresent(String.self, forKey: .risks) ?? ""
            source = try c.decodeIfPresent(String.self, forKey: .source) ?? ""
        }

        var shortName: String {
            name.replacingOccurrences(of: "VICTORY_METAL_", with: "").replacingOccurrences(of: "VICTORY_", with: "")
        }
    }

    struct Condition: Decodable, Hashable {
        var flag: String?
        var isValue: String?
        var notValue: String?
        var anyActive: [String]?
        enum CodingKeys: String, CodingKey {
            case flag
            case isValue = "is", notValue = "not", anyActive = "any_active"
        }
    }

    struct Rule: Decodable, Hashable {
        var when: [Condition]
        var level: String?
        var message: String
    }

    struct Preset: Decodable, Hashable, Identifiable {
        var id: String
        var title: String
        var description: String
        var provisional: Bool
        var base: String?
        var graphics: [String: String]?
        var values: [String: String]
    }

    func flag(_ name: String) -> Flag? { flags.first { $0.name == name } }
    func group(_ id: String) -> Group? { groups.first { $0.id == id } }
    func status(_ id: String) -> Status? { statuses.first { $0.id == id } }
    func preset(_ id: String) -> Preset? { presets.first { $0.id == id } }

    /// A preset's values with its base's under them.
    func resolved(_ id: String) -> (values: [String: String], graphics: [String: String]) {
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

    static func load(from url: URL) throws -> Catalog {
        try JSONDecoder().decode(Catalog.self, from: Data(contentsOf: url))
    }
}
