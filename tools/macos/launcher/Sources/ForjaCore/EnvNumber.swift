import Foundation

/// Numbers as they go into the game's environment: always with a decimal point, whatever the interface
/// language or the Mac's locale (a "14,4" is read as 14 by the bridge's atof: the METAL_BUDGET_GB bug).
public enum EnvNumber {
    static let posix = Locale(identifier: "en_US_POSIX")

    /// `x` with at most `maxFraction` decimals, a point, no trailing zeros: 0.1, 0.25, 14.4, 2.
    public static func string(_ x: Double, maxFraction: Int = 4) -> String {
        var s = String(format: "%.\(maxFraction)f", locale: posix, x)
        if s.contains(".") {
            while s.hasSuffix("0") { s.removeLast() }
            if s.hasSuffix(".") { s.removeLast() }
        }
        return s
    }

    /// A number typed by someone (either decimal sign, spaces around) as the environment takes it: "14,4" and
    /// " 14.4 " are both "14.4". Anything that is not a single number is only trimmed.
    public static func normalize(_ text: String) -> String {
        let t = text.trimmingCharacters(in: .whitespaces)
        let swapped = t.replacingOccurrences(of: ",", with: ".")
        guard t.filter({ $0 == "," || $0 == "." }).count <= 1, Double(swapped) != nil else { return t }
        return swapped
    }

    /// Whether a value would be misread by a C reader (`atof`, `strtof`) as a shorter number.
    public static func hasDecimalComma(_ value: String) -> Bool {
        value.range(of: #"^-?\d+,\d+$"#, options: .regularExpression) != nil
    }
}
