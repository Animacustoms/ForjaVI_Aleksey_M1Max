import Foundation
import IOKit
import Metal

/// What this Mac is, read from the system (sysctl, IORegistry, Metal): nothing is written in by hand.
struct MacInfo {
    var model: String
    var modelRaw: String
    var identifier: String
    var chip: String
    var performanceCores: Int?
    var efficiencyCores: Int?
    var gpuCores: Int?
    var memoryBytes: UInt64
    var macOS: String
    var metalName: String
    var workingSetBytes: UInt64?

    static func collect() -> MacInfo {
        let chip = sysctlString("machdep.cpu.brand_string") ?? "?"
        let raw = registryString(path: "IODeviceTree:/product", key: "product-name") ?? ""
        let identifier = sysctlString("hw.model") ?? "?"
        let device = MTLCreateSystemDefaultDevice()
        let v = ProcessInfo.processInfo.operatingSystemVersion
        var os = "macOS \(v.majorVersion).\(v.minorVersion)"
        if v.patchVersion > 0 { os += ".\(v.patchVersion)" }
        if let build = sysctlString("kern.osversion") { os += " (\(build))" }
        return MacInfo(
            model: humanModel(raw: raw, chip: chip, identifier: identifier),
            modelRaw: raw,
            identifier: identifier,
            chip: chip,
            performanceCores: sysctlInt("hw.perflevel0.physicalcpu").map(Int.init),
            efficiencyCores: sysctlInt("hw.perflevel1.physicalcpu").map(Int.init),
            gpuCores: gpuCoreCount(),
            memoryBytes: UInt64(sysctlInt("hw.memsize") ?? 0),
            macOS: os,
            metalName: device?.name ?? "нет Metal-устройства",
            workingSetBytes: device.map { $0.recommendedMaxWorkingSetSize }
        )
    }

    /// "MacBook Pro (16-inch, 2021)" + "Apple M1 Max" -> "MacBook Pro 16" M1 Max 2021".
    static func humanModel(raw: String, chip: String, identifier: String) -> String {
        let shortChip = chip.hasPrefix("Apple ") ? String(chip.dropFirst(6)) : chip
        if let m = raw.firstMatch(of: #/^(.+?) \((\d+(?:\.\d+)?)-inch,? (?:[A-Za-z]+ )?(\d{4})\)$/#) {
            return "\(m.1) \(m.2)\" \(shortChip) \(m.3)"
        }
        if let m = raw.firstMatch(of: #/^(.+?) \((?:[A-Za-z]+ )?(\d{4})\)$/#) {
            return "\(m.1) \(shortChip) \(m.2)"
        }
        if !raw.isEmpty { return "\(raw), \(shortChip)" }
        return "\(identifier), \(shortChip)"
    }

    static func gb(_ bytes: UInt64) -> String {
        String(format: "%.1f ГиБ", Double(bytes) / 1_073_741_824)
    }
}

func sysctlString(_ name: String) -> String? {
    var size = 0
    guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
    var buf = [CChar](repeating: 0, count: size)
    guard sysctlbyname(name, &buf, &size, nil, 0) == 0 else { return nil }
    return String(cString: buf)
}

func sysctlInt(_ name: String) -> Int64? {
    var value: Int64 = 0
    var size = MemoryLayout<Int64>.size
    guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
    return value
}

/// A string property of an IORegistry entry (the product name is a NUL-ended byte string).
func registryString(path: String, key: String) -> String? {
    let entry = IORegistryEntryFromPath(kIOMainPortDefault, path)
    guard entry != 0 else { return nil }
    defer { IOObjectRelease(entry) }
    guard let value = IORegistryEntryCreateCFProperty(entry, key as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue() else {
        return nil
    }
    if let data = value as? Data {
        return String(decoding: data.prefix { $0 != 0 }, as: UTF8.self)
    }
    return value as? String
}

/// "gpu-core-count" of the AGX accelerator (Apple GPUs).
func gpuCoreCount() -> Int? {
    let service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"))
    guard service != 0 else { return nil }
    defer { IOObjectRelease(service) }
    let value = IORegistryEntryCreateCFProperty(service, "gpu-core-count" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue()
    return (value as? NSNumber)?.intValue
}
