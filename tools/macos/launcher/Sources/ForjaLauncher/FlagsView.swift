import ForjaCore
import SwiftUI

struct FlagsView: View {
    @Bindable var model: LauncherModel
    @State private var search = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            header
            if !model.warnings.isEmpty { warningsBox }
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    ForEach(model.catalog?.categories ?? [], id: \.id) { cat in
                        let flags = visible(in: cat.id)
                        if !flags.isEmpty {
                            categorySection(cat, flags)
                        }
                    }
                }
                .padding(.vertical, 4)
            }
        }
        .padding(14)
        .frame(minWidth: 900, minHeight: 600)
        .environment(\.locale, model.lang.locale)
    }

    private var header: some View {
        let t = model.t
        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                Picker(t("flags.preset"), selection: Binding(get: { model.currentPreset }, set: { model.apply(preset: $0) })) {
                    ForEach(model.catalog?.presets ?? [], id: \.id) { Text($0.title(model.lang)).tag($0.id) }
                }
                .frame(width: 300)
                TextField(t("flags.search"), text: $search).textFieldStyle(.roundedBorder).frame(width: 200)
                Toggle(t("flags.show_hidden"), isOn: $model.settings.showHidden)
                Spacer()
            }
            Label(model.catalog?.provisionalNote(model.lang) ?? t("preset.provisional"), systemImage: "exclamationmark.triangle")
                .font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
            Text(t("flags.unset_note", model.catalogURL?.path ?? "—"))
                .font(.caption).foregroundStyle(.secondary).lineLimit(2)
        }
    }

    private var warningsBox: some View {
        VStack(alignment: .leading, spacing: 3) {
            ForEach(model.warnings) { w in
                Label(w.message, systemImage: w.info ? "info.circle" : "exclamationmark.octagon")
                    .font(.caption).foregroundStyle(w.info ? Color.secondary : Color.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.red.opacity(0.06))
        .clipShape(RoundedRectangle(cornerRadius: 6))
    }

    private func visible(in category: String) -> [Catalog.Flag] {
        guard let catalog = model.catalog else { return [] }
        return catalog.flags.filter { f in
            guard f.category == category else { return false }
            if !model.settings.showHidden, catalog.status(f.status)?.hidden == true, model.settings.flags[f.name] == nil { return false }
            if !search.isEmpty {
                let text = f.text(model.lang)
                if ![f.name, text.title, text.what].contains(where: { $0.localizedCaseInsensitiveContains(search) }) { return false }
            }
            return true
        }
    }

    @ViewBuilder
    private func categorySection(_ cat: Catalog.Category, _ flags: [Catalog.Flag]) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(cat.title(model.lang)).font(.headline)
            // Loose switches first, then each group in its own box, in catalogue order.
            let loose = flags.filter { $0.group == nil }
            ForEach(loose) { FlagRow(model: model, flag: $0) }
            let groupIDs = flags.compactMap(\.group).reduce(into: [String]()) { if !$0.contains($1) { $0.append($1) } }
            ForEach(groupIDs, id: \.self) { gid in
                if let g = model.catalog?.group(gid) {
                    groupBox(g, flags.filter { $0.group == gid })
                }
            }
        }
    }

    private func groupBox(_ g: Catalog.Group, _ flags: [Catalog.Flag]) -> some View {
        let t = model.t
        let dimmed = g.masterOn != nil && model.programValue(g.master ?? "") == "0"
        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                Image(systemName: "square.stack.3d.up").foregroundStyle(.secondary)
                Text(g.title(model.lang)).font(.subheadline.bold())
                if let master = g.master, g.masterOn == nil, let mf = model.catalog?.flag(master) {
                    Toggle(t("flags.group.all"), isOn: Binding(get: { model.isActive(mf.name) },
                                                                set: { model.toggle(group: g, on: $0) }))
                        .toggleStyle(.switch).controlSize(.mini)
                        .help(t("flags.group.all.help"))
                }
                if dimmed {
                    Text(t("flags.group.dead")).font(.caption.bold()).foregroundStyle(.red)
                }
            }
            Text(g.note(model.lang)).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            ForEach(flags) { FlagRow(model: model, flag: $0).padding(.leading, 12) }
                .opacity(dimmed ? 0.5 : 1)
        }
        .padding(8)
        .background(.quaternary.opacity(0.35))
        .clipShape(RoundedRectangle(cornerRadius: 6))
    }
}

struct FlagRow: View {
    @Bindable var model: LauncherModel
    var flag: Catalog.Flag
    @State private var info = false

    var body: some View {
        let t = model.t
        HStack(alignment: .center, spacing: 8) {
            Button { info.toggle() } label: { Image(systemName: "info.circle") }
                .buttonStyle(.borderless)
                .popover(isPresented: $info, arrowEdge: .leading) { FlagInfo(flag: flag, model: model) }
            VStack(alignment: .leading, spacing: 0) {
                Text(flag.text(model.lang).title).font(.callout).lineLimit(1)
                Text(flag.shortName).font(.system(.caption2, design: .monospaced)).foregroundStyle(.secondary).lineLimit(1)
            }
            .frame(width: 270, alignment: .leading)
            .help(flag.name)
            StatusBadge(status: flag.status, title: model.catalog?.status(flag.status)?.title(model.lang) ?? flag.status)
                .frame(width: 120, alignment: .leading)
            control.frame(width: 250, alignment: .leading)
            origin(t)
            Spacer(minLength: 0)
            if model.settings.flags[flag.name] != nil {
                Button(t("flags.reset")) { model.set(flag.name, nil) }
                    .buttonStyle(.borderless).font(.caption)
                    .help(t("flags.reset.help"))
            }
        }
    }

    @ViewBuilder private var control: some View {
        switch flag.type {
        case "bool":
            Toggle("", isOn: Binding(get: { model.isActive(flag.name) }, set: { model.toggle(flag, on: $0) }))
                .labelsHidden().toggleStyle(.switch).controlSize(.small)
                .disabled(flag.offIsNull && model.scriptValue(flag) != nil && model.settings.flags[flag.name] == nil)
        case "enum":
            Picker("", selection: Binding(get: { model.programValue(flag.name) }, set: { model.set(flag.name, $0) })) {
                ForEach(flag.values ?? [], id: \.value) { Text($0.label(model.lang)).tag($0.value) }
                if !(flag.values ?? []).contains(where: { $0.value == model.programValue(flag.name) }) {
                    Text(model.programValue(flag.name)).tag(model.programValue(flag.name))
                }
            }
            .labelsHidden()
        default:
            TextField(model.effective(flag.name) ?? flag.defaultValue,
                      text: Binding(get: { model.settings.flags[flag.name] ?? "" },
                                    set: { model.set(flag.name, $0.isEmpty && flag.type != "string" ? nil : $0) }))
                .textFieldStyle(.roundedBorder)
                .font(.system(.callout, design: .monospaced))
        }
    }

    @ViewBuilder private func origin(_ t: Loc) -> some View {
        if let v = model.settings.flags[flag.name] {
            Text("=\(v.isEmpty ? "''" : v)").font(.caption.monospaced()).foregroundStyle(.blue).lineLimit(1)
        } else if let s = model.scriptValue(flag) {
            Text(t("flags.origin.script", s)).font(.caption).foregroundStyle(.secondary).lineLimit(1)
        } else if let parent = flag.inherits, model.isActive(parent) {
            Text(t("flags.origin.parent", model.catalog?.flag(parent)?.shortName ?? parent)).font(.caption).foregroundStyle(.secondary)
        } else {
            Text(flag.defaultValue.isEmpty ? t("flags.origin.unset") : t("flags.origin.default", flag.defaultValue))
                .font(.caption).foregroundStyle(.tertiary)
        }
    }
}

struct StatusBadge: View {
    var status: String
    var title: String

    var body: some View {
        Text(title)
            .font(.caption2.bold())
            .padding(.horizontal, 6).padding(.vertical, 2)
            .background(color.opacity(0.18))
            .foregroundStyle(color)
            .clipShape(Capsule())
    }

    private var color: Color {
        switch status {
        case "proven": .green
        case "unproven": .blue
        case "risky": .orange
        case "diag": .purple
        case "dead": .gray
        default: .secondary
        }
    }
}

struct FlagInfo: View {
    var flag: Catalog.Flag
    var model: LauncherModel

    var body: some View {
        let t = model.t
        let text = flag.text(model.lang)
        VStack(alignment: .leading, spacing: 8) {
            Text(text.title).font(.headline)
            Text(flag.name).font(.system(.callout, design: .monospaced)).textSelection(.enabled)
            HStack(spacing: 8) {
                StatusBadge(status: flag.status, title: model.catalog?.status(flag.status)?.title(model.lang) ?? flag.status)
                Text(typeLine(t)).font(.caption).foregroundStyle(.secondary)
            }
            section(t("info.what"), text.what)
            section(t("info.gives"), text.gives)
            section(t("info.not_gives"), text.notGives)
            section(t("info.risks"), text.risks)
            if !flag.requires.isEmpty {
                section(t("info.requires"), flag.requires.map { r in
                    let need = r.isValue.map { "=\($0)" } ?? r.notValue.map { " ≠ \($0)" } ?? ""
                    let when = r.whenValue.map { " " + t("info.requires.when", $0) } ?? ""
                    return "\(r.flag)\(need)\(when): \(r.why(model.lang))"
                }.joined(separator: "\n"))
            }
            section(t("info.source"), text.source)
        }
        .padding(14)
        .frame(width: 460)
        .environment(\.locale, model.lang.locale)
    }

    private func typeLine(_ t: Loc) -> String {
        var s = [t("info.type", flag.type),
                 t("info.program_default", flag.defaultValue.isEmpty ? t("flags.origin.unset") : flag.defaultValue)]
        if let sd = flag.scriptDefault {
            s.append(t("info.script_default", sd) + (flag.scriptProfiles.map { " (\($0.joined(separator: ", ")))" } ?? ""))
        }
        if let lo = flag.min, let hi = flag.max {
            s.append("\(t.number(lo, fraction: 0))…\(t.number(hi, fraction: 0))")
        }
        return s.joined(separator: " · ")
    }

    @ViewBuilder private func section(_ title: String, _ text: String) -> some View {
        if !text.isEmpty && text != "—" {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.caption.bold())
                Text(text).font(.callout).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            }
        }
    }
}
