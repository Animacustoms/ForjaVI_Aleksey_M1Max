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
        .frame(minWidth: 820, minHeight: 600)
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Picker("Пресет", selection: Binding(get: { model.currentPreset }, set: { model.apply(preset: $0) })) {
                    ForEach(model.catalog?.presets ?? [], id: \.id) { Text($0.title).tag($0.id) }
                }
                .frame(width: 280)
                TextField("Поиск", text: $search).textFieldStyle(.roundedBorder).frame(width: 200)
                Toggle("Показать «мёртв на Metal» и «пустой»", isOn: $model.settings.showHidden)
                Spacer()
            }
            Label(model.catalog?.provisionalNote ?? "Пресеты и каталог предварительные до конца A/B.", systemImage: "exclamationmark.triangle")
                .font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
            Text("Флаг без значения лаунчера не передаётся: работает значение скрипта (серый текст) или программы. Каталог: \(model.catalogURL?.path ?? "—")")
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
            if !search.isEmpty, !f.name.localizedCaseInsensitiveContains(search), !f.what.localizedCaseInsensitiveContains(search) { return false }
            return true
        }
    }

    @ViewBuilder
    private func categorySection(_ cat: Catalog.Category, _ flags: [Catalog.Flag]) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(cat.title).font(.headline)
            // Loose switches first, then each group in its own box, in catalog order.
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
        let dimmed = g.masterOn != nil && model.programValue(g.master ?? "") == "0"
        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                Image(systemName: "square.stack.3d.up").foregroundStyle(.secondary)
                Text(g.title).font(.subheadline.bold())
                if let master = g.master, g.masterOn == nil, let mf = model.catalog?.flag(master) {
                    Toggle("вся группа", isOn: Binding(get: { model.isActive(mf.name) },
                                                       set: { model.toggle(group: g, on: $0) }))
                        .toggleStyle(.switch).controlSize(.mini)
                        .help("Включает и выключает вместе все флаги группы (кроме пустых и мёртвых)")
                }
                if dimmed {
                    Text("не действуют: SERIAL_COMPUTE=0").font(.caption.bold()).foregroundStyle(.red)
                }
            }
            Text(g.note).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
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
        HStack(alignment: .center, spacing: 8) {
            Button { info.toggle() } label: { Image(systemName: "info.circle") }
                .buttonStyle(.borderless)
                .popover(isPresented: $info, arrowEdge: .leading) { FlagInfo(flag: flag, model: model) }
            Text(flag.shortName)
                .font(.system(.callout, design: .monospaced))
                .frame(width: 250, alignment: .leading)
                .help(flag.name)
            StatusBadge(status: flag.status, title: model.catalog?.status(flag.status)?.title ?? flag.status)
                .frame(width: 110, alignment: .leading)
            control.frame(width: 250, alignment: .leading)
            origin
            Spacer(minLength: 0)
            if model.settings.flags[flag.name] != nil {
                Button("сброс") { model.set(flag.name, nil) }
                    .buttonStyle(.borderless).font(.caption)
                    .help("Не передавать: остаётся значение скрипта или программы")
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
                ForEach(flag.values ?? [], id: \.value) { Text($0.label).tag($0.value) }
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

    @ViewBuilder private var origin: some View {
        if let v = model.settings.flags[flag.name] {
            Text("=\(v.isEmpty ? "''" : v)").font(.caption.monospaced()).foregroundStyle(.blue).lineLimit(1)
        } else if let s = model.scriptValue(flag) {
            Text("скрипт: \(s)").font(.caption).foregroundStyle(.secondary).lineLimit(1)
        } else if let parent = flag.inherits, model.isActive(parent) {
            Text("от \(model.catalog?.flag(parent)?.shortName ?? parent)").font(.caption).foregroundStyle(.secondary)
        } else {
            Text(flag.defaultValue.isEmpty ? "не задан" : "умолч. \(flag.defaultValue)").font(.caption).foregroundStyle(.tertiary)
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
        VStack(alignment: .leading, spacing: 8) {
            Text(flag.name).font(.system(.headline, design: .monospaced)).textSelection(.enabled)
            HStack(spacing: 8) {
                StatusBadge(status: flag.status, title: model.catalog?.status(flag.status)?.title ?? flag.status)
                Text(typeLine).font(.caption).foregroundStyle(.secondary)
            }
            section("Что делает", flag.what)
            section("Что даёт", flag.gives)
            section("Что не даёт", flag.notGives)
            section("Риски", flag.risks)
            if !flag.requires.isEmpty {
                section("Зависит от", flag.requires.map { r in
                    let need = r.isValue.map { "=\($0)" } ?? r.notValue.map { " не \($0)" } ?? ""
                    return "\(r.flag)\(need)" + (r.whenValue.map { " (при значении \($0))" } ?? "") + ": \(r.why)"
                }.joined(separator: "\n"))
            }
            section("Источник", flag.source)
        }
        .padding(14)
        .frame(width: 440)
    }

    private var typeLine: String {
        var s = ["тип \(flag.type)", "умолчание программы: \(flag.defaultValue.isEmpty ? "не задан" : flag.defaultValue)"]
        if let sd = flag.scriptDefault { s.append("скрипты: \(sd)" + (flag.scriptProfiles.map { " (\($0.joined(separator: ", ")))" } ?? "")) }
        if let lo = flag.min, let hi = flag.max { s.append("\(lo.formatted())…\(hi.formatted())") }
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
