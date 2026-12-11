import ZverCore
import SwiftUI

struct MainView: View {
    @Bindable var model: LauncherModel
    var openFlags: () -> Void

    var body: some View {
        let t = model.t
        VStack(alignment: .leading, spacing: 12) {
            MacHeader(mac: model.mac, t: t)
            HStack(alignment: .top, spacing: 12) {
                VStack(alignment: .leading, spacing: 12) {
                    consoleBox(t)
                    graphicsBox(t)
                    TimeStepBox(model: model)
                }
                .frame(width: 450)
                VStack(alignment: .leading, spacing: 12) {
                    pathsBox(t)
                    presetBox(t)
                }
            }
            runBox(t)
        }
        .padding(16)
        .frame(minWidth: 1000)
        .environment(\.locale, model.lang.locale)
    }

    // MARK: Console

    private func consoleBox(_ t: Loc) -> some View {
        GroupBox(t("console.title")) {
            VStack(alignment: .leading, spacing: 6) {
                Picker("", selection: $model.settings.console) {
                    Text("Xbox Series S").tag("series-s")
                    Text("Xbox Series X").tag("series-x")
                }
                .pickerStyle(.radioGroup)
                .horizontalRadioGroupLayout()
                .labelsHidden()
                Text(t(model.settings.console == "series-x" ? "console.note.x" : "console.note.s"))
                    .font(.caption).foregroundStyle(model.settings.console == "series-x" ? .orange : .secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Picker(t("console.profile"), selection: $model.settings.profile) {
                    ForEach(LauncherModel.profiles, id: \.self) { Text($0).tag($0) }
                }
                .help(t("console.profile.help"))
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    // MARK: Graphics

    private func graphicsBox(_ t: Loc) -> some View {
        GroupBox(t("graphics.title")) {
            Grid(alignment: .leading, horizontalSpacing: 8, verticalSpacing: 6) {
                GridRow {
                    Text(t("graphics.output"))
                    Picker("", selection: $model.settings.output) {
                        Text(t("graphics.output.script", model.settings.profile == "ultra-calidad" ? "1920x1080" : "1280x720")).tag("")
                        ForEach(LauncherModel.modes, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .help(t("graphics.output.help"))
                }
                GridRow {
                    Text(t("graphics.ui"))
                    Picker("", selection: $model.settings.uiSize) {
                        Text(t("graphics.ui.unset")).tag("")
                        ForEach(LauncherModel.modes, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .help(t("graphics.ui.help"))
                }
                GridRow {
                    Text(t("graphics.render"))
                    Picker("", selection: $model.settings.renderSize) {
                        Text(t("graphics.render.title_default")).tag("")
                        ForEach(model.renderOptions, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .help(t("graphics.render.help"))
                }
                GridRow {
                    Color.clear.frame(width: 1, height: 1)
                    Text(t("graphics.render.experimental"))
                        .font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
                }
                GridRow {
                    Text(t("graphics.textures"))
                    Picker("", selection: $model.settings.mipDrop) {
                        Text(t("graphics.textures.script")).tag("")
                        Text(t("graphics.textures.0")).tag("0")
                        Text(t("graphics.textures.1")).tag("1")
                        Text(t("graphics.textures.2")).tag("2")
                        Text(t("graphics.textures.3")).tag("3")
                    }
                    .labelsHidden()
                    .help(t("graphics.textures.help"))
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    // MARK: Paths

    private func pathsBox(_ t: Loc) -> some View {
        GroupBox(t("paths.title")) {
            VStack(alignment: .leading, spacing: 8) {
                PathRow(t: t, title: t("paths.exe"), path: $model.settings.exePath, wine: model.exeWine,
                        placeholder: t("paths.exe.placeholder")) {
                    model.choose(file: true, start: model.settings.exePath, types: ["exe"])
                }
                PathRow(t: t, title: t("paths.data"), path: $model.settings.dataDir,
                        wine: model.settings.dataDir.isEmpty ? "" : Wine.path(model.settings.dataDir, prefix: model.prefix),
                        placeholder: t("paths.data.placeholder")) {
                    model.choose(file: false, start: model.settings.dataDir)
                }
                Text(dataNote(t)).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                PathRow(t: t, title: t("paths.cache"), path: $model.settings.cacheDir,
                        wine: model.settings.cacheDir.isEmpty ? "" : Wine.path(model.settings.cacheDir, prefix: model.prefix),
                        placeholder: t("paths.cache.placeholder")) {
                    model.choose(file: false, start: model.settings.cacheDir)
                }
                Text(t("paths.cache.note")).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func dataNote(_ t: Loc) -> String {
        let base = model.settings.dataDir.isEmpty ? (model.defaultLocalAppData as NSString).appendingPathComponent("data") : model.settings.dataDir
        // The data folder holds one <title id>/{saves, storage, temp} per title: count the saves of all of them.
        let fm = FileManager.default
        let titles = (try? fm.contentsOfDirectory(atPath: base))?.filter { !$0.hasPrefix(".") } ?? []
        var found = false
        var n = 0
        for title in titles {
            let saves = ((base as NSString).appendingPathComponent(title) as NSString).appendingPathComponent("saves")
            if let files = try? fm.contentsOfDirectory(atPath: saves) {
                found = true
                n += files.filter { !$0.hasPrefix(".") }.count
            }
        }
        return found ? t("paths.data.saves", n) : t("paths.data.no_saves")
    }

    // MARK: Preset

    private func presetBox(_ t: Loc) -> some View {
        GroupBox(t("preset.title")) {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Picker("", selection: Binding(get: { model.currentPreset }, set: { model.apply(preset: $0) })) {
                        ForEach(model.catalog?.presets ?? [], id: \.id) { Text($0.title(model.lang)).tag($0.id) }
                    }
                    .labelsHidden()
                    .frame(width: 220)
                    Button(t("preset.extra_flags"), action: openFlags)
                    Spacer()
                    Text(t("preset.count", model.settings.flags.count)).font(.caption).foregroundStyle(.secondary)
                }
                if let p = model.catalog?.preset(model.currentPreset) {
                    Text(p.description(model.lang)).font(.caption).fixedSize(horizontal: false, vertical: true)
                    if p.provisional {
                        Label(t("preset.provisional"), systemImage: "exclamationmark.triangle")
                            .font(.caption).foregroundStyle(.orange)
                    }
                }
                ForEach(model.warnings.filter { !$0.info }.prefix(3)) { w in
                    Label(w.message, systemImage: "exclamationmark.octagon").font(.caption).foregroundStyle(.red)
                        .fixedSize(horizontal: false, vertical: true)
                }
                ForEach(model.warnings.filter { $0.info && $0.message == t("warning.series_x") }) { w in
                    Label(w.message, systemImage: "info.circle").font(.caption).foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let err = model.catalogError { Text(err).font(.caption).foregroundStyle(.red) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    // MARK: Run

    private func runBox(_ t: Loc) -> some View {
        GroupBox(t("run.title")) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(alignment: .top, spacing: 16) {
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(model.checks) { c in
                            HStack(alignment: .firstTextBaseline, spacing: 6) {
                                Image(systemName: c.ok ? "checkmark.circle.fill" : (c.warning ? "exclamationmark.triangle.fill" : "xmark.circle.fill"))
                                    .foregroundStyle(c.ok ? .green : (c.warning ? .orange : .red))
                                Text(c.name).frame(width: 190, alignment: .leading)
                                Text(c.detail).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                            }
                            .font(.callout)
                        }
                    }
                    Spacer()
                    VStack(alignment: .trailing, spacing: 6) {
                        HStack {
                            Button(model.running ? t("run.running") : t("run.play")) { model.play() }
                                .keyboardShortcut(.defaultAction)
                                .disabled(!model.canPlay)
                            Button(t("run.stop")) { model.stop() }.disabled(!model.running)
                        }
                        HStack {
                            Button(t("run.open_logs")) { model.openLogs() }
                            Button(t("run.copy_command")) { model.copyCommand() }
                        }
                        if let reason = model.blockers.first, !model.running {
                            Text(t("run.blocked", reason.name, reason.detail)).font(.caption).foregroundStyle(.red)
                                .frame(maxWidth: 340, alignment: .trailing).multilineTextAlignment(.trailing)
                        }
                        if let e = model.lastExit { Text(e).font(.caption).foregroundStyle(.secondary) }
                    }
                }
                Text(model.command)
                    .font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(6)
                    .background(Color(nsColor: .textBackgroundColor))
                    .clipShape(RoundedRectangle(cornerRadius: 4))
                if !model.output.isEmpty {
                    ScrollViewReader { proxy in
                        ScrollView {
                            Text(model.output.suffix(200).joined(separator: "\n"))
                                .font(.system(.caption2, design: .monospaced))
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                            Color.clear.frame(height: 1).id("end")
                        }
                        .frame(height: 110)
                        .onChange(of: model.output.count) { proxy.scrollTo("end") }
                    }
                }
            }
        }
    }
}

struct PathRow: View {
    var t: Loc
    var title: String
    @Binding var path: String
    var wine: String
    var placeholder: String
    var choose: () -> String?

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title).frame(width: 80, alignment: .leading)
                TextField(placeholder, text: $path).textFieldStyle(.roundedBorder)
                Button(t("paths.choose")) { if let p = choose() { path = p } }
                Button { path = "" } label: { Image(systemName: "xmark.circle") }
                    .buttonStyle(.borderless).disabled(path.isEmpty).help(t("paths.clear"))
            }
            if !wine.isEmpty {
                Text("Wine: \(wine)").font(.system(.caption, design: .monospaced)).foregroundStyle(.secondary)
                    .padding(.leading, 88).lineLimit(1).truncationMode(.middle)
            }
        }
    }
}

struct MacHeader: View {
    var mac: MacInfo
    var t: Loc

    var body: some View {
        HStack(alignment: .center, spacing: 14) {
            Image(systemName: "laptopcomputer").font(.system(size: 34)).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 3) {
                Text(mac.model).font(.title2.bold())
                    .help("IORegistry product-name: «\(mac.modelRaw)», \(mac.identifier)")
                Text(line1).font(.callout)
                Text(line2).font(.callout).foregroundStyle(.secondary)
            }
            Spacer()
        }
        .padding(10)
        .background(.quaternary.opacity(0.5))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private func gib(_ bytes: UInt64) -> String { t("mac.gib", t.number(Double(bytes) / 1_073_741_824, fraction: 1)) }

    private var line1: String {
        let cpu: String
        if let p = mac.performanceCores, let e = mac.efficiencyCores {
            cpu = t("mac.cpu", p + e, p, e)
        } else {
            cpu = "CPU"
        }
        let gpu = mac.gpuCores.map { t("mac.gpu", $0) } ?? t("mac.gpu.unknown")
        return [mac.chip, cpu, gpu, t("mac.memory", gib(mac.memoryBytes)), mac.macOS].joined(separator: " · ")
    }

    private var line2: String {
        t("mac.metal", mac.metalName, mac.workingSetBytes.map(gib) ?? "?")
    }
}
