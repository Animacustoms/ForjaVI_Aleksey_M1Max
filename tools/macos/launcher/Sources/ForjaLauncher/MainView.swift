import SwiftUI

struct MainView: View {
    @Bindable var model: LauncherModel
    var openFlags: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            MacHeader(mac: model.mac)
            HStack(alignment: .top, spacing: 12) {
                VStack(alignment: .leading, spacing: 12) {
                    consoleBox
                    graphicsBox
                }
                .frame(width: 430)
                VStack(alignment: .leading, spacing: 12) {
                    pathsBox
                    presetBox
                }
            }
            runBox
        }
        .padding(16)
        .frame(minWidth: 980)
    }

    // MARK: Console

    private var consoleBox: some View {
        GroupBox("Профиль консоли") {
            VStack(alignment: .leading, spacing: 6) {
                Picker("", selection: $model.settings.console) {
                    Text("Xbox Series S").tag("series-s")
                    Text("Xbox Series X").tag("series-x").selectionDisabled()
                }
                .pickerStyle(.radioGroup)
                .labelsHidden()
                Text("Series X недоступна: victory.exe её поддерживает (`--console series-x`, его умолчание: 10 + 3,5 ГиБ памяти, 52 CU), но forjavi-play.sh всегда передаёт `--console series-s` (строка 80). Нужна правка скрипта.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Picker("Профиль forjavi-play", selection: $model.settings.profile) {
                    ForEach(LauncherModel.profiles, id: \.self) { Text($0).tag($0) }
                }
                .help("Первый аргумент tools/macos/forjavi-play.sh: свои значения по умолчанию у recomendado (CONCURRENT_PIPES, MWAITX, HIGH_PRIORITY…), baja (RENDER_SCALE 0.5, LOD_SCALE 0.5), ultra-calidad.")
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    // MARK: Graphics

    private var graphicsBox: some View {
        GroupBox("Графика") {
            Grid(alignment: .leading, horizontalSpacing: 8, verticalSpacing: 6) {
                GridRow {
                    Text("Выход (окно)")
                    Picker("", selection: $model.settings.output) {
                        Text("скрипта (\(model.settings.profile == "ultra-calidad" ? "1920x1080" : "1280x720"))").tag("")
                        ForEach(LauncherModel.modes, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .help("VICTORY_OUTPUT: только режимы игры (resolution.rs MODES).")
                }
                GridRow {
                    Text("Интерфейс")
                    Picker("", selection: $model.settings.uiSize) {
                        Text("не задан (вёрстка под 3840x2160)").tag("")
                        ForEach(LauncherModel.modes, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .help("VICTORY_UI_SIZE: размер, под который игра верстает HUD и субтитры. Обычно равен выходу.")
                }
                GridRow {
                    Text("Рендер")
                    Picker("", selection: $model.settings.renderSize) {
                        Text("игры (2/3 выхода)").tag("")
                        ForEach(model.renderOptions, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .help("VICTORY_RENDER_SIZE: форма выхода, 0,5–2,0 от него, не больше 3840x2160.")
                }
                GridRow {
                    Color.clear.frame(width: 1, height: 1)
                    Text("⚠︎ Экспериментально: в забегах на M1 Max не измерялся. Проверять строку «render scale» в логе.")
                        .font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
                }
                GridRow {
                    Text("Текстуры")
                    Picker("", selection: $model.settings.mipDrop) {
                        Text("скрипта (2)").tag("")
                        Text("Полные (0)").tag("0")
                        Text("Высокие (1) — без 1 детального мипа").tag("1")
                        Text("Средние (2) — без 2 детальных").tag("2")
                        Text("Низкие (3) — без 3 детальных").tag("3")
                    }
                    .labelsHidden()
                    .help("VICTORY_METAL_TEX_MIP_DROP (0–3): у больших (от 1024) 2D-текстур отбрасываются n самых детальных уровней; каждый уровень — ¾ памяти текстуры. Забеги A/B — на 1.")
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    // MARK: Paths

    private var pathsBox: some View {
        GroupBox("Пути") {
            VStack(alignment: .leading, spacing: 8) {
                PathRow(title: "exe игры *", path: $model.settings.exePath, wine: model.exeWine,
                        placeholder: "Путь к exe игры — обязательно") {
                    model.choose(file: true, start: model.settings.exePath, types: ["exe"])
                }
                PathRow(title: "Данные", path: $model.settings.dataDir,
                        wine: model.settings.dataDir.isEmpty ? "" : Wine.path(model.settings.dataDir, prefix: model.prefix),
                        placeholder: "по умолчанию: %LOCALAPPDATA%\\victory\\data в префиксе") {
                    model.choose(file: false, start: model.settings.dataDir)
                }
                Text(dataNote).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                PathRow(title: "Кэши", path: $model.settings.cacheDir,
                        wine: model.settings.cacheDir.isEmpty ? "" : Wine.path(model.settings.cacheDir, prefix: model.prefix),
                        placeholder: "по умолчанию: %LOCALAPPDATA%\\victory\\cache в префиксе") {
                    model.choose(file: false, start: model.settings.cacheDir)
                }
                Text("VICTORY_CACHE_DIR: shaders, pipelines, images, shader-containers. Своя папка — первый забег холодный.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private var dataNote: String {
        let base = model.settings.dataDir.isEmpty ? (model.defaultLocalAppData as NSString).appendingPathComponent("data") : model.settings.dataDir
        let saves = (base as NSString).appendingPathComponent("<title id>/saves")
        let n = (try? FileManager.default.contentsOfDirectory(atPath: saves))?.filter { !$0.hasPrefix(".") }.count
        let found = n.map { "сохранений в <title id>/saves: \($0)" } ?? "папки <title id>/saves пока нет"
        return "VICTORY_DATA_DIR: <title id>/{saves, storage, temp}; \(found)."
    }

    // MARK: Preset

    private var presetBox: some View {
        GroupBox("Пресет флагов") {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Picker("", selection: Binding(get: { model.currentPreset }, set: { model.apply(preset: $0) })) {
                        ForEach(model.catalog?.presets ?? [], id: \.id) { Text($0.title).tag($0.id) }
                    }
                    .labelsHidden()
                    .frame(width: 220)
                    Button("Extra flags…", action: openFlags)
                    Spacer()
                    Text("\(model.settings.flags.count) флагов задано").font(.caption).foregroundStyle(.secondary)
                }
                if let p = model.catalog?.preset(model.currentPreset) {
                    Text(p.description).font(.caption).fixedSize(horizontal: false, vertical: true)
                }
                Label("Пресеты предварительные: серия A/B ещё идёт.", systemImage: "exclamationmark.triangle")
                    .font(.caption).foregroundStyle(.orange)
                ForEach(model.warnings.filter { !$0.info }.prefix(3)) { w in
                    Label(w.message, systemImage: "exclamationmark.octagon").font(.caption).foregroundStyle(.red)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let err = model.catalogError { Text(err).font(.caption).foregroundStyle(.red) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    // MARK: Run

    private var runBox: some View {
        GroupBox("Запуск") {
            VStack(alignment: .leading, spacing: 8) {
                HStack(alignment: .top, spacing: 16) {
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(model.checks) { c in
                            HStack(alignment: .firstTextBaseline, spacing: 6) {
                                Image(systemName: c.ok ? "checkmark.circle.fill" : (c.warning ? "exclamationmark.triangle.fill" : "xmark.circle.fill"))
                                    .foregroundStyle(c.ok ? .green : (c.warning ? .orange : .red))
                                Text(c.name).frame(width: 170, alignment: .leading)
                                Text(c.detail).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                            }
                            .font(.callout)
                        }
                    }
                    Spacer()
                    VStack(alignment: .trailing, spacing: 6) {
                        HStack {
                            Button(model.running ? "Идёт…" : "Играть") { model.play() }
                                .keyboardShortcut(.defaultAction)
                                .disabled(!model.canPlay)
                            Button("Остановить") { model.stop() }.disabled(!model.running)
                        }
                        HStack {
                            Button("Открыть папку логов") { model.openLogs() }
                            Button("Скопировать команду") { model.copyCommand() }
                        }
                        if let reason = model.blockers.first, !model.running {
                            Text("Нельзя: \(reason.name) — \(reason.detail)").font(.caption).foregroundStyle(.red)
                                .frame(maxWidth: 320, alignment: .trailing).multilineTextAlignment(.trailing)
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
    var title: String
    @Binding var path: String
    var wine: String
    var placeholder: String
    var choose: () -> String?

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title).frame(width: 70, alignment: .leading)
                TextField(placeholder, text: $path).textFieldStyle(.roundedBorder)
                Button("Выбрать…") { if let p = choose() { path = p } }
                Button { path = "" } label: { Image(systemName: "xmark.circle") }
                    .buttonStyle(.borderless).disabled(path.isEmpty).help("Очистить: флаг не передаётся")
            }
            if !wine.isEmpty {
                Text("Wine: \(wine)").font(.system(.caption, design: .monospaced)).foregroundStyle(.secondary)
                    .padding(.leading, 78).lineLimit(1).truncationMode(.middle)
            }
        }
    }
}

struct MacHeader: View {
    var mac: MacInfo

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

    private var line1: String {
        var cpu = "CPU"
        if let p = mac.performanceCores, let e = mac.efficiencyCores { cpu = "CPU \(p + e) ядер (\(p) произв. + \(e) энергоэфф.)" }
        let gpu = mac.gpuCores.map { "GPU \($0) ядер" } ?? "GPU ? ядер"
        return "\(mac.chip) · \(cpu) · \(gpu) · память \(MacInfo.gb(mac.memoryBytes)) · \(mac.macOS)"
    }

    private var line2: String {
        let ws = mac.workingSetBytes.map(MacInfo.gb) ?? "?"
        return "Metal: \(mac.metalName) · recommendedMaxWorkingSetSize \(ws)"
    }
}
