import ForjaCore
import SwiftUI

/// The game-time slow-down slider (VICTORY_TIME_STEP_MAX), apart from Extra flags.
struct TimeStepBox: View {
    @Bindable var model: LauncherModel
    @State private var help = false

    /// The slider runs over the stops that can be chosen; "as on the console" sits locked to its left.
    private var choosable: [TimeStep.Stop] { TimeStep.stops.filter(\.available) }

    var body: some View {
        let t = model.t
        let stop = TimeStep.stop(model.settings.timeStep)
        GroupBox {
            VStack(alignment: .leading, spacing: 6) {
                Label(TimeStepText.name(TimeStep.stops[0], t), systemImage: "lock.fill")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
                    .help(t("time.console.locked"))
                Slider(
                    value: Binding(
                        get: { Double(choosable.firstIndex { $0.id == stop.id } ?? choosable.count - 1) },
                        set: { model.settings.timeStep = choosable[min(choosable.count - 1, max(0, Int($0.rounded())))].id }
                    ),
                    in: 0...Double(choosable.count - 1), step: 1
                )
                // Equal columns: the first label starts at the left end, the middle one is centred, the last
                // ends at the right end, as the slider's stops are.
                HStack(spacing: 0) {
                    ForEach(Array(choosable.enumerated()), id: \.element.id) { i, s in
                        Text(TimeStepText.name(s, t))
                            .font(.caption)
                            .fontWeight(s.id == stop.id ? .bold : .regular)
                            .fixedSize()
                            .frame(maxWidth: .infinity,
                                   alignment: i == 0 ? .leading : (i == choosable.count - 1 ? .trailing : .center))
                    }
                }
                Text(TimeStepText.summary(stop, t)).font(.caption).fixedSize(horizontal: false, vertical: true)
                Text(t("time.console.locked")).font(.caption2).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        } label: {
            HStack(spacing: 4) {
                Text(t("time.title"))
                Button { help.toggle() } label: { Image(systemName: "info.circle") }
                    .buttonStyle(.borderless)
                    .popover(isPresented: $help, arrowEdge: .trailing) { TimeStepHelp(model: model) }
            }
        }
    }
}

enum TimeStepText {
    /// A stop's name: "As on the console (1/15 s)", "0.1 s", "0.25 s (default)" in the interface language.
    static func name(_ s: TimeStep.Stop, _ t: Loc) -> String {
        switch s.id {
        case "console": return t("time.stop.console")
        case TimeStep.defaultID: return t("time.stop.default", t.number(s.seconds, fraction: 2))
        default: return t("time.stop.seconds", t.number(s.seconds, fraction: 1))
        }
    }

    static func summary(_ s: TimeStep.Stop, _ t: Loc) -> String {
        let below = t.number(TimeStep.slowsBelow(step: s.seconds), fraction: 0)
        return t(s.passed ? "time.summary.passed" : "time.summary.default", below, EnvNumber.string(s.seconds))
    }
}

/// The ⓘ of the slider: what it does, a calculator for one's own frame rate, and what it means in practice.
struct TimeStepHelp: View {
    var model: LauncherModel
    @State private var fpsText = ""

    var body: some View {
        let t = model.t
        let fps = t.parse(fpsText.isEmpty ? t.number(10, fraction: 0) : fpsText)
        VStack(alignment: .leading, spacing: 10) {
            Text(t("time.help.title")).font(.headline)
            Text(t("time.help.what")).fixedSize(horizontal: false, vertical: true)
            Text(t("time.help.formula")).font(.system(.callout, design: .monospaced))
            Divider()
            HStack {
                Text(t("time.help.fps"))
                TextField(t.number(10, fraction: 0), text: $fpsText)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 70)
            }
            if let fps, fps > 0 {
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 4) {
                    GridRow {
                        ForEach(TimeStep.stops) { s in
                            Text(TimeStepText.name(s, t)).font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    GridRow {
                        ForEach(TimeStep.stops) { s in
                            let share = TimeStep.speed(step: s.seconds, fps: fps)
                            Text(t.percent(share)).font(.title3.monospacedDigit().bold())
                                .foregroundStyle(share < 1 ? .orange : .primary)
                        }
                    }
                }
                Text(t("time.help.result", t.number(fps, fraction: fps.rounded() == fps ? 0 : 1),
                       TimeStep.stops.map { t.percent(TimeStep.speed(step: $0.seconds, fps: fps)) }.joined(separator: " / ")))
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                Text(t("time.help.fps.invalid")).font(.caption).foregroundStyle(.red)
            }
            Divider()
            Text(t("time.help.practice.title")).font(.subheadline.bold())
            Text(t("time.help.practice")).fixedSize(horizontal: false, vertical: true)
            Text(t("time.console.locked")).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .padding(16)
        .frame(width: 470)
        .environment(\.locale, model.lang.locale)
    }
}
