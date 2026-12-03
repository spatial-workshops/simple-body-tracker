import SwiftUI

struct SidebarView: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        @Bindable var app = app
        @Bindable var camera = app.camera

        Form {
            Section("Camera") {
                Picker("Camera", selection: $camera.selectedDeviceID) {
                    if camera.devices.isEmpty {
                        Text("No cameras found").tag(String?.none)
                    }
                    ForEach(camera.devices) { device in
                        Text(device.name).tag(Optional(device.id))
                    }
                }
                Picker("Resolution", selection: $camera.selectedResolution) {
                    if camera.resolutions.isEmpty {
                        Text("—").tag(VideoResolution?.none)
                    }
                    ForEach(camera.resolutions) { resolution in
                        Text(resolution == .preferred ? "\(resolution.label) (default)" : resolution.label)
                            .tag(Optional(resolution))
                    }
                }
                .disabled(camera.resolutions.isEmpty)
                Toggle("Mirror video", isOn: $app.mirrorVideo)
                if let error = camera.lastError {
                    Label(error, systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange)
                        .font(.callout)
                }
            }

            Section("Model") {
                if app.modelStore.installed.isEmpty {
                    Text("No models installed yet. Download a YOLO pose model to start tracking.")
                        .foregroundStyle(.secondary)
                        .font(.callout)
                } else {
                    Picker("Model", selection: $app.selectedModelID) {
                        Text("None").tag(String?.none)
                        ForEach(app.modelStore.installed) { model in
                            Text(model.displayName).tag(Optional(model.id))
                        }
                    }
                }
                Picker("Compute", selection: $app.computeUnits) {
                    ForEach(ComputeUnitsOption.allCases) { option in
                        Text(option.label).tag(option)
                    }
                }
                ModelStatusView(status: app.modelStatus)
                Button {
                    openWindow(id: WindowID.modelManager)
                } label: {
                    Label("Manage Models…", systemImage: "square.and.arrow.down.on.square")
                }
            }

            Section("Detection") {
                LabeledSlider(title: "Person confidence", value: $app.confidenceThreshold, range: 0.05...0.95)
                LabeledSlider(title: "Keypoint confidence", value: $app.keypointThreshold, range: 0.05...0.95)
            }

            Section("Overlay") {
                Toggle("Bounding boxes", isOn: $app.showBoxes)
                Toggle("Skeleton", isOn: $app.showSkeleton)
                Toggle("Keypoints", isOn: $app.showKeypoints)
                Toggle("Labels", isOn: $app.showLabels)
            }
        }
        .formStyle(.grouped)
    }
}

private struct LabeledSlider: View {
    let title: String
    @Binding var value: Double
    let range: ClosedRange<Double>

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title)
                Spacer()
                Text(value, format: .number.precision(.fractionLength(2)))
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            Slider(value: $value, in: range)
        }
    }
}

private struct ModelStatusView: View {
    let status: AppModel.ModelStatus

    var body: some View {
        switch status {
        case .none:
            Label("No model selected", systemImage: "circle.dashed")
                .foregroundStyle(.secondary)
        case let .loading(name):
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text("Loading \(name)…")
            }
            .foregroundStyle(.secondary)
        case let .ready(description):
            Label(description, systemImage: "checkmark.circle.fill")
                .foregroundStyle(.green)
                .font(.callout)
        case let .failed(message):
            Label(message, systemImage: "xmark.octagon.fill")
                .foregroundStyle(.red)
                .font(.callout)
                .textSelection(.enabled)
        }
    }
}
