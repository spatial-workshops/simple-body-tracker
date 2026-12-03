import AppKit
import SwiftUI

/// Live video with the pose overlay and a small statistics HUD.
struct TrackerView: View {
    @Environment(AppModel.self) private var app
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        ZStack {
            Color.black
            switch app.camera.authorization {
            case .authorized:
                CameraPreview(
                    session: app.camera.session,
                    mirrored: app.mirrorVideo,
                    configurationID: app.camera.configurationID
                )
                PoseOverlayView(
                    result: app.latestResult,
                    mirrored: app.mirrorVideo,
                    keypointThreshold: Float(app.keypointThreshold),
                    showBoxes: app.showBoxes,
                    showSkeleton: app.showSkeleton,
                    showKeypoints: app.showKeypoints,
                    showLabels: app.showLabels
                )
            case .notDetermined:
                ProgressView("Waiting for camera access…")
                    .foregroundStyle(.white)
            default:
                ContentUnavailableView {
                    Label("Camera Access Needed", systemImage: "video.slash")
                } description: {
                    Text("Allow Simple Body Tracker to use the camera in System Settings › Privacy & Security › Camera, then relaunch the app.")
                } actions: {
                    Button("Open Privacy Settings") {
                        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera") {
                            NSWorkspace.shared.open(url)
                        }
                    }
                }
                .foregroundStyle(.white)
            }
        }
        .overlay(alignment: .topLeading) {
            StatsHUD()
                .padding(12)
        }
        .overlay {
            if app.camera.authorization == .authorized, app.modelStore.installed.isEmpty {
                NoModelPrompt {
                    openWindow(id: WindowID.modelManager)
                }
            }
        }
    }
}

private struct StatsHUD: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            if let resolution = app.camera.activeResolution {
                row("Video", "\(resolution.width)×\(resolution.height)")
            }
            if app.stats.cameraFPS > 0 {
                row("Rate", "\(Int(app.stats.cameraFPS.rounded())) fps")
            }
            if let model = app.selectedModel {
                row("Model", model.displayName)
                if app.stats.inferenceMilliseconds > 0 {
                    row("Inference", String(format: "%.1f ms", app.stats.inferenceMilliseconds))
                }
                row("People", "\(app.stats.personCount)")
            }
        }
        .font(.system(size: 11, design: .monospaced))
        .foregroundStyle(.white)
        .padding(8)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 6))
    }

    private func row(_ title: String, _ value: String) -> some View {
        HStack(spacing: 6) {
            Text(title).foregroundStyle(.white.opacity(0.6))
            Text(value)
        }
    }
}

private struct NoModelPrompt: View {
    let action: () -> Void

    var body: some View {
        VStack(spacing: 10) {
            Image(systemName: "figure.walk.motion")
                .font(.system(size: 36))
            Text("No pose model installed")
                .font(.headline)
            Text("Download a YOLO pose model to start body tracking.")
                .font(.callout)
                .foregroundStyle(.secondary)
            Button("Open Model Manager…", action: action)
                .buttonStyle(.borderedProminent)
        }
        .padding(24)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12))
    }
}
