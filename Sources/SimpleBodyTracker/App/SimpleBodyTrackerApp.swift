import AppKit
import SwiftUI

@main
struct SimpleBodyTrackerApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @State private var appModel = AppModel()

    var body: some Scene {
        Window("Simple Body Tracker", id: WindowID.main) {
            ContentView()
                .environment(appModel)
                .frame(minWidth: 960, minHeight: 600)
        }
        .defaultSize(width: 1280, height: 800)

        Window("Model Manager", id: WindowID.modelManager) {
            ModelManagerView()
                .environment(appModel)
                .frame(minWidth: 640, minHeight: 560)
        }
        .defaultSize(width: 760, height: 720)
    }
}

enum WindowID {
    static let main = "main"
    static let modelManager = "model-manager"
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        // Makes the app behave correctly even when the bare executable is launched (e.g. `swift run`).
        NSApp.setActivationPolicy(.regular)
        NSApp.activate()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}
