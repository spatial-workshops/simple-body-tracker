import SwiftUI

struct ContentView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        NavigationSplitView {
            SidebarView()
                .navigationSplitViewColumnWidth(min: 280, ideal: 310, max: 420)
        } detail: {
            TrackerView()
                .navigationTitle("Simple Body Tracker")
        }
        .task {
            await app.start()
        }
    }
}
