import AppKit
import SwiftUI

/// Browse, download, import, select and delete YOLO pose models.
struct ModelManagerView: View {
    @Environment(AppModel.self) private var app
    @AppStorage(PythonEnvironment.pythonPathDefaultsKey) private var pythonPath = ""
    @State private var showingURLSheet = false
    @State private var customURL = ""
    @State private var confirmDelete: InstalledModel?

    private var store: ModelStore { app.modelStore }

    var body: some View {
        VStack(spacing: 0) {
            List {
                installedSection
                if !activeOrFailedJobs.isEmpty {
                    Section("Activity") {
                        ForEach(activeOrFailedJobs) { job in
                            JobRow(job: job) { store.dismissJob(job.id) }
                        }
                    }
                }
                ForEach(store.catalogFamilies, id: \.self) { family in
                    Section {
                        ForEach(store.catalog.filter { $0.family == family }) { spec in
                            CatalogRow(spec: spec)
                        }
                    } header: {
                        HStack {
                            Text("\(family) Pose")
                            if family == store.latestFamily {
                                Text("LATEST")
                                    .font(.caption2.bold())
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 1)
                                    .background(.green.opacity(0.25), in: Capsule())
                            }
                        }
                    }
                }
            }
            Divider()
            footer
        }
        .toolbar {
            ToolbarItemGroup {
                Button {
                    Task { await store.refreshCatalog() }
                } label: {
                    Label("Refresh Catalog", systemImage: "arrow.clockwise")
                }
                .disabled(store.isRefreshingCatalog)
                .help("Check GitHub for new Ultralytics pose models")

                Button {
                    importFromDisk()
                } label: {
                    Label("Import…", systemImage: "square.and.arrow.down")
                }
                .help("Import a .pt checkpoint or a Core ML model (.mlpackage, .mlmodel, .mlmodelc)")

                Button {
                    showingURLSheet = true
                } label: {
                    Label("Add from URL…", systemImage: "link.badge.plus")
                }
                .help("Download a YOLO pose .pt checkpoint from a URL")

                Button {
                    NSWorkspace.shared.activateFileViewerSelecting([AppPaths.models])
                } label: {
                    Label("Show in Finder", systemImage: "folder")
                }
            }
        }
        .onAppear {
            // Pick up models installed from the command line (scripts/export_models.sh --install).
            store.reloadInstalled()
        }
        .sheet(isPresented: $showingURLSheet) {
            urlSheet
        }
        .confirmationDialog(
            "Delete \(confirmDelete?.displayName ?? "model")?",
            isPresented: Binding(get: { confirmDelete != nil }, set: { if !$0 { confirmDelete = nil } }),
            presenting: confirmDelete
        ) { model in
            Button("Delete", role: .destructive) { store.delete(model) }
        } message: { _ in
            Text("The Core ML model and its cached weights will be removed.")
        }
    }

    private var activeOrFailedJobs: [ModelJob] {
        store.jobs.values
            .filter { $0.stage != .finished }
            .sorted { $0.id < $1.id }
    }

    // MARK: - Sections

    @ViewBuilder
    private var installedSection: some View {
        Section("Installed") {
            if store.installed.isEmpty {
                Text("Nothing installed yet. Download a model below — YOLO26n-pose is a good starting point.")
                    .foregroundStyle(.secondary)
            }
            ForEach(store.installed) { model in
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(model.displayName).font(.body.weight(.medium))
                        Text(model.info.source)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                    Spacer()
                    if app.selectedModelID == model.id {
                        Label("In use", systemImage: "checkmark.circle.fill")
                            .foregroundStyle(.green)
                    } else {
                        Button("Use") { app.selectedModelID = model.id }
                    }
                    Button {
                        NSWorkspace.shared.activateFileViewerSelecting([model.directory])
                    } label: {
                        Image(systemName: "folder")
                    }
                    .buttonStyle(.borderless)
                    .help("Show in Finder")
                    Button(role: .destructive) {
                        confirmDelete = model
                    } label: {
                        Image(systemName: "trash")
                    }
                    .buttonStyle(.borderless)
                    .help("Delete")
                }
            }
        }
    }

    private var footer: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let status = store.catalogStatus {
                Text(status).font(.caption).foregroundStyle(.secondary)
            }
            Text("""
            Models are downloaded as PyTorch checkpoints from Ultralytics and converted to Core ML on this Mac. \
            The first conversion creates a private Python environment with Ultralytics, PyTorch and coremltools \
            (about 1 GB, several minutes).
            """)
            .font(.caption)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            HStack {
                TextField("Python 3.10–3.13 interpreter (optional, auto-detected)", text: $pythonPath)
                    .textFieldStyle(.roundedBorder)
                    .font(.caption)
                Button("Reset Python Environment") {
                    Task { await store.resetPythonEnvironment() }
                }
                .font(.caption)
                .help("Delete the private Python environment so it is rebuilt on the next conversion")
            }
        }
        .padding(12)
    }

    private var urlSheet: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Add Model from URL").font(.headline)
            Text("Enter a direct link to a YOLO pose checkpoint (.pt), e.g. a custom-trained model.")
                .font(.callout)
                .foregroundStyle(.secondary)
            TextField("https://…/my-model-pose.pt", text: $customURL)
                .textFieldStyle(.roundedBorder)
                .frame(minWidth: 460)
            HStack {
                Spacer()
                Button("Cancel") { showingURLSheet = false }
                    .keyboardShortcut(.cancelAction)
                Button("Download") {
                    if let url = URL(string: customURL.trimmingCharacters(in: .whitespaces)), url.scheme?.hasPrefix("http") == true {
                        store.install(fromURL: url)
                        customURL = ""
                        showingURLSheet = false
                    }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(URL(string: customURL.trimmingCharacters(in: .whitespaces))?.scheme?.hasPrefix("http") != true)
            }
        }
        .padding(20)
    }

    private func importFromDisk() {
        let panel = NSOpenPanel()
        panel.title = "Import Pose Model"
        panel.message = "Choose a YOLO pose .pt checkpoint or a Core ML model (.mlpackage, .mlmodel, .mlmodelc)"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true  // .mlpackage / .mlmodelc are folders on some systems
        panel.allowsMultipleSelection = true
        panel.treatsFilePackagesAsDirectories = false
        panel.begin { response in
            guard response == .OK else { return }
            let urls = panel.urls
            Task { @MainActor in
                for url in urls { store.importModel(from: url) }
            }
        }
    }
}

private struct CatalogRow: View {
    @Environment(AppModel.self) private var app
    let spec: ModelSpec

    var body: some View {
        let store = app.modelStore
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(spec.displayName).font(.body.weight(.medium))
                Text("\(spec.sizeLabel) · release \(spec.releaseTag)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            if let job = store.jobs[spec.id], job.isActive {
                JobProgress(job: job)
            } else if store.isInstalled(spec.id) {
                if app.selectedModelID == spec.id {
                    Label("In use", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
                } else {
                    Button("Use") { app.selectedModelID = spec.id }
                }
                Button("Reinstall") { store.install(spec) }
                    .buttonStyle(.borderless)
                    .font(.caption)
            } else {
                Button {
                    store.install(spec)
                } label: {
                    Label("Download", systemImage: "arrow.down.circle")
                }
            }
        }
    }
}

private struct JobProgress: View {
    let job: ModelJob

    var body: some View {
        HStack(spacing: 8) {
            if let progress = job.progress, job.stage == .downloading {
                ProgressView(value: progress)
                    .frame(width: 120)
            } else {
                ProgressView().controlSize(.small)
            }
            Text(job.stage.rawValue)
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }
}

private struct JobRow: View {
    let job: ModelJob
    let dismiss: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(job.title).font(.body.weight(.medium))
                Spacer()
                if job.isActive {
                    JobProgress(job: job)
                } else {
                    Label("Failed", systemImage: "xmark.octagon.fill").foregroundStyle(.red)
                    Button("Dismiss", action: dismiss).buttonStyle(.borderless)
                }
            }
            if let error = job.error {
                Text(error)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .textSelection(.enabled)
            }
            if !job.log.isEmpty {
                DisclosureGroup("Log") {
                    ScrollView {
                        Text(job.log.suffix(200).joined(separator: "\n"))
                            .font(.system(size: 10, design: .monospaced))
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                    }
                    .defaultScrollAnchor(.bottom)
                    .frame(height: 160)
                }
                .font(.caption)
            }
        }
        .padding(.vertical, 4)
    }
}
