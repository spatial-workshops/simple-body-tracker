import CoreML
import Foundation
import Observation

/// Progress of a model download / conversion / import.
struct ModelJob: Identifiable, Sendable {
    enum Stage: String, Sendable {
        case downloading = "Downloading"
        case preparingPython = "Preparing Python environment"
        case converting = "Converting to Core ML"
        case compiling = "Compiling"
        case finished = "Installed"
        case failed = "Failed"
    }

    let id: String
    let title: String
    var stage: Stage
    var progress: Double?
    var log: [String] = []
    var error: String?

    var isActive: Bool { stage != .finished && stage != .failed }
}

enum ModelStoreError: LocalizedError {
    case unsupportedFile(String)
    case noCoreMLSource
    case catalogHTTP(Int)

    var errorDescription: String? {
        switch self {
        case let .unsupportedFile(ext):
            return "Unsupported model file “.\(ext)”. Use a YOLO pose .pt checkpoint or a Core ML .mlpackage / .mlmodel / .mlmodelc."
        case .noCoreMLSource:
            return "The model folder contains no Core ML model."
        case let .catalogHTTP(status):
            return "GitHub returned HTTP \(status) while refreshing the model catalog."
        }
    }
}

/// Downloads, converts, imports, lists and deletes pose models.
@MainActor
@Observable
final class ModelStore {
    /// Image size models are exported at.
    static let exportImageSize = 640

    private(set) var catalog: [ModelSpec] = ModelSpec.sorted(ModelSpec.builtIn)
    private(set) var installed: [InstalledModel] = []
    private(set) var jobs: [String: ModelJob] = [:]
    private(set) var isRefreshingCatalog = false
    private(set) var catalogStatus: String?

    /// Called with the IDs of models that were added, replaced or removed.
    @ObservationIgnored var onInstalledModelsChanged: (@MainActor (Set<String>) -> Void)?
    @ObservationIgnored let python = PythonEnvironment()

    init() {
        loadCachedCatalog()
        reloadInstalled()
    }

    var catalogFamilies: [String] {
        var seen = Set<String>()
        return catalog.map(\.family).filter { seen.insert($0).inserted }
    }

    /// The newest model generation in the catalog (e.g. "YOLO26").
    var latestFamily: String? { catalog.first?.family }

    func isInstalled(_ id: String) -> Bool {
        installed.contains { $0.id == id }
    }

    // MARK: - Catalog

    /// Fetches the latest Ultralytics asset releases and adds any `*-pose.pt` checkpoints found.
    func refreshCatalog() async {
        guard !isRefreshingCatalog else { return }
        isRefreshingCatalog = true
        defer { isRefreshingCatalog = false }

        struct Release: Decodable {
            struct Asset: Decodable {
                let name: String
                let browser_download_url: URL
            }

            let tag_name: String
            let draft: Bool?
            let assets: [Asset]
        }

        do {
            var request = URLRequest(url: URL(string: "https://api.github.com/repos/ultralytics/assets/releases?per_page=30")!)
            request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
            request.timeoutInterval = 20
            let (data, response) = try await URLSession.shared.data(for: request)
            if let http = response as? HTTPURLResponse, http.statusCode != 200 {
                throw ModelStoreError.catalogHTTP(http.statusCode)
            }
            let releases = try JSONDecoder().decode([Release].self, from: data)

            var byName: [String: ModelSpec] = [:]
            for spec in ModelSpec.builtIn { byName[spec.id] = spec }
            var discovered = Set<String>()
            // Releases are returned newest first: keep the newest copy of each asset.
            for release in releases where release.draft != true {
                for asset in release.assets {
                    guard let spec = ModelSpec(assetName: asset.name, url: asset.browser_download_url, releaseTag: release.tag_name),
                          !discovered.contains(spec.id)
                    else { continue }
                    discovered.insert(spec.id)
                    byName[spec.id] = spec
                }
            }
            catalog = ModelSpec.sorted(Array(byName.values))
            catalogStatus = "Catalog updated \(Date().formatted(date: .omitted, time: .shortened)) · latest: \(latestFamily ?? "–")"
            saveCatalogCache()
        } catch {
            catalogStatus = "Could not refresh catalog (\(error.localizedDescription)). Showing known models."
        }
    }

    private func loadCachedCatalog() {
        guard let data = try? Data(contentsOf: AppPaths.catalogCache),
              let cached = try? JSONDecoder().decode([ModelSpec].self, from: data)
        else { return }
        var byName: [String: ModelSpec] = [:]
        for spec in ModelSpec.builtIn + cached { byName[spec.id] = spec }
        catalog = ModelSpec.sorted(Array(byName.values))
    }

    private func saveCatalogCache() {
        if let data = try? JSONEncoder().encode(catalog) {
            try? data.write(to: AppPaths.catalogCache, options: .atomic)
        }
    }

    // MARK: - Installed models

    func reloadInstalled() {
        let fm = FileManager.default
        let directories = (try? fm.contentsOfDirectory(
            at: AppPaths.models, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]
        )) ?? []

        installed = directories.compactMap { directory -> InstalledModel? in
            guard (try? directory.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else { return nil }
            let id = directory.lastPathComponent
            var model = InstalledModel(
                id: id, directory: directory,
                info: InstalledModelInfo(displayName: id, source: "Unknown", installedAt: Date())
            )
            if let data = try? Data(contentsOf: model.infoURL) {
                let decoder = JSONDecoder()
                decoder.dateDecodingStrategy = .iso8601
                if let info = try? decoder.decode(InstalledModelInfo.self, from: data) {
                    model.info = info
                }
            }
            guard model.sourceURL != nil || fm.itemExists(at: model.compiledURL) else { return nil }
            return model
        }
        .sorted { $0.displayName.localizedStandardCompare($1.displayName) == .orderedAscending }
    }

    func delete(_ model: InstalledModel) {
        let fm = FileManager.default
        try? fm.removeItemIfExists(at: model.directory)
        try? fm.removeItemIfExists(at: AppPaths.downloads.appendingPathComponent("\(model.id).pt"))
        jobs[model.id] = nil
        reloadInstalled()
        onInstalledModelsChanged?([model.id])
    }

    func dismissJob(_ id: String) {
        jobs[id] = nil
    }

    func resetPythonEnvironment() async {
        try? await python.reset()
    }

    /// Compiles the model if it has not been compiled yet and returns the `.mlmodelc` URL.
    nonisolated static func ensureCompiled(_ model: InstalledModel) async throws -> URL {
        let fm = FileManager.default
        if fm.itemExists(at: model.compiledURL) {
            return model.compiledURL
        }
        guard let source = model.sourceURL else { throw ModelStoreError.noCoreMLSource }
        let temporary = try await MLModel.compileModel(at: source)
        try fm.removeItemIfExists(at: model.compiledURL)
        try fm.moveItem(at: temporary, to: model.compiledURL)
        return model.compiledURL
    }

    // MARK: - Install from catalog / URL

    func install(_ spec: ModelSpec) {
        startDownloadAndConvert(id: spec.id, displayName: spec.displayName, url: spec.url)
    }

    /// Installs a YOLO pose `.pt` checkpoint from an arbitrary URL (e.g. a custom-trained model).
    func install(fromURL url: URL) {
        let stem = Self.sanitize(url.deletingPathExtension().lastPathComponent)
        let id = uniqueID(for: stem.isEmpty ? "custom-pose" : stem)
        guard url.pathExtension.lowercased() == "pt" else {
            var job = ModelJob(id: id, title: url.lastPathComponent, stage: .failed)
            job.error = ModelStoreError.unsupportedFile(url.pathExtension).localizedDescription
            jobs[id] = job
            return
        }
        startDownloadAndConvert(id: id, displayName: stem, url: url)
    }

    private func startDownloadAndConvert(id: String, displayName: String, url: URL) {
        if jobs[id]?.isActive == true { return }
        jobs[id] = ModelJob(id: id, title: displayName, stage: .downloading, progress: 0)
        Task {
            do {
                let weights = AppPaths.downloads.appendingPathComponent("\(id).pt")
                if !FileManager.default.itemExists(at: weights) {
                    appendLog(id, "Downloading \(url.absoluteString)")
                    let partial = AppPaths.downloads.appendingPathComponent("\(id).pt.download")
                    try await FileDownloader.download(from: url, to: partial) { [weak self] fraction in
                        Task { @MainActor in self?.jobs[id]?.progress = fraction }
                    }
                    try FileManager.default.moveItem(at: partial, to: weights)
                } else {
                    appendLog(id, "Using cached weights \(weights.path)")
                }
                try await convertAndInstall(weights: weights, id: id, displayName: displayName, source: url.absoluteString)
            } catch {
                fail(id, error)
            }
        }
    }

    // MARK: - Import local files

    /// Imports a `.pt` checkpoint (converted to Core ML) or a Core ML model (`.mlpackage`, `.mlmodel`, `.mlmodelc`).
    func importModel(from url: URL) {
        let ext = url.pathExtension.lowercased()
        let stem = Self.sanitize(url.deletingPathExtension().lastPathComponent)
        let id = uniqueID(for: stem.isEmpty ? "imported-pose" : stem)
        let displayName = url.deletingPathExtension().lastPathComponent
        jobs[id] = ModelJob(id: id, title: displayName, stage: .compiling)

        Task {
            do {
                let fm = FileManager.default
                switch ext {
                case "pt":
                    let weights = AppPaths.downloads.appendingPathComponent("\(id).pt")
                    try fm.removeItemIfExists(at: weights)
                    try fm.copyItem(at: url, to: weights)
                    try await convertAndInstall(weights: weights, id: id, displayName: displayName, source: url.path)
                case "mlpackage", "mlmodel", "mlmodelc":
                    let staging = AppPaths.staging.appendingPathComponent(UUID().uuidString, isDirectory: true)
                    try fm.createDirectory(at: staging, withIntermediateDirectories: true)
                    defer { try? fm.removeItem(at: staging) }
                    let copy = staging.appendingPathComponent("model.\(ext)")
                    try fm.copyItem(at: url, to: copy)
                    try await finalizeInstall(id: id, displayName: displayName, source: url.path, coreMLItem: copy)
                default:
                    throw ModelStoreError.unsupportedFile(ext)
                }
            } catch {
                fail(id, error)
            }
        }
    }

    // MARK: - Pipeline

    private func convertAndInstall(weights: URL, id: String, displayName: String, source: String) async throws {
        update(id) {
            $0.stage = .preparingPython
            $0.progress = nil
        }
        let log = logger(for: id)
        _ = try await python.ensureReady(log: log)

        update(id) { $0.stage = .converting }
        let staging = AppPaths.staging.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: staging) }
        let package = staging.appendingPathComponent("model.mlpackage", isDirectory: true)
        try await python.export(weights: weights, output: package, imageSize: Self.exportImageSize, log: log)

        try await finalizeInstall(id: id, displayName: displayName, source: source, coreMLItem: package)
    }

    /// Moves a Core ML model into `Models/<id>/`, compiles it, and writes `info.json`.
    private func finalizeInstall(id: String, displayName: String, source: String, coreMLItem: URL) async throws {
        update(id) {
            $0.stage = .compiling
            $0.progress = nil
        }
        let fm = FileManager.default
        let directory = AppPaths.models.appendingPathComponent(id, isDirectory: true)
        try fm.removeItemIfExists(at: directory)
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)

        let ext = coreMLItem.pathExtension.lowercased()
        try fm.moveItem(at: coreMLItem, to: directory.appendingPathComponent("model.\(ext)"))

        let model = InstalledModel(
            id: id, directory: directory,
            info: InstalledModelInfo(displayName: displayName, source: source, installedAt: Date())
        )
        do {
            appendLog(id, "Compiling Core ML model…")
            _ = try await Self.ensureCompiled(model)
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .iso8601
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(model.info).write(to: model.infoURL, options: .atomic)
        } catch {
            try? fm.removeItem(at: directory)
            throw error
        }

        update(id) {
            $0.stage = .finished
            $0.progress = 1
        }
        appendLog(id, "Installed \(displayName).")
        reloadInstalled()
        onInstalledModelsChanged?([id])
    }

    // MARK: - Helpers

    private func update(_ id: String, _ change: (inout ModelJob) -> Void) {
        guard var job = jobs[id] else { return }
        change(&job)
        jobs[id] = job
    }

    private func appendLog(_ id: String, _ line: String) {
        update(id) {
            $0.log.append(line)
            if $0.log.count > 400 { $0.log.removeFirst($0.log.count - 400) }
        }
    }

    private func logger(for id: String) -> @Sendable (String) -> Void {
        { [weak self] line in
            Task { @MainActor in self?.appendLog(id, line) }
        }
    }

    private func fail(_ id: String, _ error: Error) {
        appLog.error("Model job \(id, privacy: .public) failed: \(error.localizedDescription, privacy: .public)")
        update(id) {
            $0.stage = .failed
            $0.error = error.localizedDescription
        }
    }

    private func uniqueID(for base: String) -> String {
        var candidate = base
        var counter = 2
        while isInstalled(candidate) || jobs[candidate]?.isActive == true {
            candidate = "\(base)-\(counter)"
            counter += 1
        }
        return candidate
    }

    static func sanitize(_ name: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_."))
        let scalars = name.lowercased().unicodeScalars.map { allowed.contains($0) ? Character($0) : "-" }
        return String(scalars).trimmingCharacters(in: CharacterSet(charactersIn: "-."))
    }
}
