import CoreML
import Foundation
import Observation

/// Top-level app state: wires the camera, the model store and the inference processor together.
@MainActor
@Observable
final class AppModel {
    enum ModelStatus: Equatable {
        case none
        case loading(String)
        case ready(String)
        case failed(String)
    }

    struct Stats: Equatable {
        var cameraFPS: Double = 0
        var inferenceMilliseconds: Double = 0
        var personCount = 0
    }

    let camera = CameraManager()
    let modelStore = ModelStore()

    private(set) var modelStatus: ModelStatus = .none
    private(set) var latestResult: PoseFrameResult?
    private(set) var stats = Stats()

    // MARK: Settings (persisted)

    var selectedModelID: String? {
        didSet {
            guard oldValue != selectedModelID else { return }
            defaults.set(selectedModelID, forKey: Keys.model)
            loadSelectedModel()
        }
    }

    var computeUnits: ComputeUnitsOption = .all {
        didSet {
            guard oldValue != computeUnits else { return }
            defaults.set(computeUnits.rawValue, forKey: Keys.computeUnits)
            loadSelectedModel()
        }
    }

    var confidenceThreshold: Double = 0.4 {
        didSet {
            defaults.set(confidenceThreshold, forKey: Keys.confidence)
            pushInferenceSettings()
        }
    }

    var keypointThreshold: Double = 0.5 {
        didSet { defaults.set(keypointThreshold, forKey: Keys.keypointConfidence) }
    }

    var showBoxes = true { didSet { defaults.set(showBoxes, forKey: Keys.showBoxes) } }
    var showSkeleton = true { didSet { defaults.set(showSkeleton, forKey: Keys.showSkeleton) } }
    var showKeypoints = true { didSet { defaults.set(showKeypoints, forKey: Keys.showKeypoints) } }
    var showLabels = true { didSet { defaults.set(showLabels, forKey: Keys.showLabels) } }
    var mirrorVideo = false { didSet { defaults.set(mirrorVideo, forKey: Keys.mirror) } }

    // MARK: Private

    @ObservationIgnored private let processor = InferenceProcessor()
    @ObservationIgnored private let defaults = UserDefaults.standard
    @ObservationIgnored private var loadTask: Task<Void, Never>?
    @ObservationIgnored private var lastFrameTimestamp: TimeInterval?
    @ObservationIgnored private var started = false

    private enum Keys {
        static let model = "model.selectedID"
        static let computeUnits = "model.computeUnits"
        static let confidence = "overlay.confidence"
        static let keypointConfidence = "overlay.keypointConfidence"
        static let showBoxes = "overlay.showBoxes"
        static let showSkeleton = "overlay.showSkeleton"
        static let showKeypoints = "overlay.showKeypoints"
        static let showLabels = "overlay.showLabels"
        static let mirror = "overlay.mirror"
    }

    init() {
        // didSet observers don't run during init, so these just restore saved values.
        let d = UserDefaults.standard
        selectedModelID = d.string(forKey: Keys.model)
        computeUnits = d.string(forKey: Keys.computeUnits).flatMap(ComputeUnitsOption.init(rawValue:)) ?? .all
        if d.object(forKey: Keys.confidence) != nil { confidenceThreshold = d.double(forKey: Keys.confidence) }
        if d.object(forKey: Keys.keypointConfidence) != nil { keypointThreshold = d.double(forKey: Keys.keypointConfidence) }
        if d.object(forKey: Keys.showBoxes) != nil { showBoxes = d.bool(forKey: Keys.showBoxes) }
        if d.object(forKey: Keys.showSkeleton) != nil { showSkeleton = d.bool(forKey: Keys.showSkeleton) }
        if d.object(forKey: Keys.showKeypoints) != nil { showKeypoints = d.bool(forKey: Keys.showKeypoints) }
        if d.object(forKey: Keys.showLabels) != nil { showLabels = d.bool(forKey: Keys.showLabels) }
        mirrorVideo = d.bool(forKey: Keys.mirror)
    }

    /// Called once when the main window appears.
    func start() async {
        guard !started else { return }
        started = true

        processor.setResultHandler { [weak self] result in
            Task { @MainActor in self?.handle(result) }
        }
        let processor = self.processor
        camera.frameReceiver.setHandler { pixelBuffer in
            processor.process(pixelBuffer)
        }
        pushInferenceSettings()

        modelStore.onInstalledModelsChanged = { [weak self] changed in
            self?.installedModelsChanged(changed)
        }
        let previousSelection = selectedModelID
        ensureValidSelection()
        if selectedModelID == previousSelection {
            loadSelectedModel()  // otherwise the selection's didSet already started loading
        }

        Task { await modelStore.refreshCatalog() }
        await camera.start()
    }

    var selectedModel: InstalledModel? {
        guard let selectedModelID else { return nil }
        return modelStore.installed.first { $0.id == selectedModelID }
    }

    // MARK: - Model loading

    private func installedModelsChanged(_ changed: Set<String>) {
        // Auto-select a freshly installed model when nothing is selected.
        if selectedModelID == nil,
           let newID = modelStore.installed.first(where: { changed.contains($0.id) })?.id {
            selectedModelID = newID
            return
        }
        let previous = selectedModelID
        ensureValidSelection()
        // Reload if the selected model itself was replaced on disk.
        if previous == selectedModelID, let id = selectedModelID, changed.contains(id) {
            loadSelectedModel()
        }
    }

    /// Keeps the selection pointing at an installed model (auto-selecting the first one).
    private func ensureValidSelection() {
        if let id = selectedModelID, modelStore.installed.contains(where: { $0.id == id }) {
            return
        }
        selectedModelID = modelStore.installed.first?.id
    }

    private func loadSelectedModel() {
        guard started else { return }
        loadTask?.cancel()
        processor.setEstimator(nil)
        latestResult = nil

        guard let model = selectedModel else {
            modelStatus = .none
            return
        }
        modelStatus = .loading(model.displayName)
        let units = computeUnits.mlComputeUnits
        let processor = self.processor

        loadTask = Task { [weak self] in
            do {
                let compiledURL = try await ModelStore.ensureCompiled(model)
                let estimator = try await Task.detached(priority: .userInitiated) {
                    try PoseEstimator(compiledModelURL: compiledURL, computeUnits: units)
                }.value
                guard !Task.isCancelled else { return }
                processor.setEstimator(estimator)
                self?.modelStatus = .ready("\(model.displayName) · \(estimator.summary)")
            } catch {
                guard !Task.isCancelled else { return }
                appLog.error("Failed to load model: \(error.localizedDescription, privacy: .public)")
                self?.modelStatus = .failed(error.localizedDescription)
            }
        }
    }

    // MARK: - Results

    private func pushInferenceSettings() {
        processor.setSettings(InferenceSettings(confidenceThreshold: Float(confidenceThreshold)))
    }

    private func handle(_ result: PoseFrameResult) {
        latestResult = result

        var newStats = stats
        if let last = lastFrameTimestamp {
            let delta = result.timestamp - last
            if delta > 0 {
                let instantaneous = 1 / delta
                newStats.cameraFPS = newStats.cameraFPS == 0 ? instantaneous : newStats.cameraFPS * 0.9 + instantaneous * 0.1
            }
        }
        lastFrameTimestamp = result.timestamp
        if let time = result.inferenceTime {
            let ms = time * 1000
            newStats.inferenceMilliseconds = newStats.inferenceMilliseconds == 0 ? ms : newStats.inferenceMilliseconds * 0.9 + ms * 0.1
        } else {
            newStats.inferenceMilliseconds = 0
        }
        newStats.personCount = result.detections.count
        stats = newStats
    }
}
