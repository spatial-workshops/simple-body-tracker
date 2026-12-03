import CoreML
import CoreVideo
import Foundation

struct InferenceSettings: Sendable, Equatable {
    var confidenceThreshold: Float = 0.4
    var iouThreshold: Float = 0.7
    var maxDetections: Int = 20
}

/// Receives camera frames on the capture queue and runs the current pose model on them.
///
/// Frames are processed synchronously on the capture queue; because the video output
/// discards late frames, inference never queues up behind the camera.
final class InferenceProcessor: @unchecked Sendable {
    private let lock = NSLock()
    private var estimator: PoseEstimator?
    private var settings = InferenceSettings()
    private var resultHandler: (@Sendable (PoseFrameResult) -> Void)?
    private var lastErrorLog: TimeInterval = 0

    func setEstimator(_ estimator: PoseEstimator?) {
        lock.withLock { self.estimator = estimator }
    }

    func setSettings(_ settings: InferenceSettings) {
        lock.withLock { self.settings = settings }
    }

    func setResultHandler(_ handler: (@Sendable (PoseFrameResult) -> Void)?) {
        lock.withLock { self.resultHandler = handler }
    }

    func process(_ pixelBuffer: CVPixelBuffer) {
        let (estimator, settings, handler) = lock.withLock { (self.estimator, self.settings, self.resultHandler) }
        let frameSize = CGSize(width: CVPixelBufferGetWidth(pixelBuffer), height: CVPixelBufferGetHeight(pixelBuffer))
        let start = ProcessInfo.processInfo.systemUptime

        guard let estimator else {
            handler?(PoseFrameResult(detections: [], frameSize: frameSize, inferenceTime: nil, timestamp: start))
            return
        }

        var detections: [PoseDetection] = []
        do {
            detections = try estimator.predict(
                pixelBuffer: pixelBuffer,
                confidenceThreshold: settings.confidenceThreshold,
                iouThreshold: settings.iouThreshold,
                maxDetections: settings.maxDetections
            )
        } catch {
            if start - lastErrorLog > 2 {
                lastErrorLog = start
                appLog.error("Inference failed: \(error.localizedDescription, privacy: .public)")
            }
        }
        let end = ProcessInfo.processInfo.systemUptime
        handler?(PoseFrameResult(detections: detections, frameSize: frameSize, inferenceTime: end - start, timestamp: end))
    }
}

/// User-selectable Core ML compute units.
enum ComputeUnitsOption: String, CaseIterable, Identifiable, Sendable {
    case all
    case cpuAndNeuralEngine
    case cpuAndGPU
    case cpuOnly

    var id: String { rawValue }

    var label: String {
        switch self {
        case .all: return "All (Neural Engine + GPU + CPU)"
        case .cpuAndNeuralEngine: return "Neural Engine + CPU"
        case .cpuAndGPU: return "GPU + CPU"
        case .cpuOnly: return "CPU only"
        }
    }

    var mlComputeUnits: MLComputeUnits {
        switch self {
        case .all: return .all
        case .cpuAndNeuralEngine: return .cpuAndNeuralEngine
        case .cpuAndGPU: return .cpuAndGPU
        case .cpuOnly: return .cpuOnly
        }
    }
}
