import Accelerate
import CoreImage
import CoreML
import CoreVideo
import Foundation

enum PoseEstimatorError: LocalizedError {
    case noImageInput
    case noMultiArrayOutput
    case unsupportedOutputShape([Int], keypointValues: Int)
    case pixelBufferAllocationFailed

    var errorDescription: String? {
        switch self {
        case .noImageInput:
            return "The model has no fixed-size image input. Export it with Ultralytics using format=coreml (without dynamic=True)."
        case .noMultiArrayOutput:
            return "The model has no tensor output. Is this a YOLO pose model?"
        case let .unsupportedOutputShape(shape, keypointValues):
            return "Unsupported model output shape \(shape) (expected 4+1+\(keypointValues) or 6+\(keypointValues) values per detection). Is this a YOLO pose model?"
        case .pixelBufferAllocationFailed:
            return "Could not allocate the model input buffer."
        }
    }
}

/// Runs an Ultralytics YOLO pose model exported to Core ML.
///
/// Supports both output layouts Ultralytics produces:
/// * **End-to-end / NMS-free** (YOLO26 exported with `nms=False`): `[1, 300, 6 + K*3]`
///   rows of `x1, y1, x2, y2, score, class, kpts...`.
/// * **Raw** (YOLO11/YOLOv8, or YOLO26 exported with defaults): `[1, 4 + 1 + K*3, anchors]`
///   columns of `cx, cy, w, h, score, kpts...`, which need non-maximum suppression.
///
/// Not thread-safe: call `predict` from a single serial queue.
final class PoseEstimator: @unchecked Sendable {
    enum OutputLayout: String, Sendable {
        case endToEnd = "NMS-free (end-to-end)"
        case rawChannelsFirst = "raw + NMS"
        case rawAnchorsFirst = "raw + NMS (transposed)"
    }

    let model: MLModel
    let inputName: String
    let outputName: String
    let inputWidth: Int
    let inputHeight: Int
    let keypointCount: Int
    let keypointDims: Int
    let metadata: [String: String]
    private(set) var layout: OutputLayout?

    private let ciContext: CIContext
    private var pixelBufferPool: CVPixelBufferPool?
    private let background: CIImage

    init(compiledModelURL: URL, computeUnits: MLComputeUnits) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        let model = try MLModel(contentsOf: compiledModelURL, configuration: configuration)
        let description = model.modelDescription

        guard
            let input = description.inputDescriptionsByName
                .sorted(by: { $0.key < $1.key })
                .first(where: { $0.value.type == .image }),
            let constraint = input.value.imageConstraint
        else {
            throw PoseEstimatorError.noImageInput
        }
        guard
            let output = description.outputDescriptionsByName
                .sorted(by: { $0.key < $1.key })
                .first(where: { $0.value.type == .multiArray })
        else {
            throw PoseEstimatorError.noMultiArrayOutput
        }

        let metadata = description.metadata[MLModelMetadataKey.creatorDefinedKey] as? [String: String] ?? [:]
        let kptShape = Self.parseIntegers(metadata["kpt_shape"])

        self.model = model
        self.inputName = input.key
        self.outputName = output.key
        self.inputWidth = constraint.pixelsWide
        self.inputHeight = constraint.pixelsHigh
        let keypointCount = kptShape.count >= 2 ? kptShape[0] : 17
        let keypointDims = kptShape.count >= 2 ? kptShape[1] : 3
        self.keypointCount = keypointCount
        self.keypointDims = keypointDims
        self.metadata = metadata
        if let shape = output.value.multiArrayConstraint?.shape.map(\.intValue) {
            self.layout = Self.detectLayout(shape: shape, keypointValues: keypointCount * keypointDims)
        }
        // Pass pixel values through unchanged (no color management), like Ultralytics does.
        self.ciContext = CIContext(options: [
            .workingColorSpace: NSNull(),
            .outputColorSpace: NSNull(),
            .cacheIntermediates: false,
        ])
        // Ultralytics letterbox padding color (114, 114, 114).
        let gray = CGFloat(114.0 / 255.0)
        self.background = CIImage(color: CIColor(red: gray, green: gray, blue: gray))
            .cropped(to: CGRect(x: 0, y: 0, width: constraint.pixelsWide, height: constraint.pixelsHigh))
    }

    /// Human-readable description of the model's I/O.
    var summary: String {
        var parts = ["\(inputWidth)×\(inputHeight)", "\(keypointCount) keypoints"]
        if let layout { parts.append(layout.rawValue) }
        return parts.joined(separator: " · ")
    }

    // MARK: - Inference

    func predict(
        pixelBuffer: CVPixelBuffer,
        confidenceThreshold: Float,
        iouThreshold: Float,
        maxDetections: Int = 100
    ) throws -> [PoseDetection] {
        let frameWidth = Double(CVPixelBufferGetWidth(pixelBuffer))
        let frameHeight = Double(CVPixelBufferGetHeight(pixelBuffer))
        let scale = min(Double(inputWidth) / frameWidth, Double(inputHeight) / frameHeight)
        let padX = (Double(inputWidth) - frameWidth * scale) / 2
        let padY = (Double(inputHeight) - frameHeight * scale) / 2

        let inputBuffer = try letterbox(pixelBuffer, scale: scale, padX: padX, padY: padY)
        let features = try MLDictionaryFeatureProvider(dictionary: [
            inputName: MLFeatureValue(pixelBuffer: inputBuffer)
        ])
        let prediction = try model.prediction(from: features)
        guard let array = prediction.featureValue(for: outputName)?.multiArrayValue else {
            throw PoseEstimatorError.noMultiArrayOutput
        }

        let tensor = FloatTensor(array)
        let candidates = try decode(tensor, confidenceThreshold: confidenceThreshold)
        let kept: [Candidate]
        if layout == .endToEnd {
            kept = Array(candidates.sorted { $0.score > $1.score }.prefix(maxDetections))
        } else {
            kept = Self.nonMaximumSuppression(candidates, iouThreshold: iouThreshold, limit: maxDetections)
        }

        // Map from letterboxed model-input pixels back to normalized frame coordinates.
        func toFrame(_ x: Float, _ y: Float) -> CGPoint {
            CGPoint(
                x: (Double(x) - padX) / scale / frameWidth,
                y: (Double(y) - padY) / scale / frameHeight
            )
        }

        return kept.enumerated().map { index, candidate in
            let p1 = toFrame(candidate.x1, candidate.y1)
            let p2 = toFrame(candidate.x2, candidate.y2)
            let box = CGRect(
                x: min(p1.x, p2.x), y: min(p1.y, p2.y),
                width: abs(p2.x - p1.x), height: abs(p2.y - p1.y)
            ).intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
            let keypoints = stride(from: 0, to: candidate.keypoints.count, by: 3).map { i in
                Keypoint(
                    point: toFrame(candidate.keypoints[i], candidate.keypoints[i + 1]),
                    confidence: candidate.keypoints[i + 2]
                )
            }
            return PoseDetection(id: index, box: box.isNull ? .zero : box, score: candidate.score, keypoints: keypoints)
        }
    }

    // MARK: - Pre-processing

    /// Scales the frame to fit the model input, centered on gray padding (Ultralytics "letterbox").
    private func letterbox(_ pixelBuffer: CVPixelBuffer, scale: Double, padX: Double, padY: Double) throws -> CVPixelBuffer {
        if pixelBufferPool == nil {
            let attributes: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: inputWidth,
                kCVPixelBufferHeightKey as String: inputHeight,
                kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
                kCVPixelBufferMetalCompatibilityKey as String: true,
            ]
            var pool: CVPixelBufferPool?
            CVPixelBufferPoolCreate(kCFAllocatorDefault, nil, attributes as CFDictionary, &pool)
            pixelBufferPool = pool
        }
        guard let pool = pixelBufferPool else { throw PoseEstimatorError.pixelBufferAllocationFailed }
        var output: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &output)
        guard let output else { throw PoseEstimatorError.pixelBufferAllocationFailed }

        let source = CIImage(cvPixelBuffer: pixelBuffer)
        let scaled = source.applyingFilter("CILanczosScaleTransform", parameters: [
            kCIInputScaleKey: scale,
            kCIInputAspectRatioKey: 1.0,
        ])
        let placed = scaled.transformed(by: CGAffineTransform(
            translationX: padX - scaled.extent.origin.x,
            y: padY - scaled.extent.origin.y
        ))
        let bounds = CGRect(x: 0, y: 0, width: inputWidth, height: inputHeight)
        let composed = placed.cropped(to: bounds).composited(over: background)
        ciContext.render(composed, to: output, bounds: bounds, colorSpace: nil)
        return output
    }

    // MARK: - Post-processing

    struct Candidate {
        var x1: Float
        var y1: Float
        var x2: Float
        var y2: Float
        var score: Float
        /// Flattened (x, y, confidence) triplets in model-input pixels.
        var keypoints: [Float]
    }

    private func decode(_ tensor: FloatTensor, confidenceThreshold: Float) throws -> [Candidate] {
        let shape = tensor.shape
        guard shape.count == 3 else {
            throw PoseEstimatorError.unsupportedOutputShape(shape, keypointValues: keypointCount * keypointDims)
        }
        let keypointValues = keypointCount * keypointDims
        guard let detectedLayout = Self.detectLayout(shape: shape, keypointValues: keypointValues) else {
            throw PoseEstimatorError.unsupportedOutputShape(shape, keypointValues: keypointValues)
        }
        layout = detectedLayout

        let rows: Int
        let value: (Int, Int) -> Float  // (detection, channel)
        switch detectedLayout {
        case .endToEnd, .rawAnchorsFirst:
            rows = shape[1]
            value = { row, channel in tensor.value(row, channel) }
        case .rawChannelsFirst:
            rows = shape[2]
            value = { row, channel in tensor.value(channel, row) }
        }

        let isEndToEnd = detectedLayout == .endToEnd
        let scoreChannel = 4
        let keypointOffset = isEndToEnd ? 6 : 5
        var candidates: [Candidate] = []
        candidates.reserveCapacity(64)

        for row in 0..<rows {
            let score = value(row, scoreChannel)
            guard score >= confidenceThreshold, score.isFinite else { continue }

            var candidate = Candidate(x1: 0, y1: 0, x2: 0, y2: 0, score: score, keypoints: [])
            if isEndToEnd {
                candidate.x1 = value(row, 0)
                candidate.y1 = value(row, 1)
                candidate.x2 = value(row, 2)
                candidate.y2 = value(row, 3)
            } else {
                let cx = value(row, 0), cy = value(row, 1)
                let w = value(row, 2), h = value(row, 3)
                candidate.x1 = cx - w / 2
                candidate.y1 = cy - h / 2
                candidate.x2 = cx + w / 2
                candidate.y2 = cy + h / 2
            }

            var keypoints = [Float]()
            keypoints.reserveCapacity(keypointCount * 3)
            for k in 0..<keypointCount {
                let base = keypointOffset + k * keypointDims
                keypoints.append(value(row, base))
                keypoints.append(value(row, base + 1))
                keypoints.append(keypointDims >= 3 ? value(row, base + 2) : 1)
            }
            candidate.keypoints = keypoints
            candidates.append(candidate)
        }
        return candidates
    }

    static func detectLayout(shape: [Int], keypointValues: Int) -> OutputLayout? {
        var shape = shape
        while shape.count < 3 { shape.insert(1, at: 0) }
        guard shape.count == 3 else { return nil }
        if shape[2] == 6 + keypointValues { return .endToEnd }
        if shape[1] == 5 + keypointValues { return .rawChannelsFirst }
        if shape[2] == 5 + keypointValues { return .rawAnchorsFirst }
        return nil
    }

    static func nonMaximumSuppression(_ candidates: [Candidate], iouThreshold: Float, limit: Int) -> [Candidate] {
        let sorted = candidates.sorted { $0.score > $1.score }.prefix(3000)
        var kept: [Candidate] = []
        for candidate in sorted {
            if kept.allSatisfy({ iou($0, candidate) <= iouThreshold }) {
                kept.append(candidate)
                if kept.count >= limit { break }
            }
        }
        return kept
    }

    private static func iou(_ a: Candidate, _ b: Candidate) -> Float {
        let ix = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
        let iy = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
        let intersection = ix * iy
        let areaA = max(0, a.x2 - a.x1) * max(0, a.y2 - a.y1)
        let areaB = max(0, b.x2 - b.x1) * max(0, b.y2 - b.y1)
        let union = areaA + areaB - intersection
        return union > 0 ? intersection / union : 0
    }

    private static func parseIntegers(_ string: String?) -> [Int] {
        guard let string else { return [] }
        return string
            .split(whereSeparator: { !$0.isNumber })
            .compactMap { Int($0) }
    }
}

/// A rank-3 view of an `MLMultiArray` converted to `Float`, honoring the array's strides.
struct FloatTensor {
    let shape: [Int]
    private let strides: [Int]
    private let storage: [Float]

    init(_ array: MLMultiArray) {
        var shape = array.shape.map(\.intValue)
        var strides = array.strides.map(\.intValue)
        while shape.count < 3 {
            shape.insert(1, at: 0)
            strides.insert(0, at: 0)
        }

        var span = 1
        for (dimension, stride) in zip(shape, strides) where dimension > 0 {
            span += (dimension - 1) * stride
        }

        var storage: [Float]
        switch array.dataType {
        case .float32:
            storage = array.withUnsafeBytes { raw in
                let count = min(span, raw.count / MemoryLayout<Float>.stride)
                return Array(raw.bindMemory(to: Float.self).prefix(count))
            }
        case .float16:
            storage = array.withUnsafeBytes { raw -> [Float] in
                let count = min(span, raw.count / 2)
                guard count > 0, let base = raw.baseAddress else { return [] }
                var result = [Float](repeating: 0, count: count)
                result.withUnsafeMutableBytes { destination in
                    var source = vImage_Buffer(
                        data: UnsafeMutableRawPointer(mutating: base),
                        height: 1, width: vImagePixelCount(count), rowBytes: count * 2
                    )
                    var target = vImage_Buffer(
                        data: destination.baseAddress!,
                        height: 1, width: vImagePixelCount(count), rowBytes: count * 4
                    )
                    vImageConvert_Planar16FtoPlanarF(&source, &target, vImage_Flags(kvImageNoFlags))
                }
                return result
            }
        case .double:
            storage = array.withUnsafeBytes { raw in
                let count = min(span, raw.count / MemoryLayout<Double>.stride)
                return raw.bindMemory(to: Double.self).prefix(count).map { Float($0) }
            }
        default:
            // Slow path for unusual types: read in logical (contiguous) order.
            storage = (0..<array.count).map { array[$0].floatValue }
            var contiguous = [Int](repeating: 1, count: shape.count)
            for i in stride(from: shape.count - 2, through: 0, by: -1) {
                contiguous[i] = contiguous[i + 1] * shape[i + 1]
            }
            strides = contiguous
        }

        self.shape = shape
        self.strides = strides
        self.storage = storage
    }

    /// Value at `[0, i, j]` (batch 0).
    @inline(__always)
    func value(_ i: Int, _ j: Int) -> Float {
        let index = i * strides[1] + j * strides[2]
        return index < storage.count ? storage[index] : 0
    }
}
