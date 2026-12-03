import AVFoundation
import CoreMedia
import Foundation
import Observation

struct CameraDevice: Identifiable, Hashable, Sendable {
    let id: String  // AVCaptureDevice.uniqueID
    let name: String
}

struct VideoResolution: Hashable, Identifiable, Comparable, Sendable {
    let width: Int
    let height: Int

    static let preferred = VideoResolution(width: 1920, height: 1080)

    var id: String { "\(width)x\(height)" }
    var pixelCount: Int { width * height }
    var aspectRatio: Double { height > 0 ? Double(width) / Double(height) : 0 }
    var label: String { "\(width) × \(height)" }

    init(width: Int, height: Int) {
        self.width = width
        self.height = height
    }

    init?(id: String) {
        let parts = id.split(separator: "x").compactMap { Int($0) }
        guard parts.count == 2 else { return nil }
        self.init(width: parts[0], height: parts[1])
    }

    static func < (lhs: VideoResolution, rhs: VideoResolution) -> Bool {
        lhs.pixelCount == rhs.pixelCount ? lhs.width < rhs.width : lhs.pixelCount < rhs.pixelCount
    }
}

/// Delivers camera frames to a handler on the capture queue.
final class VideoFrameReceiver: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var handler: (@Sendable (CVPixelBuffer) -> Void)?

    func setHandler(_ handler: (@Sendable (CVPixelBuffer) -> Void)?) {
        lock.withLock { self.handler = handler }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let handler = lock.withLock { self.handler }
        handler?(pixelBuffer)
    }
}

/// Discovers cameras, lets the user pick a camera + resolution, and runs the capture session.
@MainActor
@Observable
final class CameraManager {
    private(set) var devices: [CameraDevice] = []
    private(set) var resolutions: [VideoResolution] = []
    private(set) var authorization: AVAuthorizationStatus = AVCaptureDevice.authorizationStatus(for: .video)
    /// The resolution actually being delivered by the capture session.
    private(set) var activeResolution: VideoResolution?
    private(set) var lastError: String?
    /// Incremented every time the session is reconfigured (used to refresh the preview layer).
    private(set) var configurationID = 0

    var selectedDeviceID: String? {
        didSet {
            guard oldValue != selectedDeviceID else { return }
            UserDefaults.standard.set(selectedDeviceID, forKey: Keys.device)
            deviceSelectionChanged()
        }
    }

    var selectedResolution: VideoResolution? {
        didSet {
            guard oldValue != selectedResolution, !suppressApply else { return }
            if let selectedResolution {
                UserDefaults.standard.set(selectedResolution.id, forKey: Keys.resolution)
            }
            applyConfiguration()
        }
    }

    @ObservationIgnored let session = AVCaptureSession()
    @ObservationIgnored let frameReceiver = VideoFrameReceiver()
    @ObservationIgnored private let videoOutput = AVCaptureVideoDataOutput()
    @ObservationIgnored private let sessionQueue = DispatchQueue(label: "SimpleBodyTracker.camera.session")
    @ObservationIgnored private let videoQueue = DispatchQueue(label: "SimpleBodyTracker.camera.frames", qos: .userInteractive)
    @ObservationIgnored private var observers: [NSObjectProtocol] = []
    @ObservationIgnored private var suppressApply = false
    @ObservationIgnored private var started = false

    private enum Keys {
        static let device = "camera.deviceID"
        static let resolution = "camera.resolution"
    }

    init() {
        let center = NotificationCenter.default
        for name in [AVCaptureDevice.wasConnectedNotification, AVCaptureDevice.wasDisconnectedNotification] {
            observers.append(center.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.refreshDevices() }
            })
        }
        observers.append(center.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: .main) { [weak self] note in
            let message = (note.userInfo?[AVCaptureSessionErrorKey] as? Error)?.localizedDescription ?? "Unknown capture error"
            MainActor.assumeIsolated { self?.lastError = message }
        })
    }

    /// Requests camera permission if needed and starts capturing.
    func start() async {
        guard !started else { return }
        if AVCaptureDevice.authorizationStatus(for: .video) == .notDetermined {
            _ = await AVCaptureDevice.requestAccess(for: .video)
        }
        authorization = AVCaptureDevice.authorizationStatus(for: .video)
        guard authorization == .authorized else { return }
        started = true
        refreshDevices()
    }

    func refreshDevices() {
        devices = Self.discoverDevices()
        if let current = selectedDeviceID, devices.contains(where: { $0.id == current }) {
            return
        }
        let saved = UserDefaults.standard.string(forKey: Keys.device)
        if let saved, devices.contains(where: { $0.id == saved }) {
            selectedDeviceID = saved
        } else if let systemDefault = AVCaptureDevice.default(for: .video)?.uniqueID,
                  devices.contains(where: { $0.id == systemDefault }) {
            selectedDeviceID = systemDefault
        } else {
            selectedDeviceID = devices.first?.id
        }
    }

    // MARK: - Configuration

    private func deviceSelectionChanged() {
        guard let id = selectedDeviceID else {
            resolutions = []
            return
        }
        suppressApply = true
        resolutions = Self.supportedResolutions(deviceID: id)
        let saved = UserDefaults.standard.string(forKey: Keys.resolution).flatMap(VideoResolution.init(id:))
        selectedResolution = Self.defaultResolution(from: resolutions, saved: saved)
        suppressApply = false
        applyConfiguration()
    }

    private func applyConfiguration() {
        guard started, authorization == .authorized, let deviceID = selectedDeviceID else { return }
        let resolution = selectedResolution
        let session = self.session
        let output = self.videoOutput
        let receiver = self.frameReceiver
        let videoQueue = self.videoQueue
        sessionQueue.async {
            let result = CameraManager.configure(
                session: session, deviceID: deviceID, resolution: resolution,
                output: output, receiver: receiver, videoQueue: videoQueue
            )
            Task { @MainActor [weak self] in
                self?.configurationFinished(result)
            }
        }
    }

    private func configurationFinished(_ result: ConfigurationResult) {
        activeResolution = result.resolution
        lastError = result.error
        configurationID += 1
    }

    private struct ConfigurationResult: Sendable {
        var resolution: VideoResolution?
        var error: String?
    }

    nonisolated private static func configure(
        session: AVCaptureSession,
        deviceID: String,
        resolution: VideoResolution?,
        output: AVCaptureVideoDataOutput,
        receiver: VideoFrameReceiver,
        videoQueue: DispatchQueue
    ) -> ConfigurationResult {
        guard let device = AVCaptureDevice(uniqueID: deviceID) else {
            return ConfigurationResult(error: "The selected camera is no longer available.")
        }

        session.beginConfiguration()
        for input in session.inputs {
            session.removeInput(input)
        }
        do {
            let input = try AVCaptureDeviceInput(device: device)
            guard session.canAddInput(input) else {
                session.commitConfiguration()
                return ConfigurationResult(error: "Cannot use \(device.localizedName) with the capture session.")
            }
            session.addInput(input)
        } catch {
            session.commitConfiguration()
            return ConfigurationResult(error: "Cannot open \(device.localizedName): \(error.localizedDescription)")
        }

        if !session.outputs.contains(output) {
            output.alwaysDiscardsLateVideoFrames = true
            output.setSampleBufferDelegate(receiver, queue: videoQueue)
            if session.canAddOutput(output) {
                session.addOutput(output)
            }
        }

        var configurationError: String?
        if let resolution, let format = bestFormat(for: device, resolution: resolution) {
            do {
                try device.lockForConfiguration()
                device.activeFormat = format
                if let fastest = format.videoSupportedFrameRateRanges.max(by: { $0.maxFrameRate < $1.maxFrameRate }) {
                    device.activeVideoMinFrameDuration = fastest.minFrameDuration
                }
                device.unlockForConfiguration()
            } catch {
                configurationError = "Could not set the camera format: \(error.localizedDescription)"
            }
        }

        let activeDimensions = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
        let delivered = resolution ?? VideoResolution(width: Int(activeDimensions.width), height: Int(activeDimensions.height))

        // macOS can scale in the video output, which guarantees the requested frame size.
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: delivered.width,
            kCVPixelBufferHeightKey as String: delivered.height,
        ]
        session.commitConfiguration()

        if !session.isRunning {
            session.startRunning()
        }
        return ConfigurationResult(resolution: delivered, error: configurationError)
    }

    // MARK: - Discovery helpers

    nonisolated static func discoverDevices() -> [CameraDevice] {
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera, .external, .continuityCamera, .deskViewCamera],
            mediaType: .video,
            position: .unspecified
        )
        var seen = Set<String>()
        return discovery.devices.compactMap { device in
            guard seen.insert(device.uniqueID).inserted else { return nil }
            return CameraDevice(id: device.uniqueID, name: device.localizedName)
        }
    }

    nonisolated static func supportedResolutions(deviceID: String) -> [VideoResolution] {
        guard let device = AVCaptureDevice(uniqueID: deviceID) else { return [] }
        let all = device.formats.map { format -> VideoResolution in
            let dimensions = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            return VideoResolution(width: Int(dimensions.width), height: Int(dimensions.height))
        }
        return Set(all).sorted(by: >)
    }

    /// Picks the saved resolution if available, else 1920×1080, else the largest 16:9 resolution
    /// below it, else the largest resolution below it, else the smallest available.
    nonisolated static func defaultResolution(from resolutions: [VideoResolution], saved: VideoResolution?) -> VideoResolution? {
        if let saved, resolutions.contains(saved) { return saved }
        if resolutions.contains(.preferred) { return .preferred }
        let descending = resolutions.sorted(by: >)
        let smaller = descending.filter { $0.pixelCount <= VideoResolution.preferred.pixelCount }
        if let widescreen = smaller.first(where: { abs($0.aspectRatio - 16.0 / 9.0) < 0.02 }) {
            return widescreen
        }
        return smaller.first ?? descending.last
    }

    nonisolated private static func bestFormat(for device: AVCaptureDevice, resolution: VideoResolution) -> AVCaptureDevice.Format? {
        device.formats
            .filter { format in
                let d = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
                return Int(d.width) == resolution.width && Int(d.height) == resolution.height
            }
            .max { lhs, rhs in
                let l = lhs.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0
                let r = rhs.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0
                return l < r
            }
    }
}
