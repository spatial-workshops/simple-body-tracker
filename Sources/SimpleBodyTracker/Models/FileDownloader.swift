import Foundation

enum FileDownloaderError: LocalizedError {
    case httpStatus(Int, URL)
    case noFile

    var errorDescription: String? {
        switch self {
        case let .httpStatus(status, url): return "Download failed with HTTP \(status): \(url.absoluteString)"
        case .noFile: return "The download finished without a file."
        }
    }
}

/// Downloads a single file with progress reporting.
final class FileDownloader: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private let destination: URL
    private let progress: @Sendable (Double) -> Void
    private let lock = NSLock()
    private var continuation: CheckedContinuation<URL, Error>?
    private var moveError: Error?

    private init(destination: URL, progress: @escaping @Sendable (Double) -> Void) {
        self.destination = destination
        self.progress = progress
    }

    /// Downloads `url` to `destination` (replacing it), reporting progress in 0...1.
    static func download(from url: URL, to destination: URL, progress: @escaping @Sendable (Double) -> Void) async throws {
        let downloader = FileDownloader(destination: destination, progress: progress)
        try await downloader.start(url)
    }

    private func start(_ url: URL) async throws {
        let session = URLSession(configuration: .default, delegate: self, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        let task = session.downloadTask(with: url)
        _ = try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<URL, Error>) in
                lock.withLock { self.continuation = continuation }
                task.resume()
            }
        } onCancel: {
            task.cancel()
        }
    }

    func urlSession(
        _ session: URLSession, downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64, totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
    ) {
        guard totalBytesExpectedToWrite > 0 else { return }
        progress(Double(totalBytesWritten) / Double(totalBytesExpectedToWrite))
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        // The temporary file is deleted when this method returns, so move it now.
        do {
            if let http = downloadTask.response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                throw FileDownloaderError.httpStatus(http.statusCode, downloadTask.originalRequest?.url ?? destination)
            }
            let fm = FileManager.default
            try fm.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.removeItemIfExists(at: destination)
            try fm.moveItem(at: location, to: destination)
        } catch {
            lock.withLock { moveError = error }
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let (continuation, moveError) = lock.withLock { () -> (CheckedContinuation<URL, Error>?, Error?) in
            defer { self.continuation = nil }
            return (self.continuation, self.moveError)
        }
        if let error = error ?? moveError {
            continuation?.resume(throwing: error)
        } else if FileManager.default.itemExists(at: destination) {
            continuation?.resume(returning: destination)
        } else {
            continuation?.resume(throwing: FileDownloaderError.noFile)
        }
    }
}
