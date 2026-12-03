import Foundation
import os

let appLog = Logger(subsystem: "com.spatialworkshops.SimpleBodyTracker", category: "app")

/// Locations of the files the app manages, all under
/// `~/Library/Application Support/SimpleBodyTracker`.
enum AppPaths {
    static let root: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return ensure(base.appendingPathComponent("SimpleBodyTracker", isDirectory: true))
    }()

    /// Installed models: `Models/<model-id>/model.mlpackage` + `model.mlmodelc` + `info.json`.
    static var models: URL { ensure(root.appendingPathComponent("Models", isDirectory: true)) }

    /// Cached PyTorch weights (`.pt`) downloaded from Ultralytics.
    static var downloads: URL { ensure(root.appendingPathComponent("Downloads", isDirectory: true)) }

    /// Scratch space used while converting / importing models.
    static var staging: URL { ensure(root.appendingPathComponent("Staging", isDirectory: true)) }

    /// Private Python virtual environment used to convert `.pt` weights to Core ML.
    static var python: URL { ensure(root.appendingPathComponent("Python", isDirectory: true)) }

    /// Cached model catalog fetched from GitHub.
    static var catalogCache: URL { root.appendingPathComponent("catalog.json") }

    @discardableResult
    static func ensure(_ url: URL) -> URL {
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
}

extension FileManager {
    func itemExists(at url: URL) -> Bool {
        fileExists(atPath: url.path)
    }

    func removeItemIfExists(at url: URL) throws {
        if fileExists(atPath: url.path) {
            try removeItem(at: url)
        }
    }
}
