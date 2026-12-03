import Foundation

/// A downloadable Ultralytics YOLO pose checkpoint (PyTorch `.pt` weights).
struct ModelSpec: Identifiable, Hashable, Codable, Sendable {
    /// File stem, e.g. `yolo26n-pose`. Also used as the installed model ID.
    let name: String
    /// Display family, e.g. `YOLO26`, `YOLO11`, `YOLOv8`.
    let family: String
    /// Numeric generation used for sorting (26, 11, 8, ...).
    let generation: Int
    /// Size letter: n, s, m, l or x.
    let size: String
    let url: URL
    let releaseTag: String

    var id: String { name }

    var displayName: String {
        "\(family)\(size)-pose"
    }

    var sizeLabel: String {
        switch size {
        case "n": return "Nano"
        case "s": return "Small"
        case "m": return "Medium"
        case "l": return "Large"
        case "x": return "Extra Large"
        default: return size
        }
    }

    var sizeOrder: Int {
        ["n", "s", "m", "l", "x"].firstIndex(of: size) ?? 99
    }

    /// Parses Ultralytics asset names such as `yolo26n-pose.pt`, `yolo11x-pose.pt`, `yolov8s-pose.pt`.
    init?(assetName: String, url: URL, releaseTag: String) {
        guard let match = assetName.wholeMatch(of: #/yolo(v?)(\d+)([nsmlx])-pose\.pt/#),
              let generation = Int(match.2)
        else { return nil }
        let prefix = match.1.isEmpty ? "YOLO" : "YOLOv"
        self.name = String(assetName.dropLast(3))
        self.family = "\(prefix)\(generation)"
        self.generation = generation
        self.size = String(match.3)
        self.url = url
        self.releaseTag = releaseTag
    }

    static func ultralytics(_ assetName: String, tag: String) -> ModelSpec {
        let url = URL(string: "https://github.com/ultralytics/assets/releases/download/\(tag)/\(assetName)")!
        return ModelSpec(assetName: assetName, url: url, releaseTag: tag)!
    }

    /// Known-good models shipped with the app. The catalog is refreshed from GitHub at launch,
    /// so newer generations appear automatically once Ultralytics publishes them.
    static let builtIn: [ModelSpec] =
        ["n", "s", "m", "l", "x"].map { ultralytics("yolo26\($0)-pose.pt", tag: "v8.4.0") }
        + ["n", "s", "m", "l", "x"].map { ultralytics("yolo11\($0)-pose.pt", tag: "v8.3.0") }

    static func sorted(_ specs: [ModelSpec]) -> [ModelSpec] {
        specs.sorted {
            if $0.generation != $1.generation { return $0.generation > $1.generation }
            if $0.family != $1.family { return $0.family < $1.family }
            return $0.sizeOrder < $1.sizeOrder
        }
    }
}

/// Metadata stored next to an installed model (`info.json`).
struct InstalledModelInfo: Codable, Hashable, Sendable {
    var displayName: String
    var source: String
    var installedAt: Date
}

/// A model on disk under `~/Library/Application Support/SimpleBodyTracker/Models/<id>/`.
struct InstalledModel: Identifiable, Hashable, Sendable {
    let id: String
    let directory: URL
    var info: InstalledModelInfo

    var displayName: String { info.displayName }
    var compiledURL: URL { directory.appendingPathComponent("model.mlmodelc", isDirectory: true) }
    var packageURL: URL { directory.appendingPathComponent("model.mlpackage", isDirectory: true) }
    var legacyModelURL: URL { directory.appendingPathComponent("model.mlmodel") }
    var infoURL: URL { directory.appendingPathComponent("info.json") }

    /// The uncompiled Core ML source, if any.
    var sourceURL: URL? {
        let fm = FileManager.default
        if fm.itemExists(at: packageURL) { return packageURL }
        if fm.itemExists(at: legacyModelURL) { return legacyModelURL }
        return nil
    }
}
