import Foundation

enum PythonEnvironmentError: LocalizedError {
    case pythonNotFound
    case exportScriptMissing
    case exportProducedNothing

    var errorDescription: String? {
        switch self {
        case .pythonNotFound:
            return """
            No compatible Python (3.10–3.13) was found. Install one (e.g. `brew install python@3.12` or \
            `brew install uv`), or set the interpreter path in the Model Manager.
            """
        case .exportScriptMissing:
            return "export_model.py was not found in the app bundle. Build the app with scripts/build.sh."
        case .exportProducedNothing:
            return "The export finished but no .mlpackage was produced."
        }
    }
}

/// A private Python virtual environment with Ultralytics + coremltools, used to convert
/// PyTorch `.pt` checkpoints into Core ML `.mlpackage` models.
///
/// Lives in `~/Library/Application Support/SimpleBodyTracker/Python/venv` and is shared with
/// `scripts/export_models.sh`.
actor PythonEnvironment {
    static let requirements = ["ultralytics>=8.4.0", "coremltools>=9.0", "numpy<=2.3.5"]
    static let pythonPathDefaultsKey = "python.interpreterPath"
    private static let supportedMinors = 10...13

    private var verified = false

    var venvDirectory: URL { AppPaths.python.appendingPathComponent("venv", isDirectory: true) }
    var venvPython: URL { venvDirectory.appendingPathComponent("bin/python") }

    /// Deletes the virtual environment so it is rebuilt on next use.
    func reset() throws {
        verified = false
        try FileManager.default.removeItemIfExists(at: venvDirectory)
    }

    /// Creates the environment if needed and returns the path of its Python interpreter.
    func ensureReady(log: @escaping @Sendable (String) -> Void) async throws -> URL {
        let fm = FileManager.default
        if verified, fm.itemExists(at: venvPython) {
            return venvPython
        }
        if fm.itemExists(at: venvPython) {
            let status = try? await ProcessRunner.run(venvPython, ["-c", "import ultralytics, coremltools"])
            if status == 0 {
                verified = true
                return venvPython
            }
            log("Existing Python environment is incomplete; rebuilding it.")
        }

        try fm.removeItemIfExists(at: venvDirectory)
        log("Creating Python environment at \(venvDirectory.path)")

        if let python = await findPython(log: log) {
            log("Using \(python.path)")
            try await ProcessRunner.runChecked(python, ["-m", "venv", venvDirectory.path], output: log)
            try await ProcessRunner.runChecked(venvPython, ["-m", "pip", "install", "--upgrade", "pip"], output: log)
            log("Installing \(Self.requirements.joined(separator: ", ")) (includes PyTorch; this can take several minutes)…")
            try await ProcessRunner.runChecked(venvPython, ["-m", "pip", "install"] + Self.requirements, output: log)
        } else if let uv = Self.findExecutable(named: "uv") {
            log("No suitable Python found; using uv (\(uv.path)) to provision Python 3.12.")
            try await ProcessRunner.runChecked(uv, ["venv", "--seed", "--python", "3.12", venvDirectory.path], output: log)
            log("Installing \(Self.requirements.joined(separator: ", ")) (includes PyTorch; this can take several minutes)…")
            try await ProcessRunner.runChecked(
                uv, ["pip", "install", "--python", venvPython.path] + Self.requirements, output: log
            )
        } else {
            throw PythonEnvironmentError.pythonNotFound
        }

        verified = true
        log("Python environment ready.")
        return venvPython
    }

    /// Converts a `.pt` checkpoint into a Core ML package at `output`.
    func export(weights: URL, output: URL, imageSize: Int, log: @escaping @Sendable (String) -> Void) async throws {
        let python = try await ensureReady(log: log)
        guard let script = Self.exportScriptURL() else { throw PythonEnvironmentError.exportScriptMissing }
        try FileManager.default.removeItemIfExists(at: output)
        log("Exporting \(weights.lastPathComponent) to Core ML (imgsz=\(imageSize))…")
        try await ProcessRunner.runChecked(
            python,
            [script.path, weights.path, "--output", output.path, "--imgsz", String(imageSize)],
            currentDirectory: weights.deletingLastPathComponent(),
            output: log
        )
        guard FileManager.default.itemExists(at: output) else { throw PythonEnvironmentError.exportProducedNothing }
    }

    // MARK: - Discovery

    private func findPython(log: @escaping @Sendable (String) -> Void) async -> URL? {
        if let custom = UserDefaults.standard.string(forKey: Self.pythonPathDefaultsKey)?
            .trimmingCharacters(in: .whitespacesAndNewlines), !custom.isEmpty {
            let url = URL(fileURLWithPath: (custom as NSString).expandingTildeInPath)
            if await Self.isSupported(url) { return url }
            log("Configured Python \(custom) is missing or not version 3.10–3.13; searching for another.")
        }

        var candidates: [URL] = []
        let directories = ["/opt/homebrew/bin", "/usr/local/bin", NSHomeDirectory() + "/.pyenv/shims"]
        for minor in [12, 11, 13, 10] {
            for directory in directories {
                candidates.append(URL(fileURLWithPath: "\(directory)/python3.\(minor)"))
            }
            candidates.append(URL(fileURLWithPath: "/Library/Frameworks/Python.framework/Versions/3.\(minor)/bin/python3"))
        }
        for directory in directories {
            candidates.append(URL(fileURLWithPath: "\(directory)/python3"))
        }
        candidates.append(URL(fileURLWithPath: "/usr/bin/python3"))  // Xcode / Command Line Tools

        for candidate in candidates where FileManager.default.isExecutableFile(atPath: candidate.path) {
            if await Self.isSupported(candidate) { return candidate }
        }
        return nil
    }

    private static func isSupported(_ python: URL) async -> Bool {
        guard FileManager.default.isExecutableFile(atPath: python.path) else { return false }
        guard let version = await ProcessRunner.capture(
            python, ["-c", "import sys; print('%d.%d' % sys.version_info[:2])"]
        ) else { return false }
        let parts = version.split(separator: ".").compactMap { Int($0) }
        return parts.count == 2 && parts[0] == 3 && supportedMinors.contains(parts[1])
    }

    static func findExecutable(named name: String) -> URL? {
        for directory in ProcessRunner.searchPaths {
            let url = URL(fileURLWithPath: directory).appendingPathComponent(name)
            if FileManager.default.isExecutableFile(atPath: url.path) { return url }
        }
        return nil
    }

    /// The bundled export script (copied into the .app by scripts/build.sh), falling back to the
    /// repository copy when running from a source checkout (e.g. `swift run`).
    static func exportScriptURL() -> URL? {
        if let bundled = Bundle.main.url(forResource: "export_model", withExtension: "py") {
            return bundled
        }
        let repoCopy = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()  // Models
            .deletingLastPathComponent()  // SimpleBodyTracker
            .deletingLastPathComponent()  // Sources
            .deletingLastPathComponent()  // repo root
            .appendingPathComponent("scripts/export_model.py")
        return FileManager.default.itemExists(at: repoCopy) ? repoCopy : nil
    }
}
