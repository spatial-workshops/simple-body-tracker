import Foundation

enum ProcessRunnerError: LocalizedError {
    case failed(command: String, status: Int32, tail: String)

    var errorDescription: String? {
        switch self {
        case let .failed(command, status, tail):
            var message = "`\(command)` exited with status \(status)."
            if !tail.isEmpty { message += "\n\(tail)" }
            return message
        }
    }
}

/// Runs command-line tools (Python, pip, uv) and streams their output line by line.
enum ProcessRunner {
    static let searchPaths: [String] = [
        "/opt/homebrew/bin",
        "/usr/local/bin",
        NSHomeDirectory() + "/.local/bin",
        NSHomeDirectory() + "/.cargo/bin",
        NSHomeDirectory() + "/.pyenv/shims",
        "/usr/bin", "/bin", "/usr/sbin", "/sbin",
    ]

    static var environment: [String: String] {
        var env = ProcessInfo.processInfo.environment
        let existing = env["PATH"].map { [$0] } ?? []
        env["PATH"] = (searchPaths + existing).joined(separator: ":")
        env["PYTHONUNBUFFERED"] = "1"
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        env["PYTHONNOUSERSITE"] = "1"
        return env
    }

    /// Runs a process to completion and returns its exit status.
    static func run(
        _ executable: URL,
        _ arguments: [String],
        currentDirectory: URL? = nil,
        output: @escaping @Sendable (String) -> Void = { _ in }
    ) async throws -> Int32 {
        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        process.environment = environment
        if let currentDirectory {
            process.currentDirectoryURL = currentDirectory
        }
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        process.standardInput = FileHandle.nullDevice

        let lines = LineBuffer(output)
        let reader = pipe.fileHandleForReading
        reader.readabilityHandler = { handle in
            let data = handle.availableData
            if data.isEmpty {
                handle.readabilityHandler = nil
            } else {
                lines.append(data)
            }
        }

        let box = ProcessBox(process)
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Int32, Error>) in
                process.terminationHandler = { finished in
                    reader.readabilityHandler = nil
                    if let rest = try? reader.readToEnd() {
                        lines.append(rest)
                    }
                    lines.flush()
                    continuation.resume(returning: finished.terminationStatus)
                }
                do {
                    try process.run()
                } catch {
                    process.terminationHandler = nil
                    continuation.resume(throwing: error)
                }
            }
        } onCancel: {
            box.terminate()
        }
    }

    /// Runs a process and throws if it exits with a non-zero status.
    static func runChecked(
        _ executable: URL,
        _ arguments: [String],
        currentDirectory: URL? = nil,
        output: @escaping @Sendable (String) -> Void = { _ in }
    ) async throws {
        let tail = TailBuffer(limit: 15)
        let status = try await run(executable, arguments, currentDirectory: currentDirectory) { line in
            tail.append(line)
            output(line)
        }
        guard status == 0 else {
            let command = ([executable.lastPathComponent] + arguments.prefix(3)).joined(separator: " ")
            throw ProcessRunnerError.failed(command: command, status: status, tail: tail.text)
        }
    }

    /// Captures a command's trimmed output (stdout + stderr), or nil if it failed.
    static func capture(_ executable: URL, _ arguments: [String]) async -> String? {
        let collected = TailBuffer(limit: 200)
        guard let status = try? await run(executable, arguments, output: { collected.append($0) }), status == 0 else {
            return nil
        }
        return collected.text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

private final class ProcessBox: @unchecked Sendable {
    let process: Process
    init(_ process: Process) { self.process = process }
    func terminate() {
        if process.isRunning { process.terminate() }
    }
}

/// Splits streamed bytes into lines (on `\n` or `\r`, so pip progress bars render as lines).
private final class LineBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var pending = Data()
    private let emit: @Sendable (String) -> Void

    init(_ emit: @escaping @Sendable (String) -> Void) {
        self.emit = emit
    }

    func append(_ data: Data) {
        let lines: [String] = lock.withLock {
            pending.append(data)
            var result: [String] = []
            while let index = pending.firstIndex(where: { $0 == 0x0A || $0 == 0x0D }) {
                let lineData = pending[pending.startIndex..<index]
                pending.removeSubrange(pending.startIndex...index)
                if let line = String(data: lineData, encoding: .utf8), !line.isEmpty {
                    result.append(line)
                }
            }
            return result
        }
        lines.forEach(emit)
    }

    func flush() {
        let rest: String? = lock.withLock {
            defer { pending.removeAll() }
            return pending.isEmpty ? nil : String(data: pending, encoding: .utf8)
        }
        if let rest, !rest.isEmpty { emit(rest) }
    }
}

final class TailBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var lines: [String] = []
    private let limit: Int

    init(limit: Int) { self.limit = limit }

    func append(_ line: String) {
        lock.withLock {
            lines.append(line)
            if lines.count > limit { lines.removeFirst(lines.count - limit) }
        }
    }

    var text: String {
        lock.withLock { lines.joined(separator: "\n") }
    }
}
