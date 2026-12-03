// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "SimpleBodyTracker",
    platforms: [
        .macOS(.v15)
    ],
    targets: [
        .executableTarget(
            name: "SimpleBodyTracker",
            path: "Sources/SimpleBodyTracker"
        )
    ],
    swiftLanguageModes: [.v5]
)
