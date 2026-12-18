// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "STTHarness",
    platforms: [
        .macOS(.v15),
    ],
    products: [
        .executable(name: "stt-harness", targets: ["STTHarness"]),
    ],
    dependencies: [
        .package(
            url: "https://github.com/altic-dev/FluidAudio.git",
            revision: "36b301ce3cb0052079e0d7c4f809713d4e7eb956"
        ),
    ],
    targets: [
        .executableTarget(
            name: "STTHarness",
            dependencies: [
                .product(name: "FluidAudio", package: "FluidAudio"),
            ],
            path: "Sources/STTHarness"
        ),
        .testTarget(
            name: "STTHarnessTests",
            dependencies: ["STTHarness"],
            path: "Tests/STTHarnessTests"
        ),
    ]
)
