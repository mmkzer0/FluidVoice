// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "NemotronUnifiedBench",
    platforms: [
        .macOS(.v15),
    ],
    products: [
        .executable(name: "nemotron-unified-bench", targets: ["NemotronUnifiedBench"]),
    ],
    dependencies: [
        .package(
            url: "https://github.com/FluidInference/FluidAudio.git",
            revision: "7c22cc6131a618302283e6c13f92e7d66e432ddc"
        ),
    ],
    targets: [
        .executableTarget(
            name: "NemotronUnifiedBench",
            dependencies: [
                .product(name: "FluidAudio", package: "FluidAudio"),
            ],
            path: "Sources/NemotronUnifiedBench"
        ),
    ]
)
