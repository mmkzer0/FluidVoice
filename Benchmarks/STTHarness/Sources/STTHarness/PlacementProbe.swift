@preconcurrency import CoreML
import Foundation

public struct ComponentPlacementReport: Codable, Sendable {
    public let backend: String
    public let component: String
    public let requestedComputeUnits: String
    public let structureKind: String
    public let totalOperations: Int
    public let aneOperations: Int
    public let gpuOperations: Int
    public let cpuOperations: Int
    public let aneCostShare: Double
    public let gpuCostShare: Double
    public let cpuCostShare: Double
}

public struct PlacementSuiteReport: Codable, Sendable {
    public let generatedAt: String
    public let components: [ComponentPlacementReport]
}

private struct PlacementTarget {
    let backend: String
    let component: String
    let url: URL
    let computeUnits: MLComputeUnits
    let computeUnitsLabel: String
}

public enum PlacementProbe {
    public static func run(
        modelsRoot: URL,
        cachesRoot: URL,
        proPreprocessorURL: URL?
    ) async throws -> PlacementSuiteReport {
        var targets: [PlacementTarget] = []

        // Cohere Transcribe 2 Nano CoreML
        let nanoDir = modelsRoot.appendingPathComponent("cohere-asr-v2-nano-coreml", isDirectory: true)
        for name in [
            "CohereSubsampler.mlmodelc",
            "CohereEncoder1.mlmodelc",
            "CohereEncoder2.mlmodelc",
            "CohereEncoder3.mlmodelc",
            "CohereEncoder4.mlmodelc",
            "CohereCrossKV.mlmodelc",
            "CohereDecoderVerify.mlmodelc",
            "CohereTimingHeads.mlmodelc",
        ] {
            let url = nanoDir.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: url.path) {
                targets.append(
                    PlacementTarget(
                        backend: "cohere-nano-coreml",
                        component: name,
                        url: url,
                        computeUnits: .cpuAndNeuralEngine,
                        computeUnitsLabel: "cpuAndNeuralEngine"
                    )
                )
            }
        }

        // Fluid Speech Pro CoreML
        let proDir = modelsRoot.appendingPathComponent("fluid-parakeet-pro-coreml", isDirectory: true)
        let proSpecs: [(String, MLComputeUnits, String)] = [
            ("Encoder.mlmodelc", .cpuAndNeuralEngine, "cpuAndNeuralEngine"),
            ("Decoder.mlmodelc", .cpuOnly, "cpuOnly"),
            ("JointDecision.mlmodelc", .cpuOnly, "cpuOnly"),
            ("Preprocessor.mlmodelc", .cpuOnly, "cpuOnly"),
        ]
        for (name, units, label) in proSpecs {
            let url: URL
            if name == "Preprocessor.mlmodelc", let override = proPreprocessorURL,
               FileManager.default.fileExists(atPath: override.path)
            {
                url = override
            } else {
                url = proDir.appendingPathComponent(name)
            }
            if FileManager.default.fileExists(atPath: url.path) {
                targets.append(
                    PlacementTarget(
                        backend: "fluid-speech-pro",
                        component: url.lastPathComponent,
                        url: url,
                        computeUnits: units,
                        computeUnitsLabel: label
                    )
                )
            }
        }

        // Nemotron 3.5 Streaming 320ms CoreML
        let nemo35Dir = cachesRoot.appendingPathComponent("nemotron-3.5-asr-streaming320-int8-CoreML", isDirectory: true)
        let nemo35Specs: [(String, MLComputeUnits, String)] = [
            ("encoder.mlpackage", .cpuAndNeuralEngine, "cpuAndNeuralEngine"),
            ("decoder.mlpackage", .cpuOnly, "cpuOnly"),
            ("joint_decision.mlpackage", .cpuOnly, "cpuOnly"),
            ("preprocessor.mlpackage", .cpuOnly, "cpuOnly"),
        ]
        for (name, units, label) in nemo35Specs {
            let url = nemo35Dir.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: url.path) {
                targets.append(
                    PlacementTarget(
                        backend: "nemotron-3.5-streaming320",
                        component: name,
                        url: url,
                        computeUnits: units,
                        computeUnitsLabel: label
                    )
                )
            }
        }

        // Nemotron Labs Unified 0.6B CoreML
        let nemoUnifiedDir = cachesRoot
            .appendingPathComponent("nemotron-labs-unified-asr-0.6b-coreml/coreml", isDirectory: true)
        let nemoUnifiedSpecs: [(String, MLComputeUnits, String)] = [
            ("nemotron_unified_encoder_streaming_70_2_5_int8.mlmodelc", .cpuAndNeuralEngine, "cpuAndNeuralEngine"),
            ("nemotron_unified_encoder_streaming_70_7_7_int8.mlmodelc", .cpuAndNeuralEngine, "cpuAndNeuralEngine"),
            ("nemotron_unified_encoder_int8.mlmodelc", .cpuAndNeuralEngine, "cpuAndNeuralEngine"),
            ("nemotron_unified_decoder.mlmodelc", .cpuOnly, "cpuOnly"),
            ("nemotron_unified_joint_decision_single_step.mlmodelc", .cpuOnly, "cpuOnly"),
        ]
        for (name, units, label) in nemoUnifiedSpecs {
            let url = nemoUnifiedDir.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: url.path) {
                targets.append(
                    PlacementTarget(
                        backend: "nemotron-unified-0.6b",
                        component: name,
                        url: url,
                        computeUnits: units,
                        computeUnitsLabel: label
                    )
                )
            }
        }

        var reports: [ComponentPlacementReport] = []
        for target in targets {
            let report = try await self.inspect(target: target)
            reports.append(report)
        }

        let iso = ISO8601DateFormatter().string(from: Date())
        return PlacementSuiteReport(generatedAt: iso, components: reports)
    }

    private static func inspect(target: PlacementTarget) async throws -> ComponentPlacementReport {
        var compiledURL = target.url
        var cleanupURL: URL?
        if target.url.pathExtension == "mlpackage" || target.url.pathExtension == "mlmodel" {
            compiledURL = try await MLModel.compileModel(at: target.url)
            cleanupURL = compiledURL
        }
        defer {
            if let cleanupURL {
                try? FileManager.default.removeItem(at: cleanupURL)
            }
        }

        let config = MLModelConfiguration()
        config.computeUnits = target.computeUnits

        let plan = try await MLComputePlan.load(contentsOf: compiledURL, configuration: config)

        var totalOps = 0
        var aneOps = 0
        var gpuOps = 0
        var cpuOps = 0
        var aneCost = 0.0
        var gpuCost = 0.0
        var cpuCost = 0.0
        let structureKind: String

        func tally(device: MLComputeDevice?, costWeight: Double) {
            totalOps += 1
            switch device {
            case .neuralEngine:
                aneOps += 1
                aneCost += costWeight
            case .gpu:
                gpuOps += 1
                gpuCost += costWeight
            case .cpu, .none:
                cpuOps += 1
                cpuCost += costWeight
            @unknown default:
                cpuOps += 1
                cpuCost += costWeight
            }
        }

        switch plan.modelStructure {
        case .program(let program):
            structureKind = "mlprogram"
            for (_, function) in program.functions {
                for op in function.block.operations {
                    let device = plan.deviceUsage(for: op)?.preferred
                    let weight = plan.estimatedCost(of: op)?.weight ?? 0.0
                    tally(device: device, costWeight: weight)
                }
            }
        case .neuralNetwork(let network):
            structureKind = "neuralNetwork"
            for layer in network.layers {
                let device = plan.deviceUsage(for: layer)?.preferred
                tally(device: device, costWeight: 0.0)
            }
        case .pipeline:
            structureKind = "pipeline"
        case .unsupported:
            structureKind = "unsupported"
        @unknown default:
            structureKind = "unknown"
        }

        let totalCost = aneCost + gpuCost + cpuCost
        let denom = totalCost > 0 ? totalCost : Double(max(1, totalOps))
        let aneShare = totalCost > 0 ? aneCost / denom : Double(aneOps) / denom
        let gpuShare = totalCost > 0 ? gpuCost / denom : Double(gpuOps) / denom
        let cpuShare = totalCost > 0 ? cpuCost / denom : Double(cpuOps) / denom

        return ComponentPlacementReport(
            backend: target.backend,
            component: target.component,
            requestedComputeUnits: target.computeUnitsLabel,
            structureKind: structureKind,
            totalOperations: totalOps,
            aneOperations: aneOps,
            gpuOperations: gpuOps,
            cpuOperations: cpuOps,
            aneCostShare: aneShare,
            gpuCostShare: gpuShare,
            cpuCostShare: cpuShare
        )
    }
}
