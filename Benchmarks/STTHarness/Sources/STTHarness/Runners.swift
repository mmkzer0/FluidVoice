import AVFoundation
@preconcurrency import CoreML
import FluidAudio
import Foundation

public enum BackendKind: String, CaseIterable, Sendable {
    case cohere2BMetalQ4B16 = "cohere-2b-metal-q4b16"
    case cohere2BMetalQ8 = "cohere-2b-metal-q8"
    case cohereNanoCoreML = "cohere-nano-coreml"
    case cohereNanoMetalQ8 = "cohere-nano-metal-q8"
    case fluidSpeechPro = "fluid-speech-pro"
    case nemotron35Streaming320 = "nemotron-3.5-streaming320"
    case nemotronUnified560Opt = "nemotron-unified-560ms-opt"
    case nemotronUnified1120Opt = "nemotron-unified-1120ms-opt"

    public var acceleratorDescription: String {
        switch self {
        case .cohere2BMetalQ4B16: return "GPU (Metal 4, Q4B16 encoder / Q8 decoder)"
        case .cohere2BMetalQ8: return "GPU (Metal 4, Q8 encoder / Q8 decoder)"
        case .cohereNanoCoreML: return "ANE/CoreML (Cohere Nano INT8/pal6)"
        case .cohereNanoMetalQ8: return "GPU (Metal 4, Nano Q8/Q8)"
        case .fluidSpeechPro: return "ANE/CoreML (Fluid Speech Pro INT8, CPU preprocessor)"
        case .nemotron35Streaming320: return "ANE/CoreML (Nemotron 3.5 Streaming 320ms INT8)"
        case .nemotronUnified560Opt: return "ANE/CoreML (Nemotron Unified 0.6B 560ms INT8, vDSP+reused buffers)"
        case .nemotronUnified1120Opt: return "ANE/CoreML (Nemotron Unified 0.6B 1120ms INT8, vDSP+reused buffers)"
        }
    }

    public var supportsCleanMode: Bool {
        switch self {
        case .cohere2BMetalQ4B16, .cohere2BMetalQ8, .cohereNanoCoreML, .cohereNanoMetalQ8:
            return true
        case .fluidSpeechPro, .nemotron35Streaming320, .nemotronUnified560Opt, .nemotronUnified1120Opt:
            return false
        }
    }

    public var supportsWordTimings: Bool {
        self.supportsCleanMode
    }

    public var supportsStreaming: Bool {
        switch self {
        case .cohere2BMetalQ4B16, .cohere2BMetalQ8, .cohereNanoCoreML, .cohereNanoMetalQ8, .nemotron35Streaming320, .nemotronUnified560Opt, .nemotronUnified1120Opt:
            return true
        case .fluidSpeechPro:
            return false
        }
    }
}

public struct InferenceOutput: Sendable {
    public let text: String
    public let wallSeconds: Double
    public let encoderSeconds: Double?
    public let decoderSeconds: Double?
    public let timingHeadsSeconds: Double?
    public let decoderSteps: Int?
    public let cappedWindows: Int
    public let untimedWindows: Int
    public let words: [TimedWordSample]
}

public struct StreamingMeasurement: Codable, Sendable {
    public let clipID: String
    public let audioSeconds: Double
    public let chunkMs: Int
    public let firstPartialLatencyMs: Double?
    public let meanChunkComputeMs: Double
    public let p95ChunkComputeMs: Double
    public let finalizationLatencyMs: Double
    public let totalComputeMs: Double
    public let finalText: String
}

public protocol BenchmarkRunner: Sendable {
    var kind: BackendKind { get }
    var modelDirectory: URL { get }
    func loadCold() async throws -> Double
    func transcribeOffline(
        samples: [Float],
        language: String,
        transcriptMode: CohereV2TranscriptMode,
        timed: Bool
    ) async throws -> InferenceOutput
    func transcribeStreaming(
        clipID: String,
        samples: [Float],
        language: String,
        transcriptMode: CohereV2TranscriptMode
    ) async throws -> StreamingMeasurement?
    func unload() async
}

// MARK: - Cohere V2 Runner (Metal 4 & CoreML)

public final class CohereV2BenchmarkRunner: BenchmarkRunner, @unchecked Sendable {
    public let kind: BackendKind
    public let modelDirectory: URL
    private let engine: CohereV2Engine
    private let manager = CohereV2AsrManager()

    public init(kind: BackendKind, modelDirectory: URL, engine: CohereV2Engine) {
        self.kind = kind
        self.modelDirectory = modelDirectory
        self.engine = engine
    }

    public func loadCold() async throws -> Double {
        let start = CFAbsoluteTimeGetCurrent()
        try await self.manager.loadModels(from: self.modelDirectory, engine: self.engine, timing: true)
        return (CFAbsoluteTimeGetCurrent() - start) * 1000.0
    }

    public func transcribeOffline(
        samples: [Float],
        language: String,
        transcriptMode: CohereV2TranscriptMode,
        timed: Bool
    ) async throws -> InferenceOutput {
        let start = CFAbsoluteTimeGetCurrent()
        if !timed, let limit = await self.manager.manifest?.windowSamples, samples.count <= limit {
            let win = try await self.manager.transcribeWindow(
                samples: samples,
                language: language,
                mode: transcriptMode,
                timed: false
            )
            let elapsed = CFAbsoluteTimeGetCurrent() - start
            return InferenceOutput(
                text: win.text,
                wallSeconds: elapsed,
                encoderSeconds: win.timings.encoder,
                decoderSeconds: win.timings.decoder,
                timingHeadsSeconds: win.timings.timingHeads,
                decoderSteps: win.timings.decoderSteps,
                cappedWindows: win.capped ? 1 : 0,
                untimedWindows: 0,
                words: []
            )
        }
        let result = try await self.manager.transcribe(
            audioSamples: samples,
            language: language,
            mode: transcriptMode
        )
        let elapsed = CFAbsoluteTimeGetCurrent() - start
        let enc = result.windows.reduce(0.0) { $0 + $1.timings.encoder }
        let dec = result.windows.reduce(0.0) { $0 + $1.timings.decoder }
        let heads = result.windows.reduce(0.0) { $0 + $1.timings.timingHeads }
        let steps = result.windows.reduce(0) { $0 + $1.timings.decoderSteps }
        let words = result.words.map { TimedWordSample(text: $0.text, start: $0.start, end: $0.end) }
        return InferenceOutput(
            text: result.text,
            wallSeconds: elapsed,
            encoderSeconds: enc,
            decoderSeconds: dec,
            timingHeadsSeconds: heads,
            decoderSteps: steps,
            cappedWindows: result.cappedWindows,
            untimedWindows: result.untimedWindows,
            words: words
        )
    }

    public func transcribeStreaming(
        clipID: String,
        samples: [Float],
        language: String,
        transcriptMode: CohereV2TranscriptMode
    ) async throws -> StreamingMeasurement? {
        let chunkMs = 450
        let chunkSamples = (16_000 * chunkMs) / 1000
        try await self.manager.startStream(
            language: language,
            mode: transcriptMode,
            partialIntervalSeconds: 0.45
        )
        var chunkTimesMs: [Double] = []
        var firstPartialMs: Double?
        var offset = 0
        while offset < samples.count {
            let end = min(offset + chunkSamples, samples.count)
            let slice = Array(samples[offset..<end])
            let t0 = CFAbsoluteTimeGetCurrent()
            let partial = try await self.manager.appendStream(slice)
            let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            chunkTimesMs.append(dtMs)
            if firstPartialMs == nil, let partial, !partial.text.isEmpty {
                firstPartialMs = dtMs
            }
            offset = end
        }
        let tFin = CFAbsoluteTimeGetCurrent()
        let finalResult = try await self.manager.finishStream(appending: [], timed: false)
        let finishMs = (CFAbsoluteTimeGetCurrent() - tFin) * 1000.0
        let totalCompute = chunkTimesMs.reduce(0, +) + finishMs
        let meanChunk = chunkTimesMs.isEmpty ? 0 : chunkTimesMs.reduce(0, +) / Double(chunkTimesMs.count)
        return StreamingMeasurement(
            clipID: clipID,
            audioSeconds: Double(samples.count) / 16_000.0,
            chunkMs: chunkMs,
            firstPartialLatencyMs: firstPartialMs,
            meanChunkComputeMs: meanChunk,
            p95ChunkComputeMs: TextMetrics.percentile(chunkTimesMs, p: 0.95),
            finalizationLatencyMs: finishMs,
            totalComputeMs: totalCompute,
            finalText: finalResult.text
        )
    }

    public func unload() async {
        await self.manager.cancelStream()
        await self.manager.unload()
    }
}

// MARK: - Fluid Speech Pro Runner (Parakeet TDT INT8 CoreML / ANE)

public final class FluidSpeechProBenchmarkRunner: BenchmarkRunner, @unchecked Sendable {
    public let kind: BackendKind = .fluidSpeechPro
    public let modelDirectory: URL
    private let preprocessorPackageURL: URL?
    private let manager = AsrManager(config: ASRConfig.default)

    public init(modelDirectory: URL, preprocessorPackageURL: URL?) {
        self.modelDirectory = modelDirectory
        self.preprocessorPackageURL = preprocessorPackageURL
    }

    public func loadCold() async throws -> Double {
        let start = CFAbsoluteTimeGetCurrent()
        let baseModels = try await AsrModels.loadLocalOnly(from: self.modelDirectory, version: .fluidParakeetPro)
        let models: AsrModels
        if let pkgURL = self.preprocessorPackageURL, FileManager.default.fileExists(atPath: pkgURL.path) {
            let compiledURL = try await MLModel.compileModel(at: pkgURL)
            let config = MLModelConfiguration()
            config.computeUnits = .cpuOnly
            let preprocessor = try await MLModel.load(contentsOf: compiledURL, configuration: config)
            models = AsrModels(
                encoder: baseModels.encoder,
                preprocessor: preprocessor,
                decoder: baseModels.decoder,
                joint: baseModels.joint,
                configuration: baseModels.configuration,
                vocabulary: baseModels.vocabulary,
                version: baseModels.version,
                splitEncoder: baseModels.splitEncoder
            )
        } else {
            models = baseModels
        }
        try await self.manager.initialize(models: models)
        return (CFAbsoluteTimeGetCurrent() - start) * 1000.0
    }

    public func transcribeOffline(
        samples: [Float],
        language _: String,
        transcriptMode _: CohereV2TranscriptMode,
        timed _: Bool
    ) async throws -> InferenceOutput {
        let start = CFAbsoluteTimeGetCurrent()
        let result = try await self.manager.transcribe(samples, source: .microphone)
        let elapsed = CFAbsoluteTimeGetCurrent() - start
        return InferenceOutput(
            text: result.text,
            wallSeconds: elapsed,
            encoderSeconds: nil,
            decoderSeconds: nil,
            timingHeadsSeconds: nil,
            decoderSteps: nil,
            cappedWindows: 0,
            untimedWindows: 0,
            words: []
        )
    }

    public func transcribeStreaming(
        clipID _: String,
        samples _: [Float],
        language _: String,
        transcriptMode _: CohereV2TranscriptMode
    ) async throws -> StreamingMeasurement? {
        nil
    }

    public func unload() async {
        await self.manager.cleanup()
    }
}

// MARK: - Nemotron 3.5 Streaming 320ms Runner

public final class Nemotron35BenchmarkRunner: BenchmarkRunner, @unchecked Sendable {
    public let kind: BackendKind = .nemotron35Streaming320
    public let modelDirectory: URL
    private let manager: NemotronStreamingAsrManager

    public init(modelDirectory: URL) {
        self.modelDirectory = modelDirectory
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        config.allowLowPrecisionAccumulationOnGPU = true
        self.manager = NemotronStreamingAsrManager(configuration: config)
    }

    public func loadCold() async throws -> Double {
        let start = CFAbsoluteTimeGetCurrent()
        try await self.manager.loadModels(modelDir: self.modelDirectory)
        return (CFAbsoluteTimeGetCurrent() - start) * 1000.0
    }

    private func normalizedLanguageCode(_ language: String) -> String {
        switch language.lowercased() {
        case "de": return "de-DE"
        case "en": return "en"
        default: return "auto"
        }
    }

    private func makePCMBuffer(_ samples: [Float]) throws -> AVAudioPCMBuffer {
        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: 1,
            interleaved: false
        ),
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count))
        else {
            throw NSError(domain: "STTHarness", code: -1, userInfo: [NSLocalizedDescriptionKey: "Failed to create PCM buffer"])
        }
        buffer.frameLength = AVAudioFrameCount(samples.count)
        if let channel = buffer.floatChannelData?[0] {
            samples.withUnsafeBufferPointer { raw in
                guard let base = raw.baseAddress else { return }
                channel.update(from: base, count: samples.count)
            }
        }
        return buffer
    }

    public func transcribeOffline(
        samples: [Float],
        language: String,
        transcriptMode _: CohereV2TranscriptMode,
        timed _: Bool
    ) async throws -> InferenceOutput {
        await self.manager.reset()
        try await self.manager.setTargetLanguage(self.normalizedLanguageCode(language))
        await self.manager.setComponentProfilingEnabled(true)

        let start = CFAbsoluteTimeGetCurrent()
        let chunkSamples = 5_120 // 320 ms at 16 kHz
        var offset = 0
        while offset < samples.count {
            let end = min(offset + chunkSamples, samples.count)
            let buf = try self.makePCMBuffer(Array(samples[offset..<end]))
            try await self.manager.appendAudio(buf)
            try await self.manager.processBufferedAudio()
            offset = end
        }
        let text = try await self.manager.finish()
        let elapsed = CFAbsoluteTimeGetCurrent() - start
        let profile = await self.manager.componentProfileSnapshot()
        return InferenceOutput(
            text: text,
            wallSeconds: elapsed,
            encoderSeconds: profile.encoderTime,
            decoderSeconds: profile.decodeLoopTime,
            timingHeadsSeconds: nil,
            decoderSteps: profile.decodeSteps,
            cappedWindows: 0,
            untimedWindows: 0,
            words: []
        )
    }

    public func transcribeStreaming(
        clipID: String,
        samples: [Float],
        language: String,
        transcriptMode _: CohereV2TranscriptMode
    ) async throws -> StreamingMeasurement? {
        await self.manager.reset()
        try await self.manager.setTargetLanguage(self.normalizedLanguageCode(language))

        let chunkMs = 320
        let chunkSamples = (16_000 * chunkMs) / 1000
        var chunkTimesMs: [Double] = []
        var firstPartialMs: Double?
        var offset = 0
        while offset < samples.count {
            let end = min(offset + chunkSamples, samples.count)
            let buf = try self.makePCMBuffer(Array(samples[offset..<end]))
            let t0 = CFAbsoluteTimeGetCurrent()
            try await self.manager.appendAudio(buf)
            try await self.manager.processBufferedAudio()
            let partial = await self.manager.getPartialTranscript()
            let dtMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            chunkTimesMs.append(dtMs)
            if firstPartialMs == nil, !partial.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                firstPartialMs = dtMs
            }
            offset = end
        }
        let tFin = CFAbsoluteTimeGetCurrent()
        let finalText = try await self.manager.finish()
        let finishMs = (CFAbsoluteTimeGetCurrent() - tFin) * 1000.0
        let totalCompute = chunkTimesMs.reduce(0, +) + finishMs
        let meanChunk = chunkTimesMs.isEmpty ? 0 : chunkTimesMs.reduce(0, +) / Double(chunkTimesMs.count)
        return StreamingMeasurement(
            clipID: clipID,
            audioSeconds: Double(samples.count) / 16_000.0,
            chunkMs: chunkMs,
            firstPartialLatencyMs: firstPartialMs,
            meanChunkComputeMs: meanChunk,
            p95ChunkComputeMs: TextMetrics.percentile(chunkTimesMs, p: 0.95),
            finalizationLatencyMs: finishMs,
            totalComputeMs: totalCompute,
            finalText: finalText
        )
    }

    public func unload() async {
        await self.manager.reset()
    }
}
