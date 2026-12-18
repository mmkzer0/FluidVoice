import Foundation

/// Hybrid dictation provider:
/// - **Live partials**: Nemotron Labs Unified 0.6B on ANE (0% GPU contention while speaking).
/// - **Final utterance**: Cohere Transcribe 2 (2B Metal Q8/Q8 or Q4B16, Clean/Verbatim)
///   executed on the exact same recorded 16 kHz PCM buffer when recording stops.
///
/// Falls back cleanly to the Nemotron Unified final transcript if Cohere is unavailable or throws.
final class HybridLiveCohereProvider: IncrementalStreamingPreviewProvider {
    private let liveProvider: any IncrementalStreamingPreviewProvider
    private let finalizerProvider: any TranscriptionProvider
    private let resetLiveStream: () async -> Void

    init(
        liveProvider: NemotronUnifiedProvider = NemotronUnifiedProvider(),
        finalizerProvider: CohereV2Provider = CohereV2Provider(model: .cohereV2)
    ) {
        self.liveProvider = liveProvider
        self.finalizerProvider = finalizerProvider
        self.resetLiveStream = { await liveProvider.resetStream() }
    }

    /// Testing initializer allowing lightweight stub providers.
    init(
        liveProvider: any IncrementalStreamingPreviewProvider,
        finalizerProvider: any TranscriptionProvider,
        resetLiveStream: @escaping () async -> Void = {}
    ) {
        self.liveProvider = liveProvider
        self.finalizerProvider = finalizerProvider
        self.resetLiveStream = resetLiveStream
    }

    var name: String {
        "Hybrid (Nemotron Unified Live + Cohere 2 Final)"
    }

    var isAvailable: Bool {
        self.liveProvider.isAvailable && self.finalizerProvider.isAvailable
    }

    var isReady: Bool {
        self.liveProvider.isReady && self.finalizerProvider.isReady
    }

    /// Finalization runs Cohere 2B on Metal GPU; live streaming stays on ANE.
    var usesGPUDuringTranscription: Bool {
        self.finalizerProvider.usesGPUDuringTranscription
    }

    var supportsWordTimings: Bool {
        self.finalizerProvider.supportsWordTimings
    }

    var prefersNativeFileTranscription: Bool {
        self.finalizerProvider.prefersNativeFileTranscription
    }

    var shouldClearCacheAfterCancellation: Bool {
        false
    }

    func modelsExistOnDisk() -> Bool {
        self.liveProvider.modelsExistOnDisk() && self.finalizerProvider.modelsExistOnDisk()
    }

    func prepare(progressHandler: ((ModelPreparationProgress) -> Void)? = nil) async throws {
        progressHandler?(.loading)
        try await self.liveProvider.prepare(progressHandler: progressHandler)
        try await self.finalizerProvider.prepare(progressHandler: progressHandler)
    }

    func incrementalPreviewDeltaStart(totalSampleCount: Int) -> Int? {
        self.liveProvider.incrementalPreviewDeltaStart(totalSampleCount: totalSampleCount)
    }

    func transcribeStreamingDelta(_ newSamples: [Float], totalSampleCount: Int) async throws -> ASRTranscriptionResult {
        try await self.liveProvider.transcribeStreamingDelta(newSamples, totalSampleCount: totalSampleCount)
    }

    func transcribeStreaming(_ samples: [Float]) async throws -> ASRTranscriptionResult {
        try await self.liveProvider.transcribeStreaming(samples)
    }

    func transcribeFinal(_ samples: [Float]) async throws -> ASRTranscriptionResult {
        guard !samples.isEmpty else {
            await self.resetLiveStream()
            return ASRTranscriptionResult(text: "", confidence: 0)
        }

        do {
            let finalResult = try await self.finalizerProvider.transcribeFinal(samples)
            await self.resetLiveStream()
            return finalResult
        } catch {
            DebugLogger.shared.warning(
                "Hybrid finalizer failed (\(error.localizedDescription)); falling back to Nemotron Unified live transcript",
                source: "HybridLiveCohereProvider"
            )
            return try await self.liveProvider.transcribeFinal(samples)
        }
    }

    func transcribe(_ samples: [Float]) async throws -> ASRTranscriptionResult {
        try await self.transcribeFinal(samples)
    }

    func transcribeWithWordTimings(_ samples: [Float]) async throws -> (result: ASRTranscriptionResult, words: [ASRWordTiming]) {
        try await self.finalizerProvider.transcribeWithWordTimings(samples)
    }

    func transcribeFile(at fileURL: URL) async throws -> ASRTranscriptionResult {
        try await self.finalizerProvider.transcribeFile(at: fileURL)
    }

    func clearCache() async throws {
        try await self.liveProvider.clearCache()
        try await self.finalizerProvider.clearCache()
    }
}
