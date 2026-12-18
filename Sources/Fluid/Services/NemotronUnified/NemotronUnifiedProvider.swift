import Foundation

/// FluidVoice `TranscriptionProvider` backed by `NemotronUnifiedEngine` (INT8 CoreML/ANE).
///
/// Runs 99.6%-99.8% of encoder compute on the Apple Neural Engine with 0.0% GPU usage,
/// supporting low-latency incremental streaming partials via `IncrementalStreamingPreviewProvider`.
final class NemotronUnifiedProvider: IncrementalStreamingPreviewProvider {
    private let engine = NemotronUnifiedEngine()
    private let tierProvider: () -> SettingsStore.NemotronUnifiedLatencyTier
    private let languageProvider: () -> SettingsStore.NemotronUnifiedLanguage
    private let directoryResolver: (SettingsStore.NemotronUnifiedLatencyTier) -> URL?

    private let streamStateLock = NSLock()
    private var streamedSampleCount: Int = 0
    private var readyFlag: Bool = false

    init(
        tierProvider: @escaping () -> SettingsStore.NemotronUnifiedLatencyTier = {
            SettingsStore.shared.selectedNemotronUnifiedLatencyTier
        },
        languageProvider: @escaping () -> SettingsStore.NemotronUnifiedLanguage = {
            SettingsStore.shared.selectedNemotronUnifiedLanguage
        },
        directoryResolver: @escaping (SettingsStore.NemotronUnifiedLatencyTier) -> URL? = {
            NemotronUnifiedEngine.installedDirectory(for: $0)
        }
    ) {
        self.tierProvider = tierProvider
        self.languageProvider = languageProvider
        self.directoryResolver = directoryResolver
    }

    var name: String {
        "Nemotron Unified 0.6B (\(self.tierProvider().shortLabel) ANE)"
    }

    var isAvailable: Bool {
        #if arch(arm64)
        return true
        #else
        return false
        #endif
    }

    var isReady: Bool {
        self.streamStateLock.withLock { self.readyFlag }
    }

    var usesGPUDuringTranscription: Bool {
        false
    }

    var shouldClearCacheAfterCancellation: Bool {
        false
    }

    func modelsExistOnDisk() -> Bool {
        self.directoryResolver(self.tierProvider()) != nil
    }

    func prepare(progressHandler: ((ModelPreparationProgress) -> Void)? = nil) async throws {
        let tier = self.tierProvider()
        let language = self.languageProvider()
        guard let directory = self.directoryResolver(tier) else {
            throw NSError(
                domain: "NemotronUnifiedProvider",
                code: -1,
                userInfo: [
                    NSLocalizedDescriptionKey:
                        "Nemotron Labs Unified 0.6B CoreML bundle (\(tier.encoderFilename)) not found. Run Benchmarks/scripts/fetch_baselines.py to install it locally."
                ]
            )
        }
        progressHandler?(.loading)
        try await self.engine.load(from: directory, tier: tier, language: language)
        self.streamStateLock.withLock {
            self.readyFlag = true
            self.streamedSampleCount = 0
        }
    }

    func incrementalPreviewDeltaStart(totalSampleCount: Int) -> Int? {
        self.streamStateLock.withLock {
            guard self.readyFlag else { return nil }
            if totalSampleCount < self.streamedSampleCount {
                return nil
            }
            return self.streamedSampleCount
        }
    }

    func transcribeStreamingDelta(_ newSamples: [Float], totalSampleCount: Int) async throws -> ASRTranscriptionResult {
        try await self.ensureEngineSynced()
        if !newSamples.isEmpty {
            await self.engine.appendSamples(newSamples)
        }
        self.streamStateLock.withLock {
            self.streamedSampleCount = totalSampleCount
        }
        let partial = try await self.engine.processBufferedAudio()
        return ASRTranscriptionResult(text: partial, confidence: partial.isEmpty ? 0 : 1)
    }

    func transcribeStreaming(_ samples: [Float]) async throws -> ASRTranscriptionResult {
        try await self.ensureEngineSynced()
        let delta: [Float] = await self.consumeDelta(from: samples)
        if !delta.isEmpty {
            await self.engine.appendSamples(delta)
        }
        let partial = try await self.engine.processBufferedAudio()
        return ASRTranscriptionResult(text: partial, confidence: partial.isEmpty ? 0 : 1)
    }

    func transcribeFinal(_ samples: [Float]) async throws -> ASRTranscriptionResult {
        guard !samples.isEmpty else {
            await self.resetStream()
            return ASRTranscriptionResult(text: "", confidence: 0)
        }
        try await self.ensureEngineSynced()
        let delta = await self.consumeDelta(from: samples)
        if !delta.isEmpty {
            await self.engine.appendSamples(delta)
        }
        let finalText = try await self.engine.finish()
        self.streamStateLock.withLock {
            self.streamedSampleCount = 0
        }
        return ASRTranscriptionResult(text: finalText, confidence: finalText.isEmpty ? 0 : 1)
    }

    func transcribe(_ samples: [Float]) async throws -> ASRTranscriptionResult {
        try await self.transcribeFinal(samples)
    }

    func resetStream() async {
        await self.engine.resetStream()
        self.streamStateLock.withLock {
            self.streamedSampleCount = 0
        }
    }

    func clearCache() async throws {
        await self.engine.unload()
        self.streamStateLock.withLock {
            self.readyFlag = false
            self.streamedSampleCount = 0
        }
    }

    // MARK: - Private

    private func ensureEngineSynced() async throws {
        let tier = self.tierProvider()
        let language = self.languageProvider()
        let loadedTier = await self.engine.loadedTier
        if loadedTier != tier || !self.isReady {
            try await self.prepare(progressHandler: nil)
        } else {
            await self.engine.setLanguage(language)
        }
    }

    private func consumeDelta(from samples: [Float]) async -> [Float] {
        let action: (shouldReset: Bool, startIndex: Int) = self.streamStateLock.withLock {
            if samples.count < self.streamedSampleCount {
                self.streamedSampleCount = samples.count
                return (true, 0)
            }
            let start = self.streamedSampleCount
            self.streamedSampleCount = samples.count
            return (false, start)
        }
        if action.shouldReset {
            await self.engine.resetStream()
            return samples
        }
        guard action.startIndex < samples.count else { return [] }
        return Array(samples[action.startIndex...])
    }
}
