import Foundation

#if arch(arm64)
import FluidAudio

extension CohereV2SpeechModelCatalog {
    /// Whether this Mac can run Fast mode (macOS 26, an M3 or later GPU). Checked once; it compiles nothing.
    static let fastModeIsSupported = CohereV2Engine.metalIsSupported
}

@available(macOS 15.0, *)
final class CohereV2Provider: TranscriptionProvider, IncrementalStreamingPreviewProvider {
    nonisolated deinit {}

    let name: String

    var isAvailable: Bool {
        true
    }

    private(set) var isReady: Bool = false

    var prefersNativeFileTranscription: Bool {
        true
    }

    var supportsWordTimings: Bool {
        true
    }

    var shouldClearCacheAfterCancellation: Bool {
        false
    }

    var preservesInstalledWeights: Bool {
        true
    }

    var usesGPUDuringTranscription: Bool {
        self.isLoadedEngineMetal() || self.descriptor.variant == .standard
    }

    var activeDescriptor: CohereV2SpeechModelCatalog.Descriptor {
        if let loaded = self.loadedDescriptorSnapshot() {
            return loaded
        }
        if self.isLoadedEngineMetal(), let metal = self.descriptor.metal {
            return metal
        }
        return self.descriptor
    }

    var streamingPreviewIntervalSeconds: Double {
        self.activeDescriptor.streamingPreviewIntervalSeconds
    }

    var minimumStreamingPreviewSeconds: Double {
        self.activeDescriptor.minimumStreamingPreviewSeconds
    }

    private let descriptor: CohereV2SpeechModelCatalog.Descriptor
    private let modelsDirectoryOverride: URL?
    private let languageProvider: () -> SettingsStore.CohereV2Language
    private let transcriptModeProvider: () -> SettingsStore.CohereV2TranscriptMode
    private let metalQuantizationProvider: () -> SettingsStore.CohereV2MetalQuantization
    private let fastModeProvider: () -> Bool?
    private let fastModeSetup: CohereV2SpeechModelCatalog.FastModeSetup?
    private let streamStateLock = NSLock()
    private var manager: CohereV2AsrManager?
    private var loadedEngineIsMetal: Bool = false
    private var loadedDescriptor: CohereV2SpeechModelCatalog.Descriptor?
    private var activeStreamSampleCount: Int = 0
    private var activeStreamLanguage: String?
    private var activeStreamTranscriptMode: SettingsStore.CohereV2TranscriptMode?
    private var lastStreamPartialText: String = ""

    init(
        model: SettingsStore.SpeechModel,
        modelsDirectory: URL? = nil,
        languageProvider: @escaping () -> SettingsStore.CohereV2Language = { SettingsStore.shared.selectedCohereV2Language },
        transcriptModeProvider: @escaping () -> SettingsStore.CohereV2TranscriptMode = { SettingsStore.shared.selectedCohereV2TranscriptMode },
        metalQuantizationProvider: @escaping () -> SettingsStore.CohereV2MetalQuantization = { SettingsStore.shared.selectedCohereV2MetalQuantization },
        fastModeProvider: (() -> Bool?)? = nil,
        fastModeSetup: CohereV2SpeechModelCatalog.FastModeSetup? = nil
    ) {
        let descriptor = model.cohereV2Descriptor ?? CohereV2SpeechModelCatalog.standard
        self.descriptor = descriptor
        self.name = descriptor.displayName
        self.modelsDirectoryOverride = modelsDirectory
        self.languageProvider = languageProvider
        self.transcriptModeProvider = transcriptModeProvider
        self.metalQuantizationProvider = metalQuantizationProvider
        self.fastModeSetup = fastModeSetup
        self.fastModeProvider = fastModeProvider ?? { SettingsStore.shared.cohereV2FastModePreference(for: model) }
    }

    func prepare(progressHandler: ((ModelPreparationProgress) -> Void)? = nil) async throws {
        try Task.checkCancellation()
        guard self.isReady == false else { return }

        guard let modelsRoot = self.modelsRootDirectory() else {
            throw Self.makeError("Unable to resolve the model cache directory for \(self.descriptor.displayName).")
        }
        let relay = ModelPreparationProgressRelay(progressHandler)

        // An explicit activation must prove Metal works before saving the user's choice.
        // A normal dictation can still fall back to Core ML.
        if let setup = self.fastModeSetup {
            guard let metal = self.preferredMetalDescriptor(in: modelsRoot), CohereV2SpeechModelCatalog.fastModeIsSupported else {
                throw Self.makeError("Fast mode isn’t available on this Mac.")
            }
            let directory = try await self.ensureFiles(metal, in: modelsRoot, relay: relay, allowDownload: setup == .download)
            try await self.load(from: directory, descriptor: metal, engine: .metal, relay: relay)
            return
        }

        // Load the chosen engine first. A working Fast mode install needs no second download.
        if let metal = self.preferredMetalDescriptor(in: modelsRoot), CohereV2SpeechModelCatalog.fastModeIsSupported,
           await self.prefersFastMode(metal: metal, in: modelsRoot, saved: self.fastModeProvider())
        {
            try Task.checkCancellation()
            do {
                let metalDirectory = try await self.ensureFiles(metal, in: modelsRoot, relay: relay)
                try await self.load(from: metalDirectory, descriptor: metal, engine: .metal, relay: relay)
                return
            } catch {
                if error is CancellationError || Task.isCancelled { throw error }
                DebugLogger.shared.error(
                    "CohereV2Provider: Fast mode could not start for \(self.descriptor.modelID) (\(metal.folderName)), using Core ML: \(error.localizedDescription)",
                    source: "CohereV2Provider"
                )
            }
        }
        let coreMLDirectory = try await self.ensureFiles(self.descriptor, in: modelsRoot, relay: relay)
        try await self.load(from: coreMLDirectory, descriptor: self.descriptor, engine: .coreML(nil), relay: relay)
    }

    /// Resolves the requested Metal bundle. If local Q8/Q8 is selected for 2B but not yet exported on disk,
    /// fall back cleanly to the pinned default Q4B16/Q8 Metal descriptor.
    private func preferredMetalDescriptor(in modelsRoot: URL) -> CohereV2SpeechModelCatalog.Descriptor? {
        let requested = self.metalQuantizationProvider()
        guard let candidate = self.descriptor.metalDescriptor(for: requested) else { return nil }
        if candidate.hasPinnedArchive || candidate.artifactsAreComplete(at: candidate.cacheDirectory(in: modelsRoot)) {
            return candidate
        }
        if let fallback = self.descriptor.metal, fallback.folderName != candidate.folderName {
            DebugLogger.shared.info(
                "CohereV2Provider: requested Metal bundle '\(candidate.folderName)' not installed; falling back to '\(fallback.folderName)'",
                source: "CohereV2Provider"
            )
            return fallback
        }
        return candidate
    }

    private func prefersFastMode(
        metal: CohereV2SpeechModelCatalog.Descriptor,
        in modelsRoot: URL,
        saved: Bool?
    ) async -> Bool {
        guard saved != false else { return false }
        let installed = metal.artifactsAreComplete(at: metal.cacheDirectory(in: modelsRoot))
        if installed {
            return self.descriptor.prefersFastMode(
                saved: saved,
                supported: true,
                metalInstalled: true,
                coreMLInstalled: saved == nil && self.descriptor.artifactsAreComplete(at: self.descriptor.cacheDirectory(in: modelsRoot))
            )
        }
        return await self.descriptor.prefersFastMode(in: modelsRoot, saved: saved)
    }

    /// The descriptor's folder, downloading its pinned archive when the files are not there yet.
    private func ensureFiles(
        _ descriptor: CohereV2SpeechModelCatalog.Descriptor,
        in modelsRoot: URL,
        relay: ModelPreparationProgressRelay,
        allowDownload: Bool = true
    ) async throws -> URL {
        let directory = descriptor.cacheDirectory(in: modelsRoot)
        if !descriptor.artifactsAreComplete(at: directory) {
            guard allowDownload, descriptor.hasPinnedArchive else {
                throw Self.makeError("\(descriptor.displayName) model files were not found in \(directory.path).")
            }
            _ = try await CohereV2ArchiveDownloader.ensurePresent(
                descriptor: descriptor,
                in: modelsRoot,
                progressHandler: { relay.report($0) }
            )
        }
        try Task.checkCancellation()
        return directory
    }

    private func load(
        from directory: URL,
        descriptor: CohereV2SpeechModelCatalog.Descriptor,
        engine: CohereV2Engine,
        relay: ModelPreparationProgressRelay
    ) async throws {
        let manager = CohereV2AsrManager()
        relay.report(.loading)
        let startedAt = Date()
        // The first Core ML load builds the model for this Mac's Neural Engine, which can take a minute; report how
        // far it is.
        try await manager.loadModels(from: directory, engine: engine, timing: true) { fraction in
            relay.report(ModelPreparationProgress(phase: .loading, fractionCompleted: fraction))
        }
        try Task.checkCancellation()

        self.manager = manager
        self.setLoadedDescriptor(descriptor, isMetal: {
            if case .metal = engine { return true }
            return false
        }())
        self.setActiveStreamState(sampleCount: 0, language: nil, transcriptMode: nil)
        self.lastStreamPartialText = ""
        self.isReady = true
        DebugLogger.shared.info(
            "CohereV2Provider: ready for \(self.descriptor.modelID) (\(descriptor.folderName)) on \(engine) in \(String(format: "%.2f", Date().timeIntervalSince(startedAt)))s",
            source: "CohereV2Provider"
        )
    }

    func transcribe(_ samples: [Float]) async throws -> ASRTranscriptionResult {
        try await self.transcribeFinal(samples)
    }

    nonisolated static func incrementalPreviewDeltaStart(
        activeStreamLanguage: String?,
        currentLanguage: String,
        activeStreamTranscriptMode: SettingsStore.CohereV2TranscriptMode? = nil,
        currentTranscriptMode: SettingsStore.CohereV2TranscriptMode? = nil,
        acceptedSampleCount: Int,
        totalSampleCount: Int
    ) -> Int? {
        guard let activeStreamLanguage,
              activeStreamLanguage == currentLanguage,
              activeStreamTranscriptMode == currentTranscriptMode,
              acceptedSampleCount > 0,
              totalSampleCount > acceptedSampleCount
        else { return nil }
        return acceptedSampleCount
    }

    func incrementalPreviewDeltaStart(totalSampleCount: Int) -> Int? {
        let state = self.activeStreamStateSnapshot()
        return Self.incrementalPreviewDeltaStart(
            activeStreamLanguage: state.language,
            currentLanguage: self.currentLanguageCode(),
            activeStreamTranscriptMode: state.transcriptMode,
            currentTranscriptMode: self.currentTranscriptMode(),
            acceptedSampleCount: state.sampleCount,
            totalSampleCount: totalSampleCount
        )
    }

    func transcribeStreamingDelta(_ newSamples: [Float], totalSampleCount: Int) async throws -> ASRTranscriptionResult {
        let manager = try self.requireManager()
        let language = self.currentLanguageCode()
        let transcriptMode = self.currentTranscriptMode()
        let state = self.activeStreamStateSnapshot()
        guard state.language == language,
              state.transcriptMode == transcriptMode,
              state.sampleCount > 0,
              state.sampleCount + newSamples.count == totalSampleCount
        else {
            await self.cancelActiveStreamIfNeeded(manager: manager)
            throw Self.makeError("Cohere streaming delta no longer matches the active session.")
        }

        self.setActiveStreamState(sampleCount: totalSampleCount, language: language, transcriptMode: transcriptMode)
        if !newSamples.isEmpty {
            do {
                let partial: CohereV2Partial?
                if self.usesGPUDuringTranscription {
                    partial = try await DictationGPUCoordinator.shared.withExclusiveASR(isFinal: false) {
                        try await manager.appendStream(newSamples)
                    }
                } else {
                    partial = try await manager.appendStream(newSamples)
                }
                if let partial {
                    self.lastStreamPartialText = partial.text
                }
            } catch {
                await self.cancelActiveStreamIfNeeded(manager: manager)
                throw error
            }
        }
        return ASRTranscriptionResult(text: self.lastStreamPartialText, confidence: self.lastStreamPartialText.isEmpty ? 0 : 1)
    }

    func transcribeStreaming(_ samples: [Float]) async throws -> ASRTranscriptionResult {
        let manager = try self.requireManager()
        let language = self.currentLanguageCode()
        let transcriptMode = self.currentTranscriptMode()
        try await self.ensureStreamMatches(
            samplesCount: samples.count,
            language: language,
            transcriptMode: transcriptMode,
            manager: manager
        )

        let acceptedSamples = self.activeStreamStateSnapshot().sampleCount
        let delta = Array(samples.dropFirst(acceptedSamples))
        self.setActiveStreamState(sampleCount: samples.count, language: language, transcriptMode: transcriptMode)
        if !delta.isEmpty {
            do {
                let partial: CohereV2Partial?
                if self.usesGPUDuringTranscription {
                    partial = try await DictationGPUCoordinator.shared.withExclusiveASR(isFinal: false) {
                        try await manager.appendStream(delta)
                    }
                } else {
                    partial = try await manager.appendStream(delta)
                }
                if let partial {
                    self.lastStreamPartialText = partial.text
                }
            } catch {
                // A failed append may have dropped audio. Drop the stream so Stop transcribes the whole recording.
                await self.cancelActiveStreamIfNeeded(manager: manager)
                throw error
            }
        }
        return ASRTranscriptionResult(text: self.lastStreamPartialText, confidence: self.lastStreamPartialText.isEmpty ? 0 : 1)
    }

    func transcribeFinal(_ samples: [Float]) async throws -> ASRTranscriptionResult {
        let manager = try self.requireManager()
        let language = self.currentLanguageCode()
        let transcriptMode = self.currentTranscriptMode()
        let fluidAudioMode = self.fluidAudioTranscriptMode(for: transcriptMode)
        let startedAt = Date()
        let finalText: String

        let streamState = self.activeStreamStateSnapshot()
        if streamState.language == language,
           streamState.transcriptMode == transcriptMode,
           streamState.sampleCount > 0,
           samples.count >= streamState.sampleCount
        {
            let remaining = Array(samples.dropFirst(streamState.sampleCount))
            self.setActiveStreamState(sampleCount: 0, language: nil, transcriptMode: nil)
            self.lastStreamPartialText = ""
            if self.usesGPUDuringTranscription {
                finalText = try await DictationGPUCoordinator.shared.withExclusiveASR(isFinal: true) {
                    try await manager.finishStream(appending: remaining, timed: false).text
                }
            } else {
                finalText = try await manager.finishStream(appending: remaining, timed: false).text
            }
        } else {
            await self.cancelActiveStreamIfNeeded(manager: manager)
            let singleWindowLimit = await manager.manifest?.windowSamples ?? 0
            let canSkipTiming = !samples.isEmpty && singleWindowLimit > 0 && samples.count <= singleWindowLimit
            if canSkipTiming {
                if self.usesGPUDuringTranscription {
                    finalText = try await DictationGPUCoordinator.shared.withExclusiveASR(isFinal: true) {
                        try await manager.transcribeWindow(samples: samples, language: language, mode: fluidAudioMode, timed: false).text
                    }
                } else {
                    finalText = try await manager.transcribeWindow(samples: samples, language: language, mode: fluidAudioMode, timed: false).text
                }
            } else if self.usesGPUDuringTranscription {
                finalText = try await DictationGPUCoordinator.shared.withExclusiveASR(isFinal: true) {
                    try await manager.transcribe(audioSamples: samples, language: language, mode: fluidAudioMode).text
                }
            } else {
                finalText = try await manager.transcribe(audioSamples: samples, language: language, mode: fluidAudioMode).text
            }
        }

        let elapsed = Date().timeIntervalSince(startedAt)
        let audioSeconds = Double(samples.count) / 16_000.0
        let rtf = audioSeconds > 0 ? elapsed / audioSeconds : 0
        DebugLogger.shared.info(
            "CohereV2Provider: final transcription finished in \(String(format: "%.2f", elapsed))s " +
                "[model=\(self.descriptor.modelID), lang=\(language), mode=\(transcriptMode.rawValue), audioSeconds=\(String(format: "%.2f", audioSeconds)), rtf=\(String(format: "%.2fx", rtf)), chars=\(finalText.count)]",
            source: "CohereV2Provider"
        )
        return ASRTranscriptionResult(text: finalText, confidence: finalText.isEmpty ? 0 : 1)
    }

    func transcribeDictionaryTraining(_ samples: [Float]) async throws -> ASRTranscriptionResult {
        let manager = try self.requireManager()
        await self.cancelActiveStreamIfNeeded(manager: manager)
        let language = self.currentLanguageCode()
        let mode = self.fluidAudioTranscriptMode(for: self.currentTranscriptMode())
        let transcription = try await manager.transcribe(audioSamples: samples, language: language, mode: mode)
        return ASRTranscriptionResult(text: transcription.text, confidence: transcription.text.isEmpty ? 0 : 1)
    }

    func transcribeWithWordTimings(_ samples: [Float]) async throws -> (result: ASRTranscriptionResult, words: [ASRWordTiming]) {
        let manager = try self.requireManager()
        await self.cancelActiveStreamIfNeeded(manager: manager)
        let language = self.currentLanguageCode()
        let mode = self.fluidAudioTranscriptMode(for: self.currentTranscriptMode())
        let transcription = try await manager.transcribe(audioSamples: samples, language: language, mode: mode)
        let result = ASRTranscriptionResult(text: transcription.text, confidence: transcription.text.isEmpty ? 0 : 1)
        let words = transcription.words.map { ASRWordTiming(text: $0.text, start: $0.start, end: $0.end) }
        return (result, words)
    }

    func transcribeFile(at fileURL: URL) async throws -> ASRTranscriptionResult {
        let manager = try self.requireManager()
        await self.cancelActiveStreamIfNeeded(manager: manager)
        let language = self.currentLanguageCode()
        let transcriptMode = self.currentTranscriptMode()
        let mode = self.fluidAudioTranscriptMode(for: transcriptMode)
        let startedAt = Date()
        let transcription = try await manager.transcribe(audioFileAt: fileURL, language: language, mode: mode)
        let elapsed = Date().timeIntervalSince(startedAt)
        DebugLogger.shared.info(
            "CohereV2Provider: file transcription finished in \(String(format: "%.2f", elapsed))s " +
                "[model=\(self.descriptor.modelID), lang=\(language), mode=\(transcriptMode.rawValue), file=\(fileURL.lastPathComponent), chars=\(transcription.text.count)]",
            source: "CohereV2Provider"
        )
        return ASRTranscriptionResult(text: transcription.text, confidence: transcription.text.isEmpty ? 0 : 1)
    }

    func cancelStreamingSession() async {
        guard let manager = self.manager else {
            self.setActiveStreamState(sampleCount: 0, language: nil, transcriptMode: nil)
            self.lastStreamPartialText = ""
            return
        }
        await self.cancelActiveStreamIfNeeded(manager: manager)
    }

    func modelsExistOnDisk() -> Bool {
        guard let root = self.modelsRootDirectory() else { return false }
        let fastMode = self.fastModeProvider() != false && CohereV2SpeechModelCatalog.fastModeIsSupported
        if fastMode,
           let localQ8 = self.descriptor.localMetalQ8,
           self.metalQuantizationProvider() == .q8,
           localQ8.artifactsAreComplete(at: localQ8.cacheDirectory(in: root))
        {
            return true
        }
        return self.descriptor.isInstalled(in: root, fastMode: fastMode)
    }

    func clearCache() async throws {
        self.isReady = false
        self.setLoadedDescriptor(nil, isMetal: false)
        self.setActiveStreamState(sampleCount: 0, language: nil, transcriptMode: nil)
        self.lastStreamPartialText = ""
        if let manager = self.manager {
            await manager.cancelStream()
            await manager.unload()
        }
        self.manager = nil
        guard let modelsRoot = self.modelsRootDirectory() else { return }
        // Remove upstream-managed downloads (Core ML + pinned Fast mode); preserve locally exported Q8/Q8 bundles.
        let directories = [self.descriptor, self.descriptor.metal].compactMap { $0?.cacheDirectory(in: modelsRoot) }
        try await Task.detached(priority: .userInitiated) {
            for directory in directories where FileManager.default.fileExists(atPath: directory.path) {
                try FileManager.default.removeItem(at: directory)
            }
        }.value
    }

    private func ensureStreamMatches(
        samplesCount: Int,
        language: String,
        transcriptMode: SettingsStore.CohereV2TranscriptMode,
        manager: CohereV2AsrManager
    ) async throws {
        let state = self.activeStreamStateSnapshot()
        let needsRestart = state.language == nil
            || state.language != language
            || state.transcriptMode != transcriptMode
            || samplesCount < state.sampleCount
        if needsRestart {
            await self.cancelActiveStreamIfNeeded(manager: manager)
            try await manager.startStream(
                language: language,
                mode: self.fluidAudioTranscriptMode(for: transcriptMode),
                partialIntervalSeconds: self.activeDescriptor.streamPartialIntervalSeconds
            )
            self.setActiveStreamState(sampleCount: 0, language: language, transcriptMode: transcriptMode)
            self.lastStreamPartialText = ""
        }
    }

    private func cancelActiveStreamIfNeeded(manager: CohereV2AsrManager) async {
        let state = self.activeStreamStateSnapshot()
        if state.language != nil || state.sampleCount > 0 {
            await manager.cancelStream()
        }
        self.setActiveStreamState(sampleCount: 0, language: nil, transcriptMode: nil)
        self.lastStreamPartialText = ""
    }

    private func isLoadedEngineMetal() -> Bool {
        self.streamStateLock.lock()
        defer { self.streamStateLock.unlock() }
        return self.loadedEngineIsMetal
    }

    private func loadedDescriptorSnapshot() -> CohereV2SpeechModelCatalog.Descriptor? {
        self.streamStateLock.lock()
        defer { self.streamStateLock.unlock() }
        return self.loadedDescriptor
    }

    private func setLoadedDescriptor(_ descriptor: CohereV2SpeechModelCatalog.Descriptor?, isMetal: Bool) {
        self.streamStateLock.lock()
        self.loadedDescriptor = descriptor
        self.loadedEngineIsMetal = isMetal
        self.streamStateLock.unlock()
    }

    private func activeStreamStateSnapshot() -> (
        sampleCount: Int,
        language: String?,
        transcriptMode: SettingsStore.CohereV2TranscriptMode?
    ) {
        self.streamStateLock.lock()
        defer { self.streamStateLock.unlock() }
        return (self.activeStreamSampleCount, self.activeStreamLanguage, self.activeStreamTranscriptMode)
    }

    private func setActiveStreamState(
        sampleCount: Int,
        language: String?,
        transcriptMode: SettingsStore.CohereV2TranscriptMode?
    ) {
        self.streamStateLock.lock()
        self.activeStreamSampleCount = sampleCount
        self.activeStreamLanguage = language
        self.activeStreamTranscriptMode = transcriptMode
        self.streamStateLock.unlock()
    }

    private func currentLanguageCode() -> String {
        self.languageProvider().rawValue
    }

    private func currentTranscriptMode() -> SettingsStore.CohereV2TranscriptMode {
        self.transcriptModeProvider()
    }

    private func fluidAudioTranscriptMode(for mode: SettingsStore.CohereV2TranscriptMode) -> CohereV2TranscriptMode {
        switch mode {
        case .verbatim: return .verbatim
        case .clean: return .clean
        }
    }

    private func modelsRootDirectory() -> URL? {
        self.modelsDirectoryOverride ?? CohereV2SpeechModelCatalog.defaultModelsDirectory()
    }

    private func requireManager() throws -> CohereV2AsrManager {
        guard let manager = self.manager else {
            throw Self.makeError("\(self.descriptor.displayName) is not loaded.")
        }
        return manager
    }

    private static func makeError(_ message: String) -> NSError {
        NSError(
            domain: "CohereV2Provider",
            code: -1,
            userInfo: [NSLocalizedDescriptionKey: message]
        )
    }
}

#else

extension CohereV2SpeechModelCatalog {
    static let fastModeIsSupported = false
}

final class CohereV2Provider: TranscriptionProvider {
    let name: String
    let isAvailable = false
    let isReady = false
    let preservesInstalledWeights = true

    func cancelStreamingSession() async {}

    init(
        model: SettingsStore.SpeechModel,
        modelsDirectory: URL? = nil,
        languageProvider: @escaping () -> SettingsStore.CohereV2Language = { SettingsStore.shared.selectedCohereV2Language },
        transcriptModeProvider: @escaping () -> SettingsStore.CohereV2TranscriptMode = { SettingsStore.shared.selectedCohereV2TranscriptMode },
        metalQuantizationProvider: @escaping () -> SettingsStore.CohereV2MetalQuantization = { SettingsStore.shared.selectedCohereV2MetalQuantization },
        fastModeSetup _: CohereV2SpeechModelCatalog.FastModeSetup? = nil
    ) {
        self.name = model.cohereV2Descriptor?.displayName ?? "Cohere v2"
    }

    func prepare(progressHandler: ((ModelPreparationProgress) -> Void)? = nil) async throws {
        throw NSError(
            domain: "CohereV2Provider",
            code: -1,
            userInfo: [NSLocalizedDescriptionKey: "\(self.name) is only supported on Apple Silicon Macs."]
        )
    }

    func transcribe(_ samples: [Float]) async throws -> ASRTranscriptionResult {
        throw NSError(
            domain: "CohereV2Provider",
            code: -1,
            userInfo: [NSLocalizedDescriptionKey: "\(self.name) is only supported on Apple Silicon Macs."]
        )
    }
}

#endif
