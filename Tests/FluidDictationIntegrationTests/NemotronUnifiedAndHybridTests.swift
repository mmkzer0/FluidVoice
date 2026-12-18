import CoreML
@testable import FluidVoice_Debug
import MiniTheme
import XCTest

@MainActor
final class NemotronUnifiedAndHybridTests: XCTestCase {
    private var previousTier: SettingsStore.NemotronUnifiedLatencyTier = .low560ms
    private var previousLanguage: SettingsStore.NemotronUnifiedLanguage = .auto

    override func setUp() {
        super.setUp()
        self.previousTier = SettingsStore.shared.selectedNemotronUnifiedLatencyTier
        self.previousLanguage = SettingsStore.shared.selectedNemotronUnifiedLanguage
    }

    override func tearDown() {
        SettingsStore.shared.selectedNemotronUnifiedLatencyTier = self.previousTier
        SettingsStore.shared.selectedNemotronUnifiedLanguage = self.previousLanguage
        super.tearDown()
    }

    func testWindowerStepsAndFinalFlushMatchesNeMoContract() {
        var windower = NemotronUnifiedWindower(leftFrames: 70, chunkFrames: 2, rightFrames: 5, frameSamples: 1280)
        // Initial window requires chunk + right = 7 frames = 8,960 samples
        XCTAssertNil(windower.nextWindow(totalSamples: 8_959, isFinal: false))

        let first = windower.nextWindow(totalSamples: 8_960, isFinal: false)
        XCTAssertEqual(first?.bufferStart, 0)
        XCTAssertEqual(first?.bufferEnd, 8_960)
        XCTAssertEqual(first?.holdbackFrames, 5)
        XCTAssertEqual(first?.endsAudio, false)
        XCTAssertEqual(windower.decodeRange(encoderLength: 7, plan: first!), 0..<2)

        // Second step needs chunkFrames = 2 frames = 2,560 new samples
        XCTAssertNil(windower.nextWindow(totalSamples: 11_519, isFinal: false))
        let second = windower.nextWindow(totalSamples: 11_520, isFinal: false)
        XCTAssertEqual(second?.bufferEnd, 11_520)
        XCTAssertEqual(second?.holdbackFrames, 5)
        XCTAssertEqual(windower.decodeRange(encoderLength: 9, plan: second!), 2..<4)

        // Final flush on exact chunk boundary emits remaining right-context frames with holdback 0
        let finalFlush = windower.nextWindow(totalSamples: 11_520, isFinal: true)
        XCTAssertEqual(finalFlush?.holdbackFrames, 0)
        XCTAssertEqual(finalFlush?.endsAudio, true)
        XCTAssertEqual(windower.decodeRange(encoderLength: 9, plan: finalFlush!), 4..<9)

        // Never emits a second final flush
        XCTAssertNil(windower.nextWindow(totalSamples: 11_520, isFinal: true))
    }

    func testVectorizedMelNormalizerMatchesScalarReference() {
        let nMels = 128
        let frames = 40
        let validFrames = 27
        var timeMajor = [Float](repeating: 0, count: frames * nMels)
        for t in 0..<frames {
            for m in 0..<nMels {
                timeMajor[t * nMels + m] = sinf(Float(t * 13 + m * 7) * 0.17) * 3.5 + Float(m) * 0.05
            }
        }

        // Scalar NeMo reference
        var scalarExpected = [Float](repeating: 0, count: nMels * frames)
        let denom = Float(validFrames - 1)
        for m in 0..<nMels {
            var mean: Float = 0
            for t in 0..<validFrames { mean += timeMajor[t * nMels + m] }
            mean /= Float(validFrames)
            var varSum: Float = 0
            for t in 0..<validFrames {
                let d = timeMajor[t * nMels + m] - mean
                varSum += d * d
            }
            let std = (varSum / denom).squareRoot() + 1e-5
            for t in 0..<frames {
                scalarExpected[m * frames + t] = t < validFrames
                    ? (timeMajor[t * nMels + m] - mean) / std
                    : 0
            }
        }

        // Vectorized vDSP implementation
        var actual = [Float](repeating: -999, count: nMels * frames)
        actual.withUnsafeMutableBufferPointer { dst in
            NemotronUnifiedMelExtractor.transposeAndNormalize(
                timeMajor: timeMajor,
                into: dst.baseAddress!,
                nMels: nMels,
                frames: frames,
                validFrames: validFrames
            )
        }

        var maxAbsDiff: Float = 0
        for i in actual.indices {
            maxAbsDiff = max(maxAbsDiff, abs(actual[i] - scalarExpected[i]))
        }
        XCTAssertLessThan(maxAbsDiff, 1e-4, "vDSP mel normalization diverged from scalar reference: maxAbsDiff=\(maxAbsDiff)")
    }

    func testNemotronUnifiedSettingsPersistAndBackupRoundTrip() throws {
        SettingsStore.shared.selectedNemotronUnifiedLatencyTier = .balanced1120ms
        SettingsStore.shared.selectedNemotronUnifiedLanguage = .de

        let encoded = try JSONEncoder().encode(SettingsStore.shared.makeBackupPayload())
        let backup = try JSONDecoder().decode(SettingsBackupPayload.self, from: encoded)
        XCTAssertEqual(backup.selectedNemotronUnifiedLatencyTier, .balanced1120ms)
        XCTAssertEqual(backup.selectedNemotronUnifiedLanguage, .de)

        SettingsStore.shared.selectedNemotronUnifiedLatencyTier = .low560ms
        SettingsStore.shared.selectedNemotronUnifiedLanguage = .auto

        try SettingsStore.shared.restore(from: backup)
        XCTAssertEqual(SettingsStore.shared.selectedNemotronUnifiedLatencyTier, .balanced1120ms)
        XCTAssertEqual(SettingsStore.shared.selectedNemotronUnifiedLanguage, .de)
    }

    func testHybridProviderUsesLivePartialsAndCohereFinalizerWithFallback() async throws {
        final class StubLiveProvider: IncrementalStreamingPreviewProvider {
            var name: String { "StubLive" }
            var isAvailable: Bool { true }
            var isReady: Bool = false
            var streamedSamples: Int = 0
            var resetCalled: Bool = false
            var finalCalled: Bool = false

            func prepare(progressHandler _: ((ModelPreparationProgress) -> Void)?) async throws {
                self.isReady = true
            }

            func incrementalPreviewDeltaStart(totalSampleCount: Int) -> Int? {
                self.isReady ? self.streamedSamples : nil
            }

            func transcribeStreamingDelta(_ newSamples: [Float], totalSampleCount: Int) async throws -> ASRTranscriptionResult {
                self.streamedSamples = totalSampleCount
                return ASRTranscriptionResult(text: "live partial \(newSamples.count)", confidence: 1.0)
            }

            func transcribe(_ samples: [Float]) async throws -> ASRTranscriptionResult {
                try await self.transcribeFinal(samples)
            }

            func transcribeFinal(_ samples: [Float]) async throws -> ASRTranscriptionResult {
                self.finalCalled = true
                return ASRTranscriptionResult(text: "live fallback \(samples.count)", confidence: 1.0)
            }
        }

        final class StubFinalizer: TranscriptionProvider {
            var name: String { "StubCohere2B" }
            var isAvailable: Bool { true }
            var isReady: Bool = false
            var shouldThrow: Bool = false
            var usesGPUDuringTranscription: Bool { true }

            func prepare(progressHandler _: ((ModelPreparationProgress) -> Void)?) async throws {
                self.isReady = true
            }

            func transcribe(_ samples: [Float]) async throws -> ASRTranscriptionResult {
                try await self.transcribeFinal(samples)
            }

            func transcribeFinal(_ samples: [Float]) async throws -> ASRTranscriptionResult {
                if self.shouldThrow {
                    throw NSError(domain: "StubFinalizer", code: -1)
                }
                return ASRTranscriptionResult(text: "cohere 2b final \(samples.count)", confidence: 1.0)
            }
        }

        let live = StubLiveProvider()
        let finalizer = StubFinalizer()
        let hybrid = HybridLiveCohereProvider(
            liveProvider: live,
            finalizerProvider: finalizer,
            resetLiveStream: { live.resetCalled = true }
        )

        try await hybrid.prepare()
        XCTAssertTrue(hybrid.isReady)
        XCTAssertEqual(hybrid.incrementalPreviewDeltaStart(totalSampleCount: 1600), 0)

        let partial = try await hybrid.transcribeStreamingDelta([Float](repeating: 0.1, count: 1600), totalSampleCount: 1600)
        XCTAssertEqual(partial.text, "live partial 1600")

        // Normal path: Cohere 2B refines final audio and resets live buffer
        let finalResult = try await hybrid.transcribeFinal([Float](repeating: 0.1, count: 3200))
        XCTAssertEqual(finalResult.text, "cohere 2b final 3200")
        XCTAssertTrue(live.resetCalled)
        XCTAssertFalse(live.finalCalled)

        // Fallback path: if Cohere 2B throws, live provider produces final text
        finalizer.shouldThrow = true
        let fallbackResult = try await hybrid.transcribeFinal([Float](repeating: 0.1, count: 3200))
        XCTAssertEqual(fallbackResult.text, "live fallback 3200")
        XCTAssertTrue(live.finalCalled)
    }

    func testInstalledNemotronUnifiedEngineTranscribesCheckPCM() async throws {
        guard let dir = NemotronUnifiedEngine.installedDirectory(for: .low560ms) else {
            throw XCTSkip("Nemotron Unified 0.6B CoreML bundle not installed on this host")
        }
        let pcmURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Fluid/Resources/speech-model-check.pcm")
        let data = try Data(contentsOf: pcmURL)
        let samples: [Float] = data.withUnsafeBytes { raw in
            let int16s = raw.bindMemory(to: Int16.self)
            return int16s.map { Float($0) / 32768.0 }
        }

        let engine = NemotronUnifiedEngine(tier: .low560ms, language: .auto)
        try await engine.load(from: dir, tier: .low560ms, language: .auto)
        // Feed in 320 ms chunks like live dictation
        let chunk = 5_120
        var offset = 0
        while offset < samples.count {
            let end = min(offset + chunk, samples.count)
            await engine.appendSamples(Array(samples[offset..<end]))
            _ = try await engine.processBufferedAudio()
            offset = end
        }
        let text = try await engine.finish()
        let normalized = text.lowercased()
        XCTAssertTrue(normalized.contains("quick brown fox"), "Unexpected transcript: \(text)")
        XCTAssertTrue(normalized.contains("lazy dog"), "Unexpected transcript: \(text)")
    }

    func testLocalSpeechProfilesRoundTripAndMenuBarIconIsTemplate() {
        let settings = SettingsStore.shared
        let originalModel = settings.selectedSpeechModel
        let originalFastIDs = settings.cohereV2FastModeModelIDs
        let originalQuant = settings.selectedCohereV2MetalQuantization
        defer {
            settings.selectedSpeechModel = originalModel
            settings.cohereV2FastModeModelIDs = originalFastIDs
            settings.selectedCohereV2MetalQuantization = originalQuant
        }

        for profile in LocalSpeechProfile.allCases {
            profile.apply(to: settings)
            XCTAssertEqual(LocalSpeechProfile.current(from: settings), profile, "Profile \(profile) did not round-trip")
        }

        let icon = LocalSpeechMenuBarIcon.waveformTemplateImage()
        XCTAssertTrue(icon.isTemplate)
        XCTAssertEqual(icon.size, NSSize(width: 18, height: 18))
    }

    func testMiniThemeAdapterPersistenceFallbackAndProfileMetadata() throws {
        let settings = SettingsStore.shared
        let originalLayout = settings.localSpeechLayoutStyleID
        let originalTheme = settings.localSpeechThemeStyleID
        defer {
            settings.localSpeechLayoutStyleID = originalLayout
            settings.localSpeechThemeStyleID = originalTheme
        }

        // Unknown raw IDs fall back cleanly to Classic + Moonlit Iris
        XCTAssertEqual(LocalSpeechThemeAdapter.resolveLayout(from: "unknown-layout"), .classic)
        XCTAssertEqual(LocalSpeechThemeAdapter.resolveThemeStyle(from: "unknown-palette"), .moonlitIris)

        // Orthogonal Layout x Palette selection resolves and round-trips through SettingsBackupPayload
        settings.localSpeechLayoutStyleID = MiniLayoutStyle.expressive.rawValue
        settings.localSpeechThemeStyleID = MiniThemeStyle.iridescentDoll.rawValue

        let active = LocalSpeechThemeAdapter.currentTheme(from: settings)
        XCTAssertEqual(active.layout, .expressive)
        XCTAssertEqual(active.style, .iridescentDoll)

        let encoded = try JSONEncoder().encode(settings.makeBackupPayload())
        let decoded = try JSONDecoder().decode(SettingsBackupPayload.self, from: encoded)
        XCTAssertEqual(decoded.localSpeechLayoutStyleID, MiniLayoutStyle.expressive.rawValue)
        XCTAssertEqual(decoded.localSpeechThemeStyleID, MiniThemeStyle.iridescentDoll.rawValue)

        settings.localSpeechLayoutStyleID = MiniLayoutStyle.classic.rawValue
        settings.localSpeechThemeStyleID = MiniThemeStyle.plumRicePaper.rawValue
        try settings.restore(from: decoded)
        XCTAssertEqual(settings.localSpeechLayoutStyleID, MiniLayoutStyle.expressive.rawValue)
        XCTAssertEqual(settings.localSpeechThemeStyleID, MiniThemeStyle.iridescentDoll.rawValue)

        // All 6 profiles have unique editorial rail indices 01..06
        let indices = LocalSpeechProfile.allCases.map(\.railIndexLabel)
        XCTAssertEqual(indices, ["01", "02", "03", "04", "05", "06"])

        // Status mapping covers active, pending, ready, and idle states
        XCTAssertEqual(
            LocalSpeechThemeAdapter.statusPresentation(isRunning: true, isPreparingSwitch: false, isLoadingModel: false, isAsrReady: true),
            .init(label: "Listening", kind: .active, waveform: .listening)
        )
        XCTAssertEqual(
            LocalSpeechThemeAdapter.statusPresentation(isRunning: false, isPreparingSwitch: true, isLoadingModel: false, isAsrReady: true),
            .init(label: "Loading", kind: .pending, waveform: .finalizing)
        )
        XCTAssertEqual(
            LocalSpeechThemeAdapter.statusPresentation(isRunning: false, isPreparingSwitch: false, isLoadingModel: false, isAsrReady: true),
            .init(label: "Ready", kind: .ready, waveform: .idle)
        )
        XCTAssertEqual(
            LocalSpeechThemeAdapter.statusPresentation(isRunning: false, isPreparingSwitch: false, isLoadingModel: false, isAsrReady: false),
            .init(label: "Idle", kind: .idle, waveform: .idle)
        )

        for state in MiniWaveformState.allCases {
            let img = LocalSpeechMenuBarIcon.waveformTemplateImage(state: state)
            XCTAssertTrue(img.isTemplate)
            XCTAssertEqual(img.size, NSSize(width: 18, height: 18))
        }
    }
}
