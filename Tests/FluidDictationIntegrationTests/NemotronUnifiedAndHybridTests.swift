import AppKit
import Combine
import CoreML
@testable import FluidVoice_Debug
import MiniTheme
import SwiftUI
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

    func testRuntimeStatusObserverIgnoresHighFrequencyTranscriptionTicks() {
        let asr = ASRService()
        let observer = LocalSpeechRuntimeStatusObserver(asrService: asr)
        var emissionCount = 0
        let subscription = observer.objectWillChange.sink { _ in
            emissionCount += 1
        }
        defer {
            subscription.cancel()
            asr.isRunning = false
        }

        for index in 0..<25 {
            asr.partialTranscription = "partial \(index)"
        }
        for index in 0..<10 {
            asr.finalText = "final \(index)"
        }
        RunLoop.main.run(until: Date().addingTimeInterval(0.05))
        XCTAssertEqual(emissionCount, 0)

        asr.isRunning = true
        RunLoop.main.run(until: Date().addingTimeInterval(0.05))
        XCTAssertEqual(emissionCount, 1)
        XCTAssertEqual(observer.statusPresentation(isPreparingSwitch: false).kind, .active)
    }

    func testMiniThemeAdapterPersistenceFallbackAndProfileMetadata() throws {
        let settings = SettingsStore.shared
        let originalLayout = settings.localSpeechLayoutStyleID
        let originalTheme = settings.localSpeechThemeStyleID
        defer {
            settings.localSpeechLayoutStyleID = originalLayout
            settings.localSpeechThemeStyleID = originalTheme
        }

        // Legacy "expressive" ID migrates to V3.1 geometric; unknown IDs fall back cleanly
        XCTAssertEqual(LocalSpeechThemeAdapter.resolveLayout(from: "expressive"), .expressiveGeometric)
        XCTAssertEqual(LocalSpeechThemeAdapter.resolveLayout(from: "unknown-layout"), .classic)
        XCTAssertEqual(LocalSpeechThemeAdapter.resolveThemeStyle(from: "unknown-palette"), .moonlitIris)
        XCTAssertEqual(MiniLayoutStyle.allCases.count, 3)
        XCTAssertEqual(MiniThemeStyle.allCases.count, 8)
        XCTAssertTrue(MiniThemeStyle.allCases.contains(.electricCandy))
        XCTAssertTrue(MiniLayoutStyle.allCases.contains(.expressiveEditorial))

        // Existing legacy ID resolves to the migrated layout
        settings.localSpeechLayoutStyleID = "expressive"
        settings.localSpeechThemeStyleID = MiniThemeStyle.electricCandy.rawValue
        let migrated = LocalSpeechThemeAdapter.currentTheme(from: settings)
        XCTAssertEqual(migrated.layout, .expressiveGeometric)
        XCTAssertEqual(migrated.style, .electricCandy)

        // Every Layout x Palette pair resolves and round-trips through SettingsBackupPayload
        for layout in MiniLayoutStyle.allCases {
            for style in MiniThemeStyle.allCases {
                settings.localSpeechLayoutStyleID = layout.rawValue
                settings.localSpeechThemeStyleID = style.rawValue
                XCTAssertEqual(LocalSpeechThemeAdapter.resolveLayout(from: layout.rawValue), layout)
                XCTAssertEqual(LocalSpeechThemeAdapter.resolveThemeStyle(from: style.rawValue), style)

                let active = LocalSpeechThemeAdapter.currentTheme(from: settings)
                XCTAssertEqual(active.layout, layout)
                XCTAssertEqual(active.style, style)

                let encoded = try JSONEncoder().encode(settings.makeBackupPayload())
                let decoded = try JSONDecoder().decode(SettingsBackupPayload.self, from: encoded)
                XCTAssertEqual(decoded.localSpeechLayoutStyleID, layout.rawValue)
                XCTAssertEqual(decoded.localSpeechThemeStyleID, style.rawValue)

                settings.localSpeechLayoutStyleID = MiniLayoutStyle.classic.rawValue
                settings.localSpeechThemeStyleID = MiniThemeStyle.plumRicePaper.rawValue
                try settings.restore(from: decoded)
                XCTAssertEqual(settings.localSpeechLayoutStyleID, layout.rawValue)
                XCTAssertEqual(settings.localSpeechThemeStyleID, style.rawValue)
            }
        }

        // All 6 profiles have unique editorial rail indices 01..06
        let indices = LocalSpeechProfile.allCases.map(\.railIndexLabel)
        XCTAssertEqual(indices, ["01", "02", "03", "04", "05", "06"])

        // Graphic roles match Figma V3.1/V3.2 slots and fills exactly
        let graphics = LocalSpeechProfile.allCases.map { ($0, LocalSpeechThemeAdapter.graphicRoles(for: $0)) }
        XCTAssertEqual(graphics.map { $0.1.slotIndex }.sorted(), [0, 1, 2, 3, 4, 5])
        let expected: [LocalSpeechProfile: LocalSpeechThemeAdapter.ProfileGraphicRoles] = [
            .qualityCohere2: .init(slotIndex: 0, foreground: .surface, backplate: .accent, badge: .accent),
            .balancedCohereNano: .init(slotIndex: 1, foreground: .accentSecondary, backplate: .accentHighlight, badge: .surface),
            .turboFluidSpeechPro: .init(slotIndex: 2, foreground: .accentHighlight, backplate: .accent, badge: .surface),
            .turboGPUCohereNano: .init(slotIndex: 3, foreground: .surface, backplate: .accentSecondary, badge: .accentSecondary),
            .liveNemotronUnified: .init(slotIndex: 4, foreground: .surface, backplate: .accentHighlight, badge: .accentHighlight),
            .hybridLiveCohere2: .init(slotIndex: 5, foreground: .accent, backplate: .accentSecondary, badge: .accentHighlight),
        ]
        for profile in LocalSpeechProfile.allCases {
            XCTAssertEqual(LocalSpeechThemeAdapter.graphicRoles(for: profile), expected[profile])
            XCTAssertFalse(profile.subtitle.isEmpty)
            XCTAssertFalse(profile.summary.isEmpty)
        }

        // Both Local Speech surfaces size without collapsing across all 3 layouts
        let asr = ASRService()
        for layout in MiniLayoutStyle.allCases {
            settings.localSpeechLayoutStyleID = layout.rawValue
            settings.localSpeechThemeStyleID = MiniThemeStyle.moonlitIris.rawValue

            let popover = LocalSpeechMenuBarPopoverView(
                settings: settings,
                asrService: asr,
                onOpenSettings: {},
                onOpenShortcutSettings: {},
                onOpenClassicMenu: {},
                onQuit: {}
            )
            let popoverHost = NSHostingView(rootView: popover)
            popoverHost.frame = NSRect(x: 0, y: 0, width: 356, height: 700)
            popoverHost.layoutSubtreeIfNeeded()
            let popoverSize = popoverHost.fittingSize
            XCTAssertGreaterThan(popoverSize.width, 300, "Popover collapsed width in \(layout)")
            XCTAssertGreaterThan(popoverSize.height, 250, "Popover collapsed height in \(layout)")

            let settingsView = LocalSpeechSettingsView(
                settings: settings,
                asrService: asr,
                onOpenMainWindow: {},
                onOpenShortcutSettings: {}
            )
            let settingsHost = NSHostingView(rootView: settingsView)
            settingsHost.frame = NSRect(x: 0, y: 0, width: 960, height: 780)
            settingsHost.layoutSubtreeIfNeeded()
            let settingsSize = settingsHost.fittingSize
            XCTAssertGreaterThan(settingsSize.width, 900, "Settings view collapsed width in \(layout)")
            XCTAssertGreaterThan(settingsSize.height, 700, "Settings view collapsed height in \(layout)")
        }

        settings.localSpeechLayoutStyleID = MiniLayoutStyle.classic.rawValue
        settings.localSpeechThemeStyleID = MiniThemeStyle.moonlitIris.rawValue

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
        // Upstream ASRService retains isLoadingModel=true until first dictation even once ready
        XCTAssertEqual(
            LocalSpeechThemeAdapter.statusPresentation(isRunning: false, isPreparingSwitch: false, isLoadingModel: true, isAsrReady: true),
            .init(label: "Ready", kind: .ready, waveform: .idle)
        )
        XCTAssertEqual(
            LocalSpeechThemeAdapter.statusPresentation(isRunning: false, isPreparingSwitch: false, isLoadingModel: true, isAsrReady: false),
            .init(label: "Loading", kind: .pending, waveform: .finalizing)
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

    @MainActor
    func testLocalSpeechSettingsAllTabsAndThemedOverlayHostCleanly() {
        let settings = SettingsStore.shared
        let prevLayout = settings.localSpeechLayoutStyleID
        let prevStyle = settings.localSpeechThemeStyleID
        let prevThemedOverlay = settings.localSpeechThemedOverlay
        let prevShortcut = settings.hotkeyShortcut
        defer {
            settings.localSpeechLayoutStyleID = prevLayout
            settings.localSpeechThemeStyleID = prevStyle
            settings.localSpeechThemedOverlay = prevThemedOverlay
            LocalSpeechShortcutRecorder.applyShortcut(prevShortcut, to: settings)
        }

        // Verify localSpeechThemedOverlay round-trip persistence
        settings.localSpeechThemedOverlay = false
        XCTAssertFalse(settings.localSpeechThemedOverlay)
        settings.localSpeechThemedOverlay = true
        XCTAssertTrue(settings.localSpeechThemedOverlay)

        // Verify inline shortcut application updates both SettingsStore and GlobalHotkeyManager
        let customShortcut = HotkeyShortcut(keyCode: 49, modifierFlags: [.control])
        LocalSpeechShortcutRecorder.applyShortcut(customShortcut, to: settings)
        XCTAssertEqual(settings.hotkeyShortcut, customShortcut)

        let asr = ASRService()
        let router = LocalSpeechSettingsRouter()
        let tabIDs = ["profiles", "input", "overlay", "appearance"]

        for layout in MiniLayoutStyle.allCases {
            settings.localSpeechLayoutStyleID = layout.rawValue
            for style in [MiniThemeStyle.moonlitIris, .plumRicePaper, .electricCandy] {
                settings.localSpeechThemeStyleID = style.rawValue

                // Verify themed overlay background and preview card host with non-zero geometry
                let theme = LocalSpeechThemeAdapter.currentTheme(from: settings)
                let overlayBG = MiniThemedOverlayBackground(
                    layout: theme.layout,
                    palette: theme.palette,
                    isDarkStyle: theme.style.preferredColorScheme == .dark,
                    cornerRadius: 14,
                    castsShadow: true,
                    showsBorder: true,
                    isPill: false
                )
                let bgHost = NSHostingView(rootView: overlayBG.frame(width: 280, height: 64))
                bgHost.frame = NSRect(x: 0, y: 0, width: 280, height: 64)
                bgHost.layoutSubtreeIfNeeded()
                XCTAssertEqual(bgHost.fittingSize.width, 280, accuracy: 1.0)

                let accentColor = LocalSpeechThemeAdapter.overlayAccentColor(for: .dictation, settings: settings)
                XCTAssertNotNil(accentColor)
            }

            // Host all 4 LocalSpeechSettingsView tabs under each layout
            settings.localSpeechThemeStyleID = MiniThemeStyle.electricCandy.rawValue
            for tabID in tabIDs {
                router.selectedTab = tabID
                let view = LocalSpeechSettingsView(
                    settings: settings,
                    asrService: asr,
                    router: router,
                    onOpenMainWindow: {},
                    onOpenShortcutSettings: {}
                )
                let host = NSHostingView(rootView: view)
                host.frame = NSRect(x: 0, y: 0, width: 960, height: 780)
                host.layoutSubtreeIfNeeded()
                XCTAssertGreaterThan(host.fittingSize.width, 900, "Settings tab \(tabID) collapsed width in \(layout)")
                XCTAssertGreaterThan(host.fittingSize.height, 700, "Settings tab \(tabID) collapsed height in \(layout)")
            }
        }
    }

    @MainActor
    func testLocalSpeechShortcutRecorderEncodingMatchesHotkeyManager() {
        let settings = SettingsStore.shared
        let previousShortcuts = settings.primaryDictationShortcuts
        defer {
            settings.primaryDictationShortcuts = previousShortcuts
            AppServices.shared.hotkeyManager.updatePrimaryShortcuts(settings.primaryDictationShortcuts)
        }

        // Default push-to-talk is the Right Option modifier-only tap
        let defaultShortcut = LocalSpeechShortcutRecorder.defaultShortcut
        XCTAssertEqual(defaultShortcut, HotkeyShortcut(keyCode: 61, modifierFlags: []))
        XCTAssertTrue(defaultShortcut.isModifierOnlyShortcut)
        XCTAssertEqual(defaultShortcut.normalizedModifierKeyCodes, [61])
        XCTAssertEqual(defaultShortcut.expectedModifierFlags ?? [], [.option])

        // Modifier-only capture normalizes chord order like upstream and drives the manager state machine
        let chord = LocalSpeechShortcutRecorder.modifierOnlyShortcut(keyCodes: [56, 61])
        XCTAssertEqual(chord.normalizedModifierKeyCodes, [61, 56])
        XCTAssertEqual(chord.expectedModifierFlags ?? [], [.option, .shift])
        let started = ModifierOnlyShortcutFlagsDecision.evaluate(
            shortcut: chord,
            holdModeType: .transcription,
            isEnabled: true,
            keyCode: 61,
            modifiers: [.option, .shift],
            state: ModifierOnlyShortcutTrackingState(
                pressedModifierKeyCodes: [61, 56],
                activeModifierOnlyType: nil,
                activeModifierOnlyShortcut: nil,
                otherKeyPressedDuringModifier: false,
                isModeKeyPressed: false
            )
        )
        XCTAssertEqual(started.outcome, .start)
        XCTAssertEqual(started.activeModifierOnlyType, .transcription)
        XCTAssertEqual(started.activeModifierOnlyShortcut, chord)

        let finished = ModifierOnlyShortcutFlagsDecision.evaluate(
            shortcut: chord,
            holdModeType: .transcription,
            isEnabled: true,
            keyCode: 61,
            modifiers: [.shift],
            state: ModifierOnlyShortcutTrackingState(
                pressedModifierKeyCodes: [56],
                activeModifierOnlyType: .transcription,
                activeModifierOnlyShortcut: chord,
                otherKeyPressedDuringModifier: false,
                isModeKeyPressed: false
            )
        )
        XCTAssertEqual(finished.outcome, .finish(wasCleanPress: true))

        // Combo capture round-trips through settings and the live shared manager
        let combo = LocalSpeechShortcutRecorder.keyShortcut(keyCode: 15, modifierFlags: [.option])
        XCTAssertFalse(combo.requiresModifierForRecording)
        XCTAssertTrue(combo.matches(keyCode: 15, modifiers: [.option]))
        XCTAssertFalse(combo.matches(keyCode: 15, modifiers: [.option, .shift]))
        LocalSpeechShortcutRecorder.applyShortcut(combo, to: settings)
        XCTAssertEqual(settings.primaryDictationShortcuts, [combo])
        XCTAssertEqual(AppServices.shared.hotkeyManager.primaryShortcuts, [combo])

        // Bare letter keys are rejected by the recorder instead of being silently dropped by settings
        XCTAssertTrue(LocalSpeechShortcutRecorder.keyShortcut(keyCode: 15, modifierFlags: []).requiresModifierForRecording)
    }

    @MainActor
    func testGlobalHotkeyRecoveryHooksAndWindowlessMinimalBootstrap() {
        // Recovery matrix: retry only when trusted, disabled, and no attempt is already running
        XCTAssertFalse(GlobalHotkeyManager.shouldAttemptEventTapRecovery(isTrusted: false, isTapEnabled: false, isInitializing: false))
        XCTAssertFalse(GlobalHotkeyManager.shouldAttemptEventTapRecovery(isTrusted: true, isTapEnabled: true, isInitializing: false))
        XCTAssertFalse(GlobalHotkeyManager.shouldAttemptEventTapRecovery(isTrusted: true, isTapEnabled: false, isInitializing: true))
        XCTAssertTrue(GlobalHotkeyManager.shouldAttemptEventTapRecovery(isTrusted: true, isTapEnabled: false, isInitializing: false))

        // Minimal-mode callback binding installs immediately without any main window being revealed
        let asr = ASRService()
        let manager = GlobalHotkeyManager(
            asrService: asr,
            primaryShortcuts: [LocalSpeechShortcutRecorder.defaultShortcut],
            promptModeShortcut: SettingsStore.shared.promptModeHotkeyShortcut,
            commandModeShortcut: nil,
            rewriteModeShortcut: SettingsStore.shared.rewriteModeHotkeyShortcut,
            promptModeShortcutEnabled: false,
            commandModeShortcutEnabled: false,
            rewriteModeShortcutEnabled: false
        )
        var installed = false
        let windowID = UUID()
        manager.preferWindowActions(for: windowID) { installed = true }
        XCTAssertTrue(installed)
        XCTAssertEqual(manager.windowOwner, windowID)

        // Shortcut updates before the tap exists keep manager state consistent and request recovery
        let combo = LocalSpeechShortcutRecorder.keyShortcut(keyCode: 15, modifierFlags: [.option])
        manager.updatePrimaryShortcuts([combo])
        XCTAssertEqual(manager.primaryShortcuts, [combo])
    }
}
