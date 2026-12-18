import Combine
import Foundation
import MiniTheme
import SwiftUI

/// Thin application-side adapter mapping FluidVoice's settings, 6 STT profiles,
/// and runtime ASR state onto the domain-agnostic `MiniTheme` design toolkit.
enum LocalSpeechThemeAdapter {
    static let defaultLayout: MiniLayoutStyle = .classic
    static let defaultThemeStyle: MiniThemeStyle = .moonlitIris

    static func resolveLayout(from rawID: String) -> MiniLayoutStyle {
        MiniLayoutStyle.fromStoredID(rawID)
    }

    static func resolveThemeStyle(from rawID: String) -> MiniThemeStyle {
        MiniThemeStyle(rawValue: rawID) ?? self.defaultThemeStyle
    }

    @MainActor
    static func currentTheme(from settings: SettingsStore) -> MiniTheme {
        MiniTheme(
            layout: self.resolveLayout(from: settings.localSpeechLayoutStyleID),
            style: self.resolveThemeStyle(from: settings.localSpeechThemeStyleID)
        )
    }

    @MainActor
    static func layoutBinding(for settings: SettingsStore) -> Binding<MiniLayoutStyle> {
        Binding(
            get: { self.resolveLayout(from: settings.localSpeechLayoutStyleID) },
            set: { settings.localSpeechLayoutStyleID = $0.rawValue }
        )
    }

    @MainActor
    static func themeStyleBinding(for settings: SettingsStore) -> Binding<MiniThemeStyle> {
        Binding(
            get: { self.resolveThemeStyle(from: settings.localSpeechThemeStyleID) },
            set: { settings.localSpeechThemeStyleID = $0.rawValue }
        )
    }

    struct ProfileGraphicRoles: Equatable, Sendable {
        let slotIndex: Int
        let foreground: MiniPaletteTokens.GraphicFillRole
        let backplate: MiniPaletteTokens.GraphicFillRole
        let badge: MiniPaletteTokens.GraphicFillRole
    }

    /// Figma V3.1/V3.2 graphic role mapping for each Local Speech profile slot.
    static func graphicRoles(for profile: LocalSpeechProfile) -> ProfileGraphicRoles {
        switch profile {
        case .qualityCohere2:
            return ProfileGraphicRoles(slotIndex: 0, foreground: .surface, backplate: .accent, badge: .accent)
        case .balancedCohereNano:
            return ProfileGraphicRoles(slotIndex: 1, foreground: .accentSecondary, backplate: .accentHighlight, badge: .surface)
        case .turboFluidSpeechPro:
            return ProfileGraphicRoles(slotIndex: 2, foreground: .accentHighlight, backplate: .accent, badge: .surface)
        case .turboGPUCohereNano:
            return ProfileGraphicRoles(slotIndex: 3, foreground: .surface, backplate: .accentSecondary, badge: .accentSecondary)
        case .liveNemotronUnified:
            return ProfileGraphicRoles(slotIndex: 4, foreground: .surface, backplate: .accentHighlight, badge: .accentHighlight)
        case .hybridLiveCohere2:
            return ProfileGraphicRoles(slotIndex: 5, foreground: .accent, backplate: .accentSecondary, badge: .accentHighlight)
        }
    }

    struct StatusPresentation: Equatable, Sendable {
        let label: String
        let kind: MiniStatusKind
        let waveform: MiniWaveformState
    }

    static func statusPresentation(
        isRunning: Bool,
        isPreparingSwitch: Bool,
        isLoadingModel: Bool,
        isAsrReady: Bool
    ) -> StatusPresentation {
        if isRunning {
            return StatusPresentation(label: "Listening", kind: .active, waveform: .listening)
        }
        if isPreparingSwitch {
            return StatusPresentation(label: "Loading", kind: .pending, waveform: .finalizing)
        }
        // ASRService keeps `isLoadingModel = true` until the first dictation warms up, even after
        // `isAsrReady` becomes true; treat a ready model as Ready so the badge never stalls on Loading.
        if isAsrReady {
            return StatusPresentation(label: "Ready", kind: .ready, waveform: .idle)
        }
        if isLoadingModel {
            return StatusPresentation(label: "Loading", kind: .pending, waveform: .finalizing)
        }
        return StatusPresentation(label: "Idle", kind: .idle, waveform: .idle)
    }

    /// Scans installed Local Speech profiles once on demand so views never touch the file system inside `body`.
    @MainActor
    static func snapshotInstalledProfiles() -> Set<LocalSpeechProfile> {
        Set(LocalSpeechProfile.allCases.filter { $0.isInstalled })
    }

    /// Resolves the waveform / mode accent color for the live dictation overlay.
    /// Falls back to upstream `OverlayMode.notchColor` when MiniTheme overlay styling is disabled.
    @MainActor
    static func overlayAccentColor(for mode: OverlayMode, settings: SettingsStore) -> Color {
        guard settings.localSpeechThemedOverlay else {
            return mode.notchColor
        }
        let palette = self.currentTheme(from: settings).palette
        switch mode {
        case .dictation:
            return palette.accent.color
        case .edit, .rewrite, .write:
            return palette.accentSecondary.color
        case .command:
            return palette.accentHighlight.color
        }
    }
}

/// Shared navigation router for opening `LocalSpeechSettingsView` directly on a specific tab
/// (e.g. clicking the Push-to-talk keycap in the menu bar popover jumps to `Input & Access`).
@MainActor
final class LocalSpeechSettingsRouter: ObservableObject {
    static let shared = LocalSpeechSettingsRouter()
    @Published var selectedTab: String = "profiles"
}

/// Observes only the low-frequency runtime status fields of `ASRService`.
/// High-frequency mutations such as live partial text, final text, and download progress
/// never publish through this object, so menu bar and settings views stay idle while dictating.
@MainActor
final class LocalSpeechRuntimeStatusObserver: ObservableObject {
    @Published private(set) var isRunning: Bool
    @Published private(set) var isLoadingModel: Bool
    @Published private(set) var isAsrReady: Bool
    @Published private(set) var diskRevision: Int = 0

    private var cancellables = Set<AnyCancellable>()

    init(asrService: ASRService) {
        self.isRunning = asrService.isRunning
        self.isLoadingModel = asrService.isLoadingModel
        self.isAsrReady = asrService.isAsrReady

        asrService.$isRunning
            .removeDuplicates()
            .sink { [weak self] value in
                guard let self else { return }
                if self.isRunning != value {
                    self.isRunning = value
                }
            }
            .store(in: &self.cancellables)

        asrService.$isLoadingModel
            .removeDuplicates()
            .sink { [weak self] value in
                guard let self else { return }
                if self.isLoadingModel != value {
                    self.isLoadingModel = value
                }
            }
            .store(in: &self.cancellables)

        asrService.$isAsrReady
            .removeDuplicates()
            .sink { [weak self] value in
                guard let self else { return }
                if self.isAsrReady != value {
                    self.isAsrReady = value
                }
            }
            .store(in: &self.cancellables)

        asrService.$modelsExistOnDisk
            .removeDuplicates()
            .dropFirst()
            .sink { [weak self] _ in
                guard let self else { return }
                self.diskRevision += 1
            }
            .store(in: &self.cancellables)
    }

    func statusPresentation(isPreparingSwitch: Bool) -> LocalSpeechThemeAdapter.StatusPresentation {
        LocalSpeechThemeAdapter.statusPresentation(
            isRunning: self.isRunning,
            isPreparingSwitch: isPreparingSwitch,
            isLoadingModel: self.isLoadingModel,
            isAsrReady: self.isAsrReady
        )
    }
}

extension LocalSpeechProfile {
    /// Concise runtime description grounded in the profile backend and hardware placement.
    var subtitle: String {
        switch self {
        case .qualityCohere2: return "Cohere 2B Q8 on Metal GPU"
        case .balancedCohereNano: return "Cohere Nano INT8 on Apple Neural Engine"
        case .turboFluidSpeechPro: return "Fluid Speech Pro INT8 on ANE"
        case .turboGPUCohereNano: return "Cohere Nano Q8 on Metal GPU"
        case .liveNemotronUnified: return "Nemotron Unified 0.6B streaming on ANE"
        case .hybridLiveCohere2: return "Nemotron live partials + Cohere 2B Metal final pass"
        }
    }

    /// One-sentence factual guidance on when this profile fits.
    var summary: String {
        switch self {
        case .qualityCohere2:
            return "Highest-accuracy dictation with a Cohere 2B Q8 final pass on the Metal GPU after speech ends."
        case .balancedCohereNano:
            return "Low-power balanced dictation using Cohere Nano INT8 on the Apple Neural Engine."
        case .turboFluidSpeechPro:
            return "Fast short-utterance dictation using Fluid Speech Pro INT8 on the Apple Neural Engine."
        case .turboGPUCohereNano:
            return "Fast Cohere Nano dictation using Q8 weights on the Metal GPU path."
        case .liveNemotronUnified:
            return "Streaming live partials from Nemotron Unified 0.6B INT8 on the Apple Neural Engine with 560 ms or 1120 ms windows."
        case .hybridLiveCohere2:
            return "Live Nemotron Unified partials on ANE refined by a Cohere 2B Q8 final pass on the Metal GPU."
        }
    }

    /// Two-digit editorial rail index (`01`..`06`) for expressive layout framing.
    var railIndexLabel: String {
        switch self {
        case .qualityCohere2: return "01"
        case .balancedCohereNano: return "02"
        case .turboFluidSpeechPro: return "03"
        case .turboGPUCohereNano: return "04"
        case .liveNemotronUnified: return "05"
        case .hybridLiveCohere2: return "06"
        }
    }
}
