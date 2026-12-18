import Foundation
import MiniTheme
import SwiftUI

/// Thin application-side adapter mapping FluidVoice's settings, 6 STT profiles,
/// and runtime ASR state onto the domain-agnostic `MiniTheme` design toolkit.
enum LocalSpeechThemeAdapter {
    static let defaultLayout: MiniLayoutStyle = .classic
    static let defaultThemeStyle: MiniThemeStyle = .moonlitIris

    static func resolveLayout(from rawID: String) -> MiniLayoutStyle {
        MiniLayoutStyle(rawValue: rawID) ?? self.defaultLayout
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
        if isPreparingSwitch || isLoadingModel {
            return StatusPresentation(label: "Loading", kind: .pending, waveform: .finalizing)
        }
        if isAsrReady {
            return StatusPresentation(label: "Ready", kind: .ready, waveform: .idle)
        }
        return StatusPresentation(label: "Idle", kind: .idle, waveform: .idle)
    }
}

extension LocalSpeechProfile {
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
