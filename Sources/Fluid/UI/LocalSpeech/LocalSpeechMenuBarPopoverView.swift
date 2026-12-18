import AppKit
import MiniTheme
import SwiftUI

/// Thin `MiniTheme`-powered menu bar quick-switcher over FluidVoice's 6 Local Speech profiles.
struct LocalSpeechMenuBarPopoverView: View {
    @ObservedObject var settings: SettingsStore
    @ObservedObject var asrService: ASRService
    let onOpenSettings: () -> Void
    let onOpenShortcutSettings: () -> Void
    let onOpenClassicMenu: () -> Void
    let onQuit: () -> Void

    @State private var isPreparingSwitch: Bool = false
    @State private var showAppearanceDrawer: Bool = false

    private var theme: MiniTheme {
        LocalSpeechThemeAdapter.currentTheme(from: self.settings)
    }

    private var activeProfile: LocalSpeechProfile? {
        LocalSpeechProfile.current(from: self.settings)
    }

    private var status: LocalSpeechThemeAdapter.StatusPresentation {
        LocalSpeechThemeAdapter.statusPresentation(
            isRunning: self.asrService.isRunning,
            isPreparingSwitch: self.isPreparingSwitch,
            isLoadingModel: self.asrService.isLoadingModel,
            isAsrReady: self.asrService.isAsrReady
        )
    }

    var body: some View {
        let p = self.theme.palette

        VStack(alignment: .leading, spacing: 11) {
            MiniHeaderBar(
                title: "Local Speech",
                statusLabel: self.status.label,
                statusKind: self.status.kind,
                waveformState: self.status.waveform
            )

            VStack(spacing: self.theme.layout == .expressive ? 5 : 3) {
                ForEach(LocalSpeechProfile.allCases) { profile in
                    MiniRailRow(
                        indexLabel: self.theme.layout == .expressive ? profile.railIndexLabel : nil,
                        title: profile.title,
                        badge: profile.hardwareBadge,
                        isSelected: self.activeProfile == profile,
                        isDimmed: !profile.isInstalled
                    ) {
                        self.selectProfile(profile)
                    }
                }
            }

            MiniDivider()
                .padding(.vertical, 1)

            VStack(spacing: 8) {
                MiniControlRow("Push-to-talk") {
                    MiniKeycap(self.settings.hotkeyShortcut.displayString, action: self.onOpenShortcutSettings)
                        .help("Configure dictation shortcut")
                }

                if self.activeProfile?.supportsCohereTranscriptMode == true {
                    MiniControlRow("Transcript Mode") {
                        let isClean = self.settings.selectedCohereV2TranscriptMode == .clean
                        MiniTogglePill(label: isClean ? "Clean" : "Verbatim", isActive: isClean) {
                            self.settings.selectedCohereV2TranscriptMode = isClean ? .verbatim : .clean
                        }
                        .help("Toggle native Cohere Clean vs Verbatim mode")
                    }
                }

                if self.activeProfile?.supportsUnifiedLatencyTier == true {
                    MiniControlRow("Streaming Window") {
                        MiniTogglePill(
                            label: self.settings.selectedNemotronUnifiedLatencyTier.shortLabel,
                            isActive: true,
                            monospaced: true
                        ) {
                            let next: SettingsStore.NemotronUnifiedLatencyTier =
                                self.settings.selectedNemotronUnifiedLatencyTier == .low560ms ? .balanced1120ms : .low560ms
                            self.settings.selectedNemotronUnifiedLatencyTier = next
                            self.reloadProvider()
                        }
                        .help("Switch Nemotron Unified streaming latency tier (560ms vs 1120ms)")
                    }
                }

                MiniControlRow("Text Post-Processing") {
                    MiniTogglePill(
                        label: self.settings.enableAIProcessing ? "On" : "Off",
                        isActive: self.settings.enableAIProcessing
                    ) {
                        self.settings.enableAIProcessing.toggle()
                    }
                    .help("Toggle LLM post-processing after transcription")
                }
            }

            if self.showAppearanceDrawer {
                MiniDivider()
                MiniAppearancePicker(
                    layout: LocalSpeechThemeAdapter.layoutBinding(for: self.settings),
                    style: LocalSpeechThemeAdapter.themeStyleBinding(for: self.settings),
                    compact: true
                )
            }

            MiniDivider()

            self.footerRow(palette: p)
        }
        .padding(.horizontal, 15)
        .padding(.vertical, 14)
        .frame(width: 326)
        .background(p.surface.color)
        .miniTheme(self.theme)
        .preferredColorScheme(self.theme.style.preferredColorScheme)
    }

    private func footerRow(palette: MiniPaletteTokens) -> some View {
        HStack(spacing: 10) {
            Button("Settings...", action: self.onOpenSettings)
                .buttonStyle(.plain)
                .font(self.theme.typography.footerAction)
                .foregroundStyle(palette.inkSecondary.color)

            Button(self.showAppearanceDrawer ? "Hide Theme" : "Theme") {
                self.showAppearanceDrawer.toggle()
            }
            .buttonStyle(.plain)
            .font(self.theme.typography.footerAction)
            .foregroundStyle(self.showAppearanceDrawer ? palette.accentPrimary.color : palette.inkSecondary.color)

            Button("Full Menu", action: self.onOpenClassicMenu)
                .buttonStyle(.plain)
                .font(self.theme.typography.footerAction)
                .foregroundStyle(palette.inkSecondary.color)

            Spacer()

            Button("Quit", action: self.onQuit)
                .buttonStyle(.plain)
                .font(self.theme.typography.footerAction)
                .foregroundStyle(palette.inkMuted.color)
        }
    }

    // MARK: - Actions

    private func selectProfile(_ profile: LocalSpeechProfile) {
        guard !self.asrService.isRunning else { return }
        profile.apply(to: self.settings)
        self.reloadProvider()
    }

    private func reloadProvider() {
        self.asrService.resetTranscriptionProvider()
        self.isPreparingSwitch = true
        Task {
            defer { self.isPreparingSwitch = false }
            do {
                try await self.asrService.ensureAsrReady(source: .settings)
            } catch {
                DebugLogger.shared.warning(
                    "LocalSpeech popover model switch failed: \(error.localizedDescription)",
                    source: "LocalSpeechPopover"
                )
            }
        }
    }
}
