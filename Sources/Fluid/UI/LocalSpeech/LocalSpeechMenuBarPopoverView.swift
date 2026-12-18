import AppKit
import MiniTheme
import SwiftUI

/// Thin `MiniTheme`-powered menu bar quick-switcher over FluidVoice's 6 Local Speech profiles.
struct LocalSpeechMenuBarPopoverView: View {
    @ObservedObject var settings: SettingsStore
    let asrService: ASRService
    let onOpenSettings: () -> Void
    let onOpenShortcutSettings: () -> Void
    let onOpenClassicMenu: () -> Void
    let onQuit: () -> Void

    @StateObject private var runtimeStatus: LocalSpeechRuntimeStatusObserver
    @State private var installedProfiles: Set<LocalSpeechProfile>
    @State private var isPreparingSwitch: Bool = false
    @State private var showAppearanceDrawer: Bool = false

    @MainActor
    init(
        settings: SettingsStore,
        asrService: ASRService,
        onOpenSettings: @escaping () -> Void,
        onOpenShortcutSettings: @escaping () -> Void,
        onOpenClassicMenu: @escaping () -> Void,
        onQuit: @escaping () -> Void
    ) {
        self.settings = settings
        self.asrService = asrService
        self.onOpenSettings = onOpenSettings
        self.onOpenShortcutSettings = onOpenShortcutSettings
        self.onOpenClassicMenu = onOpenClassicMenu
        self.onQuit = onQuit
        _runtimeStatus = StateObject(wrappedValue: LocalSpeechRuntimeStatusObserver(asrService: asrService))
        _installedProfiles = State(initialValue: LocalSpeechThemeAdapter.snapshotInstalledProfiles())
    }

    private var theme: MiniTheme {
        LocalSpeechThemeAdapter.currentTheme(from: self.settings)
    }

    private var activeProfile: LocalSpeechProfile? {
        LocalSpeechProfile.current(from: self.settings)
    }

    private var status: LocalSpeechThemeAdapter.StatusPresentation {
        self.runtimeStatus.statusPresentation(isPreparingSwitch: self.isPreparingSwitch)
    }

    private var railSpacing: CGFloat {
        if self.theme.layout == .expressiveEditorial {
            return 8
        }
        return self.theme.layout.isExpressive ? 6 : 3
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

            VStack(spacing: self.railSpacing) {
                ForEach(LocalSpeechProfile.allCases) { profile in
                    let roles = LocalSpeechThemeAdapter.graphicRoles(for: profile)
                    MiniRailRow(
                        slotIndex: roles.slotIndex,
                        indexLabel: self.theme.layout.isExpressive ? profile.railIndexLabel : nil,
                        title: profile.title,
                        badge: profile.hardwareBadge,
                        foregroundRole: roles.foreground,
                        backplateRole: roles.backplate,
                        badgeRole: roles.badge,
                        isSelected: self.activeProfile == profile,
                        isCompact: true,
                        isDimmed: !self.installedProfiles.isEmpty && !self.installedProfiles.contains(profile)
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
                        MiniSegmentedChoice(
                            options: [
                                MiniChoiceOption(id: SettingsStore.CohereV2TranscriptMode.clean.rawValue, label: "Clean"),
                                MiniChoiceOption(id: SettingsStore.CohereV2TranscriptMode.verbatim.rawValue, label: "Verbatim"),
                            ],
                            selectedID: self.settings.selectedCohereV2TranscriptMode.rawValue
                        ) { selectedID in
                            guard let mode = SettingsStore.CohereV2TranscriptMode(rawValue: selectedID) else { return }
                            self.settings.selectedCohereV2TranscriptMode = mode
                        }
                        .frame(width: 190)
                        .help("Select native Cohere Clean vs Verbatim mode")
                    }
                }

                if self.activeProfile?.supportsUnifiedLatencyTier == true {
                    MiniControlRow("Streaming Window") {
                        MiniSegmentedChoice(
                            options: [
                                MiniChoiceOption(id: SettingsStore.NemotronUnifiedLatencyTier.low560ms.rawValue, label: "560ms"),
                                MiniChoiceOption(id: SettingsStore.NemotronUnifiedLatencyTier.balanced1120ms.rawValue, label: "1120ms"),
                            ],
                            selectedID: self.settings.selectedNemotronUnifiedLatencyTier.rawValue
                        ) { selectedID in
                            guard let tier = SettingsStore.NemotronUnifiedLatencyTier(rawValue: selectedID),
                                  tier != self.settings.selectedNemotronUnifiedLatencyTier
                            else { return }
                            self.settings.selectedNemotronUnifiedLatencyTier = tier
                            self.reloadProvider()
                        }
                        .frame(width: 190)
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
        .frame(width: 356)
        .background(p.window.color)
        .miniTheme(self.theme)
        .preferredColorScheme(self.theme.style.preferredColorScheme)
        .onAppear {
            self.installedProfiles = LocalSpeechThemeAdapter.snapshotInstalledProfiles()
        }
        .onChange(of: self.runtimeStatus.diskRevision) { _, _ in
            self.installedProfiles = LocalSpeechThemeAdapter.snapshotInstalledProfiles()
        }
    }

    private func footerRow(palette: MiniPaletteTokens) -> some View {
        HStack(spacing: 10) {
            Button("Local Speech...", action: self.onOpenSettings)
                .buttonStyle(.plain)
                .font(self.theme.typography.footerAction)
                .foregroundStyle(palette.muted.color)

            Button(self.showAppearanceDrawer ? "Hide Theme" : "Theme") {
                self.showAppearanceDrawer.toggle()
            }
            .buttonStyle(.plain)
            .font(self.theme.typography.footerAction)
            .foregroundStyle(self.showAppearanceDrawer ? palette.accent.color : palette.muted.color)

            Button("Full Menu", action: self.onOpenClassicMenu)
                .buttonStyle(.plain)
                .font(self.theme.typography.footerAction)
                .foregroundStyle(palette.muted.color)

            Spacer()

            Button("Quit", action: self.onQuit)
                .buttonStyle(.plain)
                .font(self.theme.typography.footerAction)
                .foregroundStyle(palette.muted.color)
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
            defer {
                self.isPreparingSwitch = false
                self.installedProfiles = LocalSpeechThemeAdapter.snapshotInstalledProfiles()
            }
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
