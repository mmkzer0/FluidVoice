import AppKit
import ApplicationServices
import AVFoundation
import MiniTheme
import SwiftUI

/// Dedicated `MiniTheme`-powered Local Speech settings window supporting all 3 layouts x 8 palettes.
struct LocalSpeechSettingsView: View {
    @ObservedObject var settings: SettingsStore
    let asrService: ASRService
    let onOpenMainWindow: () -> Void
    let onOpenShortcutSettings: () -> Void

    @StateObject private var runtimeStatus: LocalSpeechRuntimeStatusObserver
    @State private var installedProfiles: Set<LocalSpeechProfile>
    @State private var selectedTab: String = "profiles"
    @State private var isPreparingSwitch: Bool = false
    @State private var hasMicPermission: Bool
    @State private var hasAccessibilityPermission: Bool

    @MainActor
    init(
        settings: SettingsStore,
        asrService: ASRService,
        onOpenMainWindow: @escaping () -> Void,
        onOpenShortcutSettings: @escaping () -> Void
    ) {
        self.settings = settings
        self.asrService = asrService
        self.onOpenMainWindow = onOpenMainWindow
        self.onOpenShortcutSettings = onOpenShortcutSettings
        _runtimeStatus = StateObject(wrappedValue: LocalSpeechRuntimeStatusObserver(asrService: asrService))
        _installedProfiles = State(initialValue: LocalSpeechThemeAdapter.snapshotInstalledProfiles())
        _hasMicPermission = State(initialValue: AVCaptureDevice.authorizationStatus(for: .audio) == .authorized)
        _hasAccessibilityPermission = State(initialValue: AXIsProcessTrusted())
    }

    private let tabs: [MiniNavTabItem] = [
        MiniNavTabItem(id: "profiles", title: "Profiles"),
        MiniNavTabItem(id: "appearance", title: "Appearance"),
    ]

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
            return 14
        }
        return self.theme.layout.isExpressive ? 10 : 3
    }

    var body: some View {
        let p = self.theme.palette

        VStack(alignment: .leading, spacing: 14) {
            self.headerRow()

            if self.theme.layout == .classic {
                HStack(alignment: .top, spacing: 18) {
                    self.classicSidebar(palette: p)
                    self.mainColumn()
                }
            } else {
                self.mainColumn()
            }
        }
        .padding(.horizontal, 22)
        .padding(.vertical, 18)
        .frame(minWidth: 920, minHeight: 740, alignment: .topLeading)
        .background(p.window.color)
        .miniTheme(self.theme)
        .preferredColorScheme(self.theme.style.preferredColorScheme)
        .onAppear {
            self.installedProfiles = LocalSpeechThemeAdapter.snapshotInstalledProfiles()
            self.refreshPermissions()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            self.refreshPermissions()
        }
        .onChange(of: self.runtimeStatus.diskRevision) { _, _ in
            self.installedProfiles = LocalSpeechThemeAdapter.snapshotInstalledProfiles()
        }
    }

    private func headerRow() -> some View {
        HStack(alignment: .center, spacing: 14) {
            MiniTitleBanner(
                title: "Local Speech",
                eyebrow: "FluidVoice · Profiles",
                statusLabel: self.status.label,
                statusSubtitle: self.activeProfile?.title,
                statusKind: self.status.kind
            )

            MiniTogglePill(label: "Open Full App", isActive: false) {
                self.onOpenMainWindow()
            }
            .help("Open the full FluidVoice window")
        }
    }

    private func classicSidebar(palette: MiniPaletteTokens) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(self.tabs) { tab in
                let isActive = tab.id == self.selectedTab
                Button {
                    self.selectedTab = tab.id
                } label: {
                    Text(tab.title)
                        .font(self.theme.typography.stripTitle(selected: isActive))
                        .foregroundStyle(isActive ? palette.ink.color : palette.muted.color)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .fill(isActive ? palette.accentSurface.color : Color.clear)
                        )
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
            Spacer(minLength: 0)
        }
        .frame(width: 128, alignment: .leading)
    }

    private func mainColumn() -> some View {
        VStack(alignment: .leading, spacing: 14) {
            if self.theme.layout.isExpressive {
                MiniNavTabStrip(
                    items: self.tabs,
                    selectedID: self.selectedTab
                ) { tabID in
                    self.selectedTab = tabID
                }
                .padding(.top, self.theme.layout == .expressiveEditorial ? 18 : 6)
            }

            Group {
                if self.selectedTab == "profiles" {
                    self.profilesTab()
                } else {
                    self.appearanceTab()
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)

            self.bottomBar()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    // MARK: - Profiles Tab

    private func profilesTab() -> some View {
        HStack(alignment: .top, spacing: 20) {
            self.profileRail()
            self.dossierColumn()
        }
        .frame(maxWidth: .infinity, alignment: .topLeading)
    }

    private func profileRail() -> some View {
        VStack(spacing: self.railSpacing) {
            ForEach(LocalSpeechProfile.allCases) { profile in
                let roles = LocalSpeechThemeAdapter.graphicRoles(for: profile)
                MiniRailRow(
                    slotIndex: roles.slotIndex,
                    indexLabel: "P\(profile.railIndexLabel)",
                    title: profile.title,
                    subtitle: profile.subtitle,
                    badge: profile.hardwareBadge,
                    foregroundRole: roles.foreground,
                    backplateRole: roles.backplate,
                    badgeRole: roles.badge,
                    isSelected: self.activeProfile == profile,
                    isDimmed: !self.installedProfiles.contains(profile)
                ) {
                    self.selectProfile(profile)
                }
            }
        }
        .frame(width: 368)
    }

    @ViewBuilder
    private func dossierColumn() -> some View {
        let p = self.theme.palette
        if let profile = self.activeProfile {
            MiniDossierPanel(
                title: profile.title,
                subtitle: profile.subtitle,
                selectedBadge: profile.hardwareBadge
            ) {
                VStack(alignment: .leading, spacing: 12) {
                    Text(profile.summary)
                        .font(self.theme.typography.rowSubtitle)
                        .foregroundStyle(p.muted.color)
                        .fixedSize(horizontal: false, vertical: true)

                    Text(self.installedProfiles.contains(profile)
                        ? "Installed locally"
                        : "Not yet downloaded - open Speech & AI in Full App")
                        .font(self.theme.typography.footerAction)
                        .foregroundStyle(self.installedProfiles.contains(profile) ? p.ready.color : p.muted.color)

                    if profile == .hybridLiveCohere2 {
                        MiniTwoStageRoute(
                            sectionTitle: "Runtime Route",
                            sectionMeta: "Two stage",
                            stageOneTitle: "Nemotron Unified",
                            stageOneDetail: "Live incremental partials on ANE",
                            stageOneTag: "ANE",
                            stageTwoTitle: "Cohere 2B Metal",
                            stageTwoDetail: "Final pass from same PCM buffer",
                            stageTwoTag: "Q8 · GPU"
                        )
                    }

                    MiniDivider()

                    self.profileControls(profile)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxWidth: .infinity, alignment: .topLeading)
        } else {
            MiniDossierPanel(title: "No Local Profile", subtitle: "Select a local profile") {
                Text("Choose a local speech profile from the rail to view its runtime controls.")
                    .font(self.theme.typography.rowSubtitle)
                    .foregroundStyle(p.muted.color)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
    }

    @ViewBuilder
    private func profileControls(_ profile: LocalSpeechProfile) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            if profile.supportsCohereTranscriptMode {
                MiniControlRow("Transcript Mode") {
                    MiniSegmentedChoice(
                        options: [
                            MiniChoiceOption(id: SettingsStore.CohereV2TranscriptMode.clean.rawValue, label: "Clean"),
                            MiniChoiceOption(id: SettingsStore.CohereV2TranscriptMode.verbatim.rawValue, label: "Verbatim"),
                        ],
                        selectedID: self.settings.selectedCohereV2TranscriptMode.rawValue
                    ) { selectedID in
                        guard let mode = SettingsStore.CohereV2TranscriptMode(rawValue: selectedID),
                              mode != self.settings.selectedCohereV2TranscriptMode
                        else { return }
                        self.settings.selectedCohereV2TranscriptMode = mode
                    }
                    .frame(width: 200)
                }
            }

            if profile == .qualityCohere2 || profile == .hybridLiveCohere2 {
                MiniControlRow("Metal Quant") {
                    MiniSegmentedChoice(
                        options: [
                            MiniChoiceOption(id: SettingsStore.CohereV2MetalQuantization.q8.rawValue, label: "Q8/Q8"),
                            MiniChoiceOption(id: SettingsStore.CohereV2MetalQuantization.q4b16.rawValue, label: "Q4B16/Q8"),
                        ],
                        selectedID: self.settings.selectedCohereV2MetalQuantization.rawValue
                    ) { selectedID in
                        guard let quant = SettingsStore.CohereV2MetalQuantization(rawValue: selectedID),
                              quant != self.settings.selectedCohereV2MetalQuantization
                        else { return }
                        self.settings.selectedCohereV2MetalQuantization = quant
                        self.reloadProvider()
                    }
                    .frame(width: 200)
                }
            }

            if profile.supportsUnifiedLatencyTier {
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
                    .frame(width: 200)
                }
            }

            if profile.supportsCohereTranscriptMode {
                MiniControlRow("Cohere Language") {
                    MiniSegmentedChoice(
                        options: [
                            MiniChoiceOption(id: SettingsStore.CohereV2Language.auto.rawValue, label: "Auto"),
                            MiniChoiceOption(id: SettingsStore.CohereV2Language.german.rawValue, label: "DE"),
                            MiniChoiceOption(id: SettingsStore.CohereV2Language.english.rawValue, label: "EN"),
                        ],
                        selectedID: self.settings.selectedCohereV2Language.rawValue
                    ) { selectedID in
                        guard let language = SettingsStore.CohereV2Language(rawValue: selectedID),
                              language != self.settings.selectedCohereV2Language
                        else { return }
                        self.settings.selectedCohereV2Language = language
                    }
                    .frame(width: 200)
                }
            }

            if profile.supportsUnifiedLatencyTier {
                MiniControlRow("Live Language") {
                    MiniSegmentedChoice(
                        options: [
                            MiniChoiceOption(id: SettingsStore.NemotronUnifiedLanguage.auto.rawValue, label: "Auto"),
                            MiniChoiceOption(id: SettingsStore.NemotronUnifiedLanguage.de.rawValue, label: "DE"),
                            MiniChoiceOption(id: SettingsStore.NemotronUnifiedLanguage.en.rawValue, label: "EN"),
                        ],
                        selectedID: self.settings.selectedNemotronUnifiedLanguage.rawValue
                    ) { selectedID in
                        guard let language = SettingsStore.NemotronUnifiedLanguage(rawValue: selectedID),
                              language != self.settings.selectedNemotronUnifiedLanguage
                        else { return }
                        self.settings.selectedNemotronUnifiedLanguage = language
                        self.reloadProvider()
                    }
                    .frame(width: 200)
                }
            }

            MiniControlRow("Text Post-Processing") {
                MiniTogglePill(
                    label: self.settings.enableAIProcessing ? "On" : "Off",
                    isActive: self.settings.enableAIProcessing
                ) {
                    self.settings.enableAIProcessing.toggle()
                }
            }

            MiniControlRow("Push-to-talk") {
                MiniKeycap(self.settings.hotkeyShortcut.displayString, action: self.onOpenShortcutSettings)
                    .help("Configure dictation shortcut")
            }

            MiniControlRow("Launch at Login") {
                MiniTogglePill(
                    label: self.settings.launchAtStartup ? "On" : "Off",
                    isActive: self.settings.launchAtStartup
                ) {
                    self.settings.launchAtStartup.toggle()
                }
            }

            if !self.hasMicPermission || !self.hasAccessibilityPermission {
                MiniDivider()
                if !self.hasMicPermission {
                    MiniControlRow("Microphone Access") {
                        MiniTogglePill(label: "Grant Mic", isActive: false) {
                            AVCaptureDevice.requestAccess(for: .audio) { granted in
                                DispatchQueue.main.async {
                                    self.hasMicPermission = granted
                                }
                            }
                        }
                    }
                }
                if !self.hasAccessibilityPermission {
                    MiniControlRow("Device Control") {
                        MiniTogglePill(label: "Open Privacy", isActive: false) {
                            let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
                            _ = AXIsProcessTrustedWithOptions(options)
                            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
                                NSWorkspace.shared.open(url)
                            }
                        }
                    }
                }
            }
        }
    }

    private func refreshPermissions() {
        self.hasMicPermission = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        self.hasAccessibilityPermission = AXIsProcessTrusted()
    }

    // MARK: - Appearance Tab

    private func appearanceTab() -> some View {
        HStack(alignment: .top, spacing: 20) {
            MiniDossierPanel(
                title: "Appearance",
                subtitle: "3 layouts x 8 palettes"
            ) {
                MiniAppearancePicker(
                    layout: LocalSpeechThemeAdapter.layoutBinding(for: self.settings),
                    style: LocalSpeechThemeAdapter.themeStyleBinding(for: self.settings),
                    compact: false
                )
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(width: 440, alignment: .topLeading)

            self.appearancePreview()
        }
        .frame(maxWidth: .infinity, alignment: .topLeading)
    }

    private func appearancePreview() -> some View {
        let p = self.theme.palette
        return MiniDossierPanel(
            title: "Live Slot Preview",
            subtitle: "\(self.theme.layout.displayName) · \(self.theme.style.displayName)"
        ) {
            VStack(spacing: self.railSpacing) {
                ForEach(LocalSpeechProfile.allCases) { profile in
                    let roles = LocalSpeechThemeAdapter.graphicRoles(for: profile)
                    MiniRailRow(
                        slotIndex: roles.slotIndex,
                        indexLabel: "P\(profile.railIndexLabel)",
                        title: profile.title,
                        subtitle: profile.subtitle,
                        badge: profile.hardwareBadge,
                        foregroundRole: roles.foreground,
                        backplateRole: roles.backplate,
                        badgeRole: roles.badge,
                        isSelected: self.activeProfile == profile,
                        isCompact: true,
                        isDimmed: false
                    ) {
                        self.selectProfile(profile)
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .topLeading)
    }

    // MARK: - Bottom Bar

    private func bottomBar() -> some View {
        let p = self.theme.palette
        return HStack(spacing: 12) {
            Text("\(self.theme.layout.displayName) · \(self.theme.style.displayName)")
                .font(self.theme.typography.footerAction)
                .foregroundStyle(p.muted.color)

            Spacer(minLength: 12)

            MiniTogglePill(label: "Open Full App", isActive: false) {
                self.onOpenMainWindow()
            }

            MiniActionBannerButton(
                title: "Reload Active Engine",
                shortcut: self.settings.hotkeyShortcut.displayString,
                isCompact: true
            ) {
                self.reloadProvider()
            }
            .frame(width: 282)
        }
    }

    // MARK: - Actions

    private func selectProfile(_ profile: LocalSpeechProfile) {
        guard !self.asrService.isRunning else { return }
        guard self.activeProfile != profile else { return }
        profile.apply(to: self.settings)
        self.reloadProvider()
    }

    private func reloadProvider() {
        guard !self.asrService.isRunning else { return }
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
                    "LocalSpeech settings engine reload failed: \(error.localizedDescription)",
                    source: "LocalSpeechSettings"
                )
            }
        }
    }
}
