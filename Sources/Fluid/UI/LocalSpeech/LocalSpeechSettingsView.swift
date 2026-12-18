import AppKit
import ApplicationServices
import AVFoundation
import CoreAudio
import MiniTheme
import SwiftUI

/// Dedicated `MiniTheme`-powered Local Speech settings window supporting all 3 layouts x 8 palettes.
struct LocalSpeechSettingsView: View {
    @ObservedObject var settings: SettingsStore
    let asrService: ASRService
    @ObservedObject var router: LocalSpeechSettingsRouter
    let onOpenMainWindow: () -> Void
    let onOpenShortcutSettings: () -> Void

    @StateObject private var runtimeStatus: LocalSpeechRuntimeStatusObserver
    @StateObject private var shortcutRecorder = LocalSpeechShortcutRecorder()
    @State private var installedProfiles: Set<LocalSpeechProfile>
    @State private var isPreparingSwitch: Bool = false
    @State private var hasMicPermission: Bool
    @State private var micAuthStatus: AVAuthorizationStatus
    @State private var hasAccessibilityPermission: Bool
    @State private var inputDevices: [AudioDevice.Device] = []
    @State private var systemDefaultInputUID: String? = nil
    @State private var isRefreshingDevices: Bool = false

    @MainActor
    init(
        settings: SettingsStore,
        asrService: ASRService,
        router: LocalSpeechSettingsRouter? = nil,
        onOpenMainWindow: @escaping () -> Void,
        onOpenShortcutSettings: @escaping () -> Void
    ) {
        self.settings = settings
        self.asrService = asrService
        self.router = router ?? LocalSpeechSettingsRouter.shared
        self.onOpenMainWindow = onOpenMainWindow
        self.onOpenShortcutSettings = onOpenShortcutSettings
        _runtimeStatus = StateObject(wrappedValue: LocalSpeechRuntimeStatusObserver(asrService: asrService))
        _installedProfiles = State(initialValue: LocalSpeechThemeAdapter.snapshotInstalledProfiles())
        let micStatus = AVCaptureDevice.authorizationStatus(for: .audio)
        _micAuthStatus = State(initialValue: micStatus)
        _hasMicPermission = State(initialValue: micStatus == .authorized)
        _hasAccessibilityPermission = State(initialValue: AXIsProcessTrusted())
    }

    private let tabs: [MiniNavTabItem] = [
        MiniNavTabItem(id: "profiles", title: "Profiles"),
        MiniNavTabItem(id: "input", title: "Input & Access"),
        MiniNavTabItem(id: "overlay", title: "Overlay & Sound"),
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

    private var currentTabTitle: String {
        self.tabs.first(where: { $0.id == self.router.selectedTab })?.title ?? "Profiles"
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
        .frame(minWidth: 940, minHeight: 760, alignment: .topLeading)
        .background(p.window.color)
        .miniTheme(self.theme)
        .preferredColorScheme(self.theme.style.preferredColorScheme)
        .onAppear {
            self.installedProfiles = LocalSpeechThemeAdapter.snapshotInstalledProfiles()
            self.refreshPermissions()
            self.refreshInputDevicesAsync()
        }
        .onDisappear {
            self.shortcutRecorder.stop()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            self.refreshPermissions()
            if self.router.selectedTab == "input" {
                self.refreshInputDevicesAsync()
            }
        }
        .onChange(of: self.router.selectedTab) { _, newTab in
            if newTab != "input" {
                self.shortcutRecorder.stop()
            } else {
                self.refreshPermissions()
                self.refreshInputDevicesAsync()
            }
        }
        .onChange(of: self.runtimeStatus.diskRevision) { _, _ in
            self.installedProfiles = LocalSpeechThemeAdapter.snapshotInstalledProfiles()
        }
    }

    private func headerRow() -> some View {
        HStack(alignment: .center, spacing: 14) {
            MiniTitleBanner(
                title: "Local Speech",
                eyebrow: "FluidVoice · \(self.currentTabTitle)",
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
                let isActive = tab.id == self.router.selectedTab
                Button {
                    self.router.selectedTab = tab.id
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
        .frame(width: 144, alignment: .leading)
    }

    private func mainColumn() -> some View {
        VStack(alignment: .leading, spacing: 14) {
            if self.theme.layout.isExpressive {
                MiniNavTabStrip(
                    items: self.tabs,
                    selectedID: self.router.selectedTab
                ) { tabID in
                    self.router.selectedTab = tabID
                }
                .padding(.top, self.theme.layout == .expressiveEditorial ? 18 : 6)
            }

            Group {
                switch self.router.selectedTab {
                case "input":
                    self.inputAndAccessTab()
                case "overlay":
                    self.overlayAndSoundTab()
                case "appearance":
                    self.appearanceTab()
                default:
                    self.profilesTab()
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
                MiniKeycap(self.settings.hotkeyShortcut.displayString) {
                    self.router.selectedTab = "input"
                }
                .help("Configure dictation shortcut inline")
            }

            if !self.hasMicPermission || !self.hasAccessibilityPermission {
                MiniDivider()
                MiniControlRow("Permissions Required") {
                    MiniTogglePill(label: "Open Input & Access", isActive: false) {
                        self.router.selectedTab = "input"
                    }
                }
            }
        }
    }

    // MARK: - Input & Access Tab

    private func inputAndAccessTab() -> some View {
        let p = self.theme.palette

        return HStack(alignment: .top, spacing: 20) {
            MiniDossierPanel(
                title: "Shortcut & Microphone",
                subtitle: "Push-to-talk trigger and input routing"
            ) {
                VStack(alignment: .leading, spacing: 12) {
                    // Inline shortcut recorder
                    MiniControlRow("Push-to-talk Shortcut") {
                        HStack(spacing: 8) {
                            MiniKeycap(
                                self.shortcutRecorder.isRecording
                                    ? "Listening..."
                                    : self.settings.hotkeyShortcut.displayString
                            ) {
                                self.toggleShortcutRecording()
                            }

                            MiniTogglePill(
                                label: self.shortcutRecorder.isRecording ? "Cancel" : "Record",
                                isActive: self.shortcutRecorder.isRecording
                            ) {
                                self.toggleShortcutRecording()
                            }
                        }
                    }

                    HStack(spacing: 8) {
                        Text(self.shortcutRecorder.liveHint
                            ?? "Tap a modifier (Right Option, fn) or press any key combo. Updates live.")
                            .font(self.theme.typography.footerAction)
                            .foregroundStyle(self.shortcutRecorder.isRecording ? p.accent.color : p.muted.color)
                            .fixedSize(horizontal: false, vertical: true)

                        Spacer(minLength: 8)

                        Button("Reset Default") {
                            self.shortcutRecorder.stop()
                            LocalSpeechShortcutRecorder.resetToDefault(settings: self.settings)
                        }
                        .buttonStyle(.plain)
                        .font(self.theme.typography.footerAction)
                        .foregroundStyle(p.muted.color)
                    }

                    MiniDivider()

                    // Microphone selection mode
                    MiniControlRow("Microphone Routing") {
                        MiniSegmentedChoice(
                            options: [
                                MiniChoiceOption(id: SettingsStore.MicrophoneSelectionMode.system.rawValue, label: "System Default"),
                                MiniChoiceOption(id: SettingsStore.MicrophoneSelectionMode.manual.rawValue, label: "Specific Mic"),
                            ],
                            selectedID: self.settings.microphoneSelectionMode.rawValue
                        ) { selectedID in
                            guard let mode = SettingsStore.MicrophoneSelectionMode(rawValue: selectedID) else { return }
                            self.settings.microphoneSelectionMode = mode
                        }
                        .frame(width: 224)
                    }

                    HStack {
                        Text("Available Input Devices")
                            .font(self.theme.typography.sectionHeading)
                            .foregroundStyle(p.muted.color)
                        Spacer()
                        Button(self.isRefreshingDevices ? "Refreshing..." : "Refresh") {
                            self.refreshInputDevicesAsync()
                        }
                        .buttonStyle(.plain)
                        .font(self.theme.typography.footerAction)
                        .foregroundStyle(p.accent.color)
                        .disabled(self.isRefreshingDevices)
                    }

                    self.microphoneList(palette: p)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxWidth: .infinity, alignment: .topLeading)

            MiniDossierPanel(
                title: "Permissions & Startup",
                subtitle: "macOS privacy grants and launch behavior"
            ) {
                VStack(alignment: .leading, spacing: 12) {
                    MiniControlRow("Microphone Access") {
                        HStack(spacing: 8) {
                            MiniStatusBadge(
                                label: self.hasMicPermission ? "Granted" : "Required",
                                kind: self.hasMicPermission ? .ready : .active
                            )
                            MiniTogglePill(
                                label: self.hasMicPermission ? "Privacy" : "Grant Mic",
                                isActive: self.hasMicPermission
                            ) {
                                self.requestOrOpenMicPermission()
                            }
                        }
                    }

                    Text("Required to capture speech directly into local ANE and Metal backends.")
                        .font(self.theme.typography.footerAction)
                        .foregroundStyle(p.muted.color)
                        .fixedSize(horizontal: false, vertical: true)

                    MiniDivider()

                    MiniControlRow("Device Control") {
                        HStack(spacing: 8) {
                            MiniStatusBadge(
                                label: self.hasAccessibilityPermission ? "Granted" : "Required",
                                kind: self.hasAccessibilityPermission ? .ready : .active
                            )
                            MiniTogglePill(
                                label: "Open Privacy",
                                isActive: self.hasAccessibilityPermission
                            ) {
                                self.requestOrOpenAccessibilityPermission()
                            }
                        }
                    }

                    Text("Needed for global push-to-talk keys and pasting text. On macOS 27, toggle FluidVoice in Privacy & Security -> Device Control and Data Access.")
                        .font(self.theme.typography.footerAction)
                        .foregroundStyle(p.muted.color)
                        .fixedSize(horizontal: false, vertical: true)

                    HStack {
                        MiniTogglePill(label: "Re-check Permissions", isActive: false) {
                            self.refreshPermissions()
                        }
                        Spacer()
                    }

                    MiniDivider()

                    MiniControlRow("Launch at Login") {
                        MiniTogglePill(
                            label: self.settings.launchAtStartup ? "On" : "Off",
                            isActive: self.settings.launchAtStartup
                        ) {
                            self.settings.launchAtStartup.toggle()
                        }
                    }

                    MiniControlRow("Menu Bar Only Startup") {
                        MiniTogglePill(
                            label: self.settings.localSpeechMinimalMode ? "On" : "Off",
                            isActive: self.settings.localSpeechMinimalMode
                        ) {
                            self.settings.localSpeechMinimalMode.toggle()
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(width: 380, alignment: .topLeading)
        }
        .frame(maxWidth: .infinity, alignment: .topLeading)
    }

    @ViewBuilder
    private func microphoneList(palette p: MiniPaletteTokens) -> some View {
        let activeManualUID = self.settings.microphonePriority.first?.uid ?? self.settings.preferredInputDeviceUID

        if self.inputDevices.isEmpty {
            Text(self.isRefreshingDevices ? "Scanning CoreAudio input devices..." : "No input devices found.")
                .font(self.theme.typography.rowSubtitle)
                .foregroundStyle(p.muted.color)
                .padding(.vertical, 6)
        } else {
            ScrollView {
                VStack(spacing: 6) {
                    ForEach(self.inputDevices) { device in
                        let isSelected: Bool = if self.settings.microphoneSelectionMode == .system {
                            device.uid == self.systemDefaultInputUID
                        } else {
                            device.uid == activeManualUID
                        }
                        let isSystemDefault = device.uid == self.systemDefaultInputUID
                        let transportLabel = Self.transportBadge(for: device)

                        Button {
                            guard !self.asrService.isRunning else { return }
                            self.settings.recordInputDeviceSelection(device.uid, name: device.name)
                        } label: {
                            HStack(spacing: 10) {
                                Circle()
                                    .fill(isSelected ? p.accent.color : p.border.color)
                                    .frame(width: 8, height: 8)

                                VStack(alignment: .leading, spacing: 2) {
                                    Text(device.name)
                                        .font(self.theme.typography.rowTitle(selected: isSelected))
                                        .foregroundStyle(p.ink.color)
                                        .lineLimit(1)

                                    Text(isSystemDefault ? "macOS System Default" : (device.isAlive ? "Ready" : "Unavailable"))
                                        .font(self.theme.typography.footerAction)
                                        .foregroundStyle(p.muted.color)
                                }

                                Spacer(minLength: 6)

                                Text(transportLabel)
                                    .font(self.theme.typography.badge)
                                    .foregroundStyle(isSelected ? p.accentInk.color : p.muted.color)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(
                                        RoundedRectangle(cornerRadius: self.theme.layout.isExpressive ? 2 : 5)
                                            .fill(isSelected ? p.accentSurface.color : p.subtle.color)
                                    )
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 8)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(
                                RoundedRectangle(cornerRadius: self.theme.layout.isExpressive ? 3 : 8, style: .continuous)
                                    .fill(isSelected ? p.accentSurface.color.opacity(0.65) : p.subtle.color.opacity(0.55))
                                    .overlay {
                                        RoundedRectangle(cornerRadius: self.theme.layout.isExpressive ? 3 : 8, style: .continuous)
                                            .strokeBorder(
                                                isSelected ? p.accent.color : p.border.color.opacity(0.6),
                                                lineWidth: isSelected ? 1.4 : 1.0
                                            )
                                    }
                            )
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
            .frame(maxHeight: 240)
        }
    }

    // MARK: - Overlay & Sound Tab

    private func overlayAndSoundTab() -> some View {
        let p = self.theme.palette

        return HStack(alignment: .top, spacing: 20) {
            MiniDossierPanel(
                title: "Recording Overlay",
                subtitle: "Live HUD position, size, and MiniTheme styling"
            ) {
                VStack(alignment: .leading, spacing: 11) {
                    MiniControlRow("Overlay Position") {
                        MiniSegmentedChoice(
                            options: [
                                MiniChoiceOption(id: SettingsStore.OverlayPosition.bottom.rawValue, label: "Bottom"),
                                MiniChoiceOption(id: SettingsStore.OverlayPosition.top.rawValue, label: "Top Notch"),
                            ],
                            selectedID: self.settings.overlayPosition.rawValue
                        ) { selectedID in
                            guard let pos = SettingsStore.OverlayPosition(rawValue: selectedID) else { return }
                            self.settings.overlayPosition = pos
                        }
                        .frame(width: 210)
                    }

                    if self.settings.overlayPosition == .bottom {
                        MiniControlRow("Overlay Size") {
                            MiniSegmentedChoice(
                                options: SettingsStore.OverlaySize.allCases.map {
                                    MiniChoiceOption(id: $0.rawValue, label: $0.displayName)
                                },
                                selectedID: self.settings.overlaySize.rawValue
                            ) { selectedID in
                                guard let size = SettingsStore.OverlaySize(rawValue: selectedID) else { return }
                                self.settings.overlaySize = size
                            }
                            .frame(width: 256)
                        }

                        MiniControlRow("Bottom Offset (\(Int(self.settings.overlayBottomOffset)) px)") {
                            Slider(
                                value: Binding(
                                    get: { min(max(self.settings.overlayBottomOffset, 20), 240) },
                                    set: { self.settings.overlayBottomOffset = $0 }
                                ),
                                in: 20...240,
                                step: 5
                            )
                            .tint(p.accent.color)
                            .frame(width: 180)
                        }
                    } else {
                        MiniControlRow("Notch Presentation") {
                            MiniSegmentedChoice(
                                options: SettingsStore.NotchPresentationMode.allCases.map {
                                    MiniChoiceOption(id: $0.rawValue, label: $0.displayName)
                                },
                                selectedID: self.settings.notchPresentationMode.rawValue
                            ) { selectedID in
                                guard let mode = SettingsStore.NotchPresentationMode(rawValue: selectedID) else { return }
                                self.settings.notchPresentationMode = mode
                            }
                            .frame(width: 224)
                        }
                    }

                    MiniControlRow("MiniTheme Overlay Style") {
                        MiniTogglePill(
                            label: self.settings.localSpeechThemedOverlay ? "Themed" : "Glass",
                            isActive: self.settings.localSpeechThemedOverlay
                        ) {
                            self.settings.localSpeechThemedOverlay.toggle()
                        }
                    }

                    MiniControlRow("Live Streaming Preview") {
                        MiniTogglePill(
                            label: self.settings.enableStreamingPreview ? "On" : "Off",
                            isActive: self.settings.enableStreamingPreview
                        ) {
                            self.settings.enableStreamingPreview.toggle()
                        }
                    }

                    MiniDivider()

                    LocalSpeechOverlayPreviewCard(
                        theme: self.theme,
                        overlayPosition: self.settings.overlayPosition,
                        overlaySize: self.settings.overlaySize,
                        notchMode: self.settings.notchPresentationMode,
                        isThemedOverlayEnabled: self.settings.localSpeechThemedOverlay,
                        showStreamingPreview: self.settings.enableStreamingPreview,
                        activeProfileTitle: self.activeProfile?.title ?? "Local Speech"
                    )
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxWidth: .infinity, alignment: .topLeading)

            MiniDossierPanel(
                title: "Sound Feedback",
                subtitle: "Start and stop dictation audio cues"
            ) {
                VStack(alignment: .leading, spacing: 12) {
                    MiniControlRow("Dictation Sounds") {
                        MiniTogglePill(
                            label: self.settings.enableTranscriptionSounds ? "On" : "Off",
                            isActive: self.settings.enableTranscriptionSounds
                        ) {
                            self.settings.enableTranscriptionSounds.toggle()
                        }
                    }

                    MiniControlRow("Cue Volume (\(Int((self.settings.transcriptionSoundVolume * 100).rounded()))%)") {
                        Slider(
                            value: Binding(
                                get: { Double(self.settings.transcriptionSoundVolume) },
                                set: { self.settings.transcriptionSoundVolume = Float($0) }
                            ),
                            in: 0.05...1.0,
                            step: 0.05,
                            onEditingChanged: { editing in
                                if !editing, self.settings.enableTranscriptionSounds {
                                    TranscriptionSoundPlayer.shared.playPreviewAtVolume(self.settings.transcriptionSoundVolume)
                                }
                            }
                        )
                        .tint(p.accent.color)
                        .frame(width: 150)
                        .disabled(!self.settings.enableTranscriptionSounds)
                    }

                    MiniDivider()

                    HStack {
                        Text("Sound Cue")
                            .font(self.theme.typography.sectionHeading)
                            .foregroundStyle(p.muted.color)
                        Spacer()
                        MiniTogglePill(label: "Test Sound", isActive: false) {
                            TranscriptionSoundPlayer.shared.playPreview(sound: self.settings.transcriptionStartSound)
                        }
                        .disabled(
                            !self.settings.enableTranscriptionSounds ||
                                self.settings.transcriptionStartSound == .none
                        )
                    }

                    LazyVGrid(
                        columns: [
                            GridItem(.flexible(), spacing: 8),
                            GridItem(.flexible(), spacing: 8),
                        ],
                        spacing: 8
                    ) {
                        ForEach(SettingsStore.TranscriptionStartSound.allCases) { sound in
                            let isSelected = self.settings.transcriptionStartSound == sound
                            Button {
                                self.settings.transcriptionStartSound = sound
                                if self.settings.enableTranscriptionSounds, sound != .none {
                                    TranscriptionSoundPlayer.shared.playPreview(sound: sound)
                                }
                            } label: {
                                HStack(spacing: 6) {
                                    Circle()
                                        .fill(isSelected ? p.accent.color : p.border.color)
                                        .frame(width: 6, height: 6)
                                    Text(sound.displayName)
                                        .font(self.theme.typography.footerAction)
                                        .foregroundStyle(isSelected ? p.ink.color : p.muted.color)
                                        .lineLimit(1)
                                    Spacer(minLength: 0)
                                }
                                .padding(.horizontal, 9)
                                .padding(.vertical, 7)
                                .background(
                                    RoundedRectangle(cornerRadius: self.theme.layout.isExpressive ? 3 : 7, style: .continuous)
                                        .fill(isSelected ? p.accentSurface.color.opacity(0.7) : p.subtle.color.opacity(0.5))
                                        .overlay {
                                            RoundedRectangle(cornerRadius: self.theme.layout.isExpressive ? 3 : 7, style: .continuous)
                                                .strokeBorder(
                                                    isSelected ? p.accent.color : p.border.color.opacity(0.55),
                                                    lineWidth: isSelected ? 1.3 : 1.0
                                                )
                                        }
                                )
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .opacity(self.settings.enableTranscriptionSounds ? 1.0 : 0.5)
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(width: 380, alignment: .topLeading)
        }
        .frame(maxWidth: .infinity, alignment: .topLeading)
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
        MiniDossierPanel(
            title: "Live Slot & HUD Preview",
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

                MiniDivider()
                    .padding(.vertical, 2)

                LocalSpeechOverlayPreviewCard(
                    theme: self.theme,
                    overlayPosition: self.settings.overlayPosition,
                    overlaySize: self.settings.overlaySize,
                    notchMode: self.settings.notchPresentationMode,
                    isThemedOverlayEnabled: self.settings.localSpeechThemedOverlay,
                    showStreamingPreview: self.settings.enableStreamingPreview,
                    activeProfileTitle: self.activeProfile?.title ?? "Local Speech"
                )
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

    private func toggleShortcutRecording() {
        if self.shortcutRecorder.isRecording {
            self.shortcutRecorder.stop()
        } else {
            self.shortcutRecorder.start { shortcut in
                LocalSpeechShortcutRecorder.applyShortcut(shortcut, to: self.settings)
            }
        }
    }

    private func refreshPermissions() {
        let micStatus = AVCaptureDevice.authorizationStatus(for: .audio)
        let trusted = AXIsProcessTrusted()
        self.micAuthStatus = micStatus
        self.hasMicPermission = micStatus == .authorized
        self.hasAccessibilityPermission = trusted
        // A grant made while the app is already running must revive the global event tap
        // without requiring a relaunch or a visible main window.
        guard trusted,
              ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] == nil
        else { return }
        AppServices.shared.hotkeyManager.ensureEventTapActive()
    }

    private func requestOrOpenMicPermission() {
        let status = AVCaptureDevice.authorizationStatus(for: .audio)
        if status == .notDetermined {
            AVCaptureDevice.requestAccess(for: .audio) { granted in
                DispatchQueue.main.async {
                    self.micAuthStatus = AVCaptureDevice.authorizationStatus(for: .audio)
                    self.hasMicPermission = granted
                }
            }
        } else if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
            NSWorkspace.shared.open(url)
        }
    }

    private func requestOrOpenAccessibilityPermission() {
        let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(options)
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
    }

    /// Queries CoreAudio off the main thread so HAL topology changes never stall the UI thread.
    private func refreshInputDevicesAsync() {
        guard !self.isRefreshingDevices else { return }
        self.isRefreshingDevices = true
        DispatchQueue.global(qos: .userInitiated).async {
            let inputs = AudioDevice.listInputDevicesRefreshingLiveness()
            let defaultUID = AudioDevice.getDefaultInputDevice()?.uid
            DispatchQueue.main.async {
                self.inputDevices = inputs
                self.systemDefaultInputUID = defaultUID
                self.isRefreshingDevices = false
            }
        }
    }

    private static func transportBadge(for device: AudioDevice.Device) -> String {
        if device.isBuiltIn { return "Built-in" }
        if device.isBluetooth { return "BT" }
        switch device.transportType {
        case kAudioDeviceTransportTypeUSB: return "USB"
        case kAudioDeviceTransportTypeVirtual: return "Virtual"
        case kAudioDeviceTransportTypeAggregate: return "Aggregate"
        default: return "Audio"
        }
    }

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
