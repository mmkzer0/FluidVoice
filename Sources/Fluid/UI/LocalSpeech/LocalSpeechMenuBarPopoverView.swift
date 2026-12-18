import AppKit
import SwiftUI

/// Compact dark menu bar popover for hot-swapping Local Speech profiles and controls.
struct LocalSpeechMenuBarPopoverView: View {
    @ObservedObject var settings: SettingsStore
    @ObservedObject var asrService: ASRService
    let onOpenSettings: () -> Void
    let onOpenShortcutSettings: () -> Void
    let onOpenClassicMenu: () -> Void
    let onQuit: () -> Void

    @State private var hoveredProfile: LocalSpeechProfile?
    @State private var isPreparingSwitch: Bool = false

    private var activeProfile: LocalSpeechProfile? {
        LocalSpeechProfile.current(from: self.settings)
    }

    private var statusPresentation: (label: String, tint: Color) {
        if self.asrService.isRunning {
            return ("Listening", Color(red: 0.94, green: 0.36, blue: 0.36))
        }
        if self.isPreparingSwitch || self.asrService.isLoadingModel {
            return ("Loading", Color(red: 0.92, green: 0.72, blue: 0.28))
        }
        if self.asrService.isAsrReady {
            return ("Ready", Color(red: 0.24, green: 0.72, blue: 0.62))
        }
        return ("Idle", Color.secondary)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            self.headerRow

            VStack(spacing: 3) {
                ForEach(LocalSpeechProfile.allCases) { profile in
                    self.profileRow(profile)
                }
            }

            Divider()
                .overlay(Color.white.opacity(0.08))
                .padding(.vertical, 2)

            VStack(spacing: 9) {
                self.pushToTalkRow

                if self.activeProfile?.supportsCohereTranscriptMode == true {
                    self.cohereTranscriptModeRow
                }

                if self.activeProfile?.supportsUnifiedLatencyTier == true {
                    self.unifiedLatencyRow
                }

                self.postProcessingRow
            }

            Divider()
                .overlay(Color.white.opacity(0.08))
                .padding(.top, 2)

            self.footerRow
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 14)
        .frame(width: 318)
        .background(Color(red: 0.11, green: 0.12, blue: 0.15))
        .preferredColorScheme(.dark)
    }

    // MARK: - Subviews

    private var headerRow: some View {
        HStack {
            Text("Local Speech")
                .font(.system(size: 13.5, weight: .semibold))
                .foregroundColor(Color.white.opacity(0.92))

            Spacer()

            let status = self.statusPresentation
            Text(status.label)
                .font(.system(size: 11, weight: .medium))
                .foregroundColor(status.tint)
                .padding(.horizontal, 9)
                .padding(.vertical, 3)
                .background(
                    Capsule()
                        .fill(status.tint.opacity(0.14))
                )
        }
    }

    private func profileRow(_ profile: LocalSpeechProfile) -> some View {
        let isSelected = self.activeProfile == profile
        let isHovered = self.hoveredProfile == profile

        return Button {
            self.selectProfile(profile)
        } label: {
            HStack(spacing: 10) {
                self.radioIndicator(selected: isSelected)

                Text(profile.title)
                    .font(.system(size: 13, weight: isSelected ? .medium : .regular))
                    .foregroundColor(isSelected ? Color.white.opacity(0.95) : Color.white.opacity(0.68))
                    .lineLimit(1)

                Spacer(minLength: 6)

                Text(profile.hardwareBadge)
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                    .foregroundColor(isSelected ? Color(red: 0.68, green: 0.72, blue: 0.90) : Color.white.opacity(0.36))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(
                        RoundedRectangle(cornerRadius: 4)
                            .fill(Color.white.opacity(isSelected ? 0.08 : 0.04))
                    )
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: 7)
                    .fill(isHovered ? Color.white.opacity(0.06) : Color.clear)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovering in
            self.hoveredProfile = hovering ? profile : (self.hoveredProfile == profile ? nil : self.hoveredProfile)
        }
    }

    private func radioIndicator(selected: Bool) -> some View {
        ZStack {
            Circle()
                .fill(selected ? Color(red: 0.65, green: 0.69, blue: 0.88) : Color.clear)
                .frame(width: 15, height: 15)
                .overlay(
                    Circle()
                        .strokeBorder(
                            selected ? Color.clear : Color.white.opacity(0.24),
                            lineWidth: 1.25
                        )
                )

            if selected {
                Circle()
                    .fill(Color(red: 0.11, green: 0.12, blue: 0.15))
                    .frame(width: 5, height: 5)
            }
        }
    }

    private var pushToTalkRow: some View {
        HStack {
            Text("Push-to-talk")
                .font(.system(size: 12.5))
                .foregroundColor(Color.white.opacity(0.56))

            Spacer()

            Button(action: self.onOpenShortcutSettings) {
                Text(self.settings.hotkeyShortcut.displayString)
                    .font(.system(size: 11.5, weight: .medium, design: .rounded))
                    .foregroundColor(Color.white.opacity(0.84))
                    .padding(.horizontal, 9)
                    .padding(.vertical, 3.5)
                    .background(
                        Capsule()
                            .fill(Color.white.opacity(0.08))
                    )
            }
            .buttonStyle(.plain)
            .help("Configure dictation shortcut")
        }
    }

    private var cohereTranscriptModeRow: some View {
        HStack {
            Text("Transcript Mode")
                .font(.system(size: 12.5))
                .foregroundColor(Color.white.opacity(0.56))

            Spacer()

            Button {
                self.settings.selectedCohereV2TranscriptMode =
                    self.settings.selectedCohereV2TranscriptMode == .clean ? .verbatim : .clean
            } label: {
                let isClean = self.settings.selectedCohereV2TranscriptMode == .clean
                Text(isClean ? "Clean" : "Verbatim")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundColor(isClean ? Color(red: 0.44, green: 0.80, blue: 0.72) : Color.white.opacity(0.80))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 3.5)
                    .background(
                        Capsule()
                            .fill(isClean ? Color(red: 0.24, green: 0.72, blue: 0.62).opacity(0.15) : Color.white.opacity(0.08))
                    )
            }
            .buttonStyle(.plain)
            .help("Toggle native Cohere Clean vs Verbatim mode")
        }
    }

    private var unifiedLatencyRow: some View {
        HStack {
            Text("Streaming Window")
                .font(.system(size: 12.5))
                .foregroundColor(Color.white.opacity(0.56))

            Spacer()

            Button {
                let next: SettingsStore.NemotronUnifiedLatencyTier =
                    self.settings.selectedNemotronUnifiedLatencyTier == .low560ms ? .balanced1120ms : .low560ms
                self.settings.selectedNemotronUnifiedLatencyTier = next
                self.reloadProvider()
            } label: {
                Text(self.settings.selectedNemotronUnifiedLatencyTier.shortLabel)
                    .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                    .foregroundColor(Color.white.opacity(0.82))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 3.5)
                    .background(
                        Capsule()
                            .fill(Color.white.opacity(0.08))
                    )
            }
            .buttonStyle(.plain)
            .help("Switch Nemotron Unified streaming latency tier (560ms vs 1120ms)")
        }
    }

    private var postProcessingRow: some View {
        HStack {
            Text("Text Post-Processing")
                .font(.system(size: 12.5))
                .foregroundColor(Color.white.opacity(0.56))

            Spacer()

            Button {
                self.settings.enableAIProcessing.toggle()
            } label: {
                let isOn = self.settings.enableAIProcessing
                Text(isOn ? "On" : "Off")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundColor(isOn ? Color(red: 0.68, green: 0.74, blue: 0.96) : Color.white.opacity(0.70))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 3.5)
                    .background(
                        Capsule()
                            .fill(isOn ? Color(red: 0.45, green: 0.55, blue: 0.92).opacity(0.20) : Color.white.opacity(0.08))
                    )
            }
            .buttonStyle(.plain)
            .help("Toggle LLM post-processing after transcription")
        }
    }

    private var footerRow: some View {
        HStack(spacing: 12) {
            Button("Settings...", action: self.onOpenSettings)
                .buttonStyle(.plain)
                .font(.system(size: 11.5))
                .foregroundColor(Color.white.opacity(0.54))

            Button("Full Menu", action: self.onOpenClassicMenu)
                .buttonStyle(.plain)
                .font(.system(size: 11.5))
                .foregroundColor(Color.white.opacity(0.54))

            Spacer()

            Button("Quit", action: self.onQuit)
                .buttonStyle(.plain)
                .font(.system(size: 11.5))
                .foregroundColor(Color.white.opacity(0.46))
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
