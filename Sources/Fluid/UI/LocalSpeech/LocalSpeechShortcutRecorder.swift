import AppKit
import Combine
import Foundation

/// Captures a keyboard shortcut (modifier-only tap like Right Option/fn or modifier+key combo)
/// inline inside `LocalSpeechSettingsView` and pushes the update live to `GlobalHotkeyManager`.
@MainActor
final class LocalSpeechShortcutRecorder: ObservableObject {
    @Published private(set) var isRecording: Bool = false
    @Published private(set) var liveHint: String? = nil

    private var eventMonitor: Any?
    private var activeModifierKeyCodes: Set<UInt16> = []
    private var peakModifierKeyCodes: [UInt16] = []
    private var didCaptureKeyDown: Bool = false
    private var onCaptured: ((HotkeyShortcut) -> Void)?

    /// Default primary push-to-talk shortcut (Right Option), matching upstream FluidVoice.
    static let defaultShortcut = HotkeyShortcut(keyCode: 61, modifierFlags: [])

    nonisolated deinit {}

    /// Encodes a key-combo capture exactly like upstream ContentView's shortcut recorder.
    static func keyShortcut(keyCode: UInt16, modifierFlags: NSEvent.ModifierFlags) -> HotkeyShortcut {
        HotkeyShortcut(
            keyCode: keyCode,
            modifierFlags: modifierFlags.intersection(HotkeyShortcut.shortcutModifierMask)
        )
    }

    /// Encodes held modifier taps into the same normalized modifier-only form used upstream.
    static func modifierOnlyShortcut(keyCodes: [UInt16]) -> HotkeyShortcut {
        let normalized = HotkeyShortcut.normalizedModifierKeyCodes(from: keyCodes)
        return HotkeyShortcut(
            keyCode: normalized.first ?? keyCodes.first ?? 0,
            modifierFlags: [],
            modifierKeyCodes: normalized
        )
    }

    func start(onCaptured: @escaping (HotkeyShortcut) -> Void) {
        self.stop()
        self.onCaptured = onCaptured
        self.activeModifierKeyCodes.removeAll()
        self.peakModifierKeyCodes.removeAll()
        self.didCaptureKeyDown = false
        self.isRecording = true
        self.liveHint = "Press a key combo or tap a modifier (Right Option, fn). Esc cancels."

        self.eventMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .flagsChanged]) { [weak self] event in
            guard let self else { return event }
            return MainActor.assumeIsolated {
                self.handle(event: event)
            }
        }
    }

    func stop() {
        if let monitor = self.eventMonitor {
            NSEvent.removeMonitor(monitor)
            self.eventMonitor = nil
        }
        self.activeModifierKeyCodes.removeAll()
        self.peakModifierKeyCodes.removeAll()
        self.didCaptureKeyDown = false
        self.onCaptured = nil
        if self.isRecording {
            self.isRecording = false
        }
        self.liveHint = nil
    }

    /// Persists the shortcut to `SettingsStore` and immediately updates the live `GlobalHotkeyManager`.
    static func applyShortcut(_ shortcut: HotkeyShortcut, to settings: SettingsStore) {
        settings.hotkeyShortcut = shortcut
        let stored = settings.primaryDictationShortcuts
        AppServices.shared.hotkeyManager.updatePrimaryShortcuts(stored)
    }

    static func resetToDefault(settings: SettingsStore) {
        self.applyShortcut(Self.defaultShortcut, to: settings)
    }

    private func handle(event: NSEvent) -> NSEvent? {
        guard self.isRecording else { return event }

        switch event.type {
        case .keyDown:
            let relevantFlags = event.modifierFlags.intersection(HotkeyShortcut.relevantModifierMask)
            // Bare Escape cancels recording cleanly.
            if event.keyCode == 53, relevantFlags.isEmpty {
                self.stop()
                return nil
            }
            // Ignore modifier keyDown events if they ever arrive here.
            if HotkeyShortcut.modifierFlag(forKeyCode: event.keyCode) != nil {
                return nil
            }

            let shortcut = Self.keyShortcut(keyCode: event.keyCode, modifierFlags: event.modifierFlags)
            if shortcut.requiresModifierForRecording {
                self.liveHint = "\(shortcut.displayString) needs a modifier key"
                return nil
            }
            self.didCaptureKeyDown = true
            let callback = self.onCaptured
            self.stop()
            callback?(shortcut)
            return nil

        case .flagsChanged:
            let keyCode = event.keyCode
            guard let flag = HotkeyShortcut.modifierFlag(forKeyCode: keyCode) else {
                return nil
            }

            let isPressed = event.modifierFlags.contains(flag)
            if isPressed {
                self.activeModifierKeyCodes.insert(keyCode)
                let normalized = HotkeyShortcut.normalizedModifierKeyCodes(from: Array(self.activeModifierKeyCodes))
                if normalized.count >= self.peakModifierKeyCodes.count {
                    self.peakModifierKeyCodes = normalized
                }
                let preview = Self.modifierOnlyShortcut(keyCodes: normalized).displayString
                self.liveHint = "Release to bind \(preview), or press a key..."
            } else {
                self.activeModifierKeyCodes.remove(keyCode)
                let remainingRelevant = event.modifierFlags.intersection(HotkeyShortcut.relevantModifierMask)
                if remainingRelevant.isEmpty {
                    self.activeModifierKeyCodes.removeAll()
                }

                if self.activeModifierKeyCodes.isEmpty, !self.didCaptureKeyDown, !self.peakModifierKeyCodes.isEmpty {
                    let shortcut = Self.modifierOnlyShortcut(keyCodes: self.peakModifierKeyCodes)
                    let callback = self.onCaptured
                    self.stop()
                    callback?(shortcut)
                }
            }
            return nil

        default:
            return event
        }
    }
}
