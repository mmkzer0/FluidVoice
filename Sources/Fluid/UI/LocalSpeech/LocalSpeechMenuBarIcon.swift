import AppKit
import MiniTheme

/// Thin FluidVoice wrapper around `MiniTheme`'s 5-bar monochrome waveform template icon.
enum LocalSpeechMenuBarIcon {
    static func waveformTemplateImage(state: MiniWaveformState = .idle) -> NSImage {
        MiniWaveformIcon.templateImage(state: state, accessibilityDescription: "Local Speech")
    }
}
