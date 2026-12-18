import Foundation

extension SettingsStore {
    /// Streaming encoder latency tier for Nemotron Labs Unified 0.6B INT8 CoreML.
    enum NemotronUnifiedLatencyTier: String, CaseIterable, Identifiable, Codable, Sendable {
        /// 70 left / 2 chunk / 5 right frames (560 ms theoretical latency, lowest streaming delay).
        case low560ms = "560ms"
        /// 70 left / 7 chunk / 7 right frames (1120 ms theoretical latency, ~3x higher throughput & lower energy).
        case balanced1120ms = "1120ms"

        var id: String { self.rawValue }

        var displayName: String {
            switch self {
            case .low560ms: return "560 ms (Low Latency)"
            case .balanced1120ms: return "1120 ms (Efficient)"
            }
        }

        var shortLabel: String {
            switch self {
            case .low560ms: return "560ms"
            case .balanced1120ms: return "1120ms"
            }
        }

        var leftFrames: Int { 70 }

        var chunkFrames: Int {
            switch self {
            case .low560ms: return 2
            case .balanced1120ms: return 7
            }
        }

        var rightFrames: Int {
            switch self {
            case .low560ms: return 5
            case .balanced1120ms: return 7
            }
        }

        var contextSuffix: String {
            "\(self.leftFrames)_\(self.chunkFrames)_\(self.rightFrames)"
        }

        var encoderFilename: String {
            "nemotron_unified_encoder_streaming_\(self.contextSuffix)_int8.mlmodelc"
        }
    }

    /// Language prompt IDs matching `nvidia/nemotron-labs-unified-asr-0.6b` `coreml/metadata.json`.
    enum NemotronUnifiedLanguage: String, CaseIterable, Identifiable, Codable, Sendable {
        case auto
        case de
        case en
        case es
        case fr
        case it
        case nl
        case pl
        case pt
        case ru
        case uk
        case sv
        case da
        case fi
        case cs
        case hu
        case ro
        case el
        case bg
        case hr
        case sk
        case sl
        case lt
        case lv
        case et
        case mt

        var id: String { self.rawValue }

        var promptID: Int32 {
            switch self {
            case .auto: return 127
            case .en: return 0
            case .es: return 3
            case .fr: return 8
            case .de: return 9
            case .ru: return 11
            case .pt: return 13
            case .it: return 15
            case .nl: return 16
            case .pl: return 17
            case .uk: return 19
            case .ro: return 20
            case .el: return 21
            case .cs: return 22
            case .hu: return 23
            case .sv: return 24
            case .da: return 25
            case .fi: return 26
            case .sk: return 28
            case .hr: return 29
            case .bg: return 30
            case .lt: return 31
            case .et: return 60
            case .lv: return 61
            case .sl: return 62
            case .mt: return 102
            }
        }

        var displayName: String {
            switch self {
            case .auto: return "Auto Detect"
            case .de: return "German"
            case .en: return "English"
            case .es: return "Spanish"
            case .fr: return "French"
            case .it: return "Italian"
            case .nl: return "Dutch"
            case .pl: return "Polish"
            case .pt: return "Portuguese"
            case .ru: return "Russian"
            case .uk: return "Ukrainian"
            case .sv: return "Swedish"
            case .da: return "Danish"
            case .fi: return "Finnish"
            case .cs: return "Czech"
            case .hu: return "Hungarian"
            case .ro: return "Romanian"
            case .el: return "Greek"
            case .bg: return "Bulgarian"
            case .hr: return "Croatian"
            case .sk: return "Slovak"
            case .sl: return "Slovenian"
            case .lt: return "Lithuanian"
            case .lv: return "Latvian"
            case .et: return "Estonian"
            case .mt: return "Maltese"
            }
        }
    }
}

extension Notification.Name {
    static let nemotronUnifiedSettingsChanged = Notification.Name("NemotronUnifiedSettingsChanged")
}
