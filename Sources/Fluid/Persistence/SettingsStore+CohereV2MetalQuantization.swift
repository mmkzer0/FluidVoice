import Foundation

extension SettingsStore {
    /// Metal 4 weight quantization selection for Cohere Transcribe 2 (2B).
    /// Defaults to `q4b16` (upstream Q4 block-16 encoder + Q8 decoder). Selecting `q8`
    /// loads a locally exported Q8/Q8 Metal bundle side-by-side when installed.
    enum CohereV2MetalQuantization: String, CaseIterable, Identifiable, Codable, Sendable {
        case q4b16
        case q8

        var id: String {
            self.rawValue
        }

        var displayName: String {
            switch self {
            case .q4b16: return "Q4B16/Q8"
            case .q8: return "Q8/Q8"
            }
        }
    }
}
