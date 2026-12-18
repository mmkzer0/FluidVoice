import Foundation

extension SettingsStore {
    /// Native Cohere Transcribe 2 prompt mode: verbatim preserves fillers and repetitions
    /// (upstream default), while clean instructs the model to remove them directly.
    enum CohereV2TranscriptMode: String, CaseIterable, Identifiable, Codable, Sendable {
        case verbatim
        case clean

        var id: String {
            self.rawValue
        }

        var displayName: String {
            switch self {
            case .verbatim: return "Verbatim"
            case .clean: return "Clean"
            }
        }
    }
}
