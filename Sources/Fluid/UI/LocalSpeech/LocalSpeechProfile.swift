import Foundation

/// Curated local STT runtime profiles backed by our M4 Pro empirical baselines.
enum LocalSpeechProfile: String, CaseIterable, Identifiable, Sendable {
    case qualityCohere2
    case balancedCohereNano
    case turboFluidSpeechPro
    case turboGPUCohereNano
    case liveNemotronUnified
    case hybridLiveCohere2

    var id: String { self.rawValue }

    var title: String {
        switch self {
        case .qualityCohere2: return "Quality · Cohere 2"
        case .balancedCohereNano: return "Balanced · Cohere Nano"
        case .turboFluidSpeechPro: return "Turbo · Fluid Speech Pro"
        case .turboGPUCohereNano: return "Turbo GPU · Cohere Nano"
        case .liveNemotronUnified: return "Live · Nemotron Unified"
        case .hybridLiveCohere2: return "Hybrid · Live + Cohere 2"
        }
    }

    var hardwareBadge: String {
        switch self {
        case .qualityCohere2: return "Q8 · GPU"
        case .balancedCohereNano: return "ANE"
        case .turboFluidSpeechPro: return "ANE"
        case .turboGPUCohereNano: return "Q8 · GPU"
        case .liveNemotronUnified: return "ANE"
        case .hybridLiveCohere2: return "ANE -> GPU"
        }
    }

    var speechModel: SettingsStore.SpeechModel {
        switch self {
        case .qualityCohere2: return .cohereV2
        case .balancedCohereNano: return .cohereV2Nano
        case .turboFluidSpeechPro: return .fluidParakeetPro
        case .turboGPUCohereNano: return .cohereV2Nano
        case .liveNemotronUnified: return .nemotronUnified
        case .hybridLiveCohere2: return .hybridLiveCohereV2
        }
    }

    var supportsCohereTranscriptMode: Bool {
        switch self {
        case .qualityCohere2, .balancedCohereNano, .turboGPUCohereNano, .hybridLiveCohere2:
            return true
        case .turboFluidSpeechPro, .liveNemotronUnified:
            return false
        }
    }

    var supportsUnifiedLatencyTier: Bool {
        switch self {
        case .liveNemotronUnified, .hybridLiveCohere2:
            return true
        case .qualityCohere2, .balancedCohereNano, .turboFluidSpeechPro, .turboGPUCohereNano:
            return false
        }
    }

    @MainActor
    var isInstalled: Bool {
        switch self {
        case .qualityCohere2:
            return Self.isCohereInstalled(model: .cohereV2, fastMode: true)
        case .balancedCohereNano:
            return Self.isCohereInstalled(model: .cohereV2Nano, fastMode: false)
        case .turboGPUCohereNano:
            return Self.isCohereInstalled(model: .cohereV2Nano, fastMode: true)
        case .turboFluidSpeechPro:
            return SettingsStore.SpeechModel.fluidParakeetPro.isInstalled
        case .liveNemotronUnified:
            return SettingsStore.SpeechModel.nemotronUnified.isInstalled
        case .hybridLiveCohere2:
            return SettingsStore.SpeechModel.nemotronUnified.isInstalled
                && Self.isCohereInstalled(model: .cohereV2, fastMode: true)
        }
    }

    @MainActor
    static func current(from settings: SettingsStore) -> LocalSpeechProfile? {
        switch settings.selectedSpeechModel {
        case .cohereV2:
            return .qualityCohere2
        case .cohereV2Nano:
            let fastEnabled = settings.cohereV2FastModePreference(for: .cohereV2Nano) ?? CohereV2SpeechModelCatalog.fastModeIsSupported
            return fastEnabled ? .turboGPUCohereNano : .balancedCohereNano
        case .fluidParakeetPro:
            return .turboFluidSpeechPro
        case .nemotronUnified:
            return .liveNemotronUnified
        case .hybridLiveCohereV2:
            return .hybridLiveCohere2
        default:
            return nil
        }
    }

    @MainActor
    func apply(to settings: SettingsStore) {
        let defaultFastIDs: Set<String> = CohereV2SpeechModelCatalog.fastModeIsSupported
            ? [SettingsStore.SpeechModel.cohereV2.rawValue, SettingsStore.SpeechModel.cohereV2Nano.rawValue]
            : []

        switch self {
        case .qualityCohere2:
            settings.setCohereV2FastMode(true, for: .cohereV2, defaultIDs: defaultFastIDs)
            if Self.isLocalCohere2BQ8Installed() {
                settings.selectedCohereV2MetalQuantization = .q8
            }
            settings.selectedSpeechModel = .cohereV2

        case .balancedCohereNano:
            settings.setCohereV2FastMode(false, for: .cohereV2Nano, defaultIDs: defaultFastIDs)
            settings.selectedSpeechModel = .cohereV2Nano

        case .turboFluidSpeechPro:
            settings.selectedSpeechModel = .fluidParakeetPro

        case .turboGPUCohereNano:
            settings.setCohereV2FastMode(true, for: .cohereV2Nano, defaultIDs: defaultFastIDs)
            settings.selectedSpeechModel = .cohereV2Nano

        case .liveNemotronUnified:
            settings.selectedSpeechModel = .nemotronUnified

        case .hybridLiveCohere2:
            settings.setCohereV2FastMode(true, for: .cohereV2, defaultIDs: defaultFastIDs)
            if Self.isLocalCohere2BQ8Installed() {
                settings.selectedCohereV2MetalQuantization = .q8
            }
            settings.selectedSpeechModel = .hybridLiveCohereV2
        }
    }

    private static func isCohereInstalled(model: SettingsStore.SpeechModel, fastMode: Bool) -> Bool {
        guard let descriptor = model.cohereV2Descriptor,
              let root = CohereV2SpeechModelCatalog.defaultModelsDirectory()
        else {
            return false
        }
        if fastMode, model == .cohereV2, self.isLocalCohere2BQ8Installed() {
            return true
        }
        return descriptor.isInstalled(in: root, fastMode: fastMode)
    }

    private static func isLocalCohere2BQ8Installed() -> Bool {
        guard let root = CohereV2SpeechModelCatalog.defaultModelsDirectory(),
              let q8 = CohereV2SpeechModelCatalog.standard.localMetalQ8
        else {
            return false
        }
        return q8.artifactsAreComplete(at: q8.cacheDirectory(in: root))
    }
}
