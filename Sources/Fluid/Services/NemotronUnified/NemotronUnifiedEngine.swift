import Accelerate
@preconcurrency import CoreML
import FluidAudio
import Foundation

// MARK: - Window Planning

/// Pure frame/window scheduler mirroring NeMo `StreamingBatchedAudioBuffer` for
/// Nemotron Labs Unified 0.6B chunked-attention streaming encoders.
nonisolated struct NemotronUnifiedWindower: Sendable {
    let leftFrames: Int
    let chunkFrames: Int
    let rightFrames: Int
    let frameSamples: Int

    var windowFrames: Int { self.leftFrames + self.chunkFrames + self.rightFrames }
    var windowSamples: Int { self.windowFrames * self.frameSamples }
    var chunkSamples: Int { self.chunkFrames * self.frameSamples }
    var rightSamples: Int { self.rightFrames * self.frameSamples }

    private(set) var consumedSamples: Int = 0
    private(set) var decodedFrames: Int = 0
    private(set) var finalFlushEmitted: Bool = false

    struct WindowPlan: Equatable, Sendable {
        let bufferStart: Int
        let bufferEnd: Int
        let bufferStartFrame: Int
        let holdbackFrames: Int
        let endsAudio: Bool
    }

    init(leftFrames: Int = 70, chunkFrames: Int = 2, rightFrames: Int = 5, frameSamples: Int = 1280) {
        self.leftFrames = leftFrames
        self.chunkFrames = chunkFrames
        self.rightFrames = rightFrames
        self.frameSamples = frameSamples
    }

    mutating func nextWindow(totalSamples: Int, isFinal: Bool) -> WindowPlan? {
        guard !self.finalFlushEmitted else { return nil }
        let feed = self.consumedSamples == 0 ? self.chunkSamples + self.rightSamples : self.chunkSamples
        let newConsumed: Int
        if self.consumedSamples + feed <= totalSamples {
            newConsumed = self.consumedSamples + feed
        } else if isFinal, totalSamples > self.consumedSamples {
            newConsumed = totalSamples
        } else if isFinal, totalSamples > 0, self.consumedSamples == totalSamples {
            newConsumed = totalSamples
        } else {
            return nil
        }

        let isLast = isFinal && newConsumed >= totalSamples
        if isLast {
            self.finalFlushEmitted = true
        }
        var bufferStart = max(0, newConsumed - self.windowSamples)
        bufferStart += (self.frameSamples - bufferStart % self.frameSamples) % self.frameSamples
        self.consumedSamples = newConsumed

        return WindowPlan(
            bufferStart: bufferStart,
            bufferEnd: newConsumed,
            bufferStartFrame: bufferStart / self.frameSamples,
            holdbackFrames: isLast ? 0 : self.rightFrames,
            endsAudio: isLast
        )
    }

    mutating func decodeRange(encoderLength: Int, plan: WindowPlan) -> Range<Int>? {
        let localStart = self.decodedFrames - plan.bufferStartFrame
        let localEnd = encoderLength - plan.holdbackFrames
        guard localEnd > localStart, localStart >= 0 else { return nil }
        self.decodedFrames += localEnd - localStart
        return localStart..<localEnd
    }

    mutating func reset() {
        self.consumedSamples = 0
        self.decodedFrames = 0
        self.finalFlushEmitted = false
    }
}

// MARK: - Vectorized Per-Feature Mel Extractor

/// Native Swift log-mel extractor with reusable `MLMultiArray` buffers and `vDSP`
/// vectorized transpose + per-feature standardization (zero per-window heap allocations).
nonisolated final class NemotronUnifiedMelExtractor {
    private let mel: AudioMelSpectrogram
    let nMels: Int
    let hopLength: Int = 160
    let windowSamples: Int
    let totalFrames: Int

    let melArray: MLMultiArray
    let lengthArray: MLMultiArray
    private var transposedScratch: [Float]

    init(windowSamples: Int, nMels: Int = 128) throws {
        self.windowSamples = windowSamples
        self.nMels = nMels
        self.totalFrames = windowSamples / self.hopLength + 1
        self.mel = AudioMelSpectrogram(
            sampleRate: 16_000,
            nMels: nMels,
            nFFT: 512,
            hopLength: 160,
            winLength: 400,
            preemph: 0.97,
            padTo: 0,
            windowPeriodic: false
        )
        self.melArray = try MLMultiArray(
            shape: [1, NSNumber(value: nMels), NSNumber(value: self.totalFrames)],
            dataType: .float32
        )
        self.lengthArray = try MLMultiArray(shape: [1], dataType: .int32)
        self.transposedScratch = [Float](repeating: 0, count: nMels * self.totalFrames)
    }

    static func validFrameCount(validCount: Int, hopLength: Int = 160, totalFrames: Int, endsAudio: Bool) -> Int {
        guard validCount > 0 else { return 0 }
        return min(validCount / hopLength + (endsAudio ? 1 : 0), totalFrames)
    }

    /// Vectorized transpose `[frames, nMels] -> [nMels, frames]` followed by NeMo
    /// `normalize_type="per_feature"` (unbiased sample std + `1e-5`, zeroing pad frames).
    static func transposeAndNormalize(
        timeMajor: [Float],
        into featureMajor: UnsafeMutablePointer<Float>,
        nMels: Int,
        frames: Int,
        validFrames: Int
    ) {
        let totalCount = nMels * frames
        guard validFrames > 0 else {
            featureMajor.initialize(repeating: 0, count: totalCount)
            return
        }

        // Transpose [frames, nMels] -> [nMels, frames] so each mel bin is contiguous in memory.
        timeMajor.withUnsafeBufferPointer { src in
            guard let base = src.baseAddress else { return }
            vDSP_mtrans(base, 1, featureMajor, 1, vDSP_Length(nMels), vDSP_Length(frames))
        }

        let validLen = vDSP_Length(validFrames)
        let padCount = frames - validFrames
        let unbiasedScale: Float = validFrames > 1
            ? Float(validFrames) / Float(validFrames - 1)
            : 1.0

        for m in 0..<nMels {
            let row = featureMajor + m * frames
            var mean: Float = 0
            vDSP_meanv(row, 1, &mean, validLen)

            var negMean = -mean
            vDSP_vsadd(row, 1, &negMean, row, 1, validLen)

            var meanSq: Float = 0
            vDSP_measqv(row, 1, &meanSq, validLen)

            let variance = validFrames > 1 ? meanSq * unbiasedScale : 0
            var invStd = 1.0 / (variance.squareRoot() + 1e-5)
            vDSP_vsmul(row, 1, &invStd, row, 1, validLen)

            if padCount > 0 {
                (row + validFrames).initialize(repeating: 0, count: padCount)
            }
        }
    }

    /// Computes features in-place into the preallocated `melArray` and `lengthArray`.
    func computeInPlace(window: [Float], validCount: Int, endsAudio: Bool) -> (mel: MLMultiArray, length: MLMultiArray) {
        let flat = self.mel.computeFlatTransposed(
            audio: window,
            lastAudioSample: 0,
            paddingMode: .center,
            expectedFrameCount: self.totalFrames
        ).mel

        let validFrames = Self.validFrameCount(
            validCount: validCount,
            hopLength: self.hopLength,
            totalFrames: self.totalFrames,
            endsAudio: endsAudio
        )

        let dst = self.melArray.dataPointer.bindMemory(to: Float.self, capacity: self.nMels * self.totalFrames)
        Self.transposeAndNormalize(
            timeMajor: flat,
            into: dst,
            nMels: self.nMels,
            frames: self.totalFrames,
            validFrames: validFrames
        )

        let lenPtr = self.lengthArray.dataPointer.bindMemory(to: Int32.self, capacity: 1)
        lenPtr[0] = Int32(validFrames)
        return (self.melArray, self.lengthArray)
    }
}

// MARK: - Lightweight CoreML Feature Providers

private nonisolated final class NemotronUnifiedEncoderInput: MLFeatureProvider {
    let featureNames: Set<String> = ["mel", "mel_length", "prompt_id"]
    private let melValue: MLFeatureValue
    private let lengthValue: MLFeatureValue
    private let promptValue: MLFeatureValue

    init(mel: MLMultiArray, melLength: MLMultiArray, promptID: MLMultiArray) {
        self.melValue = MLFeatureValue(multiArray: mel)
        self.lengthValue = MLFeatureValue(multiArray: melLength)
        self.promptValue = MLFeatureValue(multiArray: promptID)
    }

    func featureValue(for featureName: String) -> MLFeatureValue? {
        switch featureName {
        case "mel": return self.melValue
        case "mel_length": return self.lengthValue
        case "prompt_id": return self.promptValue
        default: return nil
        }
    }
}

private nonisolated final class NemotronUnifiedDecoderInput: MLFeatureProvider {
    let featureNames: Set<String> = ["targets", "target_length", "h_in", "c_in"]
    private let targets: MLFeatureValue
    private let targetLength: MLFeatureValue
    private let hIn: MLFeatureValue
    private let cIn: MLFeatureValue

    init(targets: MLMultiArray, targetLength: MLMultiArray, hIn: MLMultiArray, cIn: MLMultiArray) {
        self.targets = MLFeatureValue(multiArray: targets)
        self.targetLength = MLFeatureValue(multiArray: targetLength)
        self.hIn = MLFeatureValue(multiArray: hIn)
        self.cIn = MLFeatureValue(multiArray: cIn)
    }

    func featureValue(for featureName: String) -> MLFeatureValue? {
        switch featureName {
        case "targets": return self.targets
        case "target_length": return self.targetLength
        case "h_in": return self.hIn
        case "c_in": return self.cIn
        default: return nil
        }
    }
}

private nonisolated final class NemotronUnifiedJointInput: MLFeatureProvider {
    let featureNames: Set<String> = ["encoder_step", "decoder_step"]
    private let encoderStep: MLFeatureValue
    private let decoderStep: MLFeatureValue

    init(encoderStep: MLMultiArray, decoderStep: MLMultiArray) {
        self.encoderStep = MLFeatureValue(multiArray: encoderStep)
        self.decoderStep = MLFeatureValue(multiArray: decoderStep)
    }

    func featureValue(for featureName: String) -> MLFeatureValue? {
        switch featureName {
        case "encoder_step": return self.encoderStep
        case "decoder_step": return self.decoderStep
        default: return nil
        }
    }
}

// MARK: - Greedy RNNT Decoder

private nonisolated final class NemotronUnifiedRnntDecoder {
    private let decoderModel: MLModel
    private let jointDecisionModel: MLModel
    private let blankIdx: Int32 = 4095
    private let maxSymbolsPerFrame: Int = 10
    private let stateElementCount: Int

    private let hState: MLMultiArray
    private let cState: MLMultiArray
    private let workH: MLMultiArray
    private let workC: MLMultiArray
    private let targets: MLMultiArray
    private let targetLength: MLMultiArray
    private var encoderStep: MLMultiArray?
    private let decoderInput: NemotronUnifiedDecoderInput
    private let decoderOptions = MLPredictionOptions()
    private let jointOptions = MLPredictionOptions()
    private var lastToken: Int32

    init(decoderModel: MLModel, jointDecisionModel: MLModel, layers: Int = 2, hidden: Int = 640) throws {
        self.decoderModel = decoderModel
        self.jointDecisionModel = jointDecisionModel
        self.stateElementCount = layers * hidden
        self.lastToken = self.blankIdx

        let shape: [NSNumber] = [NSNumber(value: layers), 1, NSNumber(value: hidden)]
        self.hState = try MLMultiArray(shape: shape, dataType: .float32)
        self.cState = try MLMultiArray(shape: shape, dataType: .float32)
        self.workH = try MLMultiArray(shape: shape, dataType: .float32)
        self.workC = try MLMultiArray(shape: shape, dataType: .float32)
        self.targets = try MLMultiArray(shape: [1, 1], dataType: .int32)
        self.targetLength = try MLMultiArray(shape: [1], dataType: .int32)
        self.targetLength.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = 1

        self.decoderInput = NemotronUnifiedDecoderInput(
            targets: self.targets,
            targetLength: self.targetLength,
            hIn: self.workH,
            cIn: self.workC
        )
        self.decoderOptions.outputBackings = try Self.makeOutputBuffers(for: decoderModel)
        self.jointOptions.outputBackings = try Self.makeOutputBuffers(for: jointDecisionModel)
        self.reset()
    }

    static func makeOutputBuffers(for model: MLModel) throws -> [String: MLMultiArray] {
        var buffers: [String: MLMultiArray] = [:]
        for (name, description) in model.modelDescription.outputDescriptionsByName {
            guard let constraint = description.multiArrayConstraint, !constraint.shape.isEmpty else { continue }
            buffers[name] = try MLMultiArray(shape: constraint.shape, dataType: constraint.dataType)
        }
        return buffers
    }

    func reset() {
        self.zero(self.hState)
        self.zero(self.cState)
        self.zero(self.workH)
        self.zero(self.workC)
        self.lastToken = self.blankIdx
    }

    func decode(encoded: MLMultiArray, frameRange: Range<Int>) throws -> [Int] {
        var currentToken = self.lastToken
        self.copyContiguous(self.hState, into: self.workH)
        self.copyContiguous(self.cState, into: self.workC)

        var emitted: [Int] = []
        var dec = try self.runDecoder(token: currentToken)

        let dim = encoded.shape[1].intValue
        let step = try self.reusableEncoderStep(dim: dim)
        let encPtr = encoded.dataPointer.bindMemory(to: Float.self, capacity: encoded.count)
        let stepPtr = step.dataPointer.bindMemory(to: Float.self, capacity: dim)
        let stride1 = encoded.strides[1].intValue
        let stride2 = encoded.strides[2].intValue

        for t in frameRange {
            let tOffset = t * stride2
            for c in 0..<dim {
                stepPtr[c] = encPtr[c * stride1 + tOffset]
            }

            var jointInput = NemotronUnifiedJointInput(encoderStep: step, decoderStep: dec.output)
            for _ in 0..<self.maxSymbolsPerFrame {
                let jointOutput = try self.jointDecisionModel.prediction(from: jointInput, options: self.jointOptions)
                guard let tokenArray = jointOutput.featureValue(for: "token_id")?.multiArrayValue else {
                    throw NSError(
                        domain: "NemotronUnifiedEngine",
                        code: -2,
                        userInfo: [NSLocalizedDescriptionKey: "Joint decision model missing token_id output"]
                    )
                }
                let tokenID = tokenArray.dataType == .int32
                    ? tokenArray.dataPointer.load(as: Int32.self)
                    : tokenArray[0].int32Value
                if tokenID == self.blankIdx {
                    break
                }
                emitted.append(Int(tokenID))
                currentToken = tokenID
                self.copyContiguous(dec.h, into: self.workH)
                self.copyContiguous(dec.c, into: self.workC)
                dec = try self.runDecoder(token: currentToken)
                jointInput = NemotronUnifiedJointInput(encoderStep: step, decoderStep: dec.output)
            }
        }

        self.lastToken = currentToken
        self.copyContiguous(self.workH, into: self.hState)
        self.copyContiguous(self.workC, into: self.cState)
        return emitted
    }

    private func runDecoder(token: Int32) throws -> (output: MLMultiArray, h: MLMultiArray, c: MLMultiArray) {
        self.targets.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = token
        let output = try self.decoderModel.prediction(from: self.decoderInput, options: self.decoderOptions)
        guard let decOut = output.featureValue(for: "decoder")?.multiArrayValue,
              let hOut = output.featureValue(for: "h_out")?.multiArrayValue,
              let cOut = output.featureValue(for: "c_out")?.multiArrayValue
        else {
            throw NSError(
                domain: "NemotronUnifiedEngine",
                code: -3,
                userInfo: [NSLocalizedDescriptionKey: "Nemotron Unified decoder failed to produce outputs"]
            )
        }
        return (decOut, hOut, cOut)
    }

    private func reusableEncoderStep(dim: Int) throws -> MLMultiArray {
        if let existing = self.encoderStep, existing.count == dim {
            return existing
        }
        let created = try MLMultiArray(shape: [1, NSNumber(value: dim), 1], dataType: .float32)
        self.encoderStep = created
        return created
    }

    private func zero(_ array: MLMultiArray) {
        memset(array.dataPointer, 0, self.stateElementCount * MemoryLayout<Float>.stride)
    }

    private func copyContiguous(_ src: MLMultiArray, into dst: MLMultiArray) {
        let dstPtr = dst.dataPointer.bindMemory(to: Float.self, capacity: self.stateElementCount)
        let srcPtr = src.dataPointer.bindMemory(to: Float.self, capacity: self.stateElementCount)
        dstPtr.update(from: srcPtr, count: self.stateElementCount)
    }
}

// MARK: - Streaming CoreML / ANE Actor

/// Native CoreML/ANE streaming runtime for `nvidia/nemotron-labs-unified-asr-0.6b` INT8.
///
/// Encoder runs strictly on `.cpuAndNeuralEngine` (0% GPU; verified 99.6%-99.8% ANE via
/// `MLComputePlan`). Decoder and single-step joint run on `.cpuOnly`. All tensor buffers
/// are preallocated once per load to avoid per-chunk heap churn.
actor NemotronUnifiedEngine {
    static let decoderFilename = "nemotron_unified_decoder.mlmodelc"
    static let jointFilename = "nemotron_unified_joint_decision_single_step.mlmodelc"
    static let vocabFilename = "vocab.json"

    private var tier: SettingsStore.NemotronUnifiedLatencyTier
    private var language: SettingsStore.NemotronUnifiedLanguage
    private var encoder: MLModel?
    private var encoderInput: NemotronUnifiedEncoderInput?
    private var encoderOptions = MLPredictionOptions()
    private var promptIDArray: MLMultiArray?
    private var melExtractor: NemotronUnifiedMelExtractor?
    private var rnntDecoder: NemotronUnifiedRnntDecoder?
    private var windower: NemotronUnifiedWindower
    private var vocabTable: [String] = []

    private var rollingSamples: [Float] = []
    private var samplesGlobalStart: Int = 0
    private var windowScratch: [Float] = []
    private var transcriptCache: String = ""

    private(set) var loadedDirectory: URL?
    private(set) var loadedTier: SettingsStore.NemotronUnifiedLatencyTier?

    init(
        tier: SettingsStore.NemotronUnifiedLatencyTier = .low560ms,
        language: SettingsStore.NemotronUnifiedLanguage = .auto
    ) {
        self.tier = tier
        self.language = language
        self.windower = NemotronUnifiedWindower(
            leftFrames: tier.leftFrames,
            chunkFrames: tier.chunkFrames,
            rightFrames: tier.rightFrames
        )
    }

    var isLoaded: Bool {
        self.encoder != nil && self.rnntDecoder != nil && self.melExtractor != nil
    }

    static func candidateDirectories() -> [URL] {
        let home = FileManager.default.homeDirectoryForCurrentUser
        return [
            home.appendingPathComponent("Library/Application Support/FluidAudio/Models/nemotron-labs-unified-asr-0.6b-coreml/coreml", isDirectory: true),
            home.appendingPathComponent("Library/Caches/nemotron-labs-unified-asr-0.6b-coreml/coreml", isDirectory: true),
        ]
    }

    static func installedDirectory(for tier: SettingsStore.NemotronUnifiedLatencyTier) -> URL? {
        let fm = FileManager.default
        for dir in self.candidateDirectories() {
            let required = [
                tier.encoderFilename,
                self.decoderFilename,
                self.jointFilename,
                self.vocabFilename,
            ]
            let allPresent = required.allSatisfy { fm.fileExists(atPath: dir.appendingPathComponent($0).path) }
            if allPresent {
                return dir
            }
        }
        return nil
    }

    func load(
        from directory: URL,
        tier: SettingsStore.NemotronUnifiedLatencyTier,
        language: SettingsStore.NemotronUnifiedLanguage
    ) async throws {
        if self.isLoaded, self.loadedDirectory == directory, self.loadedTier == tier {
            self.setLanguage(language)
            return
        }

        // INT8 streaming encoders must stay on CPU+ANE: `.all` crashes MPSGraph MLIR pass.
        let encoderConfig = MLModelConfiguration()
        encoderConfig.computeUnits = .cpuAndNeuralEngine

        let cpuConfig = MLModelConfiguration()
        cpuConfig.computeUnits = .cpuOnly

        let encoderURL = directory.appendingPathComponent(tier.encoderFilename)
        let decoderURL = directory.appendingPathComponent(Self.decoderFilename)
        let jointURL = directory.appendingPathComponent(Self.jointFilename)
        let vocabURL = directory.appendingPathComponent(Self.vocabFilename)

        let loadedEncoder = try await MLModel.load(contentsOf: encoderURL, configuration: encoderConfig)
        let loadedDecoder = try await MLModel.load(contentsOf: decoderURL, configuration: cpuConfig)
        let loadedJoint = try await MLModel.load(contentsOf: jointURL, configuration: cpuConfig)
        let loadedVocab = try Self.loadVocabTable(from: vocabURL)

        let newWindower = NemotronUnifiedWindower(
            leftFrames: tier.leftFrames,
            chunkFrames: tier.chunkFrames,
            rightFrames: tier.rightFrames
        )
        let extractor = try NemotronUnifiedMelExtractor(windowSamples: newWindower.windowSamples, nMels: 128)
        let promptArray = try MLMultiArray(shape: [1], dataType: .int32)
        promptArray.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = language.promptID

        let encOptions = MLPredictionOptions()
        encOptions.outputBackings = try NemotronUnifiedRnntDecoder.makeOutputBuffers(for: loadedEncoder)

        self.tier = tier
        self.language = language
        self.windower = newWindower
        self.encoder = loadedEncoder
        self.melExtractor = extractor
        self.promptIDArray = promptArray
        self.encoderInput = NemotronUnifiedEncoderInput(
            mel: extractor.melArray,
            melLength: extractor.lengthArray,
            promptID: promptArray
        )
        self.encoderOptions = encOptions
        self.rnntDecoder = try NemotronUnifiedRnntDecoder(
            decoderModel: loadedDecoder,
            jointDecisionModel: loadedJoint
        )
        self.vocabTable = loadedVocab
        self.windowScratch = [Float](repeating: 0, count: newWindower.windowSamples)
        self.loadedDirectory = directory
        self.loadedTier = tier
        self.resetStream()
    }

    func setLanguage(_ newLanguage: SettingsStore.NemotronUnifiedLanguage) {
        self.language = newLanguage
        if let promptIDArray {
            promptIDArray.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = newLanguage.promptID
        }
    }

    func resetStream() {
        self.rollingSamples.removeAll(keepingCapacity: true)
        self.samplesGlobalStart = 0
        self.windower.reset()
        self.rnntDecoder?.reset()
        self.transcriptCache.removeAll(keepingCapacity: true)
    }

    func appendSamples(_ samples: [Float]) {
        guard !samples.isEmpty else { return }
        self.rollingSamples.append(contentsOf: samples)
    }

    func processBufferedAudio() async throws -> String {
        try await self.processAvailableWindows(isFinal: false)
        return self.transcriptCache.trimmingCharacters(in: .whitespaces)
    }

    func finish() async throws -> String {
        try await self.processAvailableWindows(isFinal: true)
        let finalText = self.transcriptCache.trimmingCharacters(in: .whitespaces)
        self.resetStream()
        return finalText
    }

    func partialTranscript() -> String {
        self.transcriptCache.trimmingCharacters(in: .whitespaces)
    }

    func unload() {
        self.resetStream()
        self.encoder = nil
        self.encoderInput = nil
        self.melExtractor = nil
        self.rnntDecoder = nil
        self.promptIDArray = nil
        self.loadedDirectory = nil
        self.loadedTier = nil
        self.rollingSamples.removeAll(keepingCapacity: false)
        self.windowScratch.removeAll(keepingCapacity: false)
    }

    // MARK: - Private Pipeline

    private func processAvailableWindows(isFinal: Bool) async throws {
        guard self.encoder != nil, self.melExtractor != nil, self.rnntDecoder != nil else {
            throw NSError(
                domain: "NemotronUnifiedEngine",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Nemotron Unified engine is not loaded"]
            )
        }

        while let plan = self.windower.nextWindow(
            totalSamples: self.samplesGlobalStart + self.rollingSamples.count,
            isFinal: isFinal
        ) {
            try await self.processWindow(plan)
            self.trimRollingSamples()
        }
    }

    private func processWindow(_ plan: NemotronUnifiedWindower.WindowPlan) async throws {
        guard let encoder, let encoderInput, let melExtractor, let rnntDecoder else { return }

        let localStart = plan.bufferStart - self.samplesGlobalStart
        let localEnd = plan.bufferEnd - self.samplesGlobalStart
        guard localStart >= 0, localEnd <= self.rollingSamples.count else {
            throw NSError(
                domain: "NemotronUnifiedEngine",
                code: -4,
                userInfo: [NSLocalizedDescriptionKey: "Streaming window out of bounds"]
            )
        }
        let validCount = localEnd - localStart
        let windowLen = self.windower.windowSamples
        if self.windowScratch.count != windowLen {
            self.windowScratch = [Float](repeating: 0, count: windowLen)
        }

        self.rollingSamples.withUnsafeBufferPointer { src in
            self.windowScratch.withUnsafeMutableBufferPointer { dst in
                guard let sBase = src.baseAddress, let dBase = dst.baseAddress else { return }
                if validCount > 0 {
                    dBase.update(from: sBase + localStart, count: validCount)
                }
                if validCount < windowLen {
                    (dBase + validCount).initialize(repeating: 0, count: windowLen - validCount)
                }
            }
        }

        _ = melExtractor.computeInPlace(
            window: self.windowScratch,
            validCount: validCount,
            endsAudio: plan.endsAudio
        )

        let encoderOutput = try await encoder.prediction(from: encoderInput, options: self.encoderOptions)
        guard let encoded = encoderOutput.featureValue(for: "encoder")?.multiArrayValue,
              let encodedLength = encoderOutput.featureValue(for: "encoder_length")?.multiArrayValue
        else {
            throw NSError(
                domain: "NemotronUnifiedEngine",
                code: -5,
                userInfo: [NSLocalizedDescriptionKey: "Nemotron Unified encoder missing outputs"]
            )
        }

        let rawEncLen = encodedLength.dataType == .int32
            ? Int(encodedLength.dataPointer.load(as: Int32.self))
            : encodedLength[0].intValue
        let encoderLength = min(rawEncLen, encoded.shape[2].intValue)

        guard let range = self.windower.decodeRange(encoderLength: encoderLength, plan: plan) else {
            return
        }

        let tokens = try rnntDecoder.decode(encoded: encoded, frameRange: range)
        for tokenID in tokens {
            guard tokenID >= 0, tokenID < self.vocabTable.count else { continue }
            let piece = self.vocabTable[tokenID]
            if !piece.isEmpty {
                self.transcriptCache += piece
            }
        }
    }

    private func trimRollingSamples() {
        let keepFrom = max(0, self.windower.consumedSamples - self.windower.windowSamples)
        let dropCount = keepFrom - self.samplesGlobalStart
        guard dropCount > 0, dropCount <= self.rollingSamples.count else { return }
        self.rollingSamples.removeFirst(dropCount)
        self.samplesGlobalStart += dropCount
    }

    private static func loadVocabTable(from url: URL) throws -> [String] {
        let data = try Data(contentsOf: url)
        let dict = try JSONDecoder().decode([String: String].self, from: data)
        let maxID = dict.keys.compactMap(Int.init).max() ?? 0
        var table = [String](repeating: "", count: maxID + 1)
        for (key, piece) in dict {
            guard let idx = Int(key), idx >= 0, idx < table.count else { continue }
            table[idx] = piece.replacingOccurrences(of: "\u{2581}", with: " ")
        }
        return table
    }
}
