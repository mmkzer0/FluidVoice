import Accelerate
@preconcurrency import CoreML
import FluidAudio
import Foundation

/// Optimized native CoreML/ANE runner for Nemotron Labs Unified 0.6B (`560ms` / `1120ms`)
/// mirroring `FluidVoice`'s `NemotronUnifiedEngine`:
/// - preallocated reusable `MLMultiArray` inputs (`mel`, `mel_length`, `prompt_id`)
/// - preallocated `outputBackings` for encoder, decoder, and joint decision
/// - `vDSP` vectorized transpose + per-feature standardization
/// - reusable rolling window scratch buffer
/// - per-stage timing instrumentation (mel vs ANE encoder vs CPU RNNT decode)
public final class NemotronUnifiedOptRunner: BenchmarkRunner, @unchecked Sendable {
    public let kind: BackendKind
    public let modelDirectory: URL
    private let chunkFrames: Int
    private let rightFrames: Int
    private let leftFrames = 70
    private let frameSamples = 1280
    private let nMels = 128
    private let hopLength = 160
    private let blankIdx: Int32 = 4095
    private let maxSymbolsPerFrame = 10

    private var encoder: MLModel?
    private var decoder: MLModel?
    private var joint: MLModel?
    private var vocabTable: [String] = []

    private var melExtractor: AudioMelSpectrogram?
    private var melArray: MLMultiArray?
    private var lengthArray: MLMultiArray?
    private var promptArray: MLMultiArray?
    private var encoderInput: MLFeatureProvider?
    private var encoderOptions = MLPredictionOptions()
    private var decoderOptions = MLPredictionOptions()
    private var jointOptions = MLPredictionOptions()

    private var hState: MLMultiArray?
    private var cState: MLMultiArray?
    private var workH: MLMultiArray?
    private var workC: MLMultiArray?
    private var targets: MLMultiArray?
    private var targetLength: MLMultiArray?
    private var encoderStep: MLMultiArray?
    private var decoderInput: MLFeatureProvider?
    private var windowScratch: [Float] = []

    public init(kind: BackendKind, modelDirectory: URL, chunkFrames: Int, rightFrames: Int) {
        self.kind = kind
        self.modelDirectory = modelDirectory
        self.chunkFrames = chunkFrames
        self.rightFrames = rightFrames
    }

    private var windowFrames: Int { self.leftFrames + self.chunkFrames + self.rightFrames }
    private var windowSamples: Int { self.windowFrames * self.frameSamples }
    private var totalMelFrames: Int { self.windowSamples / self.hopLength + 1 }

    private static func promptID(for language: String) -> Int32 {
        switch language.lowercased() {
        case "de": return 9
        case "en": return 0
        default: return 127
        }
    }

    private static func outputBuffers(for model: MLModel) throws -> [String: MLMultiArray] {
        var out: [String: MLMultiArray] = [:]
        for (name, desc) in model.modelDescription.outputDescriptionsByName {
            guard let c = desc.multiArrayConstraint, !c.shape.isEmpty else { continue }
            out[name] = try MLMultiArray(shape: c.shape, dataType: c.dataType)
        }
        return out
    }

    public func loadCold() async throws -> Double {
        let start = CFAbsoluteTimeGetCurrent()
        let suffix = "\(self.leftFrames)_\(self.chunkFrames)_\(self.rightFrames)"
        let encConfig = MLModelConfiguration()
        encConfig.computeUnits = .cpuAndNeuralEngine
        let cpuConfig = MLModelConfiguration()
        cpuConfig.computeUnits = .cpuOnly

        let enc = try await MLModel.load(
            contentsOf: self.modelDirectory.appendingPathComponent("nemotron_unified_encoder_streaming_\(suffix)_int8.mlmodelc"),
            configuration: encConfig
        )
        let dec = try await MLModel.load(
            contentsOf: self.modelDirectory.appendingPathComponent("nemotron_unified_decoder.mlmodelc"),
            configuration: cpuConfig
        )
        let jnt = try await MLModel.load(
            contentsOf: self.modelDirectory.appendingPathComponent("nemotron_unified_joint_decision_single_step.mlmodelc"),
            configuration: cpuConfig
        )

        let vocabData = try Data(contentsOf: self.modelDirectory.appendingPathComponent("vocab.json"))
        let dict = try JSONDecoder().decode([String: String].self, from: vocabData)
        let maxID = dict.keys.compactMap(Int.init).max() ?? 0
        var table = [String](repeating: "", count: maxID + 1)
        for (k, v) in dict {
            if let idx = Int(k), idx >= 0, idx < table.count {
                table[idx] = v.replacingOccurrences(of: "\u{2581}", with: " ")
            }
        }
        self.vocabTable = table

        self.melExtractor = AudioMelSpectrogram(
            sampleRate: 16_000,
            nMels: self.nMels,
            nFFT: 512,
            hopLength: self.hopLength,
            winLength: 400,
            preemph: 0.97,
            padTo: 0,
            windowPeriodic: false
        )

        let melArr = try MLMultiArray(shape: [1, NSNumber(value: self.nMels), NSNumber(value: self.totalMelFrames)], dataType: .float32)
        let lenArr = try MLMultiArray(shape: [1], dataType: .int32)
        let prmArr = try MLMultiArray(shape: [1], dataType: .int32)
        prmArr.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = 127

        self.melArray = melArr
        self.lengthArray = lenArr
        self.promptArray = prmArr
        self.encoderInput = try MLDictionaryFeatureProvider(dictionary: [
            "mel": MLFeatureValue(multiArray: melArr),
            "mel_length": MLFeatureValue(multiArray: lenArr),
            "prompt_id": MLFeatureValue(multiArray: prmArr),
        ])

        self.encoderOptions.outputBackings = try Self.outputBuffers(for: enc)
        self.decoderOptions.outputBackings = try Self.outputBuffers(for: dec)
        self.jointOptions.outputBackings = try Self.outputBuffers(for: jnt)

        let stateShape: [NSNumber] = [2, 1, 640]
        let h = try MLMultiArray(shape: stateShape, dataType: .float32)
        let c = try MLMultiArray(shape: stateShape, dataType: .float32)
        let wh = try MLMultiArray(shape: stateShape, dataType: .float32)
        let wc = try MLMultiArray(shape: stateShape, dataType: .float32)
        let tgt = try MLMultiArray(shape: [1, 1], dataType: .int32)
        let tLen = try MLMultiArray(shape: [1], dataType: .int32)
        tLen.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = 1

        self.hState = h
        self.cState = c
        self.workH = wh
        self.workC = wc
        self.targets = tgt
        self.targetLength = tLen
        self.decoderInput = try MLDictionaryFeatureProvider(dictionary: [
            "targets": MLFeatureValue(multiArray: tgt),
            "target_length": MLFeatureValue(multiArray: tLen),
            "h_in": MLFeatureValue(multiArray: wh),
            "c_in": MLFeatureValue(multiArray: wc),
        ])

        self.windowScratch = [Float](repeating: 0, count: self.windowSamples)
        self.encoder = enc
        self.decoder = dec
        self.joint = jnt
        return (CFAbsoluteTimeGetCurrent() - start) * 1000.0
    }

    public func transcribeOffline(
        samples: [Float],
        language: String,
        transcriptMode _: CohereV2TranscriptMode,
        timed _: Bool
    ) async throws -> InferenceOutput {
        let res = try await self.runStream(samples: samples, language: language)
        return InferenceOutput(
            text: res.text,
            wallSeconds: res.wallSec,
            encoderSeconds: res.encSec,
            decoderSeconds: res.decSec,
            timingHeadsSeconds: res.melSec,
            decoderSteps: res.decodeSteps,
            cappedWindows: 0,
            untimedWindows: 0,
            words: []
        )
    }

    public func transcribeStreaming(
        clipID: String,
        samples: [Float],
        language: String,
        transcriptMode _: CohereV2TranscriptMode
    ) async throws -> StreamingMeasurement? {
        let res = try await self.runStream(samples: samples, language: language)
        let meanChunk = res.chunkTimesMs.isEmpty ? 0 : res.chunkTimesMs.reduce(0, +) / Double(res.chunkTimesMs.count)
        return StreamingMeasurement(
            clipID: clipID,
            audioSeconds: Double(samples.count) / 16_000.0,
            chunkMs: self.chunkFrames * 80,
            firstPartialLatencyMs: res.firstPartialMs,
            meanChunkComputeMs: meanChunk,
            p95ChunkComputeMs: TextMetrics.percentile(res.chunkTimesMs, p: 0.95),
            finalizationLatencyMs: res.finalFlushMs,
            totalComputeMs: res.wallSec * 1000.0,
            finalText: res.text
        )
    }

    public func unload() async {
        self.encoder = nil
        self.decoder = nil
        self.joint = nil
        self.windowScratch.removeAll(keepingCapacity: false)
    }

    private struct StreamRunResult {
        let text: String
        let wallSec: Double
        let melSec: Double
        let encSec: Double
        let decSec: Double
        let decodeSteps: Int
        let chunkTimesMs: [Double]
        let firstPartialMs: Double?
        let finalFlushMs: Double
    }

    private func runStream(samples: [Float], language: String) async throws -> StreamRunResult {
        guard let enc = self.encoder,
              let dec = self.decoder,
              let jnt = self.joint,
              let mel = self.melExtractor,
              let melArr = self.melArray,
              let lenArr = self.lengthArray,
              let prmArr = self.promptArray,
              let encInput = self.encoderInput,
              let decInput = self.decoderInput,
              let hState = self.hState,
              let cState = self.cState,
              let workH = self.workH,
              let workC = self.workC,
              let targets = self.targets
        else {
            throw NSError(domain: "STTHarness", code: -1, userInfo: [NSLocalizedDescriptionKey: "NemotronUnifiedOptRunner not loaded"])
        }

        prmArr.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = Self.promptID(for: language)
        let stateBytes = 2 * 640 * MemoryLayout<Float>.stride
        memset(hState.dataPointer, 0, stateBytes)
        memset(cState.dataPointer, 0, stateBytes)
        var lastToken = self.blankIdx

        let chunkSamples = self.chunkFrames * self.frameSamples
        let rightSamples = self.rightFrames * self.frameSamples
        let winSamples = self.windowSamples
        let totalFrames = self.totalMelFrames

        var consumed = 0
        var decodedFrames = 0
        var finalEmitted = false
        var transcript = ""
        var melSec = 0.0
        var encSec = 0.0
        var decSec = 0.0
        var decodeSteps = 0
        var chunkTimesMs: [Double] = []
        var firstPartialMs: Double?
        var finalFlushMs = 0.0

        let wall0 = CFAbsoluteTimeGetCurrent()

        func runDecoder(token: Int32) throws -> (out: MLMultiArray, h: MLMultiArray, c: MLMultiArray) {
            targets.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = token
            let res = try dec.prediction(from: decInput, options: self.decoderOptions)
            return (
                res.featureValue(for: "decoder")!.multiArrayValue!,
                res.featureValue(for: "h_out")!.multiArrayValue!,
                res.featureValue(for: "c_out")!.multiArrayValue!
            )
        }

        func processAvailable(upTo totalAvailable: Int, isFinal: Bool) async throws {
            while !finalEmitted {
                let feed = consumed == 0 ? (chunkSamples + rightSamples) : chunkSamples
                let newConsumed: Int
                if consumed + feed <= totalAvailable {
                    newConsumed = consumed + feed
                } else if isFinal, totalAvailable > consumed {
                    newConsumed = totalAvailable
                } else if isFinal, totalAvailable > 0, consumed == totalAvailable {
                    newConsumed = totalAvailable
                } else {
                    break
                }

                let isLast = isFinal && newConsumed >= totalAvailable
                if isLast { finalEmitted = true }
                var bufStart = max(0, newConsumed - winSamples)
                bufStart += (self.frameSamples - bufStart % self.frameSamples) % self.frameSamples
                consumed = newConsumed
                let validCount = newConsumed - bufStart
                let bufStartFrame = bufStart / self.frameSamples
                let holdback = isLast ? 0 : self.rightFrames

                let tMel0 = CFAbsoluteTimeGetCurrent()
                samples.withUnsafeBufferPointer { src in
                    self.windowScratch.withUnsafeMutableBufferPointer { dst in
                        if validCount > 0 {
                            dst.baseAddress!.update(from: src.baseAddress! + bufStart, count: validCount)
                        }
                        if validCount < winSamples {
                            (dst.baseAddress! + validCount).initialize(repeating: 0, count: winSamples - validCount)
                        }
                    }
                }
                let flat = mel.computeFlatTransposed(
                    audio: self.windowScratch,
                    lastAudioSample: 0,
                    paddingMode: .center,
                    expectedFrameCount: totalFrames
                ).mel

                let validFrames = validCount > 0 ? min(validCount / self.hopLength + (isLast ? 1 : 0), totalFrames) : 0
                let dstPtr = melArr.dataPointer.bindMemory(to: Float.self, capacity: self.nMels * totalFrames)
                if validFrames == 0 {
                    dstPtr.initialize(repeating: 0, count: self.nMels * totalFrames)
                } else {
                    flat.withUnsafeBufferPointer { src in
                        vDSP_mtrans(src.baseAddress!, 1, dstPtr, 1, vDSP_Length(self.nMels), vDSP_Length(totalFrames))
                    }
                    let vLen = vDSP_Length(validFrames)
                    let pad = totalFrames - validFrames
                    let unbiased: Float = validFrames > 1 ? Float(validFrames) / Float(validFrames - 1) : 1.0
                    for m in 0..<self.nMels {
                        let row = dstPtr + m * totalFrames
                        var mean: Float = 0
                        vDSP_meanv(row, 1, &mean, vLen)
                        var neg = -mean
                        vDSP_vsadd(row, 1, &neg, row, 1, vLen)
                        var meanSq: Float = 0
                        vDSP_measqv(row, 1, &meanSq, vLen)
                        let variance = validFrames > 1 ? meanSq * unbiased : 0
                        var invStd = 1.0 / (variance.squareRoot() + 1e-5)
                        vDSP_vsmul(row, 1, &invStd, row, 1, vLen)
                        if pad > 0 {
                            (row + validFrames).initialize(repeating: 0, count: pad)
                        }
                    }
                }
                lenArr.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0] = Int32(validFrames)
                melSec += CFAbsoluteTimeGetCurrent() - tMel0

                let tEnc0 = CFAbsoluteTimeGetCurrent()
                let encOut = try await enc.prediction(from: encInput, options: self.encoderOptions)
                encSec += CFAbsoluteTimeGetCurrent() - tEnc0

                let encoded = encOut.featureValue(for: "encoder")!.multiArrayValue!
                let encLenArr = encOut.featureValue(for: "encoder_length")!.multiArrayValue!
                let rawLen = encLenArr.dataType == .int32
                    ? Int(encLenArr.dataPointer.load(as: Int32.self))
                    : encLenArr[0].intValue
                let encLen = min(rawLen, encoded.shape[2].intValue)

                let localStart = decodedFrames - bufStartFrame
                let localEnd = encLen - holdback
                guard localEnd > localStart, localStart >= 0 else { continue }
                decodedFrames += localEnd - localStart

                let tDec0 = CFAbsoluteTimeGetCurrent()
                func decodeRangeSync() throws {
                    memcpy(workH.dataPointer, hState.dataPointer, stateBytes)
                    memcpy(workC.dataPointer, cState.dataPointer, stateBytes)
                    var currentTok = lastToken
                    var decStep = try runDecoder(token: currentTok)

                    let dim = encoded.shape[1].intValue
                    let stepArr: MLMultiArray
                    if let reused = self.encoderStep, reused.count == dim {
                        stepArr = reused
                    } else {
                        stepArr = try MLMultiArray(shape: [1, NSNumber(value: dim), 1], dataType: .float32)
                        self.encoderStep = stepArr
                    }
                    let encPtr = encoded.dataPointer.bindMemory(to: Float.self, capacity: encoded.count)
                    let stepPtr = stepArr.dataPointer.bindMemory(to: Float.self, capacity: dim)
                    let s1 = encoded.strides[1].intValue
                    let s2 = encoded.strides[2].intValue

                    for t in localStart..<localEnd {
                        let tOff = t * s2
                        for c in 0..<dim {
                            stepPtr[c] = encPtr[c * s1 + tOff]
                        }
                        var jInput = try MLDictionaryFeatureProvider(dictionary: [
                            "encoder_step": MLFeatureValue(multiArray: stepArr),
                            "decoder_step": MLFeatureValue(multiArray: decStep.out),
                        ])
                        for _ in 0..<self.maxSymbolsPerFrame {
                            decodeSteps += 1
                            let jOut = try jnt.prediction(from: jInput, options: self.jointOptions)
                            let tokArr = jOut.featureValue(for: "token_id")!.multiArrayValue!
                            let tok = tokArr.dataType == .int32 ? tokArr.dataPointer.load(as: Int32.self) : tokArr[0].int32Value
                            if tok == self.blankIdx { break }
                            let idx = Int(tok)
                            if idx >= 0, idx < self.vocabTable.count {
                                transcript += self.vocabTable[idx]
                            }
                            currentTok = tok
                            memcpy(workH.dataPointer, decStep.h.dataPointer, stateBytes)
                            memcpy(workC.dataPointer, decStep.c.dataPointer, stateBytes)
                            decStep = try runDecoder(token: currentTok)
                            jInput = try MLDictionaryFeatureProvider(dictionary: [
                                "encoder_step": MLFeatureValue(multiArray: stepArr),
                                "decoder_step": MLFeatureValue(multiArray: decStep.out),
                            ])
                        }
                    }
                    lastToken = currentTok
                    memcpy(hState.dataPointer, workH.dataPointer, stateBytes)
                    memcpy(cState.dataPointer, workC.dataPointer, stateBytes)
                }
                try decodeRangeSync()
                decSec += CFAbsoluteTimeGetCurrent() - tDec0
            }
        }

        // Feed in streaming chunks identical to NemotronUnifiedBench
        var offset = 0
        while offset < samples.count {
            let end = min(offset + chunkSamples, samples.count)
            let ct0 = CFAbsoluteTimeGetCurrent()
            try await processAvailable(upTo: end, isFinal: false)
            let dtMs = (CFAbsoluteTimeGetCurrent() - ct0) * 1000.0
            chunkTimesMs.append(dtMs)
            if firstPartialMs == nil, !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                firstPartialMs = dtMs
            }
            offset = end
        }
        let tf0 = CFAbsoluteTimeGetCurrent()
        try await processAvailable(upTo: samples.count, isFinal: true)
        finalFlushMs = (CFAbsoluteTimeGetCurrent() - tf0) * 1000.0
        let wallSec = CFAbsoluteTimeGetCurrent() - wall0

        return StreamRunResult(
            text: transcript.trimmingCharacters(in: .whitespaces),
            wallSec: wallSec,
            melSec: melSec,
            encSec: encSec,
            decSec: decSec,
            decodeSteps: decodeSteps,
            chunkTimesMs: chunkTimesMs,
            firstPartialMs: firstPartialMs,
            finalFlushMs: finalFlushMs
        )
    }
}
