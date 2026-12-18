import FluidAudio
import Foundation

struct ClipBenchmarkReport: Codable {
    let clipID: String
    let category: String
    let language: String
    let audioSeconds: Double
    let reference: String
    let hypothesis: String
    let wer: Double
    let cer: Double
    let wordEdits: Int
    let refWords: Int
    let termsMatched: Int
    let termsTotal: Int
    let missedTerms: [String]
    let warmWallMsSamples: [Double]
    let p50WallMs: Double
    let p95WallMs: Double
    let rtfxP50: Double
    let meanEncoderMs: Double?
    let meanDecoderMs: Double?
    let meanTimingHeadsMs: Double?
    let decoderSteps: Int?
    let alignment: AlignmentCheckSummary?
    let words: [TimedWordSample]?
    let streaming: StreamingMeasurement?
}

struct BackendBenchmarkReport: Codable {
    let backend: String
    let accelerator: String
    let modelDirectory: String
    let transcriptMode: String
    let languageOverride: String?
    let timed: Bool
    let repeats: Int
    let coldLoadMs: Double
    let footprintBeforeLoadMB: Double
    let footprintAfterLoadMB: Double
    let peakFootprintMB: Double
    let mmapWeightFileMB: Double
    let maxRSSMB: Double
    let warmWallSeconds: Double
    let warmCPUSeconds: Double
    let cpuBusyRatio: Double
    let warmEnergyMillijoules: Double
    let warmEnergyMillijoulesPerAudioSecond: Double
    let aggregateWER: Double
    let aggregateCER: Double
    let termRecall: Double
    let p50ClipLatencyMs: Double
    let p95ClipLatencyMs: Double
    let aggregateRTFx: Double
    let categoryWER: [String: Double]
    let clips: [ClipBenchmarkReport]
}

struct ParityClipReport: Codable {
    let clipID: String
    let category: String
    let baselineText: String
    let candidateText: String
    let baselineWER: Double
    let candidateWER: Double
    let baselineAlignment: AlignmentCheckSummary
    let candidateAlignment: AlignmentCheckSummary
    let parity: AlignmentParityComparison
}

struct ParityReport: Codable {
    let baselineBackend: String
    let candidateBackend: String
    let transcriptMode: String
    let clipCount: Int
    let exactTextMatches: Int
    let baselineAggregateWER: Double
    let candidateAggregateWER: Double
    let allMonotonicAndValid: Bool
    let overallMedianDriftMs: Double
    let overallP95DriftMs: Double
    let clips: [ParityClipReport]
}

enum CLI {
    static func defaultModelsRoot() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/FluidAudio/Models", isDirectory: true)
    }

    static func defaultCachesRoot() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Caches", isDirectory: true)
    }

    static func makeRunner(
        kind: BackendKind,
        modelsRoot: URL,
        cachesRoot: URL,
        proPreprocessorURL: URL?
    ) -> any BenchmarkRunner {
        switch kind {
        case .cohere2BMetalQ4B16:
            return CohereV2BenchmarkRunner(
                kind: kind,
                modelDirectory: modelsRoot.appendingPathComponent("cohere-asr-v2-2b-metal-q4b16", isDirectory: true),
                engine: .metal
            )
        case .cohere2BMetalQ8:
            return CohereV2BenchmarkRunner(
                kind: kind,
                modelDirectory: modelsRoot.appendingPathComponent("cohere-asr-v2-2b-metal-q8", isDirectory: true),
                engine: .metal
            )
        case .cohereNanoCoreML:
            return CohereV2BenchmarkRunner(
                kind: kind,
                modelDirectory: modelsRoot.appendingPathComponent("cohere-asr-v2-nano-coreml", isDirectory: true),
                engine: .coreML(nil)
            )
        case .cohereNanoMetalQ8:
            return CohereV2BenchmarkRunner(
                kind: kind,
                modelDirectory: modelsRoot.appendingPathComponent("cohere-asr-v2-nano-metal-q8", isDirectory: true),
                engine: .metal
            )
        case .fluidSpeechPro:
            return FluidSpeechProBenchmarkRunner(
                modelDirectory: modelsRoot.appendingPathComponent("fluid-parakeet-pro-coreml", isDirectory: true),
                preprocessorPackageURL: proPreprocessorURL
            )
        case .nemotron35Streaming320:
            return Nemotron35BenchmarkRunner(
                modelDirectory: cachesRoot.appendingPathComponent("nemotron-3.5-asr-streaming320-int8-CoreML", isDirectory: true)
            )
        case .nemotronUnified560Opt:
            return NemotronUnifiedOptRunner(
                kind: kind,
                modelDirectory: cachesRoot.appendingPathComponent("nemotron-labs-unified-asr-0.6b-coreml/coreml", isDirectory: true),
                chunkFrames: 2,
                rightFrames: 5
            )
        case .nemotronUnified1120Opt:
            return NemotronUnifiedOptRunner(
                kind: kind,
                modelDirectory: cachesRoot.appendingPathComponent("nemotron-labs-unified-asr-0.6b-coreml/coreml", isDirectory: true),
                chunkFrames: 7,
                rightFrames: 7
            )
        }
    }

    static func argValue(_ flag: String, in args: [String]) -> String? {
        guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
        return args[idx + 1]
    }

    static func runSingle(args: [String]) async throws {
        guard let backendName = self.argValue("--backend", in: args),
              let kind = BackendKind(rawValue: backendName)
        else {
            fputs("Error: --backend must be one of: \(BackendKind.allCases.map(\.rawValue).joined(separator: ", "))\n", stderr)
            exit(2)
        }
        guard let manifestPath = self.argValue("--manifest", in: args) else {
            fputs("Error: --manifest <path> is required\n", stderr)
            exit(2)
        }

        let modeName = self.argValue("--mode", in: args) ?? "verbatim"
        guard let transcriptMode = CohereV2TranscriptMode(rawValue: modeName) else {
            fputs("Error: --mode must be 'verbatim' or 'clean'\n", stderr)
            exit(2)
        }
        let languageOverride = self.argValue("--language", in: args)
        let repeats = Int(self.argValue("--repeats", in: args) ?? "3") ?? 3
        let timed = args.contains("--timed")
        let includeStreaming = args.contains("--streaming")
        let outputPath = self.argValue("--output", in: args)
        let proPreprocessor = self.argValue("--pro-preprocessor", in: args).map { URL(fileURLWithPath: $0) }

        let (_, clips) = try DatasetLoader.load(manifestURL: URL(fileURLWithPath: manifestPath))
        let runner = self.makeRunner(
            kind: kind,
            modelsRoot: self.defaultModelsRoot(),
            cachesRoot: self.defaultCachesRoot(),
            proPreprocessorURL: proPreprocessor
        )

        let beforeLoad = ProcessTelemetry.snapshot()
        let coldLoadMs = try await runner.loadCold()
        let afterLoad = ProcessTelemetry.snapshot()

        // Explicit unmeasured warmup pass
        if let first = clips.first {
            let lang = languageOverride ?? first.entry.language
            _ = try await runner.transcribeOffline(
                samples: first.samples,
                language: lang,
                transcriptMode: transcriptMode,
                timed: timed
            )
        }

        let beforeWarm = ProcessTelemetry.snapshot()
        var clipReports: [ClipBenchmarkReport] = []
        var totalEdits = 0
        var totalRefWords = 0
        var totalCharEdits = 0
        var totalRefChars = 0
        var totalTermsMatched = 0
        var totalTerms = 0
        var totalAudioSeconds = 0.0
        var totalWarmWallSeconds = 0.0
        var allWarmSamplesMs: [Double] = []
        var catEdits: [String: (edits: Int, words: Int)] = [:]

        for clip in clips {
            let lang = languageOverride ?? clip.entry.language
            let reference = (kind.supportsCleanMode && transcriptMode == .clean)
                ? clip.entry.referenceClean
                : clip.entry.referenceVerbatim

            var samplesMs: [Double] = []
            var encSamplesMs: [Double] = []
            var decSamplesMs: [Double] = []
            var headSamplesMs: [Double] = []
            var lastOutput: InferenceOutput?

            for _ in 0..<max(1, repeats) {
                let out = try await runner.transcribeOffline(
                    samples: clip.samples,
                    language: lang,
                    transcriptMode: transcriptMode,
                    timed: timed
                )
                samplesMs.append(out.wallSeconds * 1000.0)
                if let e = out.encoderSeconds { encSamplesMs.append(e * 1000.0) }
                if let d = out.decoderSeconds { decSamplesMs.append(d * 1000.0) }
                if let h = out.timingHeadsSeconds { headSamplesMs.append(h * 1000.0) }
                lastOutput = out
            }

            guard let output = lastOutput else { continue }
            let werResult = TextMetrics.wer(reference: reference, hypothesis: output.text)
            let cerResult = TextMetrics.cer(reference: reference, hypothesis: output.text)
            let termResult = TextMetrics.termRecall(terms: clip.entry.terms, hypothesis: output.text)

            totalEdits += werResult.edits
            totalRefWords += werResult.refWords
            totalCharEdits += cerResult.edits
            totalRefChars += cerResult.refChars
            totalTermsMatched += termResult.matched
            totalTerms += termResult.total

            let prevCat = catEdits[clip.entry.category] ?? (0, 0)
            catEdits[clip.entry.category] = (prevCat.edits + werResult.edits, prevCat.words + werResult.refWords)

            let p50Ms = TextMetrics.percentile(samplesMs, p: 0.50)
            let p95Ms = TextMetrics.percentile(samplesMs, p: 0.95)
            allWarmSamplesMs.append(contentsOf: samplesMs)
            totalAudioSeconds += clip.durationSeconds * Double(max(1, repeats))
            totalWarmWallSeconds += samplesMs.reduce(0, +) / 1000.0

            let alignmentSummary = timed && kind.supportsWordTimings
                ? AlignmentMetrics.validate(output.words)
                : nil

            let streamingResult: StreamingMeasurement? = includeStreaming && kind.supportsStreaming
                ? try await runner.transcribeStreaming(
                    clipID: clip.entry.id,
                    samples: clip.samples,
                    language: lang,
                    transcriptMode: transcriptMode
                )
                : nil

            clipReports.append(
                ClipBenchmarkReport(
                    clipID: clip.entry.id,
                    category: clip.entry.category,
                    language: lang,
                    audioSeconds: clip.durationSeconds,
                    reference: reference,
                    hypothesis: output.text,
                    wer: werResult.wer,
                    cer: cerResult.cer,
                    wordEdits: werResult.edits,
                    refWords: werResult.refWords,
                    termsMatched: termResult.matched,
                    termsTotal: termResult.total,
                    missedTerms: termResult.missed,
                    warmWallMsSamples: samplesMs,
                    p50WallMs: p50Ms,
                    p95WallMs: p95Ms,
                    rtfxP50: clip.durationSeconds / max(p50Ms / 1000.0, 1e-6),
                    meanEncoderMs: encSamplesMs.isEmpty ? nil : encSamplesMs.reduce(0, +) / Double(encSamplesMs.count),
                    meanDecoderMs: decSamplesMs.isEmpty ? nil : decSamplesMs.reduce(0, +) / Double(decSamplesMs.count),
                    meanTimingHeadsMs: headSamplesMs.isEmpty ? nil : headSamplesMs.reduce(0, +) / Double(headSamplesMs.count),
                    decoderSteps: output.decoderSteps,
                    alignment: alignmentSummary,
                    words: (timed && kind.supportsWordTimings) ? output.words : nil,
                    streaming: streamingResult
                )
            )
        }

        let afterWarm = ProcessTelemetry.snapshot()
        await runner.unload()

        let energyDeltaNJ = afterWarm.energyNanojoules >= beforeWarm.energyNanojoules
            ? afterWarm.energyNanojoules - beforeWarm.energyNanojoules
            : 0
        let energyMJ = Double(energyDeltaNJ) / 1_000_000.0
        let warmCPUSec = max(
            0.0,
            (afterWarm.cpuUserSeconds + afterWarm.cpuSystemSeconds)
                - (beforeWarm.cpuUserSeconds + beforeWarm.cpuSystemSeconds)
        )
        let weightsURL = runner.modelDirectory.appendingPathComponent("weights.bin")
        let mmapWeightMB: Double = {
            guard let attrs = try? FileManager.default.attributesOfItem(atPath: weightsURL.path),
                  let bytes = attrs[.size] as? NSNumber
            else { return 0.0 }
            return Double(bytes.int64Value) / (1024.0 * 1024.0)
        }()
        let aggWER = totalRefWords > 0 ? Double(totalEdits) / Double(totalRefWords) : 0
        let aggCER = totalRefChars > 0 ? Double(totalCharEdits) / Double(totalRefChars) : 0
        let aggTermRecall = totalTerms > 0 ? Double(totalTermsMatched) / Double(totalTerms) : 1.0
        var categoryWER: [String: Double] = [:]
        for (cat, stat) in catEdits {
            categoryWER[cat] = stat.words > 0 ? Double(stat.edits) / Double(stat.words) : 0
        }

        let report = BackendBenchmarkReport(
            backend: kind.rawValue,
            accelerator: kind.acceleratorDescription,
            modelDirectory: runner.modelDirectory.path,
            transcriptMode: modeName,
            languageOverride: languageOverride,
            timed: timed,
            repeats: repeats,
            coldLoadMs: coldLoadMs,
            footprintBeforeLoadMB: beforeLoad.physFootprintMB,
            footprintAfterLoadMB: afterLoad.physFootprintMB,
            peakFootprintMB: afterWarm.peakFootprintMB,
            mmapWeightFileMB: mmapWeightMB,
            maxRSSMB: afterWarm.maxRSSMB,
            warmWallSeconds: totalWarmWallSeconds,
            warmCPUSeconds: warmCPUSec,
            cpuBusyRatio: totalWarmWallSeconds > 0 ? warmCPUSec / totalWarmWallSeconds : 0,
            warmEnergyMillijoules: energyMJ,
            warmEnergyMillijoulesPerAudioSecond: totalAudioSeconds > 0 ? energyMJ / totalAudioSeconds : 0,
            aggregateWER: aggWER,
            aggregateCER: aggCER,
            termRecall: aggTermRecall,
            p50ClipLatencyMs: TextMetrics.percentile(allWarmSamplesMs, p: 0.50),
            p95ClipLatencyMs: TextMetrics.percentile(allWarmSamplesMs, p: 0.95),
            aggregateRTFx: totalWarmWallSeconds > 0 ? totalAudioSeconds / totalWarmWallSeconds : 0,
            categoryWER: categoryWER,
            clips: clipReports
        )

        print(
            String(
                format: "[%@] mode=%@ cold=%.0fms p50=%.1fms p95=%.1fms RTFx=%.1fx WER=%.2f%% CER=%.2f%% terms=%.1f%% dirty=%.0fMB mmap=%.0fMB cpu/wall=%.2f energy=%.1fmJ/s",
                report.backend,
                report.transcriptMode,
                report.coldLoadMs,
                report.p50ClipLatencyMs,
                report.p95ClipLatencyMs,
                report.aggregateRTFx,
                report.aggregateWER * 100.0,
                report.aggregateCER * 100.0,
                report.termRecall * 100.0,
                report.peakFootprintMB,
                report.mmapWeightFileMB,
                report.cpuBusyRatio,
                report.warmEnergyMillijoulesPerAudioSecond
            )
        )

        if let outputPath {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            let url = URL(fileURLWithPath: outputPath)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try encoder.encode(report).write(to: url)
        }
    }

    static func runParity(args: [String]) async throws {
        guard let manifestPath = self.argValue("--manifest", in: args) else {
            fputs("Error: --manifest <path> is required\n", stderr)
            exit(2)
        }
        let baselineName = self.argValue("--baseline", in: args) ?? BackendKind.cohere2BMetalQ4B16.rawValue
        let candidateName = self.argValue("--candidate", in: args) ?? BackendKind.cohere2BMetalQ8.rawValue
        guard let baselineKind = BackendKind(rawValue: baselineName),
              let candidateKind = BackendKind(rawValue: candidateName)
        else {
            fputs("Error: invalid --baseline or --candidate backend\n", stderr)
            exit(2)
        }
        let modeName = self.argValue("--mode", in: args) ?? "verbatim"
        guard let transcriptMode = CohereV2TranscriptMode(rawValue: modeName) else {
            fputs("Error: --mode must be 'verbatim' or 'clean'\n", stderr)
            exit(2)
        }
        let languageOverride = self.argValue("--language", in: args)
        let outputPath = self.argValue("--output", in: args)

        let (_, clips) = try DatasetLoader.load(manifestURL: URL(fileURLWithPath: manifestPath))
        let baseRunner = self.makeRunner(
            kind: baselineKind,
            modelsRoot: self.defaultModelsRoot(),
            cachesRoot: self.defaultCachesRoot(),
            proPreprocessorURL: nil
        )
        _ = try await baseRunner.loadCold()
        var baseOutputs: [String: InferenceOutput] = [:]
        for clip in clips {
            let lang = languageOverride ?? clip.entry.language
            baseOutputs[clip.entry.id] = try await baseRunner.transcribeOffline(
                samples: clip.samples,
                language: lang,
                transcriptMode: transcriptMode,
                timed: true
            )
        }
        await baseRunner.unload()

        let candRunner = self.makeRunner(
            kind: candidateKind,
            modelsRoot: self.defaultModelsRoot(),
            cachesRoot: self.defaultCachesRoot(),
            proPreprocessorURL: nil
        )
        _ = try await candRunner.loadCold()
        var candOutputs: [String: InferenceOutput] = [:]
        for clip in clips {
            let lang = languageOverride ?? clip.entry.language
            candOutputs[clip.entry.id] = try await candRunner.transcribeOffline(
                samples: clip.samples,
                language: lang,
                transcriptMode: transcriptMode,
                timed: true
            )
        }
        await candRunner.unload()

        var clipReports: [ParityClipReport] = []
        var exactMatches = 0
        var baseEdits = 0
        var candEdits = 0
        var totalWords = 0
        var allValid = true
        var allDrifts: [Double] = []

        for clip in clips {
            guard let baseOut = baseOutputs[clip.entry.id],
                  let candOut = candOutputs[clip.entry.id]
            else { continue }
            let reference = transcriptMode == .clean ? clip.entry.referenceClean : clip.entry.referenceVerbatim
            let bWer = TextMetrics.wer(reference: reference, hypothesis: baseOut.text)
            let cWer = TextMetrics.wer(reference: reference, hypothesis: candOut.text)
            baseEdits += bWer.edits
            candEdits += cWer.edits
            totalWords += bWer.refWords

            let bAlign = AlignmentMetrics.validate(baseOut.words)
            let cAlign = AlignmentMetrics.validate(candOut.words)
            if !bAlign.isMonotonic || !bAlign.hasValidBounds || !cAlign.isMonotonic || !cAlign.hasValidBounds
                || baseOut.cappedWindows > 0 || candOut.cappedWindows > 0
                || baseOut.untimedWindows > 0 || candOut.untimedWindows > 0
            {
                allValid = false
            }

            let parity = AlignmentMetrics.compare(
                baselineText: baseOut.text,
                candidateText: candOut.text,
                baselineWords: baseOut.words,
                candidateWords: candOut.words
            )
            if parity.exactTextMatch { exactMatches += 1 }
            let count = min(baseOut.words.count, candOut.words.count)
            for i in 0..<count where TextMetrics.normalize(baseOut.words[i].text) == TextMetrics.normalize(candOut.words[i].text) {
                allDrifts.append(abs(baseOut.words[i].start - candOut.words[i].start) * 1000.0)
            }

            clipReports.append(
                ParityClipReport(
                    clipID: clip.entry.id,
                    category: clip.entry.category,
                    baselineText: baseOut.text,
                    candidateText: candOut.text,
                    baselineWER: bWer.wer,
                    candidateWER: cWer.wer,
                    baselineAlignment: bAlign,
                    candidateAlignment: cAlign,
                    parity: parity
                )
            )
        }

        let report = ParityReport(
            baselineBackend: baselineKind.rawValue,
            candidateBackend: candidateKind.rawValue,
            transcriptMode: modeName,
            clipCount: clipReports.count,
            exactTextMatches: exactMatches,
            baselineAggregateWER: totalWords > 0 ? Double(baseEdits) / Double(totalWords) : 0,
            candidateAggregateWER: totalWords > 0 ? Double(candEdits) / Double(totalWords) : 0,
            allMonotonicAndValid: allValid,
            overallMedianDriftMs: TextMetrics.percentile(allDrifts, p: 0.50),
            overallP95DriftMs: TextMetrics.percentile(allDrifts, p: 0.95),
            clips: clipReports
        )

        print(
            String(
                format: "[parity %@ vs %@] mode=%@ exact=%d/%d baseWER=%.2f%% candWER=%.2f%% alignValid=%@ driftP50=%.1fms driftP95=%.1fms",
                report.baselineBackend,
                report.candidateBackend,
                report.transcriptMode,
                report.exactTextMatches,
                report.clipCount,
                report.baselineAggregateWER * 100.0,
                report.candidateAggregateWER * 100.0,
                report.allMonotonicAndValid ? "YES" : "NO",
                report.overallMedianDriftMs,
                report.overallP95DriftMs
            )
        )

        if let outputPath {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            let url = URL(fileURLWithPath: outputPath)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try encoder.encode(report).write(to: url)
        }
    }

    static func runPlacement(args: [String]) async throws {
        let proPreprocessor = self.argValue("--pro-preprocessor", in: args).map { URL(fileURLWithPath: $0) }
        let outputPath = self.argValue("--output", in: args)
        let suite = try await PlacementProbe.run(
            modelsRoot: self.defaultModelsRoot(),
            cachesRoot: self.defaultCachesRoot(),
            proPreprocessorURL: proPreprocessor
        )
        for comp in suite.components {
            print(
                String(
                    format: "[placement %@] %@ (%@, %@): ops=%d (ANE=%d GPU=%d CPU=%d) costShare ANE=%.1f%% GPU=%.1f%% CPU=%.1f%%",
                    comp.backend,
                    comp.component,
                    comp.requestedComputeUnits,
                    comp.structureKind,
                    comp.totalOperations,
                    comp.aneOperations,
                    comp.gpuOperations,
                    comp.cpuOperations,
                    comp.aneCostShare * 100.0,
                    comp.gpuCostShare * 100.0,
                    comp.cpuCostShare * 100.0
                )
            )
        }
        if let outputPath {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            let url = URL(fileURLWithPath: outputPath)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try encoder.encode(suite).write(to: url)
        }
    }
}

@main
struct STTHarnessMain {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let subcommand = args.first else {
            print(
                """
                Usage:
                  stt-harness list-backends
                  stt-harness run --backend <id> --manifest <manifest.json> [--mode verbatim|clean] [--language auto|en|de] [--repeats 3] [--timed] [--streaming] [--pro-preprocessor <path>] [--output <report.json>]
                  stt-harness parity --manifest <manifest.json> [--baseline cohere-2b-metal-q4b16] [--candidate cohere-2b-metal-q8] [--mode verbatim|clean] [--language auto|en|de] [--output <parity.json>]
                  stt-harness placement [--pro-preprocessor <path>] [--output <placement.json>]
                """
            )
            exit(0)
        }
        do {
            switch subcommand {
            case "list-backends":
                for kind in BackendKind.allCases {
                    print("\(kind.rawValue)\t\(kind.acceleratorDescription)")
                }
            case "run":
                try await CLI.runSingle(args: Array(args.dropFirst()))
            case "parity":
                try await CLI.runParity(args: Array(args.dropFirst()))
            case "placement":
                try await CLI.runPlacement(args: Array(args.dropFirst()))
            default:
                fputs("Unknown subcommand: \(subcommand)\n", stderr)
                exit(2)
            }
        } catch {
            fputs("Error: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }
}
