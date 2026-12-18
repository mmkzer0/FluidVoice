import AVFoundation
import CoreML
import CryptoKit
import Darwin
import FluidAudio
import Foundation

struct Manifest: Codable {
    let clips: [Clip]
    struct Clip: Codable {
        let id: String
        let path: String
        let sha256: String
        let category: String
        let language: String
        let referenceVerbatim: String
        let referenceClean: String
        let terms: [String]
        private enum CodingKeys: String, CodingKey {
            case id, path, sha256, category, language, terms
            case referenceVerbatim = "reference_verbatim"
            case referenceClean = "reference_clean"
        }
    }
}

struct ClipResult: Codable {
    let clipID: String
    let category: String
    let language: String
    let audioSeconds: Double
    let reference: String
    let hypothesis: String
    let wer: Double
    let cer: Double
    let termsMatched: Int
    let termsTotal: Int
    let missedTerms: [String]
    let p50WallMs: Double
    let p95WallMs: Double
    let rtfxP50: Double
    let firstPartialLatencyMs: Double?
    let finalizationLatencyMs: Double
}

struct UnifiedReport: Codable {
    let backend: String
    let accelerator: String
    let modelDirectory: String
    let latencyTierMs: Int
    let languageMode: String
    let repeats: Int
    let coldLoadMs: Double
    let footprintAfterLoadMB: Double
    let peakFootprintMB: Double
    let maxRSSMB: Double
    let warmEnergyMillijoulesPerAudioSecond: Double
    let aggregateWER: Double
    let aggregateCER: Double
    let termRecall: Double
    let p50ClipLatencyMs: Double
    let p95ClipLatencyMs: Double
    let aggregateRTFx: Double
    let categoryWER: [String: Double]
    let clips: [ClipResult]
}

enum Metrics {
    static func normalize(_ text: String) -> String {
        let folded = text.replacingOccurrences(of: "-", with: " ").replacingOccurrences(of: "/", with: " ").lowercased()
        var out = String.UnicodeScalarView()
        var lastSpace = true
        for s in folded.unicodeScalars {
            if CharacterSet.alphanumerics.contains(s) {
                out.append(s)
                lastSpace = false
            } else if !lastSpace {
                out.append(" ")
                lastSpace = true
            }
        }
        return String(out).trimmingCharacters(in: .whitespaces)
    }

    static func editDistance<T: Equatable>(_ a: [T], _ b: [T]) -> Int {
        if a.isEmpty { return b.count }
        if b.isEmpty { return a.count }
        var prev = Array(0...b.count)
        var curr = Array(repeating: 0, count: b.count + 1)
        for i in 1...a.count {
            curr[0] = i
            for j in 1...b.count {
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1))
            }
            swap(&prev, &curr)
        }
        return prev[b.count]
    }

    static func wer(ref: String, hyp: String) -> (wer: Double, edits: Int, words: Int) {
        let r = self.normalize(ref).split(separator: " ").map(String.init)
        let h = self.normalize(hyp).split(separator: " ").map(String.init)
        if r.isEmpty { return (h.isEmpty ? 0 : 1, h.count, 0) }
        let e = self.editDistance(r, h)
        return (Double(e) / Double(r.count), e, r.count)
    }

    static func cer(ref: String, hyp: String) -> (cer: Double, edits: Int, chars: Int) {
        let r = Array(self.normalize(ref))
        let h = Array(self.normalize(hyp))
        if r.isEmpty { return (h.isEmpty ? 0 : 1, h.count, 0) }
        let e = self.editDistance(r, h)
        return (Double(e) / Double(r.count), e, r.count)
    }

    static func termRecall(_ terms: [String], hyp: String) -> (matched: Int, total: Int, missed: [String]) {
        guard !terms.isEmpty else { return (0, 0, []) }
        let norm = " " + self.normalize(hyp) + " "
        var matched = 0
        var missed: [String] = []
        for t in terms {
            if norm.contains(" " + self.normalize(t) + " ") { matched += 1 } else { missed.append(t) }
        }
        return (matched, terms.count, missed)
    }

    static func percentile(_ values: [Double], p: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let s = values.sorted()
        let idx = Int(ceil(max(0, min(1, p)) * Double(s.count))) - 1
        return s[max(0, min(s.count - 1, idx))]
    }

    static func telemetry() -> (physMB: Double, peakMB: Double, maxRSSMB: Double, energyNJ: UInt64) {
        var vm = task_vm_info_data_t()
        var vmCount = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride)
        let ok = withUnsafeMutablePointer(to: &vm) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(vmCount)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &vmCount)
            }
        }
        let phys = ok == KERN_SUCCESS ? Double(vm.phys_footprint) / 1_048_576.0 : 0
        let peak = ok == KERN_SUCCESS ? Double(vm.ledger_phys_footprint_peak) / 1_048_576.0 : phys
        var ru = rusage()
        getrusage(RUSAGE_SELF, &ru)
        let rss = Double(ru.ru_maxrss) / 1_048_576.0
        var pw = task_power_info_v2_data_t()
        var pwCount = mach_msg_type_number_t(MemoryLayout<task_power_info_v2_data_t>.stride / MemoryLayout<natural_t>.stride)
        let pok = withUnsafeMutablePointer(to: &pw) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(pwCount)) {
                task_info(mach_task_self_, task_flavor_t(TASK_POWER_INFO_V2), $0, &pwCount)
            }
        }
        return (phys, peak, rss, pok == KERN_SUCCESS ? pw.task_energy : 0)
    }
}

func makeBuffer(_ samples: [Float]) throws -> AVAudioPCMBuffer {
    let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, channels: 1, interleaved: false)!
    let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count))!
    buf.frameLength = AVAudioFrameCount(samples.count)
    samples.withUnsafeBufferPointer { raw in
        buf.floatChannelData![0].update(from: raw.baseAddress!, count: samples.count)
    }
    return buf
}

@main
struct NemotronUnifiedBenchMain {
    static func arg(_ flag: String, in args: [String]) -> String? {
        guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
        return args[i + 1]
    }

    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let manifestPath = self.arg("--manifest", in: args) else {
            print("Usage: nemotron-unified-bench --manifest <manifest.json> [--tier 560|1120] [--language auto|de|en] [--repeats 3] [--output <report.json>]")
            exit(2)
        }
        let tier = self.arg("--tier", in: args) ?? "560"
        let langArg = self.arg("--language", in: args) ?? "auto"
        let repeats = Int(self.arg("--repeats", in: args) ?? "3") ?? 3
        let outputPath = self.arg("--output", in: args)

        let (chunkFrames, rightFrames): (Int, Int) = tier == "1120" ? (7, 7) : (2, 5)
        let langEnum = NemotronUnifiedLanguage(rawValue: langArg) ?? .auto
        let modelDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Caches/nemotron-labs-unified-asr-0.6b-coreml/coreml", isDirectory: true)

        do {
            let manifestURL = URL(fileURLWithPath: manifestPath)
            let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
            let baseDir = manifestURL.deletingLastPathComponent()
            let converter = AudioConverter()

            var loadedClips: [(Manifest.Clip, [Float], Double)] = []
            for c in manifest.clips {
                let clipURL = baseDir.appendingPathComponent(c.path)
                let raw = try Data(contentsOf: clipURL)
                let hash = SHA256.hash(data: raw).map { String(format: "%02x", $0) }.joined()
                guard hash == c.sha256 else { throw NSError(domain: "Bench", code: -1, userInfo: [NSLocalizedDescriptionKey: "SHA mismatch \(c.id)"]) }
                let samples = try converter.resampleAudioFile(path: clipURL.path)
                loadedClips.append((c, samples, Double(samples.count) / 16_000.0))
            }

            let mlConfig = MLModelConfiguration()
            mlConfig.computeUnits = .cpuAndNeuralEngine
            let unifiedConfig = UnifiedConfig(
                leftFrames: 70,
                chunkFrames: chunkFrames,
                rightFrames: rightFrames,
                family: .nemotronMultilingual(langEnum)
            )
            let manager = StreamingUnifiedAsrManager(
                configuration: mlConfig,
                config: unifiedConfig,
                encoderPrecision: .int8
            )

            let tLoad0 = CFAbsoluteTimeGetCurrent()
            try await manager.loadModels(from: modelDir)
            let coldLoadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0
            let afterLoad = Metrics.telemetry()

            // Warmup
            if let first = loadedClips.first {
                try await manager.reset()
                try await manager.appendAudio(try makeBuffer(first.1))
                try await manager.processBufferedAudio()
                _ = try await manager.finish()
            }

            let beforeWarm = Metrics.telemetry()
            var clipResults: [ClipResult] = []
            var totalEdits = 0, totalWords = 0, totalCEdits = 0, totalChars = 0, totalTMatch = 0, totalTTot = 0
            var totalAudioSec = 0.0, totalWallSec = 0.0
            var allWallMs: [Double] = []
            var catEdits: [String: (Int, Int)] = [:]

            let chunkSamples = unifiedConfig.chunkSamples

            for (clip, samples, dur) in loadedClips {
                var wallSamples: [Double] = []
                var lastText = ""
                var lastFirstPartialMs: Double?
                var lastFinishMs = 0.0

                for _ in 0..<max(1, repeats) {
                    try await manager.reset()
                    let t0 = CFAbsoluteTimeGetCurrent()
                    var firstPartial: Double?
                    var offset = 0
                    while offset < samples.count {
                        let end = min(offset + chunkSamples, samples.count)
                        let buf = try makeBuffer(Array(samples[offset..<end]))
                        let ct0 = CFAbsoluteTimeGetCurrent()
                        try await manager.appendAudio(buf)
                        try await manager.processBufferedAudio()
                        let partial = await manager.getPartialTranscript()
                        let dtMs = (CFAbsoluteTimeGetCurrent() - ct0) * 1000.0
                        if firstPartial == nil, !partial.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                            firstPartial = dtMs
                        }
                        offset = end
                    }
                    let ft0 = CFAbsoluteTimeGetCurrent()
                    lastText = try await manager.finish()
                    lastFinishMs = (CFAbsoluteTimeGetCurrent() - ft0) * 1000.0
                    let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                    wallSamples.append(wallMs)
                    lastFirstPartialMs = firstPartial
                }

                let w = Metrics.wer(ref: clip.referenceVerbatim, hyp: lastText)
                let ch = Metrics.cer(ref: clip.referenceVerbatim, hyp: lastText)
                let tr = Metrics.termRecall(clip.terms, hyp: lastText)
                totalEdits += w.edits; totalWords += w.words
                totalCEdits += ch.edits; totalChars += ch.chars
                totalTMatch += tr.matched; totalTTot += tr.total
                let prev = catEdits[clip.category] ?? (0, 0)
                catEdits[clip.category] = (prev.0 + w.edits, prev.1 + w.words)

                let p50 = Metrics.percentile(wallSamples, p: 0.50)
                let p95 = Metrics.percentile(wallSamples, p: 0.95)
                allWallMs.append(contentsOf: wallSamples)
                totalAudioSec += dur * Double(max(1, repeats))
                totalWallSec += wallSamples.reduce(0, +) / 1000.0

                clipResults.append(
                    ClipResult(
                        clipID: clip.id,
                        category: clip.category,
                        language: langEnum.rawValue,
                        audioSeconds: dur,
                        reference: clip.referenceVerbatim,
                        hypothesis: lastText,
                        wer: w.wer,
                        cer: ch.cer,
                        termsMatched: tr.matched,
                        termsTotal: tr.total,
                        missedTerms: tr.missed,
                        p50WallMs: p50,
                        p95WallMs: p95,
                        rtfxP50: dur / max(p50 / 1000.0, 1e-6),
                        firstPartialLatencyMs: lastFirstPartialMs,
                        finalizationLatencyMs: lastFinishMs
                    )
                )
            }

            let afterWarm = Metrics.telemetry()
            let energyMJ = afterWarm.energyNJ >= beforeWarm.energyNJ
                ? Double(afterWarm.energyNJ - beforeWarm.energyNJ) / 1_000_000.0 : 0
            var catWER: [String: Double] = [:]
            for (k, v) in catEdits { catWER[k] = v.1 > 0 ? Double(v.0) / Double(v.1) : 0 }

            let report = UnifiedReport(
                backend: "nemotron-unified-\(tier)ms-int8",
                accelerator: "ANE/CoreML (Nemotron Unified 0.6B INT8, \(unifiedConfig.latencyMs)ms, lang=\(langEnum.rawValue))",
                modelDirectory: modelDir.path,
                latencyTierMs: unifiedConfig.latencyMs,
                languageMode: langEnum.rawValue,
                repeats: repeats,
                coldLoadMs: coldLoadMs,
                footprintAfterLoadMB: afterLoad.physMB,
                peakFootprintMB: afterWarm.peakMB,
                maxRSSMB: afterWarm.maxRSSMB,
                warmEnergyMillijoulesPerAudioSecond: totalAudioSec > 0 ? energyMJ / totalAudioSec : 0,
                aggregateWER: totalWords > 0 ? Double(totalEdits) / Double(totalWords) : 0,
                aggregateCER: totalChars > 0 ? Double(totalCEdits) / Double(totalChars) : 0,
                termRecall: totalTTot > 0 ? Double(totalTMatch) / Double(totalTTot) : 1.0,
                p50ClipLatencyMs: Metrics.percentile(allWallMs, p: 0.50),
                p95ClipLatencyMs: Metrics.percentile(allWallMs, p: 0.95),
                aggregateRTFx: totalWallSec > 0 ? totalAudioSec / totalWallSec : 0,
                categoryWER: catWER,
                clips: clipResults
            )

            print(
                String(
                    format: "[%@] lang=%@ cold=%.0fms p50=%.1fms p95=%.1fms RTFx=%.1fx WER=%.2f%% CER=%.2f%% terms=%.1f%% peak=%.0fMB energy=%.1fmJ/s",
                    report.backend,
                    report.languageMode,
                    report.coldLoadMs,
                    report.p50ClipLatencyMs,
                    report.p95ClipLatencyMs,
                    report.aggregateRTFx,
                    report.aggregateWER * 100.0,
                    report.aggregateCER * 100.0,
                    report.termRecall * 100.0,
                    report.peakFootprintMB,
                    report.warmEnergyMillijoulesPerAudioSecond
                )
            )

            if let outputPath {
                let enc = JSONEncoder()
                enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
                let url = URL(fileURLWithPath: outputPath)
                try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                try enc.encode(report).write(to: url)
            }
        } catch {
            fputs("Error: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }
}
