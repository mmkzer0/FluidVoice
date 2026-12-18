import Darwin
import Foundation

// MARK: - Text Normalization & Accuracy Metrics

public enum TextMetrics {
    /// Normalizes a transcript for WER/CER evaluation: lowercases, strips punctuation
    /// while preserving Unicode letters/digits (including German umlauts and sharp-s),
    /// and collapses whitespace.
    public static func normalize(_ text: String) -> String {
        let folded = text
            .replacingOccurrences(of: "-", with: " ")
            .replacingOccurrences(of: "/", with: " ")
            .lowercased()
        var scalars = String.UnicodeScalarView()
        var lastWasSpace = true
        for scalar in folded.unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar) {
                scalars.append(scalar)
                lastWasSpace = false
            } else if !lastWasSpace {
                scalars.append(" ")
                lastWasSpace = true
            }
        }
        return String(scalars).trimmingCharacters(in: .whitespaces)
    }

    public static func words(_ text: String) -> [String] {
        let normalized = self.normalize(text)
        guard !normalized.isEmpty else { return [] }
        return normalized.split(separator: " ").map(String.init)
    }

    public static func editDistance<T: Equatable>(_ a: [T], _ b: [T]) -> Int {
        if a.isEmpty { return b.count }
        if b.isEmpty { return a.count }
        var prev = Array(0...b.count)
        var curr = Array(repeating: 0, count: b.count + 1)
        for i in 1...a.count {
            curr[0] = i
            for j in 1...b.count {
                let cost = a[i - 1] == b[j - 1] ? 0 : 1
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            }
            swap(&prev, &curr)
        }
        return prev[b.count]
    }

    public static func wer(reference: String, hypothesis: String) -> (wer: Double, edits: Int, refWords: Int) {
        let ref = self.words(reference)
        let hyp = self.words(hypothesis)
        if ref.isEmpty {
            return (hyp.isEmpty ? 0.0 : 1.0, hyp.count, 0)
        }
        let edits = self.editDistance(ref, hyp)
        return (Double(edits) / Double(ref.count), edits, ref.count)
    }

    public static func cer(reference: String, hypothesis: String) -> (cer: Double, edits: Int, refChars: Int) {
        let ref = Array(self.normalize(reference))
        let hyp = Array(self.normalize(hypothesis))
        if ref.isEmpty {
            return (hyp.isEmpty ? 0.0 : 1.0, hyp.count, 0)
        }
        let edits = self.editDistance(ref, hyp)
        return (Double(edits) / Double(ref.count), edits, ref.count)
    }

    /// Computes exact normalized recall over a list of technical/domain terms.
    public static func termRecall(terms: [String], hypothesis: String) -> (matched: Int, total: Int, missed: [String]) {
        guard !terms.isEmpty else { return (0, 0, []) }
        let normalizedHyp = " " + self.normalize(hypothesis) + " "
        var matched = 0
        var missed: [String] = []
        for term in terms {
            let needle = " " + self.normalize(term) + " "
            if normalizedHyp.contains(needle) {
                matched += 1
            } else {
                missed.append(term)
            }
        }
        return (matched, terms.count, missed)
    }

    /// Computes nearest-rank percentile on a sorted or unsorted array of samples.
    public static func percentile(_ values: [Double], p: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let clamped = max(0, min(1, p))
        let index = Int(ceil(clamped * Double(sorted.count))) - 1
        return sorted[max(0, min(sorted.count - 1, index))]
    }
}

// MARK: - Alignment Parity Metrics

public struct TimedWordSample: Codable, Sendable, Equatable {
    public let text: String
    public let start: Double
    public let end: Double

    public init(text: String, start: Double, end: Double) {
        self.text = text
        self.start = start
        self.end = end
    }
}

public struct AlignmentCheckSummary: Codable, Sendable, Equatable {
    public let wordCount: Int
    public let isMonotonic: Bool
    public let hasValidBounds: Bool
    public let nonMonotonicCount: Int
}

public struct AlignmentParityComparison: Codable, Sendable, Equatable {
    public let exactTextMatch: Bool
    public let wordCountMatch: Bool
    public let comparedWords: Int
    public let medianStartDriftMs: Double
    public let p95StartDriftMs: Double
    public let maxStartDriftMs: Double
    public let within20msFraction: Double
    public let within40msFraction: Double
}

public enum AlignmentMetrics {
    public static func validate(_ words: [TimedWordSample]) -> AlignmentCheckSummary {
        var validBounds = true
        var nonMonotonic = 0
        var prevStart = -Double.infinity
        for word in words {
            if word.start < -0.001 || word.end < word.start - 0.001 {
                validBounds = false
            }
            if word.start + 0.001 < prevStart {
                nonMonotonic += 1
            }
            prevStart = word.start
        }
        return AlignmentCheckSummary(
            wordCount: words.count,
            isMonotonic: nonMonotonic == 0,
            hasValidBounds: validBounds,
            nonMonotonicCount: nonMonotonic
        )
    }

    public static func compare(
        baselineText: String,
        candidateText: String,
        baselineWords: [TimedWordSample],
        candidateWords: [TimedWordSample]
    ) -> AlignmentParityComparison {
        let exactText = TextMetrics.normalize(baselineText) == TextMetrics.normalize(candidateText)
        let wordCountMatch = baselineWords.count == candidateWords.count
        let count = min(baselineWords.count, candidateWords.count)
        var driftsMs: [Double] = []
        driftsMs.reserveCapacity(count)
        for i in 0..<count {
            if TextMetrics.normalize(baselineWords[i].text) == TextMetrics.normalize(candidateWords[i].text) {
                driftsMs.append(abs(baselineWords[i].start - candidateWords[i].start) * 1000.0)
            }
        }
        let within20 = driftsMs.isEmpty ? 0.0 : Double(driftsMs.filter { $0 <= 20.0 }.count) / Double(driftsMs.count)
        let within40 = driftsMs.isEmpty ? 0.0 : Double(driftsMs.filter { $0 <= 40.0 }.count) / Double(driftsMs.count)
        return AlignmentParityComparison(
            exactTextMatch: exactText,
            wordCountMatch: wordCountMatch,
            comparedWords: driftsMs.count,
            medianStartDriftMs: TextMetrics.percentile(driftsMs, p: 0.50),
            p95StartDriftMs: TextMetrics.percentile(driftsMs, p: 0.95),
            maxStartDriftMs: driftsMs.max() ?? 0.0,
            within20msFraction: within20,
            within40msFraction: within40
        )
    }
}

// MARK: - Process Memory & Energy Telemetry

public struct ProcessTelemetrySnapshot: Codable, Sendable {
    public let physFootprintMB: Double
    public let peakFootprintMB: Double
    public let maxRSSMB: Double
    public let energyNanojoules: UInt64
    public let cpuUserSeconds: Double
    public let cpuSystemSeconds: Double
}

public enum ProcessTelemetry {
    public static func snapshot() -> ProcessTelemetrySnapshot {
        var vmInfo = task_vm_info_data_t()
        var vmCount = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride)
        let vmResult = withUnsafeMutablePointer(to: &vmInfo) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(vmCount)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &vmCount)
            }
        }
        let physMB = vmResult == KERN_SUCCESS ? Double(vmInfo.phys_footprint) / (1024.0 * 1024.0) : 0
        let peakMB = vmResult == KERN_SUCCESS ? Double(vmInfo.ledger_phys_footprint_peak) / (1024.0 * 1024.0) : physMB

        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        let maxRSSMB = Double(usage.ru_maxrss) / (1024.0 * 1024.0)
        let userSec = Double(usage.ru_utime.tv_sec) + Double(usage.ru_utime.tv_usec) / 1_000_000.0
        let sysSec = Double(usage.ru_stime.tv_sec) + Double(usage.ru_stime.tv_usec) / 1_000_000.0

        var powerInfo = task_power_info_v2_data_t()
        var powerCount = mach_msg_type_number_t(
            MemoryLayout<task_power_info_v2_data_t>.stride / MemoryLayout<natural_t>.stride
        )
        let powerResult = withUnsafeMutablePointer(to: &powerInfo) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(powerCount)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_POWER_INFO_V2), intPtr, &powerCount)
            }
        }
        let energyNJ: UInt64 = powerResult == KERN_SUCCESS ? powerInfo.task_energy : 0

        return ProcessTelemetrySnapshot(
            physFootprintMB: physMB,
            peakFootprintMB: peakMB,
            maxRSSMB: maxRSSMB,
            energyNanojoules: energyNJ,
            cpuUserSeconds: userSec,
            cpuSystemSeconds: sysSec
        )
    }
}
