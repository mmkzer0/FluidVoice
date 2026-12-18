import Foundation
import XCTest
@testable import STTHarness

final class MetricsTests: XCTestCase {
    func testNormalizePreservesGermanUmlautsAndStripsPunctuation() {
        XCTAssertEqual(
            TextMetrics.normalize("Äh, wir nutzen CoreML/Metal-4 für KV-Cache Prefill!"),
            "äh wir nutzen coreml metal 4 für kv cache prefill"
        )
    }

    func testWERAndCER() {
        let exact = TextMetrics.wer(reference: "Hello, world!", hypothesis: "hello world")
        XCTAssertEqual(exact.wer, 0.0, accuracy: 1e-9)
        XCTAssertEqual(exact.edits, 0)

        let oneSub = TextMetrics.wer(reference: "one two three four", hypothesis: "one two five four")
        XCTAssertEqual(oneSub.wer, 0.25, accuracy: 1e-9)
        XCTAssertEqual(oneSub.edits, 1)

        let cer = TextMetrics.cer(reference: "abc", hypothesis: "axc")
        XCTAssertEqual(cer.cer, 1.0 / 3.0, accuracy: 1e-9)
    }

    func testTermRecall() {
        let recall = TextMetrics.termRecall(
            terms: ["CoreML", "KV-Cache", "quantization"],
            hypothesis: "We run CoreML with KV-Cache and INT8 weights."
        )
        XCTAssertEqual(recall.matched, 2)
        XCTAssertEqual(recall.total, 3)
        XCTAssertEqual(recall.missed, ["quantization"])
    }

    func testPercentiles() {
        let values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        XCTAssertEqual(TextMetrics.percentile(values, p: 0.50), 50.0)
        XCTAssertEqual(TextMetrics.percentile(values, p: 0.95), 100.0)
    }

    func testAlignmentValidationAndParity() {
        let base = [
            TimedWordSample(text: "hello", start: 0.10, end: 0.40),
            TimedWordSample(text: "world", start: 0.45, end: 0.80),
        ]
        let cand = [
            TimedWordSample(text: "hello", start: 0.11, end: 0.41),
            TimedWordSample(text: "world", start: 0.47, end: 0.82),
        ]
        let check = AlignmentMetrics.validate(base)
        XCTAssertTrue(check.isMonotonic)
        XCTAssertTrue(check.hasValidBounds)

        let parity = AlignmentMetrics.compare(
            baselineText: "Hello world.",
            candidateText: "hello world",
            baselineWords: base,
            candidateWords: cand
        )
        XCTAssertTrue(parity.exactTextMatch)
        XCTAssertTrue(parity.wordCountMatch)
        XCTAssertEqual(parity.comparedWords, 2)
        XCTAssertEqual(parity.within20msFraction, 1.0, accuracy: 1e-9)
        XCTAssertEqual(parity.maxStartDriftMs, 20.0, accuracy: 1e-6)
    }
}
