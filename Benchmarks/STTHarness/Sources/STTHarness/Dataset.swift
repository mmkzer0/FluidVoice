import CryptoKit
import FluidAudio
import Foundation

public struct BenchmarkDatasetManifest: Codable, Sendable {
    public let version: Int
    public let description: String
    public let clips: [ClipEntry]

    public struct ClipEntry: Codable, Sendable {
        public let id: String
        public let path: String
        public let sha256: String
        public let category: String
        public let language: String
        public let referenceVerbatim: String
        public let referenceClean: String
        public let terms: [String]

        private enum CodingKeys: String, CodingKey {
            case id, path, sha256, category, language, terms
            case referenceVerbatim = "reference_verbatim"
            case referenceClean = "reference_clean"
        }
    }
}

public struct LoadedBenchmarkClip: Sendable {
    public let entry: BenchmarkDatasetManifest.ClipEntry
    public let audioURL: URL
    public let samples: [Float]
    public let durationSeconds: Double
}

public enum DatasetLoader {
    public enum LoaderError: LocalizedError {
        case checksumMismatch(clipID: String, expected: String, actual: String)
        case emptyAudio(clipID: String)

        public var errorDescription: String? {
            switch self {
            case let .checksumMismatch(clipID, expected, actual):
                return "SHA-256 mismatch for clip '\(clipID)': expected \(expected), got \(actual)"
            case let .emptyAudio(clipID):
                return "Clip '\(clipID)' decoded to zero audio samples"
            }
        }
    }

    public static func load(manifestURL: URL, verifyChecksums: Bool = true) throws -> (
        manifest: BenchmarkDatasetManifest,
        clips: [LoadedBenchmarkClip]
    ) {
        let data = try Data(contentsOf: manifestURL)
        let manifest = try JSONDecoder().decode(BenchmarkDatasetManifest.self, from: data)
        let baseDir = manifestURL.deletingLastPathComponent()
        let converter = AudioConverter()

        var loaded: [LoadedBenchmarkClip] = []
        loaded.reserveCapacity(manifest.clips.count)

        for entry in manifest.clips {
            let clipURL = baseDir.appendingPathComponent(entry.path)
            if verifyChecksums {
                let raw = try Data(contentsOf: clipURL)
                let hash = SHA256.hash(data: raw).map { String(format: "%02x", $0) }.joined()
                guard hash == entry.sha256 else {
                    throw LoaderError.checksumMismatch(clipID: entry.id, expected: entry.sha256, actual: hash)
                }
            }
            let samples = try converter.resampleAudioFile(path: clipURL.path)
            guard !samples.isEmpty else { throw LoaderError.emptyAudio(clipID: entry.id) }
            loaded.append(
                LoadedBenchmarkClip(
                    entry: entry,
                    audioURL: clipURL,
                    samples: samples,
                    durationSeconds: Double(samples.count) / 16_000.0
                )
            )
        }
        return (manifest, loaded)
    }
}
