import Foundation
import MLX
import MLXLMCommon

/// A row limit affects expert work and acceptance, never target values in live rows.
enum Inkling2RowSkip {
    static let enabled = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP"] != "0"
    static let minRows: Int = {
        let parsed = Int(ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP_MIN_ROWS"] ?? "")
        return parsed.map { max(1, min($0, 8)) } ?? 2
    }()
    static let thresholds: [Float] = {
        let defaultThresholds: [Float] = [0.0, 0.30, 0.50, 0.58, 0.65, 0.70, 0.75]
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP_THRESHOLDS"] {
            let parts = raw.split(separator: ",").compactMap { Float($0.trimmingCharacters(in: .whitespaces)) }
                .filter(\.isFinite)
            if !parts.isEmpty {
                return (0 ..< 7).map { $0 < parts.count ? parts[$0] : parts.last! }
            }
        }
        if let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_ROW_SKIP_THRESHOLD"],
            let parsed = Float(raw), parsed.isFinite
        {
            return [Float](repeating: parsed, count: 7)
        }
        return defaultThresholds
    }()
    private final class Constants: @unchecked Sendable {
        let one = MLXArray([Float(1)])
        let oneRow = MLXArray([Int32(1)])
        let three = MLXArray([Int32(3)])
        let unlimited = MLXArray([Int32(1_000_000)])
    }
    private static let constants = Constants()
    static var one: MLXArray { constants.one }
    static var oneRow: MLXArray { constants.oneRow }
    static var three: MLXArray { constants.three }
    static var unlimited: MLXArray { constants.unlimited }
    static var rows: MLXArray { CBv2MTPVerificationRowLimit.current?.array ?? unlimited }

    static func routingInputs(_ inputs: [MLXArray]) -> [MLXArray] {
        guard enabled else { return inputs }
        var result = inputs
        result.append(rows)
        return result
    }
}

struct Inkling2DSparkRowSelection {
    let ids: MLXArray
    let probability: MLXArray
    let rowCount: MLXArray
}
