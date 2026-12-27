import Foundation

/// What a kernel's numbers are: their order, names, units and pictures. The table is written by
/// `ios/rust/src/layout.rs`, whose tests take every kernel's real result apart with it.
struct ResultLayout: Codable, Equatable, Sendable {
    let id: UInt32
    let parts: [Part]
    let pictures: [Picture]

    struct Field: Codable, Equatable, Sendable {
        let key: String
        let name: String
        let unit: String
    }

    /// How many there are of something: a number, the key of an earlier value, or whatever is left.
    enum Count: Codable, Equatable, Sendable {
        case number(Int)
        case value(String)
        case rest

        init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            if let number = try? container.decode(Int.self) {
                self = .number(number)
            } else {
                let key = try container.decode(String.self)
                self = key == "rest" ? .rest : .value(key)
            }
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.singleValueContainer()
            switch self {
            case .number(let number): try container.encode(number)
            case .value(let key): try container.encode(key)
            case .rest: try container.encode("rest")
            }
        }
    }

    /// An evenly spaced column that is not in the result: up to `last`, or `step` apart.
    struct Along: Codable, Equatable, Sendable {
        let key: String
        let name: String
        let unit: String
        let first: Double
        let last: Double?
        let step: Double?
    }

    /// A value that is not a measurement, and what it says.
    struct Hole: Codable, Equatable, Sendable {
        let value: Double
        let name: String
    }

    struct Part: Codable, Equatable, Sendable {
        enum Kind: String, Codable, Sendable { case value, rows, columns, image }
        let kind: Kind
        let key: String
        let name: String
        let unit: String?
        let rows: Count?
        let sets: Count?
        let along: Along?
        let columns: [Field]?
        let width: Count?
        let height: Count?
        let frames: Count?
        let frame: String?
        let up: Bool?
        let hole: Hole?
    }

    struct Series: Codable, Equatable, Sendable {
        enum Marks: String, Codable, Sendable { case line, dots, bars }
        let x: String
        let y: String
        let marks: Marks
    }

    struct Layer: Codable, Equatable, Sendable {
        enum Kind: String, Codable, Sendable { case dots, path, arrows, squares, links }
        let kind: Kind
        let x: String
        let y: String
        let colour: String?
        let closed: Bool?
        let toX: String?
        let toY: String?
        let side: String?
        let `class`: String?
        let classes: [String]?
        let from: String?
        let to: String?
        let size: String?
        let highlight: String?
    }

    struct Picture: Codable, Equatable, Sendable {
        enum Kind: String, Codable, Sendable { case curve, image, plane, surface, schedule, map }
        let kind: Kind
        let title: String
        let logX: Bool?
        let logY: Bool?
        let variance: String?
        let low: String?
        let high: String?
        let series: [Series]?
        let image: String?
        let layers: [Layer]?
    }

    private struct File: Decodable {
        let schema: String
        let results: [ResultLayout]
    }

    static let schema = "frankensim.apple-result-layouts.v1"

    /// All quantity names declared in this layout across readings, fields, and table columns.
    var quantityNames: [String] {
        var names = [String]()
        for part in parts {
            switch part.kind {
            case .value, .image:
                names.append(part.name)
            case .rows, .columns:
                if let along = part.along { names.append(along.name) }
                for column in part.columns ?? [] { names.append(column.name) }
            }
        }
        return names
    }

    /// The layouts in the app's bundle, by catalog number.
    static let all: [UInt32: ResultLayout] = {
        guard let url = Bundle.main.url(forResource: "ResultLayouts", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let file = try? JSONDecoder().decode(File.self, from: data),
              file.schema == schema else { return [:] }
        return Dictionary(uniqueKeysWithValues: file.results.map { ($0.id, $0) })
    }()
}

/// A result taken apart: single numbers, tables with named columns, and images.
struct DecodedResult: Sendable {
    struct Reading: Identifiable, Sendable {
        let id: Int
        let field: ResultLayout.Field
        let value: Double
    }

    struct Column: Sendable {
        let key: String
        let name: String
        let unit: String
        let values: [Double]

        /// The name with its unit, as an axis carries it.
        var label: String { unit.isEmpty || unit == "yes/no" || unit == "evidence" ? name : "\(name) (\(unit))" }
    }

    struct Table: Identifiable, Sendable {
        let id: String
        let name: String
        let columns: [Column]
        var rowCount: Int { columns.first?.values.count ?? 0 }
    }

    struct Field: Identifiable, Sendable {
        let id: String
        let name: String
        let unit: String
        let width: Int
        let height: Int
        let frames: Int
        /// What one frame is: `frame` in time or `slice` in space.
        let frameWord: String
        /// The first row is the lowest.
        let up: Bool
        let hole: ResultLayout.Hole?
        let values: [Double]
        /// The range of the measured values, over all frames.
        let low: Double
        let high: Double

        func isMeasured(_ value: Double) -> Bool { value.isFinite && value != hole?.value }
    }

    let readings: [Reading]
    let tables: [Table]
    let fields: [Field]
    let pictures: [ResultLayout.Picture]

    init(layout: ResultLayout, width: Int, height: Int, frames: Int, values: [Double]) throws {
        var known: [String: Double] = ["width": Double(width), "height": Double(height), "frames": Double(frames)]
        var readings = [Reading](), tables = [Table](), fields = [Field]()
        var at = 0

        func size(_ count: ResultLayout.Count?, each: Int = 1) throws -> Int {
            switch count ?? .number(1) {
            case .number(let number): return number
            case .rest:
                guard (values.count - at).isMultiple(of: each) else { throw LayoutError.misfit("a table is cut short") }
                return (values.count - at) / each
            case .value(let key):
                guard let value = known[key], value >= 0, value <= Double(values.count), value == value.rounded() else {
                    throw LayoutError.misfit("\(key) is not a count")
                }
                return Int(value)
            }
        }
        func take(_ count: Int) throws -> ArraySlice<Double> {
            guard count >= 0, count <= values.count - at else { throw LayoutError.misfit("numbers are missing") }
            defer { at += count }
            return values[at..<(at + count)]
        }

        for part in layout.parts {
            switch part.kind {
            case .value:
                let value = try take(1).first ?? .nan
                known[part.key] = value
                let field = ResultLayout.Field(key: part.key, name: part.name, unit: part.unit ?? "")
                readings.append(Reading(id: readings.count, field: field, value: value))
            case .rows, .columns:
                let described = part.columns ?? []
                let rows = try size(part.rows, each: max(1, described.count))
                let sets = try size(part.sets)
                var columns = [Column]()
                if let along = part.along {
                    let step = along.step ?? ((along.last ?? along.first) - along.first) / Double(max(1, rows - 1))
                    columns.append(Column(key: along.key, name: along.name, unit: along.unit, values: (0..<rows).map { along.first + step * Double($0) }))
                }
                let start = at
                _ = try take(rows * sets * described.count)
                for set in 0..<sets {
                    for (index, field) in described.enumerated() {
                        let column = (0..<rows).map { row in
                            part.kind == .rows
                                ? values[start + row * described.count + index]
                                : values[start + (set * described.count + index) * rows + row]
                        }
                        let name = sets > 1 ? "\(field.name) \(set + 1)" : field.name
                        columns.append(Column(key: field.key, name: name, unit: field.unit, values: column))
                    }
                }
                tables.append(Table(id: part.key, name: part.name, columns: columns))
            case .image:
                let size = (try size(part.width), try size(part.height), try size(part.frames))
                let pixels = Array(try take(size.0 * size.1 * size.2))
                let measured = pixels.lazy.filter { $0.isFinite && $0 != part.hole?.value }
                fields.append(Field(
                    id: part.key, name: part.name, unit: part.unit ?? "",
                    width: size.0, height: size.1, frames: size.2, frameWord: part.frame ?? "frame",
                    up: part.up ?? false, hole: part.hole, values: pixels,
                    low: measured.min() ?? 0, high: measured.max() ?? 0
                ))
            }
        }
        guard at == values.count else { throw LayoutError.misfit("\(values.count - at) numbers are not described") }
        self.readings = readings
        self.tables = tables
        self.fields = fields
        pictures = layout.pictures
    }

    /// The columns behind `table.column`; with a star after it, every set of the column.
    func columns(_ path: String) -> [Column] {
        let every = path.hasSuffix("*")
        let names = path.dropLast(every ? 1 : 0).split(separator: ".", maxSplits: 1).map(String.init)
        guard names.count == 2, let table = tables.first(where: { $0.id == names[0] }) else { return [] }
        let columns = table.columns.filter { $0.key == names[1] }
        return every ? columns : Array(columns.prefix(1))
    }

    func column(_ path: String?) -> Column? { path.flatMap { columns($0).first } }
    func reading(_ key: String) -> Double? { readings.first { $0.field.key == key }?.value }
    func tableName(of path: String) -> String { tables.first { path.hasPrefix($0.id + ".") }?.name ?? "" }
    func field(_ key: String?) -> Field? { fields.first { $0.id == key } }

    /// Every quantity name shown in this decoded result across readings, fields, and table columns.
    var displayedQuantityNames: [String] {
        readings.map(\.field.name)
            + fields.map(\.name)
            + tables.flatMap { $0.columns.map(\.name) }
    }

    /// The units in this result, for the panel that states them.
    var units: String {
        let all = readings.map(\.field.unit) + tables.flatMap { $0.columns.map(\.unit) } + fields.map(\.unit)
        let named = all.reduce(into: [String]()) { list, unit in
            if !unit.isEmpty, unit != "yes/no", unit != "evidence", !list.contains(unit) { list.append(unit) }
        }
        return named.isEmpty ? "dimensionless" : named.joined(separator: ", ")
    }

    var summary: String {
        var words = [String]()
        if !readings.isEmpty { words.append("\(readings.count) number\(readings.count == 1 ? "" : "s")") }
        if !tables.isEmpty { words.append("\(tables.count) table\(tables.count == 1 ? "" : "s")") }
        words += fields.map { field in
            "\(field.width) × \(field.height) image" + (field.frames > 1 ? ", \(field.frames) \(field.frameWord)s" : "")
        }
        return words.joined(separator: ", ")
    }
}

enum LayoutError: LocalizedError, Equatable {
    case misfit(String)

    var errorDescription: String? {
        switch self {
        case .misfit(let reason): "The kernel's numbers do not fit their description: \(reason)."
        }
    }
}

/// How the app writes a number.
enum ResultNumber {
    static func text(_ value: Double, unit: String = "") -> String {
        guard value.isFinite else { return value.isNaN ? "none" : value > 0 ? "∞" : "−∞" }
        switch unit {
        case "yes/no" where value == 0 || value == 1: return value == 1 ? "yes" : "no"
        case "evidence" where [0, 1, 2].contains(value): return ["estimated", "validated", "verified"][Int(value)]
        default: break
        }
        let size = abs(value)
        let written: String
        if value == value.rounded(), size < 1e7 {
            written = Int(value).formatted(.number.grouping(size < 10_000 ? .never : .automatic))
        } else if size >= 1e6 || size < 1e-3 {
            written = superscripted(value)
        } else {
            written = value.formatted(.number.precision(.significantDigits(1...4)).grouping(size < 10_000 ? .never : .automatic))
        }
        let shown = written.replacingOccurrences(of: "-", with: "−")
        return unit.isEmpty || unit == "yes/no" || unit == "evidence" ? shown : "\(shown) \(unit)"
    }

    /// `1.23 × 10⁻⁵`
    private static func superscripted(_ value: Double) -> String {
        let parts = String(format: "%.2e", value).split(separator: "e")
        let digits: [Character: Character] = [
            "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "-": "⁻",
        ]
        let power = String((Int(parts[1]) ?? 0).description.map { digits[$0] ?? $0 })
        return parts[0] == "1.00" ? "10\(power)" : "\(parts[0]) × 10\(power)"
    }
}
