import SwiftUI
import XCTest
@testable import FrankenSim

final class ResultLayoutTests: XCTestCase {
    private func run(_ id: UInt32, quality: Double = 0.55, seed: UInt32 = 0x5EED) throws -> (SimulationResult, DecodedResult) {
        let experiment = try XCTUnwrap(SimulationCatalog.all.first { $0.id == id })
        let result = try NativeSimulationKernel.runPacket(experiment: experiment, quality: quality, seed: seed)
        return (result, try XCTUnwrap(result.decoded))
    }

    func testEveryKernelHasALayoutAndEveryPictureHasItsColumns() throws {
        for experiment in SimulationCatalog.all {
            let (_, decoded) = try run(experiment.id)
            XCTAssertFalse(decoded.pictures.isEmpty, experiment.name)
            for picture in decoded.pictures {
                var names = [picture.variance, picture.low, picture.high].compactMap { $0 }
                for series in picture.series ?? [] { names += [series.x, series.y] }
                for layer in picture.layers ?? [] {
                    names += [layer.x, layer.y]
                    names += [layer.colour, layer.toX, layer.toY, layer.side, layer.class, layer.from, layer.to, layer.size, layer.highlight].compactMap { $0 }
                }
                for name in names { XCTAssertFalse(decoded.columns(name).isEmpty, "\(experiment.name): \(name)") }
                switch picture.kind {
                case .image: XCTAssertNotNil(decoded.field(picture.image), experiment.name)
                case .curve: XCTAssertFalse(CurvePicture.curves(decoded, picture).allSatisfy(\.points.isEmpty), "\(experiment.name): \(picture.title)")
                case .plane: XCTAssertNotNil(PlanePicture.extent(decoded, picture.layers ?? []), "\(experiment.name): \(picture.title)")
                case .surface: XCTAssertFalse(SurfacePicture.triangles(decoded).isEmpty, experiment.name)
                case .schedule: XCTAssertNotNil(SchedulePicture.graph(from: decoded), "\(experiment.name): \(picture.title)")
                case .map: XCTAssertFalse(CredibilityMapPicture.cells(from: decoded).isEmpty, "\(experiment.name): \(picture.title)")
                }
            }
        }
    }

    /// Places in the payload counted by hand from the kernels' documentation.
    func testThePlottedValuesAreTheOnesTheKernelComputed() throws {
        let (growth, curve) = try run(1)
        let line = try XCTUnwrap(CurvePicture.curves(curve, curve.pictures[0]).first)
        XCTAssertEqual(line.points.map(\.y), growth.values)
        XCTAssertEqual(line.points.first?.x, 4_000)
        XCTAssertEqual(try XCTUnwrap(line.points.last?.x), 8_000, accuracy: 1e-9)

        let (fit, chebyshev) = try run(2)
        XCTAssertEqual(chebyshev.column("fit.p")?.values, stride(from: 1, to: fit.values.count, by: 3).map { fit.values[$0] })

        let (waves, modes) = try run(7)
        XCTAssertEqual(modes.columns("m.shape*").map(\.name), (1...5).map { "Mode \($0)" })
        XCTAssertEqual(modes.columns("m.shape*")[2].values, Array(waves.values[(5 + 72)..<(5 + 108)]))

        let (orbit, energy) = try run(19)
        let steps = Int(orbit.values[0])
        XCTAssertEqual(energy.column("h.e")?.values, Array(orbit.values.suffix(steps)))

        let (truss, bars) = try run(34)
        let nodes = Int(truss.values[10]), firstBar = 12 + 2 * nodes
        XCTAssertEqual(bars.column("b.force")?.values.first, truss.values[firstBar + 2])
        XCTAssertEqual(bars.column("b.force")?.values.last, truss.values[firstBar + 5 * (Int(truss.values[0]) - 1) + 2])

        let (frame, quake) = try run(42)
        let history = Int(frame.values[5]), samples = Int(frame.values[history + 2])
        XCTAssertEqual(quake.column("h.x")?.values, Array(frame.values[(history + 5 + samples)..<(history + 5 + 2 * samples)]))
        XCTAssertEqual(quake.column("h.t")?.values[1], frame.values[history + 1])
        XCTAssertEqual(quake.units, "m³, s, N/m, N, m, m², m/s²")
    }

    func testFieldsStandTheRightWayUpAndMissingValuesAreNotColours() throws {
        let field = DecodedResult.Field(
            id: "u", name: "u", unit: "", width: 2, height: 2, frames: 1, frameWord: "frame", up: true,
            hole: .init(value: -1, name: "solid"), values: [0, 1, -1, 0.5], low: 0, high: 1
        )
        let scale = ColourScale(low: 0, high: 1, dark: true)
        let image = try XCTUnwrap(FieldPicture.image(field, frame: 0, scale: scale))
        let bytes = [UInt8](try XCTUnwrap(image.dataProvider?.data) as Data)
        func pixel(_ column: Int, _ row: Int) -> [UInt8] {
            let at = (row * 2 + column) * 4
            return Array(bytes[at..<(at + 3)])
        }
        func written(_ colour: RGB) -> [UInt8] { [colour.red, colour.green, colour.blue].map { UInt8(($0 * 255).rounded()) } }
        XCTAssertEqual(pixel(0, 1), written(scale.colour(0)), "the first row is the lowest")
        XCTAssertEqual(pixel(1, 1), written(scale.colour(1)))
        XCTAssertEqual(pixel(0, 0), written(ColourScale.hole(dark: true)))

        let (_, smoke) = try run(15)
        XCTAssertTrue(try XCTUnwrap(smoke.field("s")).up, "smoke rises")
        let (_, wing) = try run(40)
        XCTAssertGreaterThanOrEqual(try XCTUnwrap(wing.field("u")).low, 0, "a wall is not a slow place")
    }

    func testASignedFieldIsGreyAtZeroAndEqualEitherSide() {
        let scale = ColourScale(low: -1, high: 4, dark: true)
        XCTAssertEqual(scale.colour(0), RGB(0x383838))
        XCTAssertEqual(scale.colour(4), RGB(0x383838).mixed(with: RGB(0xf07c7c), 1))
        XCTAssertNotEqual(scale.colour(-1), scale.colour(-4), "minus one is not as far from zero as minus four")
    }

    func testAResultThatDoesNotFitItsDescriptionIsRefused() throws {
        let layout = try XCTUnwrap(ResultLayout.all[9])
        XCTAssertThrowsError(try DecodedResult(layout: layout, width: 4, height: 1, frames: 1, values: [1, 0, 0])) {
            XCTAssertEqual($0 as? LayoutError, .misfit("numbers are missing"))
        }
        XCTAssertThrowsError(try DecodedResult(layout: layout, width: 7, height: 1, frames: 1, values: [1, 0, 0, 1, 0, 0, 9])) {
            XCTAssertEqual($0 as? LayoutError, .misfit("1 numbers are not described"))
        }
    }

    func testNumbersAreWrittenAsPeopleWriteThem() {
        XCTAssertEqual(ResultNumber.text(1, unit: "yes/no"), "yes")
        XCTAssertEqual(ResultNumber.text(2, unit: "evidence"), "verified")
        XCTAssertEqual(ResultNumber.text(.nan), "none")
        XCTAssertEqual(ResultNumber.text(-0.25, unit: "m"), "−0.25 m")
        XCTAssertEqual(ResultNumber.text(1.23e-5), "1.23 × 10⁻⁵")
        XCTAssertEqual(ResultNumber.text(1e-10), "10⁻¹⁰")
        XCTAssertEqual(ResultNumber.text(8_000), "8000")
    }

    func testTheExportSaysWhatItsNumbersAre() throws {
        let experiment = try XCTUnwrap(SimulationCatalog.all.first { $0.id == 42 })
        let (result, _) = try run(42)
        let snapshot = try SimulationRunSnapshot(result: result, experiment: experiment)
        let read = try JSONSerialization.jsonObject(with: snapshot.encoded()) as? [String: Any]
        XCTAssertEqual((read?["layout"] as? [[String: Any]])?.first?["name"] as? String, "Format")
        XCTAssertEqual((read?["payload"] as? [Any])?.count, result.values.count)
        XCTAssertFalse(NativeSimulationKernel.commit.isEmpty)
        XCTAssertEqual((read?["run"] as? [String: Any])?["kernelCommit"] as? String, NativeSimulationKernel.commit)
    }

    func testTheReedIsHeardAndNotCutOff() throws {
        for quality in [0.0, 0.5, 1.0] {
            var loudest = 0.0
            for _ in 0..<100 { loudest = max(loudest, try run(43, quality: quality).0.values.map(abs).max() ?? 0) }
            XCTAssertGreaterThan(loudest, 0.1)
            XCTAssertLessThan(loudest, 1)
        }
    }

    /// Draws every picture of every result, light and dark, and keeps it with the numbers it was drawn from.
    @MainActor
    func testEveryPictureCanBeDrawn() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("frankensim-pictures", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var log = [String]()
        for experiment in SimulationCatalog.all {
            let (result, decoded) = try run(experiment.id)
            for (index, picture) in decoded.pictures.enumerated() {
                let frames = decoded.field(picture.image)?.frames ?? 1
                for scheme in [ColorScheme.dark, .light] {
                    let view = NativeSimulationCanvas(
                        result: result, accent: ForgeTheme.accent(experiment.accent), isRunning: false, picture: index, frame: frames / 2
                    )
                    .frame(width: 372, height: 330)
                    .environment(\.colorScheme, scheme)
                    let renderer = ImageRenderer(content: view)
                    renderer.scale = 2
                    let image = try XCTUnwrap(renderer.uiImage?.pngData(), "\(experiment.name): \(picture.title)")
                    let name = String(format: "%02d-%d-", experiment.id, index + 1) + (scheme == .dark ? "dark.png" : "light.png")
                    try image.write(to: folder.appendingPathComponent(name))
                    log.append("\(name)  \(picture.kind.rawValue)  \(picture.title)  \(result.elapsedText)  \(decoded.summary)")
                }
            }
            var numbers = decoded.readings.map { "\($0.field.name)\t\(ResultNumber.text($0.value, unit: $0.field.unit))" }
            for table in decoded.tables {
                numbers += ["", table.name, table.columns.map(\.label).joined(separator: "\t")]
                numbers += (0..<table.rowCount).map { row in table.columns.map { "\($0.values[row])" }.joined(separator: "\t") }
            }
            let sheet = folder.appendingPathComponent(String(format: "%02d.tsv", experiment.id))
            try numbers.joined(separator: "\n").write(to: sheet, atomically: true, encoding: .utf8)
        }
        try log.joined(separator: "\n").write(to: folder.appendingPathComponent("pictures.txt"), atomically: true, encoding: .utf8)
        print("pictures in \(folder.path)")
    }

    @MainActor
    func testStopLeavesTheProcessorFreeWithinASecond() async throws {
        let model = SimulationStudioModel()
        model.select(try XCTUnwrap(SimulationCatalog.all.first { $0.id == 40 }))
        model.quality = 0.92
        model.run()
        try await Task.sleep(for: .milliseconds(30))
        model.cancel()
        XCTAssertFalse(model.isRunning)
        try await Task.sleep(for: .seconds(1))
        let before = clock()
        try await Task.sleep(for: .milliseconds(500))
        let used = Double(clock() - before) / Double(CLOCKS_PER_SEC)
        XCTAssertLessThan(used, 0.1, "the longest kernel still runs a second after Stop")
        XCTAssertNil(model.result)
    }

    func testEveryQuantityShownInAResultHasATheoryAtlasDefinition() throws {
        // Negative control: unknown terms must not hit a fabricated fallback.
        XCTAssertNil(TheoryAtlasGlossary.definition(for: "nonexistent quantity xyz"))

        // Static check across all 44 layouts in ResultLayouts.json.
        XCTAssertEqual(ResultLayout.all.count, SimulationCatalog.all.count)
        for experiment in SimulationCatalog.all {
            let layout = try XCTUnwrap(ResultLayout.all[experiment.id], experiment.name)
            for name in layout.quantityNames {
                let def = TheoryAtlasGlossary.definition(for: name)
                XCTAssertNotNil(def, "Missing Theory Atlas definition for '\(name)' in \(experiment.name) (id \(experiment.id))")
                XCTAssertFalse(def?.summary.isEmpty ?? true, "Empty summary for '\(name)'")
            }
        }

        // Dynamic check across all 44 live decoded results (including numbered multi-set columns like "Mode 1").
        for experiment in SimulationCatalog.all {
            let (_, decoded) = try run(experiment.id, quality: 0.12)
            for name in decoded.displayedQuantityNames {
                let def = TheoryAtlasGlossary.definition(for: name)
                XCTAssertNotNil(def, "Missing Theory Atlas definition for displayed '\(name)' in \(experiment.name) (id \(experiment.id))")
            }
        }
    }

    @MainActor
    func testEveryCampaignHasSubjectPicturesMatchingDecodedFields() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("frankensim-campaign-pictures", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var log = [String]()

        for id in UInt32(30)...UInt32(39) {
            let experiment = try XCTUnwrap(SimulationCatalog.all.first { $0.id == id })
            XCTAssertNotNil(CampaignPictureGuide.disclosure(for: id), "Missing campaign disclosure for \(experiment.name)")
            let (result, decoded) = try run(id, quality: 0.55, seed: 0x5EED)

            switch id {
            case 30: // ProofRobust
                let curves = CurvePicture.curves(decoded, decoded.pictures[0])
                XCTAssertEqual(curves.count, 2)
                XCTAssertEqual(curves[0].points.map(\.y), decoded.column("d.cost")?.values)
                XCTAssertEqual(curves[1].points.map(\.y), decoded.column("d.tail")?.values)
                let lo = try XCTUnwrap(decoded.column("d.lo")?.values)
                let hi = try XCTUnwrap(decoded.column("d.hi")?.values)
                for (i, point) in curves[0].points.enumerated() where lo[i].isFinite && hi[i].isFinite {
                    XCTAssertEqual(point.bandLow, min(lo[i], hi[i]))
                    XCTAssertEqual(point.bandHigh, max(lo[i], hi[i]))
                }
            case 31: // MetamatCert
                XCTAssertGreaterThanOrEqual(decoded.pictures.count, 2)
                let frontier = CurvePicture.curves(decoded, decoded.pictures[0])
                XCTAssertEqual(frontier[0].points.map(\.x), decoded.column("p.rho")?.values)
                XCTAssertEqual(frontier[0].points.map(\.y), decoded.column("p.c")?.values)
                let specific = CurvePicture.curves(decoded, decoded.pictures[1])
                XCTAssertEqual(specific[0].points.map(\.x), decoded.column("p.r")?.values)
                XCTAssertEqual(specific[0].points.map(\.y), decoded.column("p.s")?.values)
            case 32: // FlutterCert
                XCTAssertGreaterThanOrEqual(decoded.pictures.count, 2)
                let growth = CurvePicture.curves(decoded, decoded.pictures[0])
                XCTAssertEqual(growth[0].points.map(\.x), decoded.column("s.mu")?.values)
                XCTAssertEqual(growth[0].points.map(\.y), decoded.column("s.rate")?.values)
                let checks = CurvePicture.curves(decoded, decoded.pictures[1])
                XCTAssertEqual(checks.count, 3)
                XCTAssertEqual(checks[0].points.map(\.y), decoded.column("s.ok")?.values)
                XCTAssertEqual(checks[1].points.map(\.y), decoded.column("s.naive")?.values)
                XCTAssertEqual(checks[2].points.map(\.y), decoded.column("s.aitken")?.values)
            case 33: // Schedule campaign
                XCTAssertEqual(decoded.pictures[0].kind, .schedule)
                let graph = try XCTUnwrap(SchedulePicture.graph(from: decoded))
                XCTAssertEqual(graph.nodes.map(\.latency), decoded.column("s.latency")?.values)
                XCTAssertEqual(graph.nodes.map(\.slack), decoded.column("s.slack")?.values)
                XCTAssertEqual(graph.makespan, decoded.reading("makespan"))
                XCTAssertEqual(graph.criticalPath, decoded.column("p.study")?.values.compactMap { Int(exactly: $0) })
            case 34: // TrussPath
                XCTAssertGreaterThanOrEqual(decoded.pictures.count, 2)
                XCTAssertEqual(decoded.pictures[0].kind, .plane)
                XCTAssertEqual(decoded.pictures[0].layers?.first?.highlight, "p.bar")
                XCTAssertEqual(decoded.pictures[1].layers?.first?.size, "b.volume")
            case 35: // SensorForge
                XCTAssertGreaterThanOrEqual(decoded.pictures.count, 3)
                let posteriors = CurvePicture.curves(decoded, decoded.pictures[0])
                XCTAssertEqual(posteriors[0].points.map(\.y), decoded.column("c.mean")?.values)
                let evpi = CurvePicture.curves(decoded, decoded.pictures[1])
                XCTAssertFalse(evpi[0].points.isEmpty)
                let placed = CurvePicture.curves(decoded, decoded.pictures[2])
                XCTAssertEqual(placed[0].points.map(\.y), decoded.column("s.on")?.values)
            case 36: // NeuroShape
                XCTAssertEqual(decoded.pictures[0].kind, .image)
                let field = try XCTUnwrap(decoded.field("d"))
                XCTAssertEqual(field.width * field.height, field.values.count)
                XCTAssertLessThan(field.low, 0)
                XCTAssertGreaterThan(field.high, 0)
            case 37: // GrammarForge
                XCTAssertEqual(decoded.pictures.count, 2)
                XCTAssertNotNil(decoded.field("d"))
                XCTAssertNotNil(decoded.field("niches"))
            case 38: // Anytime BO
                XCTAssertGreaterThanOrEqual(decoded.pictures.count, 3)
                let bestCurve = CurvePicture.curves(decoded, decoded.pictures[1])
                XCTAssertEqual(bestCurve[0].points.map(\.y), decoded.column("s.best")?.values)
                let stallCurve = CurvePicture.curves(decoded, decoded.pictures[2])
                XCTAssertEqual(stallCurve[0].points.map(\.y), decoded.column("s.e")?.values)
            case 39: // FlowCert
                XCTAssertEqual(decoded.pictures[0].kind, .map)
                let cells = CredibilityMapPicture.cells(from: decoded)
                XCTAssertEqual(cells.map(\.reynolds), decoded.column("p.re")?.values)
                XCTAssertEqual(cells.map(\.error), decoded.column("p.error")?.values)
                let profA = CurvePicture.curves(decoded, decoded.pictures[1])
                XCTAssertEqual(profA[0].points.map(\.y), decoded.column("a.u")?.values)
                XCTAssertEqual(profA[1].points.map(\.y), decoded.column("a.exact")?.values)
            default:
                break
            }

            // Render every campaign picture in dark & light mode and save beside its decoded table.
            for (index, picture) in decoded.pictures.enumerated() {
                for scheme in [ColorScheme.dark, .light] {
                    let view = NativeSimulationCanvas(
                        result: result, accent: ForgeTheme.accent(experiment.accent), isRunning: false, picture: index, frame: 0
                    )
                    .frame(width: 372, height: 330)
                    .environment(\.colorScheme, scheme)
                    let renderer = ImageRenderer(content: view)
                    renderer.scale = 2
                    let image = try XCTUnwrap(renderer.uiImage?.pngData(), "\(experiment.name): \(picture.title)")
                    let filename = String(format: "campaign-%02d-%d-%@.png", id, index + 1, scheme == .dark ? "dark" : "light")
                    try image.write(to: folder.appendingPathComponent(filename))
                }
                log.append("campaign=\(id) (\(experiment.name)) | fields=\(decoded.displayedQuantityNames.count) | view=\(picture.kind.rawValue):\(picture.title) | wall=\(result.elapsedText)")
            }

            var tableLines = decoded.readings.map { "\($0.field.name)\t\(ResultNumber.text($0.value, unit: $0.field.unit))" }
            for table in decoded.tables {
                tableLines += ["", table.name, table.columns.map(\.label).joined(separator: "\t")]
                tableLines += (0..<table.rowCount).map { row in table.columns.map { "\($0.values[row])" }.joined(separator: "\t") }
            }
            try tableLines.joined(separator: "\n").write(
                to: folder.appendingPathComponent(String(format: "campaign-%02d.tsv", id)),
                atomically: true, encoding: .utf8
            )
        }
        try log.joined(separator: "\n").write(to: folder.appendingPathComponent("campaigns.log"), atomically: true, encoding: .utf8)
        for entry in log { print(entry) }
    }

    func testChangingAnInputChangesCampaignPicturesWhereItShould() throws {
        // Compute budget (quality) changes discretization / sample count / tolerance on resolution-dependent campaigns.
        let (_, metaQuick) = try run(31, quality: 0.12, seed: 1)
        let (_, metaDeep) = try run(31, quality: 0.92, seed: 1)
        XCTAssertNotEqual(metaQuick.column("p.rho")?.values.count, metaDeep.column("p.rho")?.values.count)

        let (_, flutterQuick) = try run(32, quality: 0.12, seed: 1)
        let (_, flutterDeep) = try run(32, quality: 0.92, seed: 1)
        XCTAssertNotEqual(flutterQuick.column("s.mu")?.values.count, flutterDeep.column("s.mu")?.values.count)

        let (_, trussQuick) = try run(34, quality: 0.12, seed: 1)
        let (_, trussDeep) = try run(34, quality: 0.92, seed: 1)
        XCTAssertNotEqual(trussQuick.column("b.force")?.values.count, trussDeep.column("b.force")?.values.count)

        let (_, sensorQuick) = try run(35, quality: 0.12, seed: 1)
        let (_, sensorDeep) = try run(35, quality: 0.92, seed: 1)
        XCTAssertNotEqual(sensorQuick.column("e.evpi")?.values, sensorDeep.column("e.evpi")?.values)

        let (_, grammarQuick) = try run(37, quality: 0.12, seed: 1)
        let (_, grammarDeep) = try run(37, quality: 0.92, seed: 1)
        XCTAssertNotEqual(grammarQuick.reading("threshold"), grammarDeep.reading("threshold"))

        let (_, boQuick) = try run(38, quality: 0.12, seed: 1)
        let (_, boDeep) = try run(38, quality: 0.92, seed: 1)
        XCTAssertNotEqual(boQuick.reading("ville"), boDeep.reading("ville"))

        let (_, flowQuick) = try run(39, quality: 0.12, seed: 1)
        let (_, flowDeep) = try run(39, quality: 0.92, seed: 1)
        XCTAssertNotEqual(flowQuick.column("p.steps")?.values, flowDeep.column("p.steps")?.values)

        // Seed changes the scenario / geometry where appropriate.
        let (_, schedA) = try run(33, quality: 0.55, seed: 0)
        let (_, schedB) = try run(33, quality: 0.55, seed: 1)
        XCTAssertNotEqual(SchedulePicture.graph(from: schedA)?.makespan, SchedulePicture.graph(from: schedB)?.makespan)

        let (_, neuroA) = try run(36, quality: 0.55, seed: 0)
        let (_, neuroB) = try run(36, quality: 0.55, seed: 1)
        XCTAssertNotEqual(neuroA.field("d")?.values, neuroB.field("d")?.values)

        let (_, proofQuick) = try run(30, quality: 0.12, seed: 0)
        let (_, proofDeep) = try run(30, quality: 0.92, seed: 1)
        XCTAssertNotEqual(proofQuick.column("d.tail")?.values, proofDeep.column("d.tail")?.values)
    }
}
