import Charts
import SwiftUI

// MARK: Colours

struct RGB: Equatable {
    let red, green, blue: Double

    init(_ hex: UInt32) {
        red = Double(hex >> 16 & 255) / 255
        green = Double(hex >> 8 & 255) / 255
        blue = Double(hex & 255) / 255
    }

    init(red: Double, green: Double, blue: Double) {
        (self.red, self.green, self.blue) = (red, green, blue)
    }

    func mixed(with other: RGB, _ share: Double) -> RGB {
        RGB(red: red + (other.red - red) * share, green: green + (other.green - green) * share, blue: blue + (other.blue - blue) * share)
    }

    var color: Color { Color(red: red, green: green, blue: blue) }
}

/// Colours for values: one hue from the background up for amounts, two hues away from grey for values of both signs.
struct ColourScale {
    let low: Double
    let high: Double
    let dark: Bool

    private static let blues: [UInt32] = [0xcce3fd, 0x9dc8f7, 0x6aabf1, 0x338ced, 0x2370cd, 0x1757ac, 0x0e3d7e]

    func colour(_ value: Double) -> RGB {
        if low < 0, high > 0 {
            let share = min(1, abs(value) / max(-low, high))
            let middle = RGB(dark ? 0x383838 : 0xefefef)
            let end = value < 0 ? RGB(dark ? 0x6aabf1 : 0x1757ac) : RGB(dark ? 0xf07c7c : 0xb3262b)
            return middle.mixed(with: end, share)
        }
        guard high > low else { return RGB(Self.blues[3]) }
        // Of one sign, the value nearest zero lies nearest the background.
        let share = min(1, max(0, (value - low) / (high - low)))
        let strength = high <= 0 ? 1 - share : share
        let place = (dark ? 1 - strength : strength) * Double(Self.blues.count - 1)
        let step = min(Self.blues.count - 2, Int(place))
        return RGB(Self.blues[step]).mixed(with: RGB(Self.blues[step + 1]), place - Double(step))
    }

    static func series(_ index: Int, dark: Bool) -> Color {
        let colours: [UInt32] = dark
            ? [0x338ced, 0xe76624, 0x00a888, 0xd28e05, 0xe24d8b]
            : [0x257de0, 0xf47230, 0x00b894, 0xf2a600, 0xee7fac]
        return index < colours.count ? RGB(colours[index]).color : ForgeTheme.secondary
    }

    static func hole(dark: Bool) -> RGB { RGB(dark ? 0x5b6770 : 0xaab4bb) }
}

private struct ColourBar: View {
    let label: String
    let scale: ColourScale
    var hole: String?

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 12) { bar; names }
            VStack(alignment: .leading, spacing: 5) { names; bar }
        }
        .font(.system(size: ForgeTheme.size(10), design: .rounded).monospacedDigit())
        .foregroundStyle(ForgeTheme.secondary)
    }

    private var names: some View {
        HStack(spacing: 12) {
            Text(label).foregroundStyle(ForgeTheme.text).fixedSize()
            if let hole { Swatch(colour: ColourScale.hole(dark: scale.dark).color, name: hole) }
        }
    }

    private var bar: some View {
        HStack(spacing: 7) {
            Text(ResultNumber.text(scale.low)).fixedSize()
            LinearGradient(
                colors: (0...24).map { scale.colour(scale.low + (scale.high - scale.low) * Double($0) / 24).color },
                startPoint: .leading, endPoint: .trailing
            )
            .frame(minWidth: 60, idealWidth: 110, maxWidth: 170, minHeight: 9, maxHeight: 9)
            .clipShape(Capsule())
            Text(ResultNumber.text(scale.high)).fixedSize()
        }
    }
}

private struct Swatch: View {
    let colour: Color
    let name: String

    var body: some View {
        HStack(spacing: 5) {
            RoundedRectangle(cornerRadius: 2.5).fill(colour).frame(width: 10, height: 10)
            Text(name).foregroundStyle(ForgeTheme.text)
        }
        .font(.system(size: ForgeTheme.size(10), design: .rounded).monospacedDigit())
        .fixedSize()
    }
}

/// Entries side by side, on as many lines as they need.
private struct Flow: Layout {
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache _: inout ()) -> CGSize {
        let places = arranged(subviews, width: proposal.width ?? .infinity)
        return CGSize(width: places.map(\.maxX).max() ?? 0, height: places.map(\.maxY).max() ?? 0)
    }

    func placeSubviews(in bounds: CGRect, proposal _: ProposedViewSize, subviews: Subviews, cache _: inout ()) {
        for (view, place) in zip(subviews, arranged(subviews, width: bounds.width)) {
            view.place(at: CGPoint(x: bounds.minX + place.minX, y: bounds.minY + place.minY), proposal: .unspecified)
        }
    }

    private func arranged(_ subviews: Subviews, width: CGFloat) -> [CGRect] {
        var x: CGFloat = 0, y: CGFloat = 0, line: CGFloat = 0
        return subviews.map { view in
            let size = view.sizeThatFits(.unspecified)
            if x > 0, x + size.width > width { (x, y, line) = (0, y + line + 4, 0) }
            defer { x += size.width + 12; line = max(line, size.height) }
            return CGRect(origin: CGPoint(x: x, y: y), size: size)
        }
    }
}

// MARK: Pictures

struct ResultPicture: View {
    let result: DecodedResult
    let picture: ResultLayout.Picture
    let frame: Int

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(picture.title)
                .font(.system(size: ForgeTheme.size(12.5), weight: .semibold, design: .rounded))
                .foregroundStyle(ForgeTheme.text)
                .fixedSize(horizontal: false, vertical: true)
            switch picture.kind {
            case .curve: CurvePicture(result: result, picture: picture)
            case .image:
                if let field = result.field(picture.image) { FieldPicture(field: field, frame: frame) }
            case .plane: PlanePicture(result: result, layers: picture.layers ?? [])
            case .surface: SurfacePicture(result: result)
            case .schedule: SchedulePicture(result: result)
            case .map: CredibilityMapPicture(result: result)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }
}

struct FieldPicture: View {
    let field: DecodedResult.Field
    let frame: Int
    @Environment(\.colorScheme) private var colorScheme

    private var scale: ColourScale { ColourScale(low: field.low, high: field.high, dark: colorScheme == .dark) }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let image = Self.image(field, frame: frame, scale: scale) {
                Image(decorative: image, scale: 1)
                    .resizable()
                    .interpolation(.none)
                    .aspectRatio(contentMode: .fit)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            ColourBar(label: field.unit.isEmpty ? field.name : "\(field.name) (\(field.unit))", scale: scale, hole: field.hole?.name)
        }
    }

    /// One pixel for each value, the first row at the bottom when the field says so.
    static func image(_ field: DecodedResult.Field, frame: Int, scale: ColourScale) -> CGImage? {
        let size = field.width * field.height
        guard size > 0, frame >= 0, frame < field.frames else { return nil }
        var pixels = [UInt8](repeating: 255, count: size * 4)
        let hole = ColourScale.hole(dark: scale.dark)
        for row in 0..<field.height {
            let from = field.up ? field.height - 1 - row : row
            for column in 0..<field.width {
                let value = field.values[frame * size + from * field.width + column]
                let colour = field.isMeasured(value) ? scale.colour(value) : hole
                let at = (row * field.width + column) * 4
                pixels[at] = UInt8((colour.red * 255).rounded())
                pixels[at + 1] = UInt8((colour.green * 255).rounded())
                pixels[at + 2] = UInt8((colour.blue * 255).rounded())
            }
        }
        guard let provider = CGDataProvider(data: Data(pixels) as CFData), let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        return CGImage(
            width: field.width, height: field.height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: field.width * 4,
            space: space, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        )
    }
}

struct CurvePicture: View {
    let result: DecodedResult
    let picture: ResultLayout.Picture
    @Environment(\.colorScheme) private var colorScheme
    @State private var selected: Double?

    struct Point: Identifiable {
        let id: Int
        let x, y: Double
        /// Optional explicit lower and upper interval bounds around `y`.
        let bandLow, bandHigh: Double?
        /// Points of one run are joined; a missing value ends the run.
        let run: String
    }

    struct Curve: Identifiable {
        let id: Int
        let name: String
        let marks: ResultLayout.Series.Marks
        let x, y: DecodedResult.Column
        let points: [Point]
        /// Values that a logarithmic axis cannot show.
        let hidden: Int
        var isOrdered: Bool { zip(points, points.dropFirst()).allSatisfy { $0.x <= $1.x } }
    }

    static func curves(_ result: DecodedResult, _ picture: ResultLayout.Picture) -> [Curve] {
        let variance = result.column(picture.variance)
        let explicitLow = result.column(picture.low)
        let explicitHigh = result.column(picture.high)
        var curves = [Curve]()
        for series in picture.series ?? [] {
            guard let x = result.column(series.x) else { continue }
            for y in result.columns(series.y) {
                var points = [Point](), run = 0, hidden = 0
                for index in x.values.indices {
                    let place = (x.values[index], y.values[index])
                    guard place.0.isFinite, place.1.isFinite else { run += 1; continue }
                    if picture.logX == true && place.0 <= 0 || picture.logY == true && place.1 <= 0 { run += 1; hidden += 1; continue }
                    var bandLow: Double?, bandHigh: Double?
                    if curves.isEmpty {
                        if let lo = explicitLow?.values[index], let hi = explicitHigh?.values[index],
                           lo.isFinite, hi.isFinite
                        {
                            bandLow = min(lo, hi)
                            bandHigh = max(lo, hi)
                        } else if let v = variance?.values[index], v.isFinite {
                            let spread = 2 * max(0, v).squareRoot()
                            bandLow = place.1 - spread
                            bandHigh = place.1 + spread
                        }
                    }
                    points.append(Point(id: index, x: place.0, y: place.1, bandLow: bandLow, bandHigh: bandHigh, run: "\(curves.count).\(run)"))
                }
                curves.append(Curve(id: curves.count, name: y.name, marks: series.marks, x: x, y: y, points: points, hidden: hidden))
            }
        }
        return curves
    }

    /// At most two points for each of 500 stretches of a long line: its lowest and its highest.
    static func thinned(_ curve: Curve) -> [Point] {
        guard curve.marks == .line, curve.points.count > 1_200, curve.isOrdered else { return curve.points }
        let stretch = Double(curve.points.count) / 500
        return (0..<500).flatMap { index -> [Point] in
            let part = curve.points[Int(Double(index) * stretch)..<Int(Double(index + 1) * stretch)]
            guard let low = part.min(by: { $0.y < $1.y }), let high = part.max(by: { $0.y < $1.y }) else { return [] }
            return low.id == high.id ? [low] : low.id < high.id ? [low, high] : [high, low]
        }
    }

    var body: some View {
        let curves = Self.curves(result, picture)
        let hidden = curves.reduce(0) { $0 + $1.hidden }
        VStack(alignment: .leading, spacing: 8) {
            if curves.allSatisfy(\.points.isEmpty) {
                Text("There is no value to draw.")
                    .foregroundStyle(ForgeTheme.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                VStack(spacing: 3) {
                    axisName(curves.count == 1 ? curves[0].y.label : curves[0].y.unit)
                        .frame(maxWidth: .infinity, alignment: .trailing)
                    chart(curves)
                    axisName(curves[0].x.label)
                }
            }
            if curves.count > 1 || chosen(curves) != nil || hidden > 0 { legend(curves, hidden: hidden) }
        }
    }

    private func colour(_ curve: Curve) -> Color { ColourScale.series(curve.id, dark: colorScheme == .dark) }

    private func chosen(_ curves: [Curve]) -> Double? { curves.allSatisfy(\.isOrdered) ? selected : nil }

    private func legend(_ curves: [Curve], hidden: Int) -> some View {
        let place = chosen(curves)
        return Flow {
            if let place, let first = curves.first { Text("\(first.x.name) \(ResultNumber.text(nearest(first, place)?.x ?? place, unit: first.x.unit))") }
            ForEach(curves) { curve in
                let value = place.flatMap { nearest(curve, $0) }.map { "  " + ResultNumber.text($0.y, unit: curve.y.unit) } ?? ""
                Swatch(colour: colour(curve), name: curve.name + value)
            }
            if hidden > 0 { Text("\(hidden) value\(hidden == 1 ? " is" : "s are") zero or less and not on this scale") }
        }
        .font(.system(size: ForgeTheme.size(10), design: .rounded).monospacedDigit())
        .foregroundStyle(ForgeTheme.secondary)
    }

    private func nearest(_ curve: Curve, _ x: Double) -> Point? { curve.points.min { abs($0.x - x) < abs($1.x - x) } }

    private func domain(_ values: [Double], log: Bool, fromZero: Bool) -> ClosedRange<Double> {
        let low = fromZero ? min(0, values.min() ?? 0) : values.min() ?? 0
        let high = fromZero ? max(0, values.max() ?? 1) : values.max() ?? 1
        if log {
            let factor = max(1.15, pow(high / low, 0.04))
            return low / factor...high * factor
        }
        let margin = high > low ? (high - low) * 0.04 : max(1e-9, abs(high) * 0.1)
        return low - margin...high + margin
    }

    private func chart(_ curves: [Curve]) -> some View {
        let points = curves.flatMap(\.points)
        let logX = picture.logX == true, logY = picture.logY == true
        let bars = curves.contains { $0.marks == .bars }
        let barSeries = curves.filter { $0.marks == .bars }
        let x = domain(points.map(\.x), log: logX, fromZero: false)
        let y = domain(points.flatMap { point -> [Double] in
            if let lo = point.bandLow, let hi = point.bandHigh { return [lo, point.y, hi] }
            return [point.y]
        }, log: logY, fromZero: bars)
        let wide = bars ? (x.lowerBound - 0.5)...(x.upperBound + 0.5) : x
        // Numbered things get a tick each, not halves between them.
        let whole = points.allSatisfy { $0.x == $0.x.rounded() } && x.upperBound - x.lowerBound < 13
        let across = whole
            ? Array(stride(from: x.lowerBound.rounded(.up), through: x.upperBound, by: 1))
            : logX ? Self.decades(x) : PlanePicture.ticks(wide.lowerBound, wide.upperBound, 5)
        let up = logY ? Self.decades(y) : PlanePicture.ticks(y.lowerBound, y.upperBound, 4)
        return Chart {
            ForEach(curves) { curve in
                let barSlot = barSeries.firstIndex { $0.id == curve.id } ?? 0
                marks(curve, barSlot: barSlot, barTotal: max(1, barSeries.count))
            }
            if let place = chosen(curves) {
                RuleMark(x: .value("Selected", min(max(place, wide.lowerBound), wide.upperBound)))
                    .foregroundStyle(ForgeTheme.secondary)
                    .lineStyle(StrokeStyle(lineWidth: 1))
            }
        }
        .chartXScale(domain: wide, type: logX ? .log : .linear)
        .chartYScale(domain: y, type: logY ? .log : .linear)
        .chartLegend(.hidden)
        .chartXSelection(value: $selected)
        .chartXAxis { AxisMarks(values: across) { _ in gridLine } }
        .chartYAxis {
            AxisMarks(values: up) { value in
                gridLine
                AxisValueLabel { tick(value.as(Double.self) ?? 0) }
            }
        }
        .chartPlotStyle { $0.clipped() }
        // Charts sets the numbers of this axis beside their lines, not under them.
        .chartOverlay { proxy in
            GeometryReader { space in
                if let plot = proxy.plotFrame.map({ space[$0] }) {
                    ForEach(across, id: \.self) { value in
                        if let x = proxy.position(forX: value) {
                            tick(value).position(x: plot.minX + x, y: plot.maxY + ForgeTheme.size(9))
                        }
                    }
                }
            }
            .allowsHitTesting(false)
        }
        .padding(.bottom, ForgeTheme.size(16))
    }

    /// Powers of ten, at most six of them; within two decades also twice and five times them.
    static func decades(_ range: ClosedRange<Double>) -> [Double] {
        let powers = Int(floor(log10(range.lowerBound)))...Int(ceil(log10(range.upperBound)))
        let inside = powers.map { pow(10, Double($0)) }.filter(range.contains)
        if inside.count < 3 {
            return powers.flatMap { power in [1, 2, 5].map { $0 * pow(10, Double(power)) } }.filter(range.contains)
        }
        let every = (inside.count + 5) / 6
        return inside.enumerated().filter { $0.offset.isMultiple(of: every) }.map(\.element)
    }

    @ViewBuilder private func axisName(_ name: String) -> some View {
        if !name.isEmpty {
            Text(name)
                .font(.system(size: ForgeTheme.size(10), weight: .medium, design: .rounded))
                .foregroundStyle(ForgeTheme.secondary)
        }
    }

    private var gridLine: some AxisMark {
        AxisGridLine(stroke: StrokeStyle(lineWidth: 0.5)).foregroundStyle(ForgeTheme.secondary.opacity(0.25))
    }

    private func tick(_ value: Double) -> some View {
        Text(ResultNumber.text(value))
            .font(.system(size: ForgeTheme.size(9.5), design: .rounded).monospacedDigit())
            .foregroundStyle(ForgeTheme.secondary)
            .fixedSize()
    }

    @ChartContentBuilder private func marks(_ curve: Curve, barSlot: Int, barTotal: Int) -> some ChartContent {
        let colour = colour(curve)
        let totalWidth = 0.78
        let slotWidth = totalWidth / Double(barTotal)
        let slotStart = -totalWidth / 2 + Double(barSlot) * slotWidth
        if curve.id == 0 {
            if picture.low != nil && picture.high != nil {
                ForEach(curve.points) { point in
                    if let lo = point.bandLow, let hi = point.bandHigh {
                        let xPos = curve.marks == .bars ? point.x + slotStart + slotWidth / 2 : point.x
                        RuleMark(
                            x: .value("x", xPos),
                            yStart: .value("low", lo),
                            yEnd: .value("high", hi)
                        )
                        .foregroundStyle(ForgeTheme.text.opacity(0.85))
                        .lineStyle(StrokeStyle(lineWidth: 3.5, lineCap: .round))
                    }
                }
            } else if picture.variance != nil {
                if curve.marks == .dots {
                    ForEach(curve.points) { point in
                        if let lo = point.bandLow, let hi = point.bandHigh {
                            RuleMark(
                                x: .value("x", point.x),
                                yStart: .value("low", lo),
                                yEnd: .value("high", hi)
                            )
                            .foregroundStyle(colour.opacity(0.6))
                            .lineStyle(StrokeStyle(lineWidth: 2.5, lineCap: .round))
                        }
                    }
                } else {
                    ForEach(curve.points) { point in
                        if let lo = point.bandLow, let hi = point.bandHigh {
                            AreaMark(
                                x: .value("x", point.x),
                                yStart: .value("low", lo),
                                yEnd: .value("high", hi)
                            )
                            .foregroundStyle(colour.opacity(0.2))
                        }
                    }
                }
            }
        }
        switch curve.marks {
        case .line:
            let plotted = Self.thinned(curve)
            ForEach(plotted) { point in
                LineMark(x: .value("x", point.x), y: .value("y", point.y), series: .value("run", point.run))
                    .foregroundStyle(colour)
                    .lineStyle(StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
            }
            if plotted.count <= 12 {
                ForEach(plotted) { point in
                    PointMark(x: .value("x", point.x), y: .value("y", point.y))
                        .foregroundStyle(colour)
                        .symbolSize(34)
                }
            }
        case .dots:
            ForEach(curve.points) { point in
                PointMark(x: .value("x", point.x), y: .value("y", point.y))
                    .foregroundStyle(colour)
                    .symbolSize(curve.points.count > 60 ? 16 : 50)
            }
        case .bars:
            let inset = barTotal > 1 ? 0.03 : 0.0
            ForEach(curve.points) { point in
                RectangleMark(
                    xStart: .value("from", point.x + slotStart + inset),
                    xEnd: .value("to", point.x + slotStart + slotWidth - inset),
                    yStart: .value("zero", 0),
                    yEnd: .value("y", point.y)
                )
                .foregroundStyle(colour)
            }
        }
    }
}

/// Points, paths and bars on a plane, with the same scale along both axes.
struct PlanePicture: View {
    let result: DecodedResult
    let layers: [ResultLayout.Layer]
    @Environment(\.colorScheme) private var colorScheme

    private var dark: Bool { colorScheme == .dark }

    var body: some View {
        let coloured = layers.lazy.compactMap { result.column($0.colour ?? ($0.kind == .links ? $0.size : nil)) }.first
        let scale = coloured.map(scale)
        VStack(alignment: .leading, spacing: 8) {
            Canvas { context, size in draw(in: &context, size: size, scale: scale) }
            if let coloured, let scale { ColourBar(label: coloured.label, scale: scale) }
            if entries.count > 1 {
                Flow { ForEach(entries.indices, id: \.self) { Swatch(colour: entries[$0].0, name: entries[$0].1) } }
            }
        }
    }

    private func scale(_ column: DecodedResult.Column) -> ColourScale {
        let finite = column.values.filter(\.isFinite)
        return ColourScale(low: finite.min() ?? 0, high: finite.max() ?? 0, dark: dark)
    }

    private static let classColours: [(ColourKey, Double)] = [(.quiet, 0.35), (.series(0), 0.35), (.series(1), 0.8)]
    private enum ColourKey { case quiet, series(Int) }

    private func classColour(_ index: Int) -> Color {
        let (key, strength) = Self.classColours[min(index, Self.classColours.count - 1)]
        switch key {
        case .quiet: return ForgeTheme.secondary.opacity(strength)
        case .series(let number): return ColourScale.series(number, dark: dark).opacity(strength)
        }
    }

    /// Each layer has its own colour. A layer of squares uses the first two for its classes.
    private func layerColour(_ index: Int) -> Color {
        let before = layers.prefix(index).reduce(0) { $0 + ($1.kind == .squares ? 2 : 1) }
        return ColourScale.series(before, dark: dark)
    }

    private var entries: [(Color, String)] {
        layers.enumerated().flatMap { index, layer -> [(Color, String)] in
            switch layer.kind {
            case .squares: (layer.classes ?? []).enumerated().map { (classColour($0.offset), $0.element) }
            case .links: []
            default: layer.colour == nil ? [(layerColour(index), result.tableName(of: layer.x))] : []
            }
        }
    }

    /// The corners of everything there is to draw.
    static func extent(_ result: DecodedResult, _ layers: [ResultLayout.Layer]) -> CGRect? {
        var low = (x: Double.infinity, y: Double.infinity), high = (x: -Double.infinity, y: -Double.infinity)
        for layer in layers {
            for (x, y, side) in [(layer.x, layer.y, layer.side), (layer.toX, layer.toY, nil)] {
                guard let xs = result.column(x)?.values, let ys = result.column(y)?.values else { continue }
                let sides = result.column(side)?.values
                for index in xs.indices where xs[index].isFinite && ys[index].isFinite {
                    let half = (sides?[index] ?? 0) / 2
                    low = (min(low.x, xs[index] - half), min(low.y, ys[index] - half))
                    high = (max(high.x, xs[index] + half), max(high.y, ys[index] + half))
                }
            }
        }
        guard low.x <= high.x else { return nil }
        let least = max(high.x - low.x, high.y - low.y, 1e-12) * 1e-3
        return CGRect(x: low.x, y: low.y, width: max(high.x - low.x, least), height: max(high.y - low.y, least))
    }

    /// Round numbers from `low` to `high`, about `count` of them.
    static func ticks(_ low: Double, _ high: Double, _ count: Int) -> [Double] {
        let rough = (high - low) / Double(max(1, count))
        guard rough > 0, rough.isFinite else { return [] }
        let power = pow(10, floor(log10(rough)))
        let step = [1, 2, 5, 10].map { $0 * power }.first { $0 >= rough } ?? 10 * power
        return stride(from: (low / step).rounded(.up), through: high / step, by: 1).map { $0 == 0 ? 0 : $0 * step }
    }

    private func draw(in context: inout GraphicsContext, size: CGSize, scale: ColourScale?) {
        guard let extent = Self.extent(result, layers) else { return }
        let area = CGRect(x: 44, y: 6, width: max(1, size.width - 54), height: max(1, size.height - 28))
        let zoom = min(area.width / extent.width, area.height / extent.height)
        let place = { (x: Double, y: Double) in
            CGPoint(x: area.midX + (x - extent.midX) * zoom, y: area.midY - (y - extent.midY) * zoom)
        }
        drawAxes(in: &context, extent: extent, area: area, zoom: zoom, place: place)
        for (index, layer) in layers.enumerated() {
            guard let x = result.column(layer.x)?.values, let y = result.column(layer.y)?.values else { continue }
            let colour = layerColour(index)
            switch layer.kind {
            case .dots:
                let shades = result.column(layer.colour)?.values
                let radius = x.count > 400 ? 1.7 : 3.2
                for row in x.indices where x[row].isFinite && y[row].isFinite {
                    let point = place(x[row], y[row])
                    let shade = shades.flatMap { shades in scale.map { $0.colour(shades[row]).color } } ?? colour
                    context.fill(Path(ellipseIn: CGRect(x: point.x - radius, y: point.y - radius, width: 2 * radius, height: 2 * radius)), with: .color(shade))
                }
            case .path:
                var path = Path()
                for row in x.indices where x[row].isFinite && y[row].isFinite {
                    if path.isEmpty { path.move(to: place(x[row], y[row])) } else { path.addLine(to: place(x[row], y[row])) }
                }
                if layer.closed == true { path.closeSubpath() }
                context.stroke(path, with: .color(colour), style: StrokeStyle(lineWidth: x.count > 2_000 ? 0.8 : 1.8, lineJoin: .round))
            case .arrows:
                guard let toX = result.column(layer.toX)?.values, let toY = result.column(layer.toY)?.values else { continue }
                var lines = Path()
                for row in x.indices where [x[row], y[row], toX[row], toY[row]].allSatisfy(\.isFinite) {
                    let start = place(x[row], y[row]), end = place(toX[row], toY[row])
                    lines.move(to: start)
                    lines.addLine(to: end)
                    let angle = atan2(end.y - start.y, end.x - start.x), length = min(5, hypot(end.x - start.x, end.y - start.y))
                    for side in [2.6, -2.6] {
                        lines.move(to: end)
                        lines.addLine(to: CGPoint(x: end.x + length * cos(angle + side), y: end.y + length * sin(angle + side)))
                    }
                }
                context.stroke(lines, with: .color(colour), lineWidth: 1.2)
            case .squares:
                guard let side = result.column(layer.side)?.values, let kind = result.column(layer.class)?.values else { continue }
                for row in x.indices {
                    let corner = place(x[row] - side[row] / 2, y[row] + side[row] / 2)
                    let square = CGRect(origin: corner, size: CGSize(width: side[row] * zoom, height: side[row] * zoom)).insetBy(dx: 0.4, dy: 0.4)
                    context.fill(Path(square), with: .color(classColour(kind[row].isFinite ? Int(kind[row]) : 0)))
                }
            case .links:
                guard let from = result.column(layer.from)?.values, let to = result.column(layer.to)?.values,
                      let load = result.column(layer.size)?.values, let scale else { continue }
                let critical = Set((result.column(layer.highlight)?.values ?? []).compactMap { Int(exactly: $0) })
                let largest = max(abs(scale.low), abs(scale.high), 1e-300)
                // The thickest are drawn last, over the bars that carry nothing.
                for row in from.indices.sorted(by: { abs(load[$0]) < abs(load[$1]) }) {
                    guard let start = Int(exactly: from[row]), let end = Int(exactly: to[row]), x.indices.contains(start), x.indices.contains(end) else { continue }
                    var bar = Path()
                    bar.move(to: place(x[start], y[start]))
                    bar.addLine(to: place(x[end], y[end]))
                    let share = abs(load[row]) / largest
                    if share < 1e-3 {
                        context.stroke(bar, with: .color(ForgeTheme.secondary.opacity(0.25)), lineWidth: 0.6)
                    } else {
                        let width = 1.5 + 6 * share
                        if critical.contains(row) {
                            context.stroke(bar, with: .color(ForgeTheme.amber.opacity(0.65)), style: StrokeStyle(lineWidth: width + 4.5, lineCap: .round))
                        }
                        context.stroke(bar, with: .color(scale.colour(load[row]).color), style: StrokeStyle(lineWidth: width, lineCap: .round))
                    }
                }
                let loadedNode = result.reading("load").flatMap { Int(exactly: $0) }
                for node in x.indices {
                    let point = place(x[node], y[node])
                    let isLoad = node == loadedNode
                    let radius: CGFloat = isLoad ? 4.2 : 2.5
                    context.fill(Path(ellipseIn: CGRect(x: point.x - radius, y: point.y - radius, width: 2 * radius, height: 2 * radius)), with: .color(isLoad ? ForgeTheme.coral : ForgeTheme.text))
                }
            }
        }
    }

    private func drawAxes(in context: inout GraphicsContext, extent: CGRect, area: CGRect, zoom: Double, place: (Double, Double) -> CGPoint) {
        let shown = CGRect(
            x: extent.midX - area.width / zoom / 2, y: extent.midY - area.height / zoom / 2,
            width: area.width / zoom, height: area.height / zoom
        )
        let label = { (value: Double) in
            Text(ResultNumber.text(value)).font(.system(size: ForgeTheme.size(9.5), design: .rounded).monospacedDigit()).foregroundColor(ForgeTheme.secondary)
        }
        var lines = Path()
        for x in Self.ticks(shown.minX, shown.maxX, max(2, Int(area.width / 60))) {
            let at = place(x, shown.midY).x
            lines.move(to: CGPoint(x: at, y: area.minY))
            lines.addLine(to: CGPoint(x: at, y: area.maxY))
            context.draw(label(x), at: CGPoint(x: at, y: area.maxY + 11))
        }
        for y in Self.ticks(shown.minY, shown.maxY, max(2, Int(area.height / 45))) {
            let at = place(shown.midX, y).y
            lines.move(to: CGPoint(x: area.minX, y: at))
            lines.addLine(to: CGPoint(x: area.maxX, y: at))
            context.draw(label(y), at: CGPoint(x: area.minX - 5, y: at), anchor: .trailing)
        }
        context.stroke(lines, with: .color(ForgeTheme.secondary.opacity(0.22)), lineWidth: 0.5)
    }
}

/// A triangulated surface, lit from the viewer's upper left and seen from above one corner.
struct SurfacePicture: View {
    let result: DecodedResult
    @Environment(\.colorScheme) private var colorScheme

    struct Triangle {
        let corners: [CGPoint]
        let depth: Double
        let light: Double
    }

    static func triangles(_ result: DecodedResult) -> [Triangle] {
        let turn = (cos: cos(0.6), sin: sin(0.6)), tilt = (cos: cos(0.45), sin: sin(0.45))
        // To the right, up, and toward the viewer.
        let seen = { (x: Double, y: Double, z: Double) -> (Double, Double, Double) in
            let right = turn.cos * x - turn.sin * y, away = turn.sin * x + turn.cos * y
            return (right, tilt.cos * z + tilt.sin * away, tilt.sin * z - tilt.cos * away)
        }
        let corners = (0..<3).map { corner in ["x", "y", "z"].map { result.column("t.\($0)\(corner)")?.values ?? [] } }
        let normals = (0..<3).map { corner in ["nx", "ny", "nz"].map { result.column("t.\($0)\(corner)")?.values ?? [] } }
        return (corners[0][0].indices).map { row in
            let points = corners.map { seen($0[0][row], $0[1][row], $0[2][row]) }
            let sum = (0..<3).map { axis in normals.reduce(0) { $0 + $1[axis][row] } }
            let normal = seen(sum[0], sum[1], sum[2])
            let length = max(1e-12, (normal.0 * normal.0 + normal.1 * normal.1 + normal.2 * normal.2).squareRoot())
            // Either side of the sheet can face the viewer.
            let light = abs(-0.4 * normal.0 + 0.5 * normal.1 + 0.77 * normal.2) / length
            return Triangle(corners: points.map { CGPoint(x: $0.0, y: -$0.1) }, depth: points.reduce(0) { $0 + $1.2 } / 3, light: light)
        }
        .sorted { $0.depth < $1.depth }
    }

    var body: some View {
        let triangles = Self.triangles(result)
        let low = RGB(colorScheme == .dark ? 0x0b2a55 : 0x1b4a86), high = RGB(colorScheme == .dark ? 0xb6d5f8 : 0xcce3fd)
        return Canvas { context, size in
            let corners = triangles.flatMap(\.corners)
            let left = corners.map(\.x).min() ?? 0, right = corners.map(\.x).max() ?? 1
            let top = corners.map(\.y).min() ?? 0, bottom = corners.map(\.y).max() ?? 1
            let zoom = 0.94 * min(size.width / max(right - left, 1e-9), size.height / max(bottom - top, 1e-9))
            let middle = CGPoint(x: size.width / 2 - (left + right) / 2 * zoom, y: size.height / 2 - (top + bottom) / 2 * zoom)
            for triangle in triangles {
                var path = Path()
                path.addLines(triangle.corners.map { CGPoint(x: middle.x + $0.x * zoom, y: middle.y + $0.y * zoom) })
                path.closeSubpath()
                let colour = GraphicsContext.Shading.color(low.mixed(with: high, min(1, triangle.light)).color)
                context.fill(path, with: colour)
                context.stroke(path, with: colour, lineWidth: 0.5)
            }
        }
    }
}

// MARK: Campaign subject pictures

/// The campaign schedule and decision tree (`fs-schedule-e2e`), drawn directly from decoded study
/// latencies, slacks, critical-path sequence, makespan bounds, and EVPI decision recommendation.
struct SchedulePicture: View {
    let result: DecodedResult

    struct StudyNode: Equatable, Identifiable {
        let id: Int
        let label: String
        let latency: Double
        let slack: Double
        let onCriticalPath: Bool
        let isBottleneck: Bool
        /// Logical lane `(column, row)` in the 5-study schedule DAG; generic fallback when study count differs.
        let column: Int
        let row: Int
    }

    struct Edge: Equatable {
        let from: Int
        let to: Int
        let critical: Bool
    }

    struct Graph: Equatable {
        let nodes: [StudyNode]
        let edges: [Edge]
        let criticalPath: [Int]
        let makespan: Double
        let makespanLow: Double
        let makespanHigh: Double
        let evpi: Double
        let leadingDesign: String
        let advice: String
    }

    private static let canonicalNames = ["surrogate-B", "hifi-B", "sample-scenarios", "windtunnel-A", "decide"]
    private static let canonicalLayout: [(Int, Int)] = [(0, 0), (1, 0), (1, 1), (1, 2), (2, 1)]
    private static let canonicalEdges: [(Int, Int)] = [(0, 1), (1, 4), (2, 4), (3, 4)]

    static func graph(from result: DecodedResult) -> Graph? {
        guard let latencies = result.column("s.latency")?.values,
              let slacks = result.column("s.slack")?.values,
              !latencies.isEmpty, latencies.count == slacks.count else { return nil }
        let criticalPath = (result.column("p.study")?.values ?? []).compactMap { Int(exactly: $0) }
        let criticalSet = Set(criticalPath)
        let bottleneck = result.reading("bottleneck").flatMap { Int(exactly: $0) }
        let makespan = result.reading("makespan") ?? 0
        let lo = result.reading("lo") ?? makespan
        let hi = result.reading("hi") ?? makespan
        let evpi = result.reading("evpi") ?? 0
        let leaderIdx = result.reading("leader").flatMap { Int(exactly: $0) } ?? 0
        let leaderNames = ["Design A", "Design B", "Design C"]
        let leader = leaderNames.indices.contains(leaderIdx) ? leaderNames[leaderIdx] : "Design \(leaderIdx)"
        let adviceCode = result.reading("code").flatMap { Int(exactly: $0) } ?? 0
        let advice: String = switch adviceCode {
        case 0: "Act (run advised study)"
        case 1: "Stop (decision settled)"
        case 2: "Widen candidate menu"
        default: "Code \(adviceCode)"
        }

        let canonical = latencies.count == canonicalNames.count
        let nodes = latencies.indices.map { i in
            let pos = canonical ? canonicalLayout[i] : (i, 0)
            return StudyNode(
                id: i,
                label: canonical ? canonicalNames[i] : "Study \(i)",
                latency: latencies[i],
                slack: slacks[i],
                onCriticalPath: criticalSet.contains(i),
                isBottleneck: bottleneck == i,
                column: pos.0,
                row: pos.1
            )
        }
        let criticalPairs = Set(zip(criticalPath, criticalPath.dropFirst()).map { "\($0)-\($1)" })
        let rawEdges = canonical ? canonicalEdges : zip(latencies.indices, latencies.indices.dropFirst()).map { ($0, $1) }
        let edges = rawEdges.map { Edge(from: $0.0, to: $0.1, critical: criticalPairs.contains("\($0.0)-\($0.1)")) }
        return Graph(
            nodes: nodes,
            edges: edges,
            criticalPath: criticalPath,
            makespan: makespan,
            makespanLow: lo,
            makespanHigh: hi,
            evpi: evpi,
            leadingDesign: leader,
            advice: advice
        )
    }

    var body: some View {
        if let graph = Self.graph(from: result) {
            VStack(alignment: .leading, spacing: 8) {
                Canvas { context, size in
                    draw(graph, in: &context, size: size)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                Flow {
                    Swatch(colour: ForgeTheme.coral, name: "Critical path")
                    Swatch(colour: ForgeTheme.cyan, name: "Has slack")
                    Text("Makespan \(ResultNumber.text(graph.makespan)) [\(ResultNumber.text(graph.makespanLow)), \(ResultNumber.text(graph.makespanHigh))]")
                    Text("\(graph.leadingDesign) · \(graph.advice) · EVPI \(ResultNumber.text(graph.evpi))")
                }
                .font(.system(size: ForgeTheme.size(10), design: .rounded).monospacedDigit())
                .foregroundStyle(ForgeTheme.secondary)
            }
        } else {
            Text("Schedule data is unavailable.")
                .foregroundStyle(ForgeTheme.secondary)
        }
    }

    private func draw(_ graph: Graph, in context: inout GraphicsContext, size: CGSize) {
        let maxCol = max(1, graph.nodes.map(\.column).max() ?? 1)
        let maxRow = max(1, graph.nodes.map(\.row).max() ?? 1)
        let maxLatency = max(graph.nodes.map(\.latency).max() ?? 1, 1e-9)
        let padX: CGFloat = 6
        let padY: CGFloat = 10
        let boxW = min(124, max(86, (size.width - padX * 2) / CGFloat(maxCol + 1) - 10))
        let boxH = min(56, max(40, (size.height - padY * 2) / CGFloat(maxRow + 1) - 10))
        let stepX = maxCol > 0 ? (size.width - padX * 2 - boxW) / CGFloat(maxCol) : 0
        let stepY = maxRow > 0 ? (size.height - padY * 2 - boxH) / CGFloat(maxRow) : 0

        let rectOf: (StudyNode) -> CGRect = { node in
            CGRect(
                x: padX + CGFloat(node.column) * stepX,
                y: padY + CGFloat(node.row) * stepY,
                width: boxW,
                height: boxH
            )
        }

        for edge in graph.edges {
            guard graph.nodes.indices.contains(edge.from), graph.nodes.indices.contains(edge.to) else { continue }
            let a = rectOf(graph.nodes[edge.from])
            let b = rectOf(graph.nodes[edge.to])
            let start = CGPoint(x: a.maxX, y: a.midY)
            let end = CGPoint(x: b.minX, y: b.midY)
            var path = Path()
            path.move(to: start)
            let midX = (start.x + end.x) / 2
            path.addCurve(to: end, control1: CGPoint(x: midX, y: start.y), control2: CGPoint(x: midX, y: end.y))
            let color = edge.critical ? ForgeTheme.coral : ForgeTheme.secondary.opacity(0.45)
            context.stroke(path, with: .color(color), style: StrokeStyle(lineWidth: edge.critical ? 2.4 : 1.2, lineCap: .round))
        }

        for node in graph.nodes {
            let rect = rectOf(node)
            let tint = node.onCriticalPath ? ForgeTheme.coral : ForgeTheme.cyan
            let rounded = Path(roundedRect: rect, cornerRadius: 10)
            context.fill(rounded, with: .color(ForgeTheme.panel.opacity(0.95)))
            context.stroke(rounded, with: .color(tint.opacity(node.isBottleneck ? 0.95 : 0.6)), lineWidth: node.isBottleneck ? 2.2 : 1.2)

            let barWidth = max(4, (rect.width - 14) * CGFloat(node.latency / maxLatency))
            let barRect = CGRect(x: rect.minX + 7, y: rect.maxY - 9, width: barWidth, height: 4)
            context.fill(Path(roundedRect: barRect, cornerRadius: 2), with: .color(tint))

            let title = Text(node.label)
                .font(.system(size: ForgeTheme.size(8.5), weight: .bold, design: .rounded))
                .foregroundColor(ForgeTheme.text)
            context.draw(title, at: CGPoint(x: rect.minX + 7, y: rect.minY + 12), anchor: .leading)

            let detailText = node.onCriticalPath
                ? "t \(ResultNumber.text(node.latency)) · crit"
                : "t \(ResultNumber.text(node.latency)) · +\(ResultNumber.text(node.slack))"
            let detail = Text(detailText)
                .font(.system(size: ForgeTheme.size(8.5), design: .monospaced))
                .foregroundColor(node.onCriticalPath ? ForgeTheme.coral : ForgeTheme.secondary)
            context.draw(detail, at: CGPoint(x: rect.minX + 7, y: rect.minY + 25), anchor: .leading)
        }
    }
}

/// Operating-point CFD credibility map (`fs-flowcert-e2e`), drawn directly from decoded
/// Reynolds number, grid resolution, relative error, and convergence/stability flags.
struct CredibilityMapPicture: View {
    let result: DecodedResult
    @Environment(\.colorScheme) private var colorScheme

    struct Cell: Equatable, Identifiable {
        let id: Int
        let reynolds: Double
        let ny: Int
        let error: Double
        let accurate: Bool
        let stable: Bool
        let credible: Bool
        let steady: Bool
        let steps: Int
    }

    static func cells(from result: DecodedResult) -> [Cell] {
        guard let res = result.column("p.re")?.values,
              let nys = result.column("p.ny")?.values,
              let errors = result.column("p.error")?.values,
              let accurates = result.column("p.accurate")?.values,
              let stables = result.column("p.stable")?.values,
              let credibles = result.column("p.credible")?.values,
              let steadies = result.column("p.steady")?.values,
              let steps = result.column("p.steps")?.values else { return [] }
        return res.indices.map { i in
            Cell(
                id: i,
                reynolds: res[i],
                ny: Int(nys[i].rounded()),
                error: errors[i],
                accurate: accurates[i] >= 0.5,
                stable: stables[i] >= 0.5,
                credible: credibles[i] >= 0.5,
                steady: steadies[i] >= 0.5,
                steps: Int(steps[i].rounded())
            )
        }
    }

    var body: some View {
        let cells = Self.cells(from: result)
        let reValues = Array(Set(cells.map(\.reynolds))).sorted()
        let nyValues = Array(Set(cells.map(\.ny))).sorted().reversed()
        let finiteErrors = cells.map(\.error).filter(\.isFinite)
        let scale = ColourScale(low: finiteErrors.min() ?? 0, high: finiteErrors.max() ?? 1, dark: colorScheme == .dark)

        VStack(alignment: .leading, spacing: 8) {
            if cells.isEmpty {
                Text("Operating-point map is unavailable.")
                    .foregroundStyle(ForgeTheme.secondary)
            } else {
                VStack(spacing: 6) {
                    ForEach(Array(nyValues), id: \.self) { ny in
                        HStack(spacing: 6) {
                            Text("ny \(ny)")
                                .font(.system(size: ForgeTheme.size(9.5), weight: .semibold, design: .monospaced))
                                .foregroundStyle(ForgeTheme.secondary)
                                .frame(width: 44, alignment: .trailing)
                            ForEach(reValues, id: \.self) { re in
                                if let cell = cells.first(where: { $0.ny == ny && $0.reynolds == re }) {
                                    tile(cell, scale: scale)
                                }
                            }
                        }
                    }
                    HStack(spacing: 6) {
                        Spacer().frame(width: 44)
                        ForEach(reValues, id: \.self) { re in
                            Text("Re \(ResultNumber.text(re))")
                                .font(.system(size: ForgeTheme.size(9.5), weight: .semibold, design: .monospaced))
                                .foregroundStyle(ForgeTheme.secondary)
                                .frame(maxWidth: .infinity)
                        }
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                Flow {
                    Swatch(colour: ForgeTheme.emerald, name: "Credible")
                    Swatch(colour: ForgeTheme.amber, name: "Steady, outside range")
                    Swatch(colour: ForgeTheme.coral, name: "Unresolved (hit step cap)")
                }
            }
        }
    }

    private func tile(_ cell: Cell, scale: ColourScale) -> some View {
        let statusColor: Color = cell.credible ? ForgeTheme.emerald : cell.steady ? ForgeTheme.amber : ForgeTheme.coral
        let statusWord = cell.credible ? "credible" : cell.steady ? "steady" : "unresolved"
        return VStack(spacing: 2) {
            Text(ResultNumber.text(cell.error))
                .font(.system(size: ForgeTheme.size(11), weight: .bold, design: .rounded).monospacedDigit())
                .foregroundStyle(ForgeTheme.text)
            Text(statusWord)
                .font(.system(size: ForgeTheme.size(8.5), weight: .semibold, design: .monospaced))
                .foregroundStyle(statusColor)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(.vertical, 6)
        .background(scale.colour(cell.error).color.opacity(0.22), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(statusColor.opacity(0.75), lineWidth: 1.4))
    }
}

// MARK: Numbers

/// Every number of a result under its name, linked one tap away to its Theory Atlas definition.
struct ResultNumbers: View {
    let result: DecodedResult
    var onExplain: ((String) -> Void)?

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            ForEach(result.readings) { reading in
                explainRow(name: reading.field.name, value: ResultNumber.text(reading.value, unit: reading.field.unit))
            }
            ForEach(result.fields) { field in
                explainRow(name: field.name, value: "\(ResultNumber.text(field.low)) to \(ResultNumber.text(field.high, unit: field.unit))")
            }
            ForEach(result.tables.filter { $0.rowCount > 0 }) { table in
                DisclosureGroup("\(table.name), \(table.rowCount) row\(table.rowCount == 1 ? "" : "s")") { rows(table) }
                    .tint(ForgeTheme.secondary)
                    .foregroundStyle(ForgeTheme.text)
            }
        }
        .font(.system(size: ForgeTheme.size(12), design: .rounded).monospacedDigit())
    }

    @ViewBuilder
    private func explainRow(name: String, value: String) -> some View {
        let content = HStack(alignment: .firstTextBaseline, spacing: 6) {
            HStack(spacing: 4) {
                Text(name).foregroundStyle(ForgeTheme.secondary)
                if onExplain != nil {
                    Image(systemName: "info.circle")
                        .font(.system(size: ForgeTheme.size(9.5)))
                        .foregroundStyle(ForgeTheme.secondary.opacity(0.65))
                }
            }
            Spacer(minLength: 10)
            Text(value).foregroundStyle(ForgeTheme.text)
        }
        if let onExplain {
            Button {
                onExplain(name)
            } label: {
                content.contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("\(name): \(value)")
            .accessibilityHint("Opens its definition in the Theory Atlas")
        } else {
            content
        }
    }

    private func rows(_ table: DecodedResult.Table) -> some View {
        ScrollView([.horizontal, .vertical]) {
            LazyVStack(alignment: .leading, spacing: 5, pinnedViews: .sectionHeaders) {
                Section {
                    ForEach(0..<table.rowCount, id: \.self) { row in
                        HStack(spacing: 10) {
                            ForEach(table.columns.indices, id: \.self) { index in
                                Text(ResultNumber.text(table.columns[index].values[row], unit: flag(table.columns[index].unit)))
                                    .frame(width: ForgeTheme.size(92), alignment: .trailing)
                            }
                        }
                    }
                } header: {
                    HStack(alignment: .bottom, spacing: 10) {
                        ForEach(table.columns.indices, id: \.self) { index in
                            let column = table.columns[index]
                            if let onExplain {
                                Text(column.label)
                                    .foregroundStyle(ForgeTheme.secondary)
                                    .underline(pattern: .dot)
                                    .multilineTextAlignment(.trailing)
                                    .frame(width: ForgeTheme.size(92), alignment: .trailing)
                                    .contentShape(Rectangle())
                                    .onTapGesture { onExplain(column.name) }
                                    .accessibilityHint("Tap to open \(column.name) in the Theory Atlas")
                            } else {
                                Text(column.label)
                                    .foregroundStyle(ForgeTheme.secondary)
                                    .multilineTextAlignment(.trailing)
                                    .frame(width: ForgeTheme.size(92), alignment: .trailing)
                            }
                        }
                    }
                    .padding(.vertical, 5)
                    .background(ForgeTheme.panel)
                }
            }
            .font(.system(size: ForgeTheme.size(11), design: .rounded).monospacedDigit())
        }
        .frame(height: min(280, CGFloat(table.rowCount) * ForgeTheme.size(19) + ForgeTheme.size(52)))
    }

    /// The column's head carries its unit; only a flag is written as a word.
    private func flag(_ unit: String) -> String { ["yes/no", "evidence"].contains(unit) ? unit : "" }
}
