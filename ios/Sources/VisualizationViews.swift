import SwiftUI

struct NativeSimulationCanvas: View {
    let result: SimulationResult?
    let accent: Color
    let isRunning: Bool
    var picture = 0
    var frame = 0

    var body: some View {
        ZStack {
            ForgeTheme.background
            Canvas { context, size in
                drawGrid(in: &context, size: size)
                if result == nil, !isRunning { drawIdle(in: &context, size: size) }
            }
            if let decoded = result?.decoded, decoded.pictures.indices.contains(picture) {
                ResultPicture(result: decoded, picture: decoded.pictures[picture], frame: frame)
                    .id(picture)
                    .padding(EdgeInsets(top: 46, leading: 14, bottom: 12, trailing: 14))
            }
        }
        .overlay(alignment: .topLeading) {
            HStack(spacing: 7) {
                Circle().fill(isRunning ? ForgeTheme.amber : accent).frame(width: 7, height: 7)
                Text(isRunning ? "KERNEL RUNNING" : result == nil ? "READY" : "LIVE RESULT")
            }
            .font(.system(size: ForgeTheme.size(10), weight: .bold, design: .monospaced))
            .foregroundStyle(isRunning ? ForgeTheme.amber : accent)
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .background(ForgeTheme.panel.opacity(0.9), in: Capsule())
            .padding(12)
        }
        .overlay {
            if isRunning {
                KernelActivityOverlay(accent: accent)
                    .allowsHitTesting(false)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 24).stroke(accent.opacity(0.42), lineWidth: 1))
        .shadow(color: accent.opacity(0.13), radius: 28)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(result == nil ? "Simulation canvas ready" : "Rendered native simulation result")
        .accessibilityValue(result?.decoded.flatMap { $0.pictures.indices.contains(picture) ? $0.pictures[picture].title : nil } ?? "")
    }

    private func drawGrid(in context: inout GraphicsContext, size: CGSize) {
        var grid = Path()
        let spacing: CGFloat = 36
        stride(from: CGFloat.zero, through: size.width, by: spacing).forEach { x in
            grid.move(to: CGPoint(x: x, y: 0)); grid.addLine(to: CGPoint(x: x, y: size.height))
        }
        stride(from: CGFloat.zero, through: size.height, by: spacing).forEach { y in
            grid.move(to: CGPoint(x: 0, y: y)); grid.addLine(to: CGPoint(x: size.width, y: y))
        }
        context.stroke(grid, with: .color(accent.opacity(0.045)), lineWidth: 0.6)
    }

    private func drawIdle(in context: inout GraphicsContext, size: CGSize) {
        let center = CGPoint(x: size.width / 2, y: size.height / 2)
        for ring in 0..<5 {
            let radius = CGFloat(26 + ring * 22)
            context.stroke(Path(ellipseIn: CGRect(x: center.x - radius, y: center.y - radius, width: radius * 2, height: radius * 2)), with: .color(accent.opacity(0.10 + Double(ring) * 0.025)), lineWidth: 1)
        }
        context.draw(Text("READY TO RUN").font(.system(size: ForgeTheme.size(13), weight: .bold, design: .monospaced)).foregroundColor(accent), at: center)
    }
}

private struct KernelActivityOverlay: View {
    let accent: Color
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        TimelineView(.animation(minimumInterval: reduceMotion ? 1 : 1 / 30)) { timeline in
            Canvas { context, size in
                let time = reduceMotion ? 0 : timeline.date.timeIntervalSinceReferenceDate
                let center = CGPoint(x: size.width / 2, y: size.height / 2)
                for index in 0..<24 {
                    let phase = time * 1.3 + Double(index) * 0.61
                    let radius = CGFloat(42 + (index % 6) * 16)
                    let point = CGPoint(
                        x: center.x + CGFloat(cos(phase)) * radius,
                        y: center.y + CGFloat(sin(phase * 1.17)) * radius * 0.58
                    )
                    context.fill(Path(ellipseIn: CGRect(x: point.x - 2.2, y: point.y - 2.2, width: 4.4, height: 4.4)), with: .color((index.isMultiple(of: 3) ? ForgeTheme.violet : accent).opacity(0.74)))
                }
            }
        }
        .background(.black.opacity(0.18))
        .overlay(alignment: .bottom) {
            VStack(spacing: 4) {
                Text("SOLVING THE DECLARED KERNEL")
                    .font(.system(size: ForgeTheme.size(12), weight: .bold, design: .monospaced))
                    .foregroundStyle(accent)
                Text("assembling · iterating · checking the result packet")
                    .font(.system(size: ForgeTheme.size(11), design: .rounded))
                    .foregroundStyle(ForgeTheme.secondary)
            }
            .padding(.bottom, 18)
        }
    }
}
