//! The floor of a kitchen file from above, north (large y) on top, with the places where people were
//! in each other's way.

use std::fmt::Write as _;

use super::crew::{Crew, Run, Spot};

const WIDTH: f64 = 640.0;
const LEFT: f64 = 30.0;
const TOP: f64 = 56.0;
/// How many places the picture numbers; the report has them all.
pub(super) const NUMBERED: usize = 10;

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// One place in the list under the map.
pub(super) fn line(spot: &Spot) -> String {
    let clear = spot
        .clear_m
        .map_or(String::new(), |m| format!(" ({:.0} mm clear)", m * 1_000.0));
    format!(
        "{}{clear}: {}, {} times, {:.0} s",
        spot.place, spot.what, spot.times, spot.seconds
    )
}

/// The map of one run. A circle grows with the time lost at its place.
pub(super) fn draw(crew: &Crew, run: &Run) -> String {
    let scale = WIDTH / crew.room[0];
    let bottom = TOP + crew.room[1] * scale;
    let shown = &run.spots[..run.spots.len().min(NUMBERED)];
    let height = bottom + 104.0 + 20.0 * shown.len() as f64;
    let title = escape(&format!("{}: {}", crew.id, run.says));
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 700 {height:.0}\" \
         font-family=\"system-ui, sans-serif\" font-size=\"13\" fill=\"#191919\">\
         <rect width=\"700\" height=\"{height:.0}\" fill=\"#ffffff\"/><title>{title}</title>\
         <text x=\"{LEFT}\" y=\"24\" font-size=\"16\" font-weight=\"600\">{title}</text>\
         <text x=\"{LEFT}\" y=\"44\" fill=\"#666666\">{} people, in each other's way {} times for \
         {:.0} s</text>\
         <rect x=\"{LEFT}\" y=\"{TOP}\" width=\"{WIDTH}\" height=\"{:.1}\" fill=\"#f7f7f5\" \
         stroke=\"#191919\" stroke-width=\"2\"/>",
        run.people,
        run.times(),
        run.seconds(),
        bottom - TOP
    );
    let at = |x: f64, y: f64| (LEFT + x * scale, bottom - y * scale);
    // What stands on the floor first, then what hangs or rests on it as an outline.
    for on_floor in [true, false] {
        for stand in crew.stands.iter().filter(|s| s.on_floor == on_floor) {
            let [x0, y0, x1, y1] = stand.rect;
            let (x, y) = at(x0, y1);
            let (w, h) = ((x1 - x0) * scale, (y1 - y0) * scale);
            let look = if on_floor {
                "fill=\"#dcdcd6\" stroke=\"#8a8a84\""
            } else {
                "fill=\"none\" stroke=\"#8a8a84\" stroke-dasharray=\"4 3\""
            };
            let _ = write!(
                svg,
                "<rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{w:.1}\" height=\"{h:.1}\" {look}><title>{}</title></rect>",
                escape(&stand.id)
            );
            // A name that would not be readable is left to the tooltip.
            let written = 6.2 * stand.id.len() as f64;
            let room = w.max(h) - 8.0;
            if on_floor && room > 0.6 * written && w.min(h) > 12.0 {
                let (cx, cy) = (x + 0.5 * w, y + 0.5 * h);
                let turn = if h > w {
                    format!(" transform=\"rotate(-90 {cx:.1} {cy:.1})\"")
                } else {
                    String::new()
                };
                // A name longer than its fixture is squeezed rather than drawn over the next one.
                let name = escape(&stand.id);
                let squeeze = if written > room {
                    format!(" textLength=\"{room:.0}\" lengthAdjust=\"spacingAndGlyphs\"")
                } else {
                    String::new()
                };
                let _ = write!(
                    svg,
                    "<text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"11\"{turn}{squeeze}>{name}</text>",
                    cy + 4.0
                );
            }
        }
    }
    for door in &run.layout.doors {
        let g = &door.geometry;
        let (hx, hy) = at(g.hinge.x, g.hinge.y);
        let (closed, open) = (g.tip_at(0.0), g.tip_at(1.0));
        let ((ax, ay), (bx, by)) = (at(closed.x, closed.y), at(open.x, open.y));
        let _ = write!(
            svg,
            "<path d=\"M{hx:.1} {hy:.1} L{bx:.1} {by:.1} A{0:.1} {0:.1} 0 0 {1} {ax:.1} {ay:.1}\" \
             fill=\"none\" stroke=\"#191919\"/>",
            g.leaf_width_m * scale,
            i32::from(g.swing_sign > 0.0)
        );
    }
    for station in run.layout.fixtures.iter().filter(|f| {
        run.layout
            .tasks
            .iter()
            .any(|t| t.station_fixture_id == f.fixture_id)
    }) {
        let (x, y) = at(station.service_point.x, station.service_point.y);
        let _ = write!(
            svg,
            "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"4\" fill=\"#257de0\"><title>stands at {}</title></circle>",
            escape(&station.fixture_id)
        );
    }
    let most = shown.first().map_or(1.0, |s| s.seconds.max(1.0e-9));
    // The largest is drawn first, so that no circle hides a smaller one.
    for spot in shown {
        let (x, y) = at(spot.at.x, spot.at.y);
        let _ = write!(
            svg,
            "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"{:.1}\" fill=\"#f47230\" fill-opacity=\"0.55\" \
             stroke=\"#ffffff\" stroke-width=\"2\"><title>{}</title></circle>",
            9.0 + 21.0 * (spot.seconds / most).sqrt(),
            escape(&line(spot))
        );
    }
    let mut taken: Vec<(f64, f64)> = Vec::new();
    for (number, spot) in shown.iter().enumerate() {
        let (x, mut y) = at(spot.at.x, spot.at.y);
        // Numbers of places close together go under each other.
        while taken
            .iter()
            .any(|(a, b)| (a - x).abs() < 16.0 && (b - y).abs() < 14.0)
        {
            y += 14.0;
        }
        taken.push((x, y));
        let _ = write!(
            svg,
            "<text x=\"{x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-weight=\"700\">{}</text>\
             <text x=\"{LEFT}\" y=\"{:.1}\">{}. {}</text>",
            y + 4.5,
            number + 1,
            bottom + 86.0 + 20.0 * number as f64,
            number + 1,
            escape(&line(spot))
        );
    }
    let key = bottom + 26.0;
    let _ = write!(
        svg,
        "<circle cx=\"{0}\" cy=\"{key:.1}\" r=\"4\" fill=\"#257de0\"/>\
         <text x=\"{1}\" y=\"{2:.1}\">where somebody stands to work</text>\
         <circle cx=\"{3}\" cy=\"{key:.1}\" r=\"8\" fill=\"#f47230\" fill-opacity=\"0.55\"/>\
         <text x=\"{4}\" y=\"{2:.1}\">people in each other's way; larger is longer</text>\
         <text x=\"{LEFT}\" y=\"{5:.1}\" fill=\"#666666\">North is up. Dashed outlines hang above the \
         floor or rest on a counter.</text>",
        LEFT + 6.0,
        LEFT + 18.0,
        key + 4.5,
        LEFT + 236.0,
        LEFT + 252.0,
        key + 26.0
    );
    svg.push_str("</svg>\n");
    svg
}
