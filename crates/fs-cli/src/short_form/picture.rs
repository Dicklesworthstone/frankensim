//! A picture of the part from above and from below, with each face coloured by what happens there.

use std::fmt::Write as _;

/// What happens on a face. The colour says this; the name of the face is in the list under the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Does {
    Heated,
    Cooled,
    Insulated,
}

impl Does {
    /// The colour as SVG writes it, darkened to `light` of its brightness.
    fn fill(self, light: f64) -> String {
        let colour: [f64; 3] = match self {
            Self::Heated => [244.0, 114.0, 48.0],
            Self::Cooled => [37.0, 125.0, 224.0],
            Self::Insulated => [0.0, 184.0, 148.0],
        };
        let [r, g, b] = colour.map(|part| (part * light).round());
        format!("rgb({r},{g},{b})")
    }

    const fn says(self) -> &'static str {
        match self {
            Self::Heated => "heat enters",
            Self::Cooled => "cooled",
            Self::Insulated => "insulated",
        }
    }
}

pub(super) type Triangle = [[f64; 3]; 3];

const WIDTH: f64 = 460.0;
const HEIGHT: f64 = 340.0;

/// Draw the triangles, each with what happens on it, and list the faces below.
pub(super) fn draw(title: &str, triangles: &[(Triangle, Does)], list: &[(Does, String)]) -> String {
    let rows = list.len() as f64;
    let total = 2.0 * WIDTH;
    let height = HEIGHT + 70.0 + 24.0 * rows;
    let mut svg = String::new();
    let _ = write!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {total} {height}\" font-family=\"system-ui, sans-serif\" \
         font-size=\"14\" fill=\"#191919\"><rect width=\"{total}\" height=\"{height}\" fill=\"#ffffff\"/>\
         <title>{}</title><text x=\"24\" y=\"30\" font-size=\"16\" font-weight=\"600\">{}</text>",
        escape(title),
        escape(title)
    );
    view(&mut svg, triangles, 0.0, 1.0, "from above");
    view(&mut svg, triangles, WIDTH, -1.0, "from below");
    for (at, (does, text)) in list.iter().enumerate() {
        let y = HEIGHT + 60.0 + 24.0 * at as f64;
        let _ = write!(
            svg,
            "<rect x=\"24\" y=\"{:.1}\" width=\"14\" height=\"14\" rx=\"3\" fill=\"{}\"/><text x=\"46\" y=\"{y:.1}\">{}</text>",
            y - 12.0,
            does.fill(1.0),
            escape(&format!("{} ({})", text, does.says()))
        );
    }
    svg.push_str("</svg>\n");
    svg
}

/// One view along a slanted line, `up` = 1 from above and -1 from below. Far triangles are drawn first.
fn view(svg: &mut String, triangles: &[(Triangle, Does)], left: f64, up: f64, label: &str) {
    // The picture plane of a viewer who stands at (-1, -1.6, 1.1 up) and looks at the part.
    let toward = unit([-0.55, -1.0, 0.75 * up]);
    let right = unit(cross([0.0, 0.0, up], toward));
    let above = cross(toward, right);
    let flat = |p: [f64; 3]| [dot(p, right), dot(p, above)];
    let mut low = [f64::INFINITY; 2];
    let mut high = [f64::NEG_INFINITY; 2];
    for (triangle, _) in triangles {
        for corner in triangle {
            for (axis, value) in flat(*corner).into_iter().enumerate() {
                low[axis] = low[axis].min(value);
                high[axis] = high[axis].max(value);
            }
        }
    }
    let scale = ((WIDTH - 60.0) / (high[0] - low[0])).min((HEIGHT - 60.0) / (high[1] - low[1]));
    let place = |p: [f64; 3]| {
        let q = flat(p);
        [
            left + WIDTH / 2.0 + scale * (q[0] - (low[0] + high[0]) / 2.0),
            44.0 + HEIGHT / 2.0 - scale * (q[1] - (low[1] + high[1]) / 2.0),
        ]
    };
    let mut seen: Vec<(f64, f64, &Triangle, Does)> = triangles
        .iter()
        .filter_map(|(triangle, does)| {
            let normal = unit(cross(
                minus(triangle[1], triangle[0]),
                minus(triangle[2], triangle[0]),
            ));
            let facing = dot(normal, toward);
            // Only the side that faces the viewer can be seen.
            (facing > 1e-9).then(|| {
                let depth = triangle
                    .iter()
                    .map(|corner| dot(*corner, toward))
                    .sum::<f64>();
                (depth, facing, triangle, *does)
            })
        })
        .collect();
    seen.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, facing, triangle, does) in seen {
        let points: Vec<String> = triangle
            .iter()
            .map(|corner| {
                let [x, y] = place(*corner);
                format!("{x:.1},{y:.1}")
            })
            .collect();
        // Darker the more a face turns away; the edge in the same colour closes the seams between triangles.
        let _ = write!(
            svg,
            "<polygon points=\"{0}\" fill=\"{1}\" stroke=\"{1}\" stroke-width=\"0.6\" stroke-linejoin=\"round\"/>",
            points.join(" "),
            does.fill(0.55 + 0.45 * facing)
        );
    }
    let _ = write!(
        svg,
        "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#666666\">{label}</text>",
        left + WIDTH / 2.0,
        HEIGHT + 36.0
    );
}

fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let length = dot(a, a).sqrt();
    a.map(|value| value / length)
}

pub(super) fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
