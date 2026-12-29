//! The solids of a STEP file as closed facets, fine enough for the volume to be right within a wanted share.

use fs_exec::Cx;
use fs_geom::Point3;
use fs_io::step::parse_step;
use fs_io::step_brep::{
    DecodedStepBrep, StepBrepLimits, StepBrepRefusal, StepBrepSurface, StepBrepTessellation,
    StepLengthUnit, decode_step_brep, step_brep_solids, tessellate_step_brep,
};
use fs_rep_mesh::Soup;

use crate::as_built_command::Unit;

/// For all solids of a file together.
const MOST_FACETS: usize = 1_000_000;
/// The first distance allowed between a facet and its face, as a share of the largest size.
const COARSE: f64 = 1e-3;
const MOST_TURNS: usize = 8;

/// How well the facets stand for the faces of the file.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Laid {
    pub(crate) solids: usize,
    /// The unit of the file, in which the facets are.
    pub(crate) unit: Unit,
    /// No facet is farther than this from its face, in that unit.
    pub(crate) off: f64,
    /// About the most volume that can lie between the round faces and their facets, in that unit cubed.
    pub(crate) volume_off: f64,
}

pub(crate) fn is_step(bytes: &[u8]) -> bool {
    bytes.trim_ascii_start().starts_with(b"ISO-10303-21")
}

/// `wanted` is the largest share of the volume that may lie between the round faces and their facets. Where the reader's own
/// limits end the refinement before that, the answer is the finest mesh it reached, with the bound of that mesh.
pub(crate) fn read(bytes: &[u8], wanted: f64) -> Result<(Soup, Laid), String> {
    crate::kitchen_appliance::with_cx(0, |cx| lay(bytes, wanted, cx)).map_err(|why| why.to_string())
}

fn lay(bytes: &[u8], wanted: f64, cx: &Cx<'_>) -> Result<(Soup, Laid), StepBrepRefusal> {
    let limits = |chord_tol_m| StepBrepLimits {
        chord_tol_m,
        max_curve_segments: 1_024,
        max_surface_grid: 128,
        ..StepBrepLimits::default()
    };
    let parsed = parse_step(bytes)?;
    let solids = step_brep_solids(&parsed)?
        .into_iter()
        .map(|id| decode_step_brep(&parsed, Some(id), limits(COARSE), cx))
        .collect::<Result<Vec<_>, _>>()?;
    let source = solids[0].receipt.source_unit;
    let name = match source {
        StepLengthUnit::Inch => "inch",
        other => other.symbol(),
    };
    let unit = (name, source.to_metres());

    let mut tolerance = match span(&solids) {
        span if span > 0.0 => COARSE * span,
        // A ball or a ring may have a single corner.
        _ => 1e-4,
    };
    let mut best = None;
    for _ in 0..MOST_TURNS {
        let (soup, laid, volume) = match facets(&solids, unit, limits(tolerance), cx) {
            Ok(found) => found,
            // The mesh before this one, and its bound, still hold.
            Err(why) => return best.ok_or(why),
        };
        let share = laid.volume_off / volume.abs();
        tolerance = tolerance.min(laid.off * unit.1) * (0.8 * wanted / share).clamp(0.05, 0.5);
        best = Some((soup, laid));
        if share <= wanted || !share.is_finite() {
            break;
        }
    }
    Ok(best.expect("there is at least one turn"))
}

/// The largest size of the box around all corners [m].
fn span(solids: &[DecodedStepBrep]) -> f64 {
    let along = |axis: fn(Point3) -> f64| {
        let corners = solids.iter().flat_map(|solid| &solid.solid.vertices);
        let (low, high) =
            corners.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), corner| {
                let x = axis(corner.position);
                (low.min(x), high.max(x))
            });
        high - low
    };
    along(|p| p.x).max(along(|p| p.y)).max(along(|p| p.z))
}

/// All solids in one soup, in the unit of the file, and their volume in that unit cubed.
fn facets(
    solids: &[DecodedStepBrep],
    unit: Unit,
    limits: StepBrepLimits,
    cx: &Cx<'_>,
) -> Result<(Soup, Laid, f64), StepBrepRefusal> {
    let mut soup = Soup {
        positions: Vec::new(),
        triangles: Vec::new(),
    };
    let (mut off, mut volume_off, mut volume) = (0.0_f64, 0.0, 0.0);
    for decoded in solids {
        let left = MOST_FACETS - soup.triangles.len();
        let limits = StepBrepLimits {
            max_output_triangles: left.min(limits.max_output_triangles),
            ..limits
        };
        let mesh = tessellate_step_brep(decoded, limits, cx)?;
        let reach = mesh.receipt.max_chordal_deviation_m;
        off = off.max(reach);
        volume_off += reach * round_area(decoded, &mesh);
        volume += mesh.receipt.volume_m3;
        let first = u32::try_from(soup.positions.len()).expect("a million facets at most");
        let scaled = |p: &Point3| Point3::new(p.x / unit.1, p.y / unit.1, p.z / unit.1);
        soup.positions
            .extend(mesh.soup.positions.iter().map(scaled));
        soup.triangles.extend(
            mesh.soup
                .triangles
                .iter()
                .map(|corners| corners.map(|corner| corner + first)),
        );
    }
    let laid = Laid {
        solids: solids.len(),
        unit,
        off: off / unit.1,
        volume_off: volume_off / unit.1.powi(3),
    };
    Ok((soup, laid, volume / unit.1.powi(3)))
}

/// The area of the facets on faces that are not flat [m^2]. The facets of a flat face lie in it.
fn round_area(decoded: &DecodedStepBrep, mesh: &StepBrepTessellation) -> f64 {
    let faces = &decoded.solid.faces;
    let round = mesh.face_ids.iter().enumerate();
    round
        .filter(|(_, face)| !matches!(faces[**face].surface, StepBrepSurface::Plane { .. }))
        .map(|(facet, _)| {
            let [a, b, c] = mesh.soup.tri(facet);
            let (u, v) = (b.delta_from(a), c.delta_from(a));
            let (uu, uv, vv) = (u.dot(u), u.dot(v), v.dot(v));
            0.5 * (uu * vv - uv * uv).max(0.0).sqrt()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn supplier(name: &str) -> Vec<u8> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        std::fs::read(root.join("data/cad-import-corpus/sources").join(name)).unwrap()
    }

    fn volume(soup: &Soup) -> f64 {
        let facets: Vec<[[f64; 3]; 3]> = (0..soup.triangles.len())
            .map(|facet| soup.tri(facet).map(|p| [p.x, p.y, p.z]))
            .collect();
        let found = fs_query::MeshMoments::signed_volume_and_area(&facets);
        found.unwrap().0
    }

    /// G3: a finer mesh of a cable with two round plugs stays inside the bound of the coarse one, and the bound shrinks as asked.
    #[test]
    fn the_volume_moves_no_farther_than_its_bound() {
        let bytes = supplier("adafruit-4056-usbc-microb-cable-step.step");
        let (coarse, wide) = read(&bytes, 1e-2).unwrap();
        let (fine, narrow) = read(&bytes, 1e-4).unwrap();
        assert_eq!((wide.solids, wide.unit.0), (2, "mm"));
        let (one, other) = (volume(&coarse), volume(&fine));
        assert!(wide.volume_off <= 1e-2 * one, "{}", wide.volume_off);
        assert!(narrow.volume_off <= 1e-4 * other, "{}", narrow.volume_off);
        assert!(
            (one - other).abs() <= wide.volume_off + narrow.volume_off,
            "{one} and {other} with {} and {}",
            wide.volume_off,
            narrow.volume_off
        );
        assert!(narrow.off < wide.off && fine.triangles.len() > coarse.triangles.len());
    }

    /// The two domes of the loudspeaker have no bound, so there is no mesh of it either.
    #[test]
    fn a_part_with_an_unbounded_face_is_refused_whole() {
        let why = read(&supplier("adafruit-3923-mini-oval-speaker-step.step"), 1e-2);
        assert!(why.err().unwrap().contains("face #"));
        assert!(read(b"ISO-10303-21; not a file", 1e-2).is_err());
        assert!(is_step(b"\r\nISO-10303-21;") && !is_step(b"solid box"));
    }
}
