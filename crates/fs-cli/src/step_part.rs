//! The solids of a STEP file as closed facets, fine enough for the volume to be right within a wanted share.

use fs_exec::Cx;
use fs_geom::Point3;
use fs_io::step::parse_step;
use fs_io::step_brep::{
    DecodedStepBrep, StepBrepLimits, StepBrepSurface, StepBrepTessellation, StepLengthUnit,
    StepPlace, StepPlacedSolid, decode_step_brep, step_brep_solids, tessellate_step_brep,
};
use fs_rep_mesh::Soup;

use crate::as_built_command::Unit;

/// For all solids of a file together.
const MOST_FACETS: usize = 1_000_000;
/// The first distance allowed between a facet and its face, as a share of the largest size.
const COARSE: f64 = 1e-3;
const MOST_TURNS: usize = 8;

/// How well the facets stand for the faces of the file.
#[derive(Debug, Clone)]
pub(crate) struct Laid {
    /// A solid that an assembly uses five times counts five times.
    pub(crate) solids: usize,
    /// The names of the products that hold these solids, each with the number of its places.
    pub(crate) products: Vec<(String, usize)>,
    /// The unit of the file, in which the facets are.
    pub(crate) unit: Unit,
    /// No facet is farther than this from its face, in that unit.
    pub(crate) off: f64,
    /// The volume of all solids, in that unit cubed.
    pub(crate) volume: f64,
    /// About the most volume that can lie between the round faces and their facets, in that unit cubed.
    pub(crate) volume_off: f64,
}

pub(crate) fn is_step(bytes: &[u8]) -> bool {
    bytes.trim_ascii_start().starts_with(b"ISO-10303-21")
}

/// A solid as its file draws it, and its places in the assembly.
struct Drawn {
    product: String,
    solid: DecodedStepBrep,
    places: Vec<StepPlace>,
}

/// The solids of a file, before they are laid with facets.
struct Drawing {
    solids: Vec<Drawn>,
    products: Vec<(String, usize)>,
    unit: Unit,
    /// The first distance allowed between a facet and its face [m].
    first: f64,
}

/// `wanted` is the largest share of the volume that may lie between the round faces and their facets. Where the reader's own
/// limits end the refinement before that, the answer is the finest mesh it reached, with the bound of that mesh. `only` names
/// one product of an assembly, which is then read once and without the others.
pub(crate) fn read(bytes: &[u8], wanted: f64, only: Option<&str>) -> Result<(Soup, Laid), String> {
    crate::kitchen_appliance::with_cx(0, |cx| lay(bytes, wanted, only, cx))
}

/// The same solids in about `most` facets at most, to compute with: the finest of a few ever coarser meshes that needs no
/// more, or the coarsest. Every hole, step and fillet of the file is still there, with fewer facets round it.
pub(crate) fn read_coarse(
    bytes: &[u8],
    most: usize,
    only: Option<&str>,
) -> Result<(Soup, Laid), String> {
    crate::kitchen_appliance::with_cx(0, |cx| {
        let drawing = drawing(bytes, only, cx)?;
        let mut best: Option<(Soup, Laid)> = None;
        for times in [1.0, 3.0, 10.0] {
            let limits = StepBrepLimits {
                min_circle_segments: 12,
                ..limits(times * drawing.first)
            };
            match facets(&drawing, limits, cx) {
                Ok((soup, laid)) => {
                    let few = soup.triangles.len() <= most;
                    best = Some((soup, laid));
                    if few {
                        break;
                    }
                }
                Err(why) if best.is_none() => return Err(why),
                Err(_) => break,
            }
        }
        Ok(best.expect("there is at least one turn"))
    })
}

fn limits(chord_tol_m: f64) -> StepBrepLimits {
    StepBrepLimits {
        chord_tol_m,
        // The line in which two long coils meet can need some thousands.
        max_curve_segments: 8_192,
        max_surface_grid: 128,
        ..StepBrepLimits::default()
    }
}

fn drawing(bytes: &[u8], only: Option<&str>, cx: &Cx<'_>) -> Result<Drawing, String> {
    let parsed = parse_step(bytes).map_err(|why| why.to_string())?;
    let mut placed = step_brep_solids(&parsed).map_err(|why| why.to_string())?;
    if let Some(name) = only {
        let first = placed
            .iter()
            .find(|one| one.product.eq_ignore_ascii_case(name.trim()))
            .cloned();
        let first = first.ok_or_else(|| {
            let known = listed(&products(&placed), usize::MAX);
            format!("it has no part `{name}`; its parts are {known}")
        })?;
        placed.retain(|one| one.product == first.product && one.place == first.place);
    }
    let products = products(&placed);
    let mut solids: Vec<Drawn> = Vec::new();
    for StepPlacedSolid {
        solid_step_id,
        product,
        place,
    } in placed
    {
        match solids.last_mut() {
            Some(last) if last.solid.receipt.solid_step_id == solid_step_id => {
                last.places.push(place);
            }
            _ => {
                let solid = decode_step_brep(&parsed, Some(solid_step_id), limits(COARSE), cx)
                    .map_err(|why| within(&product, &why))?;
                solids.push(Drawn {
                    product,
                    solid,
                    places: vec![place],
                });
            }
        }
    }
    let source = solids[0].solid.receipt.source_unit;
    let name = match source {
        StepLengthUnit::Inch => "inch",
        other => other.symbol(),
    };
    let first = match span(&solids) {
        span if span > 0.0 => COARSE * span,
        // A ball or a ring may have a single corner.
        _ => 1e-4,
    };
    Ok(Drawing {
        solids,
        products,
        unit: (name, source.to_metres()),
        first,
    })
}

fn lay(bytes: &[u8], wanted: f64, only: Option<&str>, cx: &Cx<'_>) -> Result<(Soup, Laid), String> {
    let drawing = drawing(bytes, only, cx)?;
    let unit = drawing.unit;
    let mut tolerance = drawing.first;
    let mut best: Option<(Soup, Laid)> = None;
    // The tolerance and the share of the best mesh, and the finest one that was refused.
    let (mut reached, mut share, mut refused) = (tolerance, f64::INFINITY, 0.0_f64);
    for _ in 0..MOST_TURNS {
        match facets(&drawing, limits(tolerance), cx) {
            Ok((soup, laid)) => {
                share = laid.volume_off / laid.volume.abs();
                reached = tolerance.min(laid.off * unit.1);
                best = Some((soup, laid));
                if share <= wanted || !share.is_finite() {
                    break;
                }
            }
            Err(why) if best.is_none() => return Err(why),
            // The mesh before this one, and its bound, still hold.
            Err(_) => refused = tolerance,
        }
        let next = reached * (0.8 * wanted / share).clamp(0.05, 0.5);
        tolerance = if refused == 0.0 {
            next
        } else if share > 2.0 * wanted && reached > 1.5 * refused {
            // A loose bound may still be tightened by a mesh between the two.
            next.max((reached * refused).sqrt())
        } else {
            break;
        };
    }
    Ok(best.expect("there is at least one turn"))
}

/// A refusal with the name of the part it is about.
fn within(product: &str, why: &dyn std::fmt::Display) -> String {
    if product.is_empty() {
        why.to_string()
    } else {
        format!("in its part `{product}`, {why}")
    }
}

/// The products that hold solids, each with the number of its places.
fn products(placed: &[StepPlacedSolid]) -> Vec<(String, usize)> {
    let mut found: Vec<(&str, u64, usize)> = Vec::new();
    for one in placed {
        match found.iter_mut().find(|known| known.0 == one.product) {
            None => found.push((&one.product, one.solid_step_id, 1)),
            // A product may be drawn as several solids. The first one is counted.
            Some(known) if known.1 == one.solid_step_id => known.2 += 1,
            Some(_) => {}
        }
    }
    let named = found
        .into_iter()
        .map(|(name, _, places)| (name.to_owned(), places));
    named.collect()
}

/// `Board, 5 x 0805`, at most so many of them.
pub(crate) fn listed(products: &[(String, usize)], most: usize) -> String {
    let mut names: Vec<String> = products
        .iter()
        .take(most)
        .map(|(name, places)| {
            let name = if name.is_empty() {
                "one without a name"
            } else {
                name
            };
            if *places == 1 {
                name.to_owned()
            } else {
                format!("{places} x {name}")
            }
        })
        .collect();
    if products.len() > most {
        names.push(format!("and {} more", products.len() - most));
    }
    names.join(", ")
}

/// The largest size of the box around all corners in their places [m].
fn span(solids: &[Drawn]) -> f64 {
    let along = |axis: fn(Point3) -> f64| {
        let corners = solids.iter().flat_map(|drawn| {
            let corners = &drawn.solid.solid.vertices;
            let places = drawn.places.iter();
            places.flat_map(move |place| corners.iter().map(|corner| place.of(corner.position)))
        });
        let (low, high) =
            corners.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), corner| {
                let x = axis(corner);
                (low.min(x), high.max(x))
            });
        high - low
    };
    along(|p| p.x).max(along(|p| p.y)).max(along(|p| p.z))
}

/// All solids in one soup, in the unit of the file.
fn facets(drawing: &Drawing, limits: StepBrepLimits, cx: &Cx<'_>) -> Result<(Soup, Laid), String> {
    let unit = drawing.unit;
    let mut soup = Soup {
        positions: Vec::new(),
        triangles: Vec::new(),
    };
    let (mut count, mut off, mut volume_off, mut volume) = (0, 0.0_f64, 0.0, 0.0);
    for drawn in &drawing.solids {
        let left = (MOST_FACETS - soup.triangles.len()) / drawn.places.len();
        let limits = StepBrepLimits {
            max_output_triangles: left.min(limits.max_output_triangles),
            ..limits
        };
        let mesh = tessellate_step_brep(&drawn.solid, limits, cx)
            .map_err(|why| within(&drawn.product, &why))?;
        let reach = mesh.receipt.max_chordal_deviation_m;
        off = off.max(reach);
        let round = reach * round_area(&drawn.solid, &mesh);
        for place in &drawn.places {
            count += 1;
            volume_off += round;
            volume += mesh.receipt.volume_m3;
            let first = u32::try_from(soup.positions.len()).expect("a million facets at most");
            let scaled = |p: &Point3| {
                let p = place.of(*p);
                Point3::new(p.x / unit.1, p.y / unit.1, p.z / unit.1)
            };
            soup.positions
                .extend(mesh.soup.positions.iter().map(scaled));
            soup.triangles.extend(
                mesh.soup
                    .triangles
                    .iter()
                    .map(|corners| corners.map(|corner| corner + first)),
            );
        }
    }
    let laid = Laid {
        solids: count,
        products: drawing.products.clone(),
        unit,
        off: off / unit.1,
        volume: volume / unit.1.powi(3),
        volume_off: volume_off / unit.1.powi(3),
    };
    Ok((soup, laid))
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
        let (coarse, wide) = read(&bytes, 1e-2, None).unwrap();
        let (fine, narrow) = read(&bytes, 1e-4, None).unwrap();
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
        // To compute with: fewer facets, and their bound still holds.
        let (few, rough) = read_coarse(&bytes, coarse.triangles.len() / 2, None).unwrap();
        assert!(few.triangles.len() < coarse.triangles.len());
        assert!((volume(&few) - other).abs() <= rough.volume_off + narrow.volume_off);
        let (all, _) = read_coarse(&bytes, usize::MAX, None).unwrap();
        assert!(all.triangles.len() >= few.triangles.len());
    }

    /// The loudspeaker has weighted spline faces at the tight bends of its wires.
    #[test]
    fn a_loudspeaker_is_read_whole_and_a_broken_file_is_refused() {
        let file = supplier("adafruit-3923-mini-oval-speaker-step.step");
        let (_, laid) = read(&file, 1e-2, None).unwrap();
        assert_eq!(laid.solids, 8);
        assert!(read(b"ISO-10303-21; not a file", 1e-2, None).is_err());
        assert!(is_step(b"\r\nISO-10303-21;") && !is_step(b"solid box"));
    }
}
