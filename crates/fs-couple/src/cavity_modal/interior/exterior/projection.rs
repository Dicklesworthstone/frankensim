//! Conservative transfer of an affine FE normal trace to original BEM panels.

use super::{
    Aperture, BoundaryMode, CancelGate, HelmholtzFe, RadiationError, SpherePanels, bad, poll,
};
use fs_ivl::{
    Sign, Stage,
    expansion::{diff_expansion, estimate, expansion_diff, expansion_product},
    orient2d, orient2d_with_stage,
};
use std::collections::BTreeSet;

type Point = [f64; 2];
type Triangle = [[f64; 3]; 3];

// Floating-point roundoff allowance for intersecting and adding chart areas.
const RELATIVE_AREA_ROUNDOFF: f64 = 2.0e-10;

/// A common orthographic chart for an FE opening and its BEM support.
#[derive(Clone, Copy, Debug)]
pub struct ApertureChart<'a> {
    /// Origin of the chart [m], near the opening.
    pub reference_point: [f64; 3],
    /// Unit projection direction, pointing outward on both meshes.
    pub outward: [f64; 3],
    /// Original BEM panels forming a single facing sheet in the chart.
    /// The sheet can extend beyond the opening rim. The portion of an
    /// original panel receiving flux is integrated before taking its P0 mean.
    pub exterior_panels: &'a [usize],
}

/// Explicit geometric and work allowances for charted aperture transfer.
#[derive(Clone, Copy, Debug)]
pub struct OpeningProjection<'a> {
    /// One chart per radiating mode, in its original order.
    pub charts: &'a [ApertureChart<'a>],
    /// Largest allowed separation along the projection direction [m] anywhere
    /// on the overlap. This measures the difference of the two affine sheets.
    pub maximum_surface_gap_m: f64,
    /// Complete declared cap for pair visits, including each sheet's internal
    /// overlap check. Each visit clips at most two planar triangles.
    pub maximum_triangle_pairs: u64,
}

struct Frame {
    origin: [f64; 3],
    u: [f64; 3],
    v: [f64; 3],
    outward: [f64; 3],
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

impl Frame {
    fn new(chart: &ApertureChart<'_>) -> Result<Self, RadiationError> {
        let outward = chart.outward;
        if chart
            .reference_point
            .iter()
            .chain(&outward)
            .any(|x| !x.is_finite())
            || (dot(outward, outward) - 1.0).abs() > 1.0e-12
        {
            return Err(bad(
                "aperture chart needs a finite origin and unit outward direction",
            ));
        }
        let axis = (0..3)
            .min_by(|&a, &b| outward[a].abs().total_cmp(&outward[b].abs()))
            .unwrap_or(0);
        let mut basis = [0.0; 3];
        basis[axis] = 1.0;
        let u = cross(basis, outward);
        let length = dot(u, u).sqrt();
        let u = u.map(|x| x / length);
        let v = cross(outward, u);
        Ok(Self {
            origin: chart.reference_point,
            u,
            v,
            outward,
        })
    }

    fn project(&self, points: Triangle, normal: [f64; 3]) -> Result<Triangle, RadiationError> {
        if dot(normal, self.outward) <= 0.0 {
            return Err(bad(
                "aperture chart requires outward-facing triangles on both meshes",
            ));
        }
        let projected = points.map(|p| {
            let local = core::array::from_fn(|i| p[i] - self.origin[i]);
            [
                dot(self.u, local),
                dot(self.v, local),
                dot(self.outward, local),
            ]
        });
        if projected.iter().flatten().any(|x| !x.is_finite()) {
            return Err(bad("aperture chart coordinates are unrepresentable"));
        }
        Ok(projected)
    }
}

/// Add two transverse affine traces using the positive mean-flux measure.
pub(super) fn transverse_modes(
    fe: &HelmholtzFe<'_>,
    mean: &BoundaryMode,
    chart: &ApertureChart<'_>,
    gate: &CancelGate,
) -> Result<[BoundaryMode; 2], RadiationError> {
    let frame = Frame::new(chart)?;
    let mut faces = Vec::with_capacity(mean.traces.len());
    let mut measure = 0.0;
    let mut scale = 0.0_f64;
    for &(face, values) in &mean.traces {
        poll(gate)?;
        let weight = values[0];
        if !weight.is_finite() || weight <= 0.0 || values != [weight; 3] {
            return Err(bad(
                "transverse modes require a positive constant trace on each opening facet",
            ));
        }
        let (_, normal, area) = fe.boundary_geometry(face)?;
        let points = frame.project(face.map(|id| fe.positions()[id as usize]), normal)?;
        let uv = points.map(|[u, v, _]| [u, v]);
        scale = uv.iter().flatten().fold(scale, |max, x| max.max(x.abs()));
        let flux = area * weight;
        measure += flux;
        faces.push((face, weight, flux, uv));
    }
    if !measure.is_finite() || measure <= 0.0 || scale == 0.0 {
        return Err(bad(
            "transverse modes need a resolved opening and flux measure",
        ));
    }

    let mut center = [0.0; 2];
    for (_, _, flux, uv) in &mut faces {
        poll(gate)?;
        for point in uv {
            for axis in 0..2 {
                point[axis] /= scale;
                center[axis] += point[axis] * (*flux / measure) / 3.0;
            }
        }
    }
    let mut covariance = [0.0; 3];
    for (_, _, flux, uv) in &mut faces {
        poll(gate)?;
        for point in uv.iter_mut() {
            for axis in 0..2 {
                point[axis] -= center[axis];
            }
        }
        let u = uv.map(|p| p[0]);
        let v = uv.map(|p| p[1]);
        // Exact triangle mean of the product of two linear functions.
        let mean_product = |a: [f64; 3], b: [f64; 3]| {
            let sums = a.iter().sum::<f64>() * b.iter().sum::<f64>();
            (sums + dot(a, b)) / 12.0
        };
        let weight = *flux / measure;
        covariance[0] += weight * mean_product(u, u);
        covariance[1] += weight * mean_product(u, v);
        covariance[2] += weight * mean_product(v, v);
    }
    let [uu, uv, vv] = covariance;
    let shear = uv / uu;
    let rms = [uu.sqrt(), (vv - shear * uv).sqrt()];
    if rms.iter().any(|value| !value.is_finite() || *value <= 0.0) {
        return Err(bad("transverse opening coordinates are rank deficient"));
    }
    let mut modes = core::array::from_fn(|_| BoundaryMode {
        traces: Vec::with_capacity(faces.len()),
    });
    for (face, weight, _, uv) in faces {
        poll(gate)?;
        modes[0]
            .traces
            .push((face, uv.map(|[u, _]| weight * (u / rms[0]))));
        modes[1]
            .traces
            .push((face, uv.map(|[u, v]| weight * ((v - shear * u) / rms[1]))));
    }
    Ok(modes)
}

struct Facet {
    points: [Point; 3],
    height_m: [f64; 3],
    twice_area: f64,
    lo: Point,
    hi: Point,
}

fn determinant(a: Point, b: Point, c: Point) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn edge_distance(a: Point, b: Point, p: Point) -> (Sign, f64) {
    let (sign, stage) = orient2d_with_stage(a, b, p);
    let magnitude = match (sign, stage) {
        (Sign::Zero, _) => 0.0,
        // Use the same origin as the predicate's forward-error bound.
        (_, Stage::Filtered) => determinant(p, a, b).abs(),
        _ => {
            // The crossing ratio needs the magnitudes as well as the signs.
            // Rounding either small determinant to zero can lose a crossing.
            let ax = diff_expansion(a[0], p[0]);
            let ay = diff_expansion(a[1], p[1]);
            let bx = diff_expansion(b[0], p[0]);
            let by = diff_expansion(b[1], p[1]);
            let positive = expansion_product(&ax, &by);
            let negative = expansion_product(&ay, &bx);
            estimate(&expansion_diff(&positive, &negative)).abs()
        }
    };
    (sign, magnitude)
}

impl Facet {
    fn new(projected: Triangle, scale: f64) -> Result<Self, RadiationError> {
        let points = projected.map(|p| [p[0] / scale, p[1] / scale]);
        let [a, b, c] = points;
        let twice_area = determinant(a, b, c);
        let orientation = orient2d(a, b, c);
        if orientation == Sign::Zero
            || twice_area == 0.0
            || (twice_area > 0.0) != (orientation == Sign::Positive)
        {
            return Err(bad("aperture chart has an unresolved projected triangle"));
        }
        Ok(Self {
            points,
            height_m: projected.map(|p| p[2]),
            twice_area,
            lo: core::array::from_fn(|i| a[i].min(b[i]).min(c[i])),
            hi: core::array::from_fn(|i| a[i].max(b[i]).max(c[i])),
        })
    }

    fn area(&self) -> f64 {
        0.5 * self.twice_area.abs()
    }

    fn interpolate(&self, values: [f64; 3], point: Point) -> f64 {
        let [a, b, c] = self.points;
        let s = determinant(a, point, c) / self.twice_area;
        let t = determinant(a, b, point) / self.twice_area;
        (1.0 - s - t) * values[0] + s * values[1] + t * values[2]
    }
}

#[derive(Default)]
struct Polygon {
    // Two intersected triangles have at most six corners. The extra slots
    // accommodate collinear points retained by floating-point interpolation.
    vertices: [Point; 8],
    len: usize,
}

impl Polygon {
    fn points(&self) -> &[Point] {
        &self.vertices[..self.len]
    }

    fn push(&mut self, point: Point) -> Result<(), RadiationError> {
        if self.points().last() != Some(&point) {
            let slot = self
                .vertices
                .get_mut(self.len)
                .ok_or_else(|| bad("aperture chart overlap has unresolved vertices"))?;
            *slot = point;
            self.len += 1;
        }
        Ok(())
    }

    fn fan(&self) -> impl Iterator<Item = (f64, [Point; 3])> + '_ {
        self.points()
            .get(1..)
            .unwrap_or_default()
            .windows(2)
            .map(|edge| {
                let triangle = [self.vertices[0], edge[0], edge[1]];
                (
                    0.5 * determinant(triangle[0], triangle[1], triangle[2]).abs(),
                    triangle,
                )
            })
    }

    fn area(&self) -> f64 {
        self.fan().map(|(area, _)| area).sum()
    }
}

fn intersection(a: &Facet, b: &Facet) -> Result<Polygon, RadiationError> {
    if (0..2).any(|i| a.hi[i] <= b.lo[i] || b.hi[i] <= a.lo[i]) {
        return Ok(Polygon::default());
    }
    let mut polygon = Polygon::default();
    for point in a.points {
        polygon.push(point)?;
    }
    let outside = if b.twice_area > 0.0 {
        Sign::Negative
    } else {
        Sign::Positive
    };
    for i in 0..3 {
        let (start, end) = (b.points[i], b.points[(i + 1) % 3]);
        let input = core::mem::take(&mut polygon);
        let Some(&last) = input.points().last() else {
            break;
        };
        let side = |point| {
            let (sign, magnitude) = edge_distance(start, end, point);
            (sign != outside, magnitude)
        };
        let (mut prev, mut state) = (last, side(last));
        for &point in input.points() {
            let next = side(point);
            if state.0 != next.0 {
                let t = state.1 / (state.1 + next.1);
                if !t.is_finite() {
                    return Err(bad("aperture chart edge crossing is unrepresentable"));
                }
                let crossing = core::array::from_fn(|i| (1.0 - t) * prev[i] + t * point[i]);
                polygon.push(crossing)?;
            }
            if next.0 {
                polygon.push(point)?;
            }
            (prev, state) = (point, next);
        }
        if polygon.len > 1 && polygon.points().first() == polygon.points().last() {
            polygon.len -= 1;
        }
    }
    Ok(polygon)
}

fn admit_sheet(facets: &[Facet], gate: &CancelGate) -> Result<(), RadiationError> {
    for (index, face) in facets.iter().enumerate() {
        for other in &facets[..index] {
            poll(gate)?;
            if intersection(face, other)?.area()
                > RELATIVE_AREA_ROUNDOFF * face.area().min(other.area())
            {
                return Err(bad(
                    "aperture chart contains overlapping triangles on one sheet",
                ));
            }
        }
    }
    Ok(())
}

fn transfer(
    source: &Facet,
    values: [f64; 3],
    target: &Facet,
    maximum_gap_m: f64,
) -> Result<(f64, f64), RadiationError> {
    let overlap = intersection(source, target)?;
    let area = overlap.area();
    if area == 0.0 {
        return Ok((0.0, 0.0));
    }
    // Heights are affine on each overlap. Their difference reaches its
    // extreme values at the overlap vertices, even on nonmatching facets.
    if overlap.points().iter().any(|&p| {
        let gap = source.interpolate(source.height_m, p) - target.interpolate(target.height_m, p);
        !gap.is_finite() || gap.abs() > maximum_gap_m
    }) {
        return Err(bad(
            "aperture chart sheets exceed the declared surface separation",
        ));
    }
    let weight = overlap
        .fan()
        .map(|(area, points)| {
            let mean = points
                .map(|p| source.interpolate(values, p) / 3.0)
                .iter()
                .sum::<f64>();
            area * mean
        })
        .sum();
    Ok((area, weight))
}

fn aperture(
    fe: &HelmholtzFe<'_>,
    mode: &BoundaryMode,
    surface: &SpherePanels,
    triangles: &[Triangle],
    chart: &ApertureChart<'_>,
    maximum_gap_m: f64,
    gate: &CancelGate,
) -> Result<Aperture, RadiationError> {
    let frame = Frame::new(chart)?;
    let mut source = Vec::with_capacity(mode.traces.len());
    for &(face, values) in &mode.traces {
        poll(gate)?;
        let (points, normal, area_m2) = fe.boundary_geometry(face)?;
        source.push((frame.project(points, normal)?, area_m2, values));
    }
    let mut seen = BTreeSet::new();
    let mut target = Vec::with_capacity(chart.exterior_panels.len());
    for &index in chart.exterior_panels {
        poll(gate)?;
        let &points = triangles
            .get(index)
            .ok_or_else(|| bad("unknown aperture chart exterior panel"))?;
        if !seen.insert(index) {
            return Err(bad("aperture chart exterior panels must be unique"));
        }
        target.push(frame.project(points, surface.normals()[index])?);
    }
    let scale = source
        .iter()
        .map(|(p, _, _)| p)
        .chain(&target)
        .flatten()
        .flat_map(|p| &p[..2])
        .map(|x| x.abs())
        .fold(0.0, f64::max);
    if scale <= 0.0 {
        return Err(bad("aperture chart scale is unresolved"));
    }
    let (faces, traces): (Vec<_>, Vec<_>) = source
        .into_iter()
        .map(|(points, area, values)| Ok((Facet::new(points, scale)?, (area, values))))
        .collect::<Result<Vec<_>, RadiationError>>()?
        .into_iter()
        .unzip();
    let targets = target
        .into_iter()
        .map(|points| Facet::new(points, scale))
        .collect::<Result<Vec<_>, _>>()?;
    admit_sheet(&faces, gate)?;
    admit_sheet(&targets, gate)?;

    let mut shape = vec![0.0; triangles.len()];
    for (source, (area_m2, values)) in faces.iter().zip(traces) {
        let chart_area = source.area();
        let mut covered = 0.0;
        for (&index, target) in chart.exterior_panels.iter().zip(&targets) {
            poll(gate)?;
            let (area, integral) = transfer(source, values, target, maximum_gap_m)?;
            covered += area;
            // Pull the FE physical area measure through the chart. The same
            // BEM shape is used for input velocity and transpose pressure work.
            shape[index] += (integral / chart_area) * area_m2;
        }
        if (covered / chart_area - 1.0).abs() > RELATIVE_AREA_ROUNDOFF {
            return Err(bad(
                "aperture chart fails to cover an original interior face",
            ));
        }
    }
    for &index in chart.exterior_panels {
        shape[index] /= surface.areas()[index];
    }
    if shape.iter().any(|v| !v.is_finite()) || shape.iter().all(|&v| v == 0.0) {
        return Err(bad(
            "exterior P0 mesh does not resolve a supplied signed opening mode",
        ));
    }
    Ok(Aperture {
        shape,
        reference_point: chart.reference_point,
        normal: chart.outward,
    })
}

pub(super) fn bind(
    fe: &HelmholtzFe<'_>,
    ports: &[BoundaryMode],
    radiating_modes: &[usize],
    surface: &SpherePanels,
    triangles: &[Triangle],
    projection: OpeningProjection<'_>,
    gate: &CancelGate,
) -> Result<Vec<Aperture>, RadiationError> {
    if projection.charts.len() != radiating_modes.len()
        || !projection.maximum_surface_gap_m.is_finite()
        || projection.maximum_surface_gap_m < 0.0
        || projection.charts.iter().any(|chart| {
            chart.exterior_panels.is_empty() || chart.exterior_panels.len() > triangles.len()
        })
    {
        return Err(bad(
            "aperture projection needs one bounded chart per radiating mode",
        ));
    }
    let work = radiating_modes
        .iter()
        .zip(projection.charts)
        .try_fold(0_u128, |work, (&i, chart)| {
            let m = ports[i].traces.len() as u128;
            let n = chart.exterior_panels.len() as u128;
            let total = m.checked_add(n)?;
            work.checked_add(total.checked_mul(total - 1)? / 2)
        })
        .ok_or_else(|| bad("aperture projection work is unrepresentable"))?;
    if work > u128::from(projection.maximum_triangle_pairs) {
        return Err(bad("aperture projection exceeds its triangle-pair budget"));
    }
    radiating_modes
        .iter()
        .zip(projection.charts)
        .map(|(&i, chart)| {
            aperture(
                fe,
                &ports[i],
                surface,
                triangles,
                chart,
                projection.maximum_surface_gap_m,
                gate,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_collinear_crossings_keep_both_area_magnitudes() {
        let delta = f64::EPSILON;
        let a = [0.0, 0.0];
        let b = [1.0, 1.0 + delta];
        let c = [1.0 - delta, 1.0];
        let d = [-c[0], -c[1]];
        assert_eq!(determinant(a, b, c), 0.0);
        assert_eq!(determinant(a, b, d), 0.0);
        assert_eq!(edge_distance(a, b, c), (Sign::Positive, delta * delta));
        assert_eq!(edge_distance(a, b, d), (Sign::Negative, delta * delta));

        let source = [c, d, [0.0, 0.5]].map(|[x, y]| [x, y, 0.0]);
        let target = [a, b, [-1.0, 1.0]].map(|[x, y]| [x, y, 0.0]);
        let overlap = intersection(
            &Facet::new(source, 1.0).unwrap(),
            &Facet::new(target, 1.0).unwrap(),
        )
        .unwrap();
        // At delta = 0, the two sides of x = 0 give areas 1/4 and 1/20.
        let area = overlap.area();
        assert!((area - 0.30).abs() < 1.0e-14, "overlap area {area}");
    }
}
