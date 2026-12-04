//! Closed lathed exterior bodies carrying named aperture patches, for the
//! exterior observation of solved aperture volume flows.
//!
//! The body is the existing [`crate::radiation_bake::lathe_profile`] closed soup with axial stations
//! refined around every wall aperture. The default binding selects panels by
//! centroid. The projected binding integrates circular footprints on
//! cylindrical wall sections before averaging the velocity on each panel.
//! Both normalize each outward trace to unit volume flow on the same panel
//! areas the solver uses. Every other panel is rigid. No chimney, riser,
//! key cup, pad or player is represented.
use crate::helmholtz::{
    HelmholtzError,
    aperture::{Aperture, ApertureRefinement, refine_aperture_faces, refine_aperture_supports},
};
use crate::{
    BemError,
    panel3d::{MAX_SURFACE_PANELS, SpherePanels},
    radiation_bake::lathe_profile_with_mouth,
};
use fs_exec::CancelGate;
use fs_math::det;

/// A circular opening in the lathed wall. Azimuth is measured about +x from
/// the +y axis toward +z.
#[derive(Debug, Clone, PartialEq)]
pub struct WallAperture {
    pub name: String,
    pub axial_m: f64,
    pub azimuth_rad: f64,
    pub radius_m: f64,
}

/// Complete body declaration. The profile gives the OUTER radius at increasing
/// axial stations; both ends are capped, the -x end rigid.
#[derive(Debug, Clone, PartialEq)]
pub struct LathedApertureSpec {
    pub profile: Vec<(f64, f64)>,
    pub around: usize,
    pub axial_step_m: f64,
    pub aperture_step_m: f64,
    pub wall: Vec<WallAperture>,
    /// A centred disc on the +x end cap: name and radius.
    pub end: Option<(String, f64)>,
}

/// The closed surface and one unit-flow trace per aperture, in declaration
/// order: wall apertures, then the end aperture.
#[derive(Debug, Clone)]
pub struct LathedApertureBody {
    pub surface: SpherePanels,
    pub names: Vec<String>,
    pub traces: Vec<Vec<f64>>,
    /// Aperture area on the faceted surface [m^2], weighted by panel coverage.
    pub patch_areas_m2: Vec<f64>,
}

fn bad(name: &'static str, value: f64, requirement: &'static str) -> BemError {
    BemError::InvalidScalar {
        name,
        value,
        requirement,
    }
}

fn radius_at(profile: &[(f64, f64)], x: f64) -> f64 {
    let i = profile
        .windows(2)
        .position(|w| x <= w[1].0)
        .unwrap_or(profile.len() - 2);
    let (a, b) = (profile[i], profile[i + 1]);
    a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0)
}

/// Mesh the body and bind every aperture.
///
/// # Errors
/// A degenerate profile or nonadvancing step, an aperture outside the wall,
/// an empty or overlapping aperture, or a surface the panel constructor refuses.
pub fn lathed_aperture_body(spec: &LathedApertureSpec) -> Result<LathedApertureBody, BemError> {
    mesh_and_bind(spec, Binding::Centroid)
}

/// Mesh the body and bind circular wall apertures by area projection.
///
/// Each trace is the piecewise-constant projection of a uniform velocity on
/// a circular footprint on the unfolded facets. The unfolded circumference
/// is the sum of the facet chords, so the circle has its declared area on
/// every mesh. A cut panel carries its covered fraction and resolves the
/// velocity jump at panel scale. The end cap uses the default centroid binding.
///
/// # Errors
/// The default geometry errors, a wall footprint crossing a taper in either
/// the declared profile or its mesh, a footprint wrapping around the cylinder,
/// or overlapping circular wall footprints.
pub fn lathed_aperture_body_projected(
    spec: &LathedApertureSpec,
) -> Result<LathedApertureBody, BemError> {
    mesh_and_bind(spec, Binding::Projected)
}

/// Mesh projected wall apertures and a centred end aperture with a fitted rim.
/// The cap is split into a driven disc of the declared area and a rigid
/// annulus. Optional local refinement uses the same wall support refiner.
///
/// # Errors
/// Invalid geometry, a mouth beyond the end cap, a refinement budget refusal,
/// or cooperative cancellation.
pub fn lathed_aperture_body_with_end_rim(
    spec: &LathedApertureSpec,
    refinement: Option<ApertureRefinement>,
    gate: &CancelGate,
) -> Result<LathedApertureBody, BemError> {
    projected_rim_body(spec, Binding::ProjectedWithEndRim, refinement, gate)
}

/// Mesh projected apertures and a fitted end rim with aligned axial stations.
///
/// Profile knots and the boundaries of the combined aperture windows are
/// explicit stations. The aperture step bounds intervals inside those windows
/// and the background step bounds intervals elsewhere.
///
/// # Errors
/// Invalid profile or aperture geometry, unrepresentable stations, exceeded
/// panel budget, local refinement refusal, or cooperative cancellation.
pub fn lathed_aperture_body_with_aligned_stations(
    spec: &LathedApertureSpec,
    refinement: Option<ApertureRefinement>,
    gate: &CancelGate,
) -> Result<LathedApertureBody, BemError> {
    let maximum_panels = refinement.map_or(MAX_SURFACE_PANELS, |options| {
        options.maximum_panels.min(MAX_SURFACE_PANELS)
    });
    projected_rim_body(
        spec,
        Binding::ProjectedAligned { maximum_panels },
        refinement,
        gate,
    )
}

fn projected_rim_body(
    spec: &LathedApertureSpec,
    binding: Binding,
    refinement: Option<ApertureRefinement>,
    gate: &CancelGate,
) -> Result<LathedApertureBody, BemError> {
    check_refinement_cancel(gate)?;
    let body = mesh_and_bind(spec, binding)?;
    check_refinement_cancel(gate)?;
    match refinement {
        Some(options) => refine_projected_body(spec, body, options, gate),
        None => Ok(body),
    }
}

/// Model circular wall apertures on a locally refined closed body.
///
/// The shared conforming refiner splits facets around the wall trace supports.
/// Each pass projects the circle onto its children. Further passes target the
/// newly cut faces, and the end-cap trace is transferred by the same refiner.
///
/// # Errors
/// Invalid projected body, local refinement refusal, out-of-budget work,
/// unrepresentable projected coverage or cooperative cancellation.
pub fn lathed_aperture_body_projected_refined(
    spec: &LathedApertureSpec,
    options: ApertureRefinement,
    gate: &CancelGate,
) -> Result<LathedApertureBody, BemError> {
    check_refinement_cancel(gate)?;
    refine_projected_body(spec, lathed_aperture_body_projected(spec)?, options, gate)
}

const REFINEMENT: &str = "lathed aperture refinement";

fn check_refinement_cancel(gate: &CancelGate) -> Result<(), BemError> {
    if gate.is_requested() {
        return Err(BemError::Cancelled {
            operation: REFINEMENT,
        });
    }
    Ok(())
}

fn refine_projected_body(
    spec: &LathedApertureSpec,
    body: LathedApertureBody,
    options: ApertureRefinement,
    gate: &CancelGate,
) -> Result<LathedApertureBody, BemError> {
    let one_pass = ApertureRefinement {
        levels: options.levels.min(1),
        ..options
    };
    let mut body = refine_projected_body_pass(spec, body, one_pass, None, gate)?;
    for _ in 1..options.levels {
        check_refinement_cancel(gate)?;
        let mut marked = vec![false; body.surface.areas().len()];
        for (trace, &area) in body.traces[..spec.wall.len()]
            .iter()
            .zip(&body.patch_areas_m2)
        {
            check_refinement_cancel(gate)?;
            let full_coverage = 1.0 / area;
            for (selected, &velocity) in marked.iter_mut().zip(trace) {
                *selected |= velocity > 0.0 && velocity < full_coverage;
            }
        }
        if !marked.iter().any(|&selected| selected) {
            break;
        }
        body = refine_projected_body_pass(spec, body, one_pass, Some(&marked), gate)?;
    }
    Ok(body)
}

fn refine_projected_body_pass(
    spec: &LathedApertureSpec,
    mut body: LathedApertureBody,
    options: ApertureRefinement,
    marked: Option<&[bool]>,
    gate: &CancelGate,
) -> Result<LathedApertureBody, BemError> {
    let mut ports = Vec::with_capacity(body.traces.len());
    for (a, shape) in spec.wall.iter().zip(body.traces.drain(..spec.wall.len())) {
        let (sine, cosine) = det::sin_cos(a.azimuth_rad);
        let radius = radius_at(&spec.profile, a.axial_m);
        ports.push(Aperture {
            shape,
            reference_point: [a.axial_m, radius * cosine, radius * sine],
            normal: [0.0, cosine, sine],
        });
    }
    if let Some(shape) = body.traces.pop() {
        let x = spec.profile.last().expect("validated lathe profile").0;
        ports.push(Aperture {
            shape,
            reference_point: [x, 0.0, 0.0],
            normal: [1.0, 0.0, 0.0],
        });
    }
    let (surface, mut ports) = match marked {
        Some(marked) => refine_aperture_faces(&body.surface, &ports, marked, options, gate),
        None => {
            let selected: Vec<_> = (0..spec.wall.len()).collect();
            refine_aperture_supports(&body.surface, &ports, &selected, options, gate)
        }
    }
    .map_err(|error| match error {
        HelmholtzError::Cancelled => BemError::Cancelled {
            operation: REFINEMENT,
        },
        HelmholtzError::WorkCap { panels } => BemError::WorkEnvelopeExceeded {
            operation: REFINEMENT,
            requested: panels,
            max: options.maximum_panels,
        },
        HelmholtzError::BadParameter { what } | HelmholtzError::ShapeMismatch { what } => {
            bad("wall refinement", f64::from(options.levels), what)
        }
        _ => bad(
            "wall refinement",
            f64::from(options.levels),
            "valid bounded support refinement",
        ),
    })?;
    let triangles = surface.triangles().expect("refinement retains triangles");
    let angle = core::f64::consts::TAU / spec.around as f64;
    let facet = det::sqrt(angle / det::sin(angle));
    let chord_per_radian = 2.0 * det::sin(0.5 * angle) / angle;
    for ((port, aperture), area) in ports
        .iter_mut()
        .zip(&spec.wall)
        .zip(&mut body.patch_areas_m2)
    {
        let chart_radius = chord_per_radian * (facet * radius_at(&spec.profile, aperture.axial_m));
        for (index, ((fraction, triangle), normal)) in port
            .shape
            .iter_mut()
            .zip(triangles)
            .zip(surface.normals())
            .enumerate()
        {
            if index % 256 == 0 && gate.is_requested() {
                return Err(BemError::Cancelled {
                    operation: REFINEMENT,
                });
            }
            if *fraction > 0.0 {
                // The normal identifies the original azimuth strip. Tangential
                // distance is affine on the strip, including child vertices.
                let turn = core::f64::consts::TAU;
                let theta = det::atan2(normal[2], normal[1]);
                let mid = chart_radius * wrap_angle(theta - aperture.azimuth_rad.rem_euclid(turn));
                let axial = triangle.map(|p| p[0] - aperture.axial_m);
                let arc = triangle.map(|p| mid - normal[2] * p[1] + normal[1] * p[2]);
                let circumference = chart_radius * turn;
                *fraction = [-circumference, 0.0, circumference]
                    .into_iter()
                    .map(|shift| {
                        disk_chart_fraction(axial, arc.map(|s| s + shift), aperture.radius_m)
                    })
                    .sum::<f64>()
                    .clamp(0.0, 1.0);
            }
        }
        *area = normalize_coverage(&mut port.shape, surface.areas())?;
    }
    check_refinement_cancel(gate)?;
    body.surface = surface;
    body.traces = ports.into_iter().map(|port| port.shape).collect();
    Ok(body)
}

fn normalize_coverage(coverage: &mut [f64], areas: &[f64]) -> Result<f64, BemError> {
    if coverage.iter().any(|v| !v.is_finite()) {
        return Err(bad(
            "aperture",
            f64::NAN,
            "projection must have finite panel fractions",
        ));
    }
    let area: f64 = coverage
        .iter()
        .zip(areas)
        .filter(|(fraction, _)| **fraction > 0.0)
        .map(|(fraction, area)| fraction * area)
        .sum();
    if !(area.is_finite() && area > 0.0 && area.recip().is_finite()) {
        return Err(bad(
            "aperture",
            area,
            "has positive finite coverage and unit-flow scale",
        ));
    }
    for fraction in coverage {
        *fraction /= area;
    }
    Ok(area)
}

#[derive(PartialEq, Eq)]
enum Binding {
    Centroid,
    Projected,
    ProjectedWithEndRim,
    ProjectedAligned { maximum_panels: usize },
}

fn mesh_and_bind(
    spec: &LathedApertureSpec,
    binding: Binding,
) -> Result<LathedApertureBody, BemError> {
    let project_wall = binding != Binding::Centroid;
    let fit_end_rim = matches!(
        binding,
        Binding::ProjectedWithEndRim | Binding::ProjectedAligned { .. }
    );
    let profile = &spec.profile;
    if profile.len() < 2
        || spec.around < 8
        || profile
            .iter()
            .any(|&(x, radius)| !x.is_finite() || !radius.is_finite() || radius <= 0.0)
        || profile.windows(2).any(|w| w[1].0 <= w[0].0)
    {
        return Err(bad(
            "profile",
            profile.len() as f64,
            ">= 2 finite stations, increasing x, positive finite radii, >= 8 around",
        ));
    }
    for step in [spec.axial_step_m, spec.aperture_step_m] {
        if !(step.is_finite() && step > 0.0) {
            return Err(bad("axial step", step, "positive and finite"));
        }
    }
    let (x0, x1) = (profile[0].0, profile[profile.len() - 1].0);
    let end_radius = profile[profile.len() - 1].1;
    if fit_end_rim {
        if let Some((_, radius)) = &spec.end {
            if !radius.is_finite() || *radius <= 0.0 || *radius > end_radius {
                return Err(bad(
                    "end aperture",
                    *radius,
                    "positive and inside the lathed end",
                ));
            }
        }
    }
    for a in &spec.wall {
        if a.name.is_empty()
            || !(a.radius_m.is_finite() && a.radius_m > 0.0 && a.azimuth_rad.is_finite())
            || !(a.axial_m - a.radius_m > x0 && a.axial_m + a.radius_m < x1)
        {
            return Err(bad(
                "wall aperture",
                a.axial_m,
                "named, finite, positive radius, inside the wall",
            ));
        }
    }
    // Axial stations: the fine step wherever a station interval touches an
    // aperture footprint widened by one fine step, the coarse step elsewhere.
    let zones: Vec<(f64, f64)> = spec
        .wall
        .iter()
        .map(|a| {
            (
                a.axial_m - a.radius_m - spec.aperture_step_m,
                a.axial_m + a.radius_m + spec.aperture_step_m,
            )
        })
        .collect();
    // Equal-area faceting: each ring polygon encloses the circle's area.
    let angle = core::f64::consts::TAU / spec.around as f64;
    let facet = det::sqrt(angle / det::sin(angle));
    let mouth_radius = spec
        .end
        .as_ref()
        .and_then(|(_, radius)| (fit_end_rim && *radius < end_radius).then_some(facet * radius));
    let xs = match binding {
        Binding::ProjectedAligned { maximum_panels } => {
            aligned_axial_stations(spec, zones, maximum_panels)?
        }
        _ => stepped_axial_stations(spec, &zones, x0, x1)?,
    };
    let stations: Vec<(f64, f64)> = xs
        .iter()
        .map(|&x| (x, facet * radius_at(profile, x)))
        .collect();
    let cylinders = if project_wall {
        let chord_per_radian = 2.0 * det::sin(0.5 * angle) / angle;
        Some(cylindrical_aperture_radii(
            spec,
            &stations,
            facet,
            chord_per_radian,
        )?)
    } else {
        None
    };
    let maximum_panels = match binding {
        Binding::ProjectedAligned { maximum_panels } => Some(maximum_panels),
        _ => None,
    };
    let lathed = lathe_profile_with_mouth(&stations, spec.around, mouth_radius, maximum_panels)
        .map_err(|error| match error {
            HelmholtzError::WorkCap { panels } => BemError::WorkEnvelopeExceeded {
                operation: "aligned axial mesh",
                requested: panels,
                max: maximum_panels.unwrap_or(MAX_SURFACE_PANELS),
            },
            _ => bad("profile", f64::NAN, "the lathe refused the stations"),
        })?;
    let wall_panels = 2 * spec.around * (stations.len() - 1);
    let mouth_start = lathed.mouth_start;
    let surface = SpherePanels::from_triangles(lathed.triangles)?;

    let mut names = Vec::new();
    let mut owner = vec![false; surface.areas().len()];
    let mut traces = Vec::new();
    let mut patch_areas_m2 = Vec::new();
    let mut bind = |name: &str, mut coverage: Vec<f64>| -> Result<(), BemError> {
        let area = normalize_coverage(&mut coverage, surface.areas())?;
        if !project_wall {
            for (taken, &fraction) in owner.iter_mut().zip(&coverage) {
                let covered = fraction > 0.0;
                if covered && *taken {
                    return Err(bad("aperture", area, "apertures must not share panels"));
                }
                *taken |= covered;
            }
        }
        names.push(name.to_owned());
        traces.push(coverage);
        patch_areas_m2.push(area);
        Ok(())
    };
    for (index, a) in spec.wall.iter().enumerate() {
        let coverage = if let Some(radii) = &cylinders {
            let mut coverage = vec![0.0; surface.areas().len()];
            let triangles = surface.triangles().expect("lathe retains triangles");
            for (fraction, triangle) in coverage.iter_mut().zip(&triangles[..wall_panels]) {
                *fraction = projected_wall_fraction(triangle, a, radii[index]);
            }
            coverage
        } else {
            surface
                .centroids()
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    if i >= wall_panels {
                        return 0.0;
                    }
                    let d = wrap_angle(det::atan2(c[2], c[1]) - a.azimuth_rad);
                    let arc = radius_at(profile, c[0]) * d;
                    let dx = c[0] - a.axial_m;
                    f64::from(u8::from(dx * dx + arc * arc <= a.radius_m * a.radius_m))
                })
                .collect()
        };
        bind(&a.name, coverage)?;
    }
    if let Some((name, radius)) = &spec.end {
        if name.is_empty() || !(radius.is_finite() && *radius > 0.0) {
            return Err(bad("end aperture", *radius, "named, positive radius"));
        }
        let coverage = surface
            .centroids()
            .iter()
            .enumerate()
            .map(|(i, c)| {
                f64::from(u8::from(
                    i >= mouth_start && (fit_end_rim || det::hypot(c[1], c[2]) <= *radius),
                ))
            })
            .collect();
        bind(name, coverage)?;
    }
    Ok(LathedApertureBody {
        surface,
        names,
        traces,
        patch_areas_m2,
    })
}

fn stepped_axial_stations(
    spec: &LathedApertureSpec,
    zones: &[(f64, f64)],
    x0: f64,
    x1: f64,
) -> Result<Vec<f64>, BemError> {
    let mut xs = vec![x0];
    loop {
        let x = xs[xs.len() - 1];
        let fine = zones
            .iter()
            .any(|&(a, b)| x + spec.axial_step_m > a && x < b);
        let step = if fine {
            spec.aperture_step_m
        } else {
            spec.axial_step_m
        };
        let next = x + step;
        if next >= x1 - 0.25 * step {
            xs.push(x1);
            return Ok(xs);
        }
        if next <= x {
            return Err(bad("axial step", step, "must advance the axial coordinate"));
        }
        xs.push(next);
    }
}

fn aligned_axial_stations(
    spec: &LathedApertureSpec,
    mut zones: Vec<(f64, f64)>,
    maximum_panels: usize,
) -> Result<Vec<f64>, BemError> {
    let x0 = spec.profile[0].0;
    let x1 = spec.profile[spec.profile.len() - 1].0;
    zones.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut windows: Vec<(f64, f64)> = Vec::new();
    for (start, end) in zones {
        let (start, end) = (start.max(x0), end.min(x1));
        if let Some(previous) = windows.last_mut()
            && start <= previous.1
        {
            previous.1 = previous.1.max(end);
        } else {
            windows.push((start, end));
        }
    }
    let mut knots: Vec<_> = spec.profile.iter().map(|&(x, _)| x).collect();
    knots.extend(windows.iter().flat_map(|&(a, b)| [a, b]));
    knots.sort_unstable_by(f64::total_cmp);
    knots.dedup_by(|a, b| *a == *b);

    let segments: Vec<_> = knots
        .windows(2)
        .map(|interval| {
            let [start, end] = [interval[0], interval[1]];
            let index = windows.partition_point(|&(_, b)| b <= start);
            let fine = windows
                .get(index)
                .is_some_and(|&(a, b)| a <= start && end <= b);
            let step = if fine {
                spec.aperture_step_m
            } else {
                spec.axial_step_m
            };
            ((end - start) / step).ceil().max(1.0) as usize
        })
        .collect();
    let intervals = segments
        .iter()
        .copied()
        .fold(0_usize, usize::saturating_add);
    // Count the wall and the two minimum cap fans before allocating stations.
    // The lathe preflights the exact annular count once it has the stations.
    let panels = intervals
        .saturating_add(1)
        .saturating_mul(2)
        .saturating_mul(spec.around);
    if panels > maximum_panels {
        return Err(BemError::WorkEnvelopeExceeded {
            operation: "aligned axial mesh",
            requested: panels,
            max: maximum_panels,
        });
    }

    let mut xs = Vec::with_capacity(intervals + 1);
    xs.push(x0);
    for (interval, count) in knots.windows(2).zip(segments) {
        let (start, end) = (interval[0], interval[1]);
        for i in 1..count {
            let x = start + (end - start) * (i as f64 / count as f64);
            if x <= xs[xs.len() - 1] || x >= end {
                return Err(bad("axial station", x, "must be inside its mesh interval"));
            }
            xs.push(x);
        }
        xs.push(end);
    }
    Ok(xs)
}

fn wrap_angle(angle: f64) -> f64 {
    let turn = core::f64::consts::TAU;
    angle - turn * (angle / turn).round()
}

fn cylindrical_aperture_radii(
    spec: &LathedApertureSpec,
    stations: &[(f64, f64)],
    facet: f64,
    chord_per_radian: f64,
) -> Result<Vec<f64>, BemError> {
    let mut radii = Vec::with_capacity(spec.wall.len());
    for (index, a) in spec.wall.iter().enumerate() {
        let radius = radius_at(&spec.profile, a.axial_m);
        let left = a.axial_m - a.radius_m;
        let right = a.axial_m + a.radius_m;
        let crosses_taper = |profile: &[(f64, f64)], r: f64| {
            profile
                .windows(2)
                .any(|w| w[0].0 < right && w[1].0 > left && (w[0].1 != r || w[1].1 != r))
        };
        if crosses_taper(&spec.profile, radius) || crosses_taper(stations, facet * radius) {
            return Err(bad(
                "wall aperture",
                a.axial_m,
                "projection requires a cylindrical footprint on the body and mesh",
            ));
        }
        let chart_radius = chord_per_radian * (facet * radius);
        if a.radius_m >= core::f64::consts::PI * chart_radius {
            return Err(bad(
                "wall aperture",
                a.radius_m,
                "projection radius must be smaller than half the circumference",
            ));
        }
        for b in &spec.wall[..index] {
            let dx = a.axial_m - b.axial_m;
            let r_sum = a.radius_m + b.radius_m;
            if dx.abs() >= r_sum {
                continue;
            }
            let turn = core::f64::consts::TAU;
            let arc = chart_radius
                * wrap_angle(a.azimuth_rad.rem_euclid(turn) - b.azimuth_rad.rem_euclid(turn));
            if det::hypot(dx, arc) < r_sum {
                return Err(bad(
                    "wall aperture",
                    a.axial_m,
                    "circular footprints must not overlap",
                ));
            }
        }
        radii.push(chart_radius);
    }
    Ok(radii)
}

fn projected_wall_fraction(triangle: &[[f64; 3]; 3], a: &WallAperture, radius: f64) -> f64 {
    let axial = triangle.map(|p| p[0] - a.axial_m);
    let size = a.radius_m;
    if axial.iter().all(|&x| x >= size) || axial.iter().all(|&x| x <= -size) {
        return 0.0;
    }
    let turn = core::f64::consts::TAU;
    let theta = triangle.map(|p| det::atan2(p[2], p[1]));
    let first = wrap_angle(theta[0] - a.azimuth_rad.rem_euclid(turn));
    let azimuth = theta.map(|t| first + wrap_angle(t - theta[0]));
    // One triangle spans less than half a turn. Include the two neighboring
    // images when it crosses the cut opposite the aperture center.
    [-turn, 0.0, turn]
        .into_iter()
        .map(|shift| {
            let arc = azimuth.map(|t| radius * (t + shift));
            disk_chart_fraction(axial, arc, size)
        })
        .sum::<f64>()
        .clamp(0.0, 1.0)
}

fn disk_chart_fraction(axial: [f64; 3], arc: [f64; 3], size: f64) -> f64 {
    if arc.iter().all(|&s| s >= size) || arc.iter().all(|&s| s <= -size) {
        return 0.0;
    }
    unit_disk_fraction(core::array::from_fn(|i| [axial[i] / size, arc[i] / size]))
}

fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

/// Signed double area swept from the origin by an oriented edge clipped to
/// the disk. Green's theorem gives a chord term inside and sector terms
/// outside. The flag identifies edges with positive length inside the disk.
fn disk_edge(a: [f64; 2], b: [f64; 2]) -> (f64, bool) {
    let angle = |a, b| det::atan2(cross2(a, b), dot2(a, b));
    let delta = sub2(b, a);
    let d2 = dot2(delta, delta);
    let cross = cross2(a, delta);
    let discriminant = d2 - cross * cross;
    if discriminant <= 0.0 {
        return (angle(a, b), false);
    }
    let midpoint = -dot2(a, delta) / d2;
    let half = det::sqrt(discriminant) / d2;
    let start = (midpoint - half).clamp(0.0, 1.0);
    let end = (midpoint + half).clamp(0.0, 1.0);
    if start >= end {
        return (angle(a, b), false);
    }
    let at = |t: f64| [a[0] + t * delta[0], a[1] + t * delta[1]];
    let p = if start == 0.0 { a } else { at(start) };
    let q = if end == 1.0 { b } else { at(end) };
    (angle(a, p) + cross2(p, q) + angle(q, b), true)
}

fn unit_disk_fraction([a, b, c]: [[f64; 2]; 3]) -> f64 {
    if [a, b, c].iter().all(|&p| dot2(p, p) <= 1.0) {
        return 1.0;
    }
    let area = cross2(sub2(b, a), sub2(c, a)).abs();
    if !(area.is_finite() && area > 0.0) {
        return f64::NAN;
    }
    let edges = [(a, b), (b, c), (c, a)];
    let mut swept = 0.0;
    let mut chord = false;
    for (from, to) in edges {
        let (value, inside) = disk_edge(from, to);
        swept += value;
        chord |= inside;
    }
    if !chord {
        let winding = edges.map(|(from, to)| cross2(from, to));
        if winding.iter().all(|&v| v > 0.0) || winding.iter().all(|&v| v < 0.0) {
            swept = core::f64::consts::TAU;
        } else {
            return 0.0;
        }
    }
    (swept.abs() / area).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(around: usize, fine: f64) -> LathedApertureSpec {
        LathedApertureSpec {
            profile: vec![(0.0, 0.01), (0.3, 0.01)],
            around,
            axial_step_m: 0.006,
            aperture_step_m: fine,
            wall: vec![
                WallAperture {
                    name: "hole-a".into(),
                    axial_m: 0.1,
                    azimuth_rad: core::f64::consts::FRAC_PI_2,
                    radius_m: 0.004,
                },
                WallAperture {
                    name: "hole-b".into(),
                    axial_m: 0.2,
                    azimuth_rad: core::f64::consts::FRAC_PI_2,
                    radius_m: 0.004,
                },
            ],
            end: Some(("end".into(), 0.0095)),
        }
    }

    #[test]
    fn aligned_stations_keep_window_bounds_and_the_fitted_rim() {
        let mut declaration = spec(16, 0.002);
        declaration.profile.insert(1, (0.037, 0.01));
        declaration.axial_step_m = 0.024;
        let gate = CancelGate::new_clock_free();
        let legacy = lathed_aperture_body_with_end_rim(&declaration, None, &gate).unwrap();
        let aligned =
            lathed_aperture_body_with_aligned_stations(&declaration, None, &gate).unwrap();
        assert!(aligned.surface.areas().len() < legacy.surface.areas().len());
        let mut xs: Vec<_> = aligned
            .surface
            .triangles()
            .unwrap()
            .iter()
            .flatten()
            .map(|p| p[0])
            .collect();
        xs.sort_unstable_by(f64::total_cmp);
        xs.dedup_by(|a, b| *a == *b);
        assert!(xs.contains(&0.037));
        for hole in &declaration.wall {
            let start = hole.axial_m - hole.radius_m - declaration.aperture_step_m;
            let end = hole.axial_m + hole.radius_m + declaration.aperture_step_m;
            assert!(xs.contains(&start) && xs.contains(&end));
            assert!(xs.windows(2).all(|x| {
                x[0] < start || x[1] > end || x[1] - x[0] <= declaration.aperture_step_m + 1e-15
            }));
        }
        for (trace, &patch_area) in aligned.traces.iter().zip(&aligned.patch_areas_m2) {
            let gain: f64 = trace
                .iter()
                .zip(aligned.surface.areas())
                .map(|(v, a)| v * a)
                .sum();
            assert!(patch_area > 0.0 && (gain - 1.0).abs() < 4e-14);
        }
        for (&a, &b) in aligned.patch_areas_m2.iter().zip(&legacy.patch_areas_m2) {
            assert!((a / b - 1.0).abs() < 4e-14);
        }
    }

    #[test]
    fn aligned_station_budget_includes_both_cap_meshes() {
        let declaration = spec(16, 0.002);
        let gate = CancelGate::new_clock_free();
        let count = lathed_aperture_body_with_aligned_stations(&declaration, None, &gate)
            .unwrap()
            .surface
            .areas()
            .len();
        let options = ApertureRefinement {
            levels: 1,
            neighbor_layers: 0,
            maximum_panels: count - 1,
        };
        let result = lathed_aperture_body_with_aligned_stations(&declaration, Some(options), &gate);
        assert!(matches!(result, Err(BemError::WorkEnvelopeExceeded {
            operation: "aligned axial mesh", requested, max,
        }) if requested == count && max == count - 1));
    }

    #[test]
    fn disk_projection_covers_analytic_intersections() {
        let quarter = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]];
        let enclosing = [[-3.0, -2.0], [3.0, -2.0], [0.0, 3.0]];
        for (triangle, expected) in [
            (quarter, core::f64::consts::PI / 8.0),
            (enclosing, core::f64::consts::PI / 15.0),
            ([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]], 1.0),
            ([[0.5, 1.5], [1.5, 0.5], [2.0, 2.0]], 0.0),
            ([[1.0, -1.0], [2.0, 0.0], [1.0, 1.0]], 0.0),
        ] {
            let [a, b, c] = triangle;
            for ordering in [[a, b, c], [a, c, b]] {
                let fraction = unit_disk_fraction(ordering);
                assert!(
                    (fraction - expected).abs() < 1e-14,
                    "{fraction} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn projected_apertures_preserve_area_and_unit_flow_on_both_mesh_axes() {
        for around in [12, 20, 28] {
            for step in [0.001, 0.0015] {
                let mut declaration = spec(around, step);
                declaration.wall[0].azimuth_rad = -0.019;
                declaration.wall[1].azimuth_rad = core::f64::consts::PI + 0.019;
                let centroid = lathed_aperture_body(&declaration).unwrap();
                let body = lathed_aperture_body_projected(&declaration).unwrap();
                assert_eq!(body.names, centroid.names);
                assert_eq!(body.surface.triangles(), centroid.surface.triangles());
                assert_eq!(body.traces[2], centroid.traces[2]);
                for (index, a) in declaration.wall.iter().enumerate() {
                    let area = body.patch_areas_m2[index];
                    let exact_area = core::f64::consts::PI * a.radius_m * a.radius_m;
                    assert!((area / exact_area - 1.0).abs() < 1e-12);
                    let trace = &body.traces[index];
                    assert!(trace.iter().any(|&v| v > 0.0 && v * area < 0.99));
                    let flow: f64 = trace
                        .iter()
                        .zip(body.surface.areas())
                        .map(|(v, a)| v * a)
                        .sum();
                    assert!((flow - 1.0).abs() < 1e-12, "{flow}");
                }
            }
        }
    }

    #[test]
    fn fitted_end_rim_has_the_declared_area_and_closed_winding() {
        let gate = CancelGate::new_clock_free();
        let radius = 0.00635;
        let area = core::f64::consts::PI * radius * radius;
        for (around, step) in [(12, 0.003), (20, 0.002), (28, 0.0015)] {
            let mut declaration = spec(around, step);
            declaration.profile = vec![(0.0, 0.00955), (0.3, 0.00955)];
            declaration.end = Some(("end".into(), radius));
            let body = lathed_aperture_body_with_end_rim(&declaration, None, &gate).unwrap();
            assert!((body.patch_areas_m2[2] / area - 1.0).abs() < 1e-12);
            let mut flow = 0.0;
            for (i, &velocity) in body.traces[2].iter().enumerate() {
                if velocity > 0.0 {
                    assert_eq!(body.surface.normals()[i], [1.0, 0.0, 0.0]);
                    assert!((velocity * area - 1.0).abs() < 1e-12);
                    flow += velocity * body.surface.areas()[i];
                }
            }
            assert!((flow - 1.0).abs() < 1e-12);
            let triangles = body.surface.triangles().unwrap();
            assert_eq!(crate::near_field::components(triangles).unwrap().len(), 1);
        }
    }

    #[test]
    fn fitted_full_end_keeps_the_original_panels_and_trace() {
        let mut declaration = spec(16, 0.002);
        declaration.end = Some(("end".into(), 0.01));
        let old = lathed_aperture_body_projected(&declaration).unwrap();
        let gate = CancelGate::new_clock_free();
        let body = lathed_aperture_body_with_end_rim(&declaration, None, &gate).unwrap();
        assert_eq!(old.surface.triangles(), body.surface.triangles());
        assert_eq!(old.traces, body.traces);
        declaration.end = Some(("end".into(), 0.011));
        assert!(lathed_aperture_body_with_end_rim(&declaration, None, &gate).is_err());
    }

    #[test]
    fn projected_apertures_refuse_overlapping_circles_and_tapered_support() {
        let mut overlapping = spec(16, 0.002);
        overlapping.wall[1].axial_m = 0.101;
        overlapping.wall[1].azimuth_rad += core::f64::consts::TAU;
        assert!(lathed_aperture_body_projected(&overlapping).is_err());

        let mut tapered = spec(16, 0.002);
        tapered.profile.insert(1, (0.15, 0.01));
        tapered.profile[2].1 = 0.015;
        assert!(lathed_aperture_body_projected(&tapered).is_err());
        tapered.wall[1].axial_m = 0.12;
        assert!(lathed_aperture_body_projected(&tapered).is_ok());
    }

    #[test]
    fn local_refinement_resolves_the_same_circle_and_preserves_unit_flow() {
        let declaration = spec(12, 0.002);
        let coarse = lathed_aperture_body_projected(&declaration).unwrap();
        let options = ApertureRefinement {
            levels: 1,
            neighbor_layers: 1,
            maximum_panels: 4_096,
        };
        let gate = CancelGate::new_clock_free();
        let refined = lathed_aperture_body_projected_refined(&declaration, options, &gate).unwrap();
        assert!(refined.surface.areas().len() > coarse.surface.areas().len());
        assert_eq!(refined.names, coarse.names);
        let squared_speed = |body: &LathedApertureBody, i: usize| {
            body.traces[i]
                .iter()
                .zip(body.surface.areas())
                .map(|(velocity, area)| area * velocity * velocity)
                .sum::<f64>()
        };
        for i in 0..refined.traces.len() {
            let gain: f64 = refined.traces[i]
                .iter()
                .zip(refined.surface.areas())
                .map(|(velocity, area)| area * velocity)
                .sum();
            assert!((gain - 1.0).abs() < 1e-12);
            assert!((refined.patch_areas_m2[i] / coarse.patch_areas_m2[i] - 1.0).abs() < 1e-12);
        }
        for i in 0..declaration.wall.len() {
            assert!(squared_speed(&refined, i) > squared_speed(&coarse, i));
        }
        let capped = ApertureRefinement {
            maximum_panels: coarse.surface.areas().len(),
            ..options
        };
        assert!(matches!(
            lathed_aperture_body_projected_refined(&declaration, capped, &gate),
            Err(BemError::WorkEnvelopeExceeded { .. })
        ));
        gate.request();
        assert!(matches!(
            lathed_aperture_body_projected_refined(&declaration, options, &gate),
            Err(BemError::Cancelled { .. })
        ));
    }

    /// Unit flow, disjoint apertures, the right count, and patch areas that
    /// approach the declared footprints as the mesh refines.
    #[test]
    fn apertures_carry_unit_flow_and_converge_to_their_footprints() {
        let mut errors = Vec::new();
        for (around, fine) in [(16, 0.002), (32, 0.001)] {
            let body = lathed_aperture_body(&spec(around, fine)).unwrap();
            assert_eq!(body.names, ["hole-a", "hole-b", "end"]);
            for trace in &body.traces {
                let flow: f64 = trace
                    .iter()
                    .zip(body.surface.areas())
                    .map(|(v, a)| v * a)
                    .sum();
                assert!((flow - 1.0).abs() < 1e-12, "unit flow {flow}");
            }
            let hole = core::f64::consts::PI * 0.004 * 0.004;
            errors.push((body.patch_areas_m2[0] - hole).abs() / hole);
        }
        // Mirrored offline: 10.1 % then 1.7 % for these two rungs.
        assert!(errors[1] < errors[0] && errors[1] < 0.05, "{errors:?}");
    }

    #[test]
    fn further_refinement_splits_the_newly_cut_wall_faces() {
        let declaration = spec(12, 0.002);
        let gate = CancelGate::new_clock_free();
        let options = ApertureRefinement {
            levels: 1,
            neighbor_layers: 0,
            maximum_panels: 4_096,
        };
        let first = lathed_aperture_body_projected_refined(&declaration, options, &gate).unwrap();
        let second_options = ApertureRefinement {
            levels: 2,
            ..options
        };
        let second =
            lathed_aperture_body_projected_refined(&declaration, second_options, &gate).unwrap();
        let triangle_bits =
            |triangle: &[[f64; 3]; 3]| triangle.map(|vertex| vertex.map(f64::to_bits));
        let second_triangles: std::collections::BTreeSet<_> = second
            .surface
            .triangles()
            .unwrap()
            .iter()
            .map(triangle_bits)
            .collect();
        let first_triangles = first.surface.triangles().unwrap();
        for i in 0..declaration.wall.len() {
            let full = 1.0 / first.patch_areas_m2[i];
            let mut cut = 0;
            for (&velocity, triangle) in first.traces[i].iter().zip(first_triangles) {
                if velocity > 0.0 && velocity < full {
                    cut += 1;
                    assert!(!second_triangles.contains(&triangle_bits(triangle)));
                }
            }
            assert!(cut > 0);
            let projected_area = second.patch_areas_m2[i];
            let volume_flow = second.traces[i]
                .iter()
                .zip(second.surface.areas())
                .map(|(velocity, area)| velocity * area)
                .sum::<f64>();
            assert!((projected_area / first.patch_areas_m2[i] - 1.0).abs() < 1e-12);
            assert!((volume_flow - 1.0).abs() < 1e-12);
        }
        let capped = ApertureRefinement {
            maximum_panels: first.surface.areas().len(),
            ..second_options
        };
        assert!(matches!(
            lathed_aperture_body_projected_refined(&declaration, capped, &gate),
            Err(BemError::WorkEnvelopeExceeded { .. })
        ));
    }

    #[test]
    fn overlapping_or_outside_apertures_refuse() {
        let mut s = spec(16, 0.002);
        s.wall[1].axial_m = 0.103;
        assert!(lathed_aperture_body(&s).is_err());
        let mut s = spec(16, 0.002);
        s.wall[0].axial_m = 0.002;
        assert!(lathed_aperture_body(&s).is_err());
    }

    #[test]
    fn nonadvancing_aperture_refinement_refuses() {
        let mut s = spec(16, 1e-20);
        for (x, _) in &mut s.profile {
            *x += 1.0;
        }
        for aperture in &mut s.wall {
            aperture.axial_m += 1.0;
        }
        assert!(matches!(
            lathed_aperture_body(&s),
            Err(BemError::InvalidScalar {
                name: "axial step",
                ..
            })
        ));
        s.aperture_step_m = 0.002;
        assert!(lathed_aperture_body(&s).is_ok());
    }
}
