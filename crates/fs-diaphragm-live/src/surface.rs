//! Connections for reduced mechanical models. Coordinates are mass-normalized.
//! Each map carries the dimensions of its actual load or velocity, independent
//! of the shape, material, number of bodies, or method used to obtain a basis.

use crate::params::Refusal;
use fs_couple::pcm_wav::baffled::SurfaceSample;
use fs_dcontact::Obstacle;

#[path = "../../fs-dcontact/src/hertz_sphere.rs"]
mod hertz_sphere;
pub use hertz_sphere::EXPONENT as HERTZ_ALPHA;

/// Barycentric nodal integration of a piecewise-linear field on an oriented
/// planar triangle mesh. The weights integrate constants and affine fields
/// exactly. Delayed acoustic kernels still require spatial refinement.
pub fn nodal_areas(nodes_m: &[[f64; 2]], triangles: &[[u32; 3]]) -> Result<Vec<f64>, Refusal> {
    let mut areas = vec![0.0; nodes_m.len()];
    for triangle in triangles {
        let indices = triangle.map(|i| i as usize);
        if indices.iter().any(|&i| i >= nodes_m.len()) {
            return Err(Refusal::new(
                "geometry_refused",
                "facet refers to a missing node",
            ));
        }
        let [a, b, c] = indices.map(|i| nodes_m[i]);
        let area = 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]));
        if !area.is_finite() || area <= 0.0 {
            return Err(Refusal::new(
                "geometry_refused",
                "need finite counter-clockwise facets",
            ));
        }
        for i in indices {
            areas[i] += area / 3.0;
        }
    }
    if areas.is_empty() || areas.iter().any(|a| !a.is_finite() || *a <= 0.0) {
        return Err(Refusal::new(
            "geometry_refused",
            "each node must cover a positive finite area",
        ));
    }
    Ok(areas)
}

/// Outward normal velocity map on a plane in the local receiver frame.
/// `shapes` is node-major, `normal` is ±1 relative to positive displacement.
/// Fixed nodes with zero velocity in every mode contribute no flux.
pub fn radiation_samples(
    nodes_m: &[[f64; 2]],
    areas_m2: &[f64],
    shapes: &[f64],
    modes: usize,
    normal: f64,
) -> Result<Vec<SurfaceSample>, Refusal> {
    if modes == 0
        || normal.abs() != 1.0
        || areas_m2.len() != nodes_m.len()
        || nodes_m.len().checked_mul(modes) != Some(shapes.len())
        || !nodes_m
            .iter()
            .flatten()
            .chain(shapes)
            .all(|v| v.is_finite())
        || areas_m2.iter().any(|a| !a.is_finite() || *a <= 0.0)
    {
        return Err(Refusal::new(
            "radiation_refused",
            "invalid nodal quadrature or normal velocity basis",
        ));
    }
    let mut surface = Vec::with_capacity(nodes_m.len());
    for ((&[x, y], &area_m2), row) in nodes_m.iter().zip(areas_m2).zip(shapes.chunks_exact(modes)) {
        if row.iter().any(|s| *s != 0.0) {
            surface.push(SurfaceSample {
                position_m: [x, y, 0.0],
                area_m2,
                mode_shape: row.iter().map(|s| normal * s).collect(),
            });
        }
    }
    if surface.is_empty() {
        return Err(Refusal::new(
            "radiation_refused",
            "surface has no moving nodes",
        ));
    }
    Ok(surface)
}

/// A local displacement trace in a larger system of generalized coordinates.
/// Its transpose maps a normal reaction back into generalized forces by
/// virtual work. Both sides may be deformable, including on the same body.
#[derive(Clone, Copy)]
pub struct Trace<'a> {
    pub offset: usize,
    pub coefficients: &'a [f64],
}

/// Hertz sphere/plane contact at zero reference separation. A positive
/// relative displacement closes the gap. The obstacle owner supplies both
/// the potential and the optional Hunt–Crossley dissipation.
pub fn sphere_contact(
    dofs: usize,
    positive: Trace<'_>,
    negative: Trace<'_>,
    effective_modulus_pa: f64,
    radius_m: f64,
    loss_s_m: f64,
) -> Result<Obstacle, Refusal> {
    if !(1..=fs_couple::render::plate::impact::MAX_IMPACT_MODES).contains(&dofs) {
        return Err(Refusal::new(
            "mechanics_refused",
            "contact row outside impact solver budget",
        ));
    }
    let mut row = vec![0.0; dofs];
    for (side, sign) in [(positive, 1.0), (negative, -1.0)] {
        let end = side.offset.saturating_add(side.coefficients.len());
        let Some(fields) = row.get_mut(side.offset..end) else {
            return Err(Refusal::new(
                "mechanics_refused",
                "contact trace exceeds the coordinate range",
            ));
        };
        for (value, shape) in fields.iter_mut().zip(side.coefficients) {
            *value += sign * shape;
        }
    }
    if row.iter().all(|x| *x == 0.0) {
        return Err(Refusal::new(
            "mechanics_refused",
            "contact has no relative motion",
        ));
    }
    let stiffness = sphere_stiffness(effective_modulus_pa, radius_m)?;
    Obstacle::new(
        row,
        1,
        dofs,
        vec![0.0],
        vec![1.0],
        stiffness,
        HERTZ_ALPHA,
        format!("Hertz sphere on plane, E_eff={effective_modulus_pa} Pa, R={radius_m} m"),
    )
    .and_then(|o| o.with_internal_loss(loss_s_m))
    .map_err(|e| Refusal::new("mechanics_refused", e.to_string()))
}

/// The force coefficient in N/m^(3/2), E* is the reduced modulus.
pub fn sphere_stiffness(effective_modulus_pa: f64, radius_m: f64) -> Result<f64, Refusal> {
    let stiffness = hertz_sphere::coefficient(effective_modulus_pa, radius_m);
    if !stiffness.is_finite() || stiffness <= 0.0 {
        return Err(Refusal::new(
            "stick_refused",
            "need positive representable Hertz stiffness",
        ));
    }
    Ok(stiffness)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_couple::pcm_wav::baffled::{BaffledPressure, RayleighMedium};

    #[test]
    fn deformable_supports_share_a_hertz_reaction_by_virtual_work() {
        // Two independent interpolation stencils on an inspection fixture.
        let a = Trace {
            offset: 1,
            coefficients: &[0.25, 0.75],
        };
        let b = Trace {
            offset: 3,
            coefficients: &[0.5, 0.5],
        };
        let contact = sphere_contact(5, a, b, 3.0e9, 0.01, 0.0).unwrap();
        assert_eq!(contact.collocation(), [0.0, 0.25, 0.75, -0.5, -0.5]);
        assert_eq!(contact.collocation().iter().sum::<f64>(), 0.0);
        assert_eq!(contact.stiffness(), 4e8);
        assert!(sphere_contact(4, a, b, 3.0e9, 0.01, 0.0).is_err());
        assert!(sphere_contact(usize::MAX, a, b, 3.0e9, 0.01, 0.0).is_err());
        assert!(sphere_contact(5, b, b, 3.0e9, 0.01, 0.0).is_err());
    }

    #[test]
    fn rectangular_duct_piston_integrates_flux_and_retarded_pressure() {
        // G1. The four quadrature points are equidistant from the axial
        // receiver. After propagation, uniform acceleration gives rho A a/(2 pi R).
        let nodes = [[-0.04, -0.03], [0.04, -0.03], [0.04, 0.03], [-0.04, 0.03]];
        let areas = nodal_areas(&nodes, &[[0, 1, 2], [0, 2, 3]]).unwrap();
        assert!((areas.iter().sum::<f64>() - 0.0048).abs() < 1e-17);
        for sign in [1.0, -1.0] {
            let surface = radiation_samples(&nodes, &areas, &[1.0; 4], 1, sign).unwrap();
            let mut mic = BaffledPressure::new_multirate(
                &surface,
                1,
                48_000,
                48_000,
                [0.0, 0.0, 0.12],
                RayleighMedium {
                    density: 1.2,
                    sound_speed: 340.0,
                },
            )
            .unwrap();
            let mut p = 0.0;
            for i in 1..=256 {
                p = mic.step(&[2.0 * i as f64 / 48_000.0]).unwrap();
                if i < 17 {
                    assert_eq!(p, 0.0);
                }
            }
            let expected = sign * 1.2 * 0.0048 * 2.0 / (core::f64::consts::TAU * 0.13);
            assert!((p - expected).abs() < 1e-12, "p={p} expected={expected}");
        }
        assert!(nodal_areas(&nodes, &[[1, 0, 2]]).is_err());
        assert!(nodal_areas(&nodes, &[[1, 2, 4]]).is_err());
        assert!(radiation_samples(&nodes, &areas, &[1.0; 4], 2, 1.0).is_err());
    }
}
